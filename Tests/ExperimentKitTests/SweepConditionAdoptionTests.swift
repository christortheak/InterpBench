import Foundation
import Testing

@testable import ExperimentKit

/// Projected-condition adoption (2026-08-04, the server-manifest-mutation
/// family): a server-executed sweep writes `<concept>-recommended` into ITS
/// manifest copy; discovery adopts the run's own recommendations into the
/// local draft — idempotently, and never over a conflicting local cell.
/// Declared as an extension of the serialized `ExperimentStoreTests` suite
/// (ambient-root override).
extension ExperimentStoreTests {

    /// Same shape as SweepPromotionTests' helper (file-private there): the
    /// workspace root is process-global, serialized by the shared lock.
    private func withAdoptionTempWorkspace<T>(
        _ body: (URL) throws -> T
    ) rethrows -> T {
        let temp = FileManager.default.temporaryDirectory
            .appending(component: "adopt-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(
            at: temp, withIntermediateDirectories: true)
        ExperimentRootOverrideLock.acquire()
        WorkspaceRoot.programmaticOverride = temp
        defer {
            WorkspaceRoot.programmaticOverride = nil
            ExperimentRootOverrideLock.release()
            try? FileManager.default.removeItem(at: temp)
        }
        return try body(temp)
    }

    @Test func sweepConditionAdoptionProjectsRecommendationsIntoTheDraft() throws {
        try withAdoptionTempWorkspace { root in
            _ = try ExperimentStore.create(
                name: "ad", description: "", modelID: "test/model",
                modelRevision: "abc123")
            let directory = root.appending(
                components: "runs", "20260804T000000000-exp-ad-sweep")
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            try Data(#"{"name": "ad"}"#.utf8).write(
                to: directory.appending(component: "experiment.json"))
            try Data(
                (SweepRunCatalog.csvHeader
                    + "\nfear,31,0.2,0.0,0.9,0.91,50,false,0.9").utf8
            ).write(to: directory.appending(component: "sweep.csv"))
            let provenance = ExperimentManifest.SelectionProvenance(
                sweepRun: "20260804T000000000-exp-ad-sweep",
                criterion: try SweepSelectionRule.resolve(nil).asCriterion,
                devPromptsHash: String(repeating: "d", count: 64),
                winningCell: .init(layer: 31, alpha: 0.2),
                metrics: ["logprobShift": 1.18])
            let fragment = String(
                decoding: try JSONEncoder().encode(provenance), as: UTF8.self)
            try Data(
                ("{\"fear\": " + fragment
                    + ", \"courage\": \"no eligible cell\"}").utf8
            ).write(to: directory.appending(component: "recommendations.json"))

            let outcome = SweepConditionAdoption.adoptProjectedConditions(
                fromSweepRun: directory)
            #expect(
                outcome
                    == .adopted(experiment: "ad", added: 1, alreadyPresent: 0))
            let loaded = try ExperimentStore.load(name: "ad")
            #expect(loaded.conditions.map(\.name) == ["fear-recommended"])
            #expect(loaded.conditions.first?.slots.first?.layer == 31)
            #expect(loaded.conditions.first?.selection?.winningCell.alpha == 0.2)

            // Idempotent: a second discovery adopts nothing.
            #expect(
                SweepConditionAdoption.adoptProjectedConditions(
                    fromSweepRun: directory)
                    == .alreadyProjected(experiment: "ad"))

            // A conflicting local cell is loud and untouched.
            var mutated = loaded
            mutated.conditions[0].slots[0].alpha = 0.9
            try ExperimentStore.save(mutated)
            #expect(
                SweepConditionAdoption.adoptProjectedConditions(
                    fromSweepRun: directory)
                    == .conflict(
                        experiment: "ad", condition: "fear-recommended"))
            let untouched = try ExperimentStore.load(name: "ad")
            #expect(untouched.conditions.first?.slots.first?.alpha == 0.9)
        }
    }

    /// A recommendation the answer rules hold back is not adopted (eighth
    /// review, B1), and removes nothing (ninth review): the outcome counts it
    /// and names the run of the earlier sweep's condition that stays; a
    /// condition a person declared stays unremarked, and a recommendation that
    /// is not held adopts as before.
    @Test func sweepConditionAdoptionLeavesAHeldRecommendationOut() throws {
        try withAdoptionTempWorkspace { root in
            var draft = try ExperimentStore.create(
                name: "hd", description: "", modelID: "test/model",
                modelRevision: "abc123")
            let earlier = "20260803T000000000-exp-hd-sweep"
            let run = "20260804T000000000-exp-hd-sweep"
            func provenance(_ sweepRun: String, _ alpha: Double) throws
                -> ExperimentManifest.SelectionProvenance
            {
                .init(
                    sweepRun: sweepRun,
                    criterion: try SweepSelectionRule.resolve(nil).asCriterion,
                    devPromptsHash: String(repeating: "d", count: 64),
                    winningCell: .init(layer: 31, alpha: alpha),
                    metrics: ["markerDensity": 0.3])
            }
            draft.conditions = [
                .init(
                    name: "fear-recommended",
                    slots: [.init(concept: "fear", layer: 31, alpha: 0.1)],
                    bandWidth: 1, alphaInNormUnits: true,
                    selection: try provenance(earlier, 0.1)),
                .init(
                    name: "joy-recommended",
                    slots: [.init(concept: "joy", layer: 31, alpha: 0.1)],
                    bandWidth: 1, alphaInNormUnits: true),
            ]
            try ExperimentStore.save(draft)
            let directory = root.appending(components: "runs", run)
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            // A reasoning study, swept on the server engine.
            try Data(#"{"name": "hd", "reasoningEffort": "low"}"#.utf8).write(
                to: directory.appending(component: "experiment.json"))
            try Data(#"{"substrate": "python-hf-transformers"}"#.utf8).write(
                to: directory.appending(component: "config.json"))
            try Data(
                (SweepRunCatalog.csvHeader
                    + "\nfear,31,0.2,0.0,0.9,0.91,50,false,0.9"
                    + "\ncalm,31,0.3,0.0,0.9,0.91,50,false,0.9"
                    + "\njoy,31,0.4,0.0,0.9,0.91,50,false,0.9").utf8
            ).write(to: directory.appending(component: "sweep.csv"))
            func block(_ alpha: Double, counted: Bool) throws -> JSONValue {
                guard case .object(var fields) = try JSONDecoder().decode(
                    JSONValue.self, from: JSONEncoder().encode(provenance(run, alpha)))
                else { return .null }
                if counted {
                    fields["devAnswers"] = .object(["answered": .number(1), "generations": .number(1)])
                }
                return .object(fields)
            }
            // fear and joy were scored before the answer rules (no answer
            // counts from a reasoning study); calm was not.
            try JSONEncoder().encode(
                JSONValue.object([
                    "fear": try block(0.2, counted: false),
                    "calm": try block(0.3, counted: true),
                    "joy": try block(0.4, counted: false),
                ])
            ).write(to: directory.appending(component: "recommendations.json"))

            let outcome = SweepConditionAdoption.adoptProjectedConditions(
                fromSweepRun: directory)
            #expect(
                outcome
                    == .adopted(
                        experiment: "hd", added: 1, alreadyPresent: 0, held: 2,
                        kept: [.init(condition: "fear-recommended", sweepRun: earlier)]))
            let loaded = try ExperimentStore.load(name: "hd")
            // fear's earlier projection and joy's declared condition stay as
            // they were; calm is adopted, with the counts its block carries.
            #expect(
                loaded.conditions.map(\.name)
                    == ["fear-recommended", "joy-recommended", "calm-recommended"])
            #expect(Array(loaded.conditions.prefix(2)) == draft.conditions)
            #expect(loaded.conditions[2].selection?.sweepRun == run)
            #expect(
                loaded.conditions[2].selection?.carried.fields
                    == ["devAnswers": .object(["answered": .integer(1), "generations": .integer(1)])])
            let notice = try #require(SweepConditionAdoption.notice(for: outcome))
            #expect(notice.isWarning)
            #expect(notice.message.contains("2 sweep recommendations were not adopted"))
            #expect(notice.message.contains("before the answer rules"))
            #expect(notice.message.contains("'fear-recommended' stays in the draft"))
            #expect(notice.message.contains(earlier))
            // Again: nothing more to adopt; the held ones are said.
            #expect(
                SweepConditionAdoption.adoptProjectedConditions(fromSweepRun: directory)
                    == .heldBack(
                        experiment: "hd", held: 2,
                        kept: [.init(condition: "fear-recommended", sweepRun: earlier)]))
        }
    }
}
