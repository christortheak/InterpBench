import Foundation
import Testing

@testable import ExperimentKit

/// A sweep continued from a checkpoint under settings other than its
/// study's says so (`generationDriftAtContinuation` in its `config.json`
/// notes), and an agent promoted from it takes the level its cells ran at and
/// carries the note on its birth certificate.
///
/// The cases are `Tests/Fixtures/cross-engine/sweep-generation-drift.json`,
/// generated from the Python engine and checked there by
/// `Server/tests/test_sweep_generation_drift_cross_engine.py`.
@Suite(.serialized) struct SweepGenerationDriftTests {

    private static let fixtureURL = CodeResources.compiledCheckoutPath.appending(
        components: "Tests", "Fixtures", "cross-engine", "sweep-generation-drift.json")

    private struct Contract: Decodable {
        struct Case: Decodable {
            struct Expect: Decodable {
                let note: String?
                let agentReasoningEffort: String?
                let agentThinking: Bool
                let certificateNote: String?
                let certificateCarriesEntries: Bool
                /// What the certificate copies: only the readable entries.
                let certificateEntries: JSONValue?
            }
            let label: String
            let snapshotEffort: String
            let entries: JSONValue
            let expect: Expect
        }
        /// A sweep that COMPLETED with no record of its generation settings:
        /// its snapshot, its `config.json` text, and what promoting from it
        /// gives.
        struct Completed: Decodable {
            let label: String
            let snapshot: JSONValue
            let config: String
            let expect: Case.Expect
        }
        let sweepRun: String
        let cases: [Case]
        let completedSweeps: [Completed]
    }

    private func contract() throws -> Contract {
        try JSONDecoder().decode(Contract.self, from: Data(contentsOf: Self.fixtureURL))
    }

    private func withWorkspace(_ body: (URL) throws -> Void) throws {
        let temp = FileManager.default.temporaryDirectory
            .appending(component: "sweep-drift-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        ExperimentRootOverrideLock.acquire()
        WorkspaceRoot.programmaticOverride = temp
        defer {
            WorkspaceRoot.programmaticOverride = nil
            ExperimentRootOverrideLock.release()
            try? FileManager.default.removeItem(at: temp)
        }
        try body(temp)
    }

    @Test func aContinuedSweepReadsAsTheContractSays() throws {
        let contract = try contract()
        #expect(contract.cases.count >= 18)
        try withWorkspace { _ in
            for entry in contract.cases {
                let label = entry.label
                #expect(SweepGenerationDrift.note(entry.entries) == entry.expect.note, "\(label)")
                let run = ExperimentStore.runsDirectory.appending(component: contract.sweepRun)
                try? FileManager.default.removeItem(at: run)
                try FileManager.default.createDirectory(
                    at: run, withIntermediateDirectories: true)
                try JSONSerialization.data(
                    withJSONObject: ["reasoningEffort": entry.snapshotEffort]
                ).write(to: run.appending(component: "experiment.json"))
                let config: [String: JSONValue] = [
                    "notes": .object([SweepGenerationDrift.entriesKey: entry.entries])
                ]
                try JSONEncoder().encode(config).write(
                    to: run.appending(component: "config.json"))
                let level = try AgentPromotion.sweepRunLevel(
                    sweepRun: contract.sweepRun, experimentName: "pr", concept: "fear")
                #expect(level.effort?.rawValue == entry.expect.agentReasoningEffort, "\(label)")
                #expect(level.thinking == entry.expect.agentThinking, "\(label)")
                let stamp = AgentPromotion.promotionDrift(
                    sweepRun: contract.sweepRun, sweptEffort: level.effort)
                #expect(stamp?.note == entry.expect.certificateNote, "\(label)")
                #expect((stamp != nil) == entry.expect.certificateCarriesEntries, "\(label)")
                // Only the entries every reader saw, as the Python engine
                // copies them (`readable_drift_entry`).
                #expect(stamp?.entries == entry.expect.certificateEntries, "\(label)")
            }
        }
    }

    /// A sweep of a reasoning study that completed with no record of its
    /// generation settings is promoted at the level its engine establishes
    /// (the thinking switch alone), with the note a continuation gives, or
    /// with its settings said to be unknown; the Mac's own sweeps are not
    /// described. Server twin:
    /// `test_a_completed_sweep_from_before_the_record_reads_as_the_contract_says`.
    @Test func aCompletedSweepFromBeforeTheRecordReadsAsTheContractSays() throws {
        let contract = try contract()
        #expect(contract.completedSweeps.count >= 19)
        try withWorkspace { _ in
            for entry in contract.completedSweeps {
                let label = entry.label
                let run = ExperimentStore.runsDirectory.appending(component: contract.sweepRun)
                try? FileManager.default.removeItem(at: run)
                try FileManager.default.createDirectory(
                    at: run, withIntermediateDirectories: true)
                try JSONEncoder().encode(entry.snapshot).write(
                    to: run.appending(component: "experiment.json"))
                try Data(entry.config.utf8).write(to: run.appending(component: "config.json"))
                let level = try AgentPromotion.sweepRunLevel(
                    sweepRun: contract.sweepRun, experimentName: "pr", concept: "fear")
                #expect(level.effort?.rawValue == entry.expect.agentReasoningEffort, "\(label)")
                #expect(level.thinking == entry.expect.agentThinking, "\(label)")
                let stamp = AgentPromotion.promotionDrift(
                    sweepRun: contract.sweepRun, sweptEffort: level.effort)
                #expect(stamp?.note == entry.expect.certificateNote, "\(label)")
                #expect((stamp != nil) == entry.expect.certificateCarriesEntries, "\(label)")
                #expect(stamp?.entries == entry.expect.certificateEntries, "\(label)")
            }
        }
    }

    /// Whether a recommendation is promoted by the criterion under the answer
    /// rules, and what a promotion by hand stamps, case by case as the
    /// engine decides (`Tests/Fixtures/cross-engine/sweep-answer-rules-promotion.json`).
    /// Server twin: `test_sweep_answer_rules_promotion_cross_engine.py`.
    @Test func aRecommendationIsPromotedAsTheAnswerRulesContractSays() throws {
        let url = CodeResources.compiledCheckoutPath.appending(
            components: "Tests", "Fixtures", "cross-engine", "sweep-answer-rules-promotion.json")
        guard case .object(let contract) = try JSONDecoder().decode(
            JSONValue.self, from: Data(contentsOf: url)),
            case .array(let cases)? = contract["cases"],
            case .object(let winning)? = contract["winningCell"],
            case .object(let other)? = contract["otherCell"],
            case .number(let winLayer)? = winning["layer"], case .number(let winAlpha)? = winning["alpha"],
            case .number(let otherLayer)? = other["layer"], case .number(let otherAlpha)? = other["alpha"]
        else {
            Issue.record("the answer-rules contract cannot be read")
            return
        }
        #expect(cases.count >= 14)
        for entry in cases {
            guard case .object(let fields) = entry, case .string(let label)? = fields["label"],
                case .string(let config)? = fields["config"],
                case .object(let expect)? = fields["expect"]
            else {
                Issue.record("a case cannot be read")
                continue
            }
            var substrate: JSONValue?
            if case .object(let parsed)? = try? JSONDecoder().decode(
                JSONValue.self, from: Data(config.utf8))
            {
                substrate = parsed["substrate"]
            }
            let snapshot: JSONValue? = fields["snapshot"] == .null ? nil : fields["snapshot"]
            // Where the run's entry is not a block (a deferred sweep's run
            // says "awaiting judgment"), the judged selection stands in.
            var block = fields["block"]
            if case .object? = block {
            } else {
                block = fields["selection"]
            }
            let rules = AgentPromotion.answerRulesDecision(
                block: block, snapshot: snapshot, substrate: substrate)
            #expect(
                expect["criterion"] == .string(rules.scoredBefore ? "refused" : "promoted"),
                "\(label)")
            #expect(
                expect["byHand"] == .object(AgentPromotion.answerRulesCertificate(
                    rules, layer: Int(winLayer), alpha: winAlpha)), "\(label)")
            #expect(
                expect["byHandOtherCell"] == .object(AgentPromotion.answerRulesCertificate(
                    rules, layer: Int(otherLayer), alpha: otherAlpha)), "\(label)")
        }
    }

    /// A drift record the engine cannot read is no drift: the level comes
    /// from the snapshot and the certificate carries nothing.
    @Test func aDriftRecordThatCannotBeReadIsNoDrift() throws {
        try withWorkspace { _ in
            let name = "20261219T000000000-exp-pr-sweep"
            let run = ExperimentStore.runsDirectory.appending(component: name)
            try FileManager.default.createDirectory(at: run, withIntermediateDirectories: true)
            try Data(#"{"reasoningEffort": "low"}"#.utf8).write(
                to: run.appending(component: "experiment.json"))
            for config in [
                "not json", #"{"notes": 3}"#, #"{"notes": {"generationDriftAtContinuation": 3}}"#,
                #"{"notes": {"generationDriftAtContinuation": [3, {"kind": "checkpointPredatesRecord"}]}}"#,
            ] {
                try Data(config.utf8).write(to: run.appending(component: "config.json"))
                let level = try AgentPromotion.sweepRunLevel(
                    sweepRun: name, experimentName: "pr", concept: "fear")
                #expect(level.effort == .low, "\(config)")
                #expect(
                    AgentPromotion.promotionDrift(sweepRun: name, sweptEffort: level.effort)?.note
                        == nil, "\(config)")
            }
        }
    }

    /// The note a recommendation carries is read for the app beside the
    /// recommendation, whichever shape it has.
    @Test func theRecommendationsNoteIsReadForDisplay() throws {
        let data = Data(
            #"""
            {"fear": {"sweepRun": "r", "generationDriftNote": "This sweep's cells ran under x."},
             "calm": "no cell passed the gates — note: This sweep's cells ran under x.",
             "joy": {"sweepRun": "r"}}
            """#.utf8)
        let notes = SweepRunCatalog.driftNotes(data)
        #expect(notes["fear"] == "This sweep's cells ran under x.")
        #expect(notes["calm"] == nil)
        #expect(notes["joy"] == nil)
        #expect(SweepRunCatalog.driftNotes(Data("not json".utf8)).isEmpty)
    }
}
