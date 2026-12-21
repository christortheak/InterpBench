import Foundation
import Testing

@testable import ExperimentKit

/// What a sweep may change in its draft, what it says of what it left, and
/// which of its own changes the epoch guard sets aside (ninth review: H1,
/// H2, N2, and N3). The shared cases are
/// `Tests/Fixtures/cross-engine/replaced-conditions.json`; the server twins
/// are `test_replaced_conditions_cross_engine.py` and
/// `test_a_sweep_removes_nothing_it_did_not_write.py`.
@Suite(.serialized) struct SweepDraftNotesTests {
    static let first = "20260101T000000000-exp-s-sweep"
    static let second = "20260201T000000000-exp-s-sweep"

    private func contract() throws -> [String: JSONValue] {
        let url = CodeResources.compiledCheckoutPath.appending(
            components: "Tests", "Fixtures", "cross-engine", "replaced-conditions.json")
        guard case .object(let contract) = try JSONDecoder().decode(
            JSONValue.self, from: Data(contentsOf: url))
        else { throw ExperimentError(reason: "the replaced-conditions contract cannot be read") }
        return contract
    }

    private func condition(
        alpha: Double = 0.2, from run: String? = first
    ) throws -> ExperimentManifest.Condition {
        .init(
            name: "fear-recommended", slots: [.init(concept: "fear", layer: 2, alpha: alpha)],
            bandWidth: 1, alphaInNormUnits: true,
            selection: try run.map { try provenance($0, alpha: alpha) })
    }

    private func provenance(
        _ run: String, alpha: Double = 0.2
    ) throws -> ExperimentManifest.SelectionProvenance {
        .init(
            sweepRun: run, criterion: try SweepSelectionRule.resolve(nil).asCriterion,
            devPromptsHash: String(repeating: "d", count: 64),
            winningCell: .init(layer: 2, alpha: alpha), metrics: [:])
    }

    private func draft(_ conditions: [ExperimentManifest.Condition]) -> ExperimentManifest {
        var manifest = ExperimentManifest(name: "s", description: "", modelID: "org/m")
        manifest.conditions = conditions
        return manifest
    }

    /// A run folder as `ExperimentTasks.makeRunDirectory` stamps one.
    private func run(
        _ name: String, type: String = "sweep", snapshot: ExperimentManifest, under root: URL
    ) throws -> URL {
        let directory = root.appending(components: "runs", name)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try write(
            ["runType": .string(type), "experimentHash": .string("stale")],
            to: directory.appending(component: "config.json"))
        try JSONEncoder().encode(snapshot).write(
            to: directory.appending(component: "experiment.json"))
        return directory
    }

    private func write(_ fields: [String: JSONValue], to url: URL) throws {
        try JSONEncoder().encode(fields).write(to: url)
    }

    private func refusal(
        _ live: ExperimentManifest, _ directory: URL, verb: String = "promote"
    ) -> String? {
        RunEpoch.refusal(
            verb: verb, experiment: "s", liveHash: ExperimentStore.manifestHash(live),
            runDirectory: directory, liveManifest: live)
    }

    private func withTempRoot<T>(_ body: (URL) throws -> T) rethrows -> T {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "sweep-notes") { root in
            try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            return try body(root)
        }
    }

    // MARK: - the shared contract

    @Test func aConditionHasOneContentHash() throws {
        guard case .array(let cases)? = try contract()["conditions"] else {
            Issue.record("the contract has no conditions")
            return
        }
        #expect(cases.count >= 4)
        for case .object(let fields) in cases {
            let sha256 = fields["condition"].flatMap(RunEpoch.conditionSHA256)
            #expect(sha256.map(JSONValue.string) == fields["sha256"], "\(fields["name"] ?? .null)")
        }
    }

    @Test func aRecordIsReadEntryByEntry() throws {
        let contract = try contract()
        guard case .array(let records)? = contract["records"],
            case .object(let entry)? = contract["entry"],
            case .string(let condition)? = entry["condition"],
            case .string(let earlier)? = entry["sweepRun"],
            case .string(let sha256)? = entry["conditionSha256"],
            case .string(let sweepRun)? = contract["sweepRun"]
        else {
            Issue.record("the contract has no records")
            return
        }
        #expect(records.count >= 11)
        let expected = RunEpoch.Replaced(condition: condition, sweepRun: earlier, sha256: sha256)
        try withTempRoot { root in
            for case .object(let fields) in records {
                try JSONEncoder().encode(fields["record"] ?? .null).write(
                    to: root.appending(component: RunEpoch.replacedFile))
                let read = RunEpoch.readReplaced(root, sweepRun: sweepRun)
                #expect(
                    read == (fields["read"] == .bool(true) ? [expected] : []),
                    "\(fields["name"] ?? .null)")
            }
        }
    }

    @Test func theSentencesAreTheSameOnBothEngines() throws {
        guard case .object(let notes)? = try contract()["notes"] else {
            Issue.record("the contract has no sentences")
            return
        }
        let kept = SweepDraftNotes.ownConditionKept(
            "s", concept: "fear", layer: 2, alpha: 0.2,
            standing: try condition(alpha: 0.6, from: nil))
        #expect(notes["ownConditionKept"] == .string(kept))
        for (held, key) in [(false, "earlierChoiceStands"), (true, "earlierChoiceStandsHeld")] {
            let stands = SweepDraftNotes.earlierChoiceStands(
                concept: "fear", standing: try condition(), sweepRun: Self.second, held: held)
            #expect(notes[key] == .string(stands))
        }
    }

    // MARK: - what a sweep writes

    /// A condition a person declared stays, at the winner's strength and at
    /// another; the sweep reports its winner, and promoting from the sweep is
    /// not refused, since the sweep changed nothing.
    @Test(arguments: [0.2, 0.6]) func aConditionAPersonDeclaredStays(alpha: Double) throws {
        try withTempRoot { root in
            let before = draft([try condition(alpha: alpha, from: nil)])
            let directory = try run(Self.second, snapshot: before, under: root)
            var after = before
            try SweepDraftNotes.project(
                try condition(from: Self.second), into: &after, runDirectory: directory)
            #expect(after == before)
            let record = directory.appending(component: RunEpoch.replacedFile)
            #expect(!FileManager.default.fileExists(atPath: record.path))
            let notes = SweepDraftNotes.notes(
                for: after, recommendations: ["fear": .selected(try provenance(Self.second))],
                sweepRun: Self.second)
            #expect(notes.count == 1)
            #expect(notes.first?.contains("the draft kept your own condition") == true)
            #expect(refusal(after, directory) == nil)
        }
    }

    /// An earlier sweep's projection is replaced and recorded, and promoting
    /// from the second sweep is not refused for it.
    @Test func anEarlierSweepsConditionIsReplacedAndRecorded() throws {
        try withTempRoot { root in
            let before = draft([try condition()])
            let directory = try run(Self.second, snapshot: before, under: root)
            var after = before
            try SweepDraftNotes.project(
                try condition(alpha: 0.4, from: Self.second), into: &after,
                runDirectory: directory)
            #expect(after.conditions.map(\.selection?.sweepRun) == [Self.second])
            #expect(RunEpoch.readReplaced(directory, sweepRun: Self.second).count == 1)
            #expect(refusal(after, directory) == nil)
            #expect(
                SweepDraftNotes.notes(
                    for: after,
                    recommendations: ["fear": .selected(try provenance(Self.second, alpha: 0.4))],
                    sweepRun: Self.second
                ).isEmpty)
        }
    }

    // MARK: - what the guard sets aside

    /// The record counts by content, and a record of any other shape counts
    /// for nothing.
    @Test func aRecordOfOtherContentCountsForNothing() throws {
        try withTempRoot { root in
            let before = draft([try condition()])
            let directory = try run(Self.second, snapshot: before, under: root)
            let live = draft([try condition(alpha: 0.4, from: Self.second)])
            try RunEpoch.recordReplaced(before.conditions, in: directory)
            #expect(refusal(live, directory) == nil)
            let entry: [String: JSONValue] = [
                "condition": .string("fear-recommended"), "sweepRun": .string(Self.first),
            ]
            let listed: [JSONValue] = [
                .number(42), .string("x"), .null, .object(entry), .array([.number(1), .null]),
                .array([.object(entry)]),
                .array([
                    .object(
                        entry.merging(
                            ["conditionSha256": .string(String(repeating: "f", count: 64))]
                        ) { $1 })
                ]),
            ]
            for value in listed {
                try write(
                    ["sweepRun": .string(Self.second), "replaced": value, "withdrawn": value],
                    to: directory.appending(component: RunEpoch.replacedFile))
                #expect(refusal(live, directory) != nil, "\(value)")
            }
        }
    }

    /// Only a sweep changes a draft's conditions: a record in, or beside, a
    /// generation run does not hide a condition removed after it ran.
    @Test func aGenerationRunNeverGetsTheException() throws {
        try withTempRoot { root in
            let executed = draft([try condition()])
            let name = "20260301T000000000-exp-s-run"
            let directory = try run(name, type: "run", snapshot: executed, under: root)
            try RunEpoch.recordReplaced(executed.conditions, in: directory)
            let forged = root.appending(components: "runs", "20990101T000000000-forged")
            try FileManager.default.createDirectory(at: forged, withIntermediateDirectories: true)
            try FileManager.default.copyItem(
                at: directory.appending(component: RunEpoch.replacedFile),
                to: forged.appending(component: RunEpoch.replacedFile))
            try write(
                ["sweepRun": .string(name)],
                to: forged.appending(component: "judgment-source.json"))
            #expect(refusal(draft([]), directory, verb: "analyze") != nil)
        }
    }

    // MARK: - an earlier choice, and nothing to run

    @Test func aLaterSweepThatChoseNothingIsSaidInTheFreezeReview() throws {
        try withTempRoot { root in
            let manifest = draft([try condition()])
            #expect(SweepDraftNotes.earlierChoiceAdvisories(for: manifest).isEmpty)
            let directory = try run(Self.second, snapshot: manifest, under: root)
            let file = directory.appending(component: "recommendations.json")
            try write(["fear": .string("awaiting judgment — packets emitted")], to: file)
            #expect(SweepDraftNotes.earlierChoiceAdvisories(for: manifest).isEmpty)
            let message = "no cell beat the baseline"
            try write(["fear": .string(message)], to: file)
            let expected = SweepDraftNotes.earlierChoiceStands(
                concept: "fear", standing: manifest.conditions[0], sweepRun: Self.second,
                held: false)
            #expect(SweepDraftNotes.earlierChoiceAdvisories(for: manifest) == [expected])
            #expect(
                SweepDraftNotes.notes(
                    for: manifest, recommendations: ["fear": .failure(message)],
                    sweepRun: Self.second) == [expected])
            // A frozen study is never re-decided.
            var frozen = manifest
            frozen.status = .frozen
            #expect(SweepDraftNotes.earlierChoiceAdvisories(for: frozen).isEmpty)
        }
    }

    /// `verify` accepts a draft with nothing to run, and explains what its
    /// run would say; the command the note names declares the winner's cell.
    @Test func verifyExplainsADraftWithNothingToRun() async throws {
        let helper = ConditionSlotLayersTests()
        try await helper.withTempRoot { root in
            try await helper.attachedDraft(root)
            let verified = await helper.invoke(["verify", "demo"])
            #expect(verified.envelope.exitCode == 0)
            let notes = (verified.envelope.advisories ?? []).filter {
                $0.code == CLIAdvisory.refusedWhenRun.rawValue
            }
            let problem = try #require(
                ExperimentStore.noMeasuredConditionsProblem(
                    try ExperimentStore.load(name: "demo")))
            #expect(notes.count == 1)
            #expect(notes.first?.detail.contains(problem) == true)
            // The commands the sweep prints, run as printed.
            let kept = SweepDraftNotes.ownConditionKept(
                "demo", concept: "french", layer: 3, alpha: 0.1234567,
                standing: .init(
                    name: "french-recommended",
                    slots: [.init(concept: "french", layer: 1, alpha: 0.5)]))
            let commands = kept.split(separator: "steerlab-cli experiment ").dropFirst().map {
                $0.prefix { $0 != ")" }.split(separator: " ").map(String.init)
            }
            #expect(commands.map(\.first) == ["declare-condition", "promote"])
            for command in commands {
                let outcome = await helper.invoke(command)
                #expect(outcome.envelope.exitCode != 64, "\(command)")
            }
            let slot = try ExperimentStore.load(name: "demo").conditions.first?.slots.first
            #expect(slot?.layer == 3 && slot?.alpha == 0.1234567)
            let after = await helper.invoke(["verify", "demo"])
            #expect(
                !(after.envelope.advisories ?? []).contains {
                    $0.code == CLIAdvisory.refusedWhenRun.rawValue
                })
        }
    }
}
