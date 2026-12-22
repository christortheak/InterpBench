import Foundation
import Testing

@testable import ExperimentKit

/// `experiment pin-revision` on this command line.
///
/// The verb replaces the model revision a draft names. Before it existed,
/// only `create --revision` and the app's Model Revision row could set one,
/// and two printed repairs named commands this command line could not run:
/// the lens-readout refusal named `pin-revision`, which answered
/// `unknownVerb`, and freeze's `revision` gate named `create --revision`,
/// which refuses a study that already exists.
///
/// Python twin: `Server/tests/test_pin_revision_sets_the_revision.py`. The
/// two clients print the same sentence and the same payload keys.
///
/// Each test runs the command and then reads the study from disk. A test of
/// a printed repair runs the repair as printed and then asks the gate again.
///
/// Serialized and holding `ExperimentRootOverrideLock`: `rootOverride` is a
/// process-global seam shared with every other lifecycle suite.
@Suite(.serialized) struct PinRevisionVerbTests {

    static let commitA = "0123456789abcdef0123456789abcdef01234567"
    static let commitB = "89abcdef0123456789abcdef0123456789abcdef"

    // MARK: Harness

    func withTempRoot<T>(_ body: (URL) async throws -> T) async rethrows -> T {
        ExperimentRootOverrideLock.acquire()
        let temp = FileManager.default.temporaryDirectory
            .appending(component: "pin-revision-verb-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        WorkspaceRoot.programmaticOverride = temp
        ExperimentStore.rootOverride = temp
        defer {
            ExperimentStore.rootOverride = nil
            WorkspaceRoot.programmaticOverride = nil
            try? FileManager.default.removeItem(at: temp)
            ExperimentRootOverrideLock.release()
        }
        return try await body(temp)
    }

    @discardableResult
    func draft(_ revision: String?, name: String = "demo") throws -> ExperimentManifest {
        try ExperimentStore.create(
            name: name, description: "", modelID: "test/model", modelRevision: revision)
    }

    func invoke(_ args: [String]) async -> ExperimentCLIOutcome {
        await ExperimentCLIRunner(sink: .discarding).run(namespace: "experiment", args)
    }

    func revision(_ name: String = "demo") throws -> String? {
        try ExperimentStore.load(name: name).modelRevision
    }

    /// The `revision` gate's answer for the study on disk, or nil when it
    /// passes. The same table freeze evaluates.
    func revisionGate(_ name: String = "demo") throws -> ExperimentStore.FreezeGateOutcome? {
        let manifest = try ExperimentStore.load(name: name)
        return ExperimentStore.freezeGateTable(name: name, autoCommit: false)
            .lazy.filter { $0.gate == .revision }
            .compactMap { $0.evaluate(manifest) }.first
    }

    /// Runs a printed `steerlab-cli experiment …` command, with a commit in
    /// place of its `<commit>` placeholder.
    func runPrinted(_ command: String, commit: String) async -> ExperimentCLIOutcome {
        let words = command.replacingOccurrences(of: "<commit>", with: commit)
            .split(separator: " ").map(String.init)
        #expect(Array(words.prefix(2)) == ["steerlab-cli", "experiment"])
        return await invoke(Array(words.dropFirst(2)))
    }

    // MARK: - What the verb writes

    @Test func aBranchIsReplacedByTheCommit() async throws {
        try await withTempRoot { _ in
            try draft("main")
            let outcome = await invoke(["pin-revision", "demo", Self.commitA])
            #expect(outcome.envelope.exitCode == 0)
            #expect(outcome.envelope.changed)
            #expect(try revision() == Self.commitA)
            #expect(
                outcome.envelope.message
                    == "'demo' pins model revision \(Self.commitA); it was main")
            #expect(outcome.envelope.result?["experiment"] == .string("demo"))
            #expect(outcome.envelope.result?["modelRevision"] == .string(Self.commitA))
            #expect(outcome.envelope.result?["previousModelRevision"] == .string("main"))
        }
    }

    @Test func oneCommitIsReplacedByAnotherAndNothingElseMoves() async throws {
        try await withTempRoot { _ in
            try draft(Self.commitA)
            var before = try ExperimentStore.load(name: "demo")
            let outcome = await invoke(["pin-revision", "demo", Self.commitB])
            #expect(outcome.envelope.exitCode == 0)
            let after = try ExperimentStore.load(name: "demo")
            #expect(after.modelRevision == Self.commitB)
            before.modelRevision = Self.commitB
            #expect(before == after)
            #expect(after.status == .draft)
        }
    }

    @Test func theSameRevisionReportsNoChange() async throws {
        try await withTempRoot { _ in
            try draft(Self.commitA)
            let outcome = await invoke(["pin-revision", "demo", " \(Self.commitA) "])
            #expect(outcome.envelope.exitCode == 0)
            #expect(!outcome.envelope.changed)
            #expect(try revision() == Self.commitA)
            #expect(outcome.envelope.message == "'demo' pins model revision \(Self.commitA)")
        }
    }

    @Test func anUnpinnedStudyIsPinned() async throws {
        try await withTempRoot { _ in
            try draft(nil)
            let outcome = await invoke(["pin-revision", "demo", Self.commitA])
            #expect(outcome.envelope.exitCode == 0)
            #expect(outcome.envelope.changed)
            #expect(try revision() == Self.commitA)
            #expect(outcome.envelope.result?["previousModelRevision"] == .null)
        }
    }

    @Test func anEmptyRevisionClearsThePin() async throws {
        try await withTempRoot { _ in
            try draft(Self.commitA)
            let outcome = await invoke(["pin-revision", "demo", ""])
            #expect(outcome.envelope.exitCode == 0)
            #expect(outcome.envelope.changed)
            #expect(try revision() == nil)
            #expect(
                outcome.envelope.message
                    == "'demo' pins no model revision; it was \(Self.commitA)")
            #expect(outcome.envelope.result?["modelRevision"] == .null)
        }
    }

    @Test func aBranchIsTakenAndTheAnswerSaysFreezeRefusesIt() async throws {
        try await withTempRoot { _ in
            try draft(Self.commitA)
            let outcome = await invoke(["pin-revision", "demo", "main"])
            #expect(outcome.envelope.exitCode == 0)
            #expect(try revision() == "main")
            #expect(outcome.envelope.message.contains("freeze refuses"))
        }
    }

    // MARK: - What it refuses

    @Test func aFrozenStudyIsRefusedAndKeepsItsRevision() async throws {
        try await withTempRoot { root in
            try draft(Self.commitA)
            let url = root.appending(path: "experiments/demo/experiment.json")
            var object = try #require(
                JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
            object["status"] = "frozen"
            try JSONSerialization.data(withJSONObject: object).write(to: url)
            // The same revision too: a frozen study is refused whatever the
            // value, so the answer never reads as "nothing to do".
            for value in [Self.commitB, Self.commitA] {
                let outcome = await invoke(["pin-revision", "demo", value])
                #expect(outcome.envelope.exitCode == 65)
                #expect(
                    outcome.envelope.error?.gate == LifecycleGate.statusImmutable.rawValue)
                #expect(outcome.envelope.error?.repairAction.contains("duplicate demo") == true)
            }
            let kept = try #require(
                JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
            #expect(kept["modelRevision"] as? String == Self.commitA)
        }
    }

    @Test func aMissingStudyIsNotFound() async {
        await withTempRoot { _ in
            let outcome = await invoke(["pin-revision", "absent", Self.commitA])
            #expect(outcome.envelope.exitCode == 66)
        }
    }

    @Test func aMissingRevisionIsAUsageError() async throws {
        try await withTempRoot { _ in
            try draft(Self.commitA)
            let outcome = await invoke(["pin-revision", "demo"])
            #expect(outcome.envelope.exitCode == 64)
            #expect(outcome.envelope.error?.code == "usage")
            #expect(
                outcome.envelope.error?.reason.contains(
                    "usage: experiment pin-revision <name> <revision>") == true)
            #expect(try revision() == Self.commitA)
        }
    }

    @Test func theVerbIsListedAndRegisteredAsADraftEdit() throws {
        #expect(
            ExperimentCLIParser.specs.contains {
                $0.namespace == "experiment" && $0.verb == "pin-revision"
            })
        let frozenRefusal = try #require(
            RefusalSiteRegistry.sites.first { $0.gate == .statusImmutable })
        #expect(frozenRefusal.verbs.contains("experiment pin-revision"))
    }

    // MARK: - The repairs that name it, run as printed

    @Test func theRepairFreezePrintsForAStudyOnABranchWorks() async throws {
        try await withTempRoot { _ in
            try draft("main")
            let refused = try #require(try revisionGate())
            #expect(
                refused.repairAction
                    == "steerlab-cli experiment pin-revision demo <commit>  (the full "
                    + "commit id, in place of 'main'), or freeze --force")
            let printed = "steerlab-cli experiment pin-revision demo <commit>"
            #expect(refused.repairAction.hasPrefix(printed))
            let outcome = await runPrinted(printed, commit: Self.commitA)
            #expect(outcome.envelope.exitCode == 0)
            #expect(try revision() == Self.commitA)
            #expect(try revisionGate() == nil)
        }
    }

    @Test func theRepairFreezePrintsForAnUnpinnedStudyWorks() async throws {
        try await withTempRoot { _ in
            try draft(nil)
            let refused = try #require(try revisionGate())
            let printed = "steerlab-cli experiment pin-revision demo <commit>"
            #expect(refused.repairAction.hasPrefix(printed + ", load the model once"))
            // `create` refuses a name that is taken, which is the study
            // being frozen.
            #expect(!refused.repairAction.contains("create"))
            #expect(!refused.refusal.contains("create with"))
            let outcome = await runPrinted(printed, commit: Self.commitA)
            #expect(outcome.envelope.exitCode == 0)
            #expect(try revisionGate() == nil)
        }
    }

    /// The same refusal through the freeze verb itself, as a researcher
    /// meets it: the envelope carries the repair, and running it removes the
    /// gate from the list freeze reports.
    @Test func freezeItselfPrintsTheRepairForAStudyOnABranch() async throws {
        try await withTempRoot { root in
            try draft("main")
            let concept = root.appending(path: "prompts/concepts/french")
            try FileManager.default.createDirectory(
                at: concept, withIntermediateDirectories: true)
            try Data("{\"text\": \"bonjour\"}\n".utf8)
                .write(to: concept.appending(path: "positive.jsonl"))
            try Data("{\"text\": \"hello\"}\n".utf8)
                .write(to: concept.appending(path: "negative.jsonl"))
            let attached = await invoke(["attach", "demo", "french"])
            try #require(attached.envelope.exitCode == 0, "\(attached.envelope.message)")

            let refused = await invoke(["freeze", "demo"])
            #expect(refused.envelope.exitCode == 65)
            #expect(refused.envelope.error?.gate == FreezeGate.revision.rawValue)
            let repair = try #require(refused.envelope.error?.repairAction)
            let printed = "steerlab-cli experiment pin-revision demo <commit>"
            #expect(repair.hasPrefix(printed + "  (the full commit id, in place of 'main')"))

            let outcome = await runPrinted(printed, commit: Self.commitA)
            #expect(outcome.envelope.exitCode == 0)
            let again = await invoke(["freeze", "demo"])
            #expect(again.envelope.exitCode == 65)
            let gates = try #require(again.envelope.error?.gates)
            #expect(!gates.contains(FreezeGate.revision.rawValue))
        }
    }

    /// The study pins a commit and a local judge pins a branch. It is the
    /// same gate, and replacing the study's commit would repair nothing: the
    /// repair is the judge's own pin, and the study's revision stays.
    @Test func aJudgeOnABranchIsRepairedByItsOwnPin() async throws {
        try await withTempRoot { root in
            try draft(Self.commitA)
            let rubric = root.appending(path: "prompts/rubrics/warmth.md")
            try FileManager.default.createDirectory(
                at: rubric.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("Score warmth from 1 to 5.\n".utf8).write(to: rubric)
            let declared = await invoke([
                "pin-rubric", "demo", "prompts/rubrics/warmth.md",
                "--judges", "a:local:other/judge", "--judge-pin", "a=\(Self.commitB):bfloat16",
            ])
            try #require(declared.envelope.exitCode == 0, "\(declared.envelope.message)")
            #expect(try revisionGate() == nil)

            var manifest = try ExperimentStore.load(name: "demo")
            manifest.judges?[0].revision = "main"
            try ExperimentStore.save(manifest)

            let refused = try #require(try revisionGate())
            #expect(refused.refusal.contains("judge 'a' pins 'main'"))
            #expect(!refused.repairAction.contains("pin-revision"))
            #expect(!refused.repairAction.contains(Self.commitA))
            let printed =
                "steerlab-cli experiment pin-rubric demo prompts/rubrics/warmth.md "
                + "--judge-pin a=<commit>"
            #expect(
                refused.repairAction
                    == printed + "  (the full commit id of each judge's model, in "
                    + "place of 'main'), or freeze --force")

            let outcome = await runPrinted(printed, commit: Self.commitB)
            #expect(outcome.envelope.exitCode == 0, "\(outcome.envelope.message)")
            let after = try ExperimentStore.load(name: "demo")
            #expect(after.modelRevision == Self.commitA)
            #expect(after.judges?.first?.revision == Self.commitB)
            #expect(after.judges?.first?.dtype == "bfloat16")
            #expect(try revisionGate() == nil)
        }
    }

    /// Both at once: one step each, the study's first.
    @Test func aStudyAndAJudgeOnBranchesGetOneStepEach() async throws {
        try await withTempRoot { _ in
            var manifest = try draft("main")
            manifest.judges = [
                .init(name: "a", kind: "local", model: "other/judge",
                      revision: "v2", dtype: "bfloat16"),
            ]
            try ExperimentStore.save(manifest)
            let refused = try #require(try revisionGate())
            #expect(
                refused.repairAction
                    == "steerlab-cli experiment pin-revision demo <commit>  (the full "
                    + "commit id, in place of 'main'). steerlab-cli experiment pin-rubric "
                    + "demo <rubric-file> --judge-pin a=<commit>  (the full commit id of "
                    + "each judge's model, in place of 'v2'), or freeze --force")
        }
    }
}
