import Foundation
import Testing

@testable import ExperimentKit

/// A sweep the Python engine resumed after its files changed gives no winner,
/// on the Mac too (eleventh review, B2): the shared cases of
/// `Tests/Fixtures/cross-engine/sweep-inputs-changed.json`, and promotion over
/// a workspace that engine wrote by parking a real sweep, editing its battery,
/// and resuming it. Server twin:
/// `test_a_resumed_sweep_checks_what_it_was_scored_on.py`.
@Suite(.serialized) struct SweepInputsChangedTests {
    struct Contract: Decodable {
        struct Case: Decodable {
            struct Expect: Decodable {
                let mark: ExactJSONValue
                let note, refusal, restore: String
            }
            let label: String
            let marks: ExactJSONValue?
            let expect: Expect?
        }
        let sweepRun, concept: String
        let cases: [Case]
    }

    @Test func aMarkReadsAsTheContractSays() throws {
        let contract = try JSONDecoder().decode(
            Contract.self,
            from: Data(
                contentsOf: CodeResources.compiledCheckoutPath.appending(
                    components: "Tests", "Fixtures", "cross-engine", "sweep-inputs-changed.json")))
        #expect(contract.cases.count >= 13)
        for entry in contract.cases {
            try ExperimentRootOverrideLock.withTempRoot(prefix: "sweep-inputs") { _ in
                let run = ExperimentStore.runsDirectory.appending(component: contract.sweepRun)
                try FileManager.default.createDirectory(
                    at: run, withIntermediateDirectories: true)
                let notes: [String: ExactJSONValue] =
                    entry.marks.map { [SweepInputsChanged.notesKey: $0] } ?? [:]
                try JSONEncoder().encode(["notes": notes]).write(
                    to: run.appending(component: "config.json"))
                let found = SweepInputsChanged.read(
                    sweepRun: contract.sweepRun, concept: contract.concept)
                #expect(found?.mark == entry.expect?.mark, "\(entry.label)")
                #expect(found?.note == entry.expect?.note, "\(entry.label)")
                guard let found else { return }
                #expect(
                    SweepInputsChanged.refusal(contract.concept, contract.sweepRun, found)
                        == entry.expect?.refusal, "\(entry.label)")
                #expect(
                    SweepInputsChanged.restoreStep(found) == entry.expect?.restore,
                    "\(entry.label)")
            }
        }
    }

    private func config(_ root: URL, _ run: String) throws -> [String: ExactJSONValue] {
        guard case .object(let all) = try JSONDecoder().decode(
            ExactJSONValue.self,
            from: Data(contentsOf: root.appending(path: "runs/\(run)/config.json"))),
            case .object(let notes)? = all["notes"],
            case .object(let marks)? = notes[SweepInputsChanged.notesKey],
            case .object(let mark)? = marks["fear"]
        else { return [:] }
        return mark
    }

    private func saved(_ url: URL) throws -> [String: ExactJSONValue] {
        guard case .object(let all) = try JSONDecoder().decode(
            ExactJSONValue.self, from: Data(contentsOf: url)),
            case .object(let promotion)? = all["promotion"]
        else { return [:] }
        return promotion
    }

    @Test(arguments: [false, true])
    func onlyAPersonPromotesFromItAndTheAgentSaysSo(_ pinned: Bool) async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("inputsChanged") {
            root, built in
            var mark = try config(root, built.sweepRun)
            guard case .string(let note)? = mark.removeValue(forKey: "note"),
                case .array(let changes)? = mark["changed"], case .object(let change)? = changes.first,
                case .string(let then)? = change["then"]
            else {
                Issue.record("the sweep carries no mark")
                return
            }
            let pins = pinned ? AgentPromotion.Pins(sweepRun: built.sweepRun) : nil
            let byHand =
                pinned
                ? "in this workspace, with the Python engine's command line: steerlab-server "
                    + "experiment promote s fear --sweep-run \(built.sweepRun) "
                : "steerlab-cli experiment promote s fear "
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "s", concept: "fear", pins: pins, log: { _ in })
                Issue.record("the criterion promoted")
            } catch let error as ExperimentError {
                #expect(error.lifecycleRefusal?.gate == .promotionEvidence)
                #expect(
                    error.reason.hasPrefix(
                        "sweep run '\(built.sweepRun)' has no winner for 'fear' that the "
                            + "criterion could promote: \(note)"))
                #expect(
                    error.lifecycleRefusal?.repairAction
                        == "sweep again, so every cell is scored on one version (to score every "
                        + "cell on the original, first restore prompts/batteries/b.jsonl (sha256 "
                        + "\(then))): steerlab-cli experiment sweep s && steerlab-cli experiment "
                        + "promote s fear; or promote a cell of this sweep by hand, with your "
                        + "reason: \(byHand)--cell <layer>:<alpha> --reason \"<why this cell>\"")
            }
            #expect(ModelVariantStore.scan().isEmpty)

            var notes: [String] = []
            if pinned {
                _ = try AgentPromotion.promote(
                    experimentName: "s", concept: "fear", cell: (2, 0.4),
                    overrideReason: "it reads best", pins: pins,
                    note: { notes.append($0) }, log: { _ in })
                #expect(notes == [note])
            } else {
                // The printed command, with its two blanks filled in.
                let recorder = ExperimentCLIRecorder()
                let outcome = await ExperimentCLIRunner(sink: recorder.sink).run(
                    namespace: "experiment",
                    ["promote", "s", "fear", "--cell", "2:0.4", "--reason", "it reads best"])
                #expect(outcome.exitCode == 0, "\(recorder.standardError)")
            }
            let record = try #require(ModelVariantStore.scan().first)
            let promotion = try saved(record.url)
            #expect(promotion["promotedBy"] == .string("manualOverride"))
            #expect(promotion["sweepRun"] == .string(built.sweepRun))
            #expect(promotion["inputsChangedAtResume"] == .object(mark))
            #expect(promotion["inputsChangedAtResumeNote"] == .string(note))
        }
    }

    /// A sweep that lost its judge credential at a resume, completed from its
    /// packets (eleventh review, B3): both the concept selected before the
    /// pause and the one whose first cell was scored before it are promoted
    /// here. Server twin: `test_a_sweep_resumed_without_its_judge_completes`.
    @Test func aSweepCompletedAcrossALostCredentialIsPromoted() async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("handedOver") { _, built in
            for concept in ["fear", "calm"] {
                let record = try AgentPromotion.promote(
                    experimentName: "d", concept: concept, log: { _ in })
                let promotion = try saved(record.url)
                #expect(promotion["promotedBy"] == .string("criterion"))
                #expect(promotion["sweepRun"] == .string(built.sweepRun))
                guard case .object(let metrics)? = promotion["metrics"] else {
                    Issue.record("no metrics for \(concept)")
                    continue
                }
                #expect(metrics["judgeScore"] == .integer(1) || metrics["judgeScore"] == .number(1))
            }
        }
    }

    /// The same sweep before its packets are judged holds a winner for one
    /// concept beside "awaiting judgment" for the other. Completing it checks
    /// the draft it was swept from, so opening the run on the Mac writes
    /// nothing into the draft; once the judgment is accepted there is nothing
    /// left to write.
    @Test func aWinnerChosenBeforeThePauseWaitsForTheJudging() async throws {
        func draft(_ root: URL) throws -> Data {
            try Data(contentsOf: root.appending(path: "experiments/d/experiment.json"))
        }
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("handedOverWaiting") {
            root, built in
            let run = try SweepRunCatalog.load(
                directory: root.appending(path: "runs/\(built.sweepRun)"))
            guard case .selected? = run.recommendations["fear"] else {
                Issue.record("the sweep chose nothing for fear before the pause")
                return
            }
            #expect(AgentPromotion.isAwaitingJudgment(run.recommendations["calm"]))
            let before = try draft(root)
            let outcome = SweepConditionAdoption.adoptProjectedConditions(
                fromSweepRun: run.directory)
            #expect(outcome == .awaitingJudgment(experiment: "d", chosen: 1))
            #expect(try draft(root) == before)
            let notice = try #require(SweepConditionAdoption.notice(for: outcome))
            #expect(!notice.isWarning && notice.message.contains("awaiting judgment"))
        }
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("handedOver") { root, built in
            let before = try draft(root)
            let outcome = SweepConditionAdoption.adoptProjectedConditions(
                fromSweepRun: root.appending(path: "runs/\(built.sweepRun)"))
            #expect(outcome == .alreadyProjected(experiment: "d"))
            #expect(try draft(root) == before)
        }
    }

    @Test func filesThatWereNotRecordedAreSaidOnTheAgent() async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("inputsNotRecorded") {
            root, built in
            var notes: [String] = []
            let record = try AgentPromotion.promote(
                experimentName: "s", concept: "fear", note: { notes.append($0) }, log: { _ in })
            let promotion = try saved(record.url)
            #expect(promotion["promotedBy"] == .string("criterion"))
            guard case .object(let found) = try JSONDecoder().decode(
                ExactJSONValue.self,
                from: Data(
                    contentsOf: root.appending(
                        path: "runs/\(built.sweepRun)/recommendations.json"))),
                case .object(let block)? = found["fear"],
                case .string(let said)? = block[SweepInputsChanged.notRecordedKey]
            else {
                Issue.record("the recommendation carries no sentence")
                return
            }
            #expect(promotion[SweepInputsChanged.notRecordedKey] == .string(said))
            #expect(notes == [said])
            #expect(promotion["inputsChangedAtResume"] == nil)
        }
    }
}
