import Foundation
import Testing

@testable import ExperimentKit

/// Promotion from a deferred (client-judged) sweep on the Mac, and the note
/// for a sweep that is not the concept's most recent. The shared cases are
/// `Tests/Fixtures/cross-engine/deferred-sweep-promotion.json`; the server
/// twin is `test_deferred_sweep_promotion_cross_engine.py`. The whole
/// promotion is in `SweepPromotionTests`.
@Suite(.serialized) struct DeferredSweepPromotionTests {

    private struct Contract: Decodable {
        struct Cell: Decodable { var layer: Int; var alpha: Double }
        struct Expect: Decodable {
            var outcome: String
            var message: String?
            var judgmentRun: String?
            var reason: String?
            var winningCell: Cell?
            var byHand: String?
            var note: String?
            var condition: String?
        }
        struct Case: Decodable { var label: String; var files: [String: String]; var expect: Expect }
        struct Note: Decodable { var label: String; var files: [String: String]; var note: String? }
        var experiment: String
        var concept: String
        var sweepRun: String
        var cases: [Case]
        var notes: [Note]
    }

    private func contract() throws -> Contract {
        try JSONDecoder().decode(
            Contract.self,
            from: Data(
                contentsOf: CodeResources.compiledCheckoutPath.appending(
                    components: "Tests", "Fixtures", "cross-engine",
                    "deferred-sweep-promotion.json")))
    }

    private func withRuns(_ files: [String: String], _ body: () throws -> Void) throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "deferred-sweep") { _ in
            for (relative, text) in files {
                let url = ExperimentStore.runsDirectory.appending(path: relative)
                try FileManager.default.createDirectory(
                    at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data(text.utf8).write(to: url)
            }
            try body()
        }
    }

    @Test func aCompletionIsReadAsTheContractSays() throws {
        let contract = try contract()
        #expect(contract.cases.count >= 26)
        for entry in contract.cases {
            try withRuns(entry.files) {
                let own = try #require(
                    try SweepRunCatalog.load(
                        directory: ExperimentStore.runsDirectory.appending(
                            component: contract.sweepRun)
                    ).recommendations[contract.concept])
                func settle(byHand: Bool) throws
                    -> (entry: SweepRunCatalog.Recommendation, judged: AgentPromotion.JudgedEntry?)
                {
                    try AgentPromotion.settledEntry(
                        experiment: contract.experiment, concept: contract.concept,
                        sweepRun: contract.sweepRun, entry: own, byHand: byHand, pinned: false)
                }
                func note() -> String? {
                    AgentPromotion.duplicatesNote(
                        experiment: contract.experiment, sweepRun: contract.sweepRun)
                }
                if entry.expect.outcome == "refused" {
                    do {
                        _ = try settle(byHand: false)
                        Issue.record("\(entry.label): must be refused")
                    } catch let error as ExperimentError {
                        #expect(error.reason == entry.expect.message, "\(entry.label)")
                        #expect(
                            error.lifecycleRefusal?.gate == .promotionEvidence, "\(entry.label)")
                    }
                    let byHand = try settle(byHand: true)
                    #expect(byHand.judged == nil, "\(entry.label)")
                    guard case .failure(let said) = byHand.entry else {
                        Issue.record("\(entry.label): by hand claims a selection")
                        return
                    }
                    guard let words = entry.expect.byHand else {
                        #expect(said.hasPrefix(AgentPromotion.awaitingJudgment), "\(entry.label)")
                        return
                    }
                    // Accepted judgments that disagree: the certificate's
                    // words, the note, and what a draft condition from this
                    // sweep is told.
                    #expect(said == words, "\(entry.label)")
                    #expect(note() == entry.expect.note, "\(entry.label)")
                    let selection = JSONValue.object([
                        "sweepRun": .string(contract.sweepRun),
                        "devAnswers": .object(["answered": .number(1)]),
                    ])
                    #expect(
                        HeldSweepConditions.conditionOutcome(
                            selection: selection, concept: contract.concept) == .conflicting,
                        "\(entry.label)")
                    let finding = HeldSweepConditions.Finding(
                        condition: "\(contract.concept)-recommended", concept: contract.concept,
                        layer: 2, alpha: 0.4, sweepRun: contract.sweepRun, outcome: .conflicting,
                        conflict: HeldSweepConditions.judgmentConflict(
                            selection: selection, concept: contract.concept))
                    #expect(
                        HeldSweepConditions.heldSentence(finding) == entry.expect.condition,
                        "\(entry.label)")
                    return
                }
                #expect(note() == entry.expect.note, "\(entry.label)")
                let settled = try settle(byHand: false)
                #expect(settled.judged?.judgmentRun == entry.expect.judgmentRun, "\(entry.label)")
                switch settled.entry {
                case .failure(let reason):
                    #expect(entry.expect.outcome == "nothing", "\(entry.label)")
                    #expect(reason == entry.expect.reason, "\(entry.label)")
                case .selected(let selection):
                    #expect(entry.expect.outcome == "selected", "\(entry.label)")
                    #expect(selection.winningCell.layer == entry.expect.winningCell?.layer)
                    #expect(selection.winningCell.alpha == entry.expect.winningCell?.alpha)
                }
            }
        }
    }

    @Test func theNoteIsTheContracts() throws {
        let contract = try contract()
        #expect(contract.notes.count >= 11)
        for entry in contract.notes {
            try withRuns(entry.files) {
                #expect(
                    AgentPromotion.newerSweepNote(
                        experiment: contract.experiment, concept: contract.concept,
                        usedRun: contract.sweepRun) == entry.note, "\(entry.label)")
            }
        }
    }
}
