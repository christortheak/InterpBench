import Foundation
import Testing

@testable import ExperimentKit

/// E2 — everything a sweep's surface needs, resolved in one place.
struct SweepPanelModelTests {

    private func spec(
        fractions: [Double] = [0.5, 0.7],
        alphas: [Double] = [0.05, 0.1],
        margin: Double? = nil
    ) -> ExperimentManifest.SweepSpec {
        var spec = ExperimentManifest.SweepSpec(
            layerFractions: fractions, alphas: alphas,
            devPromptsFile: "prompts/dev/dev.jsonl",
            batteryFile: "prompts/batteries/basic.jsonl", maxTokens: 64)
        spec.selection = .init(
            objective: .init(metric: "markerDensity"),
            constraints: .init(capabilityTolerance: 0.15, coherenceFloor: 0.45),
            controls: margin.map { .init(matchedNormRandomMargin: $0) })
        return spec
    }

    private func resolved(
        fractions: [Double] = [0.5, 0.7], alphas: [Double] = [0.05, 0.1],
        margin: Double? = nil, layerCount: Int? = 62
    ) throws -> SweepPanelModel.Resolved {
        let s = spec(fractions: fractions, alphas: alphas, margin: margin)
        return SweepPanelModel.resolve(
            spec: s, criterion: try SweepSelectionRule.resolve(s.selection),
            layerCount: layerCount, files: [])
    }

    @Test func fractionsResolveToLayerIndicesWithoutLoadingAModel() throws {
        // Requiring a 27B load to answer "what is 0.7 of this network?" is
        // the reason that question went unanswered.
        let grid = try resolved()
        #expect(grid.layers == [31, 43])
        #expect(grid.cellCount == 4)
        #expect(grid.gridSummary.contains("layers 31, 43 of 62"))
    }

    @Test func anUnknownLayerCountSaysSoRatherThanGuessing() throws {
        let grid = try resolved(layerCount: nil)
        #expect(grid.layers.isEmpty)
        #expect(grid.gridSummary.contains("layer indices unknown"))
        #expect(grid.gridSummary.contains("no cached layer count"))
    }

    @Test func collidingFractionsAreCountedAndNamed() throws {
        // A grid of "three depths" that is really two is a silently smaller
        // sweep.
        let grid = try resolved(fractions: [0.5, 0.505, 0.7], layerCount: 62)
        #expect(grid.layers == [31, 43])
        #expect(grid.collapsedFractions == 1)
        #expect(grid.gridSummary.contains("collapsed"))
    }

    @Test func anAbsentControlIsStatedNotLeftBlank() throws {
        // An empty field and "no control declared" look identical and mean
        // very different things.
        let without = try resolved(margin: nil)
        #expect(without.control == .absent)
        #expect(without.control.detail.contains("NO matched-norm random control"))
        #expect(without.control.detail.contains("unmeasured"))

        let with = try resolved(margin: 0.02)
        #expect(with.control.isDeclared)
        #expect(with.control.detail.contains("0.02"))
    }

    @Test func aMissingInstrumentFileIsAFactNotAnError() {
        let file = SweepPanelModel.inspect(
            label: "dev prompts", path: "prompts/dev/never-authored.jsonl",
            pinnedHash: nil)
        #expect(!file.exists)
        #expect(file.detail.contains("MISSING"))
        #expect(file.detail.contains("refuses at start"))
    }

    @Test func aDriftedPinIsCalledOut() {
        var file = SweepPanelModel.InstrumentFile(
            label: "dev prompts", declaredPath: "p", resolvedPath: "/p",
            exists: true, rowCount: 30, sha256: String(repeating: "a", count: 64),
            pinnedHash: String(repeating: "b", count: 64))
        #expect(file.drifted)
        #expect(file.detail.contains("DRIFTED"))
        file.pinnedHash = file.sha256
        #expect(!file.drifted)
        #expect(file.detail.contains("pinned"))
    }

    @Test func choicePromptsAreListedOnlyWhenTheObjectiveReadsThem() {
        var s = spec()
        s.selection = .init(
            objective: .init(
                metric: "logprobShift",
                choicePromptsFile: "prompts/dev/choices.jsonl"))
        let withChoices = SweepPanelModel.declaredFiles(
            spec: s, objective: "logprobShift")
        #expect(withChoices.count == 3)
        #expect(withChoices.contains { $0.label == "choice prompts" })
        // A markerDensity sweep never opens it, so listing it would imply a
        // dependency that does not exist.
        let without = SweepPanelModel.declaredFiles(
            spec: s, objective: "markerDensity")
        #expect(without.count == 2)
    }
}

/// E3 — a sweep run's grid, arranged for display.
struct SweepGridPresentationTests {

    private func row(
        _ layer: Int, _ alpha: Double, objective: Double?,
        distinct2: Double = 0.9, battery: Double = 0.9
    ) -> SweepRunCatalog.Row {
        SweepRunCatalog.Row(
            concept: "pw", layer: layer, alpha: alpha, markerDensity: 0,
            distinct2: distinct2, batteryAccuracy: battery, objective: objective)
    }

    private var baseline: SweepRunCatalog.Row {
        SweepRunCatalog.Row(
            concept: "pw", layer: -1, alpha: 0, markerDensity: 0,
            distinct2: 0.99, batteryAccuracy: 0.9, objective: 0)
    }

    @Test func constraintFailuresAreStruckThroughNotHidden() {
        // Hiding a measured cell misrepresents the sweep; showing it plain
        // misrepresents the result.
        let rows = [
            baseline,
            row(31, 0.05, objective: 0.4),
            row(41, 0.05, objective: 0.9, distinct2: 0.1),  // fails the floor
        ]
        let grid = SweepGridPresentation.grid(
            concept: "pw", rows: rows, recommendation: nil)
        let failed = grid.cell(layer: 41, alpha: 0.05)
        #expect(failed?.state == .failedConstraint)
        #expect(failed?.isStruckThrough == true)
        // Not shaded: a cell that can never be selected must not read as a
        // contender, and its score must not set the colour range.
        #expect(failed?.intensity == nil)
        #expect(grid.cell(layer: 31, alpha: 0.05)?.intensity != nil)
    }

    @Test func theRampSpansOnlyEligibleCells() {
        let rows = [
            baseline,
            row(31, 0.05, objective: 0.1),
            row(31, 0.1, objective: 0.2),
            row(41, 0.05, objective: 99, distinct2: 0.0),  // ineligible outlier
        ]
        let grid = SweepGridPresentation.grid(
            concept: "pw", rows: rows, recommendation: nil)
        // The ineligible 99 must not wash out the two real cells.
        #expect(grid.cell(layer: 31, alpha: 0.05)?.intensity == 0.0)
        #expect(grid.cell(layer: 31, alpha: 0.1)?.intensity == 1.0)
    }

    @Test func aSweepThatSelectedNothingReportsTheReasonAsAResult() {
        // The practicalwisdom case: a sweep with no winner is a RESULT, not
        // an empty grid.
        let grid = SweepGridPresentation.grid(
            concept: "pw", rows: [baseline, row(31, 0.05, objective: -0.35)],
            recommendation: .failure("no eligible cell beat the baseline"))
        #expect(grid.outcome == .noRecommendation(reason: "no eligible cell beat the baseline"))
        #expect(grid.outcome.detail.contains("no cell was selected"))
    }

    @Test func anAbsentControlIsStatedOnTheResult() {
        let grid = SweepGridPresentation.grid(
            concept: "pw", rows: [baseline, row(31, 0.05, objective: 0.4)],
            recommendation: nil)
        #expect(grid.control == .absent)
        #expect(grid.control.detail.contains("unmeasured"))
        #expect(grid.control.detail.contains("any direction of its size"))
    }

    // MARK: answered counts (a sweep whose generations reason)

    private static let answersJSON = #"""
        {"schema": 1, "concepts": {"pw": {
          "baseline": {"answeredDevGenerations": 3, "devGenerations": 4},
          "cells": [
            {"layer": 31, "alpha": 0.05, "answeredDevGenerations": 2, "devGenerations": 4},
            {"layer": 31, "alpha": 0.1, "answeredDevGenerations": 0, "devGenerations": 4},
            {"layer": 41, "alpha": 0.05, "answeredDevGenerations": 4, "devGenerations": 4}],
          "excludedUnanswered": [{"layer": 31, "alpha": 0.1}]}}}
        """#

    @Test func aCellThatNeverAnsweredIsNotEligibleAndSaysWhy() throws {
        let answers = try #require(
            SweepRunCatalog.parseAnswers(Data(Self.answersJSON.utf8))["pw"])
        let rows = [
            baseline,
            row(31, 0.05, objective: 0.4),
            row(31, 0.1, objective: 0.9),  // the best score, and no answer
            row(41, 0.05, objective: 0.2),
        ]
        let grid = SweepGridPresentation.grid(
            concept: "pw", rows: rows, recommendation: nil, answers: answers)
        let silent = try #require(grid.cell(layer: 31, alpha: 0.1))
        #expect(silent.state == .unanswered)
        #expect(silent.isStruckThrough)
        #expect(silent.intensity == nil)
        #expect(
            silent.answerDetail
                == "wrote no answer in any of its 4 development generation(s), so it "
                + "cannot be selected")
        // A partly answered cell stays eligible and says how many answered.
        let partly = try #require(grid.cell(layer: 31, alpha: 0.05))
        #expect(partly.state == .pass)
        #expect(partly.answerDetail == "answered in 2 of 4 development generations")
        #expect(grid.cell(layer: 41, alpha: 0.05)?.answerDetail == nil)
        // The ramp spans the eligible cells only.
        #expect(partly.intensity == 1.0)
        #expect(grid.cell(layer: 41, alpha: 0.05)?.intensity == 0.0)
        #expect(grid.baselineAnswers == .init(answered: 3, generations: 4))
        #expect(grid.answerNotes == ["the baseline answered in 3 of 4 development generations"])
    }

    @Test func aBaselineThatNeverAnsweredSaysNothingCanBeSelected() throws {
        let text = Self.answersJSON.replacingOccurrences(
            of: #""answeredDevGenerations": 3"#, with: #""answeredDevGenerations": 0"#)
        let answers = try #require(SweepRunCatalog.parseAnswers(Data(text.utf8))["pw"])
        let grid = SweepGridPresentation.grid(
            concept: "pw", rows: [baseline, row(31, 0.05, objective: 0.4)],
            recommendation: .failure("no cell is selected"), answers: answers)
        #expect(grid.answerNotes == [
            "the baseline wrote no answer in any of its 4 development generation(s), so the "
                + "comparison has no reference and no cell can be selected"
        ])
    }

    /// A cell judged on no pairs has no value: `sweep.csv` leaves its
    /// `objective` empty, which reads as no value (never zero).
    @Test func anEmptyObjectiveIsNoValue() throws {
        let rows = try SweepRunCatalog.parseCSV(
            "concept,layer,alpha,markerDensity,distinct2,batteryAccuracy,objective\n"
                + "pw,-1,0,0.1,0.9,0.9,0.5\n"
                + "pw,31,0.05,0.2,0.9,0.9,\n"
                + "pw,31,0.1,0.2,0.9,0.9,0\n")
        #expect(rows.count == 3)
        #expect(rows[1].objective == nil)
        #expect(rows[2].objective == 0)
    }

    private static let judgedAnswersJSON = #"""
        {"schema": 1, "concepts": {"pw": {
          "baseline": {"answeredDevGenerations": 1, "devGenerations": 4},
          "cells": [
            {"layer": 31, "alpha": 0.05, "answeredDevGenerations": 4, "devGenerations": 4,
             "judgeScoredPairs": 0},
            {"layer": 41, "alpha": 0.05, "answeredDevGenerations": 4, "devGenerations": 4,
             "judgeScoredPairs": 1},
            {"layer": 41, "alpha": 0.1, "answeredDevGenerations": 4, "devGenerations": 4,
             "judgeScoredPairs": 1}],
          "excludedUnanswered": []}}}
        """#

    /// A cell of an inline judgeScore sweep that reasons, judged on no pairs
    /// (its count is 0, or its objective is empty), has no value: it cannot
    /// win, stays out of the colour range, and says why. Python twin:
    /// `sweep_selection.cell_eligible` (a cell needs a value).
    @Test func aCellJudgedOnNoPairsCannotWinAndSaysSo() throws {
        let answers = try #require(
            SweepRunCatalog.parseAnswers(Data(Self.judgedAnswersJSON.utf8))["pw"])
        #expect(answers.counts(layer: 31, alpha: 0.05)?.judgeScoredPairs == 0)
        #expect(answers.counts(layer: 41, alpha: 0.05)?.judgeScoredPairs == 1)
        let rows = [
            baseline,
            row(31, 0.05, objective: nil),  // judged on no pairs
            row(31, 0.1, objective: nil),  // no counts, and no value on a judged sweep
            row(41, 0.05, objective: 0.5),
            row(41, 0.1, objective: 1.0),
        ]
        let grid = SweepGridPresentation.grid(
            concept: "pw", rows: rows, recommendation: .failure("none"), answers: answers)
        let detail =
            "judged on no pairs (the baseline answered no development prompt), so it has "
            + "no judgeScore and cannot be selected"
        for (layer, alpha) in [(31, 0.05), (31, 0.1)] {
            let cell = try #require(grid.cell(layer: layer, alpha: alpha))
            #expect(cell.state == .unjudged, "L\(layer) α\(alpha)")
            #expect(cell.isStruckThrough)
            #expect(cell.intensity == nil)
            #expect(cell.answerDetail == detail)
        }
        // The ramp spans the judged cells only.
        #expect(grid.cell(layer: 41, alpha: 0.05)?.state == .pass)
        #expect(grid.cell(layer: 41, alpha: 0.05)?.intensity == 0.0)
        #expect(grid.cell(layer: 41, alpha: 0.1)?.intensity == 1.0)
        // The state rule itself, under a declared judgeScore criterion.
        let criterion = SweepRunCatalog.displayCriterion(
            .init(objective: .init(metric: "judgeScore")))
        #expect(
            SweepRunCatalog.cellState(
                row: rows[1], baseline: baseline, criterion: criterion, winner: nil,
                answers: answers) == .unjudged)
        // A count that is not a count is no count; the cell is still read.
        let odd = Self.judgedAnswersJSON.replacingOccurrences(
            of: #""judgeScoredPairs": 0"#, with: #""judgeScoredPairs": "none""#)
        let read = try #require(SweepRunCatalog.parseAnswers(Data(odd.utf8))["pw"])
        #expect(read.counts(layer: 31, alpha: 0.05)?.judgeScoredPairs == nil)
        #expect(read.counts(layer: 31, alpha: 0.05)?.answered == 4)
    }

    /// A sweep that does not reason marks no cell as judged on no pairs,
    /// whatever its objective column holds.
    @Test func aSweepThatDoesNotReasonMarksNoCellUnjudged() {
        let grid = SweepGridPresentation.grid(
            concept: "pw", rows: [baseline, row(31, 0.05, objective: nil)],
            recommendation: nil)
        #expect(grid.cell(layer: 31, alpha: 0.05)?.state == .pass)
    }

    @Test func aSweepThatDoesNotReasonShowsNoCounts() {
        let grid = SweepGridPresentation.grid(
            concept: "pw", rows: [baseline, row(31, 0.05, objective: 0.4)],
            recommendation: nil)
        #expect(grid.cells.allSatisfy { $0.answerDetail == nil && $0.answers == nil })
        #expect(grid.baselineAnswers == nil)
        #expect(grid.answerNotes.isEmpty)
        #expect(grid.driftNote == nil)
    }

    @Test func theAnswersFileIsReadWhereverTheRunIsAndToleratedWhenOdd() throws {
        // Malformed or foreign content is no counts, never a load failure.
        for odd in [
            "not json", "[]", #"{"schema": 2, "concepts": {}}"#, #"{"schema": 1}"#,
            #"{"schema": 1, "concepts": {"pw": 3}}"#,
            #"{"schema": 1, "concepts": {"pw": {"cells": [{"layer": "x"}], "baseline": 3}}}"#,
        ] {
            let parsed = SweepRunCatalog.parseAnswers(Data(odd.utf8))
            #expect(parsed.values.allSatisfy { $0.cells.isEmpty && $0.baseline == nil }, "\(odd)")
        }
        let csv = "concept,layer,alpha,markerDensity,distinct2,batteryAccuracy\n"
            + "pw,-1,0,0,0.99,0.9\npw,31,0.1,0,0.9,0.9\n"
        // A selection block that carries a reasoning sweep's evidence decodes.
        let recommendations = Data(
            #"""
            {"pw": {"sweepRun": "r", "criterion": {"objective": {"metric": "markerDensity"}},
                    "devPromptsHash": "d", "winningCell": {"layer": 31, "alpha": 0.05},
                    "metrics": {"markerDensity": 0.4},
                    "devAnswers": {"answered": 2, "generations": 4},
                    "baselineDevAnswers": {"answered": 3, "generations": 4},
                    "excludedUnanswered": [{"layer": 31, "alpha": 0.1}],
                    "generationDriftAtContinuation": [],
                    "generationDriftNote": "This sweep's cells ran under x."}}
            """#.utf8)
        let local = FileManager.default.temporaryDirectory
            .appending(component: "sweep-answers-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: local, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: local) }
        try Data(csv.utf8).write(to: local.appending(component: "sweep.csv"))
        try recommendations.write(to: local.appending(component: "recommendations.json"))
        // Absent: no counts.
        #expect(try SweepRunCatalog.load(directory: local).answers.isEmpty)
        try Data("{".utf8).write(to: local.appending(component: SweepRunCatalog.answersFile))
        #expect(try SweepRunCatalog.load(directory: local).answers.isEmpty)
        try Data(Self.answersJSON.utf8).write(
            to: local.appending(component: SweepRunCatalog.answersFile))
        let run = try SweepRunCatalog.load(directory: local)
        #expect(run.answers["pw"]?.baseline == .init(answered: 3, generations: 4))
        #expect(run.driftNotes["pw"] == "This sweep's cells ran under x.")
        if case .selected = run.recommendations["pw"] {} else {
            Issue.record("the selection block must decode")
        }
        let remote = try SweepRunCatalog.remoteSweepRun(
            runPath: "/srv/runs/r", csvText: csv, recommendationsData: recommendations,
            answersData: Data(Self.answersJSON.utf8))
        #expect(remote.answers == run.answers)
        #expect(remote.driftNotes == run.driftNotes)
        let grid = SweepGridPresentation.grid(
            concept: "pw", rows: run.rows, recommendation: run.recommendations["pw"],
            answers: run.answers["pw"], driftNote: run.driftNotes["pw"])
        #expect(grid.driftNote == "This sweep's cells ran under x.")
    }

    @Test func theBaselineIsShownSeparatelyFromTheGrid() {
        let grid = SweepGridPresentation.grid(
            concept: "pw", rows: [baseline, row(31, 0.05, objective: 0.4)],
            recommendation: nil)
        // The no-injection anchor is not a candidate cell.
        #expect(grid.baseline?.state == .baseline)
        #expect(grid.layers == [31])
        #expect(grid.cells.count == 1)
    }
}
