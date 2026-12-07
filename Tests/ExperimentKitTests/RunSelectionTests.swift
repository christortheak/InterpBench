import Foundation
import Testing

@testable import ExperimentKit

/// Which run of a study is read when none is named (`StudyRunName`).
///
/// Review finding (December 2026): the run writer adds `-2`, `-3`, … to a
/// folder name that is taken in the same millisecond, and the readers that
/// choose a study's newest run sorted the names as text, so `-run-10` stood
/// below `-run-2`; the server's analysis did not admit a numbered name at all
/// while its export did. These tests hold the Mac side of the repair against
/// the hand-authored contract the server suite reads too
/// (`Tests/Fixtures/cross-engine/run-selection.json`,
/// `Server/tests/test_run_selection.py`): the run a bare analyze, evaluate,
/// or rescore reads, the order of the results list, and the kinds of run an
/// analysis admits.
struct RunSelectionTests {
    private struct Fixture: Decodable {
        struct Kinds: Decodable {
            let ordinary: String
            let macPanel: String
            let analyzed: [String]
            let exported: [String]
        }
        struct OrderCase: Decodable {
            let label: String
            let newestFirst: [String]
        }
        struct Run: Decodable {
            let name: String
            let study: String
            let state: String
        }
        struct Expected: Decodable {
            /// The run a verb with no run named reads, or nil for none.
            let analysis: String?
        }
        struct Case: Decodable {
            let label: String
            let runs: [Run]
            let expected: Expected
        }
        let study: String
        let kinds: Kinds
        let order: [OrderCase]
        let cases: [Case]
    }

    private func fixture() throws -> Fixture {
        let url = CodeResources.compiledCheckoutPath.appending(
            components: "Tests", "Fixtures", "cross-engine", "run-selection.json")
        return try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
    }

    private func temporary(_ label: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appending(
            component: "run-selection-\(label)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// One run folder of a fixture case, in the state the fixture names (its
    /// `states` says what each one holds).
    private func make(_ run: Fixture.Run, in runs: URL) throws {
        let directory = runs.appending(component: run.name)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try JSONEncoder().encode(
            ExperimentManifest(name: run.study, description: "", modelID: "test/model")
        ).write(to: directory.appending(component: "experiment.json"))
        if run.state == "noRecords" { return }
        try #require(["completed", "failed"].contains(run.state), "\(run.state)")
        try Data("{\"condition\": \"baseline\"}\n".utf8).write(
            to: directory.appending(component: "generations.jsonl"))
        try Data("{}".utf8).write(to: directory.appending(component: "report.json"))
        if run.state == "failed" {
            try Data(#"{"status": "failed", "error": "boom"}"#.utf8).write(
                to: directory.appending(component: RunStatusFile.filename))
        }
    }

    // MARK: - The shared contract

    @Test func theOrderOfAStudysRunsMatchesTheCrossEngineContract() throws {
        let contract = try fixture()
        for item in contract.order {
            // Whatever order the folder is listed in, and with the names of
            // other stages beside them, which are not runs.
            let others = [
                "20261004T000000000-exp-\(contract.study)-analyze",
                "20261004T000000000-exp-\(contract.study)-run-shard1of4",
                "20261004T000000000-exp-other-run-99",
            ]
            for listed in [
                item.newestFirst + others, others + item.newestFirst.reversed(),
                (item.newestFirst + others).sorted(), (item.newestFirst + others).sorted(by: >),
            ] {
                #expect(
                    StudyRunName.newestFirst(listed, study: contract.study) == item.newestFirst,
                    "\(item.label)")
            }
            // The order of a list that holds every stage agrees on the runs.
            #expect(
                item.newestFirst.reversed().sorted { StudyRunName.isNewer($0, than: $1) }
                    == item.newestFirst, "\(item.label)")
            #expect(
                item.newestFirst.sorted().sorted { StudyRunName.isNewer($0, than: $1) }
                    == item.newestFirst, "\(item.label)")
        }
    }

    /// A panel run made by this engine is exported and is not analyzed by
    /// default. The kinds are declared in one place, so changing them is a
    /// decision, never a side effect of a pattern.
    @Test func theKindsOfRunAnAnalysisAdmitsAreTheOnesTheContractDeclares() throws {
        let kinds = try fixture().kinds
        #expect(StudyRunName.ordinaryRun == kinds.ordinary)
        #expect(StudyRunName.macPanelRun == kinds.macPanel)
        #expect(StudyRunName.analyzedKinds == kinds.analyzed)
        #expect(kinds.exported == [StudyRunName.ordinaryRun, StudyRunName.macPanelRun])
    }

    @Test func theRunAVerbReadsWhenNoneIsNamedMatchesTheCrossEngineContract() throws {
        let contract = try fixture()
        for item in contract.cases {
            let root = try temporary("case")
            defer { try? FileManager.default.removeItem(at: root) }
            for run in item.runs {
                try make(run, in: root.appending(component: "runs"))
            }
            let chosen = StudyAnalysisRepository(workspaceRoot: root, promptRoot: root)
                .newestCompletedRun(experimentName: contract.study)
            #expect(chosen?.lastPathComponent == item.expected.analysis, "\(item.label)")
        }
    }

    // MARK: - The other readers of the newest folder

    /// The first run of the results list is the one the results page
    /// selects, the paired judge evaluates, and the app exports when none is
    /// chosen.
    @Test func theResultsListPutsTheNewestRunOfAMillisecondFirst() throws {
        let root = try temporary("list")
        defer { try? FileManager.default.removeItem(at: root) }
        let runs = root.appending(component: "runs")
        let stamp = "2026-10-04T000000000Z-exp-tone"
        let names = [
            "\(stamp)-run", "\(stamp)-run-2", "\(stamp)-run-9", "\(stamp)-run-10",
            "\(stamp)-validate", "2026-10-03T000000000Z-exp-tone-run-12",
        ]
        for name in names {
            try make(.init(name: name, study: "tone", state: "completed"), in: runs)
        }
        let listed = StudyResultRepository(workspaceRoot: root).list(experimentName: "tone")
        #expect(
            listed.map(\.directoryName) == [
                "\(stamp)-validate", "\(stamp)-run-10", "\(stamp)-run-9", "\(stamp)-run-2",
                "\(stamp)-run", "2026-10-03T000000000Z-exp-tone-run-12",
            ])
        #expect(listed.first { $0.kind == .run }?.directoryName == "\(stamp)-run-10")
    }

    /// The same list in a workspace that holds folders made by both engines:
    /// each stands by the time its stamp says, however the stamp is spelled.
    @Test func theResultsListOrdersBothEnginesFoldersByTime() throws {
        let root = try temporary("mixed")
        defer { try? FileManager.default.removeItem(at: root) }
        let runs = root.appending(component: "runs")
        let newestFirst = [
            "2026-12-01T093000000Z-exp-tone-run",
            "20261004T000000001-exp-tone-validate",
            "20261004T000000000-exp-tone-run-2",
            "2026-10-04T000000000Z-exp-tone-run",
            "20260115T120000000-exp-tone-run",
        ]
        for name in newestFirst.reversed() {
            try make(.init(name: name, study: "tone", state: "completed"), in: runs)
        }
        let listed = StudyResultRepository(workspaceRoot: root).list(experimentName: "tone")
        #expect(listed.map(\.directoryName) == newestFirst)
        #expect(
            StudyRunName.isNewer(
                "2026-12-01T093000000Z-exp-tone-run", than: "20261231T000000000-exp-tone-run")
                == false)
        // A name that begins with no stamp is compared as it is written.
        #expect(StudyRunName.isNewer("b-run", than: "a-run"))
        #expect(StudyRunName.isNewer("b-run-10", than: "b-run-9"))
    }

    /// The folder a task reports after it wrote one
    /// (`ExperimentStore.newestRunDirectory`).
    @Test func theNewestFolderOfATaskIsChosenByItsNumber() throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "run-selection") { _ in
            let stamp = "2026-10-04T000000000Z-exp-tone"
            for name in [
                "\(stamp)-extract", "\(stamp)-extract-2", "\(stamp)-extract-10",
                "2026-10-03T000000000Z-exp-tone-extract-11",
            ] {
                try FileManager.default.createDirectory(
                    at: ExperimentStore.runsDirectory.appending(component: name),
                    withIntermediateDirectories: true)
            }
            #expect(
                ExperimentStore.newestRunDirectory(experimentName: "tone", task: "extract")?
                    .lastPathComponent == "\(stamp)-extract-10")
        }
    }
}
