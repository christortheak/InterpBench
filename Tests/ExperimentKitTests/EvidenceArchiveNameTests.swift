import Foundation
import Testing

@testable import ExperimentKit

/// Which of a run's evidence archives is its evidence. The rule is the
/// engine's (`Server/steerlab_server/experiment/evidence_archives.py`); the
/// app's two readers that pick an archive by its name are held here to the
/// same cases the engine is held to.
///
/// A repair that finds a run's archive stale publishes a corrected one
/// beside it as `<run>.repaired-<n>.evidence-bundle.tar.gz` and leaves the
/// stale one where it is. Results took the first archive in a server run's
/// file list, which is the stale one; the housekeeping list was read as it
/// came, so both were offered, the corrected one as a run called
/// `<run>.repaired-1`.
@MainActor
struct EvidenceArchiveNameTests {

    private struct Cases: Decodable {
        struct Name: Decodable {
            var name: String
            var runId: String?
            var partial: Bool?
            var generation: Int?
        }
        struct Directory: Decodable {
            var `case`: String
            var files: [String]
            var evidence: String?
            var superseded: [String]
        }
        var names: [Name]
        var directories: [Directory]
    }

    private func cases() throws -> Cases {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appending(components: "Fixtures", "evidence-archives",
                       "which-archive-is-a-runs-evidence.json")
        return try JSONDecoder().decode(Cases.self, from: Data(contentsOf: url))
    }

    private let run = "20260707T000000000-exp-demo-run"
    private var plain: String { "\(run).evidence-bundle.tar.gz" }
    private var corrected: String { "\(run).repaired-1.evidence-bundle.tar.gz" }

    // MARK: Results, import from a server run

    @Test func resultsTakesTheRunsEvidenceFromEveryListedCase() throws {
        for directory in try cases().directories {
            #expect(
                ExperimentPanel.evidenceBundleFileName(in: directory.files) == directory.evidence,
                "\(directory.case)")
            #expect(
                ExperimentPanel.evidenceBundleFileName(in: directory.files.reversed())
                    == directory.evidence,
                "\(directory.case), listed in the other order")
        }
    }

    @Test func resultsTakesTheCorrectedArchiveAndNotTheFirstByName() {
        // As an engine without the rule lists them: in name order.
        let files = ["config.json", plain, corrected, "report.json"]
        #expect(ExperimentPanel.evidenceBundleFileName(in: files) == corrected)
    }

    @Test func resultsTakesTheArchiveTheEngineNames() {
        // The engine says which archive is the run's evidence; the app
        // does not choose among the names when it does.
        let named = RemoteStampedRunRecord(
            id: run, path: "/remote/runs/\(run)", files: [corrected, plain],
            evidenceBundle: corrected)
        #expect(ExperimentPanel.evidenceBundleFileName(for: named) == corrected)
        // An engine that names none: the rule, over the files.
        let unnamed = RemoteStampedRunRecord(
            id: run, path: "/remote/runs/\(run)", files: [plain, corrected])
        #expect(ExperimentPanel.evidenceBundleFileName(for: unnamed) == corrected)
        // A name that is not among the run's files is not downloaded.
        let wrong = RemoteStampedRunRecord(
            id: run, path: "/remote/runs/\(run)", files: [plain],
            evidenceBundle: "elsewhere.evidence-bundle.tar.gz")
        #expect(ExperimentPanel.evidenceBundleFileName(for: wrong) == plain)
        let none = RemoteStampedRunRecord(
            id: run, path: "/remote/runs/\(run)", files: ["report.json"])
        #expect(ExperimentPanel.evidenceBundleFileName(for: none) == nil)
    }

    @Test func aServerRunDecodesWithAndWithoutTheEnginesAnswer() throws {
        let with = Data(
            """
            {"id": "r", "path": "/p", "hasReport": true, "hasGenerations": false,
             "hasCosineMatrix": false, "vectorNames": [],
             "files": ["r.repaired-1.evidence-bundle.tar.gz", "r.evidence-bundle.tar.gz"],
             "evidenceBundle": "r.repaired-1.evidence-bundle.tar.gz"}
            """.utf8)
        let decoded = try JSONDecoder().decode(RemoteStampedRunRecord.self, from: with)
        #expect(decoded.evidenceBundle == "r.repaired-1.evidence-bundle.tar.gz")
        let without = Data(
            """
            {"id": "r", "path": "/p", "hasReport": true, "hasGenerations": false,
             "hasCosineMatrix": false, "vectorNames": [],
             "files": ["r.evidence-bundle.tar.gz"]}
            """.utf8)
        #expect(
            try JSONDecoder().decode(RemoteStampedRunRecord.self, from: without).evidenceBundle
                == nil)
    }

    // MARK: The housekeeping list

    @Test func theRunOfAnArchiveNeverCarriesItsGeneration() throws {
        for name in try cases().names {
            let derived = EvidenceAutoImportService.runID(fromBundlePath: "/remote/x/\(name.name)")
            #expect(derived == name.runId, "\(name.name)")
        }
    }

    @Test func housekeepingOffersTheCorrectedArchiveUnderTheRunsOwnID() {
        // As an engine without the rule lists them: both, the corrected one
        // under the name minus its suffix.
        let directory = "/remote/runs/\(run)"
        let candidates = EvidenceAutoImportService.candidates(fromHousekeepingBundles: [
            .init(jobId: "j1", runId: run, path: "\(directory)/\(plain)"),
            .init(jobId: "j1", runId: "\(run).repaired-1", path: "\(directory)/\(corrected)"),
        ])
        #expect(candidates.map(\.bundlePath) == ["\(directory)/\(corrected)"])
        #expect(candidates.first?.runId == run)
        #expect(candidates.first?.isPartial == false)
    }

    @Test func housekeepingOffersWhatEveryListedCaseSaysIsTheEvidence() throws {
        for directory in try cases().directories {
            let archives = directory.files.filter { $0.hasSuffix(".evidence-bundle.tar.gz") }
            let bundles = archives.map {
                HousekeepingEvidenceBundle(path: "/remote/runs/run/\($0)")
            }
            let offered = Set(
                EvidenceAutoImportService.candidates(fromHousekeepingBundles: bundles)
                    .map { URL(filePath: $0.bundlePath).lastPathComponent })
            for superseded in directory.superseded {
                #expect(!offered.contains(superseded), "\(directory.case): \(superseded)")
            }
            if let evidence = directory.evidence {
                #expect(offered.contains(evidence), "\(directory.case)")
            }
            // Everything listed but what is superseded: a failure's
            // partial record is still offered, as it was.
            #expect(
                offered == Set(archives).subtracting(directory.superseded),
                "\(directory.case)")
        }
    }

    @Test func archivesOfDifferentRunsDoNotSupersedeOneAnother() {
        // The rule is over one run directory: a corrected archive of one
        // run says nothing about another run's archive.
        let candidates = EvidenceAutoImportService.candidates(fromHousekeepingBundles: [
            .init(runId: "a", path: "/remote/runs/a/a.evidence-bundle.tar.gz"),
            .init(runId: "b", path: "/remote/runs/b/b.repaired-2.evidence-bundle.tar.gz"),
            .init(runId: "b", path: "/remote/runs/b/b.evidence-bundle.tar.gz"),
        ])
        #expect(
            Set(candidates.map(\.bundlePath)) == [
                "/remote/runs/a/a.evidence-bundle.tar.gz",
                "/remote/runs/b/b.repaired-2.evidence-bundle.tar.gz",
            ])
        #expect(Set(candidates.compactMap(\.runId)) == ["a", "b"])
    }

    @Test func theEnginesRunIDIsKeptForAnArchiveOfTheUsualName() {
        // A pipeline's archive can be listed under a run id that is not its
        // file's name; that is the engine's to say, as before.
        let candidate = EvidenceAutoImportService.candidates(fromHousekeepingBundles: [
            .init(jobId: "j1", runId: "run-a", path: "/remote/a.evidence-bundle.tar.gz")
        ]).first
        #expect(candidate?.runId == "run-a")
    }
}
