import Foundation
import Testing

@testable import ExperimentKit

/// What a job record's `evidenceReadiness` says, and that no reader in the
/// app offers an archive for a run whose evidence is not ready. The shape
/// is the engine's (`Server/steerlab_server/experiment/evidence_readiness.py`),
/// and both are held to the same cases.
///
/// A repair that could not make a corrected archive used to leave the old
/// archive named on the record, with a note beside it that nobody read: the
/// automatic import, the job's Import button, and Results all brought the
/// old archive home as the run's evidence.
@MainActor
struct EvidenceReadinessTests {

    private struct Cases: Decodable {
        struct Case: Decodable {
            var `case`: String
            var result: [String: JSONValue]
            var state: String?
            var ready: Bool?
            var offersItsArchive: Bool
            /// The archive a reader offers, path and digest together; nil
            /// where it offers none.
            var selects: Selected?
            /// One path under two digests, with nothing to say which.
            var conflict: Bool
            /// What a reader says with an import that goes ahead; nil
            /// where it says nothing.
            var advisory: Advisory?
        }
        struct Advisory: Decodable {
            struct Counts: Decodable, Equatable {
                var missing: Int
                var changed: Int
            }
            var kinds: [String]
            var files: [String]
            var counts: Counts?
        }
        struct Selected: Decodable, Equatable {
            var bundlePath: String
            var bundleSha256: String?
        }
        var cases: [Case]
    }

    private func cases() throws -> [Cases.Case] {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appending(components: "Fixtures", "evidence-readiness", "what-a-record-says.json")
        return try JSONDecoder().decode(Cases.self, from: Data(contentsOf: url)).cases
    }

    private func job(_ result: [String: JSONValue]) -> RemoteJobRecord {
        RemoteJobRecord(
            id: "job-1", kind: "experiment:run", status: "succeeded", createdAt: 1,
            startedAt: nil, finishedAt: 2, result: result, error: nil, logTail: [],
            executor: "slurm", executorJobID: nil, cancellationRequested: false)
    }

    @Test func readsWhatTheEngineWrites() throws {
        let all = try cases()
        #expect(all.count >= 7)
        for one in all {
            let said = EvidenceReadiness.of(jobResult: one.result)
            #expect(said?.state == one.state, "\(one.case)")
            #expect(said.map(\.isReady) == one.ready, "\(one.case)")
        }
    }

    @Test func aRunWhoseEvidenceIsNotReadyOffersNoArchive() throws {
        for one in try cases() {
            let candidate = EvidenceAutoImportService.candidate(fromJob: job(one.result))
            // An archive is offered where the record names one, does not
            // say it is not ready, and does not name one path under two
            // digests.
            #expect((candidate != nil) == (one.offersItsArchive && !one.conflict), "\(one.case)")
        }
    }

    /// Which archive: the path and the digest are one fact, read together
    /// from every place a record keeps a reference, as the Python client
    /// reads them (external review 2026-12-19, D5). The automatic import
    /// read each on its own from `runResult` or the outer level, so it
    /// could take an older reference than the one a ready account names,
    /// pair a path with another reference's digest, and miss a bundle job's
    /// nested result.
    @Test func theArchiveOfferedIsThePathAndTheDigestTogether() throws {
        for one in try cases() {
            let candidate = EvidenceAutoImportService.candidate(fromJob: job(one.result))
            let chosen = candidate.map {
                Cases.Selected(bundlePath: $0.bundlePath, bundleSha256: $0.sha256)
            }
            #expect(chosen == one.selects, "\(one.case)")
        }
    }

    @Test func theOfferIsReadAsTheSharedCasesSay() throws {
        for one in try cases() {
            let offer = EvidenceReadiness.offer(jobResult: one.result)
            switch offer {
            case .archive(let path, let digest):
                #expect(
                    Cases.Selected(bundlePath: path, bundleSha256: digest) == one.selects,
                    "\(one.case)")
            case .conflict:
                #expect(one.conflict, "\(one.case)")
            case .notReady, .nothing:
                #expect(one.selects == nil && !one.conflict, "\(one.case)")
            }
            #expect((offer == .nothing) == false || !one.offersItsArchive, "\(one.case)")
        }
    }

    /// One sentence for every Import button: why a record that speaks of an
    /// archive offers none. Nil where an archive is offered or none is named.
    @Test func everyRecordThatOffersNothingSaysWhy() throws {
        for one in try cases() {
            let why = EvidenceReadiness.whyNothingIsOffered(jobResult: one.result, run: "job job-1")
            let silent = one.selects != nil || (one.ready != false && !one.conflict)
            #expect((why == nil) == silent, "\(one.case)")
            if let why {
                #expect(why.contains("job job-1"), "\(one.case)")
                #expect(!why.lowercased().contains("resubmit"), "\(one.case)")
                if one.conflict {
                    // The run directory is found wherever the record keeps it.
                    #expect(
                        why.contains("steerlab-server bundle evidence /remote/runs/\(run)"),
                        "\(one.case)")
                }
            }
        }
    }

    @Test func aConflictIsSaidWithThePathTheDigestsAndTheRepair() throws {
        let conflicts = try cases().filter(\.conflict)
        #expect(conflicts.count >= 2)
        for one in conflicts {
            guard case .conflict(let path, let digests) = EvidenceReadiness.offer(jobResult: one.result)
            else {
                Issue.record("\(one.case): not read as a conflict")
                continue
            }
            #expect(digests.count == 2, "\(one.case)")
            let sentence = EvidenceReadiness.conflictSentence(
                run: "job job-1", bundlePath: path, digests: digests,
                runDirectory: "/remote/runs/\(run)")
            #expect(sentence.contains(path), "\(one.case)")
            for digest in digests { #expect(sentence.contains(String(digest.prefix(12)))) }
            #expect(sentence.contains("steerlab-server bundle evidence /remote/runs/\(run)"))
            #expect(!sentence.lowercased().contains("resubmit"), "\(one.case)")
            #expect(!sentence.lowercased().contains("submit the study"), "\(one.case)")
        }
    }

    @Test func theSentenceSaysWhyAndTheRepairAndNeverToSubmitAgain() throws {
        for one in try cases() where one.ready == false {
            guard let said = EvidenceReadiness.of(jobResult: one.result) else { continue }
            let sentence = said.notReadySentence(run: "job job-1")
            #expect(sentence.contains("job job-1"), "\(one.case)")
            if let reason = said.reason { #expect(sentence.contains(reason), "\(one.case)") }
            if let message = said.repair?.message {
                #expect(sentence.contains(message), "\(one.case)")
            }
            #expect(!sentence.lowercased().contains("resubmit"), "\(one.case)")
            #expect(!sentence.lowercased().contains("submit the study"), "\(one.case)")
        }
    }

    // MARK: What a record says with an import that goes ahead (review E5)

    /// A ready record can say that the server's run directory differs from
    /// the verified archive, that the archive is a later one departing from
    /// an earlier verified one, that a person accepted the run as it
    /// stands, that the archive replaced the recorded one and could not be
    /// compared with it, or that an earlier archive is gone. The import goes
    /// ahead; this is said with it. The Python client reads the same cases
    /// into the same kinds, files, and counts.
    @Test func whatARecordAdvisesIsReadAsThePythonClientReadsIt() throws {
        let all = try cases()
        #expect(all.filter { $0.advisory != nil }.count >= 5)
        for one in all {
            let said = EvidenceReadiness.advisory(jobResult: one.result)
            guard let expected = one.advisory else {
                #expect(said == nil, "\(one.case)")
                continue
            }
            let advisory = try #require(said, "\(one.case)")
            #expect(advisory.kinds == expected.kinds, "\(one.case)")
            #expect(advisory.files == expected.files, "\(one.case)")
            #expect(!advisory.messages.isEmpty, "\(one.case)")
            for file in expected.files {
                #expect(advisory.summary.contains(file), "\(one.case): \(file)")
            }
            if let counts = expected.counts {
                #expect(advisory.missingCount == counts.missing, "\(one.case)")
                #expect(advisory.changedCount == counts.changed, "\(one.case)")
                #expect(advisory.summary.contains("\(counts.missing) missing"), "\(one.case)")
                #expect(advisory.summary.contains("more"), "\(one.case)")
            }
        }
    }

    @Test func theThreeThingsAreToldApartInWords() throws {
        var byKind: [String: EvidenceAdvisory] = [:]
        for one in try cases() {
            guard let said = EvidenceReadiness.advisory(jobResult: one.result) else { continue }
            byKind[said.kinds[0]] = said
        }
        #expect(byKind["discrepancy"]?.summary.contains("no longer matches") == true)
        #expect(byKind["discrepancy"]?.summary.contains("imported copy is the verified one") == true)
        #expect(byKind["departsFromVerified"]?.summary
            .contains("differs from an earlier verified archive") == true)
        #expect(byKind["acceptedAsItStands"]?.summary.contains("person accepted") == true)
        #expect(byKind["replacementNotCompared"]?.summary.contains("could not be compared") == true)
        #expect(byKind["unavailableEvidenceBundles"]?.summary
            .contains("no longer on the server") == true)
    }

    @Test func aCandidateCarriesWhatTheRecordAdvises() throws {
        for one in try cases() {
            guard let candidate = EvidenceAutoImportService.candidate(fromJob: job(one.result))
            else { continue }
            #expect(candidate.advisory?.kinds == one.advisory?.kinds, "\(one.case)")
        }
    }

    /// The automatic import and a job row's Import button bring the archive
    /// home, say what the record advises in the event, and keep it in the
    /// ledger entry, where a service opened on the workspace again finds it.
    @Test func whatARecordAdvisesIsKeptWithTheImportAndSurvivesReopening() async throws {
        let root = FileManager.default.temporaryDirectory
            .appending(components: "steerlab-tests-readiness", UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let origin = EvidenceImportOrigin(
            serverIdentity: "ssh://researcher@example.invalid:8080", remoteRoot: "/remote",
            workspaceRoot: root)
        let advised = try cases().filter { $0.advisory != nil }
        let jobs = advised.enumerated().map { index, one -> RemoteJobRecord in
            var record = job(one.result)
            record.id = "job-\(index)"
            return record
        }
        let service = EvidenceAutoImportService(
            workspaceRoot: root, originProvider: { origin }, fetchJobs: { jobs },
            performImport: { _ in root })
        let events = await service.importNow(
            candidates: jobs.compactMap(EvidenceAutoImportService.candidate(fromJob:)),
            origin: origin)
        let imported = events.filter {
            if case .imported = $0.outcome { return true }
            return false
        }
        #expect(imported.count == jobs.count)
        #expect(imported.allSatisfy { $0.advisory != nil })
        #expect(service.lastSummary?.contains("with a note about the evidence") == true)

        let reopened = EvidenceAutoImportService(workspaceRoot: root, originProvider: { origin })
        #expect(!reopened.ledgerEntries.isEmpty)
        let advisories = Dictionary(
            jobs.compactMap(EvidenceAutoImportService.candidate(fromJob:))
                .map { ("\($0.bundlePath)|\($0.sha256 ?? "")", $0.advisory) },
            // An archive imported again under the same digest keeps one
            // entry, with what the latest import was told.
            uniquingKeysWith: { _, latest in latest })
        for entry in reopened.ledgerEntries {
            let expected = advisories["\(entry.bundlePath)|\(entry.sha256 ?? "")"] ?? nil
            #expect(expected != nil, "\(entry.bundlePath)")
            #expect(entry.evidenceAdvisory == expected, "\(entry.bundlePath)")
        }
        // A ledger written before the advisory decodes as it did.
        let legacy = Data(#"[{"bundlePath": "/remote/a.evidence-bundle.tar.gz", "importedAt": "2026-07-12T08:00:00Z"}]"#.utf8)
        let entries = try JSONDecoder().decode([EvidenceAutoImportService.LedgerEntry].self, from: legacy)
        #expect(entries.first?.evidenceAdvisory == nil)
    }

    // MARK: Results

    private let run = "20260707T000000000-exp-demo-run"

    @Test func aListedRunThatIsNotReadyOffersNoArchiveEvenByItsFiles() throws {
        let archive = "\(run).evidence-bundle.tar.gz"
        // What the engine lists: no archive named, the old one left out of
        // `files` and named apart.
        let listed = Data("""
            {"runs": [{"id": "\(run)", "path": "/remote/runs/\(run)", "hasReport": true,
              "hasGenerations": true, "hasCosineMatrix": false, "vectorNames": [],
              "files": ["report.json"], "evidenceBundle": null,
              "withheldFiles": ["\(archive)"],
              "evidenceReadiness": {"schema": 1, "state": "retrying",
                "reason": "the corrected archive could not be written",
                "repair": {"action": "wait", "message": "SteerLab tries again on its own.",
                           "command": null},
                "checkedAt": 1797000000.0}}]}
            """.utf8)
        struct Response: Decodable { var runs: [RemoteStampedRunRecord] }
        var record = try #require(try JSONDecoder().decode(Response.self, from: listed).runs.first)
        #expect(record.evidenceReadiness?.state == "retrying")
        #expect(record.withheldFiles == [archive])
        #expect(ExperimentPanel.evidenceBundleFileName(for: record) == nil)
        // And against a list that still names the archive among the files.
        record.files.append(archive)
        #expect(ExperimentPanel.evidenceBundleFileName(for: record) == nil)
        // A run that is ready, or that nothing has examined, is as before.
        record.evidenceReadiness = EvidenceReadiness(state: "ready")
        #expect(ExperimentPanel.evidenceBundleFileName(for: record) == archive)
        record.evidenceReadiness = nil
        #expect(ExperimentPanel.evidenceBundleFileName(for: record) == archive)
    }

    // MARK: Housekeeping

    @Test func aWithheldArchiveIsNeverAHousekeepingCandidate() throws {
        let root = FileManager.default.temporaryDirectory
            .appending(components: "steerlab-tests-readiness", UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let origin = EvidenceImportOrigin(
            serverIdentity: "ssh://researcher@example.invalid:8080", remoteRoot: "/remote",
            workspaceRoot: root)
        let service = EvidenceAutoImportService(workspaceRoot: root)
        let kept = HousekeepingEvidenceBundle(
            runId: "other-run", path: "/remote/runs/other-run/other-run.evidence-bundle.tar.gz")
        let apart = HousekeepingEvidenceBundle(
            jobId: "job-1", runId: run,
            path: "/remote/runs/\(run)/\(run).evidence-bundle.tar.gz",
            state: "retrying", reason: "the corrected archive could not be written")
        // The engine's list: the withheld archive is in `withheld` alone.
        let decoded = try JSONDecoder().decode(
            HousekeepingEvidence.self,
            from: JSONEncoder().encode(HousekeepingEvidence(bundles: [kept], withheld: [apart])))
        #expect(decoded.withheldList == [apart])
        #expect(service.pendingCandidates(
            fromHousekeepingBundles: decoded.bundleList, withheld: decoded.withheldList,
            origin: origin).map(\.bundlePath) == [kept.path])
        // A list that names it in both is still not a candidate.
        #expect(service.pendingCandidates(
            fromHousekeepingBundles: [kept, apart], withheld: [apart],
            origin: origin).map(\.bundlePath) == [kept.path])
        // An engine that sends no `withheld` decodes as before.
        let older = try JSONDecoder().decode(
            HousekeepingEvidence.self, from: Data(#"{"bundles": []}"#.utf8))
        #expect(older.withheldList.isEmpty)
    }
}
