import Foundation
import Testing

@testable import ExperimentKit

/// Phase A of `docs/CLUSTER-CLI-LIFECYCLE-PLAN.md`: the shared, file-backed
/// state the app and a separately launched CLI must agree on.
///
/// Covered here: the site registry's one-time UserDefaults migration, its
/// round-trip and canonical-identity dedup, stable ids that survive renames,
/// operation-record atomicity and recovery, and the per-site interprocess
/// lock (the second caller observes; it never starts a duplicate).
///
/// Every store is constructed with an EXPLICIT temporary URL — no
/// process-global root override — so the suite stays hermetic without a
/// blocking lock.
struct ClusterLifecycleStorageTests {

    // MARK: Fixtures

    private func temporaryDirectory(_ name: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appending(components: "steerlab-cluster-tests", "\(name)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func sshProfile(
        named name: String, host: String, remotePort: Int = 8080
    ) -> ClusterSiteProfile {
        ClusterSiteProfile(
            name: name,
            transport: .ssh(
                host: host, proxyJump: nil, remotePort: remotePort, vpnExpected: false),
            topology: .daemonInJob,
            scheduler: .slurm(ClusterSiteProfile.SlurmSiteData()),
            constraints: ClusterSiteProfile.SiteConstraints(
                storageRoots: ["workspace": "/scratch/me/ws", "hfCache": "/work/lab/hf"]))
    }

    // MARK: Site repository — migration

    @Test func migratesTheLegacyUserDefaultsRegistryExactlyOnce() throws {
        let directory = try temporaryDirectory("migrate")
        // Exactly what older builds persisted: a URL-only legacy entry plus a
        // site-carrying entry.
        let legacy = [
            ClusterConnectionStore.ServerEntry(
                name: "gpu-a", urlString: "http://gpu-a:8080"),
            ClusterConnectionStore.ServerEntry(
                name: "Example HPC", urlString: "http://127.0.0.1:8726",
                site: .exampleCluster),
        ]
        let payload = try JSONEncoder().encode(legacy)
        let repository = ClusterSiteRepository(
            directory: directory.appending(component: "cluster-sites"),
            legacyRegistryData: { payload })

        let document = try repository.load()
        #expect(document.migratedFromUserDefaultsAt != nil)
        #expect(document.sites.count == 2)
        // Reading order survives the move into a directory: sites come back
        // in the order they were saved, not alphabetically.
        #expect(document.sites.map(\.id) == ["gpu-a", "example-hpc"])
        #expect(document.sites.map(\.legacyEntryID) == legacy.map { Optional($0.id) })
        // The SSH site's ephemeral tunnel URL is NOT adopted as an endpoint —
        // it is a local label, not a durable fact about the site.
        #expect(document.sites.last?.lastEndpoint == nil)
        #expect(document.sites.first?.lastEndpoint == "http://gpu-a:8080")
        // One file per site, named by its id.
        for id in ["gpu-a", "example-hpc"] {
            #expect(
                FileManager.default.fileExists(
                    atPath: repository.fileURL(forSite: id).path))
        }

        // Second load reads the DIRECTORY; the legacy payload is never
        // consulted again (a re-migration would resurrect deleted sites).
        try repository.remove(id: "gpu-a")
        let reloaded = try repository.load()
        #expect(reloaded.sites.map(\.id) == ["example-hpc"])
        #expect(
            !FileManager.default.fileExists(
                atPath: repository.fileURL(forSite: "gpu-a").path))
    }

    @Test func migrationDedupesByCanonicalRemoteIdentity() throws {
        let directory = try temporaryDirectory("migrate-dedupe")
        var edited = ClusterSiteProfile.exampleCluster
        edited.transport = .ssh(
            host: "user@slurm.example.edu", proxyJump: nil, remotePort: 8080,
            vpnExpected: true)
        let legacy = [
            ClusterConnectionStore.ServerEntry(
                name: "Example HPC", urlString: "http://127.0.0.1:8701", site: .exampleCluster),
            ClusterConnectionStore.ServerEntry(
                name: "Example HPC", urlString: "http://127.0.0.1:8702", site: edited),
        ]
        let payload = try JSONEncoder().encode(legacy)
        let repository = ClusterSiteRepository(
            directory: directory.appending(component: "cluster-sites"),
            legacyRegistryData: { payload })

        let sites = try repository.sites()
        // One site: `user@host` and the bare host are the same cluster.
        #expect(sites.count == 1)
        #expect(sites.first?.profile.name == "Example HPC")
    }

    /// The other half of the migration's dedup rule: on a collision the EDITED
    /// entry survives, never the pristine shipped-preset copy. Since WP5 Step
    /// 12 the presets are hostless templates (§4.2), so the collision that
    /// exercises this is a template added twice and configured once — both
    /// entries still key by the template's name, and the one with storage
    /// roots is the one the researcher touched.
    @Test func migrationKeepsTheEditedEntryOverAPristinePresetCopy() throws {
        let directory = try temporaryDirectory("migrate-preset-preference")
        var configured = ClusterSiteProfile.genericSlurm
        configured.constraints.storageRoots = ["workspace": "/scratch/user/steerlab-workspace"]
        let legacy = [
            ClusterConnectionStore.ServerEntry(
                name: ClusterSiteProfile.genericSlurm.name,
                urlString: "http://127.0.0.1:8703", site: .genericSlurm),
            ClusterConnectionStore.ServerEntry(
                name: ClusterSiteProfile.genericSlurm.name,
                urlString: "http://127.0.0.1:8704", site: configured),
        ]
        let payload = try JSONEncoder().encode(legacy)
        let repository = ClusterSiteRepository(
            directory: directory.appending(component: "cluster-sites"),
            legacyRegistryData: { payload })

        let sites = try repository.sites()
        #expect(sites.count == 1)
        #expect(sites.first?.profile == configured)
    }

    @Test func migrationOfAnAbsentLegacyRegistryYieldsAnEmptyDocument() throws {
        let directory = try temporaryDirectory("migrate-empty")
        let repository = ClusterSiteRepository(
            directory: directory.appending(component: "cluster-sites"),
            legacyRegistryData: { nil })
        let document = try repository.load()
        #expect(document.sites.isEmpty)
        #expect(document.migratedFromUserDefaultsAt == nil)
    }

    // MARK: Site repository — round-trip, ids, dedup

    @Test func upsertRoundTripsAndKeepsTheIDStableAcrossProfileEdits() throws {
        let directory = try temporaryDirectory("roundtrip")
        let repository = ClusterSiteRepository(
            directory: directory.appending(component: "cluster-sites"),
            legacyRegistryData: { nil })

        let created = try repository.upsert(profile: sshProfile(named: "Example HPC", host: "cluster.test"))
        #expect(created.id == "example-hpc")

        // Edit the profile (login identity + a storage root). Same canonical
        // identity ⇒ same record, same id.
        var edited = created.profile
        edited.transport = .ssh(
            host: "me@cluster.test", proxyJump: nil, remotePort: 8080, vpnExpected: true)
        edited.constraints.storageRoots["archive"] = "/project/lab"
        let updated = try repository.upsert(profile: edited)
        #expect(updated.id == created.id)
        #expect(try repository.sites().count == 1)

        // The file is the truth: a second repository over the same URL sees it.
        let reader = ClusterSiteRepository(
            directory: repository.directoryURL, legacyRegistryData: { nil })
        let stored = try #require(try reader.site(id: "example-hpc"))
        #expect(stored.profile == edited)
        #expect(stored.profile.constraints.storageRoots["archive"] == "/project/lab")
    }

    @Test func distinctSitesGetDistinctStableIDsAndAreNeverMerged() throws {
        let directory = try temporaryDirectory("distinct")
        let repository = ClusterSiteRepository(
            directory: directory.appending(component: "cluster-sites"),
            legacyRegistryData: { nil })
        let a = try repository.upsert(profile: sshProfile(named: "Cluster", host: "a.test"))
        let b = try repository.upsert(profile: sshProfile(named: "Cluster", host: "b.test"))
        #expect(a.id == "cluster")
        #expect(b.id == "cluster-2")  // same display name, different site
        #expect(try repository.sites().count == 2)
        #expect(try repository.duplicateCount(forIdentity: a.canonicalIdentity) == 1)
    }

    @Test func resolveAcceptsIDsAndUnambiguousNamesOnly() throws {
        let directory = try temporaryDirectory("resolve")
        let repository = ClusterSiteRepository(
            directory: directory.appending(component: "cluster-sites"),
            legacyRegistryData: { nil })
        _ = try repository.upsert(profile: sshProfile(named: "Bench", host: "a.test"))
        // A unique display name resolves (case-insensitively) as a convenience.
        #expect(try repository.resolve(reference: "bench")?.id == "bench")
        #expect(try repository.resolve(reference: "Bench")?.id == "bench")

        // A second site with the SAME display name makes the name ambiguous:
        // names are labels, not identity, so the lookup refuses rather than
        // guessing which cluster the caller meant. The id still resolves.
        _ = try repository.upsert(profile: sshProfile(named: "Bench", host: "b.test"))
        #expect(try repository.resolve(reference: "Bench") == nil)
        #expect(try repository.resolve(reference: "bench")?.id == "bench")
        #expect(try repository.resolve(reference: "bench-2")?.id == "bench-2")
        #expect(try repository.resolve(reference: "not-a-site") == nil)
    }

    @Test func noteConnectionRecordsEndpointAndBuildOnly() throws {
        let directory = try temporaryDirectory("note-connection")
        let repository = ClusterSiteRepository(
            directory: directory.appending(component: "cluster-sites"),
            legacyRegistryData: { nil })
        let site = try repository.upsert(profile: sshProfile(named: "Cluster", host: "a.test"))
        _ = try repository.noteConnection(
            siteID: site.id, endpoint: "http://127.0.0.1:8712",
            serverBuild: "steerlab-server 0.1.0+46bb4f9a")
        let stored = try #require(try repository.site(id: site.id))
        #expect(stored.lastEndpoint == "http://127.0.0.1:8712")
        #expect(stored.lastServerBuild == "steerlab-server 0.1.0+46bb4f9a")
        // The token key is derived, never stored: the file must not contain
        // any token-shaped field except the site's DECLARED token-file PATH
        // (schema 2, `environment.tokenFilePath`), which is an indirection.
        #expect(stored.tokenKey == "a.test:8080")
        let bytes = try String(
            contentsOf: repository.fileURL(forSite: site.id), encoding: .utf8)
        #expect(
            !ClusterProfileTokenScrub.withoutDeclaredTokenPath(bytes).lowercased()
                .contains("token"))
    }

    @Test func aCorruptRecordCostsOnlyItself() throws {
        let directory = try temporaryDirectory("corrupt").appending(
            component: "cluster-sites")
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        // A registry file is a bare profile — the same document `sites
        // export` writes.
        func writeSite(_ id: String, transport: String) throws {
            let json = """
                {"schemaVersion": 1, "name": "\(id)", "transport": \(transport)}
                """
            try Data(json.utf8).write(to: directory.appending(component: "\(id).json"))
        }
        try writeSite("good", transport: #"{"kind": "ssh", "host": "good.test"}"#)
        try writeSite("broken", transport: #"{"kind": "carrier-pigeon"}"#)
        let repository = ClusterSiteRepository(
            directory: directory, legacyRegistryData: { nil })
        #expect(try repository.sites().map(\.id) == ["good"])
        // Lenient, never silent: the unreadable file is reported by name so a
        // site cannot disappear without anyone being told.
        #expect(repository.unreadableFiles().count == 1)
        #expect(repository.unreadableFiles()[0].hasPrefix("broken.json:"))
    }

    @Test func aNewerSchemaIsSkippedAndReportedRatherThanDowngraded() throws {
        let directory = try temporaryDirectory("newer-schema").appending(
            component: "cluster-sites")
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        try Data(
            #"{"schemaVersion": 99, "name": "future", "transport": {"kind": "ssh", "host": "h"}}"#
                .utf8
        ).write(to: directory.appending(component: "future.json"))
        let repository = ClusterSiteRepository(
            directory: directory, legacyRegistryData: { nil })
        // A file this build cannot understand is never DOWNGRADED — it is left
        // exactly as it is, excluded from the registry, and named in the
        // report both clients surface.
        #expect(try repository.sites().isEmpty)
        #expect(repository.unreadableFiles().count == 1)
        #expect(repository.unreadableFiles()[0].hasPrefix("future.json:"))
    }

    // MARK: Operation store — records

    @Test func operationRecordsRoundTripAndRecoverAcrossProcesses() throws {
        let directory = try temporaryDirectory("operations")
        let store = ClusterOperationStore(rootDirectory: directory)
        var record = ClusterOperationRecord(
            operationID: "cluster-20260811-000000-aa",
            siteID: "example-hpc",
            siteProfileHash: "abc123",
            target: .connected,
            authorizedMutations: ClusterLifecyclePermissions.allMutations.identifiers,
            startedAt: Date(timeIntervalSince1970: 1_000))
        record.note(
            step: .bootstrapApply, status: .awaitingScheduler,
            message: "bootstrap job 47207294 queued",
            now: Date(timeIntervalSince1970: 1_010))
        record.bootstrapJobID = "47207294"
        record.bootstrapPlanHash = String(repeating: "a", count: 64)
        record.state = .pending
        try store.save(record)

        // A NEW store object (the "later CLI invocation") recovers everything.
        let recovered = ClusterOperationStore(rootDirectory: directory)
        let read = try #require(
            recovered.record(siteID: "example-hpc", operationID: record.operationID))
        #expect(read == record)
        #expect(recovered.lastBootstrapPlanHash(forSite: "example-hpc") == record.bootstrapPlanHash)
        #expect(recovered.activeRecord(forSite: "example-hpc")?.operationID == record.operationID)
        #expect(read.steps.first?.status == .awaitingScheduler)
    }

    @Test func recordsAreOrderedNewestFirstAndTerminalOnesAreNotActive() throws {
        let directory = try temporaryDirectory("operations-order")
        let store = ClusterOperationStore(rootDirectory: directory)
        for (index, state) in [ClusterLifecycleState.ready, .pending].enumerated() {
            var record = ClusterOperationRecord(
                operationID: "op-\(index)", siteID: "s", siteProfileHash: "h",
                target: .connected,
                startedAt: Date(timeIntervalSince1970: TimeInterval(index)))
            record.state = state
            record.controllerJobID = state == .pending ? "999" : nil
            try store.save(record)
        }
        #expect(store.records(forSite: "s").map(\.operationID) == ["op-1", "op-0"])
        #expect(store.activeRecord(forSite: "s")?.operationID == "op-1")
        #expect(store.lastControllerJobID(forSite: "s") == "999")
    }

    /// The controller job the records name last, with what they say of its
    /// life: when a record first named it, whether an invocation saw it
    /// serving, and whether it was stopped from this Mac.
    @Test func theLastControllerCarriesWhatTheRecordsSayOfItsLife() throws {
        let directory = try temporaryDirectory("operations-controller-life")
        let store = ClusterOperationStore(rootDirectory: directory)
        func save(
            _ id: String, at: TimeInterval, savedAt: TimeInterval? = nil,
            job: String? = nil, serving: String? = nil, stopped: String? = nil,
            ended: (job: String, state: String)? = nil, inFull: Bool = true
        ) throws {
            var record = ClusterOperationRecord(
                operationID: id, siteID: "s", siteProfileHash: "h", target: .connected,
                startedAt: Date(timeIntervalSince1970: at),
                updatedAt: Date(timeIntervalSince1970: savedAt ?? at))
            record.controllerJobID = job
            record.controllerServingJobID = serving
            record.controllerStoppedJobID = stopped
            record.controllerEndedJobID = ended?.job
            record.controllerEndedState = ended?.state
            record.recordsControllerLife = inFull
            try store.save(record)
        }
        #expect(store.lastController(forSite: "s") == nil)
        try save("op-0", at: 5)
        #expect(store.lastController(forSite: "s") == nil)

        // The invocation that submitted the job began at 10 and was last
        // saved at 12, just after the submission. The job is dated from the
        // save, so that it is never taken for older than it is.
        try save("op-1", at: 10, savedAt: 12, job: "999")
        #expect(
            store.lastController(forSite: "s")
                == ClusterControllerHistory(
                    jobID: "999", recordedAt: Date(timeIntervalSince1970: 12)))
        // A later invocation that saw the job queued names it too, and the
        // job keeps its first date.
        try save("op-2", at: 50, savedAt: 51, job: "999")
        #expect(
            store.lastController(forSite: "s")?.recordedAt
                == Date(timeIntervalSince1970: 12))
        #expect(store.lastController(forSite: "s")?.wasSeenServing == false)
        #expect(store.lastController(forSite: "s")?.wasStoppedHere == false)

        // Seen serving, and then stopped here.
        try save("op-3", at: 60, job: "999", serving: "999")
        #expect(store.lastController(forSite: "s")?.wasSeenServing == true)
        #expect(store.lastController(forSite: "s")?.wasStoppedHere == false)
        try save("op-4", at: 70, stopped: "999")
        #expect(store.lastController(forSite: "s")?.wasStoppedHere == true)
        #expect(store.lastController(forSite: "s")?.jobID == "999")

        // A newer job has a life of its own: what was recorded of the last
        // one is not said of it.
        try save("op-5", at: 80, savedAt: 81, job: "1000")
        #expect(
            store.lastController(forSite: "s")
                == ClusterControllerHistory(
                    jobID: "1000", recordedAt: Date(timeIntervalSince1970: 81)))
        #expect(store.lastControllerJobID(forSite: "s") == "1000")

        // How the scheduler showed a job ended is that job's, and the latest
        // look is the one that counts.
        #expect(store.lastController(forSite: "s")?.lastSeenEndState == nil)
        try save("op-6", at: 90, job: "1000", ended: (job: "999", state: "FAILED"))
        #expect(store.lastController(forSite: "s")?.lastSeenEndState == nil)
        try save("op-7", at: 100, job: "1000", ended: (job: "1000", state: "CANCELLED"))
        #expect(store.lastController(forSite: "s")?.lastSeenEndState == "CANCELLED")
        try save("op-8", at: 110, ended: (job: "1000", state: "FAILED"))
        #expect(store.lastController(forSite: "s")?.lastSeenEndState == "FAILED")
        #expect(store.lastController(forSite: "s")?.isRecordedInFull == true)

        // A job that a record of an earlier build first named is not
        // recorded in full, whatever later records say of it. One that a
        // record of this build first named is, though an older record with
        // a later date names it too.
        try save("op-9", at: 120, job: "2000", inFull: false)
        try save("op-10", at: 130, job: "2000", serving: "2000")
        #expect(store.lastController(forSite: "s")?.isRecordedInFull == false)
        try save("op-11", at: 140, job: "3000")
        try save("op-12", at: 150, job: "3000", inFull: false)
        #expect(store.lastController(forSite: "s")?.jobID == "3000")
        #expect(store.lastController(forSite: "s")?.isRecordedInFull == true)
    }

    /// Every controller job the records name, newest first, each with its
    /// own life. A job that a later record names again is one job, and the
    /// limit stops the walk.
    @Test func theControllersAreNamedNewestFirstEachWithItsOwnLife() throws {
        let directory = try temporaryDirectory("operations-controllers")
        let store = ClusterOperationStore(rootDirectory: directory)
        func save(
            _ id: String, at: TimeInterval, job: String? = nil, serving: String? = nil,
            stopped: String? = nil, ended: (job: String, state: String)? = nil,
            inFull: Bool = true
        ) throws {
            var record = ClusterOperationRecord(
                operationID: id, siteID: "s", siteProfileHash: "h", target: .connected,
                startedAt: Date(timeIntervalSince1970: at),
                updatedAt: Date(timeIntervalSince1970: at))
            record.controllerJobID = job
            record.controllerServingJobID = serving
            record.controllerStoppedJobID = stopped
            record.controllerEndedJobID = ended?.job
            record.controllerEndedState = ended?.state
            record.recordsControllerLife = inFull
            try store.save(record)
        }
        #expect(store.controllers(forSite: "s").isEmpty)
        try save("op-1", at: 10, job: "100")
        try save("op-2", at: 20, job: "100", serving: "100")
        try save("op-3", at: 30, job: "200")
        try save("op-4", at: 40, job: "200", ended: (job: "200", state: "CANCELLED"))
        try save("op-5", at: 50, job: "300")
        try save("op-6", at: 60, stopped: "300")
        try save("op-7", at: 70, job: "400", inFull: false)

        let all = store.controllers(forSite: "s")
        #expect(all.map(\.jobID) == ["400", "300", "200", "100"])
        #expect(all.map(\.wasSeenServing) == [false, false, false, true])
        #expect(all.map(\.wasStoppedHere) == [false, true, false, false])
        #expect(all.map(\.lastSeenEndState) == [nil, nil, "CANCELLED", nil])
        #expect(all.map(\.isRecordedInFull) == [false, true, true, true])
        #expect(
            all.map(\.recordedAt)
                == [70, 50, 30, 10].map { Date(timeIntervalSince1970: $0) })
        // The first is the job `lastController` gives.
        #expect(all.first == store.lastController(forSite: "s"))

        #expect(store.controllers(forSite: "s", limit: 2).map(\.jobID) == ["400", "300"])
        #expect(store.controllers(forSite: "s", limit: 0).isEmpty)
        #expect(store.controllers(forSite: "elsewhere").isEmpty)

        // A job that a later record names again (it was adopted) is the
        // newest, is listed once, and keeps the date it was first named.
        try save("op-8", at: 80, job: "200")
        let again = store.controllers(forSite: "s")
        #expect(again.map(\.jobID) == ["200", "400", "300", "100"])
        #expect(again[0].recordedAt == Date(timeIntervalSince1970: 30))
        #expect(again[0].lastSeenEndState == "CANCELLED")
    }

    /// The two marks are written only where they are set, and a record
    /// written before they existed reads with neither.
    @Test func aRecordWithoutTheControllerMarksStillReads() throws {
        let directory = try temporaryDirectory("operations-controller-marks")
        let store = ClusterOperationStore(rootDirectory: directory)
        var record = ClusterOperationRecord(
            operationID: "op-old", siteID: "s", siteProfileHash: "h", target: .connected,
            startedAt: Date(timeIntervalSince1970: 10),
            updatedAt: Date(timeIntervalSince1970: 10))
        record.controllerJobID = "999"
        try store.save(record)
        let url = store.url(forSite: "s", operationID: "op-old")
        let written = try String(contentsOf: url, encoding: .utf8)
        #expect(!written.contains("controllerServingJobID"))
        #expect(!written.contains("controllerStoppedJobID"))
        let read = try #require(store.record(siteID: "s", operationID: "op-old"))
        #expect(read.controllerServingJobID == nil)
        #expect(read.controllerStoppedJobID == nil)
        #expect(read == record)

        record.controllerServingJobID = "999"
        record.controllerStoppedJobID = "999"
        record.controllerEndedJobID = "999"
        record.controllerEndedState = "FAILED"
        record.controllerEndedRunSeconds = 40
        try store.save(record)
        #expect(store.record(siteID: "s", operationID: "op-old") == record)

        // The bytes of a build before the controller's life was recorded:
        // none of these keys. The record reads, and says of itself that it
        // does not record that life, so a job it names is not judged by it.
        #expect(written.contains("recordsControllerLife"))
        var object = try #require(
            try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        for key in [
            "controllerServingJobID", "controllerStoppedJobID", "controllerEndedJobID",
            "controllerEndedState", "controllerEndedRunSeconds", "recordsControllerLife",
        ] {
            #expect(object.removeValue(forKey: key) != nil, "\(key)")
        }
        try JSONSerialization.data(withJSONObject: object).write(to: url)
        let earlier = try #require(store.record(siteID: "s", operationID: "op-old"))
        #expect(!earlier.recordsControllerLife)
        #expect(earlier.controllerJobID == "999")
        #expect(earlier.controllerEndedState == nil)
        #expect(earlier.controllerEndedRunSeconds == nil)
        #expect(store.lastController(forSite: "s")?.isRecordedInFull == false)
    }

    /// When an invocation first recorded a job as ended, and how long the
    /// job ran, where one read that from the site's accounting. Both are
    /// that job's, and a later record that names the end without a run time
    /// does not lose the one that was read.
    @Test func theLastControllerCarriesWhenItsEndWasFirstSeenAndHowLongItRan() throws {
        let directory = try temporaryDirectory("operations-controller-end")
        let store = ClusterOperationStore(rootDirectory: directory)
        func save(
            _ id: String, at: TimeInterval, job: String? = nil, ended: String? = nil,
            ranFor: Int? = nil
        ) throws {
            var record = ClusterOperationRecord(
                operationID: id, siteID: "s", siteProfileHash: "h", target: .connected,
                startedAt: Date(timeIntervalSince1970: at),
                updatedAt: Date(timeIntervalSince1970: at))
            record.controllerJobID = job
            record.controllerEndedJobID = ended
            record.controllerEndedState = ended == nil ? nil : "CANCELLED"
            record.controllerEndedRunSeconds = ranFor
            record.recordsControllerLife = true
            try store.save(record)
        }
        func last() throws -> ClusterControllerHistory {
            try #require(store.lastController(forSite: "s"))
        }
        try save("op-1", at: 10, job: "100")
        #expect(try last().endFirstSeenAt == nil)
        #expect(try last().recordedRunSeconds == nil)

        // Seen ended at 20 and again at 30: the first sighting is the date.
        try save("op-2", at: 20, job: "100", ended: "100")
        try save("op-3", at: 30, ended: "100")
        #expect(try last().endFirstSeenAt == Date(timeIntervalSince1970: 20))
        #expect(try last().recordedRunSeconds == nil)

        // The run time was read at 40. A later record of the end that gives
        // none (the accounting was not asked, or did not answer) loses
        // neither it nor the date.
        try save("op-4", at: 40, ended: "100", ranFor: 40)
        try save("op-5", at: 50, ended: "100")
        #expect(try last().recordedRunSeconds == 40)
        #expect(try last().endFirstSeenAt == Date(timeIntervalSince1970: 20))
        #expect(try last().lastSeenEndState == "CANCELLED")

        // A newer job has neither, though a record that names it also names
        // the end of the one before.
        try save("op-6", at: 60, job: "200")
        try save("op-7", at: 70, job: "200", ended: "100")
        #expect(try last().jobID == "200")
        #expect(try last().endFirstSeenAt == nil)
        #expect(try last().recordedRunSeconds == nil)
        #expect(store.controllers(forSite: "s").map(\.recordedRunSeconds) == [nil, 40])
    }

    // MARK: Pending bootstrap jobs (review finding 5)

    @Test func aPendingBootstrapJobRoundTripsAndIsResumedUntilItIsClosedOut() throws {
        // The whole point of the record: a bootstrap job submitted by one
        // process is findable by the NEXT one, so a retry after a sleep or a
        // dropped SSH session resumes it instead of queueing a second job.
        let directory = try temporaryDirectory("pending-bootstrap")
        let store = ClusterOperationStore(rootDirectory: directory)
        #expect(store.pendingBootstrapJob(forSite: "s") == nil)

        let submitted = Date(timeIntervalSince1970: 1_000)
        try store.recordPendingBootstrapJob(
            ClusterPendingBootstrapJob(
                siteID: "s", jobID: "4242",
                statusFile: "/scratch/me/ws/steerlab-bootstrap.x.status",
                planHash: "abc123", submittedAt: submitted))

        // A SEPARATE store object, as a second process would be.
        let reader = ClusterOperationStore(rootDirectory: directory)
        let pending = try #require(reader.pendingBootstrapJob(forSite: "s"))
        #expect(pending.jobID == "4242")
        #expect(pending.statusFile == "/scratch/me/ws/steerlab-bootstrap.x.status")
        #expect(pending.planHash == "abc123")
        #expect(pending.submittedAt == submitted)
        #expect(reader.lastBootstrapJobID(forSite: "s") == "4242")
        // It reads as work still in flight, so nothing treats it as done.
        #expect(reader.activeRecord(forSite: "s")?.bootstrapJobID == "4242")
        #expect(reader.records(forSite: "s").first?.steps.first?.status
            == .awaitingScheduler)

        // Another site's job is never this site's.
        #expect(reader.pendingBootstrapJob(forSite: "other") == nil)

        // A LATER terminal record does not hide the still-pending job…
        var later = ClusterOperationRecord(
            operationID: "op-later", siteID: "s", siteProfileHash: "h",
            target: .bootstrapped, startedAt: Date(timeIntervalSince1970: 2_000))
        later.state = .failed
        try store.save(later)
        #expect(reader.pendingBootstrapJob(forSite: "s")?.jobID == "4242")

        // …and closing the job out is what finally stops the resume.
        store.finishPendingBootstrapJob(
            forSite: "s", jobID: "4242", succeeded: true, message: "bootstrap ok")
        #expect(reader.pendingBootstrapJob(forSite: "s") == nil)
        // Closing an unknown job is a no-op, never a crash or a new record.
        store.finishPendingBootstrapJob(
            forSite: "s", jobID: "9999", succeeded: false, message: "gone")
        #expect(reader.records(forSite: "s").count == 2)
    }

    /// A job that has its verdict is not pending, whatever state the record
    /// that names it is in. `ensure` leaves such a record: it names the job
    /// it followed, and ends `planned` when the rung is still not satisfied.
    /// A record whose bootstrap step is still awaiting the scheduler is
    /// pending, as before.
    @Test func aJobWhoseBootstrapStepHasAVerdictIsNotPending() throws {
        let store = ClusterOperationStore(
            rootDirectory: try temporaryDirectory("pending-concluded"))
        for (status, pending) in [
            (ClusterOperationStepRecord.Status.failed, false), (.succeeded, false),
            (.awaitingScheduler, true), (.running, true),
        ] {
            var record = ClusterOperationRecord(
                operationID: "op-ensure", siteID: "s", siteProfileHash: "h",
                target: .bootstrapped, state: .planned,
                startedAt: Date(timeIntervalSince1970: 1_000))
            record.bootstrapJobID = "4242"
            record.bootstrapPlanHash = "abc123"
            record.note(step: .bootstrapApply, status: status, message: "m")
            try store.save(record)
            #expect(
                (store.pendingBootstrapJob(forSite: "s") != nil) == pending, "\(status)")
            if pending {
                #expect(store.pendingBootstrapJob(forSite: "s")?.planHash == "abc123")
            }
        }
    }

    @Test func recordWritesAreAtomicAndNeverLeaveAPartialFile() throws {
        let directory = try temporaryDirectory("atomic")
        let store = ClusterOperationStore(rootDirectory: directory)
        var record = ClusterOperationRecord(
            operationID: "op", siteID: "s", siteProfileHash: "h", target: .connected)
        for iteration in 0..<25 {
            record.note(
                step: .validate, status: .running, message: "pass \(iteration)")
            try store.save(record)
            // Every intermediate state on disk is a COMPLETE, decodable
            // record — the atomic replace never exposes a truncated file.
            let onDisk = try #require(store.record(siteID: "s", operationID: "op"))
            #expect(onDisk.steps.first?.message == "pass \(iteration)")
        }
        let names = try FileManager.default.contentsOfDirectory(
            atPath: store.directory(forSite: "s").path)
        #expect(names.filter { $0.hasSuffix(".json") } == ["op.json"])
    }

    @Test func siteIdentifiersCannotEscapeTheStoreDirectory() {
        #expect(ClusterOperationStore.safeComponent("../../etc") == "------etc")
        #expect(ClusterOperationStore.safeComponent("..") == "--")
        #expect(ClusterOperationStore.safeComponent("") == "site")
        #expect(ClusterOperationStore.safeComponent("example-hpc") == "example-hpc")
        let store = ClusterOperationStore(rootDirectory: URL(filePath: "/tmp/root"))
        #expect(!store.directory(forSite: "../escape").path.contains(".."))
    }

    // MARK: Operation store — per-site exclusion

    @Test func theSecondCallerObservesInsteadOfStartingADuplicate() throws {
        let directory = try temporaryDirectory("lock")
        let store = ClusterOperationStore(rootDirectory: directory)

        // Caller A starts an operation and takes the site lock.
        let held = try #require(try store.acquireLock(siteID: "example-hpc"))
        var running = ClusterOperationRecord(
            operationID: "op-a", siteID: "example-hpc", siteProfileHash: "h",
            target: .connected)
        running.state = .pending
        running.controllerJobID = "47207294"
        try store.save(running)

        // Caller B — a separate store object, as a second process would be —
        // cannot take the lock, and finds the operation to report instead.
        let second = ClusterOperationStore(rootDirectory: directory)
        #expect(try second.acquireLock(siteID: "example-hpc") == nil)
        let observed = try #require(second.activeRecord(forSite: "example-hpc"))
        #expect(observed.operationID == "op-a")
        #expect(observed.controllerJobID == "47207294")

        // A DIFFERENT site is never blocked by this one.
        let otherSite = try second.acquireLock(siteID: "other")
        #expect(otherSite != nil)
        otherSite?.release()

        // Once A releases, B may proceed.
        held.release()
        let acquired = try second.acquireLock(siteID: "example-hpc")
        #expect(acquired != nil)
        acquired?.release()
    }

    @Test func releasingTheLockTwiceIsHarmless() throws {
        let directory = try temporaryDirectory("lock-release")
        let store = ClusterOperationStore(rootDirectory: directory)
        let lock = try #require(try store.acquireLock(siteID: "s"))
        lock.release()
        lock.release()
        let again = try store.acquireLock(siteID: "s")
        #expect(again != nil)
    }

    // MARK: Vocabulary invariants

    @Test func targetsAreOrderedAndParseBothSpellings() {
        #expect(ClusterLifecycleTarget.authenticated < .connected)
        #expect(ClusterLifecycleTarget.allCases.map(\.order) == Array(0..<6))
        #expect(ClusterLifecycleTarget.parse("code-deployed") == .codeDeployed)
        #expect(ClusterLifecycleTarget.parse("codeDeployed") == .codeDeployed)
        #expect(ClusterLifecycleTarget.parse("nope") == nil)
        // Each step serves exactly one rung, and no step outranks connected.
        for step in ClusterLifecycleStep.allCases {
            #expect(step.target <= .connected)
        }
    }

    @Test func permissionsAreIndividualAndNameThemselvesStably() {
        #expect(ClusterLifecyclePermissions.allMutations.identifiers
            == ["push", "bootstrap", "controller-start"])
        #expect(ClusterLifecyclePermissions.push.flags == ["--allow-push"])
        #expect(ClusterLifecyclePermissions.parse(identifier: "controller-start")
            == .controllerStart)
        // The auth terminal is NOT part of the mutation bundle.
        #expect(!ClusterLifecyclePermissions.allMutations.contains(.openAuthTerminal))
    }

    @Test func statesMapToTheDocumentedExitCodes() {
        #expect(ClusterLifecycleState.ready.exitCode == 0)
        #expect(ClusterLifecycleState.needsHumanAuthentication.exitCode == 10)
        #expect(ClusterLifecycleState.needsApproval.exitCode == 11)
        #expect(ClusterLifecycleState.pending.exitCode == 12)
        #expect(ClusterLifecycleState.degraded.exitCode == 13)
        #expect(ClusterLifecycleState.blocked.exitCode == 64)
        #expect(ClusterLifecycleState.failed.exitCode == 70)
    }
}
