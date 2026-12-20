import Foundation
import Observation

// MARK: - Evidence auto-import (WS3.1 — results come home by default)

/// One evidence bundle eligible for import: assembled from a succeeded
/// server job's result payload (the RICHER source — it carries the
/// server-stamped bundle SHA-256) or from the housekeeping status's
/// `evidence.bundles` list (path + run id only).
public struct EvidenceCandidate: Sendable, Equatable, Identifiable {
    public var bundlePath: String
    public var runId: String?
    public var jobId: String?
    /// Server-stamped bundle hash when known — cross-checked before
    /// extraction by the existing verified importer.
    public var sha256: String?
    /// True when this bundle is a FAILURE RECORD packaged from a job that
    /// did not complete (retention 2026-07-24). It imports and verifies
    /// exactly like any other bundle — the data in it is real — but it is
    /// never a completed result, and every surface that shows it says so.
    public var isPartial: Bool
    /// The server's error string for a partial bundle, so a row can explain
    /// itself without another round trip.
    public var failureSummary: String?
    /// What the job's record says about this archive that does not stop
    /// its import (`EvidenceReadiness.advisory(jobResult:)`): shown with
    /// the import, and kept in the ledger entry it writes.
    public var advisory: EvidenceAdvisory?

    public var id: String { bundlePath }

    public init(bundlePath: String, runId: String? = nil, jobId: String? = nil,
                sha256: String? = nil, isPartial: Bool = false,
                failureSummary: String? = nil, advisory: EvidenceAdvisory? = nil) {
        self.bundlePath = bundlePath
        self.runId = runId
        self.jobId = jobId
        self.sha256 = sha256
        self.isPartial = isPartial
        self.failureSummary = failureSummary
        self.advisory = advisory
    }
}

/// Auto-import service: while a cluster site is connected (and the per-site
/// flag allows it), poll the durable-job list on a modest interval, download
/// every succeeded run job's evidence bundle that is not yet in the local
/// ledger, run it through the EXISTING hash-verified importer
/// (`EvidenceBundleImporter` — per-file manifest check, unlisted files
/// refuse), and record the import in
/// `<workspace>/.steerlab/imported-remote.json`.
///
/// Failures are never silent: each bundle keeps its last error + attempt
/// count, retries back off exponentially, and retries cap out visibly
/// ("use Import now / the manual path") instead of looping forever. The
/// `events` feed is the observable record for the Activity surfaces and the
/// health card badge.
@Observable @MainActor
public final class EvidenceAutoImportService {

    // MARK: Ledger

    /// One imported bundle. `sha256` is the server-stamped bundle hash when
    /// it was known at import time (per-file verification happened either
    /// way — this is provenance, not the proof).
    public struct LedgerEntry: Codable, Sendable, Equatable {
        public var bundlePath: String
        public var runId: String?
        public var importedAt: String
        public var sha256: String?
        /// True when this entry recorded a FAILURE record rather than a
        /// result (retention 2026-07-24). Defaults false so ledgers written
        /// before partial import existed decode unchanged — every entry
        /// they hold was, correctly, a completed run.
        public var isPartial: Bool = false
        /// Only entries created after the verified importer succeeds carry
        /// this marker. Legacy presence-only entries cannot suppress a retry.
        /// This is not a cleanup receipt or a claim about current remote origin.
        public var contentsVerified: Bool
        public var origin: EvidenceImportOrigin?
        public var custodyReceiptSHA256: String?
        public var archiveSHA256: String?
        /// What the job's record said about this archive when it was
        /// imported (`EvidenceReadiness.advisory(jobResult:)`), so it is
        /// still said when the workspace is opened again. Absent in
        /// entries written before it, and where the record said nothing.
        public var evidenceAdvisory: EvidenceAdvisory?

        public init(bundlePath: String, runId: String?, importedAt: String,
                    sha256: String?, isPartial: Bool = false,
                    contentsVerified: Bool = false, origin: EvidenceImportOrigin? = nil,
                    custodyReceiptSHA256: String? = nil, archiveSHA256: String? = nil,
                    evidenceAdvisory: EvidenceAdvisory? = nil) {
            self.bundlePath = bundlePath
            self.runId = runId
            self.importedAt = importedAt
            self.sha256 = sha256
            self.isPartial = isPartial
            self.contentsVerified = contentsVerified
            self.origin = origin
            self.custodyReceiptSHA256 = custodyReceiptSHA256
            self.archiveSHA256 = archiveSHA256
            self.evidenceAdvisory = evidenceAdvisory
        }

        /// Hand-written so a LEGACY ledger still decodes. Swift's
        /// synthesized `init(from:)` does not fall back to a property's
        /// default value for a missing key — it throws — so relying on
        /// `isPartial`'s default would have made every pre-2026-07-24
        /// ledger fail to decode, silently reset to empty, and re-import
        /// every bundle it already knew about.
        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            bundlePath = try container.decode(String.self, forKey: .bundlePath)
            runId = try container.decodeIfPresent(String.self, forKey: .runId)
            importedAt = try container.decode(String.self, forKey: .importedAt)
            sha256 = try container.decodeIfPresent(String.self, forKey: .sha256)
            isPartial = try container.decodeIfPresent(
                Bool.self, forKey: .isPartial) ?? false
            contentsVerified = try container.decodeIfPresent(
                Bool.self, forKey: .contentsVerified) ?? false
            origin = try container.decodeIfPresent(EvidenceImportOrigin.self, forKey: .origin)
            custodyReceiptSHA256 = try container.decodeIfPresent(String.self, forKey: .custodyReceiptSHA256)
            archiveSHA256 = try container.decodeIfPresent(String.self, forKey: .archiveSHA256)
            // An advisory this reader cannot read is not a reason to lose
            // the entry, which would import the bundle again.
            evidenceAdvisory = try? container.decodeIfPresent(
                EvidenceAdvisory.self, forKey: .evidenceAdvisory)
        }
    }

    // MARK: Events

    public enum Outcome: Sendable, Equatable {
        case imported(runDirectory: String)
        /// The server answered a structured skip: the run directory is a
        /// failure record with nothing to bundle (a refused continuation's
        /// ledger-only pipeline dir, 2026-08-11). Noted with the server's
        /// reason; never a failure, never a ledger entry — the chain may
        /// still be resumed and produce evidence later.
        case skippedUnbundleable(note: String)
        case failed(String)
        case refused(code: String, repairAction: String)
        /// An automatic DECISION not to transfer right now (2026-09-13
        /// incident): the settle window after launch, the per-pass cap, or
        /// a build-script launch check. Never a failure; the reason says
        /// when or how the work proceeds.
        case deferred(reason: String)
    }

    public struct ImportEvent: Sendable, Equatable, Identifiable {
        public let id: UUID
        public var date: Date
        public var bundlePath: String
        public var runId: String?
        public var outcome: Outcome
        public var origin: EvidenceImportOrigin
        /// For an import: what the job's record said about the archive
        /// that did not stop it (`EvidenceReadiness.advisory(jobResult:)`).
        public var advisory: EvidenceAdvisory?

        public init(
            id: UUID = UUID(), date: Date, bundlePath: String, runId: String?,
            outcome: Outcome, origin: EvidenceImportOrigin,
            advisory: EvidenceAdvisory? = nil
        ) {
            self.id = id
            self.date = date
            self.bundlePath = bundlePath
            self.runId = runId
            self.outcome = outcome
            self.origin = origin
            self.advisory = advisory
        }
    }

    public struct FailureRecord: Sendable, Equatable {
        public var message: String
        public var attempts: Int
        public var nextRetryAt: Date
        public var exhausted: Bool
    }

    public struct Configuration: Sendable {
        public var pollInterval: Duration = .seconds(60)
        /// First-retry delay; doubles per attempt up to `retryCap`.
        public var retryBase: TimeInterval = 120
        public var retryCap: TimeInterval = 3600
        /// After this many failed attempts the bundle stops auto-retrying
        /// (still visible, still manually importable).
        public var maxAttempts: Int = 6
        public var maxEvents: Int = 200
        /// The first AUTOMATIC pass runs no earlier than this after
        /// `startPolling()` (2026-09-13 incident: a launch-check app began
        /// importing within seconds of starting). Explicit "Import now" and
        /// a forced `runOnce` are unaffected — a person asked.
        public var settleDelay: Duration = .seconds(60)
        /// How many NEW bundles one automatic pass may transfer. A cold
        /// ledger against a controller with months of succeeded jobs works
        /// through them a few per tick, visibly, instead of stampeding; the
        /// rest are recorded as deferred and picked up by later passes.
        public var maxImportsPerPass: Int = 5

        public init() {}
    }

    // MARK: Observable state

    public private(set) var events: [ImportEvent] = []
    public private(set) var failures: [EvidenceImportKey: FailureRecord] = [:]
    public private(set) var ledgerEntries: [LedgerEntry] = []
    public private(set) var isImporting = false
    public private(set) var lastCheckedAt: Date?
    /// One-line summary of the last pass, for status rows.
    public private(set) var lastSummary: String?
    /// When the settle window closes and automatic passes may transfer; nil
    /// until `startPolling()` (or the first automatic tick) arms it.
    public private(set) var settleDeadline: Date?
    /// True while the poll loop exists (never under a launch check).
    public var isPolling: Bool { pollTask != nil }
    /// The gate every download from this service passes through — the
    /// shared one in production; a test may inject its own to observe.
    @ObservationIgnored public var transferGate: EvidenceTransferGate = .shared
    @ObservationIgnored private var settleDeferralPublished = false

    // MARK: Wiring

    public let workspaceRoot: URL
    public var configuration = Configuration()
    /// The shared connection registry; the service is inert without it
    /// unless test seams are injected.
    @ObservationIgnored private weak var cluster: ClusterConnectionStore?
    /// Test seams: when set, they replace the live client calls.
    @ObservationIgnored private let fetchJobsOverride:
        (@Sendable () async throws -> [RemoteJobRecord])?
    @ObservationIgnored private let performImportOverride:
        (@Sendable (EvidenceCandidate) async throws -> URL)?
    @ObservationIgnored private let packageEvidenceOverride:
        (@Sendable (String) async throws
            -> ClusterClient.EvidencePackageReceipt)?
    @ObservationIgnored private let originProvider: (@MainActor () -> EvidenceImportOrigin?)?
    @ObservationIgnored private let now: @Sendable () -> Date
    @ObservationIgnored private var pollTask: Task<Void, Never>?

    public init(
        workspaceRoot: URL,
        cluster: ClusterConnectionStore? = nil,
        originProvider: (@MainActor () -> EvidenceImportOrigin?)? = nil,
        fetchJobs: (@Sendable () async throws -> [RemoteJobRecord])? = nil,
        performImport: (@Sendable (EvidenceCandidate) async throws -> URL)? = nil,
        packageEvidence: (@Sendable (String) async throws
            -> ClusterClient.EvidencePackageReceipt)? = nil,
        now: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.workspaceRoot = workspaceRoot.standardizedFileURL.resolvingSymlinksInPath()
        self.cluster = cluster
        self.originProvider = originProvider
        self.fetchJobsOverride = fetchJobs
        self.performImportOverride = performImport
        self.packageEvidenceOverride = packageEvidence
        self.now = now
        self.ledgerEntries = Self.loadLedger(at: Self.ledgerURL(workspaceRoot: workspaceRoot))
    }

    // MARK: Ledger IO (static, unit-tested round-trip)

    public static func ledgerURL(workspaceRoot: URL) -> URL {
        workspaceRoot.appending(components: ".steerlab", "imported-remote.json")
    }

    /// Absent or unreadable file → empty ledger (create-on-first-write).
    public static func loadLedger(at url: URL) -> [LedgerEntry] {
        guard let data = try? Data(contentsOf: url) else { return [] }
        return (try? JSONDecoder().decode([LedgerEntry].self, from: data)) ?? []
    }

    public static func saveLedger(_ entries: [LedgerEntry], to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(entries)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }

    // MARK: Candidate extraction (pure, unit-tested)

    /// Candidate from a durable job record: succeeded, evidence-capable kind
    /// (same rule as the manual Import buttons), and a bundle path in the
    /// result payload. Carries the server-stamped bundle SHA-256 when
    /// present.
    public static func candidate(fromJob job: RemoteJobRecord) -> EvidenceCandidate? {
        // A job qualifies as a RESULT (succeeded, evidence-capable kind) or
        // as a FAILURE RECORD (retention 2026-07-24) — both come home; only
        // the first is ever citable, and `isPartial` is what carries that
        // distinction into the ledger and the UI.
        let isPartial: Bool
        if ExperimentPanel.jobOffersEvidenceImport(kind: job.kind, state: job.status) {
            isPartial = false
        } else if ExperimentPanel.jobOffersPartialEvidenceImport(job) {
            isPartial = true
        } else {
            return nil
        }
        guard let result = job.result else { return nil }
        // A record that says its evidence is not ready offers nothing,
        // whatever else it carries: an archive it still names is not one
        // the engine verified against the run (`EvidenceReadiness`). Nor
        // does one that names a path under two digests: nothing is brought
        // home on a guess, and the Import button says why. The path and the
        // digest are read together (`EvidenceReadiness.offer`).
        guard
            case .archive(let bundlePath, let sha) = EvidenceReadiness.offer(jobResult: result)
        else { return nil }
        let value = JSONValue.object(result)
        let runDirectory = string(in: value, at: ["runResult", "runDirectory"])
            ?? string(in: value, at: ["runDirectory"])
        let runId = runDirectory.map { URL(filePath: $0).lastPathComponent }
            ?? runID(fromBundlePath: bundlePath)
        return EvidenceCandidate(
            bundlePath: bundlePath, runId: runId, jobId: job.id, sha256: sha,
            isPartial: isPartial, failureSummary: job.failureSummary,
            advisory: EvidenceReadiness.advisory(jobResult: result))
    }

    public static func candidates(fromJobs jobs: [RemoteJobRecord]) -> [EvidenceCandidate] {
        var seen = Set<String>()
        return jobs.compactMap(candidate(fromJob:)).filter { seen.insert($0.bundlePath).inserted }
    }

    /// Candidates from the housekeeping status (no hash — the per-file
    /// manifest verification inside the importer still applies).
    ///
    /// Only an archive that is a run's evidence becomes a candidate, by the
    /// one rule (`EvidenceArchiveName`): an archive that a corrected one
    /// beside it supersedes is not offered, and the corrected one is a
    /// candidate for the run itself, never for `<run>.repaired-<n>`. The
    /// engine's list already follows the rule; this holds against one that
    /// lists every archive as it finds it.
    public static func candidates(
        fromHousekeepingBundles bundles: [HousekeepingEvidenceBundle]
    ) -> [EvidenceCandidate] {
        // The rule is over ONE run directory's archives.
        func place(_ path: String) -> (directory: String, name: String) {
            guard let slash = path.lastIndex(of: "/") else { return ("", path) }
            return (String(path[..<slash]), String(path[path.index(after: slash)...]))
        }
        var names: [String: [String]] = [:]
        for bundle in bundles {
            guard let path = bundle.path, !path.isEmpty else { continue }
            let (directory, name) = place(path)
            names[directory, default: []].append(name)
        }
        let superseded = names.mapValues { Set(EvidenceArchiveName.superseded(in: $0)) }
        var seen = Set<String>()
        return bundles.compactMap { bundle -> EvidenceCandidate? in
            guard let path = bundle.path, !path.isEmpty else { return nil }
            let (directory, name) = place(path)
            if superseded[directory]?.contains(name) == true { return nil }
            let partial = path.hasSuffix(".partial.evidence-bundle.tar.gz")
            // A corrected archive is the run's: the id comes from its name,
            // whatever a list that predates the rule called it.
            let corrected = (EvidenceArchiveName.parse(name)?.generation ?? 0) > 0
            return EvidenceCandidate(
                bundlePath: path,
                runId: partial || corrected
                    ? runID(fromBundlePath: path)
                    : (bundle.runId ?? runID(fromBundlePath: path)),
                jobId: bundle.jobId,
                sha256: nil, isPartial: partial)
        }
        .filter { seen.insert($0.bundlePath).inserted }
    }

    /// The run an evidence archive belongs to, from its file name:
    /// `<run_id>.evidence-bundle.tar.gz`, `<run_id>.partial.…`, and
    /// `<run_id>.repaired-<n>.…` are all archives of `<run_id>`; nil for
    /// other names (`EvidenceArchiveName`).
    public static func runID(fromBundlePath path: String) -> String? {
        EvidenceArchiveName.parse(URL(filePath: path).lastPathComponent)?.runId
    }

    private static func string(in value: JSONValue, at keyPath: [String]) -> String? {
        guard let first = keyPath.first else {
            if case .string(let string) = value { return string }
            return nil
        }
        guard case .object(let object) = value, let child = object[first] else { return nil }
        return string(in: child, at: Array(keyPath.dropFirst()))
    }

    // MARK: Queries for the UI

    public func isImported(candidate: EvidenceCandidate, origin: EvidenceImportOrigin) -> Bool {
        guard origin.isComplete, origin.workspaceRoot == workspaceRoot,
            let stamp = candidate.sha256, !stamp.isEmpty else { return false }
        return ledgerEntries.contains {
            $0.bundlePath == candidate.bundlePath && $0.contentsVerified
                && $0.origin == origin && $0.sha256 == stamp
        }
    }

    public func importedRunIDs(origin: EvidenceImportOrigin) -> Set<String> {
        guard origin.isComplete, origin.workspaceRoot == workspaceRoot else { return [] }
        return Set(ledgerEntries.filter {
            $0.contentsVerified && $0.origin == origin && !$0.isPartial
        }.compactMap(\.runId))
    }

    /// What the record said about this archive when it was imported, as
    /// the ledger keeps it; nil when it said nothing, or the archive is not
    /// imported from this origin. The latest import of the same bytes wins.
    /// The Server Jobs row shows it again beside "imported ✓", so a
    /// workspace opened later still says it.
    public func advisory(
        ofImported candidate: EvidenceCandidate, origin: EvidenceImportOrigin
    ) -> EvidenceAdvisory? {
        guard origin.isComplete, origin.workspaceRoot == workspaceRoot,
            let stamp = candidate.sha256, !stamp.isEmpty else { return nil }
        return ledgerEntries.last {
            $0.bundlePath == candidate.bundlePath && $0.contentsVerified
                && $0.origin == origin && $0.sha256 == stamp
        }?.evidenceAdvisory
    }

    /// `withheld` is the server's list of archives it keeps and does not
    /// offer (those of a run whose evidence is not ready,
    /// `EvidenceReadiness`). The engine's `bundles` already leaves them
    /// out; an archive named in both is not a candidate.
    public func pendingCandidates(
        fromHousekeepingBundles bundles: [HousekeepingEvidenceBundle],
        withheld: [HousekeepingEvidenceBundle] = [], origin: EvidenceImportOrigin
    ) -> [EvidenceCandidate] {
        let apart = Set(withheld.compactMap(\.path))
        return Self.candidates(fromHousekeepingBundles: bundles)
            .filter { !apart.contains($0.bundlePath) }
            .filter { !isImported(candidate: $0, origin: origin) }
    }


    public func failure(for candidate: EvidenceCandidate, origin: EvidenceImportOrigin) -> FailureRecord? {
        failures[EvidenceImportKey(candidate: candidate, origin: origin)]
    }

    private var currentOrigin: EvidenceImportOrigin? {
        if let originProvider { return originProvider() }
        return cluster?.evidenceImportOrigin
    }

    private func isCurrent(_ origin: EvidenceImportOrigin) -> Bool {
        origin == currentOrigin && origin.workspaceRoot == workspaceRoot
    }

    // MARK: Polling lifecycle

    /// Start the background poll loop (idempotent). Each tick is a no-op
    /// unless a cluster site is connected and its auto-import flag is on.
    public func startPolling() {
        guard pollTask == nil else { return }
        if LaunchCheckMode.isActive {
            // A build-script launch check: no poll loop at all. Recorded in
            // the feed so the decision is observable, not a network attempt
            // (nothing was tried).
            publishDecision(Self.launchCheckReason)
            return
        }
        armSettleWindow()
        let settle = configuration.settleDelay
        pollTask = Task { [weak self] in
            // Settle first: the app has just launched (or a workspace just
            // switched). Nothing transfers until the window closes.
            try? await Task.sleep(for: settle)
            while !Task.isCancelled {
                // Strong only for the iteration: the loop ends when the
                // owning store releases the service.
                guard let self else { return }
                await self.runOnce()
                let interval = self.configuration.pollInterval
                try? await Task.sleep(for: interval)
            }
        }
    }

    public func stopPolling() {
        pollTask?.cancel()
        pollTask = nil
    }

    static let launchCheckReason =
        "launch check: offline mode — evidence auto-import neither polls nor transfers"

    /// Start the settle window (idempotent) and record the decision once.
    private func armSettleWindow() {
        guard settleDeadline == nil else { return }
        let seconds = Double(configuration.settleDelay.components.seconds)
        settleDeadline = now().addingTimeInterval(seconds)
        publishDecision(
            "auto-import armed — the first automatic pass transfers no earlier "
            + "than \(Int(seconds)) s from now; Import now is immediate")
    }

    /// Why an automatic tick may not do work right now, or nil when it may.
    private var automaticTickDeferral: String? {
        guard let cluster else { return "no connection registry" }
        guard case .server = cluster.activeWorkspace else { return "local workspace" }
        guard cluster.capabilities != nil else { return "not connected" }
        guard cluster.activeAutoImportEnabled else { return "auto-import is off for this site" }
        if settleDeadline == nil { armSettleWindow() }
        if let settleDeadline, now() < settleDeadline {
            let remaining = Int(settleDeadline.timeIntervalSince(now()).rounded(.up))
            return "settling — the first automatic pass runs in \(remaining) s"
        }
        return nil
    }

    /// One pass: fetch jobs, extract candidates, import what the ledger does
    /// not know. `force` bypasses the enabled/connected ELIGIBILITY gate (a
    /// "check now" — it still needs a client unless test seams are
    /// injected); per-bundle retry backoff is ALWAYS honored here — only an
    /// explicit `importNow` retries a backing-off bundle early. Returns the
    /// events this pass produced.
    @discardableResult
    public func runOnce(force: Bool = false) async -> [ImportEvent] {
        guard !isImporting else { return [] }
        if LaunchCheckMode.isActive {
            // A pass under a launch check IS a network attempt someone
            // scheduled — refused here and counted against the verdict.
            LaunchCheckMode.recordBlockedAttempt("evidence auto-import pass")
            return [publishDecision(Self.launchCheckReason)]
        }
        if !force, let reason = automaticTickDeferral {
            // Settling is the one deferral worth a feed entry, and once: the
            // quiet gates (local workspace, disconnected, switched off) were
            // never doing work and say so on their own surfaces.
            guard reason.hasPrefix("settling"), !settleDeferralPublished else { return [] }
            settleDeferralPublished = true
            return [publishDecision(reason)]
        }
        guard let origin = currentOrigin, isCurrent(origin) else { return [] }
        let client = cluster?.client
        guard fetchJobsOverride != nil || client != nil else { return [] }
        isImporting = true
        defer { isImporting = false }
        lastCheckedAt = now()
        let jobs: [RemoteJobRecord]
        do {
            jobs = try await fetchJobs(client: client)
        } catch {
            lastSummary = "could not list server jobs: \(error.localizedDescription)"
            return []
        }
        let produced = await importAll(
            candidates: Self.candidates(fromJobs: jobs), bypassBackoff: false, client: client, origin: origin)
        summarize(produced)
        return produced
    }

    /// Import an explicit candidate list (the health card's Import now with
    /// housekeeping bundles, or a single job row's import button). A direct
    /// user action retries immediately, backoff or not.
    @discardableResult
    public func importNow(candidates: [EvidenceCandidate], origin: EvidenceImportOrigin) async -> [ImportEvent] {
        guard !isImporting else { return [] }
        isImporting = true
        defer { isImporting = false }
        let client = isCurrent(origin) ? cluster?.client : nil
        let produced = await importAll(candidates: candidates, bypassBackoff: true, client: client, origin: origin)
        summarize(produced)
        return produced
    }

    @discardableResult
    public func importNow(job: RemoteJobRecord, origin: EvidenceImportOrigin) async -> ImportEvent? {
        guard let candidate = Self.candidate(fromJob: job) else { return nil }
        return await importNow(candidates: [candidate], origin: origin).first
    }

    /// One-click import for a dead/parked pipeline chain (2026-08-06, a
    /// replication-run incident): package the chain's evidence ON the server —
    /// the packager walks `pipeline.json` to every completed stage run —
    /// then run the bundle through the exact verified path the auto-import
    /// uses: download, server-stamped SHA-256, `EvidenceBundleImporter`,
    /// and `EvidenceRevisionAdoption` (the reconciliation the incident's
    /// manual recovery skipped, which made analyze refuse on the
    /// auto-pinned revision's epoch diff). The runs of a chain the server
    /// could not finish still come home this way; a bundle stamped
    /// incomplete imports as a partial, never as a completed result.
    @discardableResult
    public func importPipeline(runID: String, origin: EvidenceImportOrigin) async -> ImportEvent? {
        guard !isImporting else { return nil }
        guard isCurrent(origin) else {
            return publish(candidate: .init(bundlePath: "", runId: runID),
                outcome: .refused(code: "evidenceContextChanged", repairAction: EvidenceImportOrigin.changedRepair), origin: origin)
        }
        isImporting = true
        defer { isImporting = false }
        let client = cluster?.client
        do {
            let receipt = try await packageEvidence(runDirectory: runID, client: client)
            if receipt.skipped == true {
                // A failure record with nothing to bundle — noted, never
                // failed, never ledgered (a later resume can still produce
                // evidence, and the ledger would suppress its import).
                let note = receipt.reason
                    ?? "the server reported a failure record with nothing to bundle"
                lastSummary = "pipeline '\(runID)' skipped — \(note)"
                return publish(
                    candidate: EvidenceCandidate(
                        bundlePath: "", runId: receipt.runID ?? runID),
                    outcome: .skippedUnbundleable(note: note), origin: origin)
            }
            guard let bundlePath = receipt.bundlePath else {
                lastSummary = "server packaged pipeline '\(runID)' but "
                    + "returned no bundle path — nothing imported"
                return nil
            }
            let candidate = EvidenceCandidate(
                bundlePath: bundlePath,
                runId: receipt.runID ?? runID,
                sha256: receipt.bundleSha256,
                isPartial: receipt.evidenceComplete != true)
            return await importAll(candidates: [candidate], bypassBackoff: true, client: client, origin: origin).first
        } catch {
            lastSummary = "could not package pipeline '\(runID)' on the "
                + "server: \(String(describing: error))"
            return nil
        }
    }

    private func packageEvidence(
        runDirectory: String, client: ClusterClient?
    ) async throws -> ClusterClient.EvidencePackageReceipt {
        if let packageEvidenceOverride {
            return try await packageEvidenceOverride(runDirectory)
        }
        guard let client else {
            throw ChatServiceError(
                reason: "no connected server client for evidence packaging")
        }
        return try await client.packageEvidence(runDirectory: runDirectory)
    }

    // MARK: Internals

    private func fetchJobs(client: ClusterClient?) async throws -> [RemoteJobRecord] {
        if let fetchJobsOverride { return try await fetchJobsOverride() }
        guard let client else { return [] }
        return try await client.jobs()
    }

    private func importAll(
        candidates: [EvidenceCandidate], bypassBackoff: Bool, client: ClusterClient?, origin: EvidenceImportOrigin
    ) async -> [ImportEvent] {
        var produced: [ImportEvent] = []
        // Automatic passes are capped (2026-09-13 incident): a cold ledger
        // works through a controller's backlog a few bundles per tick.
        var attempted = 0
        var deferredCandidates = 0
        for candidate in candidates {
            guard isCurrent(origin), client == nil || cluster?.connectionProfile == client?.profile else {
                produced.append(publish(candidate: candidate,
                    outcome: .refused(code: "evidenceContextChanged", repairAction: EvidenceImportOrigin.changedRepair), origin: origin))
                continue
            }
            guard bypassBackoff || !isImported(candidate: candidate, origin: origin) else { continue }
            let key = EvidenceImportKey(candidate: candidate, origin: origin)
            if !bypassBackoff, let failure = failures[key],
                failure.exhausted || now() < failure.nextRetryAt
            {
                continue  // backing off (or capped out) — not silent: `failures` shows it
            }
            if !bypassBackoff, attempted >= configuration.maxImportsPerPass {
                deferredCandidates += 1
                continue
            }
            attempted += 1
            do {
                let imported = try await performImport(candidate, client: client, origin: origin)
                try appendLedger(for: candidate, origin: origin, custody: imported.custody)
                failures[key] = nil
                produced.append(
                    publish(candidate: candidate, outcome: .imported(runDirectory: imported.directory.path),
                            origin: origin, advisory: candidate.advisory))
            } catch {
                let message = String(describing: error)
                recordFailure(key: key, message: message)
                produced.append(publish(candidate: candidate, outcome: .failed(message), origin: origin))
            }
        }
        if deferredCandidates > 0 {
            produced.append(publishDecision(
                "\(deferredCandidates) more bundle\(deferredCandidates == 1 ? "" : "s") wait for "
                + "the next pass (at most \(configuration.maxImportsPerPass) per automatic pass; "
                + "Import now takes them immediately)", origin: origin))
        }
        return produced
    }

    private func performImport(
        _ candidate: EvidenceCandidate, client: ClusterClient?, origin: EvidenceImportOrigin
    ) async throws -> (directory: URL, custody: EvidenceImportResult?) {
        if let performImportOverride { return (try await performImportOverride(candidate), nil) }
        guard let client else {
            throw ChatServiceError(reason: "no connected server client for evidence import")
        }
        // An operation owns its downloaded bytes even if another server uses
        // the same archive basename or another import starts concurrently.
        let downloads = workspaceRoot.appending(
            components: ".steerlab", "downloads", UUID().uuidString)
        // Bounded: at most `transferGate.maxConcurrentDownloads` bundle
        // downloads from this process at once, whoever else is fetching.
        let bundlePath = candidate.bundlePath
        let localBundle = try await transferGate.withDownloadSlot {
            try await client.downloadArtifact(path: bundlePath, to: downloads)
        }
        let expected = candidate.sha256
        let workspaceRoot = self.workspaceRoot
        // Extraction + per-file hashing off the main actor (same rule as the
        // manual import path).
        let imported = try await Task.detached {
            try EvidenceBundleImporter.importEvidenceBundle(
                localBundle, expectedSHA256: expected, workspaceRoot: workspaceRoot,
                verifyExistingRun: true, origin: origin)
        }.value
        // Server-manifest-mutation family (2026-08-04): the AUTO path was
        // how runs arrived WITHOUT revision adoption — only the manual
        // Import Evidence button reconciled. Every imported run's snapshot
        // now reconciles here too; outcomes surface in the import summary.
        let outcome = EvidenceRevisionAdoption.adoptModelRevision(
            fromImportedRun: imported.runDirectory, workspaceRoot: workspaceRoot)
        if let notice = EvidenceRevisionAdoption.notice(for: outcome) {
            lastSummary = notice.message
        }
        return (imported.runDirectory, imported)
    }

    private func appendLedger(
        for candidate: EvidenceCandidate, origin: EvidenceImportOrigin, custody: EvidenceImportResult?
    ) throws {
        let entry = LedgerEntry(
            bundlePath: candidate.bundlePath, runId: candidate.runId,
            importedAt: HousekeepingDates.format(now()), sha256: candidate.sha256,
            isPartial: candidate.isPartial || custody?.receipt.evidenceComplete == false || custody?.receipt.failureRecorded == true,
            contentsVerified: true, origin: origin, custodyReceiptSHA256: custody?.receiptSHA256,
            archiveSHA256: custody?.receipt.archiveSHA256, evidenceAdvisory: candidate.advisory)
        let url = Self.ledgerURL(workspaceRoot: workspaceRoot)
        // Read/merge/publish under a stable file lock, so two processes cannot
        // discard each other's receipts. Corrupt existing bytes are preserved.
        ledgerEntries = try ManifestFileTransaction.withLock(
            manifestURL: url, workspaceRoot: workspaceRoot) {
            var current: [LedgerEntry]
            do {
                current = try JSONDecoder().decode([LedgerEntry].self, from: Data(contentsOf: url))
            } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
                current = []
            }
            if let index = current.firstIndex(where: {
                $0.origin == origin && $0.contentsVerified
                    && $0.bundlePath == candidate.bundlePath && $0.sha256 == candidate.sha256
            }) {
                if custody != nil || (entry.evidenceAdvisory != nil
                    && current[index].evidenceAdvisory != entry.evidenceAdvisory) {
                    current[index] = entry
                    try Self.saveLedger(current, to: url)
                }
            } else {
                current.append(entry)
                try Self.saveLedger(current, to: url)
            }
            return current
        }
    }

    private func recordFailure(key: EvidenceImportKey, message: String) {
        let attempts = (failures[key]?.attempts ?? 0) + 1
        let exhausted = attempts >= configuration.maxAttempts
        let delay = min(
            configuration.retryBase * pow(2, Double(attempts - 1)), configuration.retryCap)
        failures[key] = FailureRecord(
            message: message,
            attempts: attempts,
            nextRetryAt: exhausted ? .distantFuture : now().addingTimeInterval(delay),
            exhausted: exhausted)
    }

    /// Record an automatic decision (settle, per-pass cap, launch check) in
    /// the feed. Without a current origin the entry carries an incomplete
    /// one naming only this workspace — it is a decision, not an import,
    /// and never a ledger entry.
    @discardableResult
    private func publishDecision(_ reason: String, origin: EvidenceImportOrigin? = nil) -> ImportEvent {
        let recorded = origin ?? currentOrigin
            ?? EvidenceImportOrigin(serverIdentity: "", remoteRoot: nil, workspaceRoot: workspaceRoot)
        return publish(candidate: EvidenceCandidate(bundlePath: ""), outcome: .deferred(reason: reason), origin: recorded)
    }

    private func publish(
        candidate: EvidenceCandidate, outcome: Outcome, origin: EvidenceImportOrigin,
        advisory: EvidenceAdvisory? = nil
    ) -> ImportEvent {
        let event = ImportEvent(
            date: now(), bundlePath: candidate.bundlePath, runId: candidate.runId,
            outcome: outcome, origin: origin, advisory: advisory)
        events.insert(event, at: 0)
        if events.count > configuration.maxEvents {
            events.removeLast(events.count - configuration.maxEvents)
        }
        return event
    }

    private func summarize(_ produced: [ImportEvent]) {
        guard !produced.isEmpty else { return }
        var imported = 0
        var unbundleable = 0
        var failed = 0
        var refused = 0
        var deferred = 0
        for event in produced {
            switch event.outcome {
            case .imported: imported += 1
            case .skippedUnbundleable: unbundleable += 1
            case .failed: failed += 1
            case .refused: refused += 1
            case .deferred: deferred += 1
            }
        }
        var parts: [String] = []
        if imported > 0 { parts.append("imported \(imported)") }
        let advised = produced.filter {
            if case .imported = $0.outcome { return $0.advisory != nil }
            return false
        }.count
        if advised > 0 {
            parts.append("\(advised) with a note about the evidence (see events)")
        }
        if deferred > 0 { parts.append("deferred \(deferred) (see events)") }
        if unbundleable > 0 {
            parts.append("skipped \(unbundleable) failure "
                + "record\(unbundleable == 1 ? "" : "s") (nothing to bundle)")
        }
        if failed > 0 { parts.append("FAILED \(failed) (see failures)") }
        if refused > 0 { parts.append("REFUSED \(refused): " + EvidenceImportOrigin.changedRepair) }
        lastSummary = "evidence auto-import: " + parts.joined(separator: ", ")
    }
}
