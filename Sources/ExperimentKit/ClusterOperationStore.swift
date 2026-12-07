import Foundation
import Synchronization
#if canImport(Darwin)
import Darwin
#endif

// =============================================================================
// Durable cluster-lifecycle operation records (CLUSTER-CLI-LIFECYCLE-PLAN §7.4).
//
// The wizard's observable step records are fine for a window that stays open.
// They are useless for a CLI that submits a Slurm job and EXITS while the job
// queues. Operation records are therefore written atomically to
//
//     ~/Library/Application Support/SteerLab/cluster-operations/<site>/<op>.json
//
// so a later invocation (or the app) recovers the bootstrap plan hash, the
// scheduler job ids, the last observed daemon host, and the forward identity
// instead of starting the work again.
//
// Two hard rules:
//   * NEVER persist credentials or remote token contents. The record carries
//     token PRESENCE and SOURCE, and nothing else. Transcript references are
//     redacted lines only.
//   * A per-site interprocess lock (flock) means the app and a CLI process
//     cannot both bootstrap, submit a controller, or move the same forward.
//     The second caller OBSERVES the running operation and reports it.
// =============================================================================

/// One step's durable status inside an operation record.
public struct ClusterOperationStepRecord: Codable, Sendable, Equatable {
    public enum Status: String, Codable, Sendable {
        case pending
        case running
        case succeeded
        case failed
        case skipped
        /// Submitted and queued — the state that must never decay into a
        /// timeout failure.
        case awaitingScheduler
    }

    public var step: ClusterLifecycleStep
    public var status: Status
    public var startedAt: Date
    public var finishedAt: Date?
    /// Plain-language, redacted. Never a command containing a secret.
    public var message: String

    public init(
        step: ClusterLifecycleStep, status: Status, startedAt: Date,
        finishedAt: Date? = nil, message: String = ""
    ) {
        self.step = step
        self.status = status
        self.startedAt = startedAt
        self.finishedAt = finishedAt
        self.message = message
    }
}

/// The durable record of one `ensure` / individual operation.
///
/// Every field here is non-secret by construction — see the type's tests,
/// which serialize a record produced against a fake token store and assert the
/// token material appears nowhere in the bytes.
public struct ClusterOperationRecord: Codable, Sendable, Equatable, Identifiable {
    public static let currentSchemaVersion = 1

    public var schemaVersion: Int
    public var operationID: String
    public var siteID: String
    /// SHA-256 of the site profile this operation acted on, so a later reader
    /// can tell whether the profile drifted underneath it.
    public var siteProfileHash: String
    public var target: ClusterLifecycleTarget
    /// The mutation set the caller authorized, by stable identifier.
    public var authorizedMutations: [String]
    public var state: ClusterLifecycleState
    public var startedAt: Date
    public var updatedAt: Date
    public var steps: [ClusterOperationStepRecord]

    /// The reviewed bootstrap plan's hash — the durable half of the
    /// dry-run-before-real gate (§7.9), so the review survives process exit.
    public var bootstrapPlanHash: String?
    /// Whether that reviewed plan REPLACES the environment file installed on
    /// the site (public issue #18), and the file's digest (or `absent`) as
    /// the plan saw it. `bootstrap apply` takes only the plan hash, so these
    /// are how it learns that the plan it was handed is a replacement, and
    /// which file that plan compared. A digest, never the file's contents.
    public var bootstrapReplacesEnvironmentFile: Bool?
    public var bootstrapExpectedInstalledEnvironment: String?
    public var bootstrapJobID: String?
    /// The cluster-side file the bootstrap job writes its exit code into.
    /// Recorded WITH the job id, because polling a job whose status file we
    /// have forgotten falls back to the scheduler alone — and the scheduler
    /// forgets a finished job long before we would stop caring about it.
    public var bootstrapStatusFile: String?
    public var controllerJobID: String?
    /// The controller job this invocation saw running, with this site's
    /// server answering. Set once a job has got past its startup, and read
    /// by `ClusterOperationStore.lastController(forSite:)`: a job that was
    /// never seen serving and is gone is not followed by another one that
    /// `cluster ensure` submits by itself.
    public var controllerServingJobID: String?
    /// The controller job `cluster controller stop` ended from this Mac: the
    /// queue showed it queued or running just before the stop, or showed it
    /// as cancelled just after a stop it had not shown the job before. A
    /// job a person stopped did not fail.
    public var controllerStoppedJobID: String?
    /// The controller job the scheduler showed as ended at this invocation's
    /// last look, and the scheduler's word for how (`FAILED`, `CANCELLED`,
    /// `TIMEOUT`, …). A queue forgets an ended job after some minutes, and
    /// this is what a later invocation then judges the job by.
    public var controllerEndedJobID: String?
    public var controllerEndedState: String?
    /// How long that job ran, in seconds, where the site's accounting was
    /// asked and said (`ClusterProvisioningOperations.controllerRunTime`). A
    /// job's run time does not change once it has ended, so a later
    /// invocation reads it from here and does not ask again.
    public var controllerEndedRunSeconds: Int?
    /// Whether the build that wrote this record records a controller job's
    /// life (the fields above). A record written before they existed reads
    /// `false`, and a job such a record first named is left as the scheduler
    /// says it: nothing here says whether it served or was stopped.
    public var recordsControllerLife: Bool
    public var lastDaemonHost: String?
    public var lastServerBuild: String?
    public var localPort: Int?
    /// Site + remote identity + target host + remote port + local port
    /// (§7.7) — what makes a forward adoptable rather than duplicated.
    public var forwardIdentity: String?
    /// Whether a bearer token was available, and from where. PRESENCE ONLY.
    public var tokenAvailable: Bool
    public var tokenSource: String?
    /// Stable failure code + concrete repair action (plan acceptance §9).
    public var failureCode: String?
    public var repairAction: String?
    /// Redacted transcript lines only.
    public var transcript: [String]

    public var id: String { operationID }

    public init(
        operationID: String,
        siteID: String,
        siteProfileHash: String,
        target: ClusterLifecycleTarget,
        authorizedMutations: [String] = [],
        state: ClusterLifecycleState = .running,
        startedAt: Date = Date(),
        updatedAt: Date = Date(),
        steps: [ClusterOperationStepRecord] = [],
        bootstrapPlanHash: String? = nil,
        bootstrapJobID: String? = nil,
        bootstrapStatusFile: String? = nil,
        controllerJobID: String? = nil,
        lastDaemonHost: String? = nil,
        lastServerBuild: String? = nil,
        localPort: Int? = nil,
        forwardIdentity: String? = nil,
        tokenAvailable: Bool = false,
        tokenSource: String? = nil,
        failureCode: String? = nil,
        repairAction: String? = nil,
        transcript: [String] = []
    ) {
        self.schemaVersion = Self.currentSchemaVersion
        self.recordsControllerLife = true
        self.operationID = operationID
        self.siteID = siteID
        self.siteProfileHash = siteProfileHash
        self.target = target
        self.authorizedMutations = authorizedMutations
        self.state = state
        self.startedAt = startedAt
        self.updatedAt = updatedAt
        self.steps = steps
        self.bootstrapPlanHash = bootstrapPlanHash
        self.bootstrapJobID = bootstrapJobID
        self.bootstrapStatusFile = bootstrapStatusFile
        self.controllerJobID = controllerJobID
        self.lastDaemonHost = lastDaemonHost
        self.lastServerBuild = lastServerBuild
        self.localPort = localPort
        self.forwardIdentity = forwardIdentity
        self.tokenAvailable = tokenAvailable
        self.tokenSource = tokenSource
        self.failureCode = failureCode
        self.repairAction = repairAction
        self.transcript = transcript
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let version = try container.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? 1
        guard version <= Self.currentSchemaVersion else {
            throw DecodingError.dataCorruptedError(
                forKey: .schemaVersion, in: container,
                debugDescription:
                    "operation record schemaVersion \(version) is newer than this build "
                    + "understands (\(Self.currentSchemaVersion))")
        }
        schemaVersion = version
        operationID = try container.decode(String.self, forKey: .operationID)
        siteID = try container.decode(String.self, forKey: .siteID)
        siteProfileHash =
            try container.decodeIfPresent(String.self, forKey: .siteProfileHash) ?? ""
        target =
            try container.decodeIfPresent(ClusterLifecycleTarget.self, forKey: .target)
            ?? .connected
        authorizedMutations =
            try container.decodeIfPresent([String].self, forKey: .authorizedMutations) ?? []
        state =
            try container.decodeIfPresent(ClusterLifecycleState.self, forKey: .state)
            ?? .running
        startedAt = try container.decode(Date.self, forKey: .startedAt)
        updatedAt = try container.decodeIfPresent(Date.self, forKey: .updatedAt) ?? startedAt
        steps =
            try container.decodeIfPresent(
                [ClusterOperationStepRecord].self, forKey: .steps) ?? []
        bootstrapPlanHash = try container.decodeIfPresent(
            String.self, forKey: .bootstrapPlanHash)
        bootstrapReplacesEnvironmentFile = try container.decodeIfPresent(
            Bool.self, forKey: .bootstrapReplacesEnvironmentFile)
        bootstrapExpectedInstalledEnvironment = try container.decodeIfPresent(
            String.self, forKey: .bootstrapExpectedInstalledEnvironment)
        bootstrapJobID = try container.decodeIfPresent(String.self, forKey: .bootstrapJobID)
        bootstrapStatusFile = try container.decodeIfPresent(
            String.self, forKey: .bootstrapStatusFile)
        controllerJobID = try container.decodeIfPresent(String.self, forKey: .controllerJobID)
        controllerServingJobID = try container.decodeIfPresent(
            String.self, forKey: .controllerServingJobID)
        controllerStoppedJobID = try container.decodeIfPresent(
            String.self, forKey: .controllerStoppedJobID)
        controllerEndedJobID = try container.decodeIfPresent(
            String.self, forKey: .controllerEndedJobID)
        controllerEndedState = try container.decodeIfPresent(
            String.self, forKey: .controllerEndedState)
        controllerEndedRunSeconds = try container.decodeIfPresent(
            Int.self, forKey: .controllerEndedRunSeconds)
        recordsControllerLife = try container.decodeIfPresent(
            Bool.self, forKey: .recordsControllerLife) ?? false
        lastDaemonHost = try container.decodeIfPresent(String.self, forKey: .lastDaemonHost)
        lastServerBuild = try container.decodeIfPresent(String.self, forKey: .lastServerBuild)
        localPort = try container.decodeIfPresent(Int.self, forKey: .localPort)
        forwardIdentity = try container.decodeIfPresent(String.self, forKey: .forwardIdentity)
        tokenAvailable =
            try container.decodeIfPresent(Bool.self, forKey: .tokenAvailable) ?? false
        tokenSource = try container.decodeIfPresent(String.self, forKey: .tokenSource)
        failureCode = try container.decodeIfPresent(String.self, forKey: .failureCode)
        repairAction = try container.decodeIfPresent(String.self, forKey: .repairAction)
        transcript = try container.decodeIfPresent([String].self, forKey: .transcript) ?? []
    }

    /// Whether this record describes work that is still in flight (a later
    /// invocation should adopt it rather than start a second one).
    public var isTerminal: Bool {
        switch state {
        case .ready, .failed, .blocked: true
        case .planned, .running, .pending, .needsHumanAuthentication,
            .needsApproval, .degraded:
            false
        }
    }

    /// Update-or-append one step, preserving its original start time.
    public mutating func note(
        step: ClusterLifecycleStep, status: ClusterOperationStepRecord.Status,
        message: String = "", now: Date = Date()
    ) {
        if let index = steps.firstIndex(where: { $0.step == step }) {
            steps[index].status = status
            steps[index].message = message
            if status != .running { steps[index].finishedAt = now }
        } else {
            steps.append(
                ClusterOperationStepRecord(
                    step: step, status: status, startedAt: now,
                    finishedAt: status == .running ? nil : now,
                    message: message))
        }
        updatedAt = now
    }
}

// MARK: - A controller job's life, as this Mac recorded it

/// What this Mac's operation records say of the controller job they name
/// last. `ClusterProvisioningOperations.reconciledController` reads it beside
/// the scheduler's answer.
public struct ClusterControllerHistory: Sendable, Equatable {
    public var jobID: String
    /// When a record first named the job: its submission, or its adoption.
    public var recordedAt: Date
    /// An invocation saw the job running, with this site's server answering.
    public var wasSeenServing: Bool
    /// `cluster controller stop` ended the job from this Mac: the queue
    /// showed it queued or running just before the stop, or as cancelled
    /// just after it.
    public var wasStoppedHere: Bool
    /// The scheduler's word for how the job ended, as an invocation last saw
    /// it. Nil where no invocation saw the job ended.
    public var lastSeenEndState: String?
    /// When an invocation first recorded the job as ended. Nil where none
    /// has.
    public var endFirstSeenAt: Date?
    /// How long the job ran, in seconds, where an invocation read that from
    /// the site's accounting and recorded it.
    public var recordedRunSeconds: Int?
    /// The record that first named the job was written by a build that
    /// records these facts. Where it was not, they are not known, and the
    /// job is left as the scheduler says it.
    public var isRecordedInFull: Bool

    public init(
        jobID: String, recordedAt: Date, wasSeenServing: Bool = false,
        wasStoppedHere: Bool = false, lastSeenEndState: String? = nil,
        endFirstSeenAt: Date? = nil, recordedRunSeconds: Int? = nil,
        isRecordedInFull: Bool = true
    ) {
        self.jobID = jobID
        self.recordedAt = recordedAt
        self.wasSeenServing = wasSeenServing
        self.wasStoppedHere = wasStoppedHere
        self.lastSeenEndState = lastSeenEndState
        self.endFirstSeenAt = endFirstSeenAt
        self.recordedRunSeconds = recordedRunSeconds
        self.isRecordedInFull = isRecordedInFull
    }
}

// MARK: - Pending bootstrap jobs (review finding 5)

/// A bootstrap job that was SUBMITTED and has not yet been observed to
/// finish. Durable by design: the whole point is that it outlives the process
/// (and the SSH session) that submitted it.
public struct ClusterPendingBootstrapJob: Sendable, Equatable {
    public var siteID: String
    public var jobID: String
    /// The cluster-side file the job writes its exit code into, when the
    /// submitter reported one.
    public var statusFile: String?
    /// The plan hash this job was submitted against, carried so a resumed
    /// poll still names the review it belongs to.
    public var planHash: String?
    public var submittedAt: Date

    public init(
        siteID: String, jobID: String, statusFile: String? = nil,
        planHash: String? = nil, submittedAt: Date = Date()
    ) {
        self.siteID = siteID
        self.jobID = jobID
        self.statusFile = statusFile
        self.planHash = planHash
        self.submittedAt = submittedAt
    }
}

/// The durable seam for in-flight bootstrap jobs.
///
/// This is deliberately a VIEW over the existing operation records rather than
/// a second store: a bootstrap job id already had a home
/// (`ClusterOperationRecord.bootstrapJobID`), and two places to look for the
/// same fact is how a recovery path goes stale.
public protocol ClusterBootstrapJobJournal: Sendable {
    /// The newest submitted-but-unfinished bootstrap job for a site, or nil.
    func pendingBootstrapJob(forSite siteID: String) -> ClusterPendingBootstrapJob?
    /// Record a job as in flight. Called BEFORE the first status poll, so a
    /// process that dies mid-poll still leaves the job adoptable.
    func recordPendingBootstrapJob(_ job: ClusterPendingBootstrapJob) throws
    /// Close a pending job out once it has a verdict, so a later invocation
    /// stops resuming it.
    func finishPendingBootstrapJob(
        forSite siteID: String, jobID: String, succeeded: Bool, message: String)
}

extension ClusterOperationStore: ClusterBootstrapJobJournal {

    /// The last bootstrap job id this site is known to have submitted.
    public func lastBootstrapJobID(forSite siteID: String) -> String? {
        records(forSite: siteID).compactMap(\.bootstrapJobID).first
    }

    public func pendingBootstrapJob(
        forSite siteID: String
    ) -> ClusterPendingBootstrapJob? {
        let all = records(forSite: siteID)
        // A record names a PENDING job when it is still open and its
        // bootstrap step has no verdict. The second half matters for
        // `ensure`: its record names the job it followed and usually ends in
        // a state that is not terminal (`planned`, when the rung is still
        // not satisfied), so a job that had FINISHED was read as pending,
        // and every later apply followed it again instead of submitting.
        func namesAPendingJob(_ record: ClusterOperationRecord) -> Bool {
            !record.isTerminal && (record.bootstrapJobID?.isEmpty == false)
                && !record.steps.contains {
                    $0.step == .bootstrapApply
                        && ($0.status == .succeeded || $0.status == .failed)
                }
        }
        guard let record = all.first(where: namesAPendingJob),
            let jobID = record.bootstrapJobID
        else { return nil }
        // One job can be named by more than one open record (the journal's
        // own, and the step record of the verb that submitted it). The plan
        // it was submitted for is whichever of them states one: no record
        // stating a plan means none is known — a job adopted from the site.
        let planHash = record.bootstrapPlanHash
            ?? all.first(where: {
                namesAPendingJob($0) && $0.bootstrapJobID == jobID
                    && $0.bootstrapPlanHash != nil
            })?.bootstrapPlanHash
        return ClusterPendingBootstrapJob(
            siteID: siteID, jobID: jobID, statusFile: record.bootstrapStatusFile,
            planHash: planHash, submittedAt: record.startedAt)
    }

    public func recordPendingBootstrapJob(_ job: ClusterPendingBootstrapJob) throws {
        var record = ClusterOperationRecord(
            operationID: Self.newOperationID(now: job.submittedAt),
            siteID: job.siteID, siteProfileHash: "", target: .bootstrapped,
            state: .pending, startedAt: job.submittedAt, updatedAt: job.submittedAt,
            bootstrapPlanHash: job.planHash, bootstrapJobID: job.jobID,
            bootstrapStatusFile: job.statusFile)
        record.note(
            step: .bootstrapApply, status: .awaitingScheduler,
            message: "bootstrap job \(job.jobID) submitted — polled, never resubmitted",
            now: job.submittedAt)
        try save(record)
    }

    /// Closes EVERY non-terminal record naming this job, not just the newest:
    /// one apply can leave both the journal's pending record and the CLI's own
    /// step record open, and a single survivor would keep the next invocation
    /// resuming a job that has already reported.
    public func finishPendingBootstrapJob(
        forSite siteID: String, jobID: String, succeeded: Bool, message: String
    ) {
        for var record in records(forSite: siteID)
        where !record.isTerminal && record.bootstrapJobID == jobID {
            record.state = succeeded ? .ready : .failed
            record.note(
                step: .bootstrapApply, status: succeeded ? .succeeded : .failed,
                message: message)
            try? save(record)
        }
    }
}

// MARK: - Per-site interprocess lock

/// An exclusive, advisory, INTERPROCESS lock on one site's lifecycle, held for
/// as long as the object lives.
///
/// `flock` is per open-file-description, so two `open()`s — in one process or
/// two — genuinely contend. Acquisition is non-blocking by design: a caller
/// that cannot take the lock must OBSERVE the running operation and report it,
/// never queue behind it (a blocked CLI invocation is exactly the fragile
/// foreground wait this plan removes, and a blocking wait inside Swift
/// Testing's cooperative pool would starve it).
///
/// `@unchecked Sendable` is justified: the descriptor is immutable after init,
/// and the only mutable state (the released flag) lives behind a `Mutex`.
public final class ClusterSiteLock: @unchecked Sendable {
    private let descriptor: Int32
    private let released = Mutex<Bool>(false)
    public let siteID: String
    public let lockURL: URL

    fileprivate init(descriptor: Int32, siteID: String, lockURL: URL) {
        self.descriptor = descriptor
        self.siteID = siteID
        self.lockURL = lockURL
    }

    /// Release early; idempotent. `deinit` releases too, so a thrown error
    /// mid-operation cannot strand the lock.
    public func release() {
        let alreadyReleased = released.withLock { flag -> Bool in
            if flag { return true }
            flag = true
            return false
        }
        guard !alreadyReleased else { return }
        #if canImport(Darwin)
        flock(descriptor, LOCK_UN)
        close(descriptor)
        #endif
    }

    deinit { release() }
}

// MARK: - Store

/// Reads and writes operation records, and hands out the per-site lock.
public struct ClusterOperationStore: Sendable {

    public let rootDirectory: URL

    public init(rootDirectory: URL? = nil) {
        self.rootDirectory = rootDirectory ?? ClusterSupportPaths.operationsDirectory
    }

    public func directory(forSite siteID: String) -> URL {
        rootDirectory.appending(component: Self.safeComponent(siteID))
    }

    public func url(forSite siteID: String, operationID: String) -> URL {
        directory(forSite: siteID)
            .appending(component: Self.safeComponent(operationID) + ".json")
    }

    // MARK: Record IO

    /// Write a record atomically. The caller owns the site lock; this method
    /// does not take one, so a single operation can checkpoint repeatedly.
    public func save(_ record: ClusterOperationRecord) throws {
        // No value of a site's installed environment file is written to disk
        // on this Mac (public issue #18). A difference is shown to the person
        // who asked, with values; what is recorded names each variable and
        // its field (`ClusterEnvironmentFileReport.recordable`). This is the
        // last fence: a live difference line that reaches the store is
        // dropped, whoever forgot to convert it.
        var record = record
        record.transcript.removeAll {
            $0.hasPrefix(ClusterEnvironmentFileReport.differenceLinePrefix)
        }
        let data: Data
        do {
            data = try ClusterSupportPaths.encoder().encode(record)
        } catch {
            throw ClusterLifecycleError.storeUnwritable(
                "operation \(record.operationID): \(error.localizedDescription)")
        }
        try ClusterSupportPaths.writeAtomically(
            data, to: url(forSite: record.siteID, operationID: record.operationID))
    }

    public func record(
        siteID: String, operationID: String
    ) -> ClusterOperationRecord? {
        guard let data = try? Data(contentsOf: url(forSite: siteID, operationID: operationID))
        else { return nil }
        return try? ClusterSupportPaths.decoder().decode(
            ClusterOperationRecord.self, from: data)
    }

    /// Every record for a site, newest first. A record that no longer decodes
    /// is skipped, never fatal — the same per-entry leniency as the registry.
    public func records(forSite siteID: String) -> [ClusterOperationRecord] {
        let directory = directory(forSite: siteID)
        guard let names = try? FileManager.default.contentsOfDirectory(
            atPath: directory.path)
        else { return [] }
        let decoder = ClusterSupportPaths.decoder()
        return names
            .filter { $0.hasSuffix(".json") }
            .compactMap { name -> ClusterOperationRecord? in
                guard let data = try? Data(contentsOf: directory.appending(component: name))
                else { return nil }
                return try? decoder.decode(ClusterOperationRecord.self, from: data)
            }
            .sorted { $0.startedAt > $1.startedAt }
    }

    public func latestRecord(forSite siteID: String) -> ClusterOperationRecord? {
        records(forSite: siteID).first
    }

    /// The newest record that is still in flight — what a second caller
    /// reports instead of starting duplicate work.
    public func activeRecord(forSite siteID: String) -> ClusterOperationRecord? {
        records(forSite: siteID).first { !$0.isTerminal }
    }

    /// The operation that holds the site's lifecycle lock, where a record
    /// says which: the newest one still `running`. `cluster ensure` and
    /// `cluster connect` save such a record as soon as they hold the lock,
    /// and keep it `running` until they end. Nothing else writes one. The
    /// verbs that take the lock and write their record when they end
    /// (`cluster controller start`, `stop`, and `adopt`) leave none while
    /// they run, so for them this is nil. An operation that ended waiting
    /// (`pending`, say) is unfinished, and it holds no lock: it is not the
    /// one a caller that was refused the lock should be told to observe.
    public func operationHoldingTheLock(forSite siteID: String) -> ClusterOperationRecord? {
        records(forSite: siteID).first { $0.state == .running }
    }

    /// The most recently REVIEWED bootstrap plan hash for a site — the
    /// durable half of the dry-run-before-real gate across processes.
    public func lastBootstrapPlanHash(forSite siteID: String) -> String? {
        records(forSite: siteID).compactMap(\.bootstrapPlanHash).first
    }

    /// What the reviewed plan with this hash said about the environment file
    /// (public issue #18): whether it replaces the installed one, and the
    /// digest it was made against. `bootstrap apply` is given only the hash;
    /// this is the record of the review that hash names. Nil when no PLAN
    /// with that hash was recorded here — an apply record carries the hash
    /// too, but not the plan's terms, so it does not answer.
    public func reviewedBootstrapPlan(
        forSite siteID: String, planHash: String
    ) -> (replacesEnvironmentFile: Bool, expectedInstalledEnvironment: String?)? {
        records(forSite: siteID)
            .first { $0.bootstrapPlanHash == planHash && $0.bootstrapReplacesEnvironmentFile != nil }
            .map {
                (
                    $0.bootstrapReplacesEnvironmentFile ?? false,
                    $0.bootstrapExpectedInstalledEnvironment
                )
            }
    }

    /// The last controller job id this site is known to have submitted.
    /// Controller inspection reconciles from here (§7.10) rather than from a
    /// host file, so a stale `serverd.host` can never masquerade as proof.
    public func lastControllerJobID(forSite siteID: String) -> String? {
        records(forSite: siteID).compactMap(\.controllerJobID).first
    }

    /// The same job, with what this Mac's records say of its life: when a
    /// record first named it, whether an invocation saw it serving, whether
    /// `cluster controller stop` ended it here, and how the scheduler last
    /// showed it ended. Nil where no record names a controller job.
    ///
    /// Only this Mac's command line writes these records. A job that served
    /// while no `cluster ensure` or `cluster connect` was run reads as never
    /// seen serving, and that is what the name says: not seen.
    public func lastController(forSite siteID: String) -> ClusterControllerHistory? {
        controllers(forSite: siteID, limit: 1).first
    }

    /// Every controller job these records name for the site, newest first,
    /// each with what the records say of its life (as `lastController`
    /// gives it for the newest). `limit` stops the walk after that many
    /// jobs.
    public func controllers(
        forSite siteID: String, limit: Int = .max
    ) -> [ClusterControllerHistory] {
        let records = records(forSite: siteID)
        var jobIDs: [String] = []
        for jobID in records.compactMap(\.controllerJobID) where !jobIDs.contains(jobID) {
            if jobIDs.count >= limit { break }
            jobIDs.append(jobID)
        }
        return jobIDs.map { jobID in
            // The record that first named the job was saved just after the
            // job was submitted (or adopted). Its last save is the later of
            // its two dates, so the job is never taken for older than it is.
            let firstNamed = records.filter { $0.controllerJobID == jobID }
                .min { $0.updatedAt < $1.updatedAt }
            return ClusterControllerHistory(
                jobID: jobID,
                recordedAt: firstNamed?.updatedAt ?? .distantFuture,
                wasSeenServing: records.contains { $0.controllerServingJobID == jobID },
                wasStoppedHere: records.contains { $0.controllerStoppedJobID == jobID },
                // The records are newest first, so this is the latest look.
                lastSeenEndState: records.first { $0.controllerEndedJobID == jobID }?
                    .controllerEndedState,
                endFirstSeenAt: records.filter { $0.controllerEndedJobID == jobID }
                    .map(\.updatedAt).min(),
                recordedRunSeconds: records.first {
                    $0.controllerEndedJobID == jobID && $0.controllerEndedRunSeconds != nil
                }?.controllerEndedRunSeconds,
                isRecordedInFull: firstNamed?.recordsControllerLife ?? false)
        }
    }

    // MARK: Locking

    /// Take the site's exclusive lifecycle lock, or return nil when another
    /// process (or another task in this one) already holds it.
    public func acquireLock(siteID: String) throws -> ClusterSiteLock? {
        let directory = directory(forSite: siteID)
        try ClusterSupportPaths.ensureDirectory(directory)
        let lockURL = directory.appending(component: "lifecycle.lock")
        #if canImport(Darwin)
        let descriptor = open(lockURL.path, O_RDWR | O_CREAT, 0o600)
        guard descriptor >= 0 else {
            throw ClusterLifecycleError.storeUnwritable(
                "\(lockURL.path): could not open the site lock (errno \(errno))")
        }
        guard flock(descriptor, LOCK_EX | LOCK_NB) == 0 else {
            close(descriptor)
            return nil
        }
        return ClusterSiteLock(descriptor: descriptor, siteID: siteID, lockURL: lockURL)
        #else
        return ClusterSiteLock(descriptor: -1, siteID: siteID, lockURL: lockURL)
        #endif
    }

    // MARK: Identifiers

    /// `cluster-<yyyyMMddHHmmss>-<random>` — sortable, non-secret, unique.
    public static func newOperationID(now: Date = Date()) -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        formatter.timeZone = TimeZone(identifier: "UTC")
        formatter.locale = Locale(identifier: "en_US_POSIX")
        let suffix = String(UInt32.random(in: 0..<0xFFFF), radix: 16)
        return "cluster-\(formatter.string(from: now))-\(suffix)"
    }

    /// Keep caller-supplied ids inside one directory component — a site id is
    /// DATA (it can arrive from a shared profile or a CLI flag), and `../` in
    /// a path component is a traversal. Dots are folded to hyphens rather
    /// than allowed: no id this store mints needs one, and `..` is the whole
    /// attack.
    static func safeComponent(_ value: String) -> String {
        let cleaned = value.map { character -> Character in
            character.isLetter || character.isNumber || character == "-"
                || character == "_"
                ? character : "-"
        }
        let text = String(cleaned)
        return text.isEmpty ? "site" : text
    }
}
