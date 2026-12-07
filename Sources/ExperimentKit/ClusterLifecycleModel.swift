import Foundation

// =============================================================================
// The shared cluster-lifecycle vocabulary (CLUSTER-CLI-LIFECYCLE-PLAN §7.1/§7.2).
//
// One lifecycle, two clients: the SwiftUI wizard and `steerlab-cli` both
// describe cluster state with THESE types. Nothing here talks to ssh, the
// filesystem, or SwiftUI — it is the noun vocabulary the inspector fills in,
// the planner reads, and the operation records + JSON envelope serialize.
//
// The hard design rule from the plan: **do not compress the layers into one
// `connected` Boolean.** Several independent connections are colloquially
// called "the server connection" (SSH master, deployed payload, bootstrap env,
// Slurm controller job, its `serverd.host` record, the local forward, the HTTP
// endpoint, the saved registration, the bearer token), and a single Boolean is
// exactly why the current failure modes are hard to diagnose. Every layer is
// observed and reported on its own.
//
// Security invariant (plan §4.2): no type in this file has a field that can
// hold a credential. Tokens appear only as PRESENCE + SOURCE.
// =============================================================================

// MARK: - Targets and steps

/// The lifecycle ladder, in order. `ensure --target X` means "reach X"; each
/// rung implies every rung below it.
public enum ClusterLifecycleTarget: String, CaseIterable, Codable, Sendable, Comparable {
    case authenticated
    case codeDeployed
    case bootstrapped
    case validated
    case controllerRunning
    case connected

    /// Position on the ladder (0 = lowest).
    public var order: Int {
        Self.allCases.firstIndex(of: self) ?? 0
    }

    public static func < (lhs: Self, rhs: Self) -> Bool { lhs.order < rhs.order }

    /// The CLI spelling (`--target connected`), kebab-cased.
    public var cliName: String {
        switch self {
        case .authenticated: "authenticated"
        case .codeDeployed: "code-deployed"
        case .bootstrapped: "bootstrapped"
        case .validated: "validated"
        case .controllerRunning: "controller-running"
        case .connected: "connected"
        }
    }

    /// Parse either spelling (`code-deployed` or `codeDeployed`).
    public static func parse(_ text: String) -> ClusterLifecycleTarget? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return allCases.first { $0.cliName == trimmed || $0.rawValue == trimmed }
    }
}

/// Stable step vocabulary shared by the plan, the operation record, and the
/// JSON envelope's `step` field.
public enum ClusterLifecycleStep: String, CaseIterable, Codable, Sendable {
    case authenticate
    case pushCode
    case bootstrapPlan
    case bootstrapApply
    case validate
    case controllerStart
    /// Not an action: the controller job exists and is queued. Waiting is the
    /// correct behavior, and it is a first-class step so "pending" can never
    /// be mistaken for "failed".
    case controllerWait
    case tunnelOpen
    case registerConnection

    /// The rung of the ladder this step serves — how the planner filters a
    /// plan down to the requested target.
    public var target: ClusterLifecycleTarget {
        switch self {
        case .authenticate: .authenticated
        case .pushCode: .codeDeployed
        case .bootstrapPlan, .bootstrapApply: .bootstrapped
        case .validate: .validated
        case .controllerStart, .controllerWait: .controllerRunning
        case .tunnelOpen, .registerConnection: .connected
        }
    }
}

/// Stable top-level states (plan §6.5). The JSON state is authoritative; exit
/// codes are a convenience for shell callers.
public enum ClusterLifecycleState: String, Codable, Sendable, CaseIterable {
    case ready
    case planned
    case running
    case pending
    case needsHumanAuthentication
    case needsApproval
    case blocked
    case degraded
    case failed

    /// This state's twin in the shared CLI vocabulary
    /// (WP0-AGENT-SURFACE-AUDIT §2.3). `SteerLabCLIState` reproduces all nine
    /// cluster cases name for name and adds three (`okWithAdvisories`,
    /// `refused`, `notFound`) that the cluster lifecycle does not use.
    ///
    /// Deliberately an EXHAUSTIVE switch rather than a `rawValue` lookup: a
    /// lookup would need a fallback for the impossible case, and a fallback is
    /// exactly how a renamed case would silently become exit 70. This way the
    /// compiler makes anyone adding a cluster state name its shared meaning.
    public var sharedState: SteerLabCLIState {
        switch self {
        case .ready: .ready
        case .planned: .planned
        case .running: .running
        case .pending: .pending
        case .needsHumanAuthentication: .needsHumanAuthentication
        case .needsApproval: .needsApproval
        case .blocked: .blocked
        case .degraded: .degraded
        case .failed: .failed
        }
    }

    /// Recommended process exit code (plan §6.5). Phase C maps these; they
    /// live here so both clients agree.
    ///
    /// Delegates to the shared vocabulary (audit §2.3, "shared enum, not a
    /// copy") so there is one exit-code table in the codebase rather than two
    /// that can drift. Behaviour is unchanged, case for case, and
    /// `CLIEnvelopeTests.clusterAndSharedVocabulariesAgree` plus the existing
    /// `ClusterCLIEnvelopeTests.exitCodesFollowTheStateVocabularyExactly` —
    /// which still asserts the nine literal codes — pin it from both sides.
    public var exitCode: Int32 { sharedState.exitCode }
}

// MARK: - Permissions

/// Explicit mutation authority (plan §4.3). Inspection is always allowed;
/// every remote side effect needs ITS OWN permission — deliberately not one
/// ambiguous `--yes`.
public struct ClusterLifecyclePermissions: OptionSet, Codable, Sendable, Hashable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }

    public static let push = ClusterLifecyclePermissions(rawValue: 1 << 0)
    public static let bootstrap = ClusterLifecyclePermissions(rawValue: 1 << 1)
    public static let controllerStart = ClusterLifecyclePermissions(rawValue: 1 << 2)
    /// Opening the visible authentication Terminal is separately authorized —
    /// it is a user-visible side effect, not a mutation of the cluster.
    public static let openAuthTerminal = ClusterLifecyclePermissions(rawValue: 1 << 3)

    /// Everything that changes remote state (NOT the auth terminal).
    public static let allMutations: ClusterLifecyclePermissions = [
        .push, .bootstrap, .controllerStart,
    ]

    /// Stable identifiers for records and JSON — never a bit pattern.
    public var identifiers: [String] {
        var out: [String] = []
        if contains(.push) { out.append("push") }
        if contains(.bootstrap) { out.append("bootstrap") }
        if contains(.controllerStart) { out.append("controller-start") }
        if contains(.openAuthTerminal) { out.append("open-auth-terminal") }
        return out
    }

    /// The CLI flag that grants one permission (plan §4.3).
    public var flags: [String] { identifiers.map { "--allow-\($0)" } }

    public static func parse(identifier: String) -> ClusterLifecyclePermissions? {
        switch identifier {
        case "push": .push
        case "bootstrap": .bootstrap
        case "controller-start", "controllerStart": .controllerStart
        case "open-auth-terminal", "openAuthTerminal": .openAuthTerminal
        default: nil
        }
    }
}

// MARK: - Per-layer observations (plan §7.2)

/// Whether the site profile can be acted on at all.
public enum ClusterSiteConfigurationObservation: Sendable, Equatable {
    case valid
    /// Blocking configuration defects, in plain language.
    case invalid([String])

    public var summary: String {
        switch self {
        case .valid: "valid"
        case .invalid(let problems): "invalid (\(problems.joined(separator: " · ")))"
        }
    }
}

/// The shared SSH ControlMaster the user authenticates once, in Terminal.
public enum ClusterControlMasterObservation: String, Sendable, Codable, CaseIterable {
    case absent
    case alive
    /// The socket exists but the probe did not answer cleanly — a repairable
    /// state, distinct from "never authenticated".
    case unresponsive
    /// Direct transport: there is no master to have.
    case notApplicable

    public var summary: String { rawValue }
}

/// The deployed server payload on the far side.
///
/// `current` names the identity it is current AGAINST. The bare word alone
/// misleads: `cluster push` deploys the payload baked into the app bundle, not
/// whatever the reader's checkout holds, so `payload: current` means "the app's
/// payload and the cluster's agree" and says nothing about the checkout. An
/// agent read it the other way on 2026-08-24 and concluded that undeployed work
/// was deployed. Printing the local identity next to the deployed one makes the
/// comparison the word stands for visible.
public enum ClusterPayloadObservation: Sendable, Equatable {
    case absent
    /// `localIdentity` is the LOCAL payload's own name for itself — its
    /// manifest `sourceRevision`, or a dev checkout's git stamp — nil when the
    /// payload carries neither and only a content hash could be compared.
    ///
    /// `detail` replaces the parenthetical when the two identities are NOT the
    /// same string and currency was established some other way — the deployed
    /// engine matching the payload this machine last pushed. It names all
    /// three identities, because "current" over two different revisions is
    /// unreadable without them.
    case current(
        deploymentHash: String?, localIdentity: String? = nil,
        detail: String? = nil)
    case stale(reason: String)
    /// The comparison could not be made (no master, unreadable marker). NOT a
    /// licence to skip the push — but not proof one is needed either.
    case unknown(reason: String)
    case notApplicable

    public var summary: String {
        switch self {
        case .absent: "absent"
        case .current(let hash, let identity, let detail):
            if let detail {
                "current (\(detail))"
            } else if let identity {
                "current (local \(identity) = deployed \(identity))"
            } else if let hash {
                "current (\(ClusterProvisioner.shortDigest(hash)))"
            } else {
                "current"
            }
        case .stale(let reason): "stale (\(reason))"
        case .unknown(let reason): "unknown (\(reason))"
        case .notApplicable: "notApplicable"
        }
    }
}

/// The bootstrapped Python environment.
public enum ClusterBootstrapObservation: Sendable, Equatable {
    case absent
    case valid(envFile: String, prefix: String?)
    case invalid(reason: String)
    case unknown(reason: String)
    case notApplicable

    public var summary: String {
        switch self {
        case .absent: "absent"
        case .valid: "valid"
        case .invalid(let reason): "invalid (\(reason))"
        case .unknown(let reason): "unknown (\(reason))"
        case .notApplicable: "notApplicable"
        }
    }

    /// The reason given when a file IS installed and does not source.
    public static func installedButDoesNotSource(_ path: String) -> String {
        "an environment file is installed at \(path) and does not source cleanly"
    }

    /// `absent` is what a failed source test reports, and it is the wrong
    /// word when a file is there: "the site has no bootstrapped environment —
    /// apply the reviewed plan" then sends a person to an apply that KEEPS
    /// that file. With the environment-file read in hand, a file that exists
    /// and does not source is `invalid`, saying exactly that.
    public func reconciled(with file: ClusterEnvironmentFileReport) -> Self {
        guard case .absent = self, file.state == .differs || file.state == .identical
        else { return self }
        return .invalid(reason: Self.installedButDoesNotSource(file.path))
    }
}

extension ClusterEnvironmentFileReport {
    /// What to do about a file that is installed and does not source — the
    /// one thing an apply will NOT do is change it, since an apply keeps an
    /// installed file. Nil unless a file is there.
    public func doesNotSourceRepair(siteID: String?) -> String? {
        let site = siteID.map { " --site \($0)" } ?? ""
        switch state {
        case .identical:
            return "the file is the profile's render, so replacing it changes nothing: "
                + "correct what it needs on the site (a module, a path, or a file it "
                + "reads), or the profile field that names it"
        case .differs:
            return linkTarget == nil
                ? "an apply keeps the file as it is, so either correct it on the site, "
                    + "or replace it with the profile's render through `steerlab-cli "
                    + "cluster bootstrap plan\(site) --replace-env-file` and the plan it "
                    + "prints"
                : "an apply keeps the file as it is, and a symbolic link is never "
                    + "replaced, so correct the file the link points to "
                    + "(\(linkTarget ?? ""))"
        default:
            return nil
        }
    }
}

/// `steerlab-server profile validate` on the far side.
///
/// A run that did not pass cleanly carries what it found, each finding with
/// the engine's check name and its repair (public issue #19): the count
/// alone told a reader that something was wrong and nothing about what.
public enum ClusterProfileValidationObservation: Sendable, Equatable {
    case notRun
    case pass
    /// Passed, with warnings. Every finding is a warning.
    case warn(findings: [ClusterProfileValidationFinding])
    /// Did not pass. The failures come first, then any warnings the same run
    /// raised.
    case fail(findings: [ClusterProfileValidationFinding])
    case notApplicable

    /// The count is of what the state is about: the warnings of a run that
    /// passed, or the failures of one that did not.
    public var summary: String {
        switch self {
        case .notRun: "notRun"
        case .pass: "pass"
        case .warn(let findings): "warn (\(findings.count))"
        case .fail(let findings):
            "fail (\(findings.filter { $0.severity == .failure }.count))"
        case .notApplicable: "notApplicable"
        }
    }

    /// Everything the run found that was not "ok". Empty for the three states
    /// that found nothing.
    public var findings: [ClusterProfileValidationFinding] {
        switch self {
        case .warn(let findings), .fail(let findings): findings
        case .notRun, .pass, .notApplicable: []
        }
    }
}

/// The daemon-in-a-job controller, reconciled from the durable job id and the
/// scheduler.
///
/// `unknown` is load-bearing: a failed scheduler QUERY says nothing about the
/// job. The repository doctrine — an unproven death never licenses a resubmit
/// — lives in the planner, and it depends on this case existing separately
/// from `absent` (which means squeue ANSWERED that the job left the queue).
///
/// `endedBeforeServing` is separate from `failed` and from `absent` for the
/// same reason. Both of those license a new controller job where the caller
/// permits one. This case does not: the job this Mac last recorded for the
/// site ended on its own, or left the queue before its time limit could have
/// passed, or was ended from outside within five minutes of starting, and no
/// invocation ever saw it serving. A new job would most likely end the same
/// way, and an unattended caller that repeats `cluster ensure` would spend
/// one job on every repeat. So `ensure` submits nothing over it, and a
/// person starts the next one with `cluster controller start` (see
/// `ClusterProvisioningOperations.reconciledController` and
/// `heldBackOverAShortRun`).
///
/// `present` is a job the queue shows under a word that is neither queued,
/// running, nor an end: suspended, stopped, requeued, being resized, staging
/// out, or a word this build does not know. The job has not ended, so it is
/// not `failed`, which licenses a new controller job. Nothing is submitted
/// beside it: the planner waits, as for a queued job.
public enum ClusterControllerObservation: Sendable, Equatable {
    case absent
    case pending(jobID: String, reason: String)
    case running(jobID: String)
    /// `state` is the scheduler's word, which is not an end.
    case present(jobID: String, state: String)
    /// `state` is the scheduler's word for how the job ended.
    case failed(jobID: String, state: String)
    /// `state` is the scheduler's word for how the job ended, or nil where
    /// the queue does not show the job.
    case endedBeforeServing(jobID: String, state: String?)
    case unknown(reason: String)
    case notApplicable

    public var summary: String {
        switch self {
        case .absent: "absent"
        case .pending(let jobID, _): "pending (\(jobID))"
        case .running(let jobID): "running (\(jobID))"
        case .present(let jobID, let state): "in the queue (\(jobID) \(state))"
        case .failed(let jobID, let state): "failed (\(jobID) \(state))"
        case .endedBeforeServing(let jobID, let state):
            "ended before serving (\(jobID) \(state ?? "not in the queue"))"
        case .unknown(let reason): "unknown (\(reason))"
        case .notApplicable: "notApplicable"
        }
    }

    public var jobID: String? {
        switch self {
        case .pending(let id, _), .running(let id), .present(let id, _),
            .failed(let id, _), .endedBeforeServing(let id, _):
            id
        case .absent, .unknown, .notApplicable: nil
        }
    }

    public var schedulerState: String? {
        switch self {
        case .pending: "PENDING"
        case .running: "RUNNING"
        case .present(_, let state): state
        case .failed(_, let state): state
        case .endedBeforeServing(_, let state): state
        case .absent, .unknown, .notApplicable: nil
        }
    }
}

/// How long a controller job ran, as the site's accounting gives it, read
/// for one kind of job only: one that these records never saw serving, that
/// was not stopped from this Mac, and that something outside the job ended
/// (`ClusterProvisioningOperations.jobWhoseRunTimeDecides`). The scheduler's
/// word for such an end (`CANCELLED`, `TIMEOUT`, `NODE_FAIL`) does not say
/// whether the job got as far as serving. How long it ran does: a job that
/// was ended within minutes of starting was ended at startup.
public struct ClusterControllerRunTime: Sendable, Equatable {
    public enum Reading: Sendable, Equatable {
        /// The job's elapsed time, in seconds. Zero is a job that was ended
        /// within a second of starting, or before it started to run.
        case seconds(Int)
        /// The accounting answered, and does not show the job as ended yet:
        /// it gives no row for the job, or a row whose state is not an end.
        /// An accounting can be minutes behind the queue. For as long as
        /// the site's accounting grace after the job was first seen ended,
        /// this is a wait: `cluster ensure` and `cluster connect` submit
        /// nothing and ask again on a repeat.
        case awaited(reason: String)
        /// The accounting could not be asked, its answer could not be read,
        /// or it still did not show the job as ended once the grace had
        /// passed. The job is then left as the scheduler gave it.
        case unreadable(reason: String)
    }

    public var jobID: String
    /// The scheduler's word for how the job ended.
    public var endState: String
    public var reading: Reading

    public init(jobID: String, endState: String, reading: Reading) {
        self.jobID = jobID
        self.endState = endState
        self.reading = reading
    }

    public var seconds: Int? {
        if case .seconds(let seconds) = reading { return seconds }
        return nil
    }

    public var isAwaited: Bool {
        if case .awaited = reading { return true }
        return false
    }
}

/// A finding about the site's controller jobs that stops nothing: a code to
/// match on, what was found, and what to do.
public struct ClusterControllerAdvisory: Sendable, Equatable {
    public var code: String
    public var message: String
    public var repairAction: String

    /// The finding as one line of `advisories`.
    public var sentence: String { "\(code): \(message). \(repairAction)" }
}

/// The RENDERED controller script on the far side
/// (`<metadataRoot>/controller-job.sbatch`), compared against the deployed
/// template it should have come from.
///
/// A layer of its own because it is the one deployed artifact a code push does
/// NOT refresh: `cluster push` rsyncs the template, and the rendered child of
/// an older template keeps sitting in the metadata root, re-submittable by
/// hand. That is exactly how serverd 47564632 ran the template-side self-chain
/// fix for 24 h and never chained (open-issues §1 field report, 2026-08-20).
///
/// `unknown` is separate from `stale` on purpose: a probe that could not read
/// the template has learned nothing, and crying stale over it would train the
/// operator to ignore the finding.
public enum ClusterControllerScriptObservation: Sendable, Equatable {
    /// Nothing rendered yet — the first `controller start` writes it.
    case absent
    case current(templateHash: String, renderedAt: String)
    /// Rendered from different template bytes, or carrying no stamp at all.
    case stale(reason: String)
    case unknown(reason: String)
    case notApplicable

    public var summary: String {
        switch self {
        case .absent: "absent"
        case .current(let hash, _):
            "current (\(ClusterProvisioner.shortDigest(hash)))"
        case .stale(let reason): "stale (\(reason))"
        case .unknown(let reason): "unknown (\(reason))"
        case .notApplicable: "notApplicable"
        }
    }

    /// The plain-language finding a read-only flow prints, or nil when there
    /// is nothing to say. It NAMES the re-render command — a finding that does
    /// not say what to type is a finding the operator has to research.
    public func advisory(siteID: String) -> String? {
        let repair = "re-render with: "
            + ClusterProvisioner.renderControllerCommand(siteID: siteID)
        switch self {
        case .current, .notApplicable:
            return nil
        case .absent:
            return "no rendered controller script exists at this site's "
                + "metadata root yet — `cluster controller start` writes one; "
                + repair.replacingOccurrences(
                    of: "re-render with: ", with: "render it without submitting: ")
        case .stale(let reason):
            return "the RENDERED controller script is stale: \(reason). A "
                + "hand `sbatch` of it launches a controller that may not "
                + "self-chain at walltime — \(repair)"
        case .unknown(let reason):
            return "the rendered controller script could not be checked "
                + "against its template: \(reason)"
        }
    }
}

/// `<metadataRoot>/serverd.host` — the record the controller job writes so the
/// tunnel knows which compute node to forward to.
///
/// A stale host file must never be treated as proof that a controller is
/// alive (plan §7.10): the job id that wrote it is compared against the job
/// the scheduler currently reports.
public enum ClusterDaemonHostObservation: Sendable, Equatable {
    case absent
    case current(host: String)
    case stale(host: String, reason: String)
    case notApplicable

    public var summary: String {
        switch self {
        case .absent: "absent"
        case .current(let host): "current (\(host))"
        case .stale(_, let reason): "stale (\(reason))"
        case .notApplicable: "notApplicable"
        }
    }

    public var host: String? {
        switch self {
        case .current(let host), .stale(let host, _): host
        case .absent, .notApplicable: nil
        }
    }
}

/// The local SSH forward. Identity is site + remote identity + target host +
/// remote port + local port (plan §7.7) — an open local port is not a tunnel.
public enum ClusterTunnelObservation: Sendable, Equatable {
    case absent
    case up(localPort: Int)
    /// A persisted forward record whose forward is gone (or points somewhere
    /// else) — repairable, and it must be repaired rather than duplicated.
    case stale(localPort: Int, reason: String)
    /// Something else holds the local port.
    case conflicted(localPort: Int, reason: String)
    case notApplicable

    public var summary: String {
        switch self {
        case .absent: "absent"
        case .up(let port): "up (127.0.0.1:\(port))"
        case .stale(let port, let reason): "stale (\(port): \(reason))"
        case .conflicted(let port, let reason): "conflicted (\(port): \(reason))"
        case .notApplicable: "notApplicable"
        }
    }

    public var localPort: Int? {
        switch self {
        case .up(let port), .stale(let port, _), .conflicted(let port, _): port
        case .absent, .notApplicable: nil
        }
    }
}

/// What answered at the endpoint. `cluster connect` must prove endpoint
/// IDENTITY and authentication, never just an open TCP port (plan §7.11).
public enum ClusterServerHTTPObservation: Sendable, Equatable {
    case unreachable(reason: String)
    case reachable(build: String?, role: String?, root: String?)
    /// Something answered, but it is not the server this site expects.
    case identityMismatch(reason: String)
    case authFailed

    public var summary: String {
        switch self {
        case .unreachable: "unreachable"
        case .reachable: "reachable"
        case .identityMismatch(let reason): "identityMismatch (\(reason))"
        case .authFailed: "authFailed"
        }
    }

    public var serverBuild: String? {
        if case .reachable(let build, _, _) = self { return build }
        return nil
    }
}

/// The saved connection entry for this site in the shared repository.
public enum ClusterRegistrationObservation: Sendable, Equatable {
    case absent
    case present(endpoint: String)
    /// More than one record shares the site's canonical remote identity — a
    /// registry fork, reported rather than silently merged.
    case duplicate(count: Int)

    public var summary: String {
        switch self {
        case .absent: "absent"
        case .present(let endpoint): "present (\(endpoint))"
        case .duplicate(let count): "duplicate (\(count))"
        }
    }
}

/// The bearer token, described ONLY as presence and provenance. There is no
/// representation of the token's value anywhere in this vocabulary.
public enum ClusterBearerTokenObservation: String, Sendable, Codable, CaseIterable {
    case absent
    /// In the secret store, not yet exercised against the server.
    case present
    case accepted
    case rejected

    public var summary: String { rawValue }

    public var isAvailable: Bool { self != .absent }
}

// MARK: - The observed state

/// Everything one inspection pass learned about a site, layer by layer.
/// Produced by `ClusterLifecycleInspector`, consumed by
/// `ClusterLifecyclePlanner` (a pure function of exactly this plus the site,
/// the target, and the granted permissions).
public struct ClusterObservedState: Sendable, Equatable {
    public var siteID: String
    public var siteName: String
    /// SHA-256 of the site profile's canonical JSON — so an operation record
    /// can say which profile it acted on without copying the profile.
    public var siteProfileHash: String
    public var observedAt: Date

    public var siteConfiguration: ClusterSiteConfigurationObservation
    public var controlMaster: ClusterControlMasterObservation
    public var payload: ClusterPayloadObservation
    public var bootstrap: ClusterBootstrapObservation
    /// The installed environment file against the profile's render (public
    /// issue #18). A layer of its own: `bootstrap: valid` says the file
    /// SOURCES, and says nothing about whether it holds what the profile
    /// declares. A differing file is a warning, never a blocker — a site kept
    /// by hand keeps working — and it raises the `environmentFileDrift`
    /// advisory.
    public var environmentFile: ClusterEnvironmentFileReport = .init(
        state: .unknown, path: ClusterProvisioningConfiguration.defaultEnvFile,
        detail: "not inspected")
    public var profileValidation: ClusterProfileValidationObservation
    public var controller: ClusterControllerObservation
    /// The queue's reason word for the controller job (`squeue`'s `%r`),
    /// where this observation's reading of the queue showed the job and
    /// gave one other than `None`. Beside `controller`, and not part of it:
    /// the judgement of a job reads the state alone.
    public var controllerQueueReason: String? = nil
    /// How long the recorded controller job ran, where the reading of the
    /// job asked the site's accounting for it (`ClusterControllerRunTime`).
    /// Nil where it was not asked.
    public var controllerRunTime: ClusterControllerRunTime? = nil
    /// How many of this site's controller jobs in a row, the newest first,
    /// these records never saw serving
    /// (`ClusterProvisioningOperations.controllersNotSeenServingInARow`).
    /// Nil where the site has no controller job, or the records name none.
    public var controllersNotSeenServingInARow: Int? = nil
    /// The rendered controller script vs the deployed template (§1 field
    /// report). Observed on the daemon-in-a-job topology only.
    public var controllerScript: ClusterControllerScriptObservation
    public var daemonHost: ClusterDaemonHostObservation
    public var tunnel: ClusterTunnelObservation
    public var serverHTTP: ClusterServerHTTPObservation
    public var deployedControllerBuild: String? = nil
    public var registration: ClusterRegistrationObservation
    public var bearerToken: ClusterBearerTokenObservation
    /// Whether a durable bootstrap plan matching the CURRENT site +
    /// configuration has been reviewed (§7.9). Observed rather than derived
    /// so the planner stays pure: computing the expected plan hash needs the
    /// provisioning configuration, which the planner deliberately does not
    /// see. Any site, payload, root, resource, or command change makes this
    /// false again.
    public var bootstrapPlanReviewed: Bool

    public init(
        siteID: String,
        siteName: String,
        siteProfileHash: String = "",
        observedAt: Date = Date(),
        siteConfiguration: ClusterSiteConfigurationObservation = .valid,
        controlMaster: ClusterControlMasterObservation = .absent,
        payload: ClusterPayloadObservation = .unknown(reason: "not inspected"),
        bootstrap: ClusterBootstrapObservation = .unknown(reason: "not inspected"),
        profileValidation: ClusterProfileValidationObservation = .notRun,
        controller: ClusterControllerObservation = .absent,
        controllerScript: ClusterControllerScriptObservation = .notApplicable,
        daemonHost: ClusterDaemonHostObservation = .absent,
        tunnel: ClusterTunnelObservation = .absent,
        serverHTTP: ClusterServerHTTPObservation = .unreachable(reason: "not probed"),
        registration: ClusterRegistrationObservation = .absent,
        bearerToken: ClusterBearerTokenObservation = .absent,
        bootstrapPlanReviewed: Bool = false
    ) {
        self.siteID = siteID
        self.siteName = siteName
        self.siteProfileHash = siteProfileHash
        self.observedAt = observedAt
        self.siteConfiguration = siteConfiguration
        self.controlMaster = controlMaster
        self.payload = payload
        self.bootstrap = bootstrap
        self.profileValidation = profileValidation
        self.controller = controller
        self.controllerScript = controllerScript
        self.daemonHost = daemonHost
        self.tunnel = tunnel
        self.serverHTTP = serverHTTP
        self.registration = registration
        self.bearerToken = bearerToken
        self.bootstrapPlanReviewed = bootstrapPlanReviewed
    }

    /// Layer → stable summary string, for the machine envelope and for
    /// "every failure names the failing layer" diagnostics. Ordered.
    public var layerSummaries: [(layer: String, state: String)] {
        [
            ("siteConfiguration", siteConfiguration.summary),
            ("controlMaster", controlMaster.summary),
            ("payload", payload.summary),
            ("bootstrap", bootstrap.summary),
            ("environmentFile", environmentFile.summary),
            ("profileValidation", profileValidation.summary),
            ("controller", controller.summary),
            ("controllerScript", controllerScript.summary),
            ("daemonHost", daemonHost.summary),
            ("tunnel", tunnel.summary),
            ("serverHTTP", serverHTTP.summary),
            ("controllerBuild", controllerBuildSummary),
            ("registration", registration.summary),
            ("bearerToken", bearerToken.summary),
        ]
    }

    public var controllerBuildSummary: String {
        ClusterServerBuildReport(running: serverHTTP.serverBuild, deployed: deployedControllerBuild).summary
    }
    public var controllerBuildAdvisory: String? {
        ClusterServerBuildReport(running: serverHTTP.serverBuild, deployed: deployedControllerBuild).advisory
    }

    /// Non-blocking findings: things a reader must be told even though the
    /// ladder is satisfied. Distinct from `ClusterLifecyclePlan.blockers`,
    /// which stop work — a stale rendered controller script does not stop
    /// anything, it just means the next hand `sbatch` is a chain-less
    /// controller, and the operator has to know that BEFORE the walltime.
    public var advisories: [String] {
        [
            environmentFile.advisory(code: .environmentFileDrift, siteID: siteID),
            controllerScript.advisory(siteID: siteID), controllerBuildAdvisory,
        ].compactMap { $0 } + controllerAdvisories.map(\.sentence)
    }

    /// The count of controller jobs in a row that were never seen serving at
    /// which the count is raised as an advisory. One such job is the usual
    /// case of a job that has just ended, and is answered on its own.
    public static let controllersNotSeenServingAdvisoryFloor = 2

    public static let controllersNotSeenServingCode = "controllersNotSeenServing"
    public static let controllerRunTimeUnreadCode = "controllerRunTimeUnread"
    public static let controllerRunTimeAwaitedCode = "controllerRunTimeAwaited"

    /// What is said of the site's controller jobs beside the reading of the
    /// newest one. Neither finding stops anything or changes what a verb
    /// does: the reading of the job does that.
    public var controllerAdvisories: [ClusterControllerAdvisory] {
        Self.controllerAdvisories(
            siteID: siteID, notSeenServingInARow: controllersNotSeenServingInARow,
            runTime: controllerRunTime)
    }

    /// The same findings from their two inputs, for a verb that reads the
    /// controller job without a whole observation (`cluster controller
    /// status`).
    public static func controllerAdvisories(
        siteID: String, notSeenServingInARow: Int?, runTime: ClusterControllerRunTime?
    ) -> [ClusterControllerAdvisory] {
        var findings: [ClusterControllerAdvisory] = []
        if let count = notSeenServingInARow,
            count >= Self.controllersNotSeenServingAdvisoryFloor
        {
            findings.append(
                ClusterControllerAdvisory(
                    code: Self.controllersNotSeenServingCode,
                    message: "the last \(count) controller jobs this Mac recorded for the "
                        + "site were never seen serving. Each one that ran spent an "
                        + "allocation. A job is seen serving only by `cluster ensure` or "
                        + "`cluster connect` run on this Mac as far as the server, or by "
                        + "`cluster controller adopt` of a job that serves, so a job that "
                        + "served while none of them was run is counted here",
                    repairAction: "Before a controller is started again and again, a "
                        + "person reads what the last ones wrote: `steerlab-cli cluster "
                        + "controller logs --site \(siteID)` reads the newest job these "
                        + "records name, and `--job-id <id>` an earlier one."))
        }
        if let runTime, case .awaited(let reason) = runTime.reading {
            findings.append(
                ClusterControllerAdvisory(
                    code: Self.controllerRunTimeAwaitedCode,
                    message: "controller job \(runTime.jobID) ended as \(runTime.endState) "
                        + "and was never seen serving, and the site's accounting does not "
                        + "show yet how long it ran (\(reason)). How long it ran decides "
                        + "whether a new job may follow it, so `cluster ensure` and "
                        + "`cluster connect` submit none yet",
                    repairAction: "Repeat `steerlab-cli cluster ensure --site \(siteID)`: "
                        + "it asks the accounting again. The wait is counted from the "
                        + "first `ensure`, `connect`, or `controller stop` that recorded "
                        + "the job as ended, so a verb that only reads does not end it. "
                        + "`steerlab-cli cluster controller start --site \(siteID)`, which "
                        + "a person types, starts a controller without waiting."))
        }
        if let runTime, case .unreadable(let reason) = runTime.reading {
            findings.append(
                ClusterControllerAdvisory(
                    code: Self.controllerRunTimeUnreadCode,
                    message: "controller job \(runTime.jobID) ended as \(runTime.endState) "
                        + "and was never seen serving, and how long it ran could not be "
                        + "read from the site's accounting (\(reason)). So it is not known "
                        + "whether it was ended at startup, and it is read as a job that a "
                        + "new one may follow",
                    repairAction: "A person checks how long the job ran (the site's "
                        + "accounting, or `steerlab-cli cluster controller logs --site "
                        + "\(siteID)`) before a controller is started again and again."))
        }
        return findings
    }
}

// MARK: - Plan

/// How a transition is allowed to happen. Total by construction so the CLI can
/// answer "may I run this now?" without parsing prose.
public struct ClusterTransitionGating: Sendable, Equatable {
    /// Observes only — safe to run without any permission.
    public var isReadOnly: Bool
    /// Blocked until a human completes institutional authentication in their
    /// own Terminal. The agent never handles the credential.
    public var requiresHumanAuthentication: Bool
    /// The permission the caller must have granted; nil when none is needed.
    public var requiredPermission: ClusterLifecyclePermissions?
    /// Submits work and returns — completion is observed later, never held
    /// open in a foreground ssh session.
    public var isAsynchronous: Bool
    /// Consumes a scheduler allocation or otherwise costs the researcher.
    public var isResourceConsuming: Bool
    /// Nothing to do: this rung is already reached.
    public var isAlreadySatisfied: Bool
    /// `cluster ensure` does not take this step, with any permission: a
    /// person takes it, with the command the reason names. No permission
    /// flag is asked for, because none would change the answer.
    public var isWithheld: Bool

    public init(
        isReadOnly: Bool = false,
        requiresHumanAuthentication: Bool = false,
        requiredPermission: ClusterLifecyclePermissions? = nil,
        isAsynchronous: Bool = false,
        isResourceConsuming: Bool = false,
        isAlreadySatisfied: Bool = false,
        isWithheld: Bool = false
    ) {
        self.isReadOnly = isReadOnly
        self.requiresHumanAuthentication = requiresHumanAuthentication
        self.requiredPermission = requiredPermission
        self.isAsynchronous = isAsynchronous
        self.isResourceConsuming = isResourceConsuming
        self.isAlreadySatisfied = isAlreadySatisfied
        self.isWithheld = isWithheld
    }

    public static let satisfied = ClusterTransitionGating(
        isReadOnly: true, isAlreadySatisfied: true)

    /// Stable labels for the machine envelope.
    public var labels: [String] {
        var out: [String] = []
        if isAlreadySatisfied { out.append("alreadySatisfied") }
        if isReadOnly { out.append("readOnly") }
        if requiresHumanAuthentication { out.append("humanGated") }
        if requiredPermission != nil { out.append("approvalGated") }
        if isAsynchronous { out.append("asynchronous") }
        if isResourceConsuming { out.append("resourceConsuming") }
        if isWithheld { out.append("withheld") }
        return out
    }
}

/// One ordered step of the plan, with WHY it is required.
public struct ClusterLifecycleTransition: Sendable, Equatable, Identifiable {
    public var step: ClusterLifecycleStep
    /// Plain-language justification, rendered verbatim by both clients.
    public var reason: String
    public var gating: ClusterTransitionGating

    public var id: String { step.rawValue }

    public init(
        step: ClusterLifecycleStep, reason: String, gating: ClusterTransitionGating
    ) {
        self.step = step
        self.reason = reason
        self.gating = gating
    }

    public var isSatisfied: Bool { gating.isAlreadySatisfied }

    /// Whether this transition may execute given the granted permissions.
    public func isPermitted(by permissions: ClusterLifecyclePermissions) -> Bool {
        guard let required = gating.requiredPermission else { return true }
        return permissions.contains(required)
    }
}

/// The ordered answer to "what remains to reach the target".
public struct ClusterLifecyclePlan: Sendable, Equatable {
    public var target: ClusterLifecycleTarget
    /// Every transition on the path, satisfied ones included — the plan is a
    /// description of the whole ladder, not just the remainder.
    public var transitions: [ClusterLifecycleTransition]
    /// Hard refusals: nothing on this site can proceed until they are fixed.
    public var blockers: [String]

    public init(
        target: ClusterLifecycleTarget,
        transitions: [ClusterLifecycleTransition],
        blockers: [String] = []
    ) {
        self.target = target
        self.transitions = transitions
        self.blockers = blockers
    }

    public var remaining: [ClusterLifecycleTransition] {
        transitions.filter { !$0.isSatisfied }
    }

    public var isSatisfied: Bool { blockers.isEmpty && remaining.isEmpty }

    /// The next transition to consider — the first unsatisfied one. Order is
    /// the ladder order, so this is also "the lowest layer that is not up".
    public var next: ClusterLifecycleTransition? { remaining.first }

    /// The step this plan has that `cluster ensure` withholds, where `ensure`
    /// would give that answer of this plan: the step is the plan's next one,
    /// or the one step before it is a validation that has not been run.
    /// `ensure` runs that validation on its way, and where it passes, the
    /// step is the next one. Nil where the site is blocked.
    ///
    /// The verbs that only report (`plan`, `status`, `diagnose`) answer by
    /// this, so that they give this answer where `ensure` would, with its
    /// sentence. Where another step stands first (a push or a bootstrap
    /// that lacks its flag, a validation that failed, the SSH sign-in),
    /// `ensure` answers for that step, and so do they: see
    /// `withheldBehindOtherSteps`. The state of such an answer is each
    /// verb's own. `status` and `diagnose` judge with every flag and take
    /// no step, so a push that lacks its flag under `ensure`, or a
    /// validation that failed, is `planned` for them: a step to take.
    /// `plan` judges with the flags it was given, and answers for one it
    /// lacks as `ensure` does.
    public func withheld(
        validation: ClusterProfileValidationObservation
    ) -> ClusterLifecycleTransition? {
        guard blockers.isEmpty else { return nil }
        var steps = remaining[...]
        if validation == .notRun, steps.first?.step == .validate {
            steps = steps.dropFirst()
        }
        guard let step = steps.first, step.gating.isWithheld else { return nil }
        return step
    }

    /// A step `cluster ensure` withholds that stands behind a step `ensure`
    /// answers for first. The answer is that first step's, and its message
    /// names this one too: taking the first step does not bring the target
    /// within `ensure`'s reach. Nil where the site is blocked or the SSH
    /// sign-in comes first, because the site was then not read far enough
    /// to say.
    public func withheldBehindOtherSteps(
        validation: ClusterProfileValidationObservation
    ) -> ClusterLifecycleTransition? {
        guard blockers.isEmpty, next?.gating.requiresHumanAuthentication != true,
            withheld(validation: validation) == nil
        else { return nil }
        return remaining.first { $0.gating.isWithheld }
    }

    /// The state this plan implies, before anything is executed.
    public func state(
        permissions: ClusterLifecyclePermissions
    ) -> ClusterLifecycleState {
        if !blockers.isEmpty { return .blocked }
        guard let next else { return .ready }
        if next.gating.requiresHumanAuthentication { return .needsHumanAuthentication }
        // A step that is withheld is a failure with any permission, so it is
        // one before a permission is asked for.
        if next.gating.isWithheld { return .failed }
        if !next.isPermitted(by: permissions) { return .needsApproval }
        if next.step == .controllerWait {
            // A queued job is durably PENDING (poll and it will move). A job
            // whose state could not be READ is DEGRADED — retryable, and
            // explicitly not a licence to submit another controller.
            return next.gating.isAsynchronous ? .pending : .degraded
        }
        return .planned
    }
}

// MARK: - Result envelope

/// What one `plan` / `ensure` invocation reports. This is the shape Phase C
/// serializes; it deliberately contains no credential-shaped field.
public struct ClusterLifecycleResult: Sendable, Equatable {
    public static let schemaVersion = 1

    public var operationID: String
    public var siteID: String
    public var siteName: String
    public var target: ClusterLifecycleTarget
    public var state: ClusterLifecycleState
    /// The step the state is ABOUT (the one that ran, or the one blocking).
    public var step: ClusterLifecycleStep?
    /// Whether this invocation changed anything. A repeated `ensure` at ready
    /// must report false.
    public var changed: Bool
    public var observedAt: Date
    public var message: String
    /// How long to wait before repeating, for durable-pending states.
    public var retryAfterSeconds: Int?
    /// The exact next command's shape — verb + whether a human must act.
    public var nextAction: NextAction?
    /// Local endpoint once connected (`http://127.0.0.1:<port>`).
    public var endpoint: String?
    /// PRESENCE only.
    public var tokenAvailable: Bool
    /// PROVENANCE only ("keychain"); never the value.
    public var tokenSource: String?
    public var serverBuild: String?
    public var schedulerJobID: String?
    public var schedulerState: String?
    /// The queue's reason word for the job, where the queue showed the job
    /// and gave one (`ClusterObservedState.controllerQueueReason`).
    public var schedulerReason: String?
    public var observed: ClusterObservedState
    public var plan: ClusterLifecyclePlan
    /// Set when a step of this invocation ran and reached a failure that the
    /// caller has to see before it repeats the command: the step's own code,
    /// its own sentence, and a repair that names this site. The state is
    /// then `failed`, and `nextAction` is absent, so that nothing points at
    /// a bare repeat. Today only the `bootstrapApply` step sets it: a
    /// repeated `ensure` submits a new bootstrap job after a failed one.
    public var failure: Failure?

    /// A step's failure, as the envelope's `error` carries it.
    public struct Failure: Sendable, Equatable {
        public var code: String
        public var reason: String
        public var repairAction: String

        public init(code: String, reason: String, repairAction: String) {
            self.code = code
            self.reason = reason
            self.repairAction = repairAction
        }
    }

    public struct NextAction: Sendable, Equatable {
        public var verb: String
        public var requiresHuman: Bool
        /// Permissions the caller would have to grant, as CLI flags.
        public var missingPermissionFlags: [String]
        public var detail: String?

        public init(
            verb: String, requiresHuman: Bool = false,
            missingPermissionFlags: [String] = [], detail: String? = nil
        ) {
            self.verb = verb
            self.requiresHuman = requiresHuman
            self.missingPermissionFlags = missingPermissionFlags
            self.detail = detail
        }
    }

    public init(
        operationID: String,
        siteID: String,
        siteName: String,
        target: ClusterLifecycleTarget,
        state: ClusterLifecycleState,
        step: ClusterLifecycleStep? = nil,
        changed: Bool = false,
        observedAt: Date = Date(),
        message: String,
        retryAfterSeconds: Int? = nil,
        nextAction: NextAction? = nil,
        endpoint: String? = nil,
        tokenAvailable: Bool = false,
        tokenSource: String? = nil,
        serverBuild: String? = nil,
        schedulerJobID: String? = nil,
        schedulerState: String? = nil,
        schedulerReason: String? = nil,
        observed: ClusterObservedState,
        plan: ClusterLifecyclePlan,
        failure: Failure? = nil
    ) {
        self.failure = failure
        self.operationID = operationID
        self.siteID = siteID
        self.siteName = siteName
        self.target = target
        self.state = state
        self.step = step
        self.changed = changed
        self.observedAt = observedAt
        self.message = message
        self.retryAfterSeconds = retryAfterSeconds
        self.nextAction = nextAction
        self.endpoint = endpoint
        self.tokenAvailable = tokenAvailable
        self.tokenSource = tokenSource
        self.serverBuild = serverBuild
        self.schedulerJobID = schedulerJobID
        self.schedulerState = schedulerState
        self.schedulerReason = schedulerReason
        self.observed = observed
        self.plan = plan
    }

    public var exitCode: Int32 { state.exitCode }
}

// MARK: - Errors

/// Typed lifecycle failures, surfaced to run logs and the JSON envelope with a
/// stable `code` (never a localized string match).
public enum ClusterLifecycleError: Error, LocalizedError, Equatable {
    case unknownSite(String)
    case siteConfigurationInvalid([String])
    /// Another process holds the site's lifecycle lock. `operationID` is
    /// the operation a record shows running, and nil where none does.
    case operationInProgress(siteID: String, operationID: String?)
    case bootstrapPlanMismatch(expected: String, supplied: String)
    case bootstrapPlanMissing
    case storeUnwritable(String)
    /// A hand-started controller job could not be PROVEN to be this site's
    /// live controller, so it is not recorded. Adopting an unverified job id
    /// would poison every later reconciliation: inspection would believe a
    /// controller exists and the planner would never start the real one.
    /// `atTheEndpoint`: the scheduler and the host record vouch for the
    /// job, and what answers through the forward is what refused it.
    case controllerAdoptionUnverified(
        jobID: String, reason: String, atTheEndpoint: Bool = false)
    /// A registry write would leave an ssh destination with NO `user@` half
    /// while the site is known to log in as `expectedUser` (open-issues §17).
    ///
    /// This is a write-time refusal because the failure at USE time is
    /// expensive and human-facing: `ssh <host>` then authenticates as the
    /// local account, and an SSO cluster reports an unknown user as
    /// unenrolled — the 2026-08-18 outage presented as "asks for my password,
    /// then tells me to enroll in 2FA, then asks again" and burned several Duo
    /// attempts before anyone suspected the registry.
    case sshLoginDropped(
        siteID: String, host: String, expectedUser: String, source: String)
    /// An import would replace a site file that is already in the canonical
    /// Sites registry. Silence is never right here: the registry is a git
    /// repository the researcher syncs between machines, and a clobbered
    /// profile is a conflict they would discover at connect time.
    case siteFileExists(siteID: String, path: String)
    /// A would-be Sites file carries a key the registry may never hold — a
    /// credential (those live in the Keychain, per machine) or a runtime fact
    /// (those live in the per-machine runtime cache). Enforced at the write,
    /// not merely documented, because the Sites directory is SHARED.
    case siteFileWouldLeak(siteID: String, keys: [String])
    /// An import carries an ssh destination with NO `user@` half and nothing
    /// anywhere contradicts it. Legal — `~/.ssh/config` can supply `User` —
    /// but it is also exactly what an accidentally login-less profile looks
    /// like, and the failure it causes arrives at Duo, hours later, reading as
    /// "asks for my password, then tells me to enroll in 2FA". So an
    /// interactive import says it AT IMPORT TIME and waits to be told to
    /// proceed; the CLI says it in the outcome message.
    case sshLoginMissing(host: String, note: String)
    /// A reviewed plan replaces the installed environment file, and the file
    /// installed now is not the one that plan compared (public issue #18).
    /// Refused before anything is pushed or submitted: nothing has changed.
    /// `planned` and `found` are digests (or `absent`), never file contents.
    case environmentFileChanged(path: String, planned: String, found: String)

    /// A bootstrap job this Mac submitted for ANOTHER reviewed plan is still
    /// recorded as pending (public issue #18, review finding 5). Following it
    /// under this plan's hash would report that job's result — which may have
    /// kept a file this plan replaces, or the reverse — as this plan's.
    /// Refused before anything runs. `jobPlanHash` is the plan that job was
    /// submitted for.
    case bootstrapJobForAnotherPlan(siteID: String, jobID: String, jobPlanHash: String)

    /// The one repair for `environmentFileChanged`, wherever it is raised.
    public static let environmentFileChangedRepair =
        "plan again: `steerlab-cli cluster bootstrap plan --site <id> "
        + "--replace-env-file` shows the difference against the file as it is now, "
        + "and prints the plan hash to apply"

    public var code: String {
        switch self {
        case .unknownSite: "unknownSite"
        case .siteConfigurationInvalid: "siteConfigurationInvalid"
        case .operationInProgress: "operationInProgress"
        case .bootstrapPlanMismatch: "bootstrapPlanMismatch"
        case .bootstrapPlanMissing: "bootstrapPlanMissing"
        case .storeUnwritable: "storeUnwritable"
        case .controllerAdoptionUnverified: "controllerAdoptionUnverified"
        case .sshLoginDropped: "sshLoginDropped"
        case .siteFileExists: "siteFileExists"
        case .siteFileWouldLeak: "siteFileWouldLeak"
        case .sshLoginMissing: "sshLoginMissing"
        case .environmentFileChanged: "environmentFileChanged"
        case .bootstrapJobForAnotherPlan: "bootstrapJobForAnotherPlan"
        }
    }

    public var errorDescription: String? {
        switch self {
        case .unknownSite(let id):
            "no saved cluster site with id '\(id)' — list them with `cluster sites list`"
        case .siteConfigurationInvalid(let problems):
            "the site profile cannot be acted on: \(problems.joined(separator: " · "))"
        case .operationInProgress(let siteID, let operationID):
            operationID.map {
                "another SteerLab process is already running a lifecycle operation "
                    + "for site \(siteID) (these records show operation \($0) as "
                    + "running) — observe it rather than starting a second one"
            }
                ?? "another SteerLab process holds the lifecycle lock for site "
                + "\(siteID): a `cluster ensure`, `cluster connect`, or `cluster "
                + "controller start`, `stop`, or `adopt` that is running now and "
                + "has recorded no operation yet — wait for it to end rather than "
                + "starting a second one"
        case .bootstrapPlanMismatch(let expected, let supplied):
            "the bootstrap plan changed since it was reviewed (reviewed "
                + "\(supplied.prefix(12)), current \(expected.prefix(12))) — "
                + "re-run the dry run and review the new plan"
        case .bootstrapPlanMissing:
            "no reviewed bootstrap plan for this site — run the dry run first"
        case .storeUnwritable(let detail):
            "the cluster operation store is not writable: \(detail)"
        case .controllerAdoptionUnverified(let jobID, let reason, _):
            "controller job \(jobID) could not be verified as this site's live "
                + "controller (\(reason)) — it was NOT recorded"
        case .sshLoginDropped(let siteID, let host, let expectedUser, let source):
            "the ssh destination for '\(siteID)' would be saved as '\(host)', "
                + "with no login half, but this site logs in as "
                + "'\(expectedUser)' (\(source)) — `ssh \(host)` would "
                + "authenticate as the LOCAL account, which an SSO cluster "
                + "reports as an unenrolled user; the registry write is refused"
        case .siteFileExists(let siteID, let path):
            "the site registry already holds '\(siteID)' (\(path)) — importing "
                + "over it would discard a profile you may be syncing between "
                + "machines; re-run with --force to replace it deliberately"
        case .siteFileWouldLeak(let siteID, let keys):
            "refusing to write site '\(siteID)': the document carries "
                + "\(keys.joined(separator: ", ")), which the shared Sites "
                + "registry never holds — credentials live in the Keychain "
                + "(per machine) and connection state in the per-machine "
                + "runtime cache"
        case .sshLoginMissing(_, let note):
            note
        case .environmentFileChanged(let path, let planned, let found):
            "the environment file \(path) is not the file the reviewed plan saw (the "
                + "plan saw \(Self.digestWords(planned)); it is now "
                + "\(Self.digestWords(found))), so it was not replaced and nothing was "
                + "changed"
        case .bootstrapJobForAnotherPlan(let siteID, let jobID, let jobPlanHash):
            "bootstrap job \(jobID) is already submitted for site \(siteID) under "
                + "another reviewed plan (\(jobPlanHash.prefix(12))), and its result "
                + "would not be this plan's — nothing was run"
        }
    }

    /// A digest as a reader meets it: `sha256 1a2b3c4d5e6f` for a digest, and
    /// the word itself (`absent`, `unreadable (…)`) for anything else.
    static func digestWords(_ value: String) -> String {
        value.count == 64 && value.allSatisfy(\.isHexDigit)
            ? "sha256 \(value.prefix(12))" : value
    }
}

/// Read-only build comparison shared by cluster status and the app.
public struct ClusterServerBuildReport: Sendable, Equatable {
    public var running: String?
    public var deployed: String?
    public init(running: String?, deployed: String?) {
        self.running = running; self.deployed = deployed
    }
    public var summary: String {
        "running: \(running ?? "unknown"); deployed: \(deployed ?? "unknown")"
    }

    public var advisory: String? {
        guard let running = running, let deployed = deployed,
              let suffix = running.split(separator: "+", maxSplits: 1).last,
              running.contains("+") else { return nil }
        let loaded = String(suffix)
        // Prefix comparison is only meaningful for clean hexadecimal commit IDs.
        let hex = CharacterSet(charactersIn: "0123456789abcdef")
        let clean = [loaded, deployed].allSatisfy { value in
            value.count >= 8 && value.unicodeScalars.allSatisfy { hex.contains($0) }
        }
        if loaded == deployed || (clean && (loaded.hasPrefix(deployed) || deployed.hasPrefix(loaded))) { return nil }
        return "The running controller (\(loaded)) differs from deployed code (\(deployed)). A push does not reload it. Arrange a reviewed restart after checking active work, then make fresh execution plans."
    }

}
