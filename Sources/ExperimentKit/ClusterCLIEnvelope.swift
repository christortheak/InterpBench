import Foundation

// =============================================================================
// The stable machine protocol (CLUSTER-CLI-LIFECYCLE-PLAN §6.5) — Phase C.
//
// One versioned envelope for every `cluster` verb. In `--json` mode stdout
// carries EXACTLY ONE of these documents and nothing else; human diagnostics go
// to stderr; there are no ANSI sequences anywhere.
//
// This is a SERIALIZATION VIEW of `ClusterLifecycleResult`, not a second source
// of truth: every lifecycle field is copied from the result, and the envelope
// adds only what a command line has that a lifecycle result does not (which
// verb ran, a rendered argv, a registry listing, a typed refusal).
//
// The security rule is structural rather than editorial: there is no property
// on this type, or on any type it nests, that can hold a credential. The bearer
// token appears as `tokenAvailable` (a Bool) and `tokenSource` (a provenance
// label). Command fields are argv ARRAYS, and the only commands rendered are
// ones the lifecycle composes itself — never a string a caller supplied.
// =============================================================================

public struct ClusterCLIEnvelope: Encodable, Sendable, Equatable {

    // MARK: Nested payloads

    /// The exact next command's shape. Mirrors
    /// `ClusterLifecycleResult.NextAction`.
    public struct NextAction: Encodable, Sendable, Equatable {
        public var verb: String
        public var requiresHuman: Bool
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

    /// One independently observed lifecycle layer (§7.2). Deliberately a list
    /// of layers rather than a `connected` Boolean.
    public struct Layer: Encodable, Sendable, Equatable {
        public var layer: String
        public var state: String
    }

    /// One planned transition, with why it is required and how it is gated.
    public struct PlanStep: Encodable, Sendable, Equatable {
        public var step: String
        public var reason: String
        /// `alreadySatisfied` / `readOnly` / `humanGated` / `approvalGated` /
        /// `asynchronous` / `resourceConsuming` / `withheld` (a step that
        /// `cluster ensure` does not take with any permission).
        public var gating: [String]
        public var satisfied: Bool
        /// The flag that would authorize it, when it is approval-gated.
        public var requiredPermissionFlags: [String]
    }

    /// One saved site. Non-secret by construction.
    public struct Site: Encodable, Sendable, Equatable {
        public var id: String
        public var name: String
        public var transport: String
        public var topology: String
        public var scheduler: String
        public var lastEndpoint: String?
        public var lastServerBuild: String?
        /// PRESENCE only — never the token, never its length.
        public var tokenAvailable: Bool
    }

    /// `cluster import` (open-issues §20), as data. Names only — no remote
    /// path, no host, no byte of a credential — so a machine caller gets the
    /// same facts the human report prints.
    public struct ImportSummary: Encodable, Sendable, Equatable {
        public var dryRun: Bool
        /// Run directories imported (or, in a dry run, that would be).
        public var imported: [String]
        public var alreadyComplete: [String]
        /// The `<name>-reimport` copies `--reimport-drifted` made (or, in a
        /// dry run, would make): drifted directories whose cluster copy came
        /// home beside the untouched local one.
        public var reimported: [String]
        /// Drifted directories an earlier reimport already settled — a copy
        /// here matches the cluster, so the pair is no longer a violation.
        public var driftResolved: [String]
        /// Run directories whose remote inventory carries records but no
        /// `report.json`: the run, or its shard merge, has not finished on the
        /// cluster. Bytes came home; nothing was certified complete.
        public var incompleteRuns: [String]
        /// Skipped by the policy: shard partials, library subtrees, and
        /// directories outside `--since`.
        public var skippedByPolicy: [String]
        /// Held back because the stage has not written its completion
        /// artifact yet. Expected to transfer on a later import.
        public var skippedInProgress: [String]
        /// Shapes the policy does not recognize. Imported conservatively.
        public var unknownShapes: [String]
        /// Shard-partial families a merge is EVIDENCED for, and so may be
        /// dropped from cluster scratch. A report, never an action.
        public var purgeEligible: [String]
        /// Families the evidence gate refused to call eligible: orphans, and
        /// merged-looking runs with no completeness stamp.
        public var purgeBlocked: [String]
        /// Studies whose live manifest holds fewer arms than their own
        /// imported run evidence — cluster authoring that never came home
        /// (§8 residual (a)). A report; the import never writes experiments/.
        public var authoringDivergences: [String]
        /// Immutability violations and verification failures, in full.
        public var violations: [String]
        /// Run directories the rebuilt catalog covers.
        public var catalogRuns: Int?
    }

    /// One step of `bootstrap.sh`'s own report, in the script's order: the
    /// step's name and the state the script gave it (`ok`, `skipped`,
    /// `failed`, `planned`, `pending`).
    public struct BootstrapStep: Encodable, Sendable, Equatable {
        public var step: String
        public var state: String
    }

    /// A typed refusal: stable code, plain-language reason, concrete repair.
    public struct Failure: Encodable, Sendable, Equatable {
        public var code: String
        public var reason: String
        public var repairAction: String
    }

    /// One durable operation record, summarized for `diagnose`.
    public struct Operation: Encodable, Sendable, Equatable {
        public var operationID: String
        public var state: String
        public var target: String
        public var startedAt: Date
        public var updatedAt: Date
        public var authorizedMutations: [String]
        public var controllerJobID: String?
        public var bootstrapJobID: String?
        public var failureCode: String?
        public var repairAction: String?
    }

    // MARK: Required common fields (§6.5)

    public let schemaVersion: Int
    /// Which verb produced this document, e.g. `cluster ensure`.
    public var verb: String
    public var state: String
    public var changed: Bool
    public var observedAt: Date
    public var message: String

    // MARK: Optional fields

    public var operationID: String?
    public var siteID: String?
    public var siteName: String?
    public var target: String?
    public var step: String?
    public var retryAfterSeconds: Int?
    public var nextAction: NextAction?
    public var endpoint: String?
    public var tokenAvailable: Bool?
    public var tokenSource: String?
    public var serverBuild: String?
    public var schedulerJobID: String?
    public var schedulerState: String?
    /// The queue's reason word for the job (`squeue`'s `%r`: `Resources`,
    /// `NonZeroExitCode`, `TimeLimit`), where the queue showed the job and
    /// gave one other than `None`. It was carried for a queued job alone,
    /// inside the message.
    public var schedulerReason: String?
    /// How many of the site's controller jobs in a row, the newest first,
    /// this Mac's records never saw serving. The newest is not counted
    /// while it is queued or running, a job that was seen serving ends the
    /// row, and a job stopped from this Mac is passed over. At two or more
    /// the advisory `controllersNotSeenServing` is raised. Only `cluster
    /// ensure` and `cluster connect` run on this Mac see a job serving, so
    /// a job that served while neither was run is counted. Absent where
    /// the site has no controller job or the records name none.
    public var controllersNotSeenServingInARow: Int?
    /// How long the recorded controller job ran, in seconds, as the site's
    /// accounting gives it. It is read for one kind of job only: one that
    /// was never seen serving, was not stopped from this Mac, and was ended
    /// from outside (`CANCELLED`, `TIMEOUT`, `NODE_FAIL`, and the like). A
    /// job that ran for under five minutes is then read as ended before
    /// serving. Where the accounting could not be read the field is absent
    /// and the advisory `controllerRunTimeUnread` says so.
    public var controllerRunSeconds: Int?
    public var layers: [Layer]?
    public var plan: [PlanStep]?
    public var blockers: [String]?
    /// Non-blocking findings a reader must be told about even at `ready`
    /// (open-issues §1 field report, 2026-08-20). `blockers` stop work;
    /// these do not — a stale rendered controller script serves fine, it just
    /// cannot chain, and the operator has to learn that BEFORE the walltime
    /// rather than from a missing successor.
    public var advisories: [String]?
    /// The advisories that have parts, as fields: the layer that reported
    /// each, a code to match on, what was found, and the repair (public issue
    /// #19). Each is also a sentence in `advisories`, which stays an array of
    /// strings. The type and what fills it are in
    /// `ClusterProfileValidation.swift`.
    public var advisoryDetails: [Advisory]?
    public var sites: [Site]?
    /// argv ARRAY, never a shell string (§6.5).
    public var command: [String]?
    /// The reviewed bootstrap plan's hash, for `bootstrap apply --plan-hash`.
    public var planHash: String?
    /// `cluster bootstrap plan`: the dry run the hash approves, so a caller
    /// can READ what `bootstrap apply` will run — the materialization line,
    /// the exact composed command, and `bootstrap.sh`'s one line per step.
    /// The script's trailing JSON report is left out: it is parsed, not read.
    /// It carries what the command and the dry run print: paths, scheduler
    /// settings, and the site profile's values, which by contract hold no
    /// secret (the token never enters the command). It is printed as is; only
    /// `diagnose --redact` passes envelopes through `redacted()`.
    public var planTranscript: [String]?
    /// The environment file installed on the site against the one the profile
    /// renders (public issue #18): which of them holds (`state`), what a plan
    /// will do or an apply did (`disposition`), both SHA-256 digests, the
    /// variables only the site sets, only the profile sets, and both set
    /// differently — each with the profile field that declares it — and the
    /// count of lines that were not compared. A value under a secret-like
    /// name is `<masked>`; nothing else of the installed file is here.
    /// Carried by `bootstrap plan`, `bootstrap apply`, `bootstrap status`,
    /// `status`, `diagnose`, `plan`, and `ensure`.
    public var environmentFile: ClusterEnvironmentFileReport?
    /// `bootstrap plan` / `bootstrap apply`: each step's state from the
    /// script's own report, so a caller sees what ran rather than a summary.
    public var bootstrapSteps: [BootstrapStep]?
    /// Where a log lives on the far side.
    public var logPath: String?
    /// `cluster controller logs`: the lines that were read from `logPath`,
    /// oldest first, and how many (public issue #20). The text output prints
    /// the lines; before this the envelope carried the path and the count in
    /// its message, and not the lines. They are the controller's own output,
    /// given as the text output gives them.
    public var logLines: [String]?
    public var logLineCount: Int?
    /// Whether the log holds lines before the ones in `logLines`. It is known,
    /// not inferred from a full count: the verb reads one line more than it
    /// carries, and this is true only when that line came back.
    public var logTruncated: Bool?
    /// `cluster controller logs`: the job's error file, which stands beside
    /// its log, and the lines read from it, as `logLines` are read from the
    /// log. A controller job writes what stops it at startup to this file,
    /// and not to the log, so for a job that ended before serving the cause
    /// is here.
    public var errorLogPath: String?
    public var errorLogLines: [String]?
    public var errorLogLineCount: Int?
    public var errorLogTruncated: Bool?
    /// A file this verb wrote locally (`sites export`).
    public var outputPath: String?
    public var operations: [Operation]?
    /// `cluster preview` (WP5 §3.3): the complete generated environment and
    /// scheduler commands, so a caller can READ what will run before it runs.
    /// Rendered from the saved profile — no remote command, no clock, and no
    /// secret value (the token is the `$(cat …)` indirection the env file
    /// carries).
    public var preview: ClusterSitePreview?
    public var authoringGuide: ClusterProfileCoauthoring.Guide?
    public var profileAuthoring: ClusterProfileCoauthoring.Review?
    /// `cluster import`'s report.
    public var importSummary: ImportSummary?
    public var error: Failure?

    // MARK: Construction

    public init(
        verb: String,
        state: ClusterLifecycleState,
        message: String,
        changed: Bool = false,
        observedAt: Date = Date()
    ) {
        self.schemaVersion = ClusterLifecycleResult.schemaVersion
        self.verb = verb
        self.state = state.rawValue
        self.message = message
        self.changed = changed
        self.observedAt = observedAt
    }

    /// The exit code a shell caller sees (plan §6.5). Parsed back from the
    /// state so the envelope and the process agree by construction.
    public var exitCode: Int32 {
        ClusterLifecycleState(rawValue: state)?.exitCode ?? 70
    }

    // MARK: Lifecycle projection

    /// Copy every lifecycle field out of a `ClusterLifecycleResult`.
    public static func lifecycle(
        verb: ClusterCLIVerb, result: ClusterLifecycleResult
    ) -> ClusterCLIEnvelope {
        var envelope = ClusterCLIEnvelope(
            verb: verb.displayName, state: result.state, message: result.message,
            changed: result.changed, observedAt: result.observedAt)
        envelope.operationID = result.operationID
        envelope.siteID = result.siteID
        envelope.siteName = result.siteName
        envelope.target = result.target.cliName
        envelope.step = result.step?.rawValue
        envelope.retryAfterSeconds = result.retryAfterSeconds
        envelope.nextAction = result.nextAction.map {
            NextAction(
                verb: $0.verb, requiresHuman: $0.requiresHuman,
                missingPermissionFlags: $0.missingPermissionFlags, detail: $0.detail)
        }
        envelope.endpoint = result.endpoint
        envelope.tokenAvailable = result.tokenAvailable
        envelope.tokenSource = result.tokenSource
        envelope.serverBuild = result.serverBuild
        envelope.schedulerJobID = result.schedulerJobID
        envelope.schedulerState = result.schedulerState
        envelope.schedulerReason = result.schedulerReason
        envelope.attach(observed: result.observed)
        envelope.attach(plan: result.plan)
        // A step that ran and failed: its own code, its own sentence, and a
        // repair, as every other refusal of this command line carries them.
        envelope.error = result.failure.map {
            Failure(code: $0.code, reason: $0.reason, repairAction: $0.repairAction)
        }
        return envelope
    }

    public mutating func attach(observed: ClusterObservedState) {
        siteID = siteID ?? observed.siteID
        siteName = siteName ?? observed.siteName
        layers = observed.layerSummaries.map { Layer(layer: $0.layer, state: $0.state) }
        let findings = observed.advisories
        if !findings.isEmpty { advisories = (advisories ?? []) + findings }
        // The controller findings are among those sentences; their parts go
        // beside them as fields.
        controllersNotSeenServingInARow = observed.controllersNotSeenServingInARow
        controllerRunSeconds = observed.controllerRunTime?.seconds
        attachDetails(controllerAdvisories: observed.controllerAdvisories)
        // Wherever the `profileValidation` layer is reported, what it found
        // is named beside it.
        attach(validation: observed.profileValidation, siteID: observed.siteID)
        // The comparison behind the `environmentFile` layer, as data: the
        // layer's one line names counts, and an agent needs the variables.
        if observed.environmentFile.state != .notApplicable {
            environmentFile = observed.environmentFile
        }
        // Its sentence is among `observed.advisories` above; its parts go
        // beside it as fields, as a validation finding's do.
        attachDetail(
            environmentFile: observed.environmentFile, code: .environmentFileDrift,
            siteID: observed.siteID)
    }

    /// The layer name an environment-file finding is reported under.
    static let environmentFileLayer = "environmentFile"

    /// Raise an environment-file advisory (public issue #18): the sentence in
    /// `advisories`, which the text output prints, and the same finding as
    /// fields in `advisoryDetails`, with the advisory's code to match on.
    /// Nothing is added unless the file differs.
    public mutating func attach(
        environmentFileAdvisory code: ClusterEnvironmentFileAdvisory,
        for file: ClusterEnvironmentFileReport, siteID: String
    ) {
        guard let sentence = file.advisory(code: code, siteID: siteID) else { return }
        advisories = (advisories ?? []) + [sentence]
        attachDetail(environmentFile: file, code: code, siteID: siteID)
    }

    /// The fields of an environment-file advisory, for a caller that has
    /// already put its sentence in `advisories`.
    mutating func attachDetail(
        environmentFile file: ClusterEnvironmentFileReport,
        code: ClusterEnvironmentFileAdvisory, siteID: String
    ) {
        guard let parts = file.advisoryParts(code: code, siteID: siteID) else { return }
        advisoryDetails =
            (advisoryDetails ?? [])
            + [
                Advisory(
                    layer: Self.environmentFileLayer, code: code.rawValue,
                    severity: ClusterProfileValidationFinding.Severity.warning.rawValue,
                    message: parts.message, repairAction: parts.repairAction,
                    path: file.path)
            ]
    }

    /// The layer name a finding about the site's controller jobs is
    /// reported under.
    static let controllerLayer = "controller"

    /// The fields of the controller findings, for a caller that has already
    /// put their sentences in `advisories`.
    mutating func attachDetails(controllerAdvisories findings: [ClusterControllerAdvisory]) {
        guard !findings.isEmpty else { return }
        advisoryDetails =
            (advisoryDetails ?? [])
            + findings.map {
                Advisory(
                    layer: Self.controllerLayer, code: $0.code,
                    severity: ClusterProfileValidationFinding.Severity.warning.rawValue,
                    message: $0.message, repairAction: $0.repairAction)
            }
    }

    /// Raise the controller findings: the sentences in `advisories`, which
    /// the text output prints, and the same findings as fields.
    mutating func attach(controllerAdvisories findings: [ClusterControllerAdvisory]) {
        guard !findings.isEmpty else { return }
        advisories = (advisories ?? []) + findings.map(\.sentence)
        attachDetails(controllerAdvisories: findings)
    }

    /// The layer name a finding about what answers at the endpoint is
    /// reported under.
    static let serverHTTPLayer = "serverHTTP"

    /// The code of the advisory for a forward that is up, behind which what
    /// answers is not this site's server. It is the word the `serverHTTP`
    /// layer reads for the same answer.
    static let identityMismatchAdvisoryCode = "identityMismatch"

    /// Raise the advisory for a forward that is up and was left as it is,
    /// because what answers behind it is not this site's server. A verb that
    /// reports the forward alone (`cluster tunnel open`) answers `ready`:
    /// the forward is up. Without this the only word of what answers behind
    /// it was in the message. The advisory is the sentence in `advisories`,
    /// which the text output prints, and the same finding as fields in
    /// `advisoryDetails`: the layer, the code, what answered, and the
    /// repair, which is the verb that says what answered and where to look.
    mutating func attach(
        notThisSitesServer answered: String, behindTheForwardOn port: Int?, siteID: String
    ) {
        let message = "what answers through the forward"
            + (port.map { " on 127.0.0.1:\($0)" } ?? "")
            + " is not this site's server (\(answered))"
        let repair = "Run `steerlab-cli cluster connect --site \(siteID)`, which says what "
            + "answered and where to look."
        advisories =
            (advisories ?? []) + ["\(Self.identityMismatchAdvisoryCode): \(message). \(repair)"]
        advisoryDetails =
            (advisoryDetails ?? [])
            + [
                Advisory(
                    layer: Self.serverHTTPLayer, code: Self.identityMismatchAdvisoryCode,
                    severity: ClusterProfileValidationFinding.Severity.warning.rawValue,
                    message: message, repairAction: repair)
            ]
    }

    /// Attach `bootstrap.sh`'s own step ledger, in the script's order.
    public mutating func attach(bootstrapReport report: BootstrapReport?) {
        guard let report, !report.steps.isEmpty else { return }
        bootstrapSteps = report.orderedSteps.map {
            BootstrapStep(step: $0.name, state: $0.status)
        }
    }

    public mutating func attach(plan lifecyclePlan: ClusterLifecyclePlan) {
        plan = lifecyclePlan.transitions.map { transition in
            PlanStep(
                step: transition.step.rawValue,
                reason: transition.reason,
                gating: transition.gating.labels,
                satisfied: transition.isSatisfied,
                requiredPermissionFlags: transition.gating.requiredPermission?.flags ?? [])
        }
        blockers = lifecyclePlan.blockers.isEmpty ? nil : lifecyclePlan.blockers
        target = target ?? lifecyclePlan.target.cliName
    }

    // MARK: Failure projection

    public static func failure(
        verb: String, code: String, reason: String, repairAction: String,
        state: ClusterLifecycleState = .failed, siteID: String? = nil
    ) -> ClusterCLIEnvelope {
        var envelope = ClusterCLIEnvelope(
            verb: verb, state: state, message: reason)
        envelope.siteID = siteID
        envelope.error = Failure(
            code: code, reason: reason, repairAction: repairAction)
        return envelope
    }

    // MARK: Encoding

    /// The one JSON document, newline-terminated. Sorted keys so a golden
    /// comparison is stable; ISO-8601 dates so a caller never parses a float.
    public func jsonText() throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(self)
        return (String(data: data, encoding: .utf8) ?? "{}") + "\n"
    }
}

// MARK: - Human rendering

/// The non-JSON view of the same envelope. Plain text, no ANSI: the CLI is read
/// by people in terminals that may not be terminals at all.
public enum ClusterCLIRenderer {

    /// The line for the scheduler job an answer names: the job, the state
    /// the answer carries for it, and the queue's reason word in brackets.
    /// Where the answer carries no state the line names the job alone. It
    /// read "state unknown" there, which was said of a job the queue had
    /// answered about (one it no longer shows), and of a job that had just
    /// been submitted and that nothing had asked the queue about.
    static func schedulerJobLine(jobID: String, state: String?, reason: String?) -> String {
        var line = "  scheduler job \(jobID)"
        if let state {
            line += " \(state)"
            if let reason { line += " (\(reason))" }
        }
        return line
    }

    public static func humanText(_ envelope: ClusterCLIEnvelope) -> String {
        // The bootstrap dry run comes FIRST and verbatim, the way the command
        // printed it: its preamble points at "the plan hash below" and the
        // summary's next step at "the plan above", and both must hold.
        var lines: [String] = envelope.planTranscript ?? []
        let site = [envelope.siteName, envelope.siteID.map { "(\($0))" }]
            .compactMap { $0 }.joined(separator: " ")
        var header = "[\(envelope.state)] \(envelope.verb)"
        if !site.isEmpty { header += " — \(site)" }
        lines.append(header)
        lines.append("  \(envelope.message)")

        if let sites = envelope.sites {
            if sites.isEmpty {
                lines.append("  no saved cluster sites")
            }
            for entry in sites {
                lines.append(
                    "  \(entry.id)\t\(entry.name)\t\(entry.transport)"
                        + "\t\(entry.topology)/\(entry.scheduler)")
                let endpoint = entry.lastEndpoint ?? "not connected"
                lines.append(
                    "    endpoint: \(endpoint)"
                        + "  token: \(entry.tokenAvailable ? "in keychain" : "absent")"
                        + (entry.lastServerBuild.map { "  build: \($0)" } ?? ""))
            }
        }
        // The preview's panes are printed VERBATIM and unindented: an admin
        // copies the env file out of the terminal, and a leading two spaces
        // would corrupt every line of it.
        if let preview = envelope.preview { lines += preview.humanLines }
        if let guide = envelope.authoringGuide {
            lines += [guide.authorPrompt, "Independent reviewer:", guide.reviewerPrompt]
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            if let data = try? encoder.encode(guide.draftExample) {
                lines += ["Companion format (incomplete example):", String(decoding: data, as: UTF8.self)]
            }
        }
        if let review = envelope.profileAuthoring {
            lines.append("  reviewed draft SHA-256: " + review.draftSHA256)
            lines += review.blockers.map { "  blocked: " + $0 }
            lines += review.questions.map { "  question (" + $0.path + "): " + $0.question }
        }
        if let layers = envelope.layers {
            lines.append("  layers:")
            for layer in layers { lines.append("    \(layer.layer): \(layer.state)") }
        }
        if let plan = envelope.plan, !plan.isEmpty {
            lines.append("  plan → \(envelope.target ?? "?"):")
            for step in plan {
                let mark = step.satisfied ? "✓" : "•"
                var line = "    \(mark) \(step.step): \(step.reason)"
                if !step.gating.isEmpty {
                    line += "  [\(step.gating.joined(separator: ","))]"
                }
                lines.append(line)
            }
        }
        // `bootstrap plan` already printed both of these above, in the dry run
        // it shows verbatim (the difference under its preamble, the steps as
        // the script's own lines); every other verb prints them here, so the
        // text says what the JSON says.
        if envelope.planTranscript == nil {
            if let steps = envelope.bootstrapSteps, !steps.isEmpty {
                lines.append("  bootstrap steps:")
                for step in steps { lines.append("    \(step.step): \(step.state)") }
            }
            if let file = envelope.environmentFile {
                // What was done to the file, and where the old one is, in
                // EVERY state — a run that replaced the file and then failed
                // a later step says so here too, not only in the JSON.
                if let disposition = file.disposition {
                    var line = "  environment file \(file.path): \(disposition.rawValue)"
                    if let previous = file.previousFile {
                        line += " — the old file is kept as \(previous)"
                    }
                    lines.append(line)
                }
                if let linkTarget = file.linkTarget {
                    lines.append(
                        "  environment file \(file.path) is a symbolic link to \(linkTarget)")
                }
                if file.state == .differs {
                    lines.append(
                        "  environment file \(file.path) differs from the profile's render:")
                    lines += file.differenceLines.map { "  " + $0 }
                }
            }
        }
        for blocker in envelope.blockers ?? [] {
            lines.append("  BLOCKER: \(blocker)")
        }
        for advisory in envelope.advisories ?? [] {
            lines.append("  ADVISORY: \(advisory)")
        }
        if let operations = envelope.operations, !operations.isEmpty {
            lines.append("  recent operations:")
            for operation in operations {
                lines.append(
                    "    \(operation.operationID)  \(operation.state)"
                        + "  → \(operation.target)"
                        + (operation.controllerJobID.map { "  controller \($0)" } ?? ""))
                if let repair = operation.repairAction {
                    lines.append("      repair: \(repair)")
                }
            }
        }
        if let command = envelope.command {
            // Rendered for a HUMAN to run in their own Terminal (§4.1) — the
            // agent may print it and may not enrich it.
            lines.append("  command: \(command.joined(separator: " "))")
        }
        if let planHash = envelope.planHash {
            lines.append("  plan hash: \(planHash)")
        }
        if let logPath = envelope.logPath {
            lines.append("  log: \(logPath)")
        }
        if let errorLogPath = envelope.errorLogPath {
            lines.append("  error log: \(errorLogPath)")
        }
        if let outputPath = envelope.outputPath {
            lines.append("  wrote \(outputPath)")
        }
        if let endpoint = envelope.endpoint {
            var line = "  endpoint: \(endpoint)"
            if let source = envelope.tokenSource { line += "  token: \(source)" }
            if let build = envelope.serverBuild { line += "  build: \(build)" }
            lines.append(line)
        }
        if let jobID = envelope.schedulerJobID {
            lines.append(Self.schedulerJobLine(
                jobID: jobID, state: envelope.schedulerState,
                reason: envelope.schedulerReason))
        }
        if let next = envelope.nextAction {
            var line = "  next: \(next.verb)"
            if !next.missingPermissionFlags.isEmpty {
                line += " \(next.missingPermissionFlags.joined(separator: " "))"
            }
            if next.requiresHuman {
                // The SSH login is the act at the authentication step, and
                // for the verbs that have no step. At any other step the act
                // is another one (saving a token, closing the app's forward),
                // and the detail below says which.
                let isTheLogin = envelope.step.map {
                    $0 == ClusterLifecycleStep.authenticate.rawValue
                } ?? (envelope.state == ClusterLifecycleState.needsHumanAuthentication.rawValue)
                line += isTheLogin ? "  (a human must authenticate)" : "  (a person must act)"
            }
            lines.append(line)
            if let detail = next.detail { lines.append("    \(detail)") }
        }
        if let retry = envelope.retryAfterSeconds {
            lines.append("  retry in \(retry)s — repeat the same command")
        }
        if let error = envelope.error {
            lines.append("  error [\(error.code)]: \(error.reason)")
            lines.append("  repair: \(error.repairAction)")
        }
        return lines.joined(separator: "\n") + "\n"
    }
}

// MARK: - Redaction

/// `diagnose --redact` (plan §6.1): a report that can be pasted into an issue.
///
/// Deliberately conservative — it removes the two things a shared cluster
/// report leaks by accident (the account name and the home-directory path),
/// and nothing else, so the report stays diagnostic.
///
/// Three things are added to that for a site's own report. The paths the
/// client knows are the site's are replaced whole (`sitePaths`). Every value
/// of the environment-file block is one placeholder (`redactedValue`). And
/// the limit is stated: a path that is neither one of those nor under one
/// of the four general roots is not found, and is left as written.
public enum ClusterCLIRedaction {

    /// Replace `user@host` with `<user>@host` and absolute home paths with
    /// `<home>`, in any string.
    public static func redact(_ text: String) -> String {
        var out = redactUsers(in: text)
        out = redactHomePaths(in: out)
        return out
    }

    static func redactUsers(in text: String) -> String {
        var out = ""
        var pendingWord = ""
        for character in text {
            if character.isWhitespace {
                out += collapseUser(pendingWord)
                pendingWord = ""
                out.append(character)
            } else {
                pendingWord.append(character)
            }
        }
        out += collapseUser(pendingWord)
        return out
    }

    private static func collapseUser(_ word: String) -> String {
        guard let atIndex = word.firstIndex(of: "@"), atIndex != word.startIndex else {
            return word
        }
        return "<user>" + word[atIndex...]
    }

    static func redactHomePaths(in text: String) -> String {
        var out = text
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        if !home.isEmpty, home != "/" {
            out = out.replacingOccurrences(of: home, with: "<home>")
        }
        // Remote homes follow the same shape and are just as identifying.
        for root in ["/home/", "/Users/", "/scratch/", "/work/"] {
            out = redactFirstPathComponent(after: root, in: out)
        }
        return out
    }

    /// `/home/someone/x` → `/home/<user>/x`, leaving the rest of the path
    /// intact so the report still says WHERE something is.
    ///
    /// The name ends where a path component can end in a sentence or a
    /// command: at a slash, at white space, or at punctuation that no account
    /// name holds. It used to end only at the first two, so "(`mkdir -p
    /// /scratch/someone`). If the path" lost its backtick, its parenthesis,
    /// and its full stop to the name.
    ///
    /// A component that begins with `$` is a shell variable (`$USER`,
    /// `${USER}`), not an account name. It is left as written:
    /// `/scratch/${USER}/y` used to become `/scratch/<user>}/y`.
    private static func redactFirstPathComponent(
        after root: String, in text: String
    ) -> String {
        var out = ""
        var remainder = Substring(text)
        while let range = remainder.range(of: root) {
            out += remainder[..<range.upperBound]
            let tail = remainder[range.upperBound...]
            if tail.first == "$" {
                remainder = tail
                continue
            }
            var end = tail.firstIndex {
                $0.isWhitespace || nameTerminators.contains($0)
            } ?? tail.endIndex
            // A full stop can be inside a name (`first.last`) and cannot end
            // one, so one that ends the component is the sentence's.
            while end > tail.startIndex, tail[tail.index(before: end)] == "." {
                end = tail.index(before: end)
            }
            if end > tail.startIndex { out += "<user>" }
            remainder = tail[end...]
        }
        out += remainder
        return out
    }

    /// What ends an account name in running text, besides white space.
    private static let nameTerminators: Set<Character> = [
        "/", "`", ")", "(", "\"", "'", ",", ";", ":", "]", "}", "|", "&", "<", ">",
    ]

    // MARK: The environment-file block

    /// What stands in for every value of the `environmentFile` block in a
    /// redacted report: a variable only the site sets, one only the profile
    /// sets, and both sides of one they set differently, masked or not.
    ///
    /// A value that differs from the profile is by construction not one of
    /// the profile's declared paths, so no rule about paths can be relied on
    /// to find an account name in it (`lfs quota -u someone /lustre`), and a
    /// credential that masking did not recognize would be published. The
    /// names, the profile fields, the digests, and the counts stay: they are
    /// what makes the report diagnosable.
    public static let redactedValue = "<redacted>"

    /// What stands in for the bootstrap prefix: the folder whose
    /// `bin/steerlab-server` the validation runs. The validation's own
    /// sentences quote it.
    public static let bootstrapPrefixPlaceholder = "<bootstrap prefix>"

    /// What stands in for the environment file's own path, when it is
    /// written out in full (`--env-file /lustre/lab/someone/x.env`) and no
    /// finding has already named it. The default `~/steerlab-cluster.env`
    /// names nobody and stays.
    public static let environmentFilePathPlaceholder = "<environmentFile.path>"

    /// What stands in for where a linked environment file points.
    public static let linkTargetPlaceholder = "<environmentFile.linkTarget>"

    /// What stands in for the kept copy of a replaced environment file.
    public static let previousFilePlaceholder = "<environmentFile.previousFile>"

    // MARK: The site's own paths

    /// A path on the site that a report names, and what stands in its place.
    ///
    /// The four roots above are where a home folder usually is. A site's
    /// storage is usually somewhere else (`/project/<account>/…`,
    /// `/lustre/<lab>/<account>/…`), and a profile-validation finding quotes
    /// those paths in its message and in its repair (public issue #19). The
    /// client knows which paths they are: the finding carries its own, and
    /// the site's profile declares its storage roots. Each is replaced whole
    /// by a placeholder that says which path it was.
    public struct SitePath: Sendable, Equatable {
        /// The path as it reads after the general rule has run.
        public var key: String
        public var placeholder: String
    }

    /// The site paths to replace, longest first, so that a folder inside a
    /// root is replaced before the root is.
    ///
    /// - Parameters:
    ///   - storageRoots: `constraints.storageRoots` of the site's profile.
    ///     Only a path written out in full can be found in a report; one
    ///     that begins with `$HOME` or `~` reaches the report expanded, where
    ///     the general rule or a finding's own path answers for it.
    ///   - findings: each finding's code and the path it is about.
    ///   - named: other paths on the site that the report quotes, each with
    ///     the placeholder that says what it is: the bootstrap prefix, an
    ///     environment file's link target, and its kept previous file.
    public static func sitePaths(
        storageRoots: [String: String], findings: [(code: String, path: String)],
        named: [(path: String, placeholder: String)] = []
    ) -> [SitePath] {
        var paths: [SitePath] = []
        func add(_ raw: String, placeholder: String) {
            var path = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            while path.count > 1, path.hasSuffix("/") { path.removeLast() }
            guard path.hasPrefix("/"), path != "/" else { return }
            let key = redact(path)
            // A path that the general rule has reduced to a root and a name
            // (`/home/<user>`) is no longer this site's own: left alone, so
            // that another account's path is not given this one's label.
            guard !key.hasSuffix("<user>"), !key.hasSuffix("<home>") else { return }
            guard !paths.contains(where: { $0.key == key }) else { return }
            paths.append(SitePath(key: key, placeholder: placeholder))
        }
        for role in storageRoots.keys.sorted() {
            add(storageRoots[role] ?? "", placeholder: "<storageRoots.\(role)>")
        }
        for finding in findings {
            add(finding.path, placeholder: "<\(finding.code) path>")
        }
        for entry in named {
            add(entry.path, placeholder: entry.placeholder)
        }
        return paths.sorted {
            $0.key.count != $1.key.count ? $0.key.count > $1.key.count : $0.key < $1.key
        }
    }

    /// `redact`, and then each of the site's own paths replaced by its
    /// placeholder.
    ///
    /// The general rule runs first, on the whole string, and the site's
    /// paths are then looked for as they read after it. In that order a
    /// replacement can only take more away: it never removes a `/home/` or a
    /// `/scratch/` that the general rule needed in order to find a name.
    public static func redact(_ text: String, sitePaths: [SitePath]) -> String {
        var out = redact(text)
        for entry in sitePaths {
            out = replaceWholePath(entry.key, with: entry.placeholder, in: out)
        }
        return out
    }

    /// Replace `path` where it stands as a whole path or as the folder a
    /// longer path is inside, and not where it is the beginning of another
    /// name (`/project/lab` in `/project/lab2`) or the end of another path.
    private static func replaceWholePath(
        _ path: String, with placeholder: String, in text: String
    ) -> String {
        guard !path.isEmpty else { return text }
        var out = ""
        var remainder = Substring(text)
        while let range = remainder.range(of: path) {
            let before = range.lowerBound > text.startIndex
                ? text[text.index(before: range.lowerBound)] : nil
            let after = range.upperBound < text.endIndex ? text[range.upperBound] : nil
            let afterNext: Character? = {
                guard range.upperBound < text.endIndex else { return nil }
                let next = text.index(after: range.upperBound)
                return next < text.endIndex ? text[next] : nil
            }()
            let startsAPath = before.map { !isPathCharacter($0) && $0 != ">" } ?? true
            let endsAComponent: Bool
            switch after {
            case nil, "/": endsAComponent = true
            case ".": endsAComponent = afterNext.map { !isNameCharacter($0) } ?? true
            case let character?: endsAComponent = !isNameCharacter(character)
            }
            out += remainder[..<range.lowerBound]
            out += startsAPath && endsAComponent ? placeholder : String(remainder[range])
            remainder = remainder[range.upperBound...]
        }
        out += remainder
        return out
    }

    private static func isNameCharacter(_ character: Character) -> Bool {
        character.isLetter || character.isNumber || character == "_" || character == "-"
    }

    private static func isPathCharacter(_ character: Character) -> Bool {
        isNameCharacter(character) || character == "/" || character == "."
    }
}
