import Foundation

// =============================================================================
// `cluster` verb dispatch (CLUSTER-CLI-LIFECYCLE-PLAN §6) — Phase C.
//
// The orchestration the plan forbids putting in `steerlab-cli/main.swift`
// (§7.1). The binary parses, calls `run`, and serializes what comes back.
//
// Every seam the lifecycle touches — the shell, the endpoint, the forward, the
// Keychain, the Terminal, the clock — is injected, so the entire verb surface
// is exercised in tests with no ssh, no sockets, and no Keychain.
//
// `plan` and `ensure` delegate straight to `ClusterLifecycleCoordinator`: the
// high-level verbs must be the SAME code path the wizard drives, not a second
// implementation. The individual verbs (§6.3) call the same extracted
// operations the coordinator does, for the same reason.
// =============================================================================

/// Streaming for `controller logs --follow`, where the value of the command is
/// lines arriving over time rather than a final exit code.
public protocol ClusterLogStreamer: Sendable {
    func stream(
        _ argv: [String], onLine: @escaping @Sendable (String) -> Void
    ) async -> ClusterShellResult
}

/// Live streamer over the same process runner the rest of the lifecycle uses.
public struct ProvisionLogStreamer: ClusterLogStreamer {
    public init() {}

    public func stream(
        _ argv: [String], onLine: @escaping @Sendable (String) -> Void
    ) async -> ClusterShellResult {
        await ProvisionShellRunner(SystemProvisionRunner(), sink: onLine).run(argv)
    }
}

/// What one `cluster` invocation produced.
public struct ClusterCLIOutcome: Sendable {
    public var envelope: ClusterCLIEnvelope
    public var exitCode: Int32

    public init(envelope: ClusterCLIEnvelope) {
        self.envelope = envelope
        self.exitCode = envelope.exitCode
    }
}

public struct ClusterCLIRunner: Sendable {

    private let repository: ClusterSiteRepository
    private let operationStore: ClusterOperationStore
    private let shell: any ClusterShellRunner
    private let secrets: any ClusterSecretStore
    private let tunnel: any ClusterTunnelControlling
    private let endpointProbe: any ClusterEndpointProbe
    private let authenticationLauncher: any ClusterAuthenticationLauncher
    private let logStreamer: any ClusterLogStreamer
    private let now: @Sendable () -> Date
    /// Cadence and budget for following a submitted bootstrap job. Each probe
    /// is its own short command; tests set the delay to `.zero`.
    private let bootstrapPollDelay: Duration
    private let bootstrapPollLimit: Int
    /// `cluster import`'s engine seam. Nil builds the live ssh/rsync engine
    /// from the resolved site; tests inject a fake so the verb surface is
    /// exercised with no cluster (the same seam style the lifecycle uses).
    private let workspaceImportEngine:
        (@Sendable (ClusterSiteRecord, @escaping @Sendable (String) -> Void) throws
            -> WorkspaceRunImport.Engine)?

    public init(
        repository: ClusterSiteRepository = ClusterSiteRepository(),
        operationStore: ClusterOperationStore = ClusterOperationStore(),
        shell: any ClusterShellRunner = ProvisionShellRunner(),
        secrets: any ClusterSecretStore = KeychainClusterSecretStore(),
        tunnel: any ClusterTunnelControlling = SSHClusterTunnelController(),
        endpointProbe: any ClusterEndpointProbe = HTTPClusterEndpointProbe(),
        authenticationLauncher: any ClusterAuthenticationLauncher =
            TerminalAuthenticationLauncher(),
        logStreamer: any ClusterLogStreamer = ProvisionLogStreamer(),
        now: @escaping @Sendable () -> Date = Date.init,
        bootstrapPollDelay: Duration = .seconds(15),
        bootstrapPollLimit: Int = 480,
        workspaceImportEngine:
            (@Sendable (ClusterSiteRecord, @escaping @Sendable (String) -> Void) throws
                -> WorkspaceRunImport.Engine)? = nil
    ) {
        self.workspaceImportEngine = workspaceImportEngine
        self.repository = repository
        self.operationStore = operationStore
        self.shell = shell
        self.secrets = secrets
        self.tunnel = tunnel
        self.endpointProbe = endpointProbe
        self.authenticationLauncher = authenticationLauncher
        self.logStreamer = logStreamer
        self.now = now
        self.bootstrapPollDelay = bootstrapPollDelay
        self.bootstrapPollLimit = bootstrapPollLimit
    }

    /// How long an opened authentication Terminal counts as "already open", so
    /// repeated `auth open` calls report it instead of spawning windows (§6.2).
    public static let authenticationAttemptWindow: TimeInterval = 120

    // MARK: Entry point

    /// Run one parsed invocation. Never throws: every refusal is an envelope
    /// with a stable code, because a caller must be able to determine the next
    /// action from the machine output alone (§6.5).
    ///
    /// `emit` receives streamed lines (`controller logs --follow`). The caller
    /// decides where they go — stdout in human mode, stderr in JSON mode, so
    /// the one-JSON-document invariant survives.
    public func run(
        _ invocation: ClusterCLIInvocation,
        emit: @escaping @Sendable (String) -> Void = { _ in }
    ) async -> ClusterCLIOutcome {
        // `--help` runs nothing and touches no site: the page is the whole
        // answer, and it is the same generated text in both output modes
        // (WP0 step 11).
        if invocation.help {
            return ClusterCLIOutcome(
                envelope: ClusterCLIEnvelope(
                    verb: invocation.verb.displayName, state: .ready,
                    message: invocation.verb.helpText, observedAt: now()))
        }
        // Absorbing the legacy stores happens at most once per machine and is
        // never silent: what moved, and what was left alone because the
        // canonical registry already held it, goes out on the diagnostic
        // channel before any verb runs (`emit` is stdout in human mode and
        // stderr in JSON mode, so the one-document invariant survives).
        // Offline coauthoring neither consults nor migrates the private registry.
        var migrationNote: String?
        if invocation.verb != .sitesGuide, invocation.verb != .sitesReview, invocation.verb != .sitesAccept,
            let summary = (try? repository.migrateLegacyStoresIfNeeded(now: now()))?
            .summary {
            emit("site registry: \(summary)")
            migrationNote = "site registry: \(summary)"
        }
        var outcome = await answer(invocation, emit: emit)
        // The line above is printed before the verb's own output. With
        // `--json` it went to stderr only, so the one invocation that moved a
        // researcher's sites said nothing about it in its document (the
        // defect of public issue #20, here). In text mode it has been
        // printed already, and is not printed twice.
        if invocation.json, let migrationNote {
            outcome.envelope.advisories = [migrationNote] + (outcome.envelope.advisories ?? [])
        }
        return outcome
    }

    /// Dispatch one invocation and turn every refusal into an envelope.
    private func answer(
        _ invocation: ClusterCLIInvocation,
        emit: @escaping @Sendable (String) -> Void
    ) async -> ClusterCLIOutcome {
        do {
            return ClusterCLIOutcome(envelope: try await dispatch(invocation, emit: emit))
        } catch let error as ClusterLifecycleError {
            var repairAction = Self.repairAction(for: error)
            // Two repairs are a command to run as written, so they name this
            // site rather than `<id>`: `environmentFileChanged`'s, and that
            // of an adoption refused for what answers at the endpoint.
            var namesTheSite = false
            if case .environmentFileChanged = error { namesTheSite = true }
            if case .controllerAdoptionUnverified(_, _, true) = error { namesTheSite = true }
            // The site's id, and not the reference as it was typed: a
            // site can be named by its display name, which may hold a space.
            if namesTheSite,
                let siteID = (try? resolveSite(invocation))?.id ?? invocation.siteReference
            {
                repairAction = repairAction.replacingOccurrences(of: "<id>", with: siteID)
            }
            return ClusterCLIOutcome(
                envelope: .failure(
                    verb: invocation.verb.displayName, code: error.code,
                    reason: error.errorDescription ?? error.code,
                    repairAction: repairAction,
                    siteID: invocation.siteReference))
        } catch let error as ClusterCLIError {
            var envelope = ClusterCLIEnvelope.failure(
                verb: invocation.verb.displayName, code: error.code,
                reason: error.reason, repairAction: error.repairAction,
                state: error.exitCode == 13 ? .degraded : .blocked,
                siteID: invocation.siteReference)
            envelope.message = error.reason
            return ClusterCLIOutcome(envelope: envelope)
        } catch let refusal as ClusterSiteProfile.ExtraExportRefusal {
            // A profile whose `environment.extraExports` cannot be rendered
            // (public issue #18): a document in the wrong shape, refused with
            // its own code and a repair, never an "unexpected failure".
            return ClusterCLIOutcome(
                envelope: .failure(
                    verb: invocation.verb.displayName, code: refusal.code,
                    reason: refusal.reason, repairAction: refusal.repairAction,
                    state: .blocked, siteID: invocation.siteReference))
        } catch {
            return ClusterCLIOutcome(
                envelope: .failure(
                    verb: invocation.verb.displayName, code: "unexpectedFailure",
                    reason: error.localizedDescription,
                    repairAction: "re-run with `cluster status --site <id>` to see "
                        + "which layer failed",
                    siteID: invocation.siteReference))
        }
    }

    static func repairAction(for error: ClusterLifecycleError) -> String {
        switch error {
        case .unknownSite:
            "list the saved sites with `steerlab-cli cluster sites list`"
        case .siteConfigurationInvalid:
            "fix the site profile in the app's cluster settings, or re-import it "
                + "with `cluster sites import`"
        case .operationInProgress(let siteID, _):
            "observe it with `steerlab-cli cluster status --site \(siteID)` rather "
                + "than starting a second one"
        case .bootstrapPlanMismatch, .bootstrapPlanMissing:
            "re-run `cluster bootstrap plan --site <id>` and pass the printed "
                + "--plan-hash"
        case .storeUnwritable:
            "check permissions on the SteerLab home's Sites/cluster-sites "
                + "directory and on ~/Library/Application Support/SteerLab"
        case .siteFileExists:
            "re-run with --force to replace the saved site, or edit the "
                + "profile's name so it imports as a new one"
        case .sshLoginMissing(let host, _):
            "set the profile's transport.ssh.host to 'user@\(host)', or import "
                + "it as-is if this site really authenticates through a `User` "
                + "entry in ~/.ssh/config"
        case .siteFileWouldLeak:
            "remove those keys from the profile JSON — credentials belong in "
                + "the Keychain (`cluster connect` imports the bearer token) "
                + "and connection state is per machine"
        case .controllerAdoptionUnverified(_, _, let atTheEndpoint):
            // The queue shows a job of that id running and the site has
            // its host record, so what was refused is what answers through
            // the forward, and that is the place to look. Neither says that
            // the id is this site's controller's (the queue is asked by id,
            // and the host record is read as that job's while it runs), so
            // the repair ends with the check of the id.
            atTheEndpoint
                ? "The queue shows the job running and the site has its host record. "
                    + "What was refused is what answers through this Mac's forward: "
                    + "`steerlab-cli cluster status --site <id>` shows the `tunnel` and "
                    + "`serverHTTP` layers. Find what answers on the forward's port, and "
                    + "adopt the job again once this site's server answers there, or "
                    + "once the forward is closed. If the job id may not be this site's "
                    + "controller's, confirm it with `squeue` on the cluster first"
                : "confirm the job id with `squeue` on the cluster, or start a fresh "
                    + "controller with `cluster controller start --site <id>`"
        case .sshLoginDropped(let siteID, let host, let expectedUser, _):
            "set the profile's transport.ssh.host to "
                + "'\(expectedUser)@\(host)' and import it again "
                + "(`cluster sites export --site \(siteID) --out site.json`, "
                + "edit, `cluster sites import site.json`). If this site really "
                + "authenticates through a `User` entry in ~/.ssh/config, "
                + "delete the stored site first (app → cluster settings, or "
                + "remove its file from the Sites registry) and import the "
                + "login-less profile as a new one"
        case .environmentFileChanged:
            ClusterLifecycleError.environmentFileChangedRepair
        case .bootstrapJobForAnotherPlan(let siteID, let jobID, let jobPlanHash):
            // True as written: the operation follows a pending job under its
            // own plan's hash before it applies the current-plan gate, so
            // this command is accepted even after the profile has changed.
            "either follow that job to its end, then apply this plan: "
                + "`steerlab-cli cluster bootstrap apply --site \(siteID) --plan-hash "
                + "\(jobPlanHash)` resumes job \(jobID) and reports its result, and "
                + "it is accepted even if the profile has changed since that plan was "
                + "made; or cancel it on the site (`scancel \(jobID)`), run that same "
                + "command once so that its end is recorded here, and then apply this "
                + "plan"
        }
    }

    // MARK: Dispatch

    private func dispatch(
        _ invocation: ClusterCLIInvocation,
        emit: @escaping @Sendable (String) -> Void
    ) async throws -> ClusterCLIEnvelope {
        switch invocation.verb {
        case .sitesList: return try sitesList(invocation)
        case .sitesShow: return try sitesShow(invocation)
        case .sitesExport: return try sitesExport(invocation)
        case .sitesImport: return try sitesImport(invocation)
        case .sitesAccept:
            do {
                guard let path = invocation.positional, let expected = invocation.draftSHA256 else {
                    throw ClusterCLIError.missingArgument(verb: invocation.verb, what: "a companion path and --draft-sha256")
                }
                let data = try Data(contentsOf: URL(filePath: path))
                let accepted = try await ClusterProfileAcceptance.accept(data: data,
                    expectedSHA256: expected, repository: repository, now: now())
                var envelope = ClusterCLIEnvelope(verb: invocation.verb.displayName, state: .ready,
                    message: "Imported reviewed profile and retained citations. Continue with cluster preview, then the existing authentication, bootstrap and connection workflow.", changed: true, observedAt: now())
                envelope.siteID = accepted.site.id
                envelope.siteName = accepted.site.displayName
                envelope.outputPath = accepted.evidencePath
                envelope.sites = [summary(of: accepted.site)]
                envelope.advisories = accepted.advisories
                return envelope
            } catch let error as ClusterProfileAcceptance.Refusal {
                return .failure(verb: invocation.verb.displayName, code: error.code,
                    reason: error.reason, repairAction: error.repairAction, state: .blocked)
            }
        case .sitesGuide:
            var envelope = ClusterCLIEnvelope(verb: invocation.verb.displayName, state: .ready,
                message: "Use the prompts and companion format to coauthor a profile from documentation.", observedAt: now())
            envelope.authoringGuide = try ClusterProfileCoauthoring.guide()
            return envelope
        case .sitesReview:
            guard let path = invocation.positional else {
                throw ClusterCLIError.missingArgument(verb: invocation.verb, what: "a companion draft JSON path")
            }
            let review: ClusterProfileCoauthoring.Review
            do {
                review = try await ClusterProfileCoauthoring.review(data: Data(contentsOf: URL(filePath: path)))
            } catch {
                return .failure(verb: invocation.verb.displayName, code: "invalidProfileDraft",
                    reason: "Could not read the companion/profile: \(error.localizedDescription)",
                    repairAction: "Use `steerlab-cli cluster sites guide --json`; correct the companion schema and supported profile vocabulary, then review again.",
                    state: .blocked)
            }
            var envelope = ClusterCLIEnvelope(verb: invocation.verb.displayName,
                state: review.readyForImport ? .ready : .blocked,
                message: review.readyForImport
                    ? "Profile declarations are consistent; review the cited facts and rendered plan before importing."
                    : "Resolve the profile's blockers and questions before importing.", observedAt: now())
            if !review.readyForImport {
                envelope.error = .init(code: "profileQuestions", reason: envelope.message,
                    repairAction: "Resolve profileAuthoring.blockers/questions using cited documentation or researcher answers; run cluster sites review again before importing.")
            }
            envelope.advisories = review.advisories
            envelope.profileAuthoring = review
            envelope.preview = review.preview
            return envelope
        case .preview: return try previewVerb(invocation)
        case .status, .diagnose: return try await statusOrDiagnose(invocation)
        case .authCommand: return try authCommand(invocation)
        case .authOpen: return try await authOpen(invocation)
        case .authStatus: return try await authStatus(invocation)
        case .authClose: return try await authClose(invocation)
        case .push: return try await push(invocation)
        case .bootstrapPlan: return try await bootstrapPlan(invocation)
        case .bootstrapApply: return try await bootstrapApply(invocation)
        case .bootstrapStatus: return try await bootstrapStatus(invocation)
        case .validate: return try await validate(invocation)
        case .controllerStart: return try await controllerStart(invocation)
        case .controllerStatus: return try await controllerStatus(invocation)
        case .controllerLogs: return try await controllerLogs(invocation, emit: emit)
        case .controllerStop: return try await controllerStop(invocation)
        case .controllerAdopt: return try await controllerAdopt(invocation)
        case .tunnelOpen: return try await tunnelOpen(invocation)
        case .tunnelStatus: return try await tunnelStatus(invocation)
        case .tunnelClose: return try await tunnelClose(invocation)
        case .connect: return try await connect(invocation)
        case .disconnect: return try await disconnect(invocation)
        case .importRuns: return try await importRuns(invocation, emit: emit)
        case .plan: return try await planVerb(invocation)
        case .ensure: return try await ensureVerb(invocation)
        }
    }

    // MARK: Site resolution and wiring

    private func resolveSite(_ invocation: ClusterCLIInvocation) throws -> ClusterSiteRecord {
        let reference = invocation.siteReference ?? ""
        guard let site = try repository.resolve(reference: reference) else {
            throw ClusterLifecycleError.unknownSite(reference)
        }
        return site
    }

    private func configuration(
        _ invocation: ClusterCLIInvocation, site: ClusterSiteRecord
    ) -> ClusterProvisioningConfiguration {
        invocation.overrides.resolved(for: site.profile)
    }

    private var operations: ClusterProvisioningOperations {
        ClusterProvisioningOperations(
            shell: shell, secrets: secrets,
            bootstrapPollDelay: bootstrapPollDelay,
            bootstrapPollLimit: bootstrapPollLimit)
    }

    private func inspector() -> ClusterLifecycleInspector {
        ClusterLifecycleInspector(
            operations: operations, tunnel: tunnel, endpoint: endpointProbe,
            secrets: secrets, now: now)
    }

    private func coordinator(
        _ invocation: ClusterCLIInvocation, site: ClusterSiteRecord
    ) -> ClusterLifecycleCoordinator {
        ClusterLifecycleCoordinator(
            repository: repository, operationStore: operationStore,
            operations: operations, inspector: inspector(), tunnel: tunnel,
            endpointProbe: endpointProbe,
            authenticationLauncher: authenticationLauncher, secrets: secrets,
            configuration: configuration(invocation, site: site), now: now)
    }

    /// One read-only observation pass. `status`/`diagnose` build it here rather
    /// than through the coordinator so they can fold in the profile-validate
    /// probe (which the coordinator deliberately does NOT re-run per
    /// inspection) when `--refresh` asks for it.
    private func observe(
        _ invocation: ClusterCLIInvocation, site: ClusterSiteRecord,
        recordedValidation: ClusterProfileValidationObservation = .notRun
    ) async -> ClusterObservedState {
        let duplicates = (try? repository.duplicateCount(
            forIdentity: site.canonicalIdentity)) ?? 1
        return await inspector().observe(
            site: site,
            configuration: configuration(invocation, site: site),
            recordedController: operationStore.lastController(forSite: site.id),
            recordedControllers: operationStore.controllers(
                forSite: site.id, limit: ClusterLifecycleCoordinator.controllersCounted),
            recordedValidation: recordedValidation,
            recordedBootstrapPlanHash: operationStore.lastBootstrapPlanHash(
                forSite: site.id),
            recordedDeployIntent: repository.deployIntent(forSite: site.id),
            registrationDuplicates: duplicates)
    }

    /// Persist one non-lifecycle operation's durable facts. Individual verbs
    /// checkpoint through here so a submitted job id, a reviewed plan hash, or
    /// an authentication attempt survives this process exiting (§7.4).
    @discardableResult
    private func record(
        site: ClusterSiteRecord, target: ClusterLifecycleTarget,
        step: ClusterLifecycleStep, status: ClusterOperationStepRecord.Status,
        message: String, state: ClusterLifecycleState,
        controllerJobID: String? = nil, controllerServingJobID: String? = nil,
        controllerStoppedJobID: String? = nil, controllerEndedJobID: String? = nil,
        controllerEndedState: String? = nil, bootstrapJobID: String? = nil,
        bootstrapStatusFile: String? = nil,
        bootstrapPlanHash: String? = nil,
        bootstrapReplacesEnvironmentFile: Bool? = nil,
        bootstrapExpectedInstalledEnvironment: String? = nil,
        localPort: Int? = nil,
        transcript: [String] = [],
        environmentFile: ClusterEnvironmentFileReport? = nil
    ) -> ClusterOperationRecord {
        var record = ClusterOperationRecord(
            operationID: ClusterOperationStore.newOperationID(now: now()),
            siteID: site.id, siteProfileHash: site.profileHash, target: target,
            state: state, startedAt: now(), updatedAt: now())
        record.note(step: step, status: status, message: message, now: now())
        record.controllerJobID = controllerJobID
        record.controllerServingJobID = controllerServingJobID
        record.controllerStoppedJobID = controllerStoppedJobID
        record.controllerEndedJobID = controllerEndedJobID
        record.controllerEndedState = controllerEndedState
        record.bootstrapJobID = bootstrapJobID
        record.bootstrapStatusFile = bootstrapStatusFile
        record.bootstrapPlanHash = bootstrapPlanHash
        record.bootstrapReplacesEnvironmentFile = bootstrapReplacesEnvironmentFile
        record.bootstrapExpectedInstalledEnvironment = bootstrapExpectedInstalledEnvironment
        record.localPort = localPort
        // What is written to disk carries a difference by variable name and
        // profile field only: no value of the site's installed environment
        // file is kept on this Mac. The person who asked saw the values.
        record.transcript = ClusterEnvironmentFileReport.recordable(
            transcript, environmentFile: environmentFile)
        try? operationStore.save(record)
        return record
    }

    private func envelope(
        _ invocation: ClusterCLIInvocation, site: ClusterSiteRecord,
        state: ClusterLifecycleState, message: String, changed: Bool = false
    ) -> ClusterCLIEnvelope {
        var envelope = ClusterCLIEnvelope(
            verb: invocation.verb.displayName, state: state, message: message,
            changed: changed, observedAt: now())
        envelope.siteID = site.id
        envelope.siteName = site.displayName
        return envelope
    }

    // MARK: sites

    private func sitesList(_ invocation: ClusterCLIInvocation) throws -> ClusterCLIEnvelope {
        let sites = try repository.sites()
        // A file the registry could not read is a site that would otherwise
        // have vanished in silence. Leniency, then the report.
        let unreadable = repository.unreadableFiles()
        var envelope = ClusterCLIEnvelope(
            verb: invocation.verb.displayName, state: unreadable.isEmpty ? .ready : .degraded,
            message: "\(sites.count) saved cluster site(s) in "
                + repository.directoryURL.path
                + (unreadable.isEmpty
                    ? ""
                    : " — \(unreadable.count) unreadable file(s): "
                        + unreadable.joined(separator: "; ")),
            observedAt: now())
        envelope.sites = sites.map(summary(of:))
        return envelope
    }

    private func sitesShow(_ invocation: ClusterCLIInvocation) throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        var envelope = self.envelope(
            invocation, site: site, state: .ready,
            message: "\(site.displayName) — \(transportSummary(site.profile))")
        envelope.sites = [summary(of: site)]
        envelope.endpoint = site.lastEndpoint
        envelope.serverBuild = site.lastServerBuild
        // Presence only — `sites show` is read-only and must never raise a
        // keychain prompt an unattended agent would wait at forever.
        envelope.tokenAvailable = secrets.hasToken(forKey: site.tokenKey)
        return envelope
    }

    private func sitesExport(_ invocation: ClusterCLIInvocation) throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        guard let outPath = invocation.outPath else {
            throw ClusterCLIError.missingArgument(
                verb: invocation.verb, what: "--out <file>")
        }
        // The PROFILE only (§6.1): no credentials, and no ephemeral tunnel
        // detail — `lastEndpoint`, the local forward port, and the token key
        // are runtime facts about THIS Mac, never part of the shareable
        // document. The same sanitizer guards the canonical registry files, so
        // an export and a Sites file can never disagree about what is shareable.
        let data = try ClusterSiteSanitizer.encodedExport(for: site)
        let url = URL(filePath: outPath)
        try data.write(to: url, options: .atomic)
        var envelope = self.envelope(
            invocation, site: site, state: .ready,
            message: "exported \(site.displayName)'s profile "
                + "(no credentials, no tunnel detail)",
            changed: true)
        envelope.outputPath = url.path
        return envelope
    }

    private func sitesImport(_ invocation: ClusterCLIInvocation) throws -> ClusterCLIEnvelope {
        guard let path = invocation.positional else {
            throw ClusterCLIError.missingArgument(
                verb: invocation.verb, what: "a profile JSON path")
        }
        let data = try Data(contentsOf: URL(filePath: path))
        // ONE import entry point for every client (the app's menu, the wizard,
        // and here), so the validations below cannot be true of one and not
        // another. `importProfile` refuses to clobber a site the canonical
        // registry already holds unless `--force`: the registry is a git
        // repository the researcher syncs, and a replaced profile is a
        // conflict discovered at connect time.
        //
        // Its `upsert` dedupes by canonical remote identity, so a forced
        // re-import refreshes the site instead of forking the registry — and
        // that same canonical identity ignores the ssh `user@` half, which is
        // how a login-less profile once replaced a login-carrying one in
        // silence (open-issues §17). The write refuses when a KNOWN login
        // would be dropped; a site with no login anywhere is legal and warns
        // here, in the message, so it is visible in both output modes.
        var loginWarnings: [String] = []
        let record = try repository.importProfile(
            from: data, force: invocation.force, now: now(),
            warn: { loginWarnings.append($0) })
        var envelope = ClusterCLIEnvelope(
            verb: invocation.verb.displayName, state: .ready,
            message: "imported '\(record.displayName)' as site \(record.id) in "
                + repository.directoryURL.path
                + loginWarnings.map { " — WARNING: \($0)" }.joined(),
            changed: true, observedAt: now())
        envelope.outputPath = repository.fileURL(forSite: record.id).path
        envelope.siteID = record.id
        envelope.siteName = record.displayName
        envelope.sites = [summary(of: record)]
        return envelope
    }

    // MARK: preview (WP5 §3.3)

    /// Render the saved profile and return it. Deliberately offline: no shell,
    /// no scheduler, no probe — the whole point is that an admin can read the
    /// generated environment and scheduler commands BEFORE anything runs, and a
    /// preview that needed a live cluster could not be read first.
    private func previewVerb(
        _ invocation: ClusterCLIInvocation
    ) throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let preview = ClusterSitePreview(
            site.profile,
            jobClasses: invocation.jobClass.map { [$0] }
                ?? ClusterEnvironmentRenderer.JobClass.allCases)
        var envelope = self.envelope(
            invocation, site: site, state: .ready,
            message: "\(site.displayName) — \(preview.summaryLine)")
        envelope.preview = preview
        return envelope
    }

    /// The listing payload. `tokenAvailable` is a PRESENCE claim and is
    /// answered without reading the secret (`ClusterTokenStore.presence`), so
    /// `sites list` / `sites show` / `sites import` stay promptless by
    /// construction for a freshly installed binary whose identity no keychain
    /// ACL names yet.
    private func summary(of site: ClusterSiteRecord) -> ClusterCLIEnvelope.Site {
        ClusterCLIEnvelope.Site(
            id: site.id,
            name: site.displayName,
            transport: transportSummary(site.profile),
            topology: site.profile.topology.rawValue,
            scheduler: schedulerSummary(site.profile),
            lastEndpoint: site.lastEndpoint,
            lastServerBuild: site.lastServerBuild,
            tokenAvailable: secrets.hasToken(forKey: site.tokenKey))
    }

    private func transportSummary(_ profile: ClusterSiteProfile) -> String {
        profile.registryIdentity ?? profile.directURLString ?? "unconfigured"
    }

    private func schedulerSummary(_ profile: ClusterSiteProfile) -> String {
        if case .slurm = profile.scheduler { return "slurm" }
        return "none"
    }

    // MARK: status / diagnose

    private func statusOrDiagnose(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        // `--refresh` (and `diagnose` always) folds in the read-only remote
        // profile-validate probe, which inspection otherwise remembers rather
        // than re-running on every status call.
        var validation: ClusterProfileValidationObservation = .notRun
        // The folder whose `bin/steerlab-server` the validation runs. Its
        // sentences quote it, so a redacted report replaces it whole.
        var prefix: String?
        if invocation.refresh || invocation.verb == .diagnose {
            let configuration = configuration(invocation, site: site)
            let bootstrap = await operations.observeBootstrap(
                site: site.profile, configuration: configuration,
                envFile: ClusterLifecycleInspector.envFile(for: configuration))
            if case .valid(_, let value) = bootstrap { prefix = value }
            validation = await operations.validate(
                site: site.profile,
                envFile: ClusterLifecycleInspector.envFile(for: configuration),
                prefix: prefix, siteID: site.id
            ).observation
        }
        let observed = await observe(
            invocation, site: site, recordedValidation: validation)
        // Read-only report: the plan is computed with every mutation permitted,
        // so `status` says what is actually true rather than "you have not
        // passed --allow-push". Approval is `ensure`'s business, not a fact
        // about the site.
        let permissions: ClusterLifecyclePermissions = .allMutations
        let plan = ClusterLifecyclePlanner.plan(
            site: site.profile, observed: observed, target: invocation.target,
            permissions: permissions)
        // A step `cluster ensure` withholds is the answer where `ensure`
        // would give it: the step is the plan's next one, or stands behind a
        // validation that was not run here (a plain `status` runs none, and
        // `ensure` runs it on its way). Where another step comes first (a
        // validation that failed, a push, a bootstrap), the answer is that
        // step's, as `ensure`'s is, and the message names the withheld step
        // behind it.
        let withheld = plan.withheld(validation: observed.profileValidation)
        let state = withheld == nil ? plan.state(permissions: permissions) : .failed
        var message = state == .ready
            ? "\(site.displayName) is \(invocation.target.cliName)"
            : ((withheld ?? plan.next)?.reason ?? "work remains")
        if let withheld, plan.next?.step != withheld.step {
            message += ClusterLifecycleCoordinator.afterAValidationThatHasNotBeenRun
        } else if let behind = plan.withheldBehindOtherSteps(
            validation: observed.profileValidation)
        {
            message += ClusterLifecycleCoordinator.behindThatStep(behind)
        }
        var envelope = self.envelope(
            invocation, site: site, state: state, message: message)
        envelope.attach(observed: observed)
        envelope.attach(plan: plan)
        envelope.step = (withheld ?? plan.next)?.step.rawValue
        envelope.endpoint = ClusterLifecycleInspector.baseURL(
            for: site, tunnel: observed.tunnel)?.absoluteString
        envelope.tokenAvailable = observed.bearerToken.isAvailable
        envelope.tokenSource = observed.bearerToken.isAvailable ? "keychain" : nil
        envelope.serverBuild = observed.serverHTTP.serverBuild
        envelope.schedulerJobID = observed.controller.jobID
        envelope.schedulerState = observed.controller.schedulerState
        envelope.schedulerReason = observed.controllerQueueReason
        if withheld != nil {
            // The message says that `ensure` submits nothing to replace the
            // job. The next thing is the read that comes before a person
            // starts the next controller.
            envelope.nextAction = Self.readWhatTheControllerWrote
        }

        if invocation.verb == .diagnose {
            envelope.command = authenticationArgv(site.profile)
            if let jobID = observed.controller.jobID {
                envelope.logPath = ClusterProvisioner.controllerLogHint(
                    jobID: jobID, site: site.profile)
                // The file a job that died at startup wrote its cause to.
                envelope.errorLogPath = ClusterProvisioner.controllerErrorLogHint(
                    jobID: jobID, site: site.profile)
            }
            envelope.operations = operationStore.records(forSite: site.id)
                .prefix(5)
                .map { record in
                    ClusterCLIEnvelope.Operation(
                        operationID: record.operationID, state: record.state.rawValue,
                        target: record.target.cliName, startedAt: record.startedAt,
                        updatedAt: record.updatedAt,
                        authorizedMutations: record.authorizedMutations,
                        controllerJobID: record.controllerJobID,
                        bootstrapJobID: record.bootstrapJobID,
                        failureCode: record.failureCode,
                        repairAction: record.repairAction)
                }
            if invocation.redact {
                envelope = envelope.redacted(
                    storageRoots: site.profile.constraints.storageRoots,
                    bootstrapPrefix: prefix)
            }
        }
        return envelope
    }

    // MARK: auth (§4.1 — the CLI opens a window and nothing else)

    /// The authentication one-liner as an argv array (§6.5). The composition in
    /// `ClusterTunnel.authenticationCommand` joins space-free words, so the
    /// split is exact rather than a shell-parsing guess.
    private func authenticationArgv(_ profile: ClusterSiteProfile) -> [String]? {
        authenticationLauncher.authenticationCommand(for: profile)?
            .split(separator: " ").map(String.init)
    }

    private func authCommand(_ invocation: ClusterCLIInvocation) throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        guard let argv = authenticationArgv(site.profile) else {
            return envelope(
                invocation, site: site, state: .ready,
                message: "this site needs no SSH authentication (direct transport)")
        }
        var envelope = self.envelope(
            invocation, site: site, state: .ready,
            message: "run this in YOUR OWN Terminal to authenticate to "
                + "\(site.displayName); SteerLab never sees the password or the "
                + "multi-factor response")
        envelope.command = argv
        return envelope
    }

    private func authStatus(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let master = await operations.checkControlMaster(site: site.profile)
        switch master {
        case .alive:
            return envelope(
                invocation, site: site, state: .ready,
                message: "the SSH ControlMaster is alive")
        case .notApplicable:
            return envelope(
                invocation, site: site, state: .ready,
                message: "direct transport — nothing to authenticate")
        case .absent, .unresponsive:
            var envelope = self.envelope(
                invocation, site: site, state: .needsHumanAuthentication,
                message: master == .unresponsive
                    ? "the ControlMaster socket exists but did not answer — "
                        + "authenticate again"
                    : "no SSH ControlMaster — a human must authenticate")
            envelope.command = authenticationArgv(site.profile)
            envelope.retryAfterSeconds = 5
            envelope.nextAction = .init(
                verb: ClusterCLIVerb.authOpen.displayName, requiresHuman: true,
                missingPermissionFlags: [],
                detail: authenticationLauncher.authenticationCommand(for: site.profile))
            return envelope
        }
    }

    private func authOpen(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let master = await operations.checkControlMaster(site: site.profile)
        // 1. A live master: return ready WITHOUT opening a window (§6.2).
        if master == .alive || master == .notApplicable {
            return envelope(
                invocation, site: site, state: .ready,
                message: master == .alive
                    ? "already authenticated — no Terminal was opened"
                    : "direct transport — nothing to authenticate")
        }
        // 2. An attempt opened recently: report IT rather than spawning a
        //    second window.
        if let opened = lastAuthenticationAttempt(siteID: site.id),
            now().timeIntervalSince(opened) < Self.authenticationAttemptWindow
        {
            let age = Int(now().timeIntervalSince(opened))
            var envelope = self.envelope(
                invocation, site: site, state: .needsHumanAuthentication,
                message: "an authentication Terminal was already opened \(age)s ago — "
                    + "complete it there; no second window was opened")
            envelope.command = authenticationArgv(site.profile)
            envelope.retryAfterSeconds = 5
            envelope.nextAction = .init(
                verb: ClusterCLIVerb.authStatus.displayName, requiresHuman: true)
            return envelope
        }
        // 3. Open exactly one visible Terminal. The CLI never reads it.
        let opened = await authenticationLauncher.openAuthenticationTerminal(
            for: site.profile)
        record(
            site: site, target: .authenticated, step: .authenticate,
            status: opened ? .running : .failed,
            message: opened
                ? "opened a visible Terminal for authentication"
                : "could not open Terminal — run the printed command yourself",
            state: .needsHumanAuthentication)
        var envelope = self.envelope(
            invocation, site: site, state: .needsHumanAuthentication,
            message: opened
                ? "complete password and multi-factor authentication in the opened "
                    + "Terminal window, then repeat this command"
                : "could not open a Terminal — run the printed command yourself",
            changed: opened)
        envelope.command = authenticationArgv(site.profile)
        envelope.retryAfterSeconds = 5
        envelope.nextAction = .init(
            verb: ClusterCLIVerb.authStatus.displayName, requiresHuman: true,
            detail: authenticationLauncher.authenticationCommand(for: site.profile))
        return envelope
    }

    /// When this site last had an authentication Terminal opened for it — the
    /// durable half of `auth open`'s idempotence, so window spam is prevented
    /// across processes rather than only within one.
    private func lastAuthenticationAttempt(siteID: String) -> Date? {
        operationStore.records(forSite: siteID)
            .compactMap { record in
                record.steps.first { $0.step == .authenticate }?.startedAt
            }
            .max()
    }

    private func authClose(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        guard case .ssh(let host, _, _, _) = site.profile.transport else {
            return envelope(
                invocation, site: site, state: .ready,
                message: "direct transport — there is no ControlMaster to close")
        }
        let trimmed = host.trimmingCharacters(in: .whitespacesAndNewlines)
        let result = await shell.run(ClusterProvisioner.masterExitArgv(host: trimmed))
        // `-O exit` against SteerLab's own ControlPath: unrelated SSH sessions
        // and sockets are untouched (§6.2).
        var envelope = self.envelope(
            invocation, site: site,
            state: .ready,
            message: result.succeeded
                ? "closed the SSH ControlMaster for \(trimmed)"
                : "no ControlMaster was open for \(trimmed)",
            changed: result.succeeded)
        envelope.command = ClusterProvisioner.masterExitArgv(host: trimmed)
        return envelope
    }

    // MARK: push

    private func push(_ invocation: ClusterCLIInvocation) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let configuration = configuration(invocation, site: site)
        if invocation.dryRun {
            let argv = ClusterProvisioner.pushArgv(
                site: site.profile,
                localRepoPath: configuration.localPayloadPath,
                remoteRepoPath: configuration.remoteRepoPath,
                includeDeploymentManifest: ClusterProvisioner.deploymentManifestExists(
                    atPayloadRoot: configuration.localPayloadPath))
            var envelope = self.envelope(
                invocation, site: site, state: .planned,
                message: argv == nil
                    ? "no SSH path to push over — place the server bundle on the box "
                        + "yourself"
                    : "dry run: this is the exact command `cluster push` would run")
            envelope.command = argv
            return envelope
        }
        let outcome = await operations.push(site: site.profile, configuration: configuration)
        recordDeployIntent(outcome, site: site)
        return operationEnvelope(
            invocation, site: site, step: .pushCode, target: .codeDeployed,
            outcome: outcome)
    }

    /// Record a successful push as this site's intended engine identity.
    ///
    /// Written to the PER-MACHINE runtime cache (`site-runtime.json`) and
    /// never to the shared registry: what this Mac deployed is not a property
    /// of the cluster, and a connect/push cycle must leave `Sites/`
    /// byte-identical. A failure to record is not a failure to push — the
    /// bytes landed either way — so it degrades to the bundle comparison
    /// rather than throwing over a cache.
    private func recordDeployIntent(
        _ outcome: ClusterOperationOutcome, site: ClusterSiteRecord
    ) {
        guard outcome.succeeded, !outcome.wasSkipped,
            let deployed = outcome.deployed, !deployed.isEmpty
        else { return }
        _ = try? repository.runtime.recordPush(
            siteID: site.id, payloadRevision: deployed.payloadRevision,
            buildStamp: deployed.buildStamp, at: now())
    }

    // MARK: import (open-issues §20)

    /// Bring the paired cluster workspace's runs home under
    /// `WorkspaceImportPolicy`, then rebuild `catalog/`.
    ///
    /// The verb is a thin shell over `WorkspaceRunImport.run` — the SAME code
    /// path the app's import hook drives — because the policy having two
    /// implementations is exactly the drift §20 exists to end. Every line the
    /// operation emits goes to `emit` (stderr in JSON mode), so the one-JSON-
    /// document invariant survives a long transfer that streams progress.
    private func importRuns(
        _ invocation: ClusterCLIInvocation,
        emit: @escaping @Sendable (String) -> Void
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let engine: WorkspaceRunImport.Engine
        do {
            if let workspaceImportEngine {
                engine = try workspaceImportEngine(site, emit)
            } else {
                // Import WRITES runs into the workspace. With none resolved
                // there is nowhere to bring them home to, and the old
                // fallback was the source path of the machine that built
                // this binary.
                guard ExperimentCLIRunner.liveWorkspaceIsResolved else {
                    var envelope = ClusterCLIEnvelope.failure(
                        verb: invocation.verb.displayName,
                        code: ExperimentCLIRunner.noWorkspaceCode,
                        reason: ExperimentCLIRunner.noWorkspaceReason,
                        repairAction: ExperimentCLIRunner.noWorkspaceRepair,
                        state: .blocked, siteID: site.id)
                    envelope.message = ExperimentCLIRunner.noWorkspaceReason
                    return envelope
                }
                engine = try await WorkspaceRunImport.liveEngine(
                    site: site.profile, siteID: site.id,
                    workspaceRoot: ExperimentStore.workspaceRoot,
                    shell: shell, emit: emit)
            }
        } catch let error as WorkspaceRunImport.SetupError {
            var envelope = ClusterCLIEnvelope.failure(
                verb: invocation.verb.displayName, code: error.code,
                reason: error.reason, repairAction: error.repairAction,
                state: .blocked, siteID: site.id)
            envelope.message = error.reason
            return envelope
        }

        let report = await WorkspaceRunImport.run(
            engine: engine,
            options: WorkspaceRunImport.Options(
                since: invocation.since, dryRun: invocation.dryRun,
                reimportDrifted: invocation.reimportDrifted),
            emit: emit)

        let loud = report.hasLoudPurgeFindings || report.hasAuthoringDivergences
            || report.hasIncompleteRuns
        let broken = !report.violations.isEmpty || !report.failures.isEmpty
        let state: ClusterLifecycleState = broken ? .failed : (loud ? .degraded : .ready)
        var envelope = self.envelope(
            invocation, site: site, state: state,
            message: WorkspaceRunImport.summaryLines(report).joined(separator: "\n"),
            // A dry run changes nothing anywhere, by construction.
            changed: !invocation.dryRun && report.transferredAnything)
        envelope.importSummary = summary(of: report)
        if broken {
            // A drift refusal's repair is spelled with THIS site's id, so the
            // command in the envelope is the one to run, not a template.
            let drifted = report.directories.contains {
                if case .refusedByteDrift = $0.outcome { return true }
                return false
            }
            envelope.error = ClusterCLIEnvelope.Failure(
                code: "importIncomplete",
                reason: "\(report.violations.count) violation(s) and "
                    + "\(report.failures.count) failed director(ies) — nothing "
                    + "was overwritten and nothing was deleted",
                repairAction: "read the VIOLATIONS section: a byte-drift "
                    + "refusal needs a human decision about which copy is the "
                    + "real run, and never a re-run of this verb"
                    + (drifted
                        ? "; to keep the local directory and bring the cluster's "
                            + "copy home beside it as <name>-reimport (a new "
                            + "directory, nothing rewritten), run `steerlab-cli "
                            + "cluster import --site \(site.id) --reimport-drifted`"
                        : ""))
        } else if loud {
            var details: [String] = []
            if report.hasLoudPurgeFindings {
                details.append(
                    "shard partials without an evidenced merge are on the "
                        + "cluster — merge (or resume) those fan-outs before "
                        + "the site's retention window drops them")
            }
            if report.hasAuthoringDivergences {
                details.append(
                    "cluster-side authoring diverges from the live workspace "
                        + "manifests — read the AUTHORING DIVERGENCE section "
                        + "and decide, study by study, whether to adopt the "
                        + "run snapshot by hand (the import never writes "
                        + "experiments/)")
            }
            if report.hasIncompleteRuns {
                details.append(
                    "run directories on the cluster carry records but no "
                        + "report.json (see INCOMPLETE RUNS) — a run still "
                        + "executing, or a shard merge the controller died "
                        + "under; nothing was certified complete. Let the "
                        + "controller's reconciler finish the merge (`cluster "
                        + "controller status --site <id>`), then import again "
                        + "to fill the report")
            }
            envelope.nextAction = .init(
                verb: invocation.verb.displayName, requiresHuman: true,
                detail: details.joined(separator: "; and "))
        }
        return envelope
    }

    private func summary(
        of report: WorkspaceRunImport.Report
    ) -> ClusterCLIEnvelope.ImportSummary {
        ClusterCLIEnvelope.ImportSummary(
            dryRun: report.dryRun,
            imported: report.imported.map(\.name),
            alreadyComplete: report.directories.compactMap { directory in
                if case .alreadyComplete = directory.outcome { return directory.name }
                return nil
            },
            reimported: report.reimported.compactMap { directory in
                if case .reimported(let copy, _, _) = directory.outcome { return copy }
                return nil
            },
            driftResolved: report.driftResolved.map(\.name),
            incompleteRuns: report.incompleteRuns.map(\.name),
            skippedByPolicy: report.skippedByPolicy.map(\.name),
            skippedInProgress: report.skippedInProgress.map(\.name),
            unknownShapes: report.unknowns,
            purgeEligible: report.purgeFamilies
                .filter { $0.verdict.isPurgeEligible }.map(\.message),
            purgeBlocked: report.purgeFamilies
                .filter { $0.verdict.isLoud }.map(\.message),
            authoringDivergences: report.authoringDivergences.map {
                WorkspaceImportPolicy.message(divergence: $0)
            },
            violations: report.violations,
            catalogRuns: report.catalog?.rows.count)
    }

    // MARK: bootstrap

    private func bootstrapPlan(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        var configuration = configuration(invocation, site: site)
        // `--replace-env-file` (public issue #18). Set HERE and nowhere else:
        // no other verb can ask for a replacement, and `bootstrap apply`
        // learns of one only from the plan this records.
        configuration.replaceEnvironmentFile = invocation.replaceEnvironmentFile
        let outcome = await operations.bootstrapPlan(
            site: site.profile, configuration: configuration)
        // The review must survive this process exiting (§7.9): the hash goes to
        // the durable store, so a later `ensure` honours it too — and with it
        // whether the plan replaces the environment file, and which file it
        // compared (by digest). The recorded transcript names each variable
        // that differs and its field, and holds no value of the installed
        // file: `record` converts it.
        if let planHash = outcome.planHash {
            record(
                site: site, target: .bootstrapped, step: .bootstrapPlan,
                status: .succeeded, message: outcome.outcome.message, state: .planned,
                bootstrapPlanHash: planHash,
                bootstrapReplacesEnvironmentFile: configuration.replaceEnvironmentFile,
                bootstrapExpectedInstalledEnvironment: outcome.expectedInstalledEnvironment,
                transcript: outcome.outcome.transcript,
                environmentFile: outcome.environmentFile)
        }
        var envelope = operationEnvelope(
            invocation, site: site, step: .bootstrapPlan, target: .bootstrapped,
            outcome: outcome.outcome,
            successState: outcome.planHash == nil ? .ready : .planned)
        envelope.planHash = outcome.planHash
        envelope.attach(bootstrapReport: outcome.report)
        if let file = outcome.environmentFile {
            envelope.environmentFile = file
            // A file that will be KEPT is the plan working as asked, and it is
            // also the thing a reader most needs to be told: the profile's
            // values will not be installed.
            if outcome.planHash != nil, file.disposition == .keep {
                envelope.attach(
                    environmentFileAdvisory: .environmentFileDrift, for: file, siteID: site.id)
            }
        }
        // The plan the next step asks the reader to review — and, when the dry
        // run failed, the output that says why.
        let transcript = BootstrapReport.readableLines(
            ofTranscript: outcome.outcome.transcript)
        if !transcript.isEmpty { envelope.planTranscript = transcript }
        if let planHash = outcome.planHash {
            envelope.nextAction = .init(
                verb: ClusterCLIVerb.bootstrapApply.displayName,
                detail: "review the plan above, then run `cluster bootstrap apply "
                    + "--site \(site.id) --plan-hash \(planHash)`")
        }
        return envelope
    }

    private func bootstrapApply(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        var configuration = configuration(invocation, site: site)
        // Whether this plan REPLACES the environment file is not something an
        // apply can be told on its own command line (public issue #18): it is
        // read from the record of the plan whose hash was handed over, with
        // the digest of the file that plan compared. No record of such a
        // plan, no replacement — the hash then has to be a keep-plan's, or
        // the operation refuses it as a mismatch.
        var expectedInstalledEnvironment: String?
        if let planHash = invocation.planHash,
            let reviewed = operationStore.reviewedBootstrapPlan(
                forSite: site.id, planHash: planHash),
            reviewed.replacesEnvironmentFile
        {
            configuration.replaceEnvironmentFile = true
            expectedInstalledEnvironment = reviewed.expectedInstalledEnvironment
        }
        // Throws `bootstrapPlanMismatch` / `bootstrapPlanMissing` /
        // `environmentFileChanged` BEFORE any command changes anything — the
        // gates are in the operation, not in this layer. The operation looks
        // at the pending job first: a hash that is that job's own follows it
        // to its result even when the profile has changed since, and the
        // plan's terms read above are then not used, because a resume
        // submits and replaces nothing.
        // The journal is how a submitted job survives this process exiting:
        // apply persists the pending job before it polls, and a later apply
        // RESUMES that job rather than queueing a second one.
        let outcome = try await operations.bootstrapApply(
            site: site.profile, configuration: configuration,
            reviewedPlanHash: invocation.planHash,
            expectedInstalledEnvironment: expectedInstalledEnvironment,
            journal: operationStore, siteID: site.id)
        // A still-pending job is not a terminal outcome: leaving the record
        // non-terminal is what makes the next invocation resume it.
        record(
            site: site, target: .bootstrapped, step: .bootstrapApply,
            status: outcome.outcome.succeeded
                ? .succeeded : (outcome.stillPending ? .awaitingScheduler : .failed),
            message: outcome.outcome.message,
            state: outcome.outcome.succeeded
                ? .ready : (outcome.stillPending ? .pending : .failed),
            bootstrapJobID: outcome.jobID,
            bootstrapStatusFile: outcome.statusFile,
            // A job adopted from the site was not submitted for this plan (or
            // not knowably), so it is not recorded under this plan's hash.
            bootstrapPlanHash: outcome.adoptedFromSite ? nil : invocation.planHash,
            transcript: outcome.outcome.transcript,
            environmentFile: outcome.environmentFile)
        var envelope = operationEnvelope(
            invocation, site: site, step: .bootstrapApply, target: .bootstrapped,
            outcome: outcome.outcome,
            successState: .ready,
            failureState: outcome.stillPending ? .pending : .failed)
        envelope.schedulerJobID = outcome.jobID
        envelope.planHash = invocation.planHash
        // What ran, step by step, from the script's own report — and what
        // became of the environment file. A file that differs and was kept
        // leaves the site `ready` and raises `environmentFileKept`, naming
        // the variables and both repairs: it is never just "bootstrap ok".
        envelope.attach(bootstrapReport: outcome.report)
        if let file = outcome.environmentFile {
            envelope.environmentFile = file
            if outcome.outcome.succeeded, file.disposition == .kept {
                envelope.attach(
                    environmentFileAdvisory: .environmentFileKept, for: file, siteID: site.id)
            }
        }
        if outcome.stillPending {
            envelope.nextAction = .init(
                verb: ClusterCLIVerb.bootstrapApply.displayName,
                detail: "job \(outcome.jobID ?? "?") is still in the queue — rerun "
                    + "`cluster bootstrap apply --site \(site.id) --plan-hash "
                    + "\(invocation.planHash ?? "")` to resume following it; it will "
                    + "not be resubmitted")
        }
        return envelope
    }

    private func bootstrapStatus(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let configuration = configuration(invocation, site: site)
        var observation = await operations.observeBootstrap(
            site: site.profile, configuration: configuration,
            envFile: ClusterLifecycleInspector.envFile(for: configuration))
        let state: ClusterLifecycleState
        switch observation {
        case .valid, .notApplicable: state = .ready
        // An absent or invalid environment is a FACT, not a failure: it is
        // exactly the work `bootstrap plan` then `apply` exists to do.
        case .absent, .invalid: state = .planned
        case .unknown: state = .degraded
        }
        // "Valid" means the file SOURCES. Whether it holds what the profile
        // declares is a second question (public issue #18), answered by
        // reading it and comparing it with the render. A file that differs is
        // a warning — the state stays what the environment's own state makes
        // it — with the `environmentFileDrift` advisory naming the variables.
        var environmentFile: ClusterEnvironmentFileReport?
        switch observation {
        case .valid, .invalid, .absent:
            environmentFile = await operations.observeEnvironmentFile(
                site: site.profile, configuration: configuration,
                envFile: ClusterLifecycleInspector.envFile(for: configuration))
        case .unknown(let reason):
            environmentFile = ClusterEnvironmentFileReport(
                state: .unknown,
                path: ClusterLifecycleInspector.envFile(for: configuration), detail: reason)
        case .notApplicable:
            break
        }
        // A file that IS installed and does not source is not "absent", and
        // an apply — which keeps an installed file — is not what fixes it.
        var doesNotSourceRepair: String?
        if let environmentFile {
            let reconciled = observation.reconciled(with: environmentFile)
            if reconciled != observation || { if case .invalid = observation { true } else { false } }() {
                doesNotSourceRepair = environmentFile.doesNotSourceRepair(siteID: site.id)
            }
            observation = reconciled
        }
        var envelope = self.envelope(
            invocation, site: site, state: state,
            message: "bootstrap environment: \(observation.summary)"
                + (environmentFile.map { "; environment file: \($0.summary)" } ?? ""))
        envelope.layers = [.init(layer: "bootstrap", state: observation.summary)]
        if let environmentFile {
            envelope.environmentFile = environmentFile
            envelope.layers?.append(
                .init(layer: "environmentFile", state: environmentFile.summary))
            envelope.attach(
                environmentFileAdvisory: .environmentFileDrift, for: environmentFile,
                siteID: site.id)
        }
        if state == .planned {
            envelope.nextAction = .init(
                verb: ClusterCLIVerb.bootstrapPlan.displayName,
                detail: doesNotSourceRepair ?? "render and review the bootstrap plan first")
        }
        if state == .degraded { envelope.retryAfterSeconds = 15 }
        return envelope
    }

    // MARK: validate

    private func validate(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let configuration = configuration(invocation, site: site)
        let bootstrap = await operations.observeBootstrap(
            site: site.profile, configuration: configuration,
            envFile: ClusterLifecycleInspector.envFile(for: configuration))
        var prefix: String?
        if case .valid(_, let value) = bootstrap { prefix = value }
        let outcome = await operations.validate(
            site: site.profile,
            envFile: ClusterLifecycleInspector.envFile(for: configuration),
            prefix: prefix, siteID: site.id)
        var envelope = operationEnvelope(
            invocation, site: site, step: .validate, target: .validated,
            outcome: outcome.outcome)
        // A validation reads the site and changes nothing on it. The shared
        // shaping marks any operation that succeeded as a change, which for
        // this one was not true (`ensure` already reports it unchanged).
        envelope.changed = false
        envelope.layers = [
            .init(
                layer: ClusterCLIEnvelope.profileValidationLayer,
                state: outcome.observation.summary)
        ]
        // Every warning and every failure, each with the engine's check name
        // and its repair (public issue #19): the layer used to say `warn (5)`
        // beside an empty `advisories`.
        envelope.attach(validation: outcome.observation, siteID: site.id)
        if envelope.error != nil,
            outcome.observation.findings.contains(where: {
                $0.severity == .failure && $0.repairAction != nil
            })
        {
            // The failure's own repair is what to carry out. The general
            // "inspect the failing layer" would send the reader to a report
            // that says less than this one.
            envelope.error?.repairAction =
                ClusterLifecycleCoordinator.carryOutEachFailuresRepair + ", then run "
                + "`steerlab-cli cluster validate --site \(site.id)` again"
        }
        return envelope
    }

    // MARK: controller

    /// The site's lifecycle lock, which `cluster ensure` and `cluster
    /// connect` hold while they run. The verbs that submit, cancel, or
    /// record a controller job take it too: without it, a `controller
    /// start` beside an `ensure` (or beside another `controller start`)
    /// could find no job in the queue while the other was submitting one,
    /// and submit a second. The verbs that only read take none.
    private func lifecycleLock(_ site: ClusterSiteRecord) throws -> ClusterSiteLock {
        guard let lock = try operationStore.acquireLock(siteID: site.id) else {
            // The operation is named only where a record shows it running.
            // The newest unfinished record was named, which can be an
            // `ensure` that ended waiting some days ago.
            throw ClusterLifecycleError.operationInProgress(
                siteID: site.id,
                operationID: operationStore.operationHoldingTheLock(forSite: site.id)?
                    .operationID)
        }
        return lock
    }

    private func controllerStart(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        // Held for the reconcile and the submission together, and for the
        // render alone: `ensure` writes the same rendered script.
        let lock = try lifecycleLock(site)
        defer { lock.release() }
        let configuration = configuration(invocation, site: site)
        // `--render-only` (open-issues §1 field report, 2026-08-20): refresh
        // the RENDERED script and stop. Deliberately BEFORE the reconcile
        // below — the site that needs this most is one whose controller is
        // running, and "a controller is already running" must not turn the
        // repair into a no-op.
        if invocation.renderOnly {
            let envFile = ClusterLifecycleInspector.envFile(for: configuration)
            var prefix: String?
            if case .valid(_, let value) = await operations.observeBootstrap(
                site: site.profile, configuration: configuration, envFile: envFile)
            {
                prefix = value
            }
            let outcome = await operations.controllerRender(
                site: site.profile, configuration: configuration,
                envFile: envFile, prefix: prefix)
            var envelope = self.envelope(
                invocation, site: site,
                state: outcome.succeeded ? .ready : .failed,
                message: outcome.message)
            envelope.changed = outcome.succeeded
            if outcome.succeeded {
                envelope.nextAction = .init(
                    verb: ClusterCLIVerb.controllerStart.displayName,
                    detail: "the RUNNING controller still came from the old "
                        + "script and cannot chain — cycle it once (let it "
                        + "expire or `controller stop`, then start) and every "
                        + "generation after that self-chains")
            }
            return envelope
        }
        // Reconcile FIRST: a site that already has a live or queued controller
        // must never get a second one (§7.10).
        let recorded = operationStore.lastController(forSite: site.id)
        // A job recorded seconds ago that the queue does not show yet is not
        // read as one that ended: this verb submits on what it reads.
        // It submits because it was typed, whatever the job before it did,
        // so the accounting is not asked how long that job ran.
        let (read, queueReason, _) = await operations.observeControllerAndReason(
            site: site.profile, configuration: configuration,
            recordedJobID: recorded?.jobID, history: recorded,
            daemonHostPresent: await operations.readDaemonHost(site: site.profile)
                != nil,
            now: now(), askingTheAccounting: false)
        let existing = ClusterProvisioningOperations.leavingANewJobUnjudged(
            read, history: recorded, now: now())
        switch existing {
        case .running(let jobID), .pending(let jobID, _), .present(let jobID, _):
            // A job the queue shows under a word that is not an end
            // (suspended, requeued) is there too, and gets no second one.
            var envelope = self.envelope(
                invocation, site: site,
                state: existing.schedulerState == "RUNNING" ? .ready : .pending,
                message: "controller job \(jobID) is already "
                    + "\(existing.schedulerState ?? "in flight") — not submitting a second")
            envelope.schedulerJobID = jobID
            envelope.schedulerState = existing.schedulerState
            envelope.schedulerReason = queueReason
            envelope.retryAfterSeconds = existing.schedulerState == "RUNNING" ? nil : 30
            return envelope
        case .unknown(let reason):
            var envelope = self.envelope(
                invocation, site: site, state: .degraded,
                message: "the existing controller's state could not be read (\(reason)) "
                    + "— an unproven death never licenses a resubmit")
            envelope.retryAfterSeconds = 15
            return envelope
        case .absent, .failed, .endedBeforeServing, .notApplicable:
            // A job that ended before serving does not hold this verb back.
            // `cluster ensure` submits nothing to replace one, and names
            // this verb as the way to start the next: it submits because a
            // person typed it, after a look at what the last job wrote.
            break
        }
        let bootstrap = await operations.observeBootstrap(
            site: site.profile, configuration: configuration,
            envFile: ClusterLifecycleInspector.envFile(for: configuration))
        var prefix: String?
        if case .valid(_, let value) = bootstrap { prefix = value }
        let outcome = await operations.controllerStart(
            site: site.profile, configuration: configuration,
            envFile: ClusterLifecycleInspector.envFile(for: configuration),
            prefix: prefix)
        if let jobID = outcome.jobID {
            let written = record(
                site: site, target: .controllerRunning, step: .controllerStart,
                status: .awaitingScheduler, message: outcome.outcome.message,
                state: .pending, controllerJobID: jobID,
                transcript: outcome.outcome.transcript)
            // The job is submitted, and what a later invocation reads has to
            // name it: one that does not know of the job may submit a
            // second controller. A record that was not saved was lost in
            // silence, so the record is read back.
            let saved = operationStore.record(
                siteID: site.id, operationID: written.operationID)
            guard saved?.controllerJobID == jobID else {
                throw ClusterLifecycleError.storeUnwritable(
                    "the record of this submission could not be saved"
                        + ClusterLifecycleCoordinator.whatTheRecordWasToKeep(
                            controllerJobID: jobID, bootstrapJobID: nil, siteID: site.id))
            }
        }
        // Submit and RETURN (§6.3): the queue wait belongs to `controller
        // status` and `ensure`, never a foreground ssh session.
        var envelope = operationEnvelope(
            invocation, site: site, step: .controllerStart,
            target: .controllerRunning, outcome: outcome.outcome,
            successState: outcome.jobID == nil ? .ready : .pending)
        envelope.schedulerJobID = outcome.jobID
        if case .endedBeforeServing(let ended, _) = existing, outcome.jobID != nil {
            // Said in the answer, so that whoever typed this (or reads the
            // output of an agent that did) sees what the new job follows.
            envelope.message += "; it replaces controller job \(ended), which ended "
                + "before serving"
        }
        if outcome.jobID != nil {
            envelope.retryAfterSeconds = 30
            envelope.nextAction = .init(
                verb: ClusterCLIVerb.controllerStatus.displayName,
                detail: "poll the queue; a queued job stays pending, it never times out")
        }
        return envelope
    }

    /// What `controllerObservation` read.
    private struct ControllerReading {
        var controller: ClusterControllerObservation
        var daemonHost: ClusterDaemonHostObservation
        /// The queue's reason word for the job, where it gave one.
        var queueReason: String?
        /// How long the job ran, where the reading of it asked.
        var runTime: ClusterControllerRunTime?
        /// The count of jobs in a row that were never seen serving, where
        /// the job asked about is the one the records name last.
        var notSeenServingInARow: Int?
    }

    /// The controller job as the queue and the records give it, the host
    /// record in light of it, and the queue's reason word for the job,
    /// where the queue showed the job and gave one.
    private func controllerObservation(
        _ invocation: ClusterCLIInvocation, site: ClusterSiteRecord,
        askingTheAccounting: Bool = true
    ) async -> ControllerReading {
        let configuration = configuration(invocation, site: site)
        // What the records say of a job's life is said of the job they
        // name. A job asked about by `--job-id` may be another one.
        let recorded = operationStore.lastController(forSite: site.id)
        let jobID = invocation.jobID ?? recorded?.jobID
        let host = await operations.readDaemonHost(site: site.profile)
        let history = recorded?.jobID == jobID ? recorded : nil
        // A job recorded seconds ago that the queue does not show yet is
        // not answered as one that ended.
        let (read, queueReason, runTime) = await operations.observeControllerAndReason(
            site: site.profile, configuration: configuration, recordedJobID: jobID,
            history: history, daemonHostPresent: host != nil, now: now(),
            askingTheAccounting: askingTheAccounting)
        let controller = ClusterProvisioningOperations.leavingANewJobUnjudged(
            read, history: history, now: now())
        let daemonHost = site.profile.topology == .daemonInJob
            ? ClusterProvisioningOperations.classifyDaemonHost(
                host: host, controller: controller)
            : ClusterDaemonHostObservation.notApplicable
        // The count is of the recorded job and the ones before it. This
        // verb does not ask the server, so a job that runs is not counted
        // either way until an invocation that does has seen it serving.
        let notSeenServing = history == nil
            ? nil
            : ClusterProvisioningOperations.controllersNotSeenServingInARow(
                operationStore.controllers(
                    forSite: site.id, limit: ClusterLifecycleCoordinator.controllersCounted),
                newest: controller, servingNow: false)
        return ControllerReading(
            controller: controller, daemonHost: daemonHost, queueReason: queueReason,
            runTime: runTime, notSeenServingInARow: notSeenServing)
    }

    private func controllerStatus(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let reading = await controllerObservation(invocation, site: site)
        let (controller, daemonHost, queueReason) =
            (reading.controller, reading.daemonHost, reading.queueReason)
        let state: ClusterLifecycleState
        switch controller {
        case .running, .notApplicable: state = .ready
        case .pending, .present: state = .pending
        case .absent: state = .planned
        case .failed, .endedBeforeServing: state = .failed
        case .unknown: state = .degraded
        }
        var envelope = self.envelope(
            invocation, site: site, state: state,
            message: "controller: \(controller.summary) · serverd.host: "
                + daemonHost.summary)
        envelope.schedulerJobID = controller.jobID
        envelope.schedulerState = controller.schedulerState
        envelope.schedulerReason = queueReason
        envelope.layers = [
            .init(layer: "controller", state: controller.summary),
            .init(layer: "daemonHost", state: daemonHost.summary),
        ]
        envelope.controllersNotSeenServingInARow = reading.notSeenServingInARow
        envelope.controllerRunSeconds = reading.runTime?.seconds
        envelope.attach(
            controllerAdvisories: ClusterObservedState.controllerAdvisories(
                siteID: site.id, notSeenServingInARow: reading.notSeenServingInARow,
                runTime: reading.runTime))
        if let jobID = controller.jobID {
            envelope.logPath = ClusterProvisioner.controllerLogHint(
                jobID: jobID, site: site.profile)
        }
        if state == .pending { envelope.retryAfterSeconds = 30 }
        if state == .degraded { envelope.retryAfterSeconds = 15 }
        if state == .planned {
            envelope.nextAction = .init(
                verb: ClusterCLIVerb.controllerStart.displayName)
        }
        if case .endedBeforeServing = controller {
            envelope.nextAction = Self.readWhatTheControllerWrote
        }
        return envelope
    }

    /// The next action for a controller job that ended before serving, on
    /// the verbs that only report: a read. `cluster ensure` submits no
    /// controller job over such a job, and `cluster controller start` does,
    /// once what the job wrote has been read.
    private static let readWhatTheControllerWrote = ClusterCLIEnvelope.NextAction(
        verb: ClusterCLIVerb.controllerLogs.displayName,
        detail: "read the end of what the job wrote, to its output file and to its "
            + "error file, before a new controller is started: `cluster ensure` "
            + "submits none to replace a job that ended before serving, and "
            + "`cluster controller start`, which a person types, submits one")

    private func controllerLogs(
        _ invocation: ClusterCLIInvocation,
        emit: @escaping @Sendable (String) -> Void
    ) async throws -> ClusterCLIEnvelope {
        // The parser refuses this pair; a caller that builds the invocation
        // itself is refused here, before anything is opened that never ends.
        if invocation.follow, invocation.json {
            throw ClusterCLIError.followWithJSON(siteReference: invocation.siteReference)
        }
        let site = try resolveSite(invocation)
        guard let jobID = invocation.jobID
            ?? operationStore.lastControllerJobID(forSite: site.id)
        else {
            var envelope = self.envelope(
                invocation, site: site, state: .planned,
                message: "no controller job is recorded for this site — nothing to tail")
            envelope.nextAction = .init(
                verb: ClusterCLIVerb.controllerAdopt.displayName,
                detail: "if a controller is already running, record it with "
                    + "`cluster controller adopt --site \(site.id) --job-id <id>`")
            return envelope
        }
        // A profile that declares no workspace storage root does not say
        // where the job writes: the hint is then a sentence, and not a
        // path. It was handed to `tail` as a path, which found no such
        // file, and the answer was `degraded` with an interval on every
        // repeat. Nothing is read on the site for it.
        guard ClusterProvisioner.controllerLogFolderIsDeclared(site.profile) else {
            var envelope = self.envelope(
                invocation, site: site, state: .blocked,
                message: "the site profile declares no workspace storage root, so "
                    + "where controller job \(jobID) writes its files is not known "
                    + "on this Mac — read steerlab-serverd.\(jobID).out and "
                    + "steerlab-serverd.\(jobID).err in the runs/ folder of the "
                    + "site's workspace, or declare the workspace root in the "
                    + "site profile")
            envelope.schedulerJobID = jobID
            return envelope
        }
        let path = ClusterProvisioner.controllerLogHint(jobID: jobID, site: site.profile)
        let limit = Self.controllerLogTailLines
        // One line more than is carried, when the log is read once: a tail
        // of exactly `limit` lines says nothing about whether the log holds
        // more, and the extra line is what says so. A log that is followed
        // has no end to count from, and reads `limit` as before.
        //
        // A log that is read once is read between two markers, and each of
        // its lines carries a prefix the site adds and this Mac removes.
        // `ssh` can print a line of its own beside what the command printed
        // (a host key notice, a banner, a closed connection), and a login
        // script can print one on the other stream, which arrives wherever
        // it arrives. Such a line was counted as a line of the log: the
        // count was one too many, and a log of exactly `limit` lines was
        // said to hold earlier ones. A line is the log's only where it has
        // the prefix.
        //
        // The path is one word for the shell on the site, made by the helper
        // every such path goes through, so a workspace root that begins `~/`
        // and holds a space is found, read once or followed.
        let argv = invocation.follow
            ? ClusterProvisioner.sshRemoteArgv(
                site: site.profile,
                remoteWords: ["sh", "-c", Self.followCommand(path: path, lines: limit)])
            : ClusterProvisioner.sshRemoteArgv(
                site: site.profile,
                remoteWords: ["sh", "-c", Self.markedTailCommand(path: path, lines: limit + 1)])
        guard !argv.isEmpty else {
            return envelope(
                invocation, site: site, state: .blocked,
                message: "direct transport — read the controller log on the box itself")
        }
        let result: ClusterShellResult
        var lines: [String] = []
        var truncated = false
        // Whether what came back is the log. A log that is followed has no
        // markers, and is what the stream delivered.
        var wasRead = true
        // What the command said, where it did not give the log.
        var said = ""
        // The job's error file, which stands beside its log. The job script
        // writes what stops it at startup there, and so do the shell and
        // the server, so for a job that ended before serving the log holds
        // a line or two, or none, and this file holds the cause. It is read
        // where the log was, in the same way; a log that is followed is
        // followed alone.
        let errorPath = ClusterProvisioner.controllerErrorLogHint(
            jobID: jobID, site: site.profile)
        var errorFile: MarkedTail?
        // Whether the site answered that the log is not there, which is not
        // a log that could not be read.
        var logIsAbsent = false
        if invocation.follow {
            result = await logStreamer.stream(argv, onLine: emit)
            lines = result.lines
            wasRead = result.succeeded
            said = Self.lastWords(of: result.lines)
        } else {
            result = await shell.run(argv)
            let log = Self.markedTail(result, limit: limit)
            wasRead = log.wasRead
            logIsAbsent = log.isAbsent
            lines = log.lines
            truncated = log.truncated
            said = log.said
            // What is printed is what the envelope carries, line for line.
            for line in lines { emit(line) }
            // A log that is not there says nothing of the file beside it,
            // so that one is asked for as well.
            if wasRead || logIsAbsent {
                let read = Self.markedTail(
                    await shell.run(
                        ClusterProvisioner.sshRemoteArgv(
                            site: site.profile,
                            remoteWords: [
                                "sh", "-c",
                                Self.markedTailCommand(path: errorPath, lines: limit + 1),
                            ])),
                    limit: limit)
                errorFile = read
                if read.wasRead, !read.lines.isEmpty {
                    // The two files are printed one after the other, and the
                    // second under a line that names it, as `tail` names
                    // each of two files.
                    emit(Self.errorFileHeading(errorPath))
                    for line in read.lines { emit(line) }
                }
            }
        }
        var message: String
        // What the answer is, where it is not the two files read whole.
        var state = ClusterLifecycleState.ready
        var retryAfter: Int?
        // What the queue showed of the job, where it was read.
        var queueState: String?
        var queueReason: String?
        // A file that could not be read leaves the answer short of what was
        // asked for, and it may be late: `degraded`, with an interval. A
        // file that is not there is not that. It was read as one that could
        // not be read, so a job that never began to run, and wrote neither
        // file, was answered `degraded` with an interval on every repeat.
        if wasRead {
            message = "tailed \(lines.count) line(s) of controller job \(jobID)"
            if truncated {
                message += " (the last \(limit); earlier lines are in the file at logPath)"
            }
            if let errorFile {
                if errorFile.isAbsent {
                    // A job that writes both streams to one file (one
                    // started by hand with another script) has no error
                    // file, and a repeat does not find one.
                    message += "; it has no error file (the file at errorLogPath is "
                        + "not there)"
                } else if !errorFile.wasRead {
                    state = .degraded
                    retryAfter = 15
                    message += "; its error file could not be read (exit "
                        + "\(errorFile.exitCode))"
                    if !errorFile.said.isEmpty { message += ": \(errorFile.said)" }
                } else if errorFile.lines.isEmpty {
                    message += "; its error file is empty"
                } else {
                    message += ", and \(errorFile.lines.count) line(s) of its error file"
                    if errorFile.truncated {
                        message += " (the last \(limit); earlier lines are in the file "
                            + "at errorLogPath)"
                    }
                }
            }
        } else if logIsAbsent {
            // The log is not there. What the error file holds is carried,
            // and the queue is read once for whether the job may yet write.
            var neitherIsThere = false
            var errorFileWasUnread = false
            if let errorFile, errorFile.wasRead {
                message = "the output file of controller job \(jobID) is not there"
                if errorFile.lines.isEmpty {
                    message += ", and its error file is empty"
                } else {
                    message += "; read \(errorFile.lines.count) line(s) of its error file"
                    if errorFile.truncated {
                        message += " (the last \(limit); earlier lines are in the file "
                            + "at errorLogPath)"
                    }
                }
            } else if let errorFile, !errorFile.isAbsent {
                errorFileWasUnread = true
                message = "the output file of controller job \(jobID) is not there, and "
                    + "its error file could not be read (exit \(errorFile.exitCode))"
                if !errorFile.said.isEmpty { message += ": \(errorFile.said)" }
            } else {
                neitherIsThere = true
                message = "neither the output file nor the error file of controller job "
                    + "\(jobID) is there"
            }
            if errorFileWasUnread {
                state = .degraded
                retryAfter = 15
            } else {
                let recorded = operationStore.lastController(forSite: site.id)
                let read = await operations.controllerQueueReadingAndReason(
                    site: site.profile, configuration: configuration(invocation, site: site),
                    jobID: jobID)
                let absence = Self.answerForAnAbsentLog(
                    read.reading, reason: read.reason,
                    history: recorded?.jobID == jobID ? recorded : nil, now: now(),
                    neitherIsThere: neitherIsThere)
                message += absence.words
                state = absence.state
                retryAfter = absence.retryAfter
                queueState = absence.queueState
                queueReason = absence.queueState == nil ? nil : read.reason
            }
        } else {
            // Why, in the command's own words.
            state = .degraded
            retryAfter = 15
            message = "could not read the controller log (exit \(result.exitCode))"
            if !said.isEmpty { message += ": \(said)" }
        }
        var envelope = self.envelope(
            invocation, site: site, state: state, message: message)
        envelope.schedulerJobID = jobID
        envelope.schedulerState = queueState
        envelope.schedulerReason = queueReason
        envelope.logPath = path
        envelope.command = argv
        if wasRead, !invocation.follow {
            // The lines themselves (public issue #20). They were printed in
            // text mode and left out of the envelope, so an agent reading
            // `--json` got a path it could not read and a count.
            envelope.logLines = lines
            envelope.logLineCount = lines.count
            envelope.logTruncated = truncated
        }
        if !invocation.follow {
            envelope.errorLogPath = errorPath
            if let errorFile, errorFile.wasRead {
                envelope.errorLogLines = errorFile.lines
                envelope.errorLogLineCount = errorFile.lines.count
                envelope.errorLogTruncated = errorFile.truncated
            }
        }
        envelope.retryAfterSeconds = retryAfter
        return envelope
    }

    /// The rest of the answer of `cluster controller logs` for a job whose
    /// log is not there: what the queue shows of the job, what the answer's
    /// state is, and whether a repeat can find more.
    ///
    /// A job that is waiting has yet to write, so the answer is a wait
    /// (`pending`, with an interval). A job that runs makes its output file
    /// as it starts, so a file that is not there is one of three things:
    /// the job began to run moments ago, it writes somewhere else, or the
    /// site's file system is late. None of them is a wait without an end,
    /// which is what the answer was, for as long as the job ran: it is
    /// `ready`, with no interval, and says that one repeat a minute later
    /// settles the first of them. A job whose run is over (on its way out, ended, or no
    /// longer shown) writes no more, and is `ready` too, so nothing repeats
    /// the command for a file that will not come. Where the queue could not be read, or does not
    /// yet show a job recorded seconds ago (`leavingANewJobUnjudged`), which
    /// of those it is is not known, and the answer is `degraded`, with an
    /// interval. `history` is nil for a job that is not the one these
    /// records last named: when it was submitted is then not known, and
    /// the answer for a queue that does not show it says so.
    static func answerForAnAbsentLog(
        _ reading: ClusterProvisioningOperations.ControllerQueueReading, reason: String?,
        history: ClusterControllerHistory?, now: Date, neitherIsThere: Bool
    ) -> (words: String, state: ClusterLifecycleState, retryAfter: Int?, queueState: String?)
    {
        let because = reason.map { " (\($0))" } ?? ""
        // Said only where neither file is there: a job that wrote one file
        // did begin to run.
        let neverRan = neitherIsThere
            ? ". A job that ended before it began to run writes neither file" : ""
        switch reading {
        case .live(let word) where word == "PENDING" || word == "CONFIGURING":
            return (
                ". The queue shows the job as \(word)\(because): it has not begun to run, "
                    + "and it writes these files once it does",
                .pending, 30, word
            )
        case .live(let word) where begunToRunStates.contains(word):
            return (
                ". The queue shows the job as \(word)\(because): a job makes its output "
                    + "file as it begins to run, so this job began to run moments "
                    + "ago, or it writes somewhere else (a job started by hand under "
                    + "another script does), or the site's file system is late in "
                    + "showing the file here. One repeat of this command a minute "
                    + "from now settles the first of these: a file that is still not "
                    + "there then is one the job writes somewhere else, or one the "
                    + "site's file system does not show to this command",
                .ready, nil, word
            )
        case .live(let word):
            return (
                ". The queue shows the job as \(word)\(because): it is still there, and "
                    + "a file it has yet to write may appear",
                .pending, 30, word
            )
        case .ending(let word):
            // On its way out: its run is over, and it writes no more. A job
            // that was given nodes and failed as it was launched passes
            // through here without having made either file.
            return (
                ". The queue shows the job as \(word)\(because): its run is over, and a "
                    + "repeat of this command finds no more" + neverRan,
                .ready, nil, word
            )
        case .ended(let word):
            return (
                ". The queue shows the job as \(word)\(because): it has ended, and a "
                    + "repeat of this command finds no more" + neverRan,
                .ready, nil, word
            )
        case .absent:
            if case .unknown(let why) = ClusterProvisioningOperations.leavingANewJobUnjudged(
                .absent, history: history, now: now)
            {
                return ("; \(why)", .degraded, 15, nil)
            }
            guard history != nil else {
                // Not the job these records last named: nothing here says
                // when it was submitted, so nothing says that the queue is
                // not merely late in showing it.
                return (
                    ". The queue does not show the job, and it is not the controller "
                        + "job these records last named, so when it was submitted is "
                        + "not known: a queue can be late in showing a job it has "
                        + "just taken, and for any other job a repeat of this "
                        + "command finds no more",
                    .ready, nil, nil
                )
            }
            return (
                ". The queue does not show the job: it is neither waiting nor running, "
                    + "and a repeat of this command finds no more" + neverRan,
                .ready, nil, nil
            )
        case .unread:
            return (
                ". The queue could not be read, so whether the job has begun to run is "
                    + "not known",
                .degraded, 15, nil
            )
        case .notApplicable:
            return (
                ". This site keeps no controller job in a queue, so there is nothing "
                    + "to ask about the job",
                .ready, nil, nil
            )
        }
    }

    /// The queue's words for a job that has begun to run and is still
    /// there. The site opens a job's output file as it launches the job,
    /// which is moments after the queue first shows the job as running.
    static let begunToRunStates: Set<String> = [
        "RUNNING", "SUSPENDED", "STOPPED", "RESIZING", "SIGNALING",
    ]

    /// The line the text output prints above the error file's lines.
    static func errorFileHeading(_ path: String) -> String { "==> \(path) <==" }

    /// One file's tail, as the marked command gave it.
    struct MarkedTail {
        /// Whether what came back is the file: the command ended with zero,
        /// and both markers are there.
        var wasRead: Bool
        /// The file's last lines, oldest first: `limit` of them at most.
        var lines: [String]
        /// Whether the file holds lines before those.
        var truncated: Bool
        /// What the command said, where it did not give the file.
        var said: String
        var exitCode: Int32
        /// Whether the site answered that the file is not there
        /// (`logAbsentMarker`). Such a file was not read, and it is not one
        /// that could not be read.
        var isAbsent = false
    }

    /// What one run of `markedTailCommand` for `limit + 1` lines gave.
    static func markedTail(_ result: ClusterShellResult, limit: Int) -> MarkedTail {
        let marked = logLines(betweenMarkersIn: result.lines)
        if result.succeeded, marked != nil, saysTheFileIsAbsent(result.lines) {
            return MarkedTail(
                wasRead: false, lines: [], truncated: false, said: "",
                exitCode: result.exitCode, isAbsent: true)
        }
        let wasRead = result.succeeded && marked != nil
        var lines = wasRead ? (marked ?? []) : []
        // `tail` says which file it could not open, between the markers.
        // Where there are no markers, the command did not run, and what
        // is there is what `ssh` said.
        var said = lastWords(of: marked ?? [])
        if said.isEmpty {
            said = lastWords(
                of: result.lines.filter { $0 != logBeginMarker && $0 != logEndMarker })
        }
        var truncated = false
        if wasRead, lines.count > limit {
            // The extra line came back, so there are earlier lines. It
            // is dropped: the verb carries the last `limit`.
            truncated = true
            lines.removeFirst(lines.count - limit)
        }
        return MarkedTail(
            wasRead: wasRead, lines: lines, truncated: truncated, said: said,
            exitCode: result.exitCode)
    }

    /// How many lines `controller logs` reads from the end of the log.
    static let controllerLogTailLines = 200

    /// The lines that open and close the log in what `controller logs`
    /// reads. Each is printed on a line of its own.
    static let logBeginMarker = "STEERLAB_CONTROLLER_LOG_BEGIN"
    static let logEndMarker = "STEERLAB_CONTROLLER_LOG_END"

    /// What the site puts in front of every line of the log, and this Mac
    /// takes off again. A line between the markers that does not begin with
    /// it is not a line of the log.
    static let logLinePrefix = "STEERLAB_LOG_LINE|"

    /// The line the site prints between the two markers, with no prefix,
    /// where the file is not there. A line of a log that holds this text
    /// carries the prefix, so it is not taken for this.
    static let logAbsentMarker = "STEERLAB_CONTROLLER_LOG_ABSENT"

    /// Whether what the marked command printed says that the file is not
    /// there: the absent marker, on a line of its own, between the two
    /// markers.
    static func saysTheFileIsAbsent(_ output: [String]) -> Bool {
        guard let begin = output.firstIndex(of: logBeginMarker),
            let end = output[(begin + 1)...].lastIndex(of: logEndMarker)
        else { return false }
        return output[(begin + 1)..<end].contains(logAbsentMarker)
    }

    /// The folder that holds the file at `path`, for the test of whether
    /// the file is there.
    static func folder(of path: String) -> String {
        let folder = (path as NSString).deletingLastPathComponent
        return folder.isEmpty ? "." : folder
    }

    /// The command that prints the last `lines` lines of the log at `path`
    /// between the two markers, each with the prefix, and ends with `tail`'s
    /// own exit code. It is one line, and it is handed to `sh -c`, so the
    /// account's login shell on the site, whatever it is, sees one quoted
    /// word.
    ///
    /// `tail`'s two streams go through one `sed`, which puts the prefix on
    /// every line, so what `tail` says of a file it cannot open is carried
    /// too. A pipeline ends with its last command's status, so `tail`'s own
    /// is written to a third descriptor and read back: that is plain POSIX
    /// `sh`, with no `pipefail`. The end marker is printed after a newline
    /// of its own, so that it starts a line even where the log does not end
    /// with one. The line that newline may leave has no prefix, so it is
    /// not the log's, and a blank line that is the log's has one.
    ///
    /// A file that is not there is told from one that cannot be read by the
    /// shell's own test, and not by what `tail` says of it, which is in the
    /// site's language: the command prints the absent marker between the
    /// two markers and ends with zero. That is said only where the file was
    /// looked for and not found: the nearest folder above it that is there
    /// is a folder this account may search. The test starts at the folder
    /// that would hold the file and goes up one name at a time, by the
    /// shell's own parameter expansion, until something is there. A folder
    /// this account may not search hides everything under it, and the shell
    /// reads a path under it as one that is not there, so a test of the
    /// file's own folder alone called a file under a closed folder two
    /// levels up absent. Such a file, and a link that points nowhere, go to
    /// `tail`, which says why it cannot open them.
    static func markedTailCommand(path: String, lines: Int) -> String {
        let file = ClusterEnvironmentFileComparison.remotePathWord(path)
        let folder = ClusterEnvironmentFileComparison.remotePathWord(Self.folder(of: path))
        return "printf '\\n\(logBeginMarker)\\n'; "
            + "if [ ! -e \(file) ] && [ ! -L \(file) ]; then d=\(folder); "
            + "while [ ! -e \"$d\" ] && [ ! -L \"$d\" ]; do "
            + "case $d in */*) n=${d%/*}; [ -n \"$n\" ] || n=/;; *) n=.;; esac; "
            + "[ \"$n\" = \"$d\" ] && break; d=$n; done; "
            + "if [ -d \"$d\" ] && [ -x \"$d\" ]; then "
            + "printf '\(logAbsentMarker)\\n\\n\(logEndMarker)\\n'; exit 0; fi; fi; "
            + "exec 4>&1; "
            + "s=$( { { tail -n \(lines) \(file) 2>&1; echo $? >&3; } "
            + "| sed 's/^/\(logLinePrefix)/' >&4; } 3>&1 ); exec 4>&-; "
            + "printf '\\n\(logEndMarker)\\n'; exit ${s:-1}"
    }

    /// The command that follows the log at `path`: `tail -f`, with the path
    /// written as the one path helper writes it.
    static func followCommand(path: String, lines: Int) -> String {
        "exec tail -n \(lines) -f "
            + ClusterEnvironmentFileComparison.remotePathWord(path)
    }

    /// The log's lines out of what the marked command printed: the lines
    /// between the first begin marker and the last end marker after it that
    /// begin with the prefix, with the prefix taken off. Nil where the two
    /// markers are not both there, which is a command that did not run to
    /// its end.
    ///
    /// A line outside the markers is not a line of the log, and neither is
    /// a line between them that has no prefix: one from `ssh` itself, or
    /// from a login script on the other stream, lands wherever it arrives. A
    /// line of the log that holds a marker's text, or the prefix's, is read
    /// as it is, because it carries the prefix in front.
    static func logLines(betweenMarkersIn output: [String]) -> [String]? {
        guard let begin = output.firstIndex(of: logBeginMarker),
            let end = output[(begin + 1)...].lastIndex(of: logEndMarker)
        else { return nil }
        return output[(begin + 1)..<end].compactMap {
            $0.hasPrefix(logLinePrefix) ? String($0.dropFirst(logLinePrefix.count)) : nil
        }
    }

    /// The last line of `lines` that says anything, trimmed.
    private static func lastWords(of lines: [String]) -> String {
        lines.last(where: { !$0.trimmingCharacters(in: .whitespaces).isEmpty })?
            .trimmingCharacters(in: .whitespaces) ?? ""
    }

    private func controllerStop(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        // One lifecycle operation at a time for a site: a stop beside an
        // `ensure` would end the job that `ensure` is reading or waiting on.
        // The lock is taken before the records are read for the job to
        // stop: read first, they could name a job that an `ensure` which
        // held the lock a moment ago has since replaced.
        let lock = try lifecycleLock(site)
        defer { lock.release() }
        guard let jobID = invocation.jobID
            ?? operationStore.lastControllerJobID(forSite: site.id)
        else {
            var envelope = self.envelope(
                invocation, site: site, state: .ready,
                message: "no controller job is recorded for this site — nothing to stop")
            envelope.nextAction = .init(
                verb: ClusterCLIVerb.controllerAdopt.displayName,
                detail: "record a hand-started controller before stopping it")
            return envelope
        }
        // What the queue shows of the job before the stop. `scancel` exits
        // with zero for a job that has already ended, so its exit code alone
        // does not say that the stop ended anything. The stop is recorded as
        // having ended the job only where the job was there to end: one that
        // ended on its own was not stopped by a person, and `cluster ensure`
        // goes on withholding a new job after it.
        let configuration = configuration(invocation, site: site)
        let (before, reasonBefore) = await operations.controllerQueueReadingAndReason(
            site: site.profile, configuration: configuration, jobID: jobID)
        var outcome = await operations.controllerStop(site: site.profile, jobID: jobID)
        var wasThereToEnd = false
        var endState: String?
        // The queue's reason word, from the reading that gave the end state.
        var endReason: String?
        // The stop found a job that had ended or was already ending, or
        // none in the queue: it is not said to have changed anything.
        var foundNothingToEnd = false
        // The stop was sent, the queue did not show the job (or could not be
        // read) before it, and shows the job as cancelled after it: the stop
        // is recorded as one from this Mac, as its answer says. Without the
        // mark, `ensure` would ask how long the job ran, and would withhold
        // the next controller over a job that a person stopped within
        // minutes of its start.
        var cancelledAfterTheStop = false
        // Nothing is promised of `ensure` where neither reading says how the
        // job ended. It reads the queue itself, and judges the job by what
        // it shows then.
        let ensureJudges = "`cluster ensure` judges the job by what the queue shows "
            + "of it at its next reading, and where it submits no job to replace this "
            + "one, its answer says why, and who starts the next controller"
        switch before {
        case .live:
            // Queued, running, suspended, or held: a stop ends such a job.
            wasThereToEnd = true
        case .ended(let state):
            endState = state
            endReason = reasonBefore
            if outcome.succeeded {
                foundNothingToEnd = true
                outcome.message = "controller job \(jobID) had already ended (\(state)) "
                    + "before the stop; nothing was cancelled"
            }
        case .ending(let word):
            // The job's run was over before the stop, which is also how a
            // job that ended on its own looks for a moment: the stop
            // cancelled nothing. How the job ended is not shown while it is
            // on its way out, so the queue is read once more, after the
            // stop, and an end it shows then is what is recorded.
            guard outcome.succeeded else { break }
            foundNothingToEnd = true
            outcome.message = "controller job \(jobID) was already ending (\(word)) "
                + "before the stop; nothing was cancelled. "
            let (after, reasonAfter) = await operations.controllerQueueReadingAndReason(
                site: site.profile, configuration: configuration, jobID: jobID)
            if case .ended(let state) = after {
                endState = state
                endReason = reasonAfter
                outcome.message += "The queue shows the job as \(state) after the stop"
            } else {
                outcome.message += "The queue does not show how the job ended after "
                    + "the stop. " + ensureJudges
            }
        case .unread, .absent:
            // The reading before the stop does not say whether the job was
            // there to end: the queue could not be read, or did not show the
            // job. A queue that does not show the job is almost always one
            // that has forgotten a job that ended some time ago, and a queue
            // that is late in showing a job just submitted reads the same,
            // and the stop did end such a job. So the queue is read once
            // more, after the stop, and what it shows then is what is
            // recorded.
            guard outcome.succeeded else { break }
            let wasNotShown = before == .absent
            let why = wasNotShown
                ? "the queue did not show the job before the stop"
                : "the queue could not be read before the stop"
            let (after, reasonAfter) = await operations.controllerQueueReadingAndReason(
                site: site.profile, configuration: configuration, jobID: jobID)
            switch after {
            case .ended(let state) where state == Self.cancelledState:
                endState = state
                endReason = reasonAfter
                cancelledAfterTheStop = true
                outcome.message += "; \(why), and it shows the job as \(state) after it"
            case .ended(let state):
                // A job that a stop ends reads `CANCELLED`. This one ended
                // some other way, so the stop did not end it.
                endState = state
                endReason = reasonAfter
                foundNothingToEnd = true
                outcome.message = (wasNotShown
                    ? "the queue did not show controller job \(jobID) before the "
                        + "stop, and it shows the job as \(state) after it"
                    : "\(why), and it shows controller job \(jobID) as \(state) "
                        + "after it")
                    + "; a job that a stop ends reads \(Self.cancelledState), so "
                    + "nothing was cancelled"
            case .live:
                // Still there after the stop was sent: it was there to end.
                wasThereToEnd = true
            case .absent where wasNotShown, .unread where wasNotShown:
                // Neither reading shows the job. The sentence says only what
                // was read, and not that nothing was cancelled.
                foundNothingToEnd = true
                outcome.message = "the queue did not show controller job \(jobID) "
                    + "before the stop"
                    + (after == .absent ? " or after it" : ", and could not be read after it")
                    + ", which is a job that has ended or one the queue does not "
                    + "show yet; these records do not say that the stop ended it"
            case .ending(let word) where wasNotShown:
                // Not shown before the stop, and on its way out after it.
                // The stop may have ended a job the queue was late in
                // showing, and a job that was ending on its own reads the
                // same. As for a job that neither reading shows, the
                // sentence says what was read, and does not begin as
                // though the stop were known to have cancelled the job.
                foundNothingToEnd = true
                outcome.message = "the queue did not show controller job \(jobID) "
                    + "before the stop, and it shows the job as \(word) after it, "
                    + "which does not say how the job ended; these records do not "
                    + "say that the stop ended it. " + ensureJudges
            case .ending, .absent, .unread, .notApplicable:
                outcome.message += "; \(why), and it does not show how the job ended "
                    + "after it, so these records do not say that the stop ended the "
                    + "job. " + ensureJudges
            }
        case .notApplicable:
            break
        }
        let written = record(
            site: site, target: .controllerRunning, step: .controllerStart,
            status: outcome.succeeded ? .succeeded : .failed,
            message: outcome.message,
            state: outcome.succeeded ? .ready : .failed,
            // A job that was stopped here did not fail: `ensure` may start
            // the next one, where the caller permits it.
            controllerStoppedJobID: outcome.succeeded
                && (wasThereToEnd || cancelledAfterTheStop) ? jobID : nil,
            // How the job had ended, where the queue showed that.
            controllerEndedJobID: endState == nil ? nil : jobID,
            controllerEndedState: endState,
            transcript: outcome.transcript)
        // What `ensure` does next follows from this record: a stop that is
        // recorded lets it start the next controller, and one that is not
        // reads as a job that ended on its own. A record that was not saved
        // was lost in silence, and the answer said "cancelled", so the
        // record is read back. A stop whose cancel command failed keeps its
        // own answer: it ended nothing on the site, so no stop is lost with
        // a record that was not saved. What is lost is the end word the
        // first reading showed, where it showed one, and `ensure` then
        // reads the queue for itself.
        guard !outcome.succeeded
            || operationStore.record(siteID: site.id, operationID: written.operationID) != nil
        else {
            throw ClusterLifecycleError.storeUnwritable(
                "the record of this stop could not be saved. What the stop did: "
                    + "\(outcome.message). These records do not say so. Once the store "
                    + "is writable, repeat `steerlab-cli cluster controller stop --site "
                    + "\(site.id) --job-id \(jobID)` while the queue still shows the "
                    + "job, which records how it ended, and not that it was stopped "
                    + "from this Mac. `cluster ensure` then judges the job without "
                    + "this stop: a job that no invocation saw serving reads as one "
                    + "that ended before serving where it ran for less than five "
                    + "minutes, and where the queue no longer shows it, inside its "
                    + "time limit, and nothing is recorded of how it ended. `ensure` "
                    + "submits none to replace such a job, and `cluster controller "
                    + "start`, which a person types, starts the next controller")
        }
        var envelope = operationEnvelope(
            invocation, site: site, step: .controllerStart,
            target: .controllerRunning, outcome: outcome)
        envelope.schedulerJobID = jobID
        // How the job ended, where the queue showed that, and the queue's
        // reason word from the same reading.
        envelope.schedulerState = endState
        envelope.schedulerReason = endReason
        if foundNothingToEnd { envelope.changed = false }
        return envelope
    }

    /// The scheduler's word for a job that a stop ended.
    private static let cancelledState = "CANCELLED"

    private func controllerAdopt(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        guard let jobID = invocation.jobID else {
            throw ClusterCLIError.missingArgument(
                verb: invocation.verb, what: "--job-id <scheduler job id>")
        }
        // The records are read newest first by when their invocation
        // started. An adoption recorded while an `ensure` was still running
        // would stand in front of a job that `ensure` submitted after it,
        // and the site's controller would be read as the adopted one. With
        // the lock, every record that names a controller job is written in
        // the order the jobs were named.
        let lock = try lifecycleLock(site)
        defer { lock.release() }
        let configuration = configuration(invocation, site: site)
        // Probe the endpoint too when a forward already exists — adopting a job
        // whose endpoint answers as someone ELSE would attach this site to the
        // wrong server.
        let tunnelObservation = await tunnel.observe(
            site: site.profile,
            persistedPort: ClusterLifecycleInspector.persistedPort(for: site),
            targetHost: nil)
        let baseURL = ClusterLifecycleInspector.baseURL(
            for: site, tunnel: tunnelObservation)
        let outcome = await operations.adoptController(
            site: site.profile, configuration: configuration, jobID: jobID,
            endpointProbe: baseURL == nil ? nil : endpointProbe, baseURL: baseURL,
            token: secrets.token(forKey: site.tokenKey))
        guard outcome.verified else {
            // NOT recorded. A poisoned job id would make every later inspection
            // believe in a controller that does not exist.
            throw ClusterLifecycleError.controllerAdoptionUnverified(
                jobID: outcome.jobID,
                reason: outcome.refusalReason ?? "verification failed",
                atTheEndpoint: outcome.refusedAtTheEndpoint)
        }
        let written = record(
            site: site, target: .controllerRunning, step: .controllerStart,
            status: outcome.controller.schedulerState == "RUNNING"
                ? .succeeded : .awaitingScheduler,
            message: "adopted hand-started controller job \(outcome.jobID)",
            state: outcome.controller.schedulerState == "RUNNING" ? .ready : .pending,
            controllerJobID: outcome.jobID,
            // Adopted while it runs and this site's server answers: seen
            // serving, as `ensure` would record it.
            controllerServingJobID: Self.wasSeenServing(outcome) ? outcome.jobID : nil)
        // The record is the whole of what an adoption does, and it is what
        // an answer for a record that could not be saved tells its reader
        // to run. A save that failed was dropped, and the answer said
        // "recorded controller job N", so the record is read back.
        guard
            operationStore.record(siteID: site.id, operationID: written.operationID)?
                .controllerJobID == outcome.jobID
        else {
            throw ClusterLifecycleError.storeUnwritable(
                "the record of this adoption could not be saved, so these records do "
                    + "not name controller job \(outcome.jobID). Once the store is "
                    + "writable, and before `cluster ensure` is repeated, run "
                    + "`steerlab-cli cluster controller adopt --site \(site.id) --job-id "
                    + "\(outcome.jobID)` again: a repeat that does not know of the job "
                    + "may submit a second controller")
        }
        var envelope = self.envelope(
            invocation, site: site,
            state: outcome.controller.schedulerState == "RUNNING" ? .ready : .pending,
            message: "recorded controller job \(outcome.jobID) for \(site.displayName) — "
                + outcome.outcome.message,
            changed: true)
        envelope.schedulerJobID = outcome.jobID
        envelope.schedulerState = outcome.controller.schedulerState
        envelope.schedulerReason = outcome.queueReason
        envelope.layers = [
            .init(layer: "controller", state: outcome.controller.summary),
            .init(layer: "daemonHost", state: outcome.daemonHost.summary),
            .init(
                layer: "serverHTTP",
                state: outcome.serverHTTP?.summary ?? "not probed (no forward yet)"),
        ]
        if outcome.controller.schedulerState != "RUNNING" {
            envelope.retryAfterSeconds = 30
        }
        return envelope
    }

    /// The adopted job runs, and the endpoint that was probed answered as
    /// this site's server.
    private static func wasSeenServing(_ outcome: ClusterControllerAdoptionOutcome) -> Bool {
        guard case .running = outcome.controller,
            case .reachable = outcome.serverHTTP
        else { return false }
        return true
    }

    // MARK: tunnel

    /// Where the forward should point. Daemon-in-a-job forwards to the node the
    /// controller published, and ONLY when that record is current — a stale
    /// host file is not a target (§7.10).
    private func tunnelTargetHost(
        _ invocation: ClusterCLIInvocation, site: ClusterSiteRecord
    ) async -> (host: String?, daemonHost: ClusterDaemonHostObservation) {
        guard site.profile.topology == .daemonInJob else { return ("localhost", .notApplicable) }
        // Only where the controller runs is read here, so the accounting is
        // not asked how long an ended job ran.
        let daemonHost = await controllerObservation(
            invocation, site: site, askingTheAccounting: false
        ).daemonHost
        if case .current(let host) = daemonHost { return (host, daemonHost) }
        return (nil, daemonHost)
    }

    private func tunnelOpen(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let (targetHost, daemonHost) = await tunnelTargetHost(invocation, site: site)
        guard let targetHost else {
            var envelope = self.envelope(
                invocation, site: site, state: .degraded,
                message: "the controller has not published a usable node record "
                    + "(\(daemonHost.summary)) — there is nothing to forward to")
            envelope.retryAfterSeconds = 30
            envelope.nextAction = .init(
                verb: ClusterCLIVerb.controllerStatus.displayName)
            return envelope
        }
        let outcome = await tunnel.open(
            site: site.profile, targetHost: targetHost,
            persistedPort: ClusterLifecycleInspector.persistedPort(for: site))
        var isUp = false
        if case .up = outcome.observation { isUp = true }
        if isUp {
            record(
                site: site, target: .connected, step: .tunnelOpen,
                status: .succeeded, message: outcome.message, state: .ready,
                localPort: outcome.observation.localPort)
        }
        var envelope = self.envelope(
            invocation, site: site, state: isUp ? .ready : .degraded,
            message: outcome.message, changed: outcome.changed)
        envelope.layers = [.init(layer: "tunnel", state: outcome.observation.summary)]
        if let port = outcome.observation.localPort, isUp {
            envelope.endpoint = ClusterSiteProfile.localhostBaseURL(port: port)
                .absoluteString
        }
        // A port that another site's forward holds stays held however
        // long a caller waits: the message says what frees it, and there is
        // no interval.
        if !isUp, !outcome.heldByAnotherSitesForward { envelope.retryAfterSeconds = 15 }
        if isUp, let answered = outcome.notThisSitesServer {
            // The forward is up, so the state stays `ready`. What answers
            // behind it is not this site's server, and the forward was left
            // as it is: an advisory says so, with the verb that says what
            // answered and where to look.
            envelope.attach(
                notThisSitesServer: answered,
                behindTheForwardOn: outcome.observation.localPort, siteID: site.id)
        }
        if let act = outcome.appForward?.actInTheApp {
            // The port is the Mac app's, and its forward points somewhere
            // else. The state and the exit code are the ones this verb gives
            // any forward it could not open. What closes the forward is an
            // act in the app, and the next action says which. There is no
            // interval: a person has to act, and waiting changes nothing.
            envelope.retryAfterSeconds = nil
            envelope.nextAction = .init(
                verb: invocation.verb.displayName, requiresHuman: true,
                detail: act
                    + ". Then run `steerlab-cli cluster tunnel open --site \(site.id)` "
                    + "again.")
        }
        return envelope
    }

    private func tunnelStatus(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let observation = await tunnel.observe(
            site: site.profile,
            persistedPort: ClusterLifecycleInspector.persistedPort(for: site),
            targetHost: nil)
        let state: ClusterLifecycleState
        switch observation {
        case .up, .notApplicable: state = .ready
        case .absent: state = .planned
        case .stale, .conflicted: state = .degraded
        }
        var envelope = self.envelope(
            invocation, site: site, state: state,
            message: "tunnel: \(observation.summary)")
        envelope.layers = [.init(layer: "tunnel", state: observation.summary)]
        if case .up(let port) = observation {
            envelope.endpoint = ClusterSiteProfile.localhostBaseURL(port: port)
                .absoluteString
        }
        // A forward that died is opened again by a repeat of `ensure`. A
        // port that another site's forward holds (the one way an
        // observation reads `conflicted`) stays held however long a caller
        // waits, so it has no interval.
        if case .stale = observation { envelope.retryAfterSeconds = 15 }
        return envelope
    }

    /// What `tunnel close` and `disconnect` say of a port that another
    /// site's forward holds, where the cancel of this site's own forward
    /// removed nothing: this site had no forward there to close. Nil for
    /// every other observation.
    ///
    /// The cancel is still tried first. It names this site's exact forward
    /// on this site's own SSH session, so it removes nothing of another
    /// site's, and it closes this site's forward where the reading of whose
    /// the port is was wrong.
    private static func nothingOfThisSitesToClose(
        _ observation: ClusterTunnelObservation
    ) -> String? {
        guard case .conflicted(let port, let reason) = observation else { return nil }
        return "no forward of its own on 127.0.0.1:\(port) to close: the port is held "
            + "by \(reason), and that forward was left as it is"
    }

    private func tunnelClose(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let persisted = ClusterLifecycleInspector.persistedPort(for: site)
        let observation = await tunnel.observe(
            site: site.profile, persistedPort: persisted, targetHost: nil)
        guard let port = observation.localPort else {
            return envelope(
                invocation, site: site, state: .ready,
                message: "no forward is recorded for this site — nothing to close")
        }
        let (targetHost, _) = await tunnelTargetHost(invocation, site: site)
        // The controller may be gone; the cancel still has to name the exact
        // forward SteerLab installed, so fall back to the published host or the
        // login host's own localhost rather than guessing something else's.
        if let closeError = await tunnel.close(
            site: site.profile, localPort: port, targetHost: targetHost ?? "localhost")
        {
            if let nothing = Self.nothingOfThisSitesToClose(observation) {
                var envelope = self.envelope(
                    invocation, site: site, state: .ready,
                    message: "\(site.displayName) has \(nothing)")
                envelope.layers = [.init(layer: "tunnel", state: observation.summary)]
                return envelope
            }
            // A cancel that did not verifiably remove the listener is a
            // failure to report, never a success to log (§7.7): the live bug
            // was a "closed" claim over a forward that kept listening.
            var failure = self.envelope(
                invocation, site: site, state: .degraded, message: closeError)
            failure.layers = [.init(layer: "tunnel", state: "conflicted (\(port))")]
            failure.retryAfterSeconds = 15
            return failure
        }
        return envelope(
            invocation, site: site, state: .ready,
            message: "closed SteerLab's forward on 127.0.0.1:\(port)", changed: true)
    }

    // MARK: connect / disconnect

    private func connect(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        // `connect` IS `ensure --target connected` with no mutation authority:
        // the tunnel and the registration are the connect rung and need none,
        // and anything below that is missing stops at its own boundary rather
        // than being silently performed.
        // A step that ran and failed answers `failed` here as it does under
        // `ensure`, and its repair names this verb as the command to repeat.
        let result = try await coordinator(invocation, site: site).ensure(
            siteReference: site.id, target: .connected, permissions: [],
            entry: .connect)
        // There is no `--activate-in-app` any more, and nothing replaces it:
        // both clients read the same Sites registry, so a connection the CLI
        // established is already the app's too — activation stopped being a
        // separate step when the two stores became one.
        return ClusterCLIEnvelope.lifecycle(verb: invocation.verb, result: result)
    }

    private func disconnect(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let persisted = ClusterLifecycleInspector.persistedPort(for: site)
        let observation = await tunnel.observe(
            site: site.profile, persistedPort: persisted, targetHost: nil)
        var closeError: String?
        if let port = observation.localPort {
            let (targetHost, _) = await tunnelTargetHost(invocation, site: site)
            closeError = await tunnel.close(
                site: site.profile, localPort: port, targetHost: targetHost ?? "localhost")
        }
        // Clear the endpoint, keep the token: the bearer token is the USER's
        // credential for a server that is still there, and disconnecting a
        // tunnel is not a reason to throw it away. The registration is
        // cleared even when the cancel failed — a forward we could not remove
        // is the LAST thing to keep routing requests at.
        _ = try? repository.noteConnection(
            siteID: site.id, endpoint: nil, serverBuild: nil, now: now())
        if closeError != nil, let nothing = Self.nothingOfThisSitesToClose(observation) {
            // The port this site remembered is another site's forward's.
            // Forgetting it is the whole of this disconnect, and the site's
            // next forward opens on the site's own port.
            return envelope(
                invocation, site: site, state: .ready,
                message: "cleared \(site.displayName)'s registered endpoint (the "
                    + "Keychain token is untouched). The site had \(nothing)",
                changed: true)
        }
        if let closeError {
            var failure = self.envelope(
                invocation, site: site, state: .degraded,
                message: "cleared \(site.displayName)'s registered endpoint, but "
                    + closeError,
                changed: true)
            failure.retryAfterSeconds = 15
            return failure
        }
        return envelope(
            invocation, site: site, state: .ready,
            message: observation.localPort == nil
                ? "\(site.displayName) was not connected"
                : "closed the forward and cleared \(site.displayName)'s registered "
                    + "endpoint (the Keychain token is untouched)",
            changed: observation.localPort != nil)
    }

    // MARK: plan / ensure

    private func planVerb(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let result = try await coordinator(invocation, site: site).plan(
            siteReference: site.id, target: invocation.target,
            permissions: invocation.permissions)
        return ClusterCLIEnvelope.lifecycle(verb: invocation.verb, result: result)
    }

    private func ensureVerb(
        _ invocation: ClusterCLIInvocation
    ) async throws -> ClusterCLIEnvelope {
        let site = try resolveSite(invocation)
        let result = try await coordinator(invocation, site: site).ensure(
            siteReference: site.id, target: invocation.target,
            permissions: invocation.permissions)
        return ClusterCLIEnvelope.lifecycle(verb: invocation.verb, result: result)
    }

    // MARK: Shared shaping

    /// The envelope for a single extracted operation. A skip is reported as
    /// such rather than as success (the operations layer keeps them distinct on
    /// purpose — a silent skip is how a step gets believed).
    private func operationEnvelope(
        _ invocation: ClusterCLIInvocation, site: ClusterSiteRecord,
        step: ClusterLifecycleStep, target: ClusterLifecycleTarget,
        outcome: ClusterOperationOutcome,
        successState: ClusterLifecycleState = .ready,
        /// What a non-success means. Almost always `.failed`; bootstrap apply
        /// passes `.pending` for a job that is queued rather than broken, so
        /// the envelope does not report a healthy in-flight job as an error.
        failureState: ClusterLifecycleState = .failed
    ) -> ClusterCLIEnvelope {
        // A refusal that names itself as a request in the wrong shape (64) is
        // `blocked`, not `failed`: nothing was attempted.
        let refusedAsUsage = !outcome.succeeded && outcome.failureCode != nil
            && outcome.exitCode == 64 && failureState == .failed
        var envelope = self.envelope(
            invocation, site: site,
            state: outcome.succeeded
                ? successState : (refusedAsUsage ? .blocked : failureState),
            message: outcome.message,
            changed: outcome.succeeded && !outcome.wasSkipped)
        envelope.step = step.rawValue
        envelope.target = target.cliName
        if !outcome.succeeded, failureState == .failed {
            // A refusal with a name of its own keeps it, and its own repair;
            // any other failure is coded by the step that failed. `<id>` in a
            // repair written below the CLI is this site.
            envelope.error = .init(
                code: outcome.failureCode ?? "\(step.rawValue)Failed",
                reason: outcome.message,
                repairAction: outcome.repairAction?
                    .replacingOccurrences(of: "<id>", with: site.id)
                    ?? "inspect the failing layer with "
                    + "`cluster status --site \(site.id)`")
        }
        return envelope
    }
}

// MARK: - Redaction

extension ClusterCLIEnvelope {
    /// A shareable copy: usernames and home paths removed from every string
    /// field (plan §6.1). Structure and codes are untouched — a redacted report
    /// must still be diagnosable.
    ///
    /// `storageRoots` is `constraints.storageRoots` of the site's profile.
    /// Those folders, and the path each finding is about, are replaced whole
    /// wherever they occur: a site's storage is rarely under one of the four
    /// roots the general rule knows, and a validation finding quotes it.
    ///
    /// `bootstrapPrefix` is the folder whose `bin/steerlab-server` the
    /// validation ran. The validation's own sentences quote it, so it is
    /// replaced whole too, and so are the paths the environment-file block
    /// names: the file itself, where it points when it is a link, and the
    /// kept copy of a replaced file. A path that is none of these, and is
    /// under none of the four general roots, is not found and is not
    /// redacted.
    func redacted(
        storageRoots: [String: String] = [:], bootstrapPrefix: String? = nil
    ) -> ClusterCLIEnvelope {
        var copy = self
        var named: [(path: String, placeholder: String)] = []
        if let bootstrapPrefix {
            named.append((bootstrapPrefix, ClusterCLIRedaction.bootstrapPrefixPlaceholder))
        }
        if let file = environmentFile {
            if let linkTarget = file.linkTarget {
                named.append((linkTarget, ClusterCLIRedaction.linkTargetPlaceholder))
            }
            if let previousFile = file.previousFile {
                named.append((previousFile, ClusterCLIRedaction.previousFilePlaceholder))
            }
            named.append((file.path, ClusterCLIRedaction.environmentFilePathPlaceholder))
        }
        let sitePaths = ClusterCLIRedaction.sitePaths(
            storageRoots: storageRoots,
            findings: (advisoryDetails ?? []).compactMap { advisory in
                advisory.path.map { (code: advisory.code, path: $0) }
            },
            named: named)
        let redact: (String) -> String = {
            ClusterCLIRedaction.redact($0, sitePaths: sitePaths)
        }
        copy.message = redact(message)
        copy.siteName = siteName.map(redact)
        copy.endpoint = endpoint.map(redact)
        copy.serverBuild = serverBuild.map(redact)
        // The queue's reason is the scheduler's own text, and a site's
        // administrator can write it (a held job's reason can name an
        // account, or a file under a home folder).
        copy.schedulerReason = schedulerReason.map(redact)
        copy.logPath = logPath.map(redact)
        copy.logLines = logLines.map { $0.map(redact) }
        copy.errorLogPath = errorLogPath.map(redact)
        copy.errorLogLines = errorLogLines.map { $0.map(redact) }
        copy.outputPath = outputPath.map(redact)
        copy.command = command.map { $0.map(redact) }
        copy.planTranscript = planTranscript.map { $0.map(redact) }
        copy.blockers = blockers.map { $0.map(redact) }
        // A validation finding quotes paths on the site, which name the
        // account as surely as a home path does.
        copy.advisories = advisories.map { $0.map(redact) }
        copy.advisoryDetails = advisoryDetails.map {
            $0.map { advisory in
                var updated = advisory
                updated.message = redact(advisory.message)
                updated.repairAction = advisory.repairAction.map(redact)
                updated.path = advisory.path.map(redact)
                return updated
            }
        }
        // The environment-file block holds the site's own values (a storage
        // root, a cache folder, a quota command), which are exactly what a
        // pasted report gives away. A value that differs from the profile is
        // not one of the profile's declared paths, so no rule about paths
        // finds an account name in it, and a credential that masking did not
        // recognize would be published. So EVERY value is replaced by one
        // placeholder, masked or not, and the link's target and the kept
        // previous file are replaced whole. Names, profile fields, digests,
        // counts, `state`, `disposition`, and `cause` stay: they are what
        // makes the report diagnosable.
        copy.environmentFile = environmentFile.map { file in
            var updated = file
            updated.path = redact(file.path)
            updated.detail = file.detail.map(redact)
            updated.previousFile = file.previousFile.map { _ in
                ClusterCLIRedaction.previousFilePlaceholder
            }
            updated.linkTarget = file.linkTarget.map { _ in
                ClusterCLIRedaction.linkTargetPlaceholder
            }
            updated.onlyOnSite = file.onlyOnSite.map {
                var variable = $0
                variable.value = ClusterCLIRedaction.redactedValue
                return variable
            }
            updated.onlyInProfile = file.onlyInProfile.map {
                var variable = $0
                variable.value = ClusterCLIRedaction.redactedValue
                return variable
            }
            updated.changed = file.changed.map {
                var variable = $0
                variable.siteValue = ClusterCLIRedaction.redactedValue
                variable.profileValue = ClusterCLIRedaction.redactedValue
                return variable
            }
            return updated
        }
        copy.layers = layers.map {
            $0.map { Layer(layer: $0.layer, state: redact($0.state)) }
        }
        copy.plan = plan.map {
            $0.map { step in
                PlanStep(
                    step: step.step, reason: redact(step.reason), gating: step.gating,
                    satisfied: step.satisfied,
                    requiredPermissionFlags: step.requiredPermissionFlags)
            }
        }
        copy.sites = sites.map {
            $0.map { site in
                Site(
                    id: site.id, name: redact(site.name),
                    transport: redact(site.transport), topology: site.topology,
                    scheduler: site.scheduler,
                    lastEndpoint: site.lastEndpoint.map(redact),
                    lastServerBuild: site.lastServerBuild.map(redact),
                    tokenAvailable: site.tokenAvailable)
            }
        }
        copy.nextAction = nextAction.map {
            NextAction(
                verb: $0.verb, requiresHuman: $0.requiresHuman,
                missingPermissionFlags: $0.missingPermissionFlags,
                detail: $0.detail.map(redact))
        }
        copy.error = error.map {
            Failure(
                code: $0.code, reason: redact($0.reason),
                repairAction: redact($0.repairAction))
        }
        copy.operations = operations.map {
            $0.map { operation in
                var updated = operation
                updated.repairAction = operation.repairAction.map(redact)
                return updated
            }
        }
        return copy
    }
}
