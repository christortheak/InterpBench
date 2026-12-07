import Foundation

// =============================================================================
// The headless coordinator (CLUSTER-CLI-LIFECYCLE-PLAN §7.1).
//
// Composes the site repository, the inspector, the pure planner, the extracted
// provisioning operations, the tunnel controller, and the durable operation
// store into ONE idempotent entry point:
//
//     ensure(site:target:permissions:) -> ClusterLifecycleResult
//
// Contracts held here (all tested):
//   * inspect first, then execute ONLY permitted transitions;
//   * stop cleanly at the human-authentication and approval boundaries with a
//     typed state, never a half-done mutation;
//   * a queued scheduler job is `pending` forever if need be — repeating the
//     command polls it, and it never becomes a timeout failure;
//   * a step that ran and failed ends the invocation as `failed`, with the
//     step's own message, the code the single-step verb gives the same
//     failure, and a repair that ends with the command to repeat. It is
//     never answered from the plan made before the step, which would read
//     `planned` and point at a repeat;
//   * repeating at ready changes nothing (`changed: false`);
//   * existing scheduler jobs, forwards, and registrations are ADOPTED, never
//     re-created;
//   * a second process observes the in-flight operation instead of starting a
//     duplicate (the per-site lock);
//   * no credential enters a record, a result, or a log line.
//
// It is an actor: one site's lifecycle is a sequence, and the shared mutable
// state (the current operation record) must not be raced inside a process
// either.
// =============================================================================

public actor ClusterLifecycleCoordinator {

    private let repository: ClusterSiteRepository
    private let operationStore: ClusterOperationStore
    private let operations: ClusterProvisioningOperations
    private let inspector: ClusterLifecycleInspector
    private let tunnel: any ClusterTunnelControlling
    private let endpointProbe: any ClusterEndpointProbe
    private let authenticationLauncher: any ClusterAuthenticationLauncher
    private let secrets: any ClusterSecretStore
    private let configuration: ClusterProvisioningConfiguration
    private let now: @Sendable () -> Date

    public init(
        repository: ClusterSiteRepository,
        operationStore: ClusterOperationStore,
        operations: ClusterProvisioningOperations,
        inspector: ClusterLifecycleInspector,
        tunnel: any ClusterTunnelControlling,
        endpointProbe: any ClusterEndpointProbe = HTTPClusterEndpointProbe(),
        authenticationLauncher: any ClusterAuthenticationLauncher =
            TerminalAuthenticationLauncher(),
        secrets: any ClusterSecretStore = KeychainClusterSecretStore(),
        configuration: ClusterProvisioningConfiguration =
            ClusterProvisioningConfiguration(),
        now: @escaping @Sendable () -> Date = Date.init
    ) {
        self.repository = repository
        self.operationStore = operationStore
        self.operations = operations
        self.inspector = inspector
        self.tunnel = tunnel
        self.endpointProbe = endpointProbe
        self.authenticationLauncher = authenticationLauncher
        self.secrets = secrets
        self.configuration = configuration
        self.now = now
    }

    // MARK: Inspection

    /// Read-only: observe every layer and report it. Never mutates, never
    /// needs a permission, never takes the site lock.
    public func status(siteReference: String) async throws -> ClusterObservedState {
        let site = try resolve(siteReference)
        return await observe(site: site)
    }

    /// Observation + planning, with nothing executed (`cluster plan`).
    public func plan(
        siteReference: String,
        target: ClusterLifecycleTarget = .connected,
        permissions: ClusterLifecyclePermissions = []
    ) async throws -> ClusterLifecycleResult {
        let site = try resolve(siteReference)
        let observed = await observe(site: site)
        let plan = ClusterLifecyclePlanner.plan(
            site: site.profile, observed: observed, target: target,
            permissions: permissions)
        // A step `cluster ensure` would withhold is said here as `ensure`
        // would say it: a failure with its repair, and no next action that
        // points at `cluster ensure`. It is said where `ensure` would say
        // it: the step is the plan's next one, or stands behind a validation
        // this process has not run (a process of its own does not remember
        // one, and `ensure` runs it on its way). Where another step comes
        // first, the answer is that step's, as `ensure`'s is.
        let withheldStep = plan.withheld(validation: observed.profileValidation)
        let withheld = withheldStep.map { step in
            var failure = withheldOverAJobThatEndedBeforeServing(
                step, site: site, observed: observed, submittedHere: false)
            if plan.next?.step != step.step {
                failure.message += Self.afterAValidationThatHasNotBeenRun
            }
            return failure
        }
        return result(
            operationID: ClusterOperationStore.newOperationID(now: now()),
            site: site, target: target, observed: observed, plan: plan,
            permissions: permissions, changed: false,
            step: withheldStep?.step,
            failure: withheld.map {
                $0.asResultFailure(
                    site: site,
                    again: Entry.ensure.command(
                        site: site, target: target, permissions: permissions),
                    submitsAJob: ClusterProvisioningOperations
                        .looksForAPendingBootstrapJob(configuration))
            })
    }

    /// What a verb that only reports adds to the answer for a withheld step
    /// that stands behind a validation it did not run.
    static let afterAValidationThatHasNotBeenRun =
        "; `cluster ensure` validates the site profile first, and gives this answer "
        + "where that passes"

    /// What an answer for another step adds where a step `cluster ensure`
    /// withholds stands behind it: taking the step that is named does not
    /// bring the target within `ensure`'s reach.
    static func behindThatStep(_ withheld: ClusterLifecycleTransition) -> String {
        "; behind that step, \(withheld.reason)"
    }

    // MARK: Ensure

    /// The command line that reached `ensure`. A failure's repair ends with
    /// the command to repeat, and that is the one that was typed.
    public enum Entry: Sendable {
        /// `cluster ensure --site <id> --target <target>` and its permissions.
        case ensure
        /// `cluster connect --site <id>`, which is `ensure --target connected`
        /// with no permission.
        case connect

        func command(
            site: ClusterSiteRecord, target: ClusterLifecycleTarget,
            permissions: ClusterLifecyclePermissions
        ) -> String {
            switch self {
            case .ensure:
                (["steerlab-cli cluster ensure --site \(site.id)",
                    "--target \(target.cliName)"] + permissions.flags)
                    .joined(separator: " ")
            case .connect:
                "steerlab-cli cluster connect --site \(site.id)"
            }
        }

        /// The verb as an envelope names it, for a next action that is
        /// "repeat this command".
        var verb: String {
            switch self {
            case .ensure: "cluster ensure"
            case .connect: "cluster connect"
            }
        }
    }

    /// Execute the permitted missing transitions, in ladder order, stopping at
    /// the first boundary the caller has not authorized, at the first wait,
    /// or at the first step that ran and failed. A step that failed ends the
    /// invocation as `failed`, with the step's own message, code, and repair.
    public func ensure(
        siteReference: String,
        target: ClusterLifecycleTarget = .connected,
        permissions: ClusterLifecyclePermissions = [],
        entry: Entry = .ensure
    ) async throws -> ClusterLifecycleResult {
        let site = try resolve(siteReference)

        // A second caller OBSERVES; it never starts a duplicate.
        guard let lock = try operationStore.acquireLock(siteID: site.id) else {
            // Named only where a record shows it running: the newest
            // unfinished record can be an operation that ended waiting
            // days ago, and the lock's holder can be a verb that records
            // nothing until it ends.
            throw ClusterLifecycleError.operationInProgress(
                siteID: site.id,
                operationID: operationStore.operationHoldingTheLock(forSite: site.id)?
                    .operationID)
        }
        defer { lock.release() }

        var record = ClusterOperationRecord(
            operationID: ClusterOperationStore.newOperationID(now: now()),
            siteID: site.id,
            siteProfileHash: site.profileHash,
            target: target,
            authorizedMutations: permissions.identifiers,
            state: .running,
            startedAt: now(),
            updatedAt: now())
        // Refused here, before anything is spent, where the record cannot be
        // written: every later judgement of this site reads these records,
        // and a job that is submitted and not recorded is one that a repeat
        // does not know of.
        try save(record, site: site)

        var currentSite = site
        var changed = false
        var lastStep: ClusterLifecycleStep?

        // Bounded: each pass must make progress, and every transition is
        // executed at most once per invocation. Without the bound a
        // mis-observed layer could loop forever re-running a mutation.
        var executed: Set<ClusterLifecycleStep> = []
        var observed = await observe(site: currentSite)
        var plan = ClusterLifecyclePlanner.plan(
            site: currentSite.profile, observed: observed, target: target,
            permissions: permissions)
        // What a step has to put in front of the caller: its failure, its
        // own answer where it stopped without failing, or, for
        // `bootstrapApply`, whose job it followed. See `result`.
        var stepFailure: StepFailure?
        var stepStop: StepStop?
        var followedJobNote: String?

        while let next = plan.next {
            // Boundaries: stop cleanly, with the state that names what the
            // caller must do.
            if next.gating.requiresHumanAuthentication {
                if permissions.contains(.openAuthTerminal) {
                    let opened = await authenticationLauncher
                        .openAuthenticationTerminal(for: currentSite.profile)
                    record.note(
                        step: .authenticate,
                        status: opened ? .running : .failed,
                        message: opened
                            ? "opened a visible Terminal for authentication"
                            : "could not open Terminal — run the printed command yourself",
                        now: now())
                    changed = changed || opened
                }
                lastStep = next.step
                break
            }
            if next.gating.isWithheld, !(executed.contains(next.step) && lastStep == next.step) {
                // A controller job that ended before serving, and not one
                // this invocation has just submitted (that one is read a
                // second time below, like any step that is asked for again).
                // `ensure` submits nothing over it, with any permission: a
                // new job would most likely end the same way, and a caller
                // that repeats this command would spend one on every repeat.
                // The answer is a failure that says where the job's output
                // is, and that a person starts the next one.
                let withheld = withheldOverAJobThatEndedBeforeServing(
                    next, site: currentSite, observed: observed,
                    submittedHere: executed.contains(next.step))
                if !executed.contains(next.step) {
                    // The step was not taken, and the record says so, with
                    // the reason. (One that ran earlier in this invocation
                    // keeps what it recorded of its own run.)
                    record.note(
                        step: next.step, status: .skipped, message: withheld.message,
                        now: now())
                }
                stepFailure = withheld
                lastStep = next.step
                break
            }
            if !next.isPermitted(by: permissions) { lastStep = next.step; break }
            if next.step == .controllerWait { lastStep = next.step; break }
            // The step to take: the plan's next one, unless it already ran in
            // this invocation. A step is never run twice.
            var step = next.step
            if !executed.insert(step).inserted {
                // The transition ran and the layer still is not satisfied:
                // report the honest state rather than looping.
                guard lastStep == step else {
                    // It ran earlier, with other steps since: the plan's
                    // answer.
                    lastStep = step
                    break
                }
                // It is the step that just ran, and it reported success (one
                // that did not has already ended the loop). The plan alone
                // would answer `planned`, exit 0, and say nothing of the step
                // having run.
                if let onward = registrationBehindAForwardThatIsNotAtFault(
                    next, observed: observed, plan: plan, executed: executed)
                {
                    // The forward step reported the forward good, and is
                    // asked for again because what answers behind the forward
                    // is not this site's server. Opening the forward again
                    // cannot change that. The registration's answer is the
                    // one that is true of this: a failure that says what
                    // answered. It is made from what the observation kept,
                    // and the endpoint is not asked again or shown a token.
                    step = onward
                    executed.insert(step)
                } else {
                    // For most steps this is a wait. For the two whose every
                    // run costs a scheduler job (or a whole bootstrap) it is
                    // a failure: an interval tells an unattended caller to
                    // repeat, and each repeat would spend another job for as
                    // long as the layer stays as it is. A person looks first.
                    if Self.spendsAJobOnEveryRun(step) {
                        // The view of the site can be late: a queue that does
                        // not show yet the job it has just taken, or a file a
                        // compute node wrote that the login node does not
                        // show yet. A read costs nothing, and a failure that
                        // is not one costs a person's look, so the site is
                        // read once more, after a short pause, before the
                        // failure is given.
                        let pause = Self.lateViewPause(
                            pollDelay: operations.bootstrapPollDelay)
                        if pause > .zero { try? await Task.sleep(for: pause) }
                        observed = await observe(site: currentSite)
                        plan = ClusterLifecyclePlanner.plan(
                            site: currentSite.profile, observed: observed, target: target,
                            permissions: permissions)
                        guard let asked = plan.next, asked.step == step else {
                            // The site now shows what the step did: the
                            // invocation goes on as the plan says.
                            continue
                        }
                        stepFailure = askedForAgainAfterAJob(
                            asked, site: currentSite, observed: observed, record: record,
                            followedJobNote: followedJobNote)
                    } else {
                        stepStop = askedForAgain(next, site: currentSite, observed: observed)
                    }
                    break
                }
            }

            let outcome = await execute(
                step, site: currentSite, observed: observed, record: &record)
            changed = changed || outcome.changed
            lastStep = step
            if let updated = outcome.site { currentSite = updated }
            // What the step did is recorded before anything else is done. A
            // save that fails here ends the invocation, and its answer names
            // a job the step submitted.
            try save(record, site: currentSite)
            if let note = outcome.followedJobNote { followedJobNote = note }
            if !outcome.succeeded {
                // A step that ran and failed ends the invocation as a
                // failure, with the step's own words. The plan was made
                // before the step, so the plan alone would answer `planned`,
                // exit 0, with the reason the step was needed and the next
                // action `cluster ensure`: a push whose rsync failed read as
                // "no server payload is deployed at this site", and a caller
                // that did as it was told repeated the failure for good (or,
                // for a bootstrap, submitted one more job on every repeat).
                //
                // A step that did not succeed and reached no failure is a
                // wait (a bootstrap job still pending, a token that is not
                // on the site yet), and answers as the plan does, unless the
                // step has an answer of its own for where it stopped.
                stepFailure = outcome.failure
                stepStop = outcome.stop
                // A validation that ran and did not pass is a fact about the
                // site, and the result has to carry it (public issue #19):
                // the layer, and each finding with its repair. Without this
                // the result kept the observation made BEFORE the step. No
                // new remote command: the answer is the one the step just
                // recorded.
                if step == .validate,
                    recordedValidationProfileHash == currentSite.profileHash
                {
                    observed.profileValidation = recordedValidation
                    plan = ClusterLifecyclePlanner.plan(
                        site: currentSite.profile, observed: observed, target: target,
                        permissions: permissions)
                }
                break
            }

            observed = await observe(site: currentSite)
            plan = ClusterLifecyclePlanner.plan(
                site: currentSite.profile, observed: observed, target: target,
                permissions: permissions)
        }

        let again = entry.command(
            site: currentSite, target: target, permissions: permissions)
        let final = result(
            operationID: record.operationID, site: currentSite, target: target,
            observed: observed, plan: plan, permissions: permissions,
            changed: changed, step: lastStep,
            failure: stepFailure.map {
                $0.asResultFailure(
                    site: currentSite, again: again,
                    submitsAJob: ClusterProvisioningOperations
                        .looksForAPendingBootstrapJob(configuration))
            },
            stop: stepStop.map { $0.answer(verb: entry.verb, again: again) },
            followedJobNote: followedJobNote)
        record.state = final.state
        record.controllerJobID = observed.controller.jobID ?? record.controllerJobID
        // A job that runs while this site's server answers has got past its
        // startup. The record says so, and a later invocation that finds the
        // job gone does not take it for one that ended before serving.
        if case .running(let jobID) = observed.controller,
            case .reachable = observed.serverHTTP
        {
            record.controllerServingJobID = jobID
        }
        // How the job ended, in the scheduler's word: the one the queue
        // shows now, or the one an earlier record kept, which this record
        // then keeps too. A queue forgets an ended job after some minutes,
        // and a later invocation then judges the job by what was seen. A
        // word that is not an end (a job the queue shows as suspended, say)
        // is not recorded as one.
        switch observed.controller {
        case .failed(let jobID, let state), .endedBeforeServing(let jobID, let state?):
            if ClusterProvisioningOperations.endStates.contains(state) {
                record.controllerEndedJobID = jobID
                record.controllerEndedState = state
            }
        case .absent, .pending, .running, .present, .endedBeforeServing, .unknown,
            .notApplicable:
            break
        }
        // How long that job ran, where the accounting said. A job's run
        // time does not change once it has ended, so the record keeps it
        // with the end word, and a later invocation does not ask again.
        if let runTime = observed.controllerRunTime, let seconds = runTime.seconds,
            ClusterProvisioningOperations.endStates.contains(runTime.endState)
        {
            record.controllerEndedJobID = runTime.jobID
            record.controllerEndedState = runTime.endState
            record.controllerEndedRunSeconds = seconds
        }
        record.lastDaemonHost = observed.daemonHost.host
        record.lastServerBuild = observed.serverHTTP.serverBuild
        record.localPort = observed.tunnel.localPort
        record.tokenAvailable = observed.bearerToken.isAvailable
        record.tokenSource = observed.bearerToken.isAvailable ? "keychain" : nil
        record.updatedAt = now()
        if final.state == .failed || final.state == .blocked {
            // A step's own failure keeps its own code and its own repair.
            record.failureCode = final.failure?.code ?? final.state.rawValue
            record.repairAction =
                final.failure?.repairAction ?? final.nextAction?.detail ?? final.message
        }
        try save(record, site: currentSite)
        return final
    }

    /// Save the operation's record. A save that fails is the invocation's
    /// answer (`storeUnwritable`), and it names the jobs the record was to
    /// keep: a controller job or a bootstrap job that is submitted and not
    /// recorded is one that a repeat does not know of, and a repeat would
    /// submit another. These saves ignored a failure, so a record that
    /// could not be written after a submission was lost in silence.
    private func save(_ record: ClusterOperationRecord, site: ClusterSiteRecord) throws {
        do {
            try operationStore.save(record)
        } catch {
            var detail: String
            if case ClusterLifecycleError.storeUnwritable(let inner) = error {
                detail = inner
            } else {
                detail = error.localizedDescription
            }
            detail += Self.whatTheRecordWasToKeep(
                controllerJobID: record.controllerJobID,
                bootstrapJobID: record.bootstrapJobID, siteID: site.id)
            throw ClusterLifecycleError.storeUnwritable(detail)
        }
    }

    /// The end of the answer for a record that could not be saved: the jobs
    /// it names, and what to do about each before the command is repeated.
    static func whatTheRecordWasToKeep(
        controllerJobID: String?, bootstrapJobID: String?, siteID: String
    ) -> String {
        var words = ""
        if let controllerJobID {
            words += "; the record that could not be saved names controller job "
                + "\(controllerJobID). Once the store is writable, and before "
                + "`cluster ensure` is repeated, see whether these records name the "
                + "job (`steerlab-cli cluster controller status --site \(siteID)`), and "
                + "where they do not, record it with `steerlab-cli cluster controller "
                + "adopt --site \(siteID) --job-id \(controllerJobID)`: a repeat that "
                + "does not know of the job may submit a second controller"
        }
        if let bootstrapJobID {
            words += "; the record that could not be saved names bootstrap job "
                + "\(bootstrapJobID). Look for that job in the site's queue before "
                + "`cluster ensure` or `cluster bootstrap apply` is repeated: a repeat "
                + "that does not know of the job submits another"
        }
        return words
    }

    // MARK: Transition execution

    private struct ExecutionOutcome {
        var succeeded: Bool
        var changed: Bool
        var site: ClusterSiteRecord?
        /// The step ran and reached a failure. Nil for a step that succeeded,
        /// and for one that did not succeed and did not fail either: a
        /// bootstrap job that is still pending, a token that could not be
        /// read from the site yet, a forward with nothing to point at yet.
        /// Those are waits, and they answer as the plan does.
        var failure: StepFailure?
        /// The step did not succeed, did not fail, and has an answer of its
        /// own for where it stopped: an act only a person can take, or a
        /// wait with its own interval. Nil for the waits that answer as the
        /// plan does.
        var stop: StepStop?
        /// The `bootstrapApply` step followed, to success, a job this
        /// invocation's plan did not submit: the step's own message, which
        /// says whose result it is.
        var followedJobNote: String?

        init(
            succeeded: Bool, changed: Bool, site: ClusterSiteRecord? = nil,
            failure: StepFailure? = nil, stop: StepStop? = nil,
            followedJobNote: String? = nil
        ) {
            self.succeeded = succeeded
            self.changed = changed
            self.site = site
            self.failure = failure
            self.stop = stop
            self.followedJobNote = followedJobNote
        }
    }

    /// Where a step stopped without failing, in the step's own words, where
    /// the plan's words would not be true of it. The plan was made before
    /// the step ran, and would answer `planned`, exit 0, "repeat this".
    struct StepStop {
        /// `needsHumanAuthentication` for an act only a person can take, or
        /// `degraded` for a wait.
        var state: ClusterLifecycleState
        var message: String
        /// How long to wait before a repeat. Nil where nothing changes by
        /// waiting.
        var retryAfterSeconds: Int?
        var requiresHuman = false
        /// What the next action says: the act to take, or what to look at
        /// if a repeat answers the same. It is given the command to repeat.
        var detail: (_ again: String) -> String

        /// The answer as `result` carries it. The next action is always
        /// "repeat the command that was typed".
        fileprivate func answer(verb: String, again: String) -> StopAnswer {
            StopAnswer(
                state: state, message: message, retryAfterSeconds: retryAfterSeconds,
                nextAction: .init(
                    verb: verb, requiresHuman: requiresHuman, detail: detail(again)))
        }
    }

    /// A `StepStop` with its command filled in.
    fileprivate struct StopAnswer {
        var state: ClusterLifecycleState
        var message: String
        var retryAfterSeconds: Int?
        var nextAction: ClusterLifecycleResult.NextAction
    }

    /// The code of a step that failed without a code of its own. It is the
    /// one the single-step verb gives the same failure (`cluster push`
    /// answers `pushCodeFailed`, `cluster validate` answers `validateFailed`),
    /// so a caller matches one code whichever command ran the step.
    static func failedCode(for step: ClusterLifecycleStep) -> String {
        "\(step.rawValue)Failed"
    }

    /// The code of a bootstrap apply that failed without a code of its own,
    /// the same one `cluster bootstrap apply` gives it.
    static let bootstrapApplyFailedCode = failedCode(for: .bootstrapApply)

    /// What the repair of a failed validation says to do first, where a
    /// failed check names a repair: the same words `cluster validate` uses.
    static let carryOutEachFailuresRepair =
        "carry out the repair of each failure listed in advisoryDetails "
        + "(printed as ADVISORY lines without --json)"

    /// What repeating the command does for `step`: the end of a sentence
    /// that begins "which".
    private static func whatARepeatDoes(
        for step: ClusterLifecycleStep, site: ClusterSiteRecord, submitsAJob: Bool
    ) -> String {
        switch step {
        case .pushCode:
            "pushes the server payload again"
        case .bootstrapPlan:
            "makes the bootstrap plan again, a dry run that changes nothing on the site"
        case .bootstrapApply:
            (submitsAJob ? "submits a new bootstrap job" : "runs the bootstrap again")
                + " where the site still has no bootstrapped environment"
        case .validate:
            "runs the validation again"
        case .controllerStart:
            "submits a controller job again where none is recorded as running or "
                + "queued for the site, and the last one recorded did not end before "
                + "serving"
        case .tunnelOpen:
            "opens the forward again"
        case .registerConnection:
            site.profile.isSSHTransport
                ? "reads the token from the site again and verifies the endpoint with it"
                : "verifies the endpoint again"
        case .authenticate, .controllerWait:
            "takes the step again"
        }
    }

    /// A step ran in this invocation and reported success, and the plan made
    /// from the observation after it asks for the same step again. The step
    /// is not run twice in one invocation.
    ///
    /// The layer may not show yet what the step did (a server that is still
    /// starting behind a forward that was just opened), so this is a wait:
    /// `degraded`, exit 13, with an interval. The message names the step,
    /// the plan's reason for asking again, and the step's layer with what it
    /// reads now. The next action says that a repeat runs the step again,
    /// and what that does.
    private func askedForAgain(
        _ next: ClusterLifecycleTransition, site: ClusterSiteRecord,
        observed: ClusterObservedState
    ) -> StepStop {
        let step = next.step
        let layer = failingLayer(for: step)
        let repeats = Self.whatARepeatDoes(
            for: step, site: site,
            submitsAJob: ClusterProvisioningOperations
                .looksForAPendingBootstrapJob(configuration))
        if step == .tunnelOpen, case .up = observed.tunnel,
            case .unreachable(let reason) = observed.serverHTTP
        {
            // The forward is up, and the step did what it reports. What is
            // not there yet is the server behind it, so the layer that says
            // why is `serverHTTP`, with its reason, and not `tunnel`, which
            // reads `up`.
            let lookAt = Self.whereTheServerIsLookedAt(site: site)
            return StepStop(
                state: .degraded,
                message: "the \(step.rawValue) step ran in this invocation and reported "
                    + "success, and the plan made after it asks for the same step "
                    + "again: \(next.reason) [serverHTTP: unreachable (\(reason))]",
                retryAfterSeconds: 15,
                detail: { again in
                    "Run `\(again)` again. A repeat runs the \(step.rawValue) step "
                        + "again, which \(repeats). The forward is up, and the server "
                        + "behind it does not answer yet. Where a repeat keeps "
                        + "answering this, look at \(lookAt)."
                })
        }
        return StepStop(
            state: .degraded,
            message: askedForAgainSentence(next, observed: observed, job: nil),
            retryAfterSeconds: 15,
            detail: { again in
                "Run `\(again)` again. A repeat runs the \(step.rawValue) step again, "
                    + "which \(repeats). Where a repeat keeps answering this, the step "
                    + "reports a success that the `\(layer)` layer does not show: read "
                    + "the layer with `steerlab-cli cluster status --site \(site.id)`."
            })
    }

    /// The registration step, where it is the step to take in place of a
    /// forward step that is asked for again and is not at fault.
    ///
    /// That is: the step asked for again is `tunnelOpen`, the forward reads
    /// `up`, what answers behind it was sorted as something else that
    /// answered (waiting does not change it, `ClusterEndpointProbeFailure`),
    /// and the registration has not run in this invocation and is still to
    /// do. Nil in every other case, and then the forward step's own answer
    /// stands.
    private func registrationBehindAForwardThatIsNotAtFault(
        _ next: ClusterLifecycleTransition, observed: ClusterObservedState,
        plan: ClusterLifecyclePlan, executed: Set<ClusterLifecycleStep>
    ) -> ClusterLifecycleStep? {
        guard next.step == .tunnelOpen, case .up = observed.tunnel,
            case .identityMismatch = observed.serverHTTP,
            !executed.contains(.registerConnection),
            plan.remaining.contains(where: { $0.step == .registerConnection })
        else { return nil }
        return .registerConnection
    }

    /// The sentence both answers of a step that is asked for again begin
    /// with: the step, the job it ran as where there is one, the plan's
    /// reason for asking again, and the step's layer with what it reads now.
    private func askedForAgainSentence(
        _ next: ClusterLifecycleTransition, observed: ClusterObservedState, job: String?
    ) -> String {
        let layer = failingLayer(for: next.step)
        let reads = observed.layerSummaries.first { $0.layer == layer }?.state
            ?? "not reported"
        return "the \(next.step.rawValue) step ran in this invocation and reported "
            + "success\(job.map { " (\($0))" } ?? ""), and the plan made after it asks "
            + "for the same step again: \(next.reason) [\(layer): \(reads)]"
    }

    /// The two steps whose every run spends a scheduler job, or a whole
    /// bootstrap: the bootstrap apply and the controller submission.
    private static func spendsAJobOnEveryRun(_ step: ClusterLifecycleStep) -> Bool {
        step == .bootstrapApply || step == .controllerStart
    }

    /// The most the site's second reading waits, where a step that spends a
    /// job reported success and the site does not show its result.
    static let longestLateViewPause = Duration.seconds(3)

    /// How long to wait before that second reading: the cadence the
    /// operations already poll a job at (`pollDelay`), and three seconds at
    /// most. The cadence is the one pause this lifecycle has, and tests set
    /// it to zero.
    static func lateViewPause(pollDelay: Duration) -> Duration {
        min(pollDelay, longestLateViewPause)
    }

    /// The same sequence, for a step whose every run spends a job: a failure,
    /// not a wait.
    ///
    /// The step reported success, and the site does not show its result,
    /// read twice: once after the step, and once more after a short pause
    /// (`lateViewPause`), because the view of a site can be late. A
    /// repeat would run the step again, which is one more bootstrap job (or
    /// one more bootstrap on the SSH host), or one more controller job, for
    /// every repeat, for as long as the layer stays as it is. An interval
    /// would tell an unattended caller to do exactly that. So the answer is
    /// `failed`, under the step's own code, with no interval, and a repair
    /// that begins with a look at the layer.
    ///
    /// The repair, in order: read the layer; where it now shows the step's
    /// result, a repeat goes on from there and does not run the step; where
    /// it does not, find out why first, and where to look; then the command
    /// to repeat, what a repeat does, and what it costs.
    private func askedForAgainAfterAJob(
        _ next: ClusterLifecycleTransition, site: ClusterSiteRecord,
        observed: ClusterObservedState, record: ClusterOperationRecord,
        followedJobNote: String?
    ) -> StepFailure {
        let step = next.step
        let layer = failingLayer(for: step)
        let status = "`steerlab-cli cluster status --site \(site.id)`"
        let readTheLayer = "Read the `\(layer)` layer first, with \(status). Where it now "
            + "shows the step's result, a repeat goes on from there and does not run the "
            + "step. Where it does not, find out why before a repeat, because a repeat "

        let job: String?
        let whereToLook: String
        let afterARepeat: String
        var wholeRepair: (@Sendable (String) -> String)?
        if step == .controllerStart, next.gating.isWithheld {
            // The job ended before serving, or the queue does not show it. A
            // repeat submits nothing to replace such a job, so the usual
            // shape (find out why, then a repeat, which runs the step again)
            // is not this repair, and its two parts are left empty: a person
            // starts the next controller.
            let jobID = record.controllerJobID
            job = jobID.map { "controller job \($0)" }
            // Whether the queue shows the job at all. Where it does not,
            // two readings a few seconds after the submission are all there
            // is, and a queue that is late is likelier than a job that came
            // and went: the first thing is another reading, after a minute.
            let isShown = !Self.theQueueDoesNotShowTheJob(observed.controller)
            let startedByAPerson = Self.theNextControllerIsStartedByAPerson(
                job: job ?? "the controller job", siteID: site.id,
                howItEndedIsKnown: isShown)
            let readFirst = isShown
                ? "Read the `\(layer)` layer first, with \(status). Where it now shows "
                    + "the job queued or running, a repeat goes on from there and "
                    + "submits nothing. Where it does not, the job ended before "
                    + "serving, and a repeat submits no controller job to replace it. "
                : "The queue may only be late in showing the job. Read the `\(layer)` "
                    + "layer again after a minute, with \(status). Where it then shows "
                    + "the job queued or running, a repeat goes on from there and "
                    + "submits nothing. Where it still does not show the job, the job "
                    + "ended before serving, and a repeat submits no controller job to "
                    + "replace it. "
            wholeRepair = { again in
                readFirst + startedByAPerson + " After that, `\(again)`, with any "
                    + "other option this invocation was given, goes on from the job "
                    + "that is then queued or running."
            }
            whereToLook = ""
            afterARepeat = ""
        } else if step == .controllerStart {
            let jobID = record.controllerJobID
            job = jobID.map { "controller job \($0)" }
            // Something outside ended the job. Had the site's accounting
            // said that it ran for moments, the step would be withheld
            // (above), and had it not shown the job yet, the plan would be
            // a wait. So a repeat submits another job, and where that is
            // because the accounting's answer could not be read, the repair
            // says so.
            var unread = ""
            if let runTime = observed.controllerRunTime, runTime.jobID == jobID,
                case .unreadable = runTime.reading
            {
                unread = ". How long the job ran could not be read from the site's "
                    + "accounting, so it is not known whether it was ended at startup"
            }
            whereToLook = "submits another controller job: `steerlab-cli cluster "
                + "controller logs --site \(site.id)` shows what "
                + (job ?? "the controller job") + " wrote" + unread
            afterARepeat = "A repeat before the cause is corrected submits another "
                + "controller job, which leaves the queue as this one did."
        } else if let jobID = record.bootstrapJobID {
            job = "bootstrap job \(jobID)"
            // The helper names the job's log after its status file.
            let statusFile = record.bootstrapStatusFile
            let log = statusFile.flatMap {
                $0.hasSuffix(".status") ? String($0.dropLast(".status".count)) + ".log" : nil
            }
            whereToLook = "submits another bootstrap job: look at the log of bootstrap "
                + "job \(jobID) on the site"
                + (log.map { " (`\($0)`)" } ?? ", in the site's workspace folder")
                + (statusFile.map { ", and at its status file (`\($0)`)" } ?? "")
            afterARepeat = "A repeat before the cause is corrected submits another "
                + "bootstrap job and ends the same way."
        } else {
            // The bootstrap ran on the SSH host: there is no job and no log.
            job = nil
            let envFile = ClusterLifecycleInspector.envFile(for: configuration)
            whereToLook = "runs the bootstrap again: look at the `environmentFile` layer "
                + "beside it, and at the file itself on the site (`\(envFile)`)"
            afterARepeat = "A repeat before the cause is corrected runs the bootstrap "
                + "again and ends the same way."
        }

        var message = askedForAgainSentence(next, observed: observed, job: job)
        if step == .controllerStart, next.gating.isWithheld,
            Self.theQueueDoesNotShowTheJob(observed.controller)
        {
            // The plan's reason for this step is about a job found on a
            // later day: that too little time has passed for it to have run
            // to its limit, and that a person starts the next one. Of a job
            // submitted seconds ago, what is known is less, and is said
            // plainly: the queue has not shown it.
            message = "the \(step.rawValue) step ran in this invocation and reported "
                + "success\(job.map { " (\($0))" } ?? ""), and the queue has not shown "
                + "that job at either of two readings since "
                + "[\(layer): \(observed.controller.summary)]"
        }
        if step == .controllerStart, Self.theQueueDoesNotShowTheJob(observed.controller) {
            // The queue was read twice after the submission and showed no
            // job either time. A queue goes on showing a job that has ended
            // for some minutes, so a job it does not show at all is more
            // likely one it does not show yet than one that came and went.
            // The message says so, and the repair's first sentence, to read
            // the layer, is then the plain next thing to do.
            message += "; the queue may not show "
                + (record.controllerJobID.map { "job \($0)" } ?? "the job") + " yet"
        }
        // The job the bootstrap step followed to success was not this
        // invocation's plan's: the answer still says whose result it is.
        // (The note is about the bootstrap, and is not said of a controller
        // submission that came later in the same invocation.)
        if step == .bootstrapApply, let followedJobNote {
            message += Self.followedJobSentence(followedJobNote)
        }
        return StepFailure(
            step: step, code: Self.failedCode(for: step), message: message,
            repair: readTheLayer + whereToLook, afterARepeat: afterARepeat,
            wholeRepair: wholeRepair)
    }

    /// The middle of both repairs for a controller job that ended before
    /// serving: who starts the next controller, and how.
    ///
    /// It is written about the person and the agent, and not as steps for
    /// whoever reads it. The exit code cannot say that the step is a
    /// person's: `10` is the SSH sign-in or a credential, and this is
    /// neither. An agent is told to follow a repair, and one that followed
    /// three imperatives to the letter would read the log, start a
    /// controller, and repeat, and spend a job on every round without anyone
    /// having looked. So the agent's part is said first, and is to stop.
    ///
    /// `howItEndedIsKnown`: the scheduler's word for how the job ended is in
    /// the answer. Where the queue does not show the job, no cause is known
    /// yet, and the job may have been ended from outside.
    static func theNextControllerIsStartedByAPerson(
        job: String, siteID: String, howItEndedIsKnown: Bool
    ) -> String {
        "Starting the next controller is a person's decision. An agent stops here, "
            + "and shows the person this answer and what `steerlab-cli cluster "
            + "controller logs --site \(siteID)` prints, which is the end of what "
            + "\(job) wrote to its output file and to its error file. The person "
            + (howItEndedIsKnown
                ? "corrects the cause on the site or in the site profile"
                : "finds out how the job ended (the site's accounting, or the files "
                    + "the job wrote), corrects the cause where there is one")
            + ", and starts a controller with `steerlab-cli cluster controller start "
            + "--site \(siteID)`, which submits one controller job. Where a "
            + "controller for this site is already running that these records do "
            + "not name, the person records it with `steerlab-cli cluster controller "
            + "adopt --site \(siteID) --job-id <job id>` instead, and starts none."
    }

    /// The queue answered, and does not show the controller job: `absent`,
    /// or a job that is read as ended before serving for that reason alone.
    private static func theQueueDoesNotShowTheJob(
        _ controller: ClusterControllerObservation
    ) -> Bool {
        switch controller {
        case .absent, .endedBeforeServing(_, nil): true
        case .endedBeforeServing, .pending, .running, .present, .failed, .unknown,
            .notApplicable:
            false
        }
    }

    /// The code of the answer that withholds a controller submission.
    static let controllerEndedBeforeServingCode = "controllerEndedBeforeServing"

    /// The controller job this Mac last recorded for the site ended before
    /// serving, and the plan withholds a new submission over it
    /// (`ClusterProvisioningOperations.reconciledController`).
    ///
    /// The answer is `failed`, with no interval and no next action, under a
    /// code of its own. Nothing was submitted, and a repeat submits nothing
    /// either, so a caller that repeats this command spends no job. The
    /// repair is a person's, and says so: read what the job wrote, correct
    /// the cause, and start the next controller with `cluster controller
    /// start`, which submits because it was typed. `ensure` then goes on
    /// from that job.
    ///
    /// `submittedHere`: this invocation submitted the job, saw it queued or
    /// running, took another step (the forward), and then found it ended.
    /// The step was taken, so the message says whose job it is.
    private func withheldOverAJobThatEndedBeforeServing(
        _ next: ClusterLifecycleTransition, site: ClusterSiteRecord,
        observed: ClusterObservedState, submittedHere: Bool
    ) -> StepFailure {
        let job = observed.controller.jobID.map { "controller job \($0)" }
            ?? "the controller job"
        var message = next.reason + " [controller: \(observed.controller.summary)]"
        if submittedHere {
            message += "; this invocation submitted the job"
        }
        let startedByAPerson = Self.theNextControllerIsStartedByAPerson(
            job: job, siteID: site.id,
            howItEndedIsKnown: !Self.theQueueDoesNotShowTheJob(observed.controller))
        return StepFailure(
            step: next.step, code: Self.controllerEndedBeforeServingCode,
            message: message,
            wholeRepair: { again in
                startedByAPerson + " After that, `\(again)`, with any other option "
                    + "this command was given, goes on from the job that is then "
                    + "queued or running. A repeat before then submits nothing, and "
                    + "answers as this one did."
            })
    }

    /// What an answer adds where the bootstrap step followed, to success, a
    /// job this invocation's plan did not submit.
    private static func followedJobSentence(_ note: String) -> String {
        "; the bootstrap step followed a job that this invocation did not submit, and "
            + "this is that job's result: \(note)"
    }

    /// A step's failure as the step itself gave it. The repair is finished
    /// where the site and the command to repeat are known.
    private struct StepFailure {
        var step: ClusterLifecycleStep
        var code: String
        var message: String
        /// The step's own repair, when it has one. `<id>` in it is the site.
        var repair: String?
        /// The exit code of the step's command, where the failure is a
        /// command's. 255 is ssh's own: the session was lost, and the repair
        /// is about the session.
        var exitCode: Int32 = 0
        var jobID: String?
        var statusFile: String?
        /// The repair's last sentence, where "A repeat before the cause is
        /// corrected fails the same way" is not what a repeat does.
        var afterARepeat: String?
        /// The whole repair, given the command to repeat, where the usual
        /// shape (a first thing to do, then "run this again, which …") is not
        /// the repair: a step that `ensure` withholds is not taken by a
        /// repeat.
        var wholeRepair: (@Sendable (String) -> String)?

        init(
            step: ClusterLifecycleStep, code: String, message: String,
            repair: String? = nil, exitCode: Int32 = 0,
            jobID: String? = nil, statusFile: String? = nil,
            afterARepeat: String? = nil,
            wholeRepair: (@Sendable (String) -> String)? = nil
        ) {
            self.step = step
            self.code = code
            self.message = message
            self.repair = repair
            self.exitCode = exitCode
            self.jobID = jobID
            self.statusFile = statusFile
            self.afterARepeat = afterARepeat
            self.wholeRepair = wholeRepair
        }

        /// The failure of a step whose operation reports one outcome: the
        /// outcome's own code and repair where it names them.
        init(
            step: ClusterLifecycleStep, outcome: ClusterOperationOutcome,
            jobID: String? = nil, statusFile: String? = nil
        ) {
            self.init(
                step: step,
                code: outcome.failureCode ?? ClusterLifecycleCoordinator.failedCode(for: step),
                message: outcome.message, repair: outcome.repairAction,
                exitCode: outcome.exitCode, jobID: jobID, statusFile: statusFile)
        }

        /// What to do first where the step names no repair of its own: a
        /// sentence that can be carried out, and that says where to look.
        private func unnamedRepair(siteID: String) -> String {
            switch step {
            case .pushCode:
                return "Find the cause first: the message says what failed, and ends with "
                    + "how rsync's output ended where rsync ran. Correct it on this Mac, "
                    + "where the payload is, or on the site, where it is pushed to"
            case .bootstrapPlan:
                return "Find the cause first: the message says what failed, and "
                    + "`steerlab-cli cluster bootstrap plan --site \(siteID)` prints the "
                    + "whole dry run. Correct it on the site or in the site profile"
            case .bootstrapApply:
                guard let jobID else {
                    return "Find the cause first: the message says what failed. Correct it "
                        + "on the site or in the site profile"
                }
                // The helper names the job's log after its status file.
                let log = statusFile.flatMap {
                    $0.hasSuffix(".status") ? String($0.dropLast(".status".count)) + ".log" : nil
                }
                return "Find the cause first: the message names what failed, and the "
                    + "log of bootstrap job \(jobID) is on the site"
                    + (log.map { " (`\($0)`)" } ?? ", in the site's workspace folder")
                    + ". Correct it on the site or in the site profile"
            case .validate:
                return "Find the cause first: each failed check is listed in "
                    + "advisoryDetails (printed as ADVISORY lines without --json), and "
                    + "none of them names a repair. Correct what they name on the site or "
                    + "in the site profile"
            case .controllerStart:
                return "Find the cause first: the message says what failed, and ends with "
                    + "how the submission's output ended. Correct it on the site or in "
                    + "the site profile"
            case .tunnelOpen:
                return "Find the cause first: the message says what kept the forward from "
                    + "opening. Correct it on this Mac, where the forward listens"
            case .registerConnection:
                return "Find the cause first: the message says what failed, and "
                    + "`steerlab-cli cluster status --site \(siteID)` shows the `tunnel`, "
                    + "`serverHTTP`, and `bearerToken` layers. Correct it on this Mac or "
                    + "on the site"
            case .authenticate, .controllerWait:
                // Neither is ever executed, so neither fails.
                return "Find the cause first: the message says what failed"
            }
        }

        /// The failure as a result carries it, with a repair that names this
        /// site, can be carried out, ends with the command to repeat
        /// (`again`), and says what a repeat does for this step.
        func asResultFailure(
            site: ClusterSiteRecord, again: String, submitsAJob: Bool
        ) -> ClusterLifecycleResult.Failure {
            if let wholeRepair {
                return ClusterLifecycleResult.Failure(
                    code: code, reason: message, repairAction: wholeRepair(again))
            }
            let sessionLost = ClusterCommandWords.sessionWasLost(exitCode)
            var first: String
            if sessionLost {
                // The command ended with ssh's own exit code. What there is
                // to repair is most likely the session: a repair about the
                // site or its profile would send the reader to look for a
                // fault that is not there. Not certainly, so the repair also
                // says what a session that is alive means.
                first = "The SSH session to the site was most likely lost, and then "
                    + "there is nothing to correct on the site or in the site profile. "
                    + "Check the session with `steerlab-cli cluster auth status --site "
                    + "\(site.id)`, and where it is not alive authenticate again with "
                    + "`steerlab-cli cluster auth open --site \(site.id)`. Where it is "
                    + "alive, the command itself ended with 255, and the message says "
                    + "how its output ended"
                if step == .controllerStart {
                    // A submission that was cut off may have gone through.
                    // A repeat that finds no recorded job submits another.
                    first += ". Then look in the site's queue for a controller job that "
                        + "the submission queued before it was cut off, and record one "
                        + "that is there with `steerlab-cli cluster controller adopt "
                        + "--site \(site.id) --job-id <job id>`"
                }
            } else if let repair, !repair.isEmpty {
                first = repair.replacingOccurrences(of: "<id>", with: site.id)
                if let initial = first.first { first = initial.uppercased() + first.dropFirst() }
            } else {
                first = unnamedRepair(siteID: site.id)
            }
            while first.hasSuffix(".") { first.removeLast() }
            let repeats = ClusterLifecycleCoordinator.whatARepeatDoes(
                for: step, site: site, submitsAJob: submitsAJob)
            let unrepaired = sessionLost
                ? "A repeat while the session is not alive stops at the authentication step."
                : (afterARepeat ?? "A repeat before the cause is corrected fails the same way.")
            return ClusterLifecycleResult.Failure(
                code: code, reason: message,
                repairAction: "\(first). Then run `\(again)` again, with any other "
                    + "option this invocation was given, which \(repeats). \(unrepaired)")
        }
    }

    private func execute(
        _ step: ClusterLifecycleStep,
        site: ClusterSiteRecord,
        observed: ClusterObservedState,
        record: inout ClusterOperationRecord
    ) async -> ExecutionOutcome {
        switch step {
        case .authenticate, .controllerWait:
            // Never executed: both are boundaries handled by the caller loop.
            return ExecutionOutcome(succeeded: false, changed: false, site: nil)

        case .pushCode:
            record.note(step: step, status: .running, now: now())
            let outcome = await operations.push(
                site: site.profile, configuration: configuration)
            // The deploy INTENT, recorded per machine the moment it becomes
            // true: the next observation compares the deployed engine against
            // this rather than against whatever binary is running.
            if outcome.succeeded, !outcome.wasSkipped,
                let deployed = outcome.deployed, !deployed.isEmpty
            {
                _ = try? repository.runtime.recordPush(
                    siteID: site.id, payloadRevision: deployed.payloadRevision,
                    buildStamp: deployed.buildStamp, at: now())
            }
            record.note(
                step: step, status: outcome.succeeded ? .succeeded : .failed,
                message: outcome.message, now: now())
            record.transcript += outcome.transcript
            // A push that did not succeed has failed: there is no push that
            // is still under way when the command returns.
            return ExecutionOutcome(
                succeeded: outcome.succeeded, changed: outcome.succeeded, site: nil,
                failure: outcome.succeeded
                    ? nil : StepFailure(step: step, outcome: outcome))

        case .bootstrapPlan:
            record.note(step: step, status: .running, now: now())
            let outcome = await operations.bootstrapPlan(
                site: site.profile, configuration: configuration)
            // The reviewed plan's hash is DURABLE: the review must survive
            // this process exiting.
            record.bootstrapPlanHash = outcome.planHash
            reviewedBootstrapPlanHash = outcome.planHash
            record.note(
                step: step, status: outcome.outcome.succeeded ? .succeeded : .failed,
                message: outcome.outcome.message, now: now())
            // Recorded by name and field only: no value of the installed
            // environment file is written to disk here.
            record.transcript += ClusterEnvironmentFileReport.recordable(
                outcome.outcome.transcript, environmentFile: outcome.environmentFile)
            // Rendering a plan changes nothing remotely. A plan that was
            // refused, or whose dry run failed, is a failure under the
            // refusal's own code: there is then no plan to apply.
            return ExecutionOutcome(
                succeeded: outcome.outcome.succeeded, changed: false, site: nil,
                failure: outcome.outcome.succeeded
                    ? nil : StepFailure(step: step, outcome: outcome.outcome))

        case .bootstrapApply:
            record.note(step: step, status: .running, now: now())
            // A bootstrap job this Mac already submitted is followed to its
            // result before anything new is applied, so the hash supplied is
            // the one that job was submitted for. The plan made in this
            // invocation may be another one (the profile has changed since),
            // and supplying it would be refused for as long as the record is
            // open, with nothing here able to close it.
            // Otherwise: prefer this invocation's own plan hash, and fall
            // back to the newest durable one so a review from an earlier
            // process still counts.
            //
            // The pending job's hash is taken only where the operation itself
            // looks for a pending job (a scheduler job). Where it does not,
            // an open record's hash would be refused as a stale plan on
            // every `ensure`, and this invocation's own plan is the one to
            // apply.
            let pendingJobPlanHash =
                ClusterProvisioningOperations.looksForAPendingBootstrapJob(configuration)
                ? operationStore.pendingBootstrapJob(forSite: site.id)?.planHash : nil
            let reviewed = pendingJobPlanHash
                ?? record.bootstrapPlanHash
                ?? reviewedBootstrapPlanHash
                ?? operationStore.lastBootstrapPlanHash(forSite: site.id)
            do {
                // The journal makes a submitted bootstrap job durable BEFORE
                // it is polled, so an interrupted ensure resumes that job
                // instead of queueing a second one.
                let outcome = try await operations.bootstrapApply(
                    site: site.profile, configuration: configuration,
                    reviewedPlanHash: reviewed,
                    journal: operationStore, siteID: site.id)
                record.bootstrapJobID = outcome.jobID ?? record.bootstrapJobID
                record.bootstrapStatusFile =
                    outcome.statusFile ?? record.bootstrapStatusFile
                // The record names the plan the job was submitted for — the one
                // this apply ran under — so a later apply can tell whose job
                // it is. A job adopted from the site was not submitted for
                // this plan (or not knowably), and is recorded under none. A
                // pending job that was followed is recorded under its own
                // plan, never under the one this invocation made.
                if outcome.jobID != nil {
                    record.bootstrapPlanHash =
                        outcome.adoptedFromSite
                        ? nil : (pendingJobPlanHash ?? record.bootstrapPlanHash ?? reviewed)
                }
                record.note(
                    step: step,
                    status: outcome.outcome.succeeded
                        ? .succeeded
                        : (outcome.stillPending ? .awaitingScheduler : .failed),
                    message: outcome.outcome.message, now: now())
                record.transcript += ClusterEnvironmentFileReport.recordable(
                    outcome.outcome.transcript, environmentFile: outcome.environmentFile)
                // A job that is still pending is a wait. Anything else that
                // did not succeed is a failure the caller has to see: a job
                // that ended in a failed verdict, a refusal the run reported,
                // or the apply's own failure (a push or a submission).
                let failed = !outcome.outcome.succeeded && !outcome.stillPending
                record.failureCode = failed
                    ? (outcome.outcome.failureCode ?? Self.bootstrapApplyFailedCode) : nil
                let followedAnothersJob =
                    outcome.outcome.succeeded
                    && (outcome.adoptedFromSite || outcome.followedEarlierPlan)
                return ExecutionOutcome(
                    succeeded: outcome.outcome.succeeded, changed: true, site: nil,
                    failure: failed
                        ? StepFailure(
                            step: step, outcome: outcome.outcome,
                            jobID: outcome.jobID, statusFile: outcome.statusFile)
                        : nil,
                    followedJobNote: followedAnothersJob ? outcome.outcome.message : nil)
            } catch {
                let refusal = error as? ClusterLifecycleError
                let message = refusal?.errorDescription ?? error.localizedDescription
                record.note(step: step, status: .failed, message: message, now: now())
                record.failureCode = refusal?.code
                return ExecutionOutcome(
                    succeeded: false, changed: false, site: nil,
                    failure: StepFailure(
                        step: step,
                        code: refusal?.code ?? Self.bootstrapApplyFailedCode,
                        message: message,
                        repair: refusal.map(ClusterCLIRunner.repairAction(for:))))
            }

        case .validate:
            record.note(step: step, status: .running, now: now())
            let bootstrapPrefix: String?
            if case .valid(_, let prefix) = observed.bootstrap {
                bootstrapPrefix = prefix
            } else {
                bootstrapPrefix = nil
            }
            let outcome = await operations.validate(
                site: site.profile,
                envFile: ClusterLifecycleInspector.envFile(for: configuration),
                prefix: bootstrapPrefix, siteID: site.id)
            recordedValidation = outcome.observation
            recordedValidationProfileHash = site.profileHash
            record.note(
                step: step, status: outcome.outcome.succeeded ? .succeeded : .failed,
                message: outcome.outcome.message, now: now())
            record.transcript += outcome.outcome.transcript
            guard !outcome.outcome.succeeded else {
                // A pass, with or without warnings: the client's own warning
                // for a report it could not read is one of them.
                return ExecutionOutcome(succeeded: true, changed: false, site: nil)
            }
            // A validation that ran and failed is a failure of this command,
            // as it is of `cluster validate`: the same code, and a repair
            // that points at the failures' own repairs, which the result
            // carries beside it.
            let failures = outcome.observation.findings.filter { $0.severity == .failure }
            // The session was lost only where the client's own finding says
            // that the command did not report. A report that lists a failed
            // check was read, whatever the exit code.
            let engineReported = failures.contains {
                $0.code != ProfileValidationReading.didNotReportCode
                    && $0.code != ProfileValidationReading.exitedNonzeroCode
            }
            return ExecutionOutcome(
                succeeded: false, changed: false, site: nil,
                failure: StepFailure(
                    step: step,
                    code: outcome.outcome.failureCode ?? Self.failedCode(for: step),
                    message: outcome.outcome.message,
                    repair: failures.contains { $0.repairAction != nil }
                        ? Self.carryOutEachFailuresRepair : nil,
                    exitCode: engineReported ? 0 : outcome.outcome.exitCode))

        case .controllerStart:
            record.note(step: step, status: .running, now: now())
            let bootstrapPrefix: String?
            if case .valid(_, let prefix) = observed.bootstrap {
                bootstrapPrefix = prefix
            } else {
                bootstrapPrefix = nil
            }
            let outcome = await operations.controllerStart(
                site: site.profile, configuration: configuration,
                envFile: ClusterLifecycleInspector.envFile(for: configuration),
                prefix: bootstrapPrefix)
            if let jobID = outcome.jobID { record.controllerJobID = jobID }
            record.note(
                step: step,
                status: outcome.outcome.succeeded ? .awaitingScheduler : .failed,
                message: outcome.outcome.message, now: now())
            record.transcript += outcome.outcome.transcript
            // A submission that did not return a job id has failed. A job
            // that is queued is the next plan's `controllerWait`, not this.
            return ExecutionOutcome(
                succeeded: outcome.outcome.succeeded, changed: true, site: nil,
                failure: outcome.outcome.succeeded
                    ? nil : StepFailure(step: step, outcome: outcome.outcome))

        case .tunnelOpen:
            record.note(step: step, status: .running, now: now())
            guard let targetHost = tunnelTargetHost(site: site, observed: observed) else {
                // A wait, not a failure: the controller has not said where it
                // runs yet. (The planner puts `controllerWait` before this
                // step in that state, so the loop does not reach here.)
                record.note(
                    step: step, status: .failed,
                    message: "the controller has not published a usable node record "
                        + "yet — there is nothing to forward to",
                    now: now())
                return ExecutionOutcome(succeeded: false, changed: false, site: nil)
            }
            let outcome = await tunnel.open(
                site: site.profile, targetHost: targetHost,
                persistedPort: observed.tunnel.localPort
                    ?? ClusterLifecycleInspector.persistedPort(for: site))
            record.forwardIdentity = outcome.forwardIdentity
            record.localPort = outcome.observation.localPort
            let up: Bool
            if case .up = outcome.observation { up = true } else { up = false }
            record.note(
                step: step, status: up ? .succeeded : .failed,
                message: outcome.message, now: now())
            if !up, outcome.appForward == .awaitsItsServer {
                // The port is held by the Mac app's forward, which points
                // where this site's server is now, and the server does not
                // answer yet. A wait: a repeat adopts the forward once the
                // server answers. Nothing is said about closing anything.
                let lookAt = Self.whereTheServerIsLookedAt(site: site)
                return ExecutionOutcome(
                    succeeded: false, changed: false,
                    stop: StepStop(
                        state: .degraded, message: outcome.message,
                        retryAfterSeconds: 15,
                        detail: { again in
                            "Run `\(again)` again, which adopts the Mac app's forward "
                                + "once the server answers through it. Where a repeat "
                                + "keeps answering this, look at \(lookAt)."
                        }))
            }
            // The tunnel controller was asked to open the forward and says
            // that it could not, and why: a port something else holds, a
            // stale forward it could not cancel, an `ssh -O forward` that
            // failed. `cluster tunnel open` has no code for this, so the
            // code is formed as every other step's is.
            //
            // A port held by the Mac app's forward, which points somewhere
            // else, is one of these, with a repair of its own: the act in
            // the app that closes the forward. This command line never
            // closes it.
            let couldNotOpen = !up && outcome.observation != .notApplicable
            return ExecutionOutcome(
                succeeded: up, changed: outcome.changed, site: nil,
                failure: couldNotOpen
                    ? StepFailure(
                        step: step, code: Self.failedCode(for: step),
                        message: outcome.message,
                        repair: outcome.appForward?.actInTheApp,
                        exitCode: outcome.commandExitCode ?? 0)
                    : nil)

        case .registerConnection:
            record.note(step: step, status: .running, now: now())
            // 0. The observation made before this step has already asked the
            //    endpoint, and sorted what answered as not this site's server.
            //    The step fails at once, with what the observation kept. A
            //    token is for this site's server: none is read from the site
            //    for such an endpoint, none is stored, and the step does not
            //    ask the endpoint again, with a token or without one. The
            //    same holds for a site reached directly.
            if case .identityMismatch(let reason) = observed.serverHTTP {
                let endpoint = ClusterLifecycleInspector.baseURL(
                    for: site, tunnel: observed.tunnel)?.absoluteString
                return somethingElseAnswers(
                    at: endpoint ?? "the endpoint", said: reason, site: site,
                    record: &record)
            }
            // 1. Import the token (straight into the secret store — the value
            //    never touches this method).
            var importNote = ""
            if site.profile.isSSHTransport, observed.bearerToken != .accepted {
                let outcome = await operations.importRemoteToken(
                    site: site.profile, tokenKey: site.tokenKey,
                    overwriteExisting: observed.bearerToken == .rejected)
                switch outcome {
                case .imported: importNote = "imported the server token into Keychain; "
                case .alreadyPresent: importNote = ""
                case .unavailable(let reason):
                    // A wait, not a failure: the token is not on the site
                    // yet, or there is no session to read it over.
                    record.note(
                        step: step, status: .failed, message: reason, now: now())
                    return ExecutionOutcome(succeeded: false, changed: false, site: nil)
                case .notStored(let reason):
                    // The token was read and this Mac did not keep it.
                    record.note(
                        step: step, status: .failed, message: reason, now: now())
                    return ExecutionOutcome(
                        succeeded: false, changed: false, site: nil,
                        failure: StepFailure(
                            step: step, code: Self.failedCode(for: step), message: reason))
                }
            }
            // 2. Prove endpoint IDENTITY and authentication before registering
            //    — re-probed here rather than reused from the pre-import
            //    observation, since the token that just arrived is exactly
            //    what the endpoint was missing. An open port is not a
            //    connection (§7.11).
            guard let baseURL = ClusterLifecycleInspector.baseURL(
                for: site, tunnel: observed.tunnel)
            else {
                // A wait, not a failure: the tunnel is not up yet.
                record.note(
                    step: step, status: .failed,
                    message: "there is no endpoint to verify yet — the tunnel is not up",
                    now: now())
                return ExecutionOutcome(succeeded: false, changed: false, site: nil)
            }
            let storedToken = secrets.token(forKey: site.tokenKey)
            let verification = await endpointProbe.probe(
                baseURL: baseURL, token: storedToken)
            guard verification.reachable else {
                // One sorting of a probe that did not prove the endpoint's
                // identity (`ClusterEndpointProbeFailure`), and one answer
                // for each class.
                let endpoint = baseURL.absoluteString
                switch verification.failureClass ?? .mayChangeByWaiting {
                case .tokenRefused where storedToken == nil:
                    // HTTP 401, and this Mac has no token to show. That is
                    // not a token that was refused, and nothing changes by
                    // waiting: a person has to put the token where this
                    // command reads it.
                    let stop = Self.tokenNeeded(
                        site: site, endpoint: endpoint,
                        storedButUnread: secrets.hasToken(forKey: site.tokenKey))
                    record.note(step: step, status: .failed, message: stop.message, now: now())
                    return ExecutionOutcome(succeeded: false, changed: false, stop: stop)
                case .tokenRefused:
                    // HTTP 401 for a token that IS stored: the step has
                    // failed. On an SSH site that token was read from the
                    // site in this step where the stored one was missing or
                    // had been rejected, so a repeat reads the same one.
                    let message = "the endpoint rejected the stored bearer token"
                    record.note(step: step, status: .failed, message: message, now: now())
                    return ExecutionOutcome(
                        succeeded: false, changed: false, site: nil,
                        failure: StepFailure(
                            step: step, code: Self.failedCode(for: step), message: message))
                case .answeredAsSomethingElse:
                    // Something answered, and it is not this server in
                    // working order: a refusal that is not about the token
                    // (HTTP 403), a server error, the engine's own 503, or a
                    // page from something else that holds the port. That
                    // does not change by waiting, so it is a failure, with
                    // what answered, and its repair says where to look.
                    return somethingElseAnswers(
                        at: endpoint, said: verification.detail, site: site,
                        record: &record)
                case .urlCannotBeUsed:
                    // The host name cannot be found, or the secure
                    // connection or its certificate was not accepted. Waiting
                    // does not change that either, and what there is to look
                    // at is the URL.
                    let message = "the endpoint at \(endpoint) cannot be reached as it is "
                        + "written (\(verification.detail ?? "no answer")), and waiting "
                        + "does not change that"
                    record.note(step: step, status: .failed, message: message, now: now())
                    return ExecutionOutcome(
                        succeeded: false, changed: false, site: nil,
                        failure: StepFailure(
                            step: step, code: Self.failedCode(for: step), message: message,
                            repair: Self.whereTheURLIsCorrected(site: site)))
                case .mayChangeByWaiting:
                    // Nothing answered at the connection (refused, timed out,
                    // reset), or a gateway said that the server behind it is
                    // not there yet (HTTP 502, 504, and a 503 that is not the
                    // engine's own). A server that has just been started
                    // answers like this until it listens, so this is a wait,
                    // with its own interval.
                    let stop = Self.serverNotAnsweringYet(
                        site: site, endpoint: endpoint, said: verification.detail)
                    record.note(step: step, status: .failed, message: stop.message, now: now())
                    return ExecutionOutcome(succeeded: false, changed: false, stop: stop)
                }
            }
            let build = verification.serverBuild.flatMap { $0.isEmpty ? nil : $0 }
            // 3. Update THE ONE saved registration (never add a second). A
            //    write that fails is a failure of the step. It used to be
            //    behind `try?`, and the step then said "registered" of an
            //    endpoint it had not saved, so the next invocation found no
            //    registration and the site read as connected only in the
            //    answer that had just been given.
            let endpoint = baseURL.absoluteString
            let updated: ClusterSiteRecord
            do {
                guard let saved = try repository.noteConnection(
                    siteID: site.id, endpoint: endpoint, serverBuild: build, now: now())
                else {
                    // Nothing was written: the site's own file is gone.
                    throw ClusterLifecycleError.unknownSite(site.id)
                }
                updated = saved
            } catch {
                let refusal = error as? ClusterLifecycleError
                // The error names the file it could not write by its whole
                // path, which on a real Mac is a path under the home folder.
                // An answer goes into an envelope, a record, and a log, so
                // the file is named by its last component and never by the
                // path.
                let message = "the registration of \(endpoint) could not be saved: "
                    + Self.namingByLastComponent(
                        refusal?.errorDescription ?? error.localizedDescription,
                        files: [
                            repository.runtime.fileURL,
                            repository.fileURL(forSite: site.id),
                            repository.runtime.fileURL.deletingLastPathComponent(),
                            repository.directoryURL,
                        ])
                record.note(step: step, status: .failed, message: message, now: now())
                return ExecutionOutcome(
                    succeeded: false, changed: false, site: nil,
                    failure: StepFailure(
                        step: step, code: Self.failedCode(for: step), message: message,
                        repair: refusal.map(ClusterCLIRunner.repairAction(for:))))
            }
            record.lastServerBuild = build
            record.tokenAvailable = true
            record.tokenSource = "keychain"
            record.note(
                step: step, status: .succeeded,
                message: importNote + "registered \(endpoint) for \(site.displayName)",
                now: now())
            return ExecutionOutcome(succeeded: true, changed: true, site: updated)
        }
    }

    /// The registration's failure where something answered at the endpoint
    /// and it is not this site's server in working order. It has one
    /// message, one code, and one repair, whether the registration's own
    /// probe got the answer or the observation made before the step did.
    private func somethingElseAnswers(
        at endpoint: String, said: String?, site: ClusterSiteRecord,
        record: inout ClusterOperationRecord
    ) -> ExecutionOutcome {
        let step = ClusterLifecycleStep.registerConnection
        let message = "the endpoint did not prove its identity "
            + "(\(said ?? "no answer")) — an open port is not a connection"
        record.note(step: step, status: .failed, message: message, now: now())
        return ExecutionOutcome(
            succeeded: false, changed: false, site: nil,
            failure: StepFailure(
                step: step, code: Self.failedCode(for: step), message: message,
                repair: "Find out what answers at \(endpoint): look at "
                    + Self.whereTheServerIsLookedAt(site: site)))
    }

    /// The server asks for a bearer token and this Mac has none to show it.
    ///
    /// A person has to act, so the state is the one for that
    /// (`needsHumanAuthentication`, exit 10), with no interval: nothing
    /// changes by waiting. The act is saving the token in the Mac app. The
    /// app keeps it in the Keychain under the key this command reads
    /// (`ClusterConnectionStore.tokenKey(forEntry:)` and
    /// `ClusterSiteRecord.tokenKey` are the same key for one site, which a
    /// test pins), and this command line has no verb that stores a token.
    ///
    /// Two things the detail says because the act has them. Pressing Connect
    /// in the app's editor saves the token and also makes that server the
    /// app's active machine (`ServerEditorView.saveAndConnect`). And a token
    /// the app saved is read here by another program, so the first read may
    /// bring up the Keychain's own prompt (`ClusterTokenStore.presence` says
    /// why), which only a person at the Mac can allow.
    ///
    /// `storedButUnread`: the Keychain holds an item for the site and the
    /// read of it gave nothing (a read that was not allowed). "None is
    /// stored" would not be true of that, so it is said as it is. Saving the
    /// token again in the app would not help: the new item would be the
    /// app's again. What helps is a person allowing the read.
    static func tokenNeeded(
        site: ClusterSiteRecord, endpoint: String, storedButUnread: Bool
    ) -> StepStop {
        let theKeychainAsks = "macOS asks before a program other than the one that "
            + "saved a token may read it, with the Keychain's own prompt, and a person "
            + "has to allow it"
        if storedButUnread {
            return StepStop(
                state: .needsHumanAuthentication,
                message: "the server at \(endpoint) asks for a bearer token, and the one "
                    + "stored for this site on this Mac could not be read from the Keychain",
                retryAfterSeconds: nil, requiresHuman: true,
                detail: { again in
                    "Run `\(again)` again from a terminal a person is at, and allow the "
                        + "read when the Keychain asks: \(theKeychainAsks). This command "
                        + "line has no verb that stores a token."
                })
        }
        // The name as the app's menu shows it, which is not always the
        // record's own (the app gives a nameless entry the profile's name).
        let name = ClusterConnectionStore.entry(for: site).name
        let inTheApp =
            "in the Compute menu select “\(name)”, choose Edit “\(name)”… in the "
            + "same menu, enter the token in the “bearer token” field, and press Connect"
        return StepStop(
            state: .needsHumanAuthentication,
            message: "the server at \(endpoint) asks for a bearer token, and none is "
                + "stored for this site on this Mac",
            retryAfterSeconds: nil, requiresHuman: true,
            detail: { again in
                "Save the server's token for this site in the Mac app, which keeps it "
                    + "in the Keychain where this command reads it: \(inTheApp). "
                    + "Pressing Connect also makes this server the app's active "
                    + "machine. Then run `\(again)` again from a terminal a person is "
                    + "at: \(theKeychainAsks). This command line has no verb that "
                    + "stores a token."
            })
    }

    /// `text` with each of `files` named by its last path component where
    /// the text gives its whole path, and with the home folder, wherever
    /// else it stands, written `~`. A path is looked for as it is written
    /// and as the system resolves it, in both of the spellings macOS has
    /// for a path under `/var`, `/tmp`, or `/etc` (`otherSpelling`). The
    /// longest is replaced first, so that a file is not left as its folder's
    /// name and its own, or as `/private` and its name.
    static func namingByLastComponent(_ text: String, files: [URL]) -> String {
        var names: [String: String] = [:]
        for file in files {
            let name = file.lastPathComponent
            for path in [
                file.path, file.standardizedFileURL.path, file.resolvingSymlinksInPath().path,
            ] where path.count > 1 {
                names[path] = name
                if let other = otherSpelling(of: path) { names[other] = name }
            }
        }
        var out = text
        for (path, name) in names.sorted(by: { $0.key.count > $1.key.count }) {
            out = out.replacingOccurrences(of: path, with: name)
        }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        if home.count > 1 { out = out.replacingOccurrences(of: home, with: "~") }
        return out
    }

    /// The other spelling macOS has for a path under `/var`, `/tmp`, or
    /// `/etc`, which are links into `/private`: `/private/var/…` for
    /// `/var/…`, and the reverse. Nil for any other path.
    ///
    /// Foundation resolves the long spelling to the short one and never the
    /// short one to the long, so resolving a path does not give both. An
    /// error from the system may give either. Without the long one, a short
    /// path in the list left `/private` in front of the file's name.
    private static func otherSpelling(of path: String) -> String? {
        let linked = ["/var/", "/tmp/", "/etc/"]
        if linked.contains(where: { path.hasPrefix($0) }) { return "/private" + path }
        let short = String(path.dropFirst("/private".count))
        if path.hasPrefix("/private"), linked.contains(where: { short.hasPrefix($0) }) {
            return short
        }
        return nil
    }

    /// What to look at where a site's server does not answer as itself: the
    /// end of a sentence that begins "look at".
    ///
    /// A site whose controller is a job has a log of what the server wrote.
    /// Any other SSH site has the forward and the server on the site. A site
    /// reached directly has the URL in its profile and the server at it.
    private static func whereTheServerIsLookedAt(site: ClusterSiteRecord) -> String {
        let status = "`steerlab-cli cluster status --site \(site.id)`"
        guard site.profile.isSSHTransport else {
            return "the URL in the site profile, which `steerlab-cli cluster sites show "
                + "--site \(site.id)` prints, and the server at that URL"
        }
        guard site.profile.topology == .daemonInJob else {
            return "\(status), which shows the `tunnel` and `serverHTTP` layers, and "
                + "the server on the site"
        }
        return "\(status), which shows the `controller`, `tunnel`, and `serverHTTP` "
            + "layers, and `steerlab-cli cluster controller logs --site \(site.id)`, "
            + "which shows what the server wrote"
    }

    /// What to look at where the URL itself cannot be used: the start of a
    /// repair. A site reached directly has its URL in the site profile. An
    /// SSH site's endpoint is the local end of its forward, so the places to
    /// look are the usual ones.
    private static func whereTheURLIsCorrected(site: ClusterSiteRecord) -> String {
        guard !site.profile.isSSHTransport else {
            return "Look at " + whereTheServerIsLookedAt(site: site)
        }
        return "Look at the URL in the site profile, which `steerlab-cli cluster sites "
            + "show --site \(site.id)` prints. The message says what is wrong with it: a "
            + "host name that cannot be found, or a secure connection or a certificate "
            + "that was not accepted. Correct the URL in the profile, or the certificate "
            + "of the server at it"
    }

    /// Nothing answered over HTTP at the endpoint. A server that has just
    /// been started answers like this until it listens, so the answer is a
    /// wait (`degraded`, exit 13) with an interval, and it says what to look
    /// at where a repeat keeps answering the same.
    private static func serverNotAnsweringYet(
        site: ClusterSiteRecord, endpoint: String, said: String?
    ) -> StepStop {
        let said = said.flatMap { $0.isEmpty ? nil : " (\($0))" } ?? ""
        let lookAt = whereTheServerIsLookedAt(site: site)
        return StepStop(
            state: .degraded,
            message: "the server at \(endpoint) did not answer\(said), and may still be "
                + "starting",
            retryAfterSeconds: 15,
            detail: { again in
                "Run `\(again)` again, which verifies the endpoint again. A server "
                    + "that has just been started takes a short time to answer. Where "
                    + "a repeat keeps answering this, look at \(lookAt)."
            })
    }

    /// Where the forward should point: the published node for daemon-in-a-job
    /// (only when the record is CURRENT — a stale one is not a target), else
    /// the login host's own localhost.
    private func tunnelTargetHost(
        site: ClusterSiteRecord, observed: ClusterObservedState
    ) -> String? {
        guard site.profile.topology == .daemonInJob else { return "localhost" }
        if case .current(let host) = observed.daemonHost { return host }
        return nil
    }

    // MARK: Remembered validation

    /// The last profile-validate answer, and the site profile hash it was
    /// produced for. Validation is a remote command whose answer changes only
    /// when the environment or the profile does, so re-running it on every
    /// inspection would cost an ssh round trip per status call for no new
    /// information. Scoping it by the profile hash keeps it honest: edit the
    /// site and the answer stops counting.
    private var recordedValidation: ClusterProfileValidationObservation = .notRun
    private var recordedValidationProfileHash: String?

    /// The plan hash this coordinator reviewed in THIS process, preferred over
    /// the durable one so a fresh review inside one `ensure` is visible to the
    /// re-observation that follows it.
    private var reviewedBootstrapPlanHash: String?

    // MARK: Helpers

    private func resolve(_ reference: String) throws -> ClusterSiteRecord {
        guard let site = try repository.resolve(reference: reference) else {
            throw ClusterLifecycleError.unknownSite(reference)
        }
        return site
    }

    /// How many controller jobs back the count of jobs in a row that were
    /// never seen serving looks. A row that long has said what it has to say.
    static let controllersCounted = 20

    private func observe(site: ClusterSiteRecord) async -> ClusterObservedState {
        let duplicates = (try? repository.duplicateCount(
            forIdentity: site.canonicalIdentity)) ?? 1
        let validation = recordedValidationProfileHash == site.profileHash
            ? recordedValidation : .notRun
        return await inspector.observe(
            site: site,
            configuration: configuration,
            recordedController: operationStore.lastController(forSite: site.id),
            recordedControllers: operationStore.controllers(
                forSite: site.id, limit: Self.controllersCounted),
            recordedValidation: validation,
            recordedBootstrapPlanHash: reviewedBootstrapPlanHash
                ?? operationStore.lastBootstrapPlanHash(forSite: site.id),
            // What THIS machine last deployed here (per-machine runtime cache).
            // Without it the payload check compares the deployed engine only
            // against the app bundle, which cannot tell a needed push from a
            // rollback — see `observePayload`.
            recordedDeployIntent: repository.deployIntent(forSite: site.id),
            registrationDuplicates: duplicates)
    }

    private func result(
        operationID: String,
        site: ClusterSiteRecord,
        target: ClusterLifecycleTarget,
        observed: ClusterObservedState,
        plan: ClusterLifecyclePlan,
        permissions: ClusterLifecyclePermissions,
        changed: Bool,
        step: ClusterLifecycleStep? = nil,
        failure: ClusterLifecycleResult.Failure? = nil,
        stop: StopAnswer? = nil,
        followedJobNote: String? = nil
    ) -> ClusterLifecycleResult {
        // A step that ran and failed outranks what the plan alone implies:
        // the plan would say `planned` and point at a repeat. So does a
        // step's own answer for where it stopped without failing.
        let state: ClusterLifecycleState =
            failure != nil ? .failed : (stop?.state ?? plan.state(permissions: permissions))
        let endpoint = ClusterLifecycleInspector.baseURL(
            for: site, tunnel: observed.tunnel)?.absoluteString
        var message: String
        var nextAction: ClusterLifecycleResult.NextAction?
        var retryAfter: Int?

        switch state {
        case .ready:
            message = "\(site.displayName) is \(target.cliName)"
        case .blocked:
            message = plan.blockers.joined(separator: " · ")
        case .needsHumanAuthentication:
            message =
                "complete password and multi-factor authentication in the opened "
                + "Terminal window, then repeat this command"
            nextAction = .init(
                verb: "cluster ensure", requiresHuman: true,
                detail: authenticationLauncher.authenticationCommand(for: site.profile))
            retryAfter = 5
        case .needsApproval:
            let missing = plan.next?.gating.requiredPermission?.flags ?? []
            message = "\(plan.next?.reason ?? "a mutation is required") — re-run with "
                + missing.joined(separator: " ")
            nextAction = .init(
                verb: "cluster ensure", missingPermissionFlags: missing,
                detail: plan.next?.reason)
        case .pending:
            message = plan.next?.reason ?? "asynchronous work is still in flight"
            nextAction = .init(verb: "cluster ensure", detail: plan.next?.reason)
            retryAfter = 30
        case .degraded:
            message = plan.next?.reason ?? "a layer could not be observed"
            nextAction = .init(verb: "cluster status", detail: plan.next?.reason)
            retryAfter = 15
        case .planned, .running, .failed:
            message = plan.next?.reason ?? "work remains"
            nextAction = .init(verb: "cluster ensure", detail: plan.next?.reason)
        }
        if let failure {
            // The step's own sentence, and no next action: what to do is the
            // failure's repair, and it is not "run this again".
            message = failure.reason
            nextAction = nil
            retryAfter = nil
        } else if let stop {
            // The step's own sentence, its own interval, and a next action
            // that is the command that was typed. The state's usual words
            // above are about another case: `needsHumanAuthentication` there
            // is the SSH login, and `degraded` a layer that was not read.
            message = stop.message
            nextAction = stop.nextAction
            retryAfter = stop.retryAfterSeconds
        } else if state != .ready, let failing = observed.layerSummaries.first(where: {
            $0.layer == failingLayer(for: plan.next?.step)
        }) {
            // Every failure names the failing LAYER, not just the step.
            message += " [\(failing.layer): \(failing.state)]"
        }
        // The answer is for a step that stands in front of one `ensure`
        // withholds (a push that lacks its flag, say, or a validation that
        // failed, with a controller job behind it that ended before
        // serving). The message names that one too, so that the caller does
        // not take the first step for the whole of what remains. That holds
        // for a step that failed and for one that is asked for again as it
        // does for one that was not taken: the failure's repair ends with
        // "run this again", and a repeat after the correction answers for
        // the withheld step. An answer for the withheld step itself has no
        // step behind it to name. A failure's reason is the message, so it
        // ends the same way; its repair is the step's own.
        var answeredFailure = failure
        if let behind = plan.withheldBehindOtherSteps(
            validation: observed.profileValidation)
        {
            let ending = Self.behindThatStep(behind)
            message += ending
            answeredFailure?.reason += ending
        }
        // The bootstrap step followed, to success, a job this invocation's
        // plan did not submit (an earlier plan's, or one adopted from the
        // site). The environment the rest of the ladder now stands on is
        // that job's, and the answer says so, in the step's own words.
        if let followedJobNote, failure == nil {
            message += Self.followedJobSentence(followedJobNote)
        }

        return ClusterLifecycleResult(
            operationID: operationID,
            siteID: site.id,
            siteName: site.displayName,
            target: target,
            state: state,
            step: step ?? plan.next?.step,
            changed: changed,
            observedAt: observed.observedAt,
            message: message,
            retryAfterSeconds: retryAfter,
            nextAction: nextAction,
            endpoint: endpoint,
            tokenAvailable: observed.bearerToken.isAvailable,
            tokenSource: observed.bearerToken.isAvailable ? "keychain" : nil,
            serverBuild: observed.serverHTTP.serverBuild,
            schedulerJobID: observed.controller.jobID,
            schedulerState: observed.controller.schedulerState,
            schedulerReason: observed.controllerQueueReason,
            observed: observed,
            plan: plan,
            failure: answeredFailure)
    }

    /// Step → the observation layer that explains it.
    private func failingLayer(for step: ClusterLifecycleStep?) -> String {
        switch step {
        case .authenticate: "controlMaster"
        case .pushCode: "payload"
        case .bootstrapPlan, .bootstrapApply: "bootstrap"
        case .validate: "profileValidation"
        case .controllerStart, .controllerWait: "controller"
        case .tunnelOpen: "tunnel"
        case .registerConnection: "serverHTTP"
        case nil: "siteConfiguration"
        }
    }
}
