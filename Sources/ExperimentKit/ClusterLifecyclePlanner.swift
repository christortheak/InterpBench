import Foundation

// =============================================================================
// The pure planner (CLUSTER-CLI-LIFECYCLE-PLAN §7.3).
//
//     (site profile, observed state, requested target, permissions) -> plan
//
// No I/O, no clock, no actor. This is the ONE definition of "what remains to
// reach connected", shared by the app, the CLI, and the tests — which is the
// whole point: two clients that plan differently are two implementations.
//
// Doctrines encoded here, not in prose:
//
//   * Nothing mutating is ever planned as actionable without ITS OWN
//     permission (push / bootstrap / controller-start are separate).
//   * A controller whose scheduler state could not be READ is never a
//     start: an unproven death does not license a resubmit.
//   * A queued controller is a WAIT, not a failure — `controllerWait` is a
//     first-class step so `pending` can never decay into a timeout.
//   * A stale `serverd.host` never satisfies the controller rung.
// =============================================================================

public enum ClusterLifecyclePlanner {

    /// Build the ordered plan. Pure and total.
    public static func plan(
        site: ClusterSiteProfile,
        observed: ClusterObservedState,
        target: ClusterLifecycleTarget,
        permissions: ClusterLifecyclePermissions
    ) -> ClusterLifecyclePlan {
        if case .invalid(let problems) = observed.siteConfiguration {
            return ClusterLifecyclePlan(
                target: target, transitions: [], blockers: problems)
        }

        var transitions: [ClusterLifecycleTransition] = []
        transitions.append(authenticate(site: site, observed: observed))
        transitions.append(contentsOf: deploy(site: site, observed: observed))
        transitions.append(contentsOf: bootstrap(site: site, observed: observed))
        transitions.append(validate(site: site, observed: observed))
        transitions.append(contentsOf: controller(site: site, observed: observed))
        transitions.append(contentsOf: connect(site: site, observed: observed))

        // Only the rungs at or below the requested target belong in the plan.
        let scoped = transitions.filter { $0.step.target <= target }
        return ClusterLifecyclePlan(target: target, transitions: scoped)
    }

    // MARK: Rung 1 — authenticate

    private static func authenticate(
        site: ClusterSiteProfile, observed: ClusterObservedState
    ) -> ClusterLifecycleTransition {
        switch observed.controlMaster {
        case .notApplicable:
            return ClusterLifecycleTransition(
                step: .authenticate,
                reason: "direct transport — there is nothing to authenticate",
                gating: .satisfied)
        case .alive:
            return ClusterLifecycleTransition(
                step: .authenticate,
                reason: "an SSH ControlMaster is already alive for this site",
                gating: .satisfied)
        case .unresponsive:
            return ClusterLifecycleTransition(
                step: .authenticate,
                reason: "the SSH ControlMaster socket exists but does not answer — "
                    + "sign in again in a visible Terminal (the app never handles "
                    + "the credential)",
                gating: ClusterTransitionGating(requiresHumanAuthentication: true))
        case .absent:
            return ClusterLifecycleTransition(
                step: .authenticate,
                reason: "no SSH ControlMaster for this site — complete password and "
                    + "multi-factor authentication in a visible Terminal",
                gating: ClusterTransitionGating(requiresHumanAuthentication: true))
        }
    }

    // MARK: Rung 2 — deployed payload

    private static func deploy(
        site: ClusterSiteProfile, observed: ClusterObservedState
    ) -> [ClusterLifecycleTransition] {
        let step = ClusterLifecycleStep.pushCode
        switch observed.payload {
        case .notApplicable:
            return [
                ClusterLifecycleTransition(
                    step: step,
                    reason: "direct transport — the server bundle is placed on the box "
                        + "by hand",
                    gating: .satisfied)
            ]
        case .current:
            return [
                ClusterLifecycleTransition(
                    step: step,
                    reason: "the deployed payload matches the local one",
                    gating: .satisfied)
            ]
        case .absent:
            return [
                ClusterLifecycleTransition(
                    step: step,
                    reason: "no server payload is deployed at this site",
                    gating: pushGating)
            ]
        case .stale(let reason):
            return [
                ClusterLifecycleTransition(
                    step: step, reason: reason, gating: pushGating)
            ]
        case .unknown(let reason):
            // Cannot prove currency ⇒ offer the push, and say why. This is the
            // dev-checkout case: a dirty payload is identified honestly rather
            // than assumed current.
            return [
                ClusterLifecycleTransition(
                    step: step,
                    reason: "the deployed payload cannot be compared (\(reason)) — "
                        + "push to be sure",
                    gating: pushGating)
            ]
        }
    }

    private static let pushGating = ClusterTransitionGating(
        requiredPermission: .push)

    // MARK: Rung 3 — bootstrapped environment

    private static func bootstrap(
        site: ClusterSiteProfile, observed: ClusterObservedState
    ) -> [ClusterLifecycleTransition] {
        let satisfiedPlan = ClusterLifecycleTransition(
            step: .bootstrapPlan,
            reason: "the environment is already bootstrapped — no plan is needed",
            gating: .satisfied)
        switch observed.bootstrap {
        case .notApplicable:
            return [
                ClusterLifecycleTransition(
                    step: .bootstrapPlan,
                    reason: "direct transport — bootstrap runs on the box itself",
                    gating: .satisfied),
                ClusterLifecycleTransition(
                    step: .bootstrapApply,
                    reason: "direct transport — bootstrap runs on the box itself",
                    gating: .satisfied),
            ]
        case .valid:
            // Satisfied either way — a site kept by hand keeps working, so a
            // differing file never blocks — but never again satisfied in
            // SILENCE (public issue #18): "sources cleanly" says nothing about
            // whether the file holds what the profile declares.
            let sources = "the site's environment file sources cleanly"
            let reason: String
            switch observed.environmentFile.state {
            case .identical, .notApplicable, .absent:
                reason = sources
            case .differs:
                reason = "\(sources), but it DIFFERS from the profile's render "
                    + "(\(observed.environmentFile.differenceCounts)), so the "
                    + "profile's values are not in it — not blocking; see the "
                    + "environmentFileDrift advisory"
            case .unknown:
                reason = "\(sources); whether it matches the profile's render could "
                    + "not be checked "
                    + "(\(observed.environmentFile.detail ?? "not read"))"
            case .notCompared:
                reason = "\(sources); it was not compared with the profile "
                    + "(\(observed.environmentFile.detail ?? "no render"))"
            }
            return [
                satisfiedPlan,
                ClusterLifecycleTransition(
                    step: .bootstrapApply, reason: reason, gating: .satisfied),
            ]
        case .absent, .invalid, .unknown:
            // A file that is INSTALLED and does not source (public issue #18,
            // review finding 16). An apply keeps an installed file, so
            // "apply the reviewed plan" would send a person round in a
            // circle: say what is there, that an apply keeps it, and what to
            // do instead.
            var checked = true
            // Not checked is not "does not source".
            if case .unknown = observed.bootstrap { checked = false }
            if checked,
                let repair = observed.environmentFile.doesNotSourceRepair(siteID: nil)
            {
                let what = ClusterBootstrapObservation.installedButDoesNotSource(
                    observed.environmentFile.path)
                return [
                    ClusterLifecycleTransition(
                        step: .bootstrapPlan,
                        reason: observed.bootstrapPlanReviewed
                            ? "a bootstrap plan for this exact configuration has been "
                                + "reviewed — \(what), and \(repair)"
                            : "\(what) — \(repair)",
                        gating: observed.bootstrapPlanReviewed
                            ? .satisfied : ClusterTransitionGating(isReadOnly: true)),
                    ClusterLifecycleTransition(
                        step: .bootstrapApply,
                        reason: "\(what) — \(repair)",
                        gating: ClusterTransitionGating(
                            requiredPermission: .bootstrap,
                            isAsynchronous: true,
                            isResourceConsuming: true)),
                ]
            }
            let why: String
            switch observed.bootstrap {
            case .invalid(let reason): why = "the bootstrapped environment is unusable (\(reason))"
            case .unknown(let reason): why = "the environment could not be checked (\(reason))"
            default: why = "the site has no bootstrapped environment"
            }
            return [
                // The dry run is READ-ONLY and needs no approval: reviewing a
                // plan must never be gated behind permission to execute it.
                // It is SATISFIED once a plan for this exact site +
                // configuration has been reviewed — the review, not the
                // resulting environment, is what this step produces.
                ClusterLifecycleTransition(
                    step: .bootstrapPlan,
                    reason: observed.bootstrapPlanReviewed
                        ? "a bootstrap plan for this exact configuration has been reviewed"
                        : "\(why) — render the plan for review first",
                    gating: observed.bootstrapPlanReviewed
                        ? .satisfied : ClusterTransitionGating(isReadOnly: true)),
                ClusterLifecycleTransition(
                    step: .bootstrapApply,
                    reason: "\(why) — apply the reviewed plan",
                    gating: ClusterTransitionGating(
                        requiredPermission: .bootstrap,
                        isAsynchronous: true,
                        isResourceConsuming: true)),
            ]
        }
    }

    // MARK: Rung 4 — profile validation

    private static func validate(
        site: ClusterSiteProfile, observed: ClusterObservedState
    ) -> ClusterLifecycleTransition {
        switch observed.profileValidation {
        case .notApplicable:
            return ClusterLifecycleTransition(
                step: .validate,
                reason: "direct transport — run `steerlab-server profile validate` on "
                    + "the box",
                gating: .satisfied)
        case .pass:
            return ClusterLifecycleTransition(
                step: .validate,
                reason: "the remote profile validated cleanly for this site profile",
                gating: .satisfied)
        case .warn(let findings):
            // Which checks, not only how many: the envelope's advisories
            // carry each one with its repair (public issue #19).
            return ClusterLifecycleTransition(
                step: .validate,
                reason: "the remote profile validated with \(findings.count) "
                    + "warning(s) ("
                    + findings.map(\.code).joined(separator: ", ")
                    + ") — not blocking",
                gating: .satisfied)
        case .notRun:
            return ClusterLifecycleTransition(
                step: .validate,
                reason: "the remote profile has not been validated for this site "
                    + "profile yet",
                gating: ClusterTransitionGating(isReadOnly: true))
        case .fail(let findings):
            let failures = findings.filter { $0.severity == .failure }
            return ClusterLifecycleTransition(
                step: .validate,
                reason: "the remote profile last validated with failures ("
                    + failures.prefix(2).map(\.engineLine).joined(separator: " · ")
                    + ") — re-check it",
                gating: ClusterTransitionGating(isReadOnly: true))
        }
    }

    // MARK: Rung 5 — controller job

    private static func controller(
        site: ClusterSiteProfile, observed: ClusterObservedState
    ) -> [ClusterLifecycleTransition] {
        switch observed.controller {
        case .notApplicable:
            return [
                ClusterLifecycleTransition(
                    step: .controllerStart,
                    reason: "topology is \(site.topology.rawValue) — no controller job "
                        + "is needed",
                    gating: .satisfied)
            ]
        case .running(let jobID):
            // Running is not enough on its own: the tunnel needs the node the
            // job published, and a stale record must not pass for it.
            if case .current = observed.daemonHost {
                return [
                    ClusterLifecycleTransition(
                        step: .controllerStart,
                        reason: "controller job \(jobID) is running and has published "
                            + "its node",
                        gating: .satisfied)
                ]
            }
            return [
                ClusterLifecycleTransition(
                    step: .controllerStart,
                    reason: "controller job \(jobID) is running",
                    gating: .satisfied),
                ClusterLifecycleTransition(
                    step: .controllerWait,
                    reason: "controller job \(jobID) is running but has not published a "
                        + "usable \(site.daemonHostFilePath) record yet — wait for it "
                        + "rather than starting a second controller",
                    gating: ClusterTransitionGating(
                        isReadOnly: true, isAsynchronous: true)),
            ]
        case .pending(let jobID, let reason):
            let detail = reason.isEmpty || reason == "None"
                ? "" : " (reason: \(reason))"
            var explanation =
                "controller job \(jobID) is queued\(detail) — this is a wait, not a "
                + "failure"
            if ClusterProvisioner.reasonSuggestsMaintenanceReservation(reason) {
                explanation +=
                    "; a maintenance reservation is likely blocking it — its walltime "
                    + "may not fit before the window"
            }
            return [
                ClusterLifecycleTransition(
                    step: .controllerWait, reason: explanation,
                    gating: ClusterTransitionGating(
                        isReadOnly: true, isAsynchronous: true))
            ]
        case .present(let jobID, let state):
            // The job has not ended, so nothing is submitted beside it, with
            // any permission. It is a wait, like a queued job: the scheduler
            // (or whoever suspended or held the job) moves it on, and a
            // person who wants another controller ends this one first.
            return [
                ClusterLifecycleTransition(
                    step: .controllerWait,
                    reason: "the queue shows controller job \(jobID) as \(state), "
                        + "which is not an end: the job is still there, so no "
                        + "controller is submitted beside it. This is a wait, not a "
                        + "failure; `cluster controller stop` ends the job where a "
                        + "new one is wanted",
                    gating: ClusterTransitionGating(
                        isReadOnly: true, isAsynchronous: true))
            ]
        case .absent:
            if let wait = accountingWait(observed) { return wait }
            return [
                ClusterLifecycleTransition(
                    step: .controllerStart,
                    reason: "no controller job is running for this site",
                    gating: controllerGating)
            ]
        case .failed(let jobID, let state):
            if let wait = accountingWait(observed) { return wait }
            return [
                ClusterLifecycleTransition(
                    step: .controllerStart,
                    reason: "controller job \(jobID) is \(state) — check its log, then "
                        + "submit a new one",
                    gating: controllerGating)
            ]
        case .endedBeforeServing(let jobID, let state):
            // No permission is asked for, because none is the repair. The
            // step is withheld: `ensure` submits no controller job to
            // replace one that ended before serving, and a person starts the
            // next one with `cluster controller start`, after a look at what
            // this one wrote. Without this a caller that repeats `ensure`
            // under `--allow-controller-start` spends a job on every repeat.
            // Where how long the job ran is what decided, it is said: the
            // scheduler's word alone (`CANCELLED`) reads as a job that a
            // person ended.
            let ranFor = observed.controllerRunTime.flatMap { runTime -> String? in
                guard runTime.jobID == jobID, let seconds = runTime.seconds else { return nil }
                return seconds == 0
                    ? " within a second of starting, or before it started to run,"
                    : " after running for \(seconds) second\(seconds == 1 ? "" : "s")"
            }
            let ended = state.map {
                "controller job \(jobID) ended (\($0))\(ranFor ?? "") without having "
                    + "been seen serving"
            }
                ?? "the queue does not show controller job \(jobID), which was never "
                + "seen serving, and too little time has passed for it to have run "
                + "to its time limit"
            return [
                ClusterLifecycleTransition(
                    step: .controllerStart,
                    reason: ended + "; `cluster ensure` and `cluster connect` submit "
                        + "no job to replace it, and a person starts the next one "
                        + "with `cluster controller start`",
                    gating: ClusterTransitionGating(
                        isResourceConsuming: true, isWithheld: true))
            ]
        case .unknown(let reason):
            // THE doctrine: a failed QUERY is not a dead job. Never plan a
            // start here — plan another look.
            return [
                ClusterLifecycleTransition(
                    step: .controllerWait,
                    reason: "the controller job's state is unknown (\(reason)) — "
                        + "observe again rather than submitting a second controller",
                    gating: ClusterTransitionGating(isReadOnly: true))
            ]
        }
    }

    private static let controllerGating = ClusterTransitionGating(
        requiredPermission: .controllerStart,
        isAsynchronous: true,
        isResourceConsuming: true)

    /// The wait over a job that something outside ended, that was never
    /// seen serving, and whose run time the site's accounting does not show
    /// yet. How long the job ran decides whether a new one may follow it,
    /// so none is planned until the accounting says, or its grace has
    /// passed (`ClusterProvisioningOperations.settled`). Nil where the
    /// accounting is not being waited for.
    private static func accountingWait(
        _ observed: ClusterObservedState
    ) -> [ClusterLifecycleTransition]? {
        guard let runTime = observed.controllerRunTime,
            case .awaited(let reason) = runTime.reading
        else { return nil }
        return [
            ClusterLifecycleTransition(
                step: .controllerWait,
                reason: "controller job \(runTime.jobID) ended (\(runTime.endState)) "
                    + "without having been seen serving, and the site's accounting does "
                    + "not show yet how long it ran (\(reason)). How long it ran decides "
                    + "whether a new job may follow it, so none is submitted yet. This "
                    + "is a wait, not a failure: a repeat asks the accounting again, and "
                    + "`cluster controller start`, which a person types, starts a "
                    + "controller without waiting",
                gating: ClusterTransitionGating(isReadOnly: true))
        ]
    }

    // MARK: Rung 6 — tunnel + registration

    private static func connect(
        site: ClusterSiteProfile, observed: ClusterObservedState
    ) -> [ClusterLifecycleTransition] {
        var transitions: [ClusterLifecycleTransition] = []

        if !site.isSSHTransport {
            transitions.append(
                ClusterLifecycleTransition(
                    step: .tunnelOpen,
                    reason: "direct transport — no tunnel is needed",
                    gating: .satisfied))
        } else {
            switch observed.tunnel {
            case .up(let localPort):
                // An HTTP 401 is the endpoint ANSWERING: the forward is fine
                // and the missing thing is the token, which is the
                // registration step's job. Repairing the tunnel there would
                // churn a healthy forward and never fix the actual problem.
                let answered: Bool
                switch observed.serverHTTP {
                case .reachable, .authFailed: answered = true
                case .unreachable, .identityMismatch: answered = false
                }
                if answered {
                    transitions.append(
                        ClusterLifecycleTransition(
                            step: .tunnelOpen,
                            reason: "the forward on 127.0.0.1:\(localPort) is up and the "
                                + "server answers behind it",
                            gating: .satisfied))
                } else if case .identityMismatch(let what) = observed.serverHTTP {
                    // Something answers through the listener, and it is not
                    // this site's server. The forward step is still what
                    // settles whose listener it is.
                    transitions.append(
                        ClusterLifecycleTransition(
                            step: .tunnelOpen,
                            reason: "the forward on 127.0.0.1:\(localPort) is up, and "
                                + "what answers behind it is not this site's server "
                                + "(\(what)): the forward is checked first",
                            gating: ClusterTransitionGating(isReadOnly: false)))
                } else {
                    transitions.append(
                        ClusterLifecycleTransition(
                            step: .tunnelOpen,
                            reason: "the forward on 127.0.0.1:\(localPort) is up but the "
                                + "server does not answer behind it — repair the forward",
                            gating: ClusterTransitionGating(isReadOnly: false)))
                }
            case .absent:
                transitions.append(
                    ClusterLifecycleTransition(
                        step: .tunnelOpen,
                        reason: "no local forward for this site",
                        gating: ClusterTransitionGating()))
            case .stale(let localPort, let reason):
                transitions.append(
                    ClusterLifecycleTransition(
                        step: .tunnelOpen,
                        reason: "the remembered forward on 127.0.0.1:\(localPort) is "
                            + "stale (\(reason)) — repair it rather than adding another",
                        gating: ClusterTransitionGating()))
            case .conflicted(let localPort, let reason):
                transitions.append(
                    ClusterLifecycleTransition(
                        step: .tunnelOpen,
                        reason: "127.0.0.1:\(localPort) is held by a forward that is "
                            + "not this site's (\(reason)): the forward step does not "
                            + "adopt it, and says what holds the port",
                        gating: ClusterTransitionGating()))
            case .notApplicable:
                transitions.append(
                    ClusterLifecycleTransition(
                        step: .tunnelOpen,
                        reason: "no tunnel is needed for this transport",
                        gating: .satisfied))
            }
        }

        let registered: Bool
        if case .present = observed.registration { registered = true } else { registered = false }
        let reachable: Bool
        if case .reachable = observed.serverHTTP { reachable = true } else { reachable = false }
        let tokenOK = observed.bearerToken == .accepted
            || (!site.isSSHTransport && observed.bearerToken != .rejected)

        if registered, reachable, tokenOK {
            transitions.append(
                ClusterLifecycleTransition(
                    step: .registerConnection,
                    reason: "the endpoint answers, its identity is verified, and the "
                        + "site is registered",
                    gating: .satisfied))
        } else {
            var why: [String] = []
            if !reachable { why.append("the endpoint's identity is not verified") }
            if !tokenOK {
                why.append(
                    observed.bearerToken == .rejected
                        ? "the stored bearer token was rejected"
                        : "no bearer token has been accepted for this site")
            }
            if !registered { why.append("the site has no current saved registration") }
            transitions.append(
                ClusterLifecycleTransition(
                    step: .registerConnection,
                    reason: why.joined(separator: "; "),
                    gating: ClusterTransitionGating()))
        }
        return transitions
    }
}
