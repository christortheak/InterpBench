import Foundation
import Testing

@testable import ExperimentKit

/// The pure planner (Phase B of `docs/CLUSTER-CLI-LIFECYCLE-PLAN.md`, §7.3).
///
/// One function, no I/O — so every partial observed state can be walked to
/// `connected` in microseconds, and the doctrines that matter are asserted
/// rather than described:
///
///   * nothing mutating is planned as actionable without ITS OWN permission;
///   * a scheduler probe that FAILED is never a licence to start a second
///     controller;
///   * a queued controller is `pending`, never a failure;
///   * a stale `serverd.host` never satisfies the controller rung.
struct ClusterLifecyclePlannerTests {

    // MARK: Fixtures

    private func sshSite(
        topology: ClusterSiteProfile.Topology = .daemonInJob
    ) -> ClusterSiteProfile {
        ClusterSiteProfile(
            name: "Test Cluster",
            transport: .ssh(
                host: "login.test", proxyJump: nil, remotePort: 8080, vpnExpected: false),
            topology: topology,
            scheduler: .slurm(ClusterSiteProfile.SlurmSiteData()),
            constraints: ClusterSiteProfile.SiteConstraints(
                storageRoots: ["workspace": "/scratch/me/ws", "hfCache": "/work/lab/hf"]))
    }

    /// A fully connected observation — the "nothing to do" baseline every
    /// partial-state test degrades one layer of.
    private func connectedState(
        site: ClusterSiteProfile, localPort: Int = 8712
    ) -> ClusterObservedState {
        ClusterObservedState(
            siteID: "test", siteName: "Test Cluster",
            siteConfiguration: .valid,
            controlMaster: .alive,
            payload: .current(deploymentHash: "abc"),
            bootstrap: .valid(envFile: "~/steerlab-cluster.env", prefix: "/home/me/envs/s"),
            profileValidation: .pass,
            controller: .running(jobID: "4242"),
            daemonHost: .current(host: "c4-12"),
            tunnel: .up(localPort: localPort),
            serverHTTP: .reachable(build: "steerlab-server 0.1.0", role: "controller", root: "/scratch"),
            registration: .present(endpoint: "http://127.0.0.1:\(localPort)"),
            bearerToken: .accepted)
    }

    private func plan(
        _ observed: ClusterObservedState,
        site: ClusterSiteProfile? = nil,
        target: ClusterLifecycleTarget = .connected,
        permissions: ClusterLifecyclePermissions = .allMutations
    ) -> ClusterLifecyclePlan {
        ClusterLifecyclePlanner.plan(
            site: site ?? sshSite(), observed: observed, target: target,
            permissions: permissions)
    }

    // MARK: Fully satisfied

    @Test func aFullyConnectedSiteHasNothingLeftToDo() {
        let site = sshSite()
        let result = plan(connectedState(site: site))
        #expect(result.isSatisfied)
        #expect(result.remaining.isEmpty)
        #expect(result.next == nil)
        #expect(result.state(permissions: []) == .ready)
        // Even with NO permissions: a satisfied ladder never needs approval.
        let allSatisfied = result.transitions.allSatisfy(\.isSatisfied)
        #expect(allSatisfied)
    }

    /// Public issue #18. "The site's environment file sources cleanly" used to
    /// satisfy `bootstrapApply` whatever the file held. It still satisfies it —
    /// a site kept by hand keeps working, so a differing file blocks nothing —
    /// but the reason now says whether the file is the profile's render, and
    /// says so when that could not be checked.
    @Test func aDifferingEnvironmentFileSatisfiesTheRungButNeverInSilence() {
        let site = sshSite()
        func bootstrapApply(_ file: ClusterEnvironmentFileReport) -> ClusterLifecycleTransition? {
            var observed = connectedState(site: site)
            observed.environmentFile = file
            let result = plan(observed)
            // Whatever the file holds, the ladder is satisfied and ready.
            #expect(result.isSatisfied)
            #expect(result.state(permissions: []) == .ready)
            return result.transitions.first { $0.step == .bootstrapApply }
        }
        let path = "~/steerlab-cluster.env"

        let identical = bootstrapApply(.init(state: .identical, path: path))
        #expect(identical?.reason == "the site's environment file sources cleanly")
        #expect(identical?.isSatisfied == true)

        let differs = bootstrapApply(
            .init(
                state: .differs, path: path,
                onlyOnSite: [
                    .init(
                        name: "STEERLAB_MAX_LOADED_MODELS", value: "2", masked: false,
                        profileField: "environment.extraExports")
                ],
                changed: [
                    .init(
                        name: "HF_HOME", siteValue: "/a", profileValue: "/b", masked: false,
                        profileField: "constraints.storageRoots.hfCache")
                ]))
        #expect(differs?.isSatisfied == true)
        #expect(
            differs?.reason
                == "the site's environment file sources cleanly, but it DIFFERS from the "
                + "profile's render (1 set only on the site and 1 with different values), "
                + "so the profile's values are not in it — not blocking; see the "
                + "environmentFileDrift advisory")

        let unknown = bootstrapApply(
            .init(state: .unknown, path: path, detail: "the SSH connection failed"))
        #expect(unknown?.isSatisfied == true)
        #expect(
            unknown?.reason
                == "the site's environment file sources cleanly; whether it matches the "
                + "profile's render could not be checked (the SSH connection failed)")

        let notCompared = bootstrapApply(
            .init(state: .notCompared, path: path, detail: "environment materialization is off"))
        #expect(
            notCompared?.reason
                == "the site's environment file sources cleanly; it was not compared with "
                + "the profile (environment materialization is off)")

        // The observation itself: a differing file is an advisory, and only a
        // differing file is.
        var observed = connectedState(site: site)
        observed.environmentFile = .init(
            state: .differs, path: path,
            onlyOnSite: [
                .init(
                    name: "STEERLAB_MAX_LOADED_MODELS", value: "2", masked: false,
                    profileField: "environment.extraExports")
            ])
        #expect(observed.advisories.count == 1)
        #expect(observed.advisories.first?.hasPrefix("environmentFileDrift: ") == true)
        #expect(
            observed.layerSummaries.first { $0.layer == "environmentFile" }?.state
                == "warn (differs from the profile's render: 1 set only on the site)")
        observed.environmentFile = .init(state: .unknown, path: path, detail: "not read")
        #expect(observed.advisories.isEmpty)
        observed.environmentFile = .init(state: .identical, path: path)
        #expect(observed.advisories.isEmpty)
    }

    @Test func aLowerTargetIgnoresTheRungsAboveIt() {
        let site = sshSite()
        var observed = connectedState(site: site)
        observed.controller = .absent
        observed.tunnel = .absent
        observed.registration = .absent
        // Asking only for `validated` must not plan a controller or a tunnel.
        let result = plan(observed, target: .validated)
        #expect(result.isSatisfied)
        #expect(!result.transitions.contains { $0.step == .controllerStart })
        #expect(!result.transitions.contains { $0.step == .tunnelOpen })
        // …while asking for `connected` does.
        let full = plan(observed, target: .connected)
        #expect(full.remaining.map(\.step).contains(.controllerStart))
    }

    // MARK: Every partial state walks to connected

    /// Each layer, degraded one at a time from the connected baseline: the
    /// planner must name a transition for it, and that transition must be the
    /// NEXT one (the lowest broken rung comes first).
    @Test func everyDegradedLayerYieldsItsOwnNextTransition() {
        let site = sshSite()
        let cases: [(String, (inout ClusterObservedState) -> Void, ClusterLifecycleStep)] = [
            ("controlMaster", { $0.controlMaster = .absent }, .authenticate),
            ("payload", { $0.payload = .absent }, .pushCode),
            ("bootstrap", { $0.bootstrap = .absent }, .bootstrapPlan),
            ("validation", { $0.profileValidation = .notRun }, .validate),
            (
                "controller",
                {
                    $0.controller = .absent
                    $0.daemonHost = .absent
                }, .controllerStart
            ),
            (
                "tunnel",
                {
                    $0.tunnel = .absent
                    $0.serverHTTP = .unreachable(reason: "no endpoint")
                    $0.registration = .absent
                }, .tunnelOpen
            ),
            ("registration", { $0.registration = .absent }, .registerConnection),
        ]
        for (label, degrade, expected) in cases {
            var observed = connectedState(site: site)
            degrade(&observed)
            let result = plan(observed)
            #expect(result.next?.step == expected, "\(label) should plan \(expected)")
            #expect(result.next?.reason.isEmpty == false, "\(label) transition must say WHY")
        }
    }

    @Test func aColdSiteWalksTheWholeLadderInOrder() {
        let site = sshSite()
        let cold = ClusterObservedState(
            siteID: "test", siteName: "Test Cluster",
            controlMaster: .absent,
            payload: .unknown(reason: "no SSH ControlMaster — authenticate first"),
            bootstrap: .unknown(reason: "no SSH ControlMaster — authenticate first"),
            profileValidation: .notRun,
            controller: .absent,
            daemonHost: .absent,
            tunnel: .absent,
            serverHTTP: .unreachable(reason: "no endpoint to probe yet"),
            registration: .absent,
            bearerToken: .absent)
        let result = plan(cold)
        #expect(
            result.remaining.map(\.step) == [
                .authenticate, .pushCode, .bootstrapPlan, .bootstrapApply, .validate,
                .controllerStart, .tunnelOpen, .registerConnection,
            ])
        // The first boundary is the HUMAN one, and it is reported as such.
        #expect(result.state(permissions: .allMutations) == .needsHumanAuthentication)
        #expect(result.next?.gating.requiresHumanAuthentication == true)
    }

    // MARK: Permission gating — one at a time

    @Test func noMutationIsPlannedAsPermittedWithoutItsOwnPermission() {
        let site = sshSite()
        // push
        var needsPush = connectedState(site: site)
        needsPush.payload = .stale(reason: "the deployed payload does not match")
        let pushPlan = plan(needsPush, permissions: [])
        #expect(pushPlan.next?.step == .pushCode)
        #expect(pushPlan.next?.gating.requiredPermission == .push)
        #expect(pushPlan.state(permissions: []) == .needsApproval)
        // The OTHER two permissions do not unlock it.
        #expect(pushPlan.state(permissions: [.bootstrap, .controllerStart]) == .needsApproval)
        #expect(pushPlan.state(permissions: [.push]) == .planned)

        // bootstrap
        var needsBootstrap = connectedState(site: site)
        needsBootstrap.bootstrap = .absent
        let bootstrapPlan = plan(needsBootstrap, permissions: [])
        // The dry run is read-only and needs NO permission — reviewing a plan
        // must never be gated behind permission to execute it.
        #expect(bootstrapPlan.next?.step == .bootstrapPlan)
        #expect(bootstrapPlan.next?.gating.requiredPermission == nil)
        #expect(bootstrapPlan.state(permissions: []) == .planned)
        let apply = bootstrapPlan.transitions.first { $0.step == .bootstrapApply }
        #expect(apply?.gating.requiredPermission == .bootstrap)
        #expect(apply?.gating.isAsynchronous == true)
        #expect(apply?.gating.isResourceConsuming == true)
        #expect(apply?.isPermitted(by: [.push, .controllerStart]) == false)
        #expect(apply?.isPermitted(by: [.bootstrap]) == true)

        // controller start
        var needsController = connectedState(site: site)
        needsController.controller = .absent
        needsController.daemonHost = .absent
        let controllerPlan = plan(needsController, permissions: [])
        #expect(controllerPlan.next?.step == .controllerStart)
        #expect(controllerPlan.next?.gating.requiredPermission == .controllerStart)
        #expect(controllerPlan.next?.gating.isResourceConsuming == true)
        #expect(controllerPlan.state(permissions: [.push, .bootstrap]) == .needsApproval)
        #expect(controllerPlan.state(permissions: [.controllerStart]) == .planned)
    }

    @Test func openingTheAuthTerminalIsNotAMutationPermission() {
        let site = sshSite()
        var observed = connectedState(site: site)
        observed.controlMaster = .absent
        let result = plan(observed, permissions: .allMutations)
        // Every mutation permission granted, and it STILL stops at the human.
        #expect(result.state(permissions: .allMutations) == .needsHumanAuthentication)
        #expect(result.next?.gating.requiredPermission == nil)
    }

    // MARK: Controller reconciliation

    @Test func aQueuedControllerIsPendingAndNeverAFailure() {
        let site = sshSite()
        var observed = connectedState(site: site)
        observed.controller = .pending(jobID: "47207294", reason: "Resources")
        observed.daemonHost = .absent
        let result = plan(observed)
        #expect(result.next?.step == .controllerWait)
        #expect(result.next?.gating.isAsynchronous == true)
        #expect(result.next?.gating.requiredPermission == nil)
        #expect(result.state(permissions: .allMutations) == .pending)
        // Never a start: the job already exists.
        #expect(!result.remaining.map(\.step).contains(.controllerStart))
        #expect(result.next?.reason.contains("wait, not a failure") == true)
    }

    @Test func aMaintenanceReservationIsNamedInThePendingReason() {
        let site = sshSite()
        var observed = connectedState(site: site)
        observed.controller = .pending(jobID: "9", reason: "ReqNodeNotAvail, Reserved for maintenance")
        observed.daemonHost = .absent
        let result = plan(observed)
        #expect(result.next?.reason.contains("maintenance reservation") == true)
        #expect(result.state(permissions: .allMutations) == .pending)
    }

    /// A job the queue shows under a word that is not an end is there, and
    /// the plan is a wait with no start in it, whatever is permitted.
    @Test func aJobThatIsThereUnderAnotherWordIsAWaitAndNeverAStart() {
        let site = sshSite()
        var observed = connectedState(site: site)
        observed.controller = .present(jobID: "9", state: "SUSPENDED")
        observed.daemonHost = .stale(host: "c4-12", reason: "not running")
        for permissions in [ClusterLifecyclePermissions.allMutations, []] {
            let result = plan(observed, permissions: permissions)
            #expect(result.next?.step == .controllerWait)
            #expect(result.next?.gating.isReadOnly == true)
            #expect(result.next?.gating.requiredPermission == nil)
            #expect(!result.remaining.map(\.step).contains(.controllerStart))
            #expect(result.state(permissions: permissions) == .pending)
            #expect(result.next?.reason.contains("as SUSPENDED, which is not an end") == true)
        }
    }

    @Test func anUnprovenSchedulerStateNeverLicensesASecondController() {
        let site = sshSite()
        var observed = connectedState(site: site)
        observed.controller = .unknown(reason: "the scheduler probe failed")
        observed.daemonHost = .stale(host: "c4-12", reason: "unconfirmed")
        let result = plan(observed, permissions: .allMutations)
        // THE doctrine: a failed QUERY is not a dead job.
        #expect(result.next?.step == .controllerWait)
        #expect(!result.remaining.map(\.step).contains(.controllerStart))
        // And it is DEGRADED (retryable), not PENDING (which would imply the
        // scheduler told us something).
        #expect(result.state(permissions: .allMutations) == .degraded)
    }

    @Test func aFailedOrAbsentControllerIsARestartAndSaysWhy() {
        let site = sshSite()
        for (controller, fragment) in [
            (ClusterControllerObservation.absent, "no controller job"),
            (.failed(jobID: "77", state: "TIMEOUT"), "TIMEOUT"),
        ] {
            var observed = connectedState(site: site)
            observed.controller = controller
            observed.daemonHost = .absent
            let result = plan(observed)
            #expect(result.next?.step == .controllerStart)
            #expect(result.next?.reason.contains(fragment) == true)
        }
    }

    /// A controller job that ended before serving is not followed by one
    /// that `ensure` submits. The step is withheld: a failure with every
    /// permission and with none, and no permission flag is asked for,
    /// because none is the repair.
    @Test func aControllerThatEndedBeforeServingIsWithheldWithAnyPermission() {
        let site = sshSite()
        let cases: [(String?, String)] = [
            ("FAILED", "controller job 77 ended (FAILED) without having been seen serving"),
            (
                nil,
                "the queue does not show controller job 77, which was never seen "
                    + "serving, and too little time has passed for it to have run to "
                    + "its time limit"
            ),
        ]
        for (state, ended) in cases {
            var observed = connectedState(site: site)
            observed.controller = .endedBeforeServing(jobID: "77", state: state)
            observed.daemonHost = .absent
            let result = plan(observed)
            #expect(result.next?.step == .controllerStart)
            #expect(
                result.next?.reason
                    == ended + "; `cluster ensure` and `cluster connect` submit no job "
                    + "to replace it, and a person starts the next one with `cluster "
                    + "controller start`")
            #expect(result.next?.gating.isWithheld == true)
            #expect(result.withheld(validation: observed.profileValidation) == result.next)
            #expect(result.withheldBehindOtherSteps(validation: observed.profileValidation) == nil)
            #expect(result.next?.gating.requiredPermission == nil)
            #expect(result.next?.gating.labels == ["resourceConsuming", "withheld"])
            #expect(result.state(permissions: .allMutations) == .failed)
            #expect(result.state(permissions: []) == .failed)
            // Nothing above the controller is planned as satisfied.
            #expect(!result.isSatisfied)
        }
        // The two answers that do license a new job still ask for the
        // permission, and are not withheld.
        for controller in [
            ClusterControllerObservation.absent, .failed(jobID: "77", state: "FAILED"),
        ] {
            var observed = connectedState(site: site)
            observed.controller = controller
            observed.daemonHost = .absent
            let result = plan(observed)
            #expect(result.next?.gating.isWithheld == false)
            #expect(result.withheld(validation: observed.profileValidation) == nil)
            #expect(result.withheldBehindOtherSteps(validation: observed.profileValidation) == nil)
            #expect(result.next?.gating.requiredPermission == .controllerStart)
            #expect(result.state(permissions: []) == .needsApproval)
            #expect(result.state(permissions: .allMutations) == .planned)
        }
    }

    /// The verbs that only report answer by the withheld step where
    /// `ensure` would: the step is the plan's next one, or stands behind a
    /// validation that was not run, which `ensure` runs on its way. Where
    /// another step comes first, `ensure` answers for that step, and the
    /// withheld one is named as standing behind it. Neither is found where
    /// the site was not read far enough to say: the SSH sign-in comes
    /// first, or the site is blocked. The plan's own state stays that of
    /// its next step, which is what `ensure` takes next.
    @Test func theWithheldStepIsTheAnswerWhereEnsureWouldGiveIt() {
        let site = sshSite()
        var observed = connectedState(site: site)
        observed.controller = .endedBeforeServing(jobID: "77", state: "FAILED")
        observed.daemonHost = .absent

        // Behind a validation that was not run.
        observed.profileValidation = .notRun
        let behind = plan(observed)
        #expect(behind.next?.step == .validate)
        #expect(behind.state(permissions: .allMutations) == .planned)
        #expect(behind.withheld(validation: .notRun)?.step == .controllerStart)
        #expect(behind.withheldBehindOtherSteps(validation: .notRun) == nil)

        // A target below the controller has no such step.
        let below = plan(observed, target: .validated)
        #expect(below.withheld(validation: .notRun) == nil)
        #expect(below.withheldBehindOtherSteps(validation: .notRun) == nil)

        // Behind a validation that failed. `ensure` runs it again and
        // answers for it, so the withheld step is not the answer.
        let failure: ClusterProfileValidationObservation = .fail(findings: [
            ClusterProfileValidationFinding(
                code: "runRootNotWritable", severity: .failure,
                message: "the run root is not writable")
        ])
        observed.profileValidation = failure
        let failed = plan(observed)
        #expect(failed.next?.step == .validate)
        #expect(failed.withheld(validation: failure) == nil)
        #expect(failed.withheldBehindOtherSteps(validation: failure)?.step == .controllerStart)

        // Behind a push, with the validation not run. `ensure` answers for
        // the push: its flag, where the caller did not pass it.
        observed.profileValidation = .notRun
        observed.payload = .absent
        let push = plan(observed)
        #expect(push.next?.step == .pushCode)
        #expect(push.state(permissions: []) == .needsApproval)
        #expect(push.withheld(validation: .notRun) == nil)
        #expect(push.withheldBehindOtherSteps(validation: .notRun)?.step == .controllerStart)

        // The sign-in first: the site was not read.
        observed.controlMaster = .absent
        let signIn = plan(observed)
        #expect(signIn.next?.step == .authenticate)
        #expect(signIn.withheld(validation: .notRun) == nil)
        #expect(signIn.withheldBehindOtherSteps(validation: .notRun) == nil)

        var blocked = behind
        blocked.blockers = ["the site has no SSH host"]
        #expect(blocked.withheld(validation: .notRun) == nil)
        #expect(blocked.withheldBehindOtherSteps(validation: .notRun) == nil)
        #expect(blocked.state(permissions: .allMutations) == .blocked)

        var blockedBehindAPush = push
        blockedBehindAPush.blockers = ["the site has no SSH host"]
        #expect(blockedBehindAPush.withheldBehindOtherSteps(validation: .notRun) == nil)
    }

    @Test func aStaleHostFileNeverSatisfiesTheControllerRung() {
        let site = sshSite()
        var observed = connectedState(site: site)
        // The job IS running, but the published node record is not current —
        // forwarding to it would be forwarding to a node from a dead job.
        observed.controller = .running(jobID: "4242")
        observed.daemonHost = .stale(host: "c4-12", reason: "written by an earlier job")
        let result = plan(observed)
        #expect(result.next?.step == .controllerWait)
        #expect(result.state(permissions: .allMutations) == .pending)
        #expect(!result.remaining.map(\.step).contains(.controllerStart))
    }

    @Test func aRunningControllerWithACurrentHostRecordIsSatisfied() {
        let site = sshSite()
        var observed = connectedState(site: site)
        observed.controller = .running(jobID: "4242")
        observed.daemonHost = .current(host: "c4-12")
        let result = plan(observed)
        #expect(result.isSatisfied)
    }

    // MARK: Endpoint identity

    @Test func anOpenPortIsNotAConnection() {
        let site = sshSite()
        var observed = connectedState(site: site)
        // Forward up, but nothing recognizable behind it.
        observed.serverHTTP = .unreachable(reason: "no answer")
        let result = plan(observed)
        #expect(result.next?.step == .tunnelOpen)
        #expect(result.next?.reason.contains("does not answer behind it") == true)
    }

    /// The forward step's reason, where the forward is up, by what answers
    /// behind it. Something else that answers is not a server that does not
    /// answer: the reason says what answered, and says nothing of repairing
    /// the forward, which is not at fault. A refusal (HTTP 401 or 403) is a
    /// server that answered, and the forward is not asked for at all.
    @Test func theForwardStepsReasonSaysWhatAnswersBehindAForwardThatIsUp() {
        let site = sshSite()
        func forward(_ serverHTTP: ClusterServerHTTPObservation) -> ClusterLifecycleTransition? {
            var observed = connectedState(site: site)
            observed.serverHTTP = serverHTTP
            return plan(observed).transitions.first { $0.step == .tunnelOpen }
        }

        let other = forward(.identityMismatch(reason: "HTTP 404: Not Found"))
        #expect(
            other?.reason
                == "the forward on 127.0.0.1:8712 is up, and what answers behind it is not "
                + "this site's server (HTTP 404: Not Found): the forward is checked first")
        #expect(other?.isSatisfied == false)
        #expect(other?.reason.contains("repair the forward") == false)
        #expect(other?.reason.contains("does not answer") == false)

        let silent = forward(.unreachable(reason: "no answer"))
        #expect(
            silent?.reason
                == "the forward on 127.0.0.1:8712 is up but the server does not answer "
                + "behind it — repair the forward")
        #expect(silent?.isSatisfied == false)

        for answered in [
            ClusterServerHTTPObservation.authFailed,
            .reachable(build: "steerlab-server 0.1.0", role: "controller", root: "/scratch"),
        ] {
            let up = forward(answered)
            #expect(
                up?.reason
                    == "the forward on 127.0.0.1:8712 is up and the server answers behind it")
            #expect(up?.isSatisfied == true)
        }
    }

    @Test func aRejectedTokenBlocksRegistrationAndSaysSo() {
        let site = sshSite()
        var observed = connectedState(site: site)
        observed.bearerToken = .rejected
        observed.serverHTTP = .authFailed
        let result = plan(observed)
        #expect(result.next?.step == .tunnelOpen || result.next?.step == .registerConnection)
        let registration = result.transitions.first { $0.step == .registerConnection }
        #expect(registration?.isSatisfied == false)
        #expect(registration?.reason.contains("rejected") == true)
    }

    @Test func aStaleForwardIsRepairedNotDuplicated() {
        let site = sshSite()
        var observed = connectedState(site: site)
        observed.tunnel = .stale(localPort: 8712, reason: "nothing is listening on the port")
        observed.serverHTTP = .unreachable(reason: "no answer")
        observed.registration = .absent
        let result = plan(observed)
        #expect(result.next?.step == .tunnelOpen)
        #expect(result.next?.reason.contains("repair it rather than adding another") == true)
    }

    // MARK: Transport / topology variation

    @Test func aDirectTransportSiteSkipsEverySSHRung() {
        let direct = ClusterSiteProfile.gpuWorkstation
        let observed = ClusterObservedState(
            siteID: "gpu", siteName: "GPU workstation",
            controlMaster: .notApplicable,
            payload: .notApplicable,
            bootstrap: .notApplicable,
            profileValidation: .notApplicable,
            controller: .notApplicable,
            daemonHost: .notApplicable,
            tunnel: .notApplicable,
            serverHTTP: .reachable(build: "steerlab-server 0.1.0", role: nil, root: nil),
            registration: .present(endpoint: "http://127.0.0.1:8080"),
            bearerToken: .absent)
        let result = plan(observed, site: direct, permissions: [])
        #expect(result.isSatisfied)
        #expect(result.state(permissions: []) == .ready)
    }

    @Test func aLoginDaemonTopologyNeedsNoControllerJob() {
        let site = sshSite(topology: .loginDaemon)
        var observed = connectedState(site: site)
        observed.controller = .notApplicable
        observed.daemonHost = .notApplicable
        let result = plan(observed, site: site)
        #expect(result.isSatisfied)
        let controller = result.transitions.first { $0.step == .controllerStart }
        #expect(controller?.isSatisfied == true)
        #expect(controller?.reason.contains("loginDaemon") == true)
    }

    // MARK: Blockers

    @Test func anUnusableSiteProfileBlocksBeforeAnyTransition() {
        var observed = connectedState(site: sshSite())
        observed.siteConfiguration = .invalid(["the site has no SSH host"])
        let result = plan(observed)
        #expect(result.transitions.isEmpty)
        #expect(result.blockers == ["the site has no SSH host"])
        #expect(result.state(permissions: .allMutations) == .blocked)
        #expect(!result.isSatisfied)
    }

    @Test func anUnprovableDeploymentIdentityIsSaidHonestly() {
        let site = sshSite()
        var observed = connectedState(site: site)
        observed.payload = .unknown(
            reason: "the local payload is a development checkout with no deployment manifest")
        let result = plan(observed, permissions: [])
        // A dirty dev payload is neither claimed current nor silently pushed.
        #expect(result.next?.step == .pushCode)
        #expect(result.next?.reason.contains("development checkout") == true)
        #expect(result.state(permissions: []) == .needsApproval)
    }
}
