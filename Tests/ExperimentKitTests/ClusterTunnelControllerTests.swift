import Foundation
import Testing

@testable import ExperimentKit

// MARK: - Seams (no ssh, no sockets, no HTTP)

/// Scripted stand-in for the tunnel process seam: busy ports are a set the
/// test controls, `-O cancel` / `-O forward` answer from scripted exits, and
/// a successful cancel frees the port (the mux removing the listener).
private actor ControllerStubRunner: TunnelProcessRunner {
    private var busyPorts: Set<Int> = []
    private var cancelExit: Int32 = 0
    private var cancelStderr = ""
    private var cancelFreesPorts = true
    private var forwardExit: Int32 = 0
    /// The hosts whose SSH master answers `-O check` as not alive.
    private var deadMasters: Set<String> = []
    private(set) var runCalls: [[String]] = []

    init(busy: Set<Int> = []) { busyPorts = busy }

    func setBusyPorts(_ ports: Set<Int>) { busyPorts = ports }
    func setDeadMasters(_ hosts: Set<String>) { deadMasters = hosts }
    func setForwardExit(_ code: Int32) { forwardExit = code }
    func setCancel(exit: Int32, stderr: String = "", freesPorts: Bool) {
        cancelExit = exit
        cancelStderr = stderr
        cancelFreesPorts = freesPorts
    }
    func recordedRunCalls() -> [[String]] { runCalls }
    func calls(containing needle: String) -> [[String]] {
        runCalls.filter { $0.joined(separator: " ").contains(needle) }
    }

    func run(_ executablePath: String, arguments: [String]) async -> TunnelProcessResult {
        runCalls.append([executablePath] + arguments)
        if arguments.contains("-O"), arguments.contains("cancel") {
            if cancelExit == 0, cancelFreesPorts { busyPorts = [] }
            return TunnelProcessResult(
                exitCode: cancelExit, standardOutput: "", standardError: cancelStderr)
        }
        if arguments.contains("-O"), arguments.contains("forward") {
            return TunnelProcessResult(
                exitCode: forwardExit, standardOutput: "",
                standardError: forwardExit == 0 ? "" : "forward failed")
        }
        if arguments.contains("-O"), arguments.contains("check"),
            let host = arguments.last, deadMasters.contains(host)
        {
            return TunnelProcessResult(
                exitCode: 255, standardOutput: "",
                standardError: "Control socket connect: No such file or directory")
        }
        return TunnelProcessResult(exitCode: 0, standardOutput: "", standardError: "")
    }

    func run(
        _ executablePath: String, arguments: [String], input: Data
    ) async -> TunnelProcessResult {
        await run(executablePath, arguments: arguments)
    }

    func launch(
        _ executablePath: String, arguments: [String]
    ) async throws -> any TunnelProcessHandle {
        throw CocoaError(.featureUnsupported)
    }

    func isLocalPortFree(_ port: Int) async -> Bool { !busyPorts.contains(port) }
}

private struct StubEndpointProbe: ClusterEndpointProbe {
    var result: ClusterEndpointProbeResult

    func probe(baseURL: URL, token: String?) async -> ClusterEndpointProbeResult {
        result
    }
}

private final class MemoryForwardStore: ClusterForwardRecordStoring, @unchecked Sendable {
    // @unchecked Sendable: mutated only from the serialized test body and the
    // single controller call under test; never escapes a test.
    var records: [String: ClusterTunnel.ForwardRecord] = [:]

    func allRecords() -> [String: ClusterTunnel.ForwardRecord] { records }
    func record(forSite identity: String) -> ClusterTunnel.ForwardRecord? {
        records[identity]
    }
    func save(_ record: ClusterTunnel.ForwardRecord, forSite identity: String) {
        records[identity] = record
    }
    func removeRecord(forSite identity: String) {
        records.removeValue(forKey: identity)
    }
}

/// What the Mac app's preferences hold, as a test says. No preferences are
/// read.
private struct StubAppForwards: ClusterAppForwardReading {
    var records: [ClusterTunnel.ForwardRecord]
    func appForwards() -> [ClusterTunnel.ForwardRecord] { records }
}

// MARK: - Tests

/// §7.7 forward custody, against the 2026-08-12 live failures: a controller
/// restart moved the daemon c4-11 → c4-15 and (a) the observation kept
/// reporting `up` because it only checked that the local port listens, and
/// (b) `tunnel open` adopted a listening port as "the existing forward"
/// without proving anything answered through it.
struct ClusterTunnelControllerTests {

    private static let identity = "ssh://login.test:8080"

    private func site() -> ClusterSiteProfile {
        ClusterSiteProfile(
            name: "Test Cluster",
            transport: .ssh(
                host: "login.test", proxyJump: nil, remotePort: 8080, vpnExpected: false),
            topology: .daemonInJob,
            scheduler: .slurm(
                ClusterSiteProfile.SlurmSiteData(
                    partitions: [.init(name: "batch", maxWalltimeHours: 168)],
                    defaultPartition: "batch")))
    }

    private func oldForward(localPort: Int = 8718) -> ClusterTunnel.ForwardRecord {
        ClusterTunnel.ForwardRecord(
            host: "login.test", proxyJump: nil, localPort: localPort,
            targetHost: "c4-11", remotePort: 8080)
    }

    private func makeController(
        runner: ControllerStubRunner,
        probe: ClusterEndpointProbeResult = ClusterEndpointProbeResult(
            reachable: true, serverBuild: "steerlab-server 0.1.0"),
        store: MemoryForwardStore,
        appForwards: [ClusterTunnel.ForwardRecord] = []
    ) -> SSHClusterTunnelController {
        SSHClusterTunnelController(
            runner: runner, endpoint: StubEndpointProbe(result: probe),
            forwards: store, appForwards: StubAppForwards(records: appForwards))
    }

    // MARK: Observation — target drift is stale, not up

    @Test func aForwardTargetingTheOldNodeReadsStaleAgainstTheCurrentDaemonHost()
        async
    {
        let runner = ControllerStubRunner()
        await runner.setBusyPorts([8718])
        let store = MemoryForwardStore()
        store.records[Self.identity] = oldForward()
        let controller = makeController(runner: runner, store: store)

        // The live bug: the port listens, so the old code said `up` while the
        // forward still pointed at the node the controller left.
        let observation = await controller.observe(
            site: site(), persistedPort: 8718, targetHost: "c4-15")
        #expect(
            observation
                == .stale(
                    localPort: 8718,
                    reason: "forward targets c4-11 but the controller now runs on c4-15"))

        // The same forward against the node it actually targets is up…
        #expect(
            await controller.observe(
                site: site(), persistedPort: 8718, targetHost: "c4-11")
                == .up(localPort: 8718))
        // …and with no daemon host known there is nothing to indict it with.
        #expect(
            await controller.observe(
                site: site(), persistedPort: 8718, targetHost: nil)
                == .up(localPort: 8718))
    }

    // MARK: Adoption — identity through the forward, or no adoption

    @Test func adoptionRefusesAListenerThatFailsTheIdentityProbe() async {
        let runner = ControllerStubRunner()
        await runner.setBusyPorts([8718])
        // No SteerLab record names the listener, and nothing answers through
        // it: the half-cancelled-mux shape. Claiming "ready" here was bug 2.
        let controller = makeController(
            runner: runner,
            probe: ClusterEndpointProbeResult(reachable: false, detail: "no answer"),
            store: MemoryForwardStore())

        let outcome = await controller.open(
            site: site(), targetHost: "c4-15", persistedPort: 8718)

        guard case .conflicted(let port, let reason) = outcome.observation else {
            Issue.record("expected .conflicted, got \(outcome.observation)")
            return
        }
        #expect(port == 8718)
        #expect(reason.contains("identity probe"))
        #expect(!outcome.changed)
        // Nothing was installed on top of the unowned listener, and nothing
        // was cancelled that is not ours.
        #expect(await runner.calls(containing: "-O forward").isEmpty)
        #expect(await runner.calls(containing: "-O cancel").isEmpty)
    }

    @Test func anIdentityVerifiedForwardIsAdoptedAsANoOp() async {
        let runner = ControllerStubRunner()
        await runner.setBusyPorts([8718])
        let store = MemoryForwardStore()
        store.records[Self.identity] = ClusterTunnel.ForwardRecord(
            host: "login.test", proxyJump: nil, localPort: 8718,
            targetHost: "c4-15", remotePort: 8080)
        // A 401 is the server ANSWERING: identity proven, token missing —
        // the registration step's problem, not the tunnel's.
        let controller = makeController(
            runner: runner,
            probe: ClusterEndpointProbeResult(reachable: false, authFailed: true),
            store: store)

        let outcome = await controller.open(
            site: site(), targetHost: "c4-15", persistedPort: 8718)

        #expect(outcome.observation == .up(localPort: 8718))
        #expect(!outcome.changed)
        #expect(await runner.calls(containing: "-O forward").isEmpty)
        #expect(await runner.calls(containing: "-O cancel").isEmpty)
    }

    /// A refusal is a server answering through the forward, so the forward
    /// is adopted behind an HTTP 401 and behind a 403 alike, with the live
    /// probe's own sorting of each, whether a record names the forward or
    /// not. The sentence says what happened: a refusal is not the engine's
    /// description of itself, and "server identity verified" is kept for the
    /// description.
    @Test func aForwardIsAdoptedBehindARefusalAndTheSentenceSaysARefusal() async {
        let refusals: [(Int, String)] = [
            (401, #"{"detail": "missing or invalid bearer token"}"#),
            (403, #"{"detail": "non-loopback Host header refused"}"#),
        ]
        for (code, body) in refusals {
            for recorded in [true, false] {
                let runner = ControllerStubRunner(busy: [8718])
                let store = MemoryForwardStore()
                if recorded {
                    store.records[Self.identity] = ClusterTunnel.ForwardRecord(
                        host: "login.test", proxyJump: nil, localPort: 8718,
                        targetHost: "c4-15", remotePort: 8080)
                }
                let controller = makeController(
                    runner: runner,
                    probe: HTTPClusterEndpointProbe.result(
                        forFailure: ClusterClient.ClientError.badResponse(code, body)),
                    store: store)

                let outcome = await controller.open(
                    site: site(), targetHost: "c4-15", persistedPort: 8718)
                #expect(outcome.observation == .up(localPort: 8718), "\(code) \(recorded)")
                #expect(!outcome.changed)
                // A refusal is a server that answered: nothing to advise.
                #expect(outcome.notThisSitesServer == nil)
                #expect(
                    outcome.message
                        == "adopted the existing forward on 127.0.0.1:8718 (a server "
                        + "answers through it, and refuses a request made without a "
                        + "token: HTTP \(code))")
                #expect(await runner.calls(containing: "-O forward").isEmpty)
                #expect(await runner.calls(containing: "-O cancel").isEmpty)
            }
        }

        // The engine's description of itself is what verifies the identity.
        let runner = ControllerStubRunner(busy: [8718])
        let described = await makeController(runner: runner, store: MemoryForwardStore())
            .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(
            described.message
                == "adopted the existing forward on 127.0.0.1:8718 (server identity "
                + "verified)")
    }

    @Test func staleTargetRepairCancelsTheExactRecordedSpecThenReinstalls() async {
        let runner = ControllerStubRunner()
        await runner.setBusyPorts([8718])
        await runner.setCancel(exit: 0, freesPorts: true)
        let store = MemoryForwardStore()
        store.records[Self.identity] = oldForward()
        let controller = makeController(runner: runner, store: store)

        let outcome = await controller.open(
            site: site(), targetHost: "c4-15", persistedPort: 8718)

        #expect(outcome.observation == .up(localPort: 8718))
        #expect(outcome.changed)
        // The cancel used the spec the forward was CREATED with — old target,
        // same bind-address form — because that string is the only one the
        // ControlMaster will match.
        let cancels = await runner.calls(containing: "cancel")
        #expect(cancels.count == 1)
        #expect(cancels.first?.contains("127.0.0.1:8718:c4-11:8080") == true)
        // The reinstall targets the node the controller runs on NOW, and the
        // store remembers it for the next drift.
        let forwards = await runner.calls(containing: "forward")
        #expect(forwards.first?.contains("127.0.0.1:8718:c4-15:8080") == true)
        #expect(store.records[Self.identity]?.targetHost == "c4-15")
    }

    // MARK: Cancel — a mismatched spec is an error, never success

    @Test func aCancelThatLeavesTheListenerIsAnErrorNotSuccess() async {
        let runner = ControllerStubRunner()
        await runner.setBusyPorts([8718])
        // The observed live shape: `-O cancel` answers "port not forwarded"
        // (the spec did not match what the mux holds) and the listener stays.
        await runner.setCancel(
            exit: 255, stderr: "port not forwarded: 8718", freesPorts: false)
        let store = MemoryForwardStore()
        store.records[Self.identity] = oldForward()
        let controller = makeController(runner: runner, store: store)

        let error = await controller.close(
            site: site(), localPort: 8718, targetHost: "c4-15")
        #expect(error != nil)
        #expect(error?.contains("port not forwarded") == true)
        // The record survives: the forward is still out there to cancel.
        #expect(store.records[Self.identity] != nil)

        // The same failure inside open's repair path surfaces as conflicted,
        // not as a fresh forward stacked on the stuck one.
        let outcome = await controller.open(
            site: site(), targetHost: "c4-15", persistedPort: 8718)
        guard case .conflicted = outcome.observation else {
            Issue.record("expected .conflicted, got \(outcome.observation)")
            return
        }
        #expect(outcome.message.contains("port not forwarded"))
        #expect(await runner.calls(containing: "-O forward").isEmpty)
    }

    @Test func aCancelThatSucceedsButLeavesAListenerIsStillAnError() async {
        let runner = ControllerStubRunner()
        await runner.setBusyPorts([8718])
        // The double-accepted same-port forward: cancelling one spec exits 0
        // while the mux keeps the listener for the other.
        await runner.setCancel(exit: 0, freesPorts: false)
        let store = MemoryForwardStore()
        store.records[Self.identity] = oldForward()
        let controller = makeController(runner: runner, store: store)

        let error = await controller.close(
            site: site(), localPort: 8718, targetHost: "c4-15")
        #expect(error?.contains("still listens") == true)
    }

    @Test func aVerifiedCloseRemovesTheRecordAndReportsSuccess() async {
        let runner = ControllerStubRunner()
        await runner.setBusyPorts([8718])
        await runner.setCancel(exit: 0, freesPorts: true)
        let store = MemoryForwardStore()
        store.records[Self.identity] = oldForward()
        let controller = makeController(runner: runner, store: store)

        let error = await controller.close(
            site: site(), localPort: 8718, targetHost: "c4-15")
        #expect(error == nil)
        #expect(store.records[Self.identity] == nil)
        // And the cancel named the recorded spec, not one rebuilt from the
        // CURRENT target (which would be c4-15 and fail to match).
        let cancels = await runner.calls(containing: "cancel")
        #expect(cancels.first?.contains("127.0.0.1:8718:c4-11:8080") == true)
    }

    // MARK: The Mac app's own forward
    //
    // The app keeps its own record of the forward it opened, in its own
    // preferences. A listener that does not answer as a SteerLab server, and
    // that no command-line record names, used to be "close whatever holds
    // the port" whoever held it. The app's record is now read, and the
    // answer follows it. The forward is never cancelled and never replaced.

    private func appForward(
        host: String = "login.test", localPort: Int = 8718, targetHost: String,
        remotePort: Int = 8080
    ) -> ClusterTunnel.ForwardRecord {
        ClusterTunnel.ForwardRecord(
            host: host, proxyJump: nil, localPort: localPort, targetHost: targetHost,
            remotePort: remotePort)
    }

    private static let silent = ClusterEndpointProbeResult(
        reachable: false, detail: "no answer")

    /// The app's record names this port, the same SSH host, and the node the
    /// controller is on now: the forward is the app's and points at the right
    /// place, so the server is most likely still starting. A wait.
    @Test func theAppsForwardToThisSitesServerIsAWaitAndIsLeftAlone() async {
        // The account an SSH destination begins with, and its letter case,
        // do not make it another host.
        for host in ["login.test", "someone@LOGIN.test"] {
            let runner = ControllerStubRunner()
            await runner.setBusyPorts([8718])
            let controller = makeController(
                runner: runner, probe: Self.silent, store: MemoryForwardStore(),
                appForwards: [appForward(host: host, targetHost: "c4-15")])

            let outcome = await controller.open(
                site: site(), targetHost: "c4-15", persistedPort: 8718)

            let message = "the forward on 127.0.0.1:8718 is the Mac app's, and it points "
                + "at c4-15:8080, where this site's server is now. The server behind it "
                + "does not answer yet (no answer). A repeat adopts the forward once the "
                + "server answers."
            #expect(outcome.appForward == .awaitsItsServer)
            #expect(outcome.message == message)
            #expect(outcome.observation == .conflicted(localPort: 8718, reason: message))
            #expect(!outcome.changed)
            #expect(outcome.commandExitCode == nil)
            // Nothing tells anyone to close anything.
            #expect(!outcome.message.contains("close"))
            #expect(!outcome.message.contains("Disconnect"))
            // The app's forward is left alone.
            #expect(await runner.calls(containing: "-O forward").isEmpty)
            #expect(await runner.calls(containing: "-O cancel").isEmpty)
        }
    }

    /// The app's record names this port and another target on this site's
    /// own host: another node, or another remote port. The port is the
    /// app's, and waiting changes nothing. The message says where the
    /// forward points.
    @Test func theAppsForwardToAnotherTargetIsSaidAndIsLeftAlone() async throws {
        let cases: [(ClusterTunnel.ForwardRecord, String)] = [
            (
                appForward(targetHost: "c4-11"),
                "127.0.0.1:8718 is held by the Mac app's forward, which points at "
                    + "c4-11:8080. That is not where this site's server is now "
                    + "(c4-15:8080), and nothing answers as a SteerLab server through it "
                    + "(no answer)."
            ),
            (
                appForward(targetHost: "c4-15", remotePort: 9090),
                "127.0.0.1:8718 is held by the Mac app's forward, which points at "
                    + "c4-15:9090. That is not where this site's server is now "
                    + "(c4-15:8080), and nothing answers as a SteerLab server through it "
                    + "(no answer)."
            ),
        ]
        for (held, message) in cases {
            let runner = ControllerStubRunner()
            await runner.setBusyPorts([8718])
            let controller = makeController(
                runner: runner, probe: Self.silent, store: MemoryForwardStore(),
                appForwards: [held])

            let outcome = await controller.open(
                site: site(), targetHost: "c4-15", persistedPort: 8718)

            #expect(outcome.appForward == .pointsElsewhere)
            #expect(outcome.message == message)
            #expect(outcome.observation == .conflicted(localPort: 8718, reason: message))
            #expect(await runner.calls(containing: "-O forward").isEmpty)
            #expect(await runner.calls(containing: "-O cancel").isEmpty)
        }
        // What closes the forward is an act in the app. It names no SSH
        // session and no process.
        let repair = try #require(ClusterTunnelOpenOutcome.AppForward.pointsElsewhere.actInTheApp)
        #expect(repair == ClusterTunnelOpenOutcome.closeTheAppForward)
        #expect(repair.hasPrefix("In the Mac app, choose Disconnect in the connection menu"))
        for word in ["ssh", "SSH session", "process", "kill", "-O"] {
            #expect(!repair.contains(word), "the repair names \(word)")
        }
        #expect(ClusterTunnelOpenOutcome.AppForward.awaitsItsServer.actInTheApp == nil)
    }

    /// The app's record names this port and goes through another site's
    /// host: the forward serves that site. The message says so, and the act
    /// says what Disconnect ends: the app's connection to that site.
    @Test func theAppsForwardThatServesAnotherSiteIsSaidAsThat() async throws {
        let runner = ControllerStubRunner()
        await runner.setBusyPorts([8718])
        let controller = makeController(
            runner: runner, probe: Self.silent, store: MemoryForwardStore(),
            appForwards: [
                appForward(host: "someone@other.example.edu", targetHost: "localhost")
            ])

        let outcome = await controller.open(
            site: site(), targetHost: "c4-15", persistedPort: 8718)

        let message = "127.0.0.1:8718 is held by the Mac app's forward, which serves "
            + "another site: it points at localhost:8080 through other.example.edu. That "
            + "is not where this site's server is now (c4-15:8080 through login.test), "
            + "and nothing answers as a SteerLab server through it (no answer)."
        #expect(outcome.appForward == .servesAnotherSite)
        #expect(outcome.message == message)
        #expect(outcome.observation == .conflicted(localPort: 8718, reason: message))
        // An account name is not part of where the forward points.
        #expect(!outcome.message.contains("someone"))
        #expect(await runner.calls(containing: "-O forward").isEmpty)
        #expect(await runner.calls(containing: "-O cancel").isEmpty)

        let act = try #require(outcome.appForward?.actInTheApp)
        #expect(
            act
                == "The Mac app is connected to another site through this forward. In the "
                + "Mac app, choose Disconnect in the connection menu (the toolbar menu "
                + "that shows the connection's state), which ends the app's connection to "
                + "that site through the forward and frees the port. Where that menu has "
                + "no Disconnect, an earlier run of the app left the forward open: select "
                + "the SSH site the forward was for, choose Connect, which cancels the "
                + "forward that was left before it opens one, and then choose Disconnect")
        for word in ["ssh ", "SSH session", "process", "kill", "-O"] {
            #expect(!act.contains(word), "the act names \(word)")
        }
    }

    // MARK: When the app's record is believed
    //
    // The app keeps its record until it closes the forward itself, so the
    // record can outlive the forward. It is believed only where the SSH
    // master for its host is alive, and where no other site's command-line
    // record, with its own master alive, names the port. Otherwise the
    // answer is the one for a listener no forward accounts for.

    private static let findWhatListens =
        "Find what listens on the port first (`lsof -nP -iTCP:8718 -sTCP:LISTEN`). Where "
        + "it is an SSH session's forward, cancel that forward and leave the session open."
    private static let noRecordNames =
        "the listener on 127.0.0.1:8718 failed the server identity probe (no answer) and "
        + "no SteerLab forward record names it. " + findWhatListens
    /// The whole `ssh -O check` for a host: the control path the app and the
    /// command line share, and the host. A check without the control path
    /// asks another socket, and would call every master dead.
    private static func masterCheck(_ host: String) -> [String] {
        ["/usr/bin/ssh", "-o", "ControlPath=~/.ssh/steerlab-cm-%C", "-O", "check", host]
    }

    /// A master that is not alive cannot hold the app's forward. The check is
    /// `ssh -O check` on the record's host, which asks the control socket on
    /// this Mac, and it is the only command that is run.
    @Test func anAppRecordWhoseMasterIsNotAliveIsPassedOver() async {
        for held in [
            appForward(targetHost: "c4-15"),
            appForward(host: "someone@other.example.edu", targetHost: "localhost"),
        ] {
            let runner = ControllerStubRunner()
            await runner.setBusyPorts([8718])
            await runner.setDeadMasters([held.host])
            let controller = makeController(
                runner: runner, probe: Self.silent, store: MemoryForwardStore(),
                appForwards: [held])

            let outcome = await controller.open(
                site: site(), targetHost: "c4-15", persistedPort: 8718)

            #expect(outcome.appForward == nil)
            #expect(outcome.message == Self.noRecordNames)
            // Nothing but the check was run: the whole command, with the
            // control path, for the record's host.
            #expect(await runner.recordedRunCalls() == [Self.masterCheck(held.host)])
        }

        // The same record with its master alive is believed, after the same
        // one check.
        let runner = ControllerStubRunner()
        await runner.setBusyPorts([8718])
        let believed = await makeController(
            runner: runner, probe: Self.silent, store: MemoryForwardStore(),
            appForwards: [appForward(targetHost: "c4-15")]
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(believed.appForward == .awaitsItsServer)
        #expect(await runner.recordedRunCalls() == [Self.masterCheck("login.test")])
        // The command is the one the app's own tunnel asks its master with.
        #expect(
            Self.masterCheck("login.test")
                == [ClusterTunnel.sshExecutablePath] + ClusterTunnel.controlOptions
                + ["-O", "check", "login.test"])
    }

    /// A host is asked once in one open, however many records name it: three
    /// records of the app's on one host, and another site's command-line
    /// record on the host an app record names.
    @Test func aHostIsCheckedOnceHoweverManyRecordsNameIt() async {
        let once = ControllerStubRunner(busy: [8718])
        let three = await makeController(
            runner: once, probe: Self.silent, store: MemoryForwardStore(),
            appForwards: [
                appForward(targetHost: "c4-11"), appForward(targetHost: "c4-15"),
                appForward(targetHost: "c4-12"),
            ]
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(three.appForward == .awaitsItsServer)
        #expect(await once.recordedRunCalls() == [Self.masterCheck("login.test")])

        // The other site's record and the app's record name one host, whose
        // master is not alive: one check answers for both.
        let shared = ControllerStubRunner(busy: [8718])
        await shared.setDeadMasters(["other.example.edu"])
        let store = MemoryForwardStore()
        store.records["ssh://other.example.edu:8080"] = ClusterTunnel.ForwardRecord(
            host: "other.example.edu", proxyJump: nil, localPort: 8718,
            targetHost: "localhost", remotePort: 8080)
        let neither = await makeController(
            runner: shared, probe: Self.silent, store: store,
            appForwards: [appForward(host: "other.example.edu", targetHost: "localhost")]
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(neither.appForward == nil)
        #expect(await shared.recordedRunCalls() == [Self.masterCheck("other.example.edu")])
    }

    /// Another site's command-line record names the port, and its own SSH
    /// master is alive: that site's forward is the likelier holder, and the
    /// app's record an old one. The app's record is passed over without a
    /// check of its own, and the message says whose record names the port.
    /// It used to say that no record names it.
    @Test func anAppRecordOnAPortAnotherSitesLiveRecordNamesIsPassedOver() async {
        let runner = ControllerStubRunner()
        await runner.setBusyPorts([8718])
        let store = MemoryForwardStore()
        store.records["ssh://other.example.edu:8080"] = ClusterTunnel.ForwardRecord(
            host: "someone@other.example.edu", proxyJump: nil, localPort: 8718,
            targetHost: "localhost", remotePort: 8080)
        let controller = makeController(
            runner: runner, probe: Self.silent, store: store,
            appForwards: [appForward(targetHost: "c4-15")])

        let outcome = await controller.open(
            site: site(), targetHost: "c4-15", persistedPort: 8718)

        #expect(outcome.appForward == nil)
        let message = "the listener on 127.0.0.1:8718 failed the server identity probe (no "
            + "answer), and the SteerLab forward record that names the port is another "
            + "site's: this command line's forward to localhost:8080 through "
            + "other.example.edu, whose SSH session is alive. That forward is the likely "
            + "holder of the port, and it was left as it is."
        #expect(outcome.message == message)
        #expect(outcome.observation == .conflicted(localPort: 8718, reason: message))
        // An account name is not part of where the forward points.
        #expect(!outcome.message.contains("someone"))
        // One check, of the other site's master. The app's host is not asked.
        #expect(
            await runner.recordedRunCalls()
                == [Self.masterCheck("someone@other.example.edu")])
        // The other site's record is left as it is.
        #expect(store.records["ssh://other.example.edu:8080"]?.localPort == 8718)

        // A record of another site's on another port does not count.
        let elsewhere = MemoryForwardStore()
        elsewhere.records["ssh://other.example.edu:8080"] = ClusterTunnel.ForwardRecord(
            host: "other.example.edu", proxyJump: nil, localPort: 8719,
            targetHost: "localhost", remotePort: 8080)
        let believed = await makeController(
            runner: ControllerStubRunner(busy: [8718]), probe: Self.silent, store: elsewhere,
            appForwards: [appForward(targetHost: "c4-15")]
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(believed.appForward == .awaitsItsServer)
    }

    /// The same record where its own master is not alive. Nothing clears a
    /// command-line record when its master dies, so it can be an old one,
    /// and it used to hide a true record of the app's for good. It does not
    /// stand in the way: the app's record is believed. Where there is no
    /// app record to believe, the message still says whose record names the
    /// port, and that its forward is not what listens.
    @Test func anotherSitesRecordWhoseMasterIsNotAliveDoesNotHideTheAppsRecord() async {
        func stale() -> MemoryForwardStore {
            let store = MemoryForwardStore()
            store.records["ssh://other.example.edu:8080"] = ClusterTunnel.ForwardRecord(
                host: "other.example.edu", proxyJump: nil, localPort: 8718,
                targetHost: "localhost", remotePort: 8080)
            return store
        }

        let runner = ControllerStubRunner(busy: [8718])
        await runner.setDeadMasters(["other.example.edu"])
        let believed = await makeController(
            runner: runner, probe: Self.silent, store: stale(),
            appForwards: [appForward(targetHost: "c4-15")]
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(believed.appForward == .awaitsItsServer)
        #expect(
            await runner.recordedRunCalls()
                == [Self.masterCheck("other.example.edu"), Self.masterCheck("login.test")])

        // No app record: the listener is one no forward accounts for.
        let alone = ControllerStubRunner(busy: [8718])
        await alone.setDeadMasters(["other.example.edu"])
        let store = stale()
        let outcome = await makeController(
            runner: alone, probe: Self.silent, store: store
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(outcome.appForward == nil)
        #expect(
            outcome.message
                == "the listener on 127.0.0.1:8718 failed the server identity probe (no "
                + "answer), and the SteerLab forward record that names the port is another "
                + "site's: this command line's forward to localhost:8080 through "
                + "other.example.edu, whose SSH session is not alive, so that forward is "
                + "not what listens. " + Self.findWhatListens)
        #expect(await alone.calls(containing: "-O forward").isEmpty)
        #expect(await alone.calls(containing: "-O cancel").isEmpty)
        // The record is another site's, and is left as it is.
        #expect(store.records["ssh://other.example.edu:8080"]?.localPort == 8718)
    }

    /// Of several records of the app's on the port, one that points at this
    /// site's server makes it the wait, whatever its position among them.
    @Test func oneAppRecordThatPointsHereMakesItTheWaitWhateverItsPosition() async {
        let here = appForward(targetHost: "c4-15")
        let elsewhere = appForward(targetHost: "c4-11")
        for held in [[here, elsewhere], [elsewhere, here]] {
            let outcome = await makeController(
                runner: ControllerStubRunner(busy: [8718]), probe: Self.silent,
                store: MemoryForwardStore(), appForwards: held
            ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
            #expect(outcome.appForward == .awaitsItsServer)
        }
        let none = await makeController(
            runner: ControllerStubRunner(busy: [8718]), probe: Self.silent,
            store: MemoryForwardStore(), appForwards: [elsewhere, elsewhere]
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(none.appForward == .pointsElsewhere)
    }

    // MARK: A forward that carries HTTP to something else is not reinstalled

    private static let somethingElse = ClusterEndpointProbeResult(
        reachable: false, detail: "HTTP 404: Not Found", httpStatus: 404,
        failure: .answeredAsSomethingElse)

    /// This command line's own forward, to where the controller is now, and
    /// what answers through it is not this site's server. Cancelling it and
    /// installing it again changes nothing, and every repeat used to do it
    /// again. It is left as it is: three opens run nothing but the check of
    /// its master, which is alive.
    @Test func ourOwnForwardBehindWhichSomethingElseAnswersIsLeftAsItIs() async {
        let runner = ControllerStubRunner()
        await runner.setBusyPorts([8718])
        let store = MemoryForwardStore()
        store.records[Self.identity] = ClusterTunnel.ForwardRecord(
            host: "login.test", proxyJump: nil, localPort: 8718, targetHost: "c4-15",
            remotePort: 8080)
        let controller = makeController(
            runner: runner, probe: Self.somethingElse, store: store)

        for _ in 0..<3 {
            let outcome = await controller.open(
                site: site(), targetHost: "c4-15", persistedPort: 8718)
            #expect(outcome.observation == .up(localPort: 8718))
            #expect(!outcome.changed)
            #expect(outcome.appForward == nil)
            #expect(
                outcome.message
                    == "the forward on 127.0.0.1:8718 is this command line's own, and it "
                    + "points at c4-15:8080, where this site's server is now. What "
                    + "answers there is not this site's server (HTTP 404: Not Found). The "
                    + "forward was left as it is.")
            // What answered, for a caller that reports the forward alone.
            #expect(outcome.notThisSitesServer == "HTTP 404: Not Found")
        }
        #expect(
            await runner.recordedRunCalls()
                == Array(repeating: Self.masterCheck("login.test"), count: 3))
        #expect(store.records[Self.identity]?.targetHost == "c4-15")

        // Nothing answering at all is still repaired: cancel, then install.
        let silent = ControllerStubRunner()
        await silent.setBusyPorts([8718])
        await silent.setCancel(exit: 0, freesPorts: true)
        let repaired = await makeController(runner: silent, probe: Self.silent, store: store)
            .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(repaired.changed)
        #expect(repaired.notThisSitesServer == nil)
        #expect(await silent.calls(containing: "cancel").count == 1)
        #expect(await silent.calls(containing: "forward").count == 1)
    }

    /// This command line's own record is believed for that only where the
    /// SSH master for its host is alive. Nothing clears a record when its
    /// master dies, so the record can be an old one, with another listener
    /// on the port since. Then the path is the repair: the cancel is tried,
    /// fails, and says so. The answer used to be "this command line's own,
    /// left as it is", and then a registration failure that pointed at the
    /// site.
    @Test func ourOwnRecordIsBelievedOnlyWhereItsMasterIsAlive() async {
        func recorded() -> MemoryForwardStore {
            let store = MemoryForwardStore()
            store.records[Self.identity] = ClusterTunnel.ForwardRecord(
                host: "login.test", proxyJump: nil, localPort: 8718, targetHost: "c4-15",
                remotePort: 8080)
            return store
        }

        // The cancel fails, as it does with no master to ask.
        let runner = ControllerStubRunner(busy: [8718])
        await runner.setDeadMasters(["login.test"])
        await runner.setCancel(
            exit: 255, stderr: "Control socket connect: No such file or directory",
            freesPorts: false)
        let store = recorded()
        let outcome = await makeController(
            runner: runner, probe: Self.somethingElse, store: store
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        let reason = "could not cancel the stale forward on 127.0.0.1:8718: Control socket "
            + "connect: No such file or directory"
        #expect(outcome.observation == .conflicted(localPort: 8718, reason: reason))
        #expect(outcome.message == reason)
        #expect(outcome.notThisSitesServer == nil)
        #expect(!outcome.message.contains("left as it is"))
        let calls = await runner.recordedRunCalls()
        #expect(calls.first == Self.masterCheck("login.test"))
        #expect(await runner.calls(containing: "-O cancel").count == 1)
        #expect(await runner.calls(containing: "-O forward").isEmpty)
        // The record is kept: the forward was not cancelled.
        #expect(store.records[Self.identity]?.localPort == 8718)

        // Where the cancel goes through, the forward is installed again.
        let repairing = ControllerStubRunner(busy: [8718])
        await repairing.setDeadMasters(["login.test"])
        await repairing.setCancel(exit: 0, freesPorts: true)
        let repaired = await makeController(
            runner: repairing, probe: Self.somethingElse, store: recorded()
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(repaired.observation == .up(localPort: 8718))
        #expect(repaired.changed)
        #expect(await repairing.calls(containing: "-O cancel").count == 1)
        #expect(await repairing.calls(containing: "-O forward").count == 1)
    }

    /// The same for the Mac app's forward that points at this site's server:
    /// something else answering there is not a server that is still
    /// starting, so it is not the wait. The forward is left as it is, and
    /// the registration says what answered.
    @Test func theAppsForwardBehindWhichSomethingElseAnswersIsNotAWait() async {
        let runner = ControllerStubRunner()
        await runner.setBusyPorts([8718])
        let outcome = await makeController(
            runner: runner, probe: Self.somethingElse, store: MemoryForwardStore(),
            appForwards: [appForward(targetHost: "c4-15")]
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(outcome.observation == .up(localPort: 8718))
        #expect(outcome.appForward == nil)
        #expect(!outcome.changed)
        #expect(
            outcome.message
                == "the forward on 127.0.0.1:8718 is the Mac app's, and it points at "
                + "c4-15:8080, where this site's server is now. What answers there is not "
                + "this site's server (HTTP 404: Not Found). The forward was left as it is.")
        #expect(outcome.notThisSitesServer == "HTTP 404: Not Found")
        #expect(await runner.calls(containing: "-O forward").isEmpty)
        #expect(await runner.calls(containing: "-O cancel").isEmpty)
    }

    /// The app's record names another port, or there is none: the listener
    /// is one no record names. What holds such a port is usually an SSH
    /// session's forward, so the words do not steer anyone to end a session:
    /// find what listens first, and cancel a forward, not its session.
    @Test func aListenerNoRecordNamesIsSaidWithoutSteeringAnyoneToEndASession() async {
        for held in [[], [appForward(localPort: 8719, targetHost: "c4-15")]] {
            let runner = ControllerStubRunner()
            await runner.setBusyPorts([8718])
            let controller = makeController(
                runner: runner, probe: Self.silent, store: MemoryForwardStore(),
                appForwards: held)

            let outcome = await controller.open(
                site: site(), targetHost: "c4-15", persistedPort: 8718)

            #expect(outcome.appForward == nil)
            #expect(outcome.message == Self.noRecordNames)
            #expect(!outcome.message.contains("close whatever"))
            #expect(await runner.calls(containing: "-O forward").isEmpty)
            #expect(await runner.calls(containing: "-O cancel").isEmpty)
        }
    }

    /// The app's record is not asked for where it has nothing to settle: a
    /// forward that answers is adopted, and a forward a command-line record
    /// names is the command line's own to repair.
    @Test func theAppsRecordSettlesOnlyAListenerNothingElseAccountsFor() async {
        let elsewhere = [appForward(targetHost: "c4-11")]

        let answering = ControllerStubRunner()
        await answering.setBusyPorts([8718])
        let adopted = await makeController(
            runner: answering, store: MemoryForwardStore(), appForwards: elsewhere
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(adopted.observation == .up(localPort: 8718))
        #expect(adopted.appForward == nil)

        let ours = ControllerStubRunner()
        await ours.setBusyPorts([8718])
        await ours.setCancel(exit: 0, freesPorts: true)
        let store = MemoryForwardStore()
        store.records[Self.identity] = ClusterTunnel.ForwardRecord(
            host: "login.test", proxyJump: nil, localPort: 8718, targetHost: "c4-15",
            remotePort: 8080)
        let repaired = await makeController(
            runner: ours, probe: Self.silent, store: store, appForwards: elsewhere
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(repaired.observation == .up(localPort: 8718))
        #expect(repaired.appForward == nil)
        #expect(await ours.calls(containing: "cancel").count == 1)
    }

    // MARK: A forward that is another site's
    //
    // Two SSH sites that take turns can come to remember one local port: the
    // second opens its forward on the port the first one's closed forward
    // left free. A SteerLab server answers through that forward, and it is
    // the other site's. `open` adopted it as this site's forward, and the
    // observation called it `up`, so the next thing asked through it carried
    // this site's token.

    private static let othersKey = "ssh://other.example.edu:8080"

    private func othersForward(
        host: String = "someone@other.example.edu", targetHost: String = "node7"
    ) -> ClusterTunnel.ForwardRecord {
        ClusterTunnel.ForwardRecord(
            host: host, proxyJump: nil, localPort: 8718, targetHost: targetHost,
            remotePort: 8080)
    }

    private static let othersSaid = "another site's forward: this command line's forward "
        + "to node7:8080 through other.example.edu, whose SSH session is alive"
    private static let notAdopted = ", and this site's server is at c4-15:8080 through "
        + "login.test. The forward was not adopted for this site, and was left as it is."
    private static let closeTheOther = " `steerlab-cli cluster tunnel close` for the site "
        + "that forward serves closes it and frees the port, and a repeat then opens "
        + "this site's own forward."
    private static let adopted =
        "adopted the existing forward on 127.0.0.1:8718 (server identity verified)"

    @Test func aForwardAnotherSitesRecordNamesIsNotAdoptedThoughAServerAnswers() async {
        // The observation, with the node known and without it: the tunnel
        // verbs and the `--site` verbs ask without one.
        for node in ["c4-15", nil] {
            let store = MemoryForwardStore()
            store.records[Self.othersKey] = othersForward()
            let observed = await makeController(
                runner: ControllerStubRunner(busy: [8718]), store: store
            ).observe(site: site(), persistedPort: 8718, targetHost: node)
            #expect(
                observed == .conflicted(localPort: 8718, reason: Self.othersSaid),
                "\(node ?? "no node")")
        }

        // A server answers, as itself or with a refusal: neither is adopted.
        let answers: [(ClusterEndpointProbeResult, String)] = [
            (
                ClusterEndpointProbeResult(reachable: true, serverBuild: "steerlab-server 0.1.0"),
                "A SteerLab server answers through it"
            ),
            (
                HTTPClusterEndpointProbe.result(
                    forFailure: ClusterClient.ClientError.badResponse(
                        401, #"{"detail": "missing or invalid bearer token"}"#)),
                "A server answers through it, and refuses a request made without a token "
                    + "(HTTP 401)"
            ),
        ]
        for (probe, how) in answers {
            let runner = ControllerStubRunner(busy: [8718])
            let store = MemoryForwardStore()
            store.records[Self.othersKey] = othersForward()
            let outcome = await makeController(runner: runner, probe: probe, store: store)
                .open(site: site(), targetHost: "c4-15", persistedPort: 8718)

            let reason = "127.0.0.1:8718 is held by \(Self.othersSaid). \(how)"
                + Self.notAdopted
            #expect(outcome.observation == .conflicted(localPort: 8718, reason: reason), "\(how)")
            #expect(outcome.message == reason + Self.closeTheOther, "\(how)")
            #expect(outcome.forwardIdentity == nil)
            #expect(!outcome.changed)
            #expect(outcome.appForward == nil)
            #expect(outcome.notThisSitesServer == nil)
            // An account name is not part of where a forward points.
            #expect(!outcome.message.contains("someone"))
            // One command, the check of the other site's master. Nothing is
            // cancelled and nothing is installed, and no record is written
            // for this site.
            #expect(
                await runner.recordedRunCalls()
                    == [Self.masterCheck("someone@other.example.edu")], "\(how)")
            #expect(store.records[Self.identity] == nil)
            #expect(store.records[Self.othersKey] == othersForward())
        }
    }

    /// The other site's record is believed as every record is: where the SSH
    /// master for its host is alive, and where it does not lead to this
    /// site's server. Where it is not believed, what answers is adopted, as
    /// before.
    @Test func anotherSitesRecordIsBelievedOnlyWhereItCanHoldThePort() async {
        // Its master is not alive: it cannot be what listens.
        let dead = ControllerStubRunner(busy: [8718])
        await dead.setDeadMasters(["someone@other.example.edu"])
        let stale = MemoryForwardStore()
        stale.records[Self.othersKey] = othersForward()
        let overStale = makeController(runner: dead, store: stale)
        #expect(
            await overStale.observe(site: site(), persistedPort: 8718, targetHost: "c4-15")
                == .up(localPort: 8718))
        let adoptedOverStale = await overStale.open(
            site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(adoptedOverStale.observation == .up(localPort: 8718))
        #expect(adoptedOverStale.message == Self.adopted)

        // It names another port: nothing is asked, and no command is run.
        let quiet = ControllerStubRunner(busy: [8718])
        let elsewhere = MemoryForwardStore()
        var onAnotherPort = othersForward()
        onAnotherPort.localPort = 8719
        elsewhere.records[Self.othersKey] = onAnotherPort
        let alone = await makeController(runner: quiet, store: elsewhere)
            .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(alone.message == Self.adopted)
        #expect(await quiet.recordedRunCalls().isEmpty)

        // It leads to this site's server (a second profile of the same
        // server, under another account): the forward is one to adopt. With
        // another node it is not, once the node is known.
        for (node, leadsHere) in [("c4-15", true), ("c4-11", false)] {
            let twin = MemoryForwardStore()
            twin.records["ssh://login.test:8080#second"] = othersForward(
                host: "second@login.test", targetHost: node)
            let controller = makeController(
                runner: ControllerStubRunner(busy: [8718]), store: twin)
            let outcome = await controller.open(
                site: site(), targetHost: "c4-15", persistedPort: 8718)
            #expect((outcome.observation == .up(localPort: 8718)) == leadsHere, "\(node)")
            #expect((outcome.message == Self.adopted) == leadsHere, "\(node)")
            // Asked with no node, as the tunnel verbs ask, the same host and
            // remote port are all there is to compare.
            #expect(
                await controller.observe(site: site(), persistedPort: 8718, targetHost: nil)
                    == .up(localPort: 8718), "\(node)")
        }
    }

    /// This site's own record names the port as well. With its master alive
    /// the forward is this command line's as far as the records say, and it
    /// is adopted. With its master not alive the record is a leftover, and
    /// the other site's stands.
    @Test func thisSitesOwnLiveRecordOutranksAnotherSites() async {
        func both() -> MemoryForwardStore {
            let store = MemoryForwardStore()
            store.records[Self.identity] = ClusterTunnel.ForwardRecord(
                host: "login.test", proxyJump: nil, localPort: 8718, targetHost: "c4-15",
                remotePort: 8080)
            store.records[Self.othersKey] = othersForward()
            return store
        }

        let alive = ControllerStubRunner(busy: [8718])
        let ours = await makeController(runner: alive, store: both())
            .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(ours.observation == .up(localPort: 8718))
        #expect(ours.message == Self.adopted)
        // One check, of this site's own master. The other's is not asked.
        #expect(await alive.recordedRunCalls() == [Self.masterCheck("login.test")])

        let leftover = ControllerStubRunner(busy: [8718])
        await leftover.setDeadMasters(["login.test"])
        let store = both()
        let theirs = await makeController(runner: leftover, store: store)
            .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(
            theirs.message
                == "127.0.0.1:8718 is held by \(Self.othersSaid). A SteerLab server answers "
                + "through it" + Self.notAdopted + Self.closeTheOther)
        #expect(await leftover.calls(containing: "cancel").isEmpty)
        #expect(await leftover.calls(containing: "forward").isEmpty)
        // This site's leftover record is not this step's to remove.
        #expect(store.records[Self.identity]?.localPort == 8718)
    }

    /// The Mac app's forward for another site. Where nothing answered
    /// through it the answer already said whose it is; where a server
    /// answered, the forward was adopted. It is said the same way now, with
    /// the same act in the app.
    @Test func theAppsForwardForAnotherSiteIsNotAdoptedThoughAServerAnswers() async {
        let others = [appForward(host: "other.example.edu", targetHost: "localhost")]
        let said = "the Mac app's forward, which serves another site: it points at "
            + "localhost:8080 through other.example.edu"

        let runner = ControllerStubRunner(busy: [8718])
        let controller = makeController(
            runner: runner, store: MemoryForwardStore(), appForwards: others)
        #expect(
            await controller.observe(site: site(), persistedPort: 8718, targetHost: nil)
                == .conflicted(localPort: 8718, reason: said))
        let outcome = await controller.open(
            site: site(), targetHost: "c4-15", persistedPort: 8718)
        let message = "127.0.0.1:8718 is held by \(said). A SteerLab server answers "
            + "through it" + Self.notAdopted
        #expect(outcome.observation == .conflicted(localPort: 8718, reason: message))
        #expect(outcome.message == message)
        #expect(outcome.appForward == .servesAnotherSite)
        #expect(outcome.forwardIdentity == nil)
        #expect(await runner.calls(containing: "cancel").isEmpty)
        #expect(await runner.calls(containing: "forward").isEmpty)

        // The app's record is believed only where its master is alive.
        let dead = ControllerStubRunner(busy: [8718])
        await dead.setDeadMasters(["other.example.edu"])
        let overStale = await makeController(
            runner: dead, store: MemoryForwardStore(), appForwards: others
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(overStale.message == Self.adopted)

        // A record of the app's through this site's own host is not another
        // site's, wherever it points, and beside one the port is not read as
        // another site's. What answers is adopted, with no command run.
        for records in [
            [appForward(targetHost: "c4-11")],
            others + [appForward(targetHost: "c4-11")],
        ] {
            let quiet = ControllerStubRunner(busy: [8718])
            let same = await makeController(
                runner: quiet, store: MemoryForwardStore(), appForwards: records
            ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
            #expect(same.message == Self.adopted, "\(records.count)")
            #expect(await quiet.recordedRunCalls().isEmpty, "\(records.count)")
        }
    }

    /// A site that is used alone pays nothing for this: no record names its
    /// port but its own, and the observation runs no command.
    @Test func aSiteUsedAloneIsObservedWithNoCommand() async {
        for recorded in [true, false] {
            let runner = ControllerStubRunner(busy: [8718])
            let store = MemoryForwardStore()
            if recorded {
                store.records[Self.identity] = ClusterTunnel.ForwardRecord(
                    host: "login.test", proxyJump: nil, localPort: 8718,
                    targetHost: "c4-15", remotePort: 8080)
            }
            let controller = makeController(runner: runner, store: store)
            #expect(
                await controller.observe(site: site(), persistedPort: 8718, targetHost: "c4-15")
                    == .up(localPort: 8718), "\(recorded)")
            #expect(await runner.recordedRunCalls().isEmpty, "\(recorded)")
        }
    }

    // MARK: Reading the app's record

    /// The domains a SteerLab app writes its forward record to: the bundle
    /// identifier of the app this command line is in, the identifier a
    /// packaged app has by default, and the name a development build runs
    /// under. Each once, and a name that is no bundle identifier is not
    /// opened.
    @Test func theAppsPreferenceDomainsAreItsBundleIdentifierAndTheDevelopmentName() {
        typealias Reader = PreferencesClusterAppForwardReader
        #expect(
            Reader.appDomains(bundledAppIdentifier: nil)
                == ["org.steerlab.SteerLab", "SteerLabApp"])
        #expect(
            Reader.appDomains(bundledAppIdentifier: "org.steerlab.SteerLab")
                == ["org.steerlab.SteerLab", "SteerLabApp"])
        #expect(
            Reader.appDomains(bundledAppIdentifier: "org.example.Lab-Build")
                == ["org.example.Lab-Build", "org.steerlab.SteerLab", "SteerLabApp"])
        #expect(
            Reader.appDomains(bundledAppIdentifier: "../../Library/Preferences/x")
                == ["org.steerlab.SteerLab", "SteerLabApp"])
        #expect(CommandLineUpdate.packagedBundleIdentifier == "org.steerlab.SteerLab")
        #expect(ClusterConnectionStore.legacyAppDefaultsDomain == "SteerLabApp")
    }

    /// During a build script's launch check the live reader names no domain,
    /// so no preferences are opened. Otherwise it names the packaged
    /// identifier and the development name, after the bundle's own where
    /// there is one. Only the names are asked for here: nothing is read.
    @Test func theLiveReaderNamesNoDomainDuringALaunchCheck() async {
        let during = await LaunchCheckMode.withOverride(true) {
            PreferencesClusterAppForwardReader.live.domains()
        }
        #expect(during.isEmpty)
        let otherwise = await LaunchCheckMode.withOverride(false) {
            PreferencesClusterAppForwardReader.live.domains()
        }
        #expect(Array(otherwise.suffix(2)) == ["org.steerlab.SteerLab", "SteerLabApp"])
    }

    /// The reader decodes what each domain holds under the app's key, and
    /// passes over a domain that holds nothing or holds something else. The
    /// bytes are given by the test: no preferences are read.
    @Test func theReaderDecodesEachDomainsRecordAndPassesOverTheRest() throws {
        let held = appForward(targetHost: "c4-15")
        let bytes = try JSONEncoder().encode(held)
        let reader = PreferencesClusterAppForwardReader(
            domains: { ["org.steerlab.SteerLab", "SteerLabApp", "org.example.Empty"] },
            data: { domain in
                switch domain {
                case "org.steerlab.SteerLab": bytes
                case "SteerLabApp": Data("not a record".utf8)
                default: nil
                }
            })
        #expect(reader.appForwards() == [held])
        #expect(
            PreferencesClusterAppForwardReader(domains: { [] }, data: { _ in bytes })
                .appForwards().isEmpty)
    }

    // MARK: A forward that was not installed says why, and with which exit code

    /// The outcome carries the exit code of the `ssh -O forward` that failed,
    /// so that a caller can tell a lost session (255, ssh's own) from a
    /// forward the master refused. With 255 the message says that the session
    /// was lost, after what ssh said.
    @Test func aForwardThatWasNotInstalledCarriesItsExitCodeAndSaysALostSession() async {
        let refusedRunner = ControllerStubRunner()
        await refusedRunner.setForwardExit(1)
        let refused = await makeController(runner: refusedRunner, store: MemoryForwardStore())
            .open(site: site(), targetHost: "c4-15", persistedPort: nil)
        #expect(refused.commandExitCode == 1)
        #expect(refused.message == "could not install the SSH forward: forward failed")
        if case .conflicted = refused.observation {} else {
            Issue.record("a forward that was not installed is not up: \(refused.observation)")
        }

        let lostRunner = ControllerStubRunner()
        await lostRunner.setForwardExit(255)
        let lost = await makeController(runner: lostRunner, store: MemoryForwardStore())
            .open(site: site(), targetHost: "c4-15", persistedPort: nil)
        #expect(lost.commandExitCode == 255)
        #expect(
            lost.message
                == "could not install the SSH forward: forward failed. The SSH session to "
                + "the site was lost, most likely: 255 is the exit code ssh gives for a failure of its own.")

        // A forward that was installed names no exit code.
        let installed = await makeController(
            runner: ControllerStubRunner(), store: MemoryForwardStore()
        ).open(site: site(), targetHost: "c4-15", persistedPort: nil)
        #expect(installed.commandExitCode == nil)
        if case .up = installed.observation {} else {
            Issue.record("expected the forward to be up: \(installed.observation)")
        }
    }
}
