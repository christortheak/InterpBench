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
    /// The process id a host's SSH master gives in its answer to `-O check`.
    /// A host that is not here answers without one.
    private var masterProcessIDs: [String: Int] = [:]
    /// The process ids `lsof` shows listening on a port. A port that is not
    /// here shows none, and whose it is is then read from the records alone.
    private var listeners: [Int: Set<Int>] = [:]
    private(set) var runCalls: [[String]] = []

    init(busy: Set<Int> = []) { busyPorts = busy }

    func setBusyPorts(_ ports: Set<Int>) { busyPorts = ports }
    func setDeadMasters(_ hosts: Set<String>) { deadMasters = hosts }
    func setMasterProcessIDs(_ processIDs: [String: Int]) { masterProcessIDs = processIDs }
    func setListeners(_ processIDs: Set<Int>, on port: Int) { listeners[port] = processIDs }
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
        if executablePath == "/usr/sbin/lsof" {
            // As `lsof -Fp` prints: a process line and a descriptor line for
            // each listener, and exit 1 where nothing listens.
            let port = arguments.compactMap {
                $0.hasPrefix("-iTCP:") ? Int($0.dropFirst("-iTCP:".count)) : nil
            }.first
            let shown = port.flatMap { listeners[$0] } ?? []
            return TunnelProcessResult(
                exitCode: shown.isEmpty ? 1 : 0,
                standardOutput: shown.sorted().map { "p\($0)\nf7\n" }.joined(),
                standardError: "")
        }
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
        if arguments.contains("-O"), arguments.contains("check"),
            let host = arguments.last, let processID = masterProcessIDs[host]
        {
            // ssh answers on standard error, with a carriage return.
            return TunnelProcessResult(
                exitCode: 0, standardOutput: "",
                standardError: "Master running (pid=\(processID))\r\n")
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

    /// The whole `lsof` for what listens on the port: asked once, before any
    /// master, where a record that is not this site's names the port.
    private static let listenerCheck =
        ["/usr/sbin/lsof", "-nP", "-iTCP:8718", "-sTCP:LISTEN", "-Fp"]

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
            // control path, for the record's host. A record through another
            // host is one that could be another site's forward, so what
            // listens is asked first, and shows nothing here.
            #expect(
                await runner.recordedRunCalls()
                    == (held.host == "login.test" ? [] : [Self.listenerCheck])
                    + [Self.masterCheck(held.host)])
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
        #expect(
            await shared.recordedRunCalls()
                == [Self.listenerCheck, Self.masterCheck("other.example.edu")])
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
        // What listens, which shows nothing here, and then two checks.
        // The other site's master, and the app's: the app's record leads to
        // this site's server, so the port is not read as another site's on
        // the other record alone. Nothing answers through it, though, and
        // that answer still passes the app's record over.
        #expect(
            await runner.recordedRunCalls()
                == [
                    Self.listenerCheck, Self.masterCheck("someone@other.example.edu"),
                    Self.masterCheck("login.test"),
                ])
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
                == [
                    Self.listenerCheck, Self.masterCheck("other.example.edu"),
                    Self.masterCheck("login.test"),
                ])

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
    /// 8718 is not this site's own port (`preferredLocalPort`, 8762 for
    /// this host), so the site that forgets the port is this one.
    private static let thisSiteForgetsThePort = " `steerlab-cli cluster disconnect` for "
        + "this site clears the port it remembers, and a repeat then opens this site's "
        + "own forward on another port. The other forward stays as it is."
    private static let theOtherSiteForgetsThePort = "`steerlab-cli cluster disconnect` "
        + "for the site that forward serves closes it and clears the port that site "
        + "remembers, and a repeat then opens this site's own forward."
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
            #expect(outcome.message == reason + Self.thisSiteForgetsThePort, "\(how)")
            #expect(outcome.forwardIdentity == nil)
            #expect(!outcome.changed)
            #expect(outcome.appForward == nil)
            #expect(outcome.notThisSitesServer == nil)
            // An account name is not part of where a forward points.
            #expect(!outcome.message.contains("someone"))
            // What listens, which shows nothing here, and the check of the
            // other site's master. Nothing is cancelled and nothing is
            // installed, and no record is written for this site.
            #expect(
                await runner.recordedRunCalls()
                    == [Self.listenerCheck, Self.masterCheck("someone@other.example.edu")],
                "\(how)")
            #expect(outcome.heldByAnotherSitesForward)
            #expect(store.records[Self.identity] == nil)
            #expect(store.records[Self.othersKey] == othersForward())
        }
    }

    /// Of several records of other sites that name the port, one whose SSH
    /// master is alive is given: it is the likelier holder, and a record
    /// whose master is not alive cannot be what listens. They are asked in
    /// the order of their keys. Where none is alive the first is given, as
    /// one that is not what listens.
    @Test func ofSeveralOtherSitesRecordsOneWhoseMasterIsAliveIsGiven() async {
        func two() -> MemoryForwardStore {
            let store = MemoryForwardStore()
            store.records["ssh://a.example.edu:8080"] = othersForward(
                host: "a.example.edu", targetHost: "node1")
            store.records["ssh://b.example.edu:8080"] = othersForward(
                host: "b.example.edu", targetHost: "node2")
            return store
        }

        let runner = ControllerStubRunner(busy: [8718])
        await runner.setDeadMasters(["a.example.edu"])
        let observed = await makeController(runner: runner, store: two())
            .observe(site: site(), persistedPort: 8718, targetHost: "c4-15")
        #expect(
            observed
                == .conflicted(
                    localPort: 8718,
                    reason: "another site's forward: this command line's forward to "
                        + "node2:8080 through b.example.edu, whose SSH session is alive"))
        #expect(
            await runner.recordedRunCalls()
                == [
                    Self.listenerCheck, Self.masterCheck("a.example.edu"),
                    Self.masterCheck("b.example.edu"),
                ])

        let dead = ControllerStubRunner(busy: [8718])
        await dead.setDeadMasters(["a.example.edu", "b.example.edu"])
        let outcome = await makeController(runner: dead, probe: Self.silent, store: two())
            .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(
            outcome.message.contains(
                "this command line's forward to node1:8080 through a.example.edu, whose "
                    + "SSH session is not alive"))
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

    /// Another site's record names the port with its master alive, and so
    /// does a record of the app's that leads to this site's server. The other
    /// site's record can be a leftover (nothing clears one when its forward
    /// goes) whose master is alive again, while what listens is the app's
    /// forward for this site: the peer case, which is adopted as it always
    /// was. Where the app's record cannot be believed, or points at another
    /// node, the other site's record stands. (By the records alone: `lsof`
    /// shows nothing in this test.)
    @Test func theAppsForwardToThisSitesServerStandsBeforeAnotherSitesRecord() async {
        func withOther() -> MemoryForwardStore {
            let store = MemoryForwardStore()
            store.records[Self.othersKey] = othersForward()
            return store
        }

        let runner = ControllerStubRunner(busy: [8718])
        let controller = makeController(
            runner: runner, store: withOther(),
            appForwards: [appForward(targetHost: "c4-15")])
        #expect(
            await controller.observe(site: site(), persistedPort: 8718, targetHost: "c4-15")
                == .up(localPort: 8718))
        let adopted = await controller.open(
            site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(adopted.observation == .up(localPort: 8718))
        #expect(adopted.message == Self.adopted)
        #expect(!adopted.heldByAnotherSitesForward)

        // The app's master is not alive: its record holds nothing.
        let dead = ControllerStubRunner(busy: [8718])
        await dead.setDeadMasters(["login.test"])
        let unbelieved = await makeController(
            runner: dead, store: withOther(),
            appForwards: [appForward(targetHost: "c4-15")]
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(
            unbelieved.message
                == "127.0.0.1:8718 is held by \(Self.othersSaid). A SteerLab server answers "
                + "through it" + Self.notAdopted + Self.thisSiteForgetsThePort)

        // The app's forward points at another node of this site's host: it
        // does not lead to this site's server, and its host is not asked.
        let elsewhere = ControllerStubRunner(busy: [8718])
        let other = await makeController(
            runner: elsewhere, store: withOther(),
            appForwards: [appForward(targetHost: "c4-11")]
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(other.observation != .up(localPort: 8718))
        #expect(
            await elsewhere.recordedRunCalls()
                == [Self.listenerCheck, Self.masterCheck("someone@other.example.edu")])
    }

    // MARK: The process that listens
    //
    // Nothing clears a forward record when its forward goes. So this site's
    // own record and another site's can both name the port with both SSH
    // sessions alive: this site opened the port, its session lapsed, the
    // other site opened its forward on the freed port, and this site was
    // signed in to again. The records cannot say which forward is there. The
    // process that listens can: a forward SteerLab opens is held by the SSH
    // session for its host, and `ssh -O check` gives that session's process
    // id.

    private static let ownSession = 501
    private static let othersSession = 502
    private static let othersListens = "another site's forward: this command line's "
        + "forward to node7:8080 through other.example.edu, whose SSH session is what "
        + "listens on the port"

    /// A runner whose two sessions are alive, with their process ids, and
    /// `listening` on the port.
    private func twoSessions(listening: Set<Int>) async -> ControllerStubRunner {
        let runner = ControllerStubRunner(busy: [8718])
        await runner.setMasterProcessIDs([
            "login.test": Self.ownSession, "someone@other.example.edu": Self.othersSession,
        ])
        await runner.setListeners(listening, on: 8718)
        return runner
    }

    /// Both records name the port, and both sessions are alive.
    private func bothRecords() -> MemoryForwardStore {
        let store = MemoryForwardStore()
        store.records[Self.identity] = ClusterTunnel.ForwardRecord(
            host: "login.test", proxyJump: nil, localPort: 8718, targetHost: "c4-15",
            remotePort: 8080)
        store.records[Self.othersKey] = othersForward()
        return store
    }

    /// The other site's session is what listens: this site's own record is
    /// the leftover, and the port is the other site's. It was read as this
    /// site's on the own record alone, the other site's server was adopted,
    /// and the next reading showed it this site's token.
    @Test func thisSitesLeftoverRecordDoesNotMakeAnotherSitesForwardThisSites() async {
        for node in ["c4-15", nil] {
            let observed = await makeController(
                runner: await twoSessions(listening: [Self.othersSession]),
                store: bothRecords()
            ).observe(site: site(), persistedPort: 8718, targetHost: node)
            #expect(
                observed == .conflicted(localPort: 8718, reason: Self.othersListens),
                "\(node ?? "no node")")
        }

        let runner = await twoSessions(listening: [Self.othersSession])
        let store = bothRecords()
        let outcome = await makeController(runner: runner, store: store)
            .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        let reason = "127.0.0.1:8718 is held by \(Self.othersListens). A SteerLab server "
            + "answers through it" + Self.notAdopted
        #expect(outcome.observation == .conflicted(localPort: 8718, reason: reason))
        #expect(outcome.message == reason + Self.thisSiteForgetsThePort)
        #expect(outcome.heldByAnotherSitesForward)
        #expect(outcome.forwardIdentity == nil)
        // What listens, this site's own session, and the other site's.
        // Nothing is cancelled or installed, and both records stay.
        #expect(
            await runner.recordedRunCalls()
                == [
                    Self.listenerCheck, Self.masterCheck("login.test"),
                    Self.masterCheck("someone@other.example.edu"),
                ])
        #expect(store.records[Self.identity]?.localPort == 8718)
        #expect(store.records[Self.othersKey] == othersForward())
    }

    /// This site's leftover record names another node than the controller
    /// is on now, and the other site's session is what listens. Whose the
    /// forward is comes first: the port is the other site's, and it is not
    /// read as a stale forward of this site's. Read as stale, `open` went
    /// on to cancel this site's record, which fails, and answered "could
    /// not cancel the stale forward" with no word of whose the port is.
    @Test func aLeftoverRecordForAnotherNodeIsNotAStaleForwardOfThisSites() async {
        func leftover() -> MemoryForwardStore {
            let store = bothRecords()
            store.records[Self.identity] = oldForward()
            return store
        }
        let observed = await makeController(
            runner: await twoSessions(listening: [Self.othersSession]), store: leftover()
        ).observe(site: site(), persistedPort: 8718, targetHost: "c4-15")
        #expect(observed == .conflicted(localPort: 8718, reason: Self.othersListens))

        let runner = await twoSessions(listening: [Self.othersSession])
        let store = leftover()
        let outcome = await makeController(runner: runner, store: store)
            .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(
            outcome.message
                == "127.0.0.1:8718 is held by \(Self.othersListens). A SteerLab server "
                + "answers through it" + Self.notAdopted + Self.thisSiteForgetsThePort)
        #expect(outcome.heldByAnotherSitesForward)
        #expect(await runner.calls(containing: "-O cancel").isEmpty)
        #expect(await runner.calls(containing: "-O forward").isEmpty)
        #expect(store.records[Self.identity] == oldForward())

        // This site's own session is what listens: the forward is this
        // site's, and it points at the node the controller left. Stale, as
        // it was.
        let own = await makeController(
            runner: await twoSessions(listening: [Self.ownSession]), store: leftover()
        ).observe(site: site(), persistedPort: 8718, targetHost: "c4-15")
        #expect(
            own
                == .stale(
                    localPort: 8718,
                    reason: "forward targets c4-11 but the controller now runs on c4-15"))
    }

    /// Another site's forward holds the port, and what answers through it is
    /// not a SteerLab server, or nothing answers. The port is the other
    /// forward's all the same. With this site's leftover record beside it
    /// and this site's session alive, `open` answered "the forward … is this
    /// command line's own" (`up`, and `ready` from `tunnel open`) for an
    /// answer that is not a SteerLab server, and tried to cancel this site's
    /// record where nothing answered.
    @Test func anotherSitesForwardIsNotThisSitesWhateverAnswersThroughIt() async {
        let notFound = ClusterEndpointProbeResult(
            reachable: false, detail: "HTTP 404: Not Found", httpStatus: 404,
            failure: .answeredAsSomethingElse)
        let notAServer = "What answers through it is not a SteerLab server in working "
            + "order (HTTP 404: Not Found)"
        let nothing = "Nothing answered through it (no answer)"
        // An HTTP answer that a wait may change is an answer, and is not
        // said as nothing.
        let badGateway = ClusterEndpointProbeResult(
            reachable: false, detail: "HTTP 502: Bad Gateway", httpStatus: 502,
            failure: .mayChangeByWaiting)
        let noServer = "No SteerLab server answers through it (HTTP 502: Bad Gateway)"
        for (probe, answers) in [
            (notFound, notAServer), (Self.silent, nothing), (badGateway, noServer),
        ] {
            let runner = await twoSessions(listening: [Self.othersSession])
            let store = bothRecords()
            let outcome = await makeController(runner: runner, probe: probe, store: store)
                .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
            let reason = "127.0.0.1:8718 is held by \(Self.othersListens). " + answers
                + Self.notAdopted
            #expect(
                outcome.observation == .conflicted(localPort: 8718, reason: reason),
                "\(answers)")
            #expect(outcome.message == reason + Self.thisSiteForgetsThePort, "\(answers)")
            #expect(outcome.heldByAnotherSitesForward)
            #expect(outcome.forwardIdentity == nil)
            #expect(outcome.notThisSitesServer == nil)
            #expect(await runner.calls(containing: "-O cancel").isEmpty)
            #expect(await runner.calls(containing: "-O forward").isEmpty)
            #expect(store.records[Self.identity]?.localPort == 8718)
            #expect(store.records[Self.othersKey] == othersForward())
        }

        // By the records alone (nothing is known to listen), with no record
        // of this site's: the same answer, in the words the records allow.
        // It was "the listener … failed the server identity probe … That
        // forward is the likely holder of the port".
        let alive = ControllerStubRunner(busy: [8718])
        let others = MemoryForwardStore()
        others.records[Self.othersKey] = othersForward()
        let byTheRecords = await makeController(
            runner: alive, probe: Self.silent, store: others
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(
            byTheRecords.message
                == "127.0.0.1:8718 is held by \(Self.othersSaid). " + nothing
                + Self.notAdopted + Self.thisSiteForgetsThePort)
        #expect(byTheRecords.heldByAnotherSitesForward)
        #expect(await alive.calls(containing: "-O forward").isEmpty)

        // The Mac app's forward for another site, whose session listens,
        // beside this site's leftover record: the app's forward, in the
        // words that case has always had, and not this command line's own.
        let app = ControllerStubRunner(busy: [8718])
        await app.setMasterProcessIDs([
            "login.test": Self.ownSession, "other.example.edu": Self.othersSession,
        ])
        await app.setListeners([Self.othersSession], on: 8718)
        let own = MemoryForwardStore()
        own.records[Self.identity] = bothRecords().records[Self.identity]
        let held = await makeController(
            runner: app, probe: notFound, store: own,
            appForwards: [appForward(host: "other.example.edu", targetHost: "node7")]
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(held.appForward == .servesAnotherSite)
        #expect(
            held.message
                == "127.0.0.1:8718 is held by the Mac app's forward, which serves another "
                + "site: it points at node7:8080 through other.example.edu. That is not "
                + "where this site's server is now (c4-15:8080 through login.test), and "
                + "nothing answers as a SteerLab server through it (HTTP 404: Not Found).")
        #expect(held.observation == .conflicted(localPort: 8718, reason: held.message))
        #expect(await app.calls(containing: "-O cancel").isEmpty)
    }

    /// A forward that was installed proves that nothing listened on the
    /// port, so every other site's record that names the port is of a
    /// forward that is gone, and is removed. Two profiles through one SSH
    /// host share one session, so the process that listens cannot tell
    /// their forwards apart: with the other profile's leftover record still
    /// there, that profile read this forward as its own, adopted it, and
    /// showed this site's server its token.
    @Test func aForwardThatWasInstalledClearsOtherSitesRecordsOfThePort() async {
        let sameHost = "ssh://login.test:9090"
        let otherProfile = ClusterTunnel.ForwardRecord(
            host: "login.test", proxyJump: nil, localPort: 8718, targetHost: "c4-11",
            remotePort: 9090)
        let elsewhere = "ssh://third.example.edu:8080"
        func records() -> MemoryForwardStore {
            let store = MemoryForwardStore()
            store.records[sameHost] = otherProfile
            store.records[Self.othersKey] = othersForward()
            store.records[elsewhere] = ClusterTunnel.ForwardRecord(
                host: "third.example.edu", proxyJump: nil, localPort: 8719,
                targetHost: "node1", remotePort: 8080)
            return store
        }

        let store = records()
        let outcome = await makeController(runner: ControllerStubRunner(), store: store)
            .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(outcome.message == "forward installed on 127.0.0.1:8718")
        #expect(store.records[Self.identity]?.targetHost == "c4-15")
        #expect(store.records[sameHost] == nil)
        #expect(store.records[Self.othersKey] == nil)
        // A record that names another port is left.
        #expect(store.records[elsewhere]?.localPort == 8719)

        // A forward that could not be installed proves nothing.
        let refused = ControllerStubRunner()
        await refused.setForwardExit(255)
        let kept = records()
        _ = await makeController(runner: refused, store: kept)
            .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(kept.records[sameHost] == otherProfile)
        #expect(kept.records[Self.othersKey] == othersForward())
        #expect(kept.records[Self.identity] == nil)

        // What the clearing leaves for this site, once the other profile
        // has installed its forward on the port: that profile's record
        // alone. The one session listens, and the forward is the other
        // profile's.
        let shared = ControllerStubRunner(busy: [8718])
        await shared.setMasterProcessIDs(["login.test": Self.ownSession])
        await shared.setListeners([Self.ownSession], on: 8718)
        let alone = MemoryForwardStore()
        alone.records[sameHost] = otherProfile
        #expect(
            await makeController(runner: shared, store: alone)
                .observe(site: site(), persistedPort: 8718, targetHost: "c4-15")
                == .conflicted(
                    localPort: 8718,
                    reason: "another site's forward: this command line's forward to "
                        + "c4-11:9090 through login.test, whose SSH session is what "
                        + "listens on the port"))
        // Not settled: two such records from before the clearing. Both name
        // the port through the one session, the process cannot say which
        // forward is there, and this site's own stands first.
        alone.records[Self.identity] = bothRecords().records[Self.identity]
        #expect(
            await makeController(runner: shared, store: alone)
                .observe(site: site(), persistedPort: 8718, targetHost: "c4-15")
                == .up(localPort: 8718))
    }

    /// This site's own session is what listens: the other site's record is
    /// the leftover, and the forward is adopted. The other site's session
    /// is not asked.
    @Test func thisSitesSessionThatListensMakesTheForwardThisSites() async {
        let runner = await twoSessions(listening: [Self.ownSession])
        let controller = makeController(runner: runner, store: bothRecords())
        #expect(
            await controller.observe(site: site(), persistedPort: 8718, targetHost: "c4-15")
                == .up(localPort: 8718))
        #expect(
            await runner.recordedRunCalls()
                == [Self.listenerCheck, Self.masterCheck("login.test")])
        let outcome = await controller.open(
            site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(outcome.observation == .up(localPort: 8718))
        #expect(outcome.message == Self.adopted)

        // The app's forward for this site, which this site's session holds,
        // beside another site's leftover record whose session is alive. The
        // other site's session is not asked.
        let peer = await twoSessions(listening: [Self.ownSession])
        let store = MemoryForwardStore()
        store.records[Self.othersKey] = othersForward()
        let adopted = await makeController(
            runner: peer, store: store, appForwards: [appForward(targetHost: "c4-15")]
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(adopted.message == Self.adopted)
        #expect(
            await peer.recordedRunCalls()
                == [Self.listenerCheck, Self.masterCheck("login.test")])
    }

    /// The process settles it against a record of the app's as well: the
    /// other site's session listens, so the app's record that leads here is
    /// the leftover. And a record of the app's through another host whose
    /// session listens is the forward on the port, though another record of
    /// the app's goes through this site's own host. By the records alone
    /// that pair is not read as another site's.
    @Test func theProcessThatListensOutranksWhatTheAppsRecordsSay() async {
        let store = MemoryForwardStore()
        store.records[Self.othersKey] = othersForward()
        let observed = await makeController(
            runner: await twoSessions(listening: [Self.othersSession]), store: store,
            appForwards: [appForward(targetHost: "c4-15")]
        ).observe(site: site(), persistedPort: 8718, targetHost: "c4-15")
        #expect(observed == .conflicted(localPort: 8718, reason: Self.othersListens))

        let apps = [
            appForward(targetHost: "c4-11"),
            appForward(host: "someone@other.example.edu", targetHost: "localhost"),
        ]
        let said = "the Mac app's forward, which serves another site: it points at "
            + "localhost:8080 through other.example.edu"
        let theirs = await makeController(
            runner: await twoSessions(listening: [Self.othersSession]),
            store: MemoryForwardStore(), appForwards: apps
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(
            theirs.message
                == "127.0.0.1:8718 is held by \(said). A SteerLab server answers through "
                + "it" + Self.notAdopted)
        #expect(theirs.appForward == .servesAnotherSite)
        #expect(!theirs.heldByAnotherSitesForward)

        // The same pair where this site's session listens: adopted.
        let ours = await makeController(
            runner: await twoSessions(listening: [Self.ownSession]),
            store: MemoryForwardStore(), appForwards: apps
        ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(ours.message == Self.adopted)
    }

    /// Where the process does not settle it, the records do, as before: what
    /// listens is no session a record names (a forward typed by hand, say),
    /// a session's answer gives no process id, or `lsof` shows nothing.
    @Test func whereNoRecordedSessionListensTheRecordsAreRead() async {
        // Neither session is what listens. This site's own record, with its
        // session alive, stands first by the records.
        let neither = await twoSessions(listening: [999])
        let ours = await makeController(runner: neither, store: bothRecords())
            .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(ours.message == Self.adopted)

        // The same with no record of this site's: the other site's record,
        // whose session is alive, is believed, and said as the records say.
        let store = MemoryForwardStore()
        store.records[Self.othersKey] = othersForward()
        let theirs = await makeController(
            runner: await twoSessions(listening: [999]), store: store
        ).observe(site: site(), persistedPort: 8718, targetHost: "c4-15")
        #expect(theirs == .conflicted(localPort: 8718, reason: Self.othersSaid))

        // The other site's session listens, and its answer gives no process
        // id: it is not known to listen, and the records are read.
        let unread = ControllerStubRunner(busy: [8718])
        await unread.setMasterProcessIDs(["login.test": Self.ownSession])
        await unread.setListeners([Self.othersSession], on: 8718)
        let byTheRecords = await makeController(runner: unread, store: bothRecords())
            .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(byTheRecords.message == Self.adopted)
    }

    /// What frees the port depends on whose own port it is. Each SSH site
    /// has one (a hash of its host, 8762 for this site), and two sites stop
    /// meeting on a port once the one that is not on its own port forgets
    /// it. On this site's own port, that is the other site.
    @Test func whatFreesThePortIsTheSiteThatIsNotOnItsOwnPortForgettingIt() async throws {
        let own = try #require(site().preferredLocalPort)
        #expect(own == 8762)
        func open(listening: Set<Int>) async -> ClusterTunnelOpenOutcome {
            let runner = ControllerStubRunner(busy: [own])
            await runner.setMasterProcessIDs([
                "login.test": Self.ownSession,
                "someone@other.example.edu": Self.othersSession,
            ])
            await runner.setListeners(listening, on: own)
            let store = MemoryForwardStore()
            var others = othersForward()
            others.localPort = own
            store.records[Self.othersKey] = others
            return await makeController(runner: runner, store: store)
                .open(site: site(), targetHost: "c4-15", persistedPort: own)
        }

        // The other site's session is what listens: its `disconnect` closes
        // the forward, and the sentence says so outright.
        let proved = await open(listening: [Self.othersSession])
        #expect(
            proved.message
                == "127.0.0.1:8762 is held by \(Self.othersListens). A SteerLab server "
                + "answers through it" + Self.notAdopted + " " + Self.theOtherSiteForgetsThePort)
        // The records are all that says so: the sentence says where it
        // holds.
        let recorded = await open(listening: [])
        #expect(
            recorded.message
                == "127.0.0.1:8762 is held by \(Self.othersSaid). A SteerLab server answers "
                + "through it" + Self.notAdopted
                + " Where that forward is what holds the port, "
                + Self.theOtherSiteForgetsThePort)
    }

    /// The process id is read from ssh's own answer, and the listeners from
    /// `lsof`'s process lines.
    @Test func theSessionsProcessIDIsReadFromItsAnswer() {
        typealias Controller = SSHClusterTunnelController
        #expect(Controller.masterProcessID(inAnswer: "Master running (pid=4242)\r\n") == 4242)
        #expect(Controller.masterProcessID(inAnswer: "\nMaster running (pid=7)") == 7)
        #expect(Controller.masterProcessID(inAnswer: "") == nil)
        #expect(
            Controller.masterProcessID(
                inAnswer: "Control socket connect(/tmp/cm): No such file or directory") == nil)
        #expect(Controller.lsofExecutablePath == "/usr/sbin/lsof")
        #expect(
            Controller.listenerArguments(port: 8718)
                == ["-nP", "-iTCP:8718", "-sTCP:LISTEN", "-Fp"])
    }

    /// This site's own record names the port as well. With its master alive
    /// the forward is this command line's as far as the records say, and it
    /// is adopted. With its master not alive the record is a leftover, and
    /// the other site's stands. (By the records alone: `lsof` shows nothing
    /// in this test. Where it shows what listens, that settles it.)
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
        // What listens, and one check, of this site's own master. The
        // other's is not asked.
        #expect(
            await alive.recordedRunCalls()
                == [Self.listenerCheck, Self.masterCheck("login.test")])

        let leftover = ControllerStubRunner(busy: [8718])
        await leftover.setDeadMasters(["login.test"])
        let store = both()
        let theirs = await makeController(runner: leftover, store: store)
            .open(site: site(), targetHost: "c4-15", persistedPort: 8718)
        #expect(
            theirs.message
                == "127.0.0.1:8718 is held by \(Self.othersSaid). A SteerLab server answers "
                + "through it" + Self.notAdopted + Self.thisSiteForgetsThePort)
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
        // another site's by the records. What answers is adopted. Alone, no
        // command is run. Beside a record through another host, what listens
        // is asked, and shows nothing here.
        for records in [
            [appForward(targetHost: "c4-11")],
            others + [appForward(targetHost: "c4-11")],
        ] {
            let quiet = ControllerStubRunner(busy: [8718])
            let same = await makeController(
                runner: quiet, store: MemoryForwardStore(), appForwards: records
            ).open(site: site(), targetHost: "c4-15", persistedPort: 8718)
            #expect(same.message == Self.adopted, "\(records.count)")
            #expect(
                await quiet.recordedRunCalls()
                    == (records.count == 1 ? [] : [Self.listenerCheck]),
                "\(records.count)")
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
