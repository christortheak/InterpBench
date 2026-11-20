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
    private(set) var runCalls: [[String]] = []

    func setBusyPorts(_ ports: Set<Int>) { busyPorts = ports }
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

    /// The app's record names this port and another target: another node on
    /// the same host, or another site's host. The port is the app's, and
    /// waiting changes nothing. The message says where the forward points.
    @Test func theAppsForwardToAnotherTargetIsSaidAndIsLeftAlone() async {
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
            (
                appForward(host: "someone@other.example.edu", targetHost: "localhost"),
                "127.0.0.1:8718 is held by the Mac app's forward, which points at "
                    + "localhost:8080 through other.example.edu. That is not where this "
                    + "site's server is now (c4-15:8080 through login.test), and nothing "
                    + "answers as a SteerLab server through it (no answer)."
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
            // An account name is not part of where the forward points.
            #expect(!outcome.message.contains("someone"))
            #expect(await runner.calls(containing: "-O forward").isEmpty)
            #expect(await runner.calls(containing: "-O cancel").isEmpty)
        }
        // What closes the forward is an act in the app. It names no SSH
        // session and no process.
        let repair = ClusterTunnelOpenOutcome.closeTheAppForward
        #expect(repair.hasPrefix("In the Mac app, choose Disconnect in the connection menu"))
        for word in ["ssh", "SSH session", "process", "kill", "-O"] {
            #expect(!repair.contains(word), "the repair names \(word)")
        }
    }

    /// The app's record names another port, or there is none: as it was.
    @Test func aListenerNoRecordNamesAnswersAsItDid() async {
        for held in [[], [appForward(localPort: 8719, targetHost: "c4-15")]] {
            let runner = ControllerStubRunner()
            await runner.setBusyPorts([8718])
            let controller = makeController(
                runner: runner, probe: Self.silent, store: MemoryForwardStore(),
                appForwards: held)

            let outcome = await controller.open(
                site: site(), targetHost: "c4-15", persistedPort: 8718)

            #expect(outcome.appForward == nil)
            #expect(
                outcome.message
                    == "the listener on 127.0.0.1:8718 failed the server identity probe "
                    + "(no answer) and no SteerLab forward record names it — close "
                    + "whatever holds the port")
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
