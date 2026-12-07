import Foundation
import Testing

@testable import ExperimentKit

/// What the toolbar's connection menu says about the Python engine on this
/// Mac, held against the engine's real state.
///
/// A field report: a researcher started the engine from the app. The toolbar
/// said "Connected", the menu under it still offered "Connect", and nothing
/// in the menu stopped the engine. Two causes, one in each half of the menu.
/// The connect control only knew how to say "Disconnect" for an SSH site, so
/// a server reached by its address always read "Connect". And the engine
/// setup starts the server itself and keeps no handle to it, while the menu's
/// Stop belongs to `LocalServerController`, which looked for a running server
/// once, when the app opened.
struct ConnectionMenuActionTests {

    @Test func aConnectedServerReachedByItsAddressOffersReconnectNotConnect() {
        let action = ConnectionMenuAction.offered(
            isSSHTransport: false, tunnel: .idle, phase: .connected)
        #expect(action == .reconnect)
        #expect(action.title == "Reconnect")
    }

    @Test func aServerReachedByItsAddressOffersConnectUntilItAnswers() {
        for phase: ClusterConnectionStore.ConnectionPhase in [
            .idle, .connecting, .failed("connection failed: nothing is listening"),
        ] {
            let action = ConnectionMenuAction.offered(
                isSSHTransport: false, tunnel: .idle, phase: phase)
            #expect(action == .connect, "phase \(phase)")
        }
        #expect(ConnectionMenuAction.connect.title == "Connect")
    }

    @Test func anSSHSiteFollowsItsTunnelAsBefore() {
        // The tunnel is the thing Disconnect closes, so it alone decides.
        for tunnel: TunnelState in [.up(localPort: 8718), .opening, .degraded("slow")] {
            for phase: ClusterConnectionStore.ConnectionPhase in [.idle, .connected] {
                #expect(
                    ConnectionMenuAction.offered(
                        isSSHTransport: true, tunnel: tunnel, phase: phase)
                        == .disconnect,
                    "tunnel \(tunnel), phase \(phase)")
            }
        }
        for tunnel: TunnelState in [.idle, .needsAuth, .closed] {
            #expect(
                ConnectionMenuAction.offered(
                    isSSHTransport: true, tunnel: tunnel, phase: .connected)
                    == .connect,
                "tunnel \(tunnel)")
        }
        #expect(ConnectionMenuAction.disconnect.title == "Disconnect")
    }

    @Test func everyActionSaysWhatItDoes() {
        for action in [
            ConnectionMenuAction.connect, .reconnect, .disconnect,
        ] {
            #expect(!action.help.isEmpty)
        }
        // Reconnect must not promise to open something that is already open.
        #expect(ConnectionMenuAction.reconnect.help.contains("again"))
    }
}

/// A menu cuts a long line in the middle, so a sentence shown there has to
/// arrive short. The whole sentence stays in the line's hover text and in
/// the engine sheet.
struct MenuLineTests {

    @Test func aShortSentenceIsShownWhole() {
        #expect(MenuLine.short("connected") == "connected")
        let running = "running at http://127.0.0.1:8080 — connected"
        #expect(MenuLine.short(running) == running)
    }

    @Test func aLongSentenceKeepsItsLeadingClauseAndSaysThereIsMore() {
        let whole = LocalServerController.exitSummary(
            code: 3, wasStopping: false, port: 8080)
        let short = MenuLine.short(whole)
        #expect(short == "not started: port 8080 is already in use …")
        #expect(short.count <= MenuLine.limit)
        #expect(MenuLine.isShortened(whole))
        #expect(!MenuLine.isShortened("connected"))
    }

    @Test func clausesAreKeptWhileTheyFit() {
        let sentence = "running at http://127.0.0.1:8080 — connected — "
            + "the workspace it serves is the one this app has open"
        #expect(MenuLine.short(sentence) == "running at http://127.0.0.1:8080 — connected …")
    }

    @Test func aSentenceWithNoBreakIsCutAtAWord() {
        let sentence = "a SteerLab server is alive but its command line does not "
            + "name port 8080 for this workspace"
        let short = MenuLine.short(sentence)
        #expect(short.count <= MenuLine.limit)
        #expect(short.hasSuffix("…"))
        #expect(sentence.hasPrefix(short.dropLast(2)))
        // Cut between words, never inside one.
        let kept = String(short.dropLast(2))
        #expect(sentence.dropFirst(kept.count).first == " ")
    }

    @Test func aRowWithALabelLeavesRoomForIt() {
        // The menu's rows carry a label ("Connection: "), and the line as
        // shown, label included, has to fit.
        let label = "Connection: "
        let whole = ClusterConnectionStore.thisMacEngineStoppedStatus
        let shown = label + MenuLine.short(whole, limit: MenuLine.limit - label.count)
        #expect(shown.count <= MenuLine.limit)
        #expect(shown == "Connection: the engine on this Mac is stopped …")
    }

    @Test func anOddLimitOrSentenceNeverTraps() {
        for limit in [0, 1, 2, 3] {
            #expect(!MenuLine.short("a sentence longer than that", limit: limit).isEmpty)
        }
        let unbroken = String(repeating: "x", count: 200)
        #expect(MenuLine.short(unbroken).count == MenuLine.limit)
        #expect(MenuLine.short(" — " + unbroken).hasSuffix("…"))
        #expect(MenuLine.short("").isEmpty)
    }
}

/// Whether the app switches to the engine when it comes up.
struct LocalEngineAutoConnectTests {
    private let engine = UUID()
    private let cluster = UUID()

    @Test func anEngineTheResearcherStartedIsConnectedTo() {
        #expect(
            LocalEngineAutoConnect.decision(
                activeWorkspace: .local, engineEntryID: nil, wasAdopted: false,
                activeSiteLabel: "This Mac, quick start",
                connectionUnderWay: false) == .connect)
        // Already on the engine's entry, not connected: connect.
        #expect(
            LocalEngineAutoConnect.decision(
                activeWorkspace: .server(engine), engineEntryID: engine,
                wasAdopted: true, activeSiteLabel: "Python engine on this Mac",
                connectionUnderWay: false) == .connect)
    }

    @Test func anotherActiveSiteIsNeverTakenOver() {
        let decision = LocalEngineAutoConnect.decision(
            activeWorkspace: .server(cluster), engineEntryID: engine,
            wasAdopted: false, activeSiteLabel: "Lab cluster",
            connectionUnderWay: false)
        guard case .registerOnly(let why) = decision else {
            Issue.record("expected the entry to be saved and nothing else, got \(decision)")
            return
        }
        #expect(why.contains("Lab cluster"))
        // The same when the engine has no saved entry yet.
        let unsaved = LocalEngineAutoConnect.decision(
            activeWorkspace: .server(cluster), engineEntryID: nil,
            wasAdopted: false, activeSiteLabel: "Lab cluster",
            connectionUnderWay: false)
        guard case .registerOnly = unsaved else {
            Issue.record("expected the entry to be saved and nothing else, got \(unsaved)")
            return
        }
    }

    @Test func anEngineFoundRunningDoesNotTakeQuickStartAway() {
        let decision = LocalEngineAutoConnect.decision(
            activeWorkspace: .local, engineEntryID: engine, wasAdopted: true,
            activeSiteLabel: "This Mac, quick start", connectionUnderWay: false)
        guard case .registerOnly(let why) = decision else {
            Issue.record("expected the entry to be saved and nothing else, got \(decision)")
            return
        }
        #expect(why.contains("Site menu"))
    }

    @Test func aConnectionThatOnlyReadsAsUpIsAskedAgain() {
        // The store can go on reading "connected" to an engine that has
        // gone: nothing asks a server reached by its address whether it is
        // still there. So "connected" is not "under way", and the engine
        // that has just come up is asked.
        #expect(
            LocalEngineAutoConnect.decision(
                activeWorkspace: .server(engine), engineEntryID: engine,
                wasAdopted: false, activeSiteLabel: "Python engine on this Mac",
                connectionUnderWay: false) == .connect)
    }

    @Test func aConnectionAlreadyUnderWayIsNotStartedTwice() {
        // The compute choice switches to the engine the moment its setup
        // finishes. The engine being picked up a moment later must not start
        // a second handshake beside that one.
        #expect(
            LocalEngineAutoConnect.decision(
                activeWorkspace: .server(engine), engineEntryID: engine,
                wasAdopted: true, activeSiteLabel: "Python engine on this Mac",
                connectionUnderWay: true) == .alreadyThere)
    }
}

/// The engine setup starts the server and keeps no handle to it. The menu's
/// Stop has to find that server and be able to end it.
@MainActor
struct LocalServerControllerAdoptionTests {

    /// A real process standing in for the server, started the way the engine
    /// setup starts one: the handle is dropped and only the pid is known.
    private func startStandIn() throws -> Int32 {
        let process = Process()
        process.executableURL = URL(filePath: "/bin/sleep")
        process.arguments = ["600"]
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
        return process.processIdentifier
    }

    private func wait(
        upTo limit: Duration = .seconds(15), for condition: @MainActor () -> Bool
    ) async -> Bool {
        let clock = ContinuousClock()
        let deadline = clock.now.advanced(by: limit)
        while clock.now < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return condition()
    }

    /// The probe's answer, changeable from the test.
    @MainActor
    private final class Found {
        var answer: LocalServerPidfile.Adoption = .stale
        var cleaned = 0
        var asked = 0
    }

    private func controller(_ found: Found) -> LocalServerController {
        LocalServerController(
            probe: LocalServerProbe(
                adoption: {
                    found.asked += 1
                    return found.answer
                }, cleanPidfile: { found.cleaned += 1 }),
            watchInterval: .milliseconds(20))
    }

    @Test func anEngineStartedAfterTheAppOpenedIsPickedUpAndStopped() async throws {
        let found = Found()
        let server = controller(found)
        #expect(server.phase == .idle)

        // The engine setup starts the server.
        let pid = try startStandIn()
        defer { kill(pid, SIGKILL) }
        found.answer = .adopt(pid: pid, port: 8093)

        server.adoptIfRunning()
        #expect(server.phase == .running)
        #expect(server.port == 8093)
        #expect(server.wasAdopted)
        #expect(server.statusLine.contains("http://127.0.0.1:8093"))
        // It was started in this session, so it is not called earlier work.
        #expect(!server.statusLine.contains("started earlier"))

        server.stop()
        #expect(server.phase == .stopping)
        #expect(await wait { server.phase == .idle })
        #expect(server.statusLine == "stopped")
        #expect(!LocalServerPidfile.processIsAlive(pid))
        #expect(found.cleaned >= 1)
    }

    @Test func aServerFoundAtLaunchSaysItWasStartedEarlier() async throws {
        let found = Found()
        let pid = try startStandIn()
        defer { kill(pid, SIGKILL) }
        found.answer = .adopt(pid: pid, port: 8094)
        let server = controller(found)
        #expect(server.phase == .running)
        #expect(server.statusLine.contains("started earlier"))
        server.noteAutoConnectOutcome("connected")
        #expect(
            server.statusLine
                == "running (started earlier) at http://127.0.0.1:8094 — connected")
    }

    @Test func anEngineThatEndsOnItsOwnStopsReadingAsRunning() async throws {
        let found = Found()
        let server = controller(found)
        let pid = try startStandIn()
        found.answer = .adopt(pid: pid, port: 8095)
        server.adoptIfRunning()
        #expect(server.phase == .running)

        // Ended from outside the app: a crash, or Terminal.
        kill(pid, SIGKILL)
        #expect(await wait { server.phase == .idle })
        #expect(server.statusLine.contains("ended"))
        #expect(found.cleaned >= 1)

        // And one that is found again is picked up again.
        let second = try startStandIn()
        defer { kill(second, SIGKILL) }
        found.answer = .adopt(pid: second, port: 8095)
        server.adoptIfRunning()
        #expect(server.phase == .running)
    }

    /// The field report's second half: the menu read "not running", Start
    /// was pressed, and the start script answered that the port was taken —
    /// by this workspace's own engine. Start now looks first.
    @Test func startingWhenThisWorkspacesEngineIsAlreadyUpPicksItUp() async throws {
        let found = Found()
        let server = controller(found)
        let pid = try startStandIn()
        defer { kill(pid, SIGKILL) }
        found.answer = .adopt(pid: pid, port: 8097)

        let defaults = try #require(
            UserDefaults(suiteName: "steerlab.tests.engine-menu.start"))
        defaults.removePersistentDomain(forName: "steerlab.tests.engine-menu.start")
        let service = ChatService(cluster: clusterStore(defaults: defaults))
        server.start(host: service)

        #expect(server.phase == .running)
        #expect(server.port == 8097)
        #expect(server.statusLine.contains("already running"))
        // Start was pressed, so the app connects to it as after any start.
        #expect(!server.wasAdopted)
        // Nothing was launched, so nothing was written to the log.
        #expect(service.activityLogTranscript.isEmpty)
    }

    @Test func nothingIsPickedUpWhenNothingIsRunning() {
        let found = Found()
        let server = controller(found)
        let before = server.statusLine
        server.adoptIfRunning()
        #expect(server.phase == .idle)
        #expect(server.statusLine == before)
        // A listener that did not identify is never handed to Stop, and the
        // menu says what is there: left unsaid, it read "not running" and
        // Start ran into the busy port.
        found.answer = .portInUse(port: 8096)
        server.adoptIfRunning()
        #expect(server.phase == .idle)
        #expect(server.statusLine.contains("another program is using port 8096"))
        found.answer = .unbound(port: 8096)
        server.adoptIfRunning()
        #expect(server.phase == .idle)
        #expect(server.statusLine.contains("does not name port 8096"))
        // Nothing to signal: Stop does nothing.
        server.stop()
        #expect(server.phase == .idle)
        // The other program has gone: its sentence does not stay.
        found.answer = .stale
        server.adoptIfRunning()
        #expect(server.statusLine.hasPrefix("not running"))
    }

    /// The field report's cause, as a rule: the engine setup starts the
    /// server and keeps no handle to it, so the server is picked up each
    /// time the setup settles, and left alone while a step is in flight.
    @Test func theEngineIsPickedUpWhenItsSetupSettles() async throws {
        let found = Found()
        let server = controller(found)
        let asked = found.asked
        let pid = try startStandIn()
        defer { kill(pid, SIGKILL) }
        found.answer = .adopt(pid: pid, port: 8098)

        // Working, or not looked at yet: the server is still being started
        // or checked, and is not asked after.
        for busy: LocalEngineProvisioner.Phase in [
            .unknown, .planning, .running(LocalEngineStep.allCases[0]),
        ] {
            server.engineSetupSettled(busy)
            #expect(server.phase == .idle, "\(busy)")
        }
        #expect(found.asked == asked)

        server.engineSetupSettled(.ready("ready"))
        #expect(server.phase == .running)
        #expect(server.port == 8098)

        // Every way of settling asks, when nothing is running yet.
        for settled: LocalEngineProvisioner.Phase in [
            .needsSetup(actionCount: 1), .failed("the server did not answer"), .cancelled,
        ] {
            let other = Found()
            let fresh = controller(other)
            let second = try startStandIn()
            defer { kill(second, SIGKILL) }
            other.answer = .adopt(pid: second, port: 8099)
            fresh.engineSetupSettled(settled)
            #expect(fresh.phase == .running, "\(settled)")
        }
    }

    /// An engine spends its first seconds importing before it listens. Its
    /// pidfile is the only thing that lets Stop find it afterwards, so a
    /// look taken in those seconds must not remove it.
    @Test func aLiveEngineThatHasNotBoundItsPortYetKeepsItsPidfile() throws {
        let root = FileManager.default.temporaryDirectory
            .appending(component: "engine-menu-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = LocalServerPidfile.url(workspaceRoot: root)

        // A port nothing listens on: bound here and released.
        let quiet = try unusedPort()
        try #require(!LocalServerPidfile.portIsListening(quiet))
        let pid = try startStandIn()
        try "\(pid) \(quiet)\n".write(to: file, atomically: true, encoding: .utf8)
        #expect(LocalServerPidfile.adoption(workspaceRoot: root) == .stale)
        #expect(FileManager.default.fileExists(atPath: file.path))

        // Once the process is gone, the file goes.
        kill(pid, SIGKILL)
        let clock = ContinuousClock()
        let deadline = clock.now.advanced(by: .seconds(15))
        while LocalServerPidfile.processIsAlive(pid), clock.now < deadline {
            usleep(20_000)
        }
        #expect(LocalServerPidfile.adoption(workspaceRoot: root) == .stale)
        #expect(!FileManager.default.fileExists(atPath: file.path))

        // And a file that names no process never stays.
        try "not a pidfile\n".write(to: file, atomically: true, encoding: .utf8)
        #expect(LocalServerPidfile.adoption(workspaceRoot: root) == .stale)
        #expect(!FileManager.default.fileExists(atPath: file.path))
    }

    private func unusedPort() throws -> Int {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        try #require(fd >= 0)
        defer { close(fd) }
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = 0
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        let bound = withUnsafePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        try #require(bound == 0)
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        let named = withUnsafeMutablePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                getsockname(fd, $0, &length)
            }
        }
        try #require(named == 0)
        return Int(UInt16(bigEndian: address.sin_port))
    }
}

/// What the menu does as the engine's phase moves.
struct LocalEngineEpisodeTests {
    private typealias Step = LocalEngineEpisode.Step
    private let nothing = LocalEngineEpisode.Step(autoConnect: false, engineGone: false)

    @Test func theEngineIsConnectedToOnceAndItsStopEndsTheConnection() {
        var episode = LocalEngineEpisode()
        // What the view sees first, with nothing running.
        #expect(episode.observe(.idle) == nothing)
        #expect(episode.observe(.starting) == nothing)
        #expect(episode.observe(.running) == Step(autoConnect: true, engineGone: false))
        #expect(episode.observe(.stopping) == nothing)
        #expect(episode.observe(.idle) == Step(autoConnect: false, engineGone: true))
        // A restart connects again.
        #expect(episode.observe(.running) == Step(autoConnect: true, engineGone: false))
        // An engine that ends on its own goes straight from running to idle.
        #expect(episode.observe(.idle) == Step(autoConnect: false, engineGone: true))
        #expect(episode.observe(.idle) == nothing)
    }

    @Test func aStartThatNeverGotGoingEndsNoConnection() {
        // The app may be connected to another engine at that address.
        var failed = LocalEngineEpisode()
        #expect(failed.observe(.starting) == nothing)
        #expect(failed.observe(.idle) == nothing)
        // Stopped while it was still installing.
        var stopped = LocalEngineEpisode()
        #expect(stopped.observe(.starting) == nothing)
        #expect(stopped.observe(.stopping) == nothing)
        #expect(stopped.observe(.idle) == nothing)
    }

    @Test func anEnginePickedUpAndStoppedAtOnceIsSeenToGo() {
        // The setup sheet's Stop Engine picks the engine up and stops it in
        // one turn of the main actor, so the menu never sees it running. The
        // app may be connected to it all the same, and the connection ends.
        var episode = LocalEngineEpisode()
        #expect(episode.observe(.idle) == nothing)
        #expect(episode.observe(.stopping) == nothing)
        #expect(episode.observe(.idle) == Step(autoConnect: false, engineGone: true))
        #expect(episode.observe(.idle) == nothing)
        // Where that stop fails, the engine is running again, and is not
        // connected to over the sentence that says it did not stop.
        var failed = LocalEngineEpisode()
        #expect(failed.observe(.idle) == nothing)
        #expect(failed.observe(.stopping) == nothing)
        #expect(failed.observe(.running) == nothing)
        #expect(failed.observe(.idle).engineGone)
        // The next start is a new episode, and connects.
        #expect(failed.observe(.running).autoConnect)
    }

    @Test func aStopThatFailedDoesNotConnectAgain() {
        // Back to running after "did not stop": connecting again would write
        // over the sentence that says so.
        var episode = LocalEngineEpisode()
        #expect(episode.observe(.running).autoConnect)
        #expect(episode.observe(.stopping) == nothing)
        #expect(episode.observe(.running) == nothing)
        #expect(episode.observe(.idle).engineGone)
    }
}

/// Stopping the engine ends the connection to it, and only to it.
@MainActor
struct ThisMacEngineStoppedTests {

    private func freshDefaults(_ name: String) throws -> UserDefaults {
        let suite = "steerlab.tests.engine-stopped.\(name)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defaults.removePersistentDomain(forName: suite)
        return defaults
    }

    private func capabilities() throws -> ClusterCapabilities {
        try JSONDecoder().decode(
            ClusterCapabilities.self,
            from: Data(#"{"serverVersion":"1.0","engine":"python-hf-transformers"}"#.utf8))
    }

    @Test func stoppingTheEngineEndsTheConnectionToIt() throws {
        let store = clusterStore(defaults: try freshDefaults("active"))
        let engine = store.addServer(
            name: ClusterConnectionStore.thisMacEngineName,
            urlString: "http://127.0.0.1:8080")
        store.activeWorkspace = .server(engine.id)
        store.capabilities = try capabilities()
        store.status = "connected"
        #expect(store.connectionPhase == .connected)

        store.noteThisMacEngineStopped(port: 8080)

        // Not connected, and not a failure: the researcher stopped it.
        #expect(store.connectionPhase == .idle)
        #expect(store.capabilities == nil)
        #expect(store.status == ClusterConnectionStore.thisMacEngineStoppedStatus)
        // The app stays on the engine, so starting it again reconnects.
        #expect(store.activeWorkspace == .server(engine.id))
    }

    /// The engine listens on 127.0.0.1, and an entry typed as `localhost`
    /// is the same engine. Every place that asks which entry is the engine's
    /// asks one lookup: by one spelling only, an entry saved under the other
    /// was recognised when the engine stopped and not when it started, and a
    /// second entry was saved beside it.
    @Test func theEnginesEntryIsFoundByEitherNameOfThisMac() throws {
        let store = clusterStore(defaults: try freshDefaults("names"))
        let typed = store.addServer(name: "localhost", urlString: "http://LocalHost:8080")
        let workstation = store.addServer(name: "Lab GPU", urlString: "http://gpu-a:8080")
        #expect(store.thisMacEngineEntry(port: 8080)?.id == typed.id)
        #expect(store.thisMacEngineEntry(port: 8081) == nil)

        store.activeWorkspace = .server(typed.id)
        store.capabilities = try capabilities()
        store.noteThisMacEngineStopped(port: 8080)
        #expect(store.connectionPhase == .idle)
        #expect(store.status == ClusterConnectionStore.thisMacEngineStoppedStatus)

        // Two entries for one engine: the one the app is on is the answer.
        let numeric = store.addServer(
            name: ClusterConnectionStore.thisMacEngineName,
            urlString: "http://127.0.0.1:8080")
        #expect(store.thisMacEngineEntry(port: 8080)?.id == typed.id)
        store.activeWorkspace = .server(numeric.id)
        #expect(store.thisMacEngineEntry(port: 8080)?.id == numeric.id)
        store.activeWorkspace = .server(workstation.id)
        #expect(store.thisMacEngineEntry(port: 8080) != nil)

        // Only the addresses the engine is reached at.
        #expect(ClusterConnectionStore.thisMacEnginePort(urlString: "http://127.0.0.1:9000") == 9000)
        #expect(ClusterConnectionStore.thisMacEnginePort(urlString: "http://localhost") == 80)
        #expect(ClusterConnectionStore.thisMacEnginePort(urlString: "http://[::1]:8080") == nil)
        #expect(ClusterConnectionStore.thisMacEnginePort(urlString: "http://gpu-a:8080") == nil)
    }

    @Test func anotherPortOrAnotherMachineIsLeftAlone() throws {
        let store = clusterStore(defaults: try freshDefaults("others"))
        let engine = store.addServer(
            name: ClusterConnectionStore.thisMacEngineName,
            urlString: "http://127.0.0.1:8081")
        let workstation = store.addServer(name: "Lab GPU", urlString: "http://gpu-a:8080")

        // The engine on another port.
        store.activeWorkspace = .server(engine.id)
        store.capabilities = try capabilities()
        store.noteThisMacEngineStopped(port: 8080)
        #expect(store.connectionPhase == .connected)

        // Another machine that happens to use the same port.
        store.activeWorkspace = .server(workstation.id)
        store.capabilities = try capabilities()
        store.noteThisMacEngineStopped(port: 8080)
        #expect(store.connectionPhase == .connected)

        // Quick start: nothing to end.
        store.activeWorkspace = .local
        store.noteThisMacEngineStopped(port: 8080)
        #expect(store.status == nil)
    }

    @Test func aClusterBehindATunnelOnTheSamePortIsLeftAlone() throws {
        // A tunnel also answers on 127.0.0.1, which is why the transport is
        // checked and not just the address.
        let store = clusterStore(defaults: try freshDefaults("tunnel"))
        var site = ClusterSiteProfile.exampleCluster
        site.transport = .ssh(
            host: "researcher@cluster.invalid", proxyJump: nil, remotePort: 8080,
            vpnExpected: false)
        let entry = store.addSite(site)
        store.activeWorkspace = .server(entry.id)
        store.noteTunnelLocalPort(8080)
        store.capabilities = try capabilities()

        store.noteThisMacEngineStopped(port: 8080)
        #expect(store.connectionPhase == .connected)
    }
}
