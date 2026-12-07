import Foundation
import Testing

@testable import ExperimentKit

// MARK: - Fakes (no ssh, no sockets, no Keychain)

/// Pattern-matched shell: rules are tried in order, first match wins, and
/// every argv is recorded so a test can prove a command NEVER ran.
private actor FakeClusterShell: ClusterShellRunner {
    private struct Rule {
        var match: @Sendable ([String]) -> Bool
        /// The answer, given the commands that ran before this one.
        var answer: @Sendable ([String]) -> ClusterShellResult
    }

    private var rules: [Rule] = []
    private var calls: [[String]] = []
    /// What an unmatched command does. Default: a plain failure, which every
    /// observation reads as "absent" — the cold-site shape.
    private var fallback = ClusterShellResult(exitCode: 1)

    /// Register a rule. The MOST RECENT registration wins, so a test can
    /// script a healthy site and then override one layer.
    func on(
        _ needle: String, exit: Int32 = 0, lines: [String] = []
    ) {
        let result = ClusterShellResult(exitCode: exit, lines: lines)
        on(needle) { _ in result }
    }

    /// A rule whose answer depends on what ran before it (each earlier
    /// command as one string): a site that sources its environment only
    /// after a bootstrap job has been followed, say.
    func on(
        _ needle: String, answer: @escaping @Sendable (_ earlier: [String]) -> ClusterShellResult
    ) {
        rules.insert(
            Rule(
                match: { argv in argv.joined(separator: " ").contains(needle) },
                answer: answer),
            at: 0)
    }

    func run(_ argv: [String]) async -> ClusterShellResult {
        let earlier = calls.map { $0.joined(separator: " ") }
        calls.append(argv)
        for rule in rules where rule.match(argv) { return rule.answer(earlier) }
        return fallback
    }

    func recordedCalls() -> [[String]] { calls }
    func joinedCalls() -> [String] { calls.map { $0.joined(separator: " ") } }
    func callCount(containing needle: String) -> Int {
        calls.filter { $0.joined(separator: " ").contains(needle) }.count
    }
}

/// In-memory secret store. Holds a KNOWN token so the redaction tests can
/// search every produced byte for it.
private final class FakeSecretStore: ClusterSecretStore, @unchecked Sendable {
    // @unchecked Sendable is justified: the dictionary is mutated only from
    // the serialized test body and the coordinator's single task chain, and
    // this type never escapes a test.
    private var storage: [String: String]
    /// What the store says when it will not take a token: a locked keychain.
    var refusesToStore: String?
    /// A read gives nothing while the item is there: a read the Keychain did
    /// not allow.
    var readsNothing = false

    struct Refusal: LocalizedError {
        var errorDescription: String?
    }

    init(_ storage: [String: String] = [:]) { self.storage = storage }

    func token(forKey key: String) -> String? { readsNothing ? nil : storage[key] }
    /// Explicit rather than inherited: the protocol has no default, so a
    /// presence claim can never silently become a secret read.
    func hasToken(forKey key: String) -> Bool { storage[key] != nil }
    func store(_ token: String, forKey key: String) throws {
        if let refusesToStore { throw Refusal(errorDescription: refusesToStore) }
        storage[key] = token
    }
    func removeToken(forKey key: String) { storage[key] = nil }
    var storedKeys: [String] { storage.keys.sorted() }
}

/// What a fake endpoint was shown, probe by probe, and, where a test scripts
/// it, what the endpoint answers in turn.
private final class ProbeLog: @unchecked Sendable {
    // @unchecked Sendable: same rationale as FakeSecretStore.
    /// The token of each probe, in order. Nil: the probe showed none.
    private(set) var tokens: [String?] = []
    /// What the endpoint answers to a probe, where a test decides it from
    /// what has happened so far. Nil, or a nil answer: the fake's own.
    var answer: (() -> ClusterEndpointProbeResult?)?

    func next(token: String?) -> ClusterEndpointProbeResult? {
        tokens.append(token)
        return answer?()
    }
}

private struct FakeEndpointProbe: ClusterEndpointProbe {
    var reachableWithToken: Bool = true
    /// The server answers, and accepts no token it is shown.
    var rejectsEveryToken = false
    var build: String? = "steerlab-server 0.1.0+46bb4f9a"
    /// Shown a token, something answers over HTTP that is not this server in
    /// working order, and this is what it said.
    var answersAsSomethingElse: String?
    /// Shown a token, this is the whole answer: one the live probe's own
    /// sorting made. With no token the server asks for one.
    var withAToken: ClusterEndpointProbeResult?
    /// The whole answer, whatever is shown: one the live probe's own sorting
    /// made (`HTTPClusterEndpointProbe.result(forFailure:)`).
    var always: ClusterEndpointProbeResult?
    /// Where set, every probe is written down, and its script answers first.
    var log: ProbeLog?

    func probe(baseURL: URL, token: String?) async -> ClusterEndpointProbeResult {
        if let scripted = log?.next(token: token) { return scripted }
        if let always { return always }
        guard token != nil, !rejectsEveryToken else {
            return ClusterEndpointProbeResult(reachable: false, authFailed: true)
        }
        if let withAToken { return withAToken }
        if let answersAsSomethingElse {
            return ClusterEndpointProbeResult(
                reachable: false, detail: answersAsSomethingElse,
                failure: .answeredAsSomethingElse)
        }
        guard reachableWithToken else {
            // Nothing answered over HTTP at all.
            return ClusterEndpointProbeResult(reachable: false, detail: "no answer")
        }
        return ClusterEndpointProbeResult(
            reachable: true, serverBuild: build, serverRole: "controller",
            root: "/scratch/me/ws")
    }
}

/// A clock a test moves forward between two invocations, as time passes
/// between two processes. Records are ordered by when they began, so two
/// invocations that name different controller jobs need different times.
private final class MovableClock: @unchecked Sendable {
    // @unchecked Sendable: same rationale as FakeSecretStore.
    private(set) var now = Date(timeIntervalSince1970: 1_000)
    func advance(by seconds: TimeInterval = 60) { now = now.addingTimeInterval(seconds) }
}

private final class FakeTunnelController: ClusterTunnelControlling, @unchecked Sendable {
    // @unchecked Sendable: same rationale as FakeSecretStore.
    var observation: ClusterTunnelObservation
    private(set) var openCount = 0
    private(set) var lastTargetHost: String?
    /// What `open` answers when the forward cannot be opened. Nil: it opens.
    var cannotOpen: ClusterTunnelOpenOutcome?
    /// Asked at each observation: whether the forward has gone away since it
    /// was last read. Nil: it stays as it is.
    var goesAway: (() -> Bool)?

    init(observation: ClusterTunnelObservation = .absent) {
        self.observation = observation
    }

    func observe(
        site: ClusterSiteProfile, persistedPort: Int?, targetHost: String?
    ) async -> ClusterTunnelObservation {
        if let goesAway, goesAway() { observation = .absent }
        return observation
    }

    func open(
        site: ClusterSiteProfile, targetHost: String, persistedPort: Int?
    ) async -> ClusterTunnelOpenOutcome {
        openCount += 1
        lastTargetHost = targetHost
        if let cannotOpen { return cannotOpen }
        let port = persistedPort ?? 8712
        observation = .up(localPort: port)
        return ClusterTunnelOpenOutcome(
            observation: observation, message: "forward installed",
            forwardIdentity: "fake://\(targetHost):\(port)", changed: true)
    }

    func close(
        site: ClusterSiteProfile, localPort: Int, targetHost: String
    ) async -> String? { nil }
}

/// The tunnel's process seam, for a test that runs the real tunnel
/// controller: the busy ports are the test's, every command is recorded,
/// and every command answers exit 0.
private actor RecordingTunnelRunner: TunnelProcessRunner {
    private let busy: Set<Int>
    private(set) var calls: [[String]] = []

    init(busy: Set<Int>) { self.busy = busy }

    func run(_ executablePath: String, arguments: [String]) async -> TunnelProcessResult {
        calls.append([executablePath] + arguments)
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

    func isLocalPortFree(_ port: Int) async -> Bool { !busy.contains(port) }
}

/// The command line's forward records, in memory.
private final class MemoryForwards: ClusterForwardRecordStoring, @unchecked Sendable {
    // @unchecked Sendable: same rationale as FakeSecretStore.
    var records: [String: ClusterTunnel.ForwardRecord] = [:]

    func allRecords() -> [String: ClusterTunnel.ForwardRecord] { records }
    func record(forSite identity: String) -> ClusterTunnel.ForwardRecord? {
        records[identity]
    }
    func save(_ record: ClusterTunnel.ForwardRecord, forSite identity: String) {
        records[identity] = record
    }
    func removeRecord(forSite identity: String) { records.removeValue(forKey: identity) }
}

/// A Mac app that has recorded no forward. No preferences are read.
private struct NoAppForwards: ClusterAppForwardReading {
    func appForwards() -> [ClusterTunnel.ForwardRecord] { [] }
}

private final class FakeAuthenticationLauncher: ClusterAuthenticationLauncher,
    @unchecked Sendable
{
    // @unchecked Sendable: same rationale as FakeSecretStore.
    private(set) var openCount = 0

    func authenticationCommand(for site: ClusterSiteProfile) -> String? {
        "ssh -o ControlMaster=auto login.test"
    }

    func openAuthenticationTerminal(for site: ClusterSiteProfile) async -> Bool {
        openCount += 1
        return true
    }
}

// MARK: - Tests

/// The headless lifecycle engine (Phase B of
/// `docs/CLUSTER-CLI-LIFECYCLE-PLAN.md`): inspector + planner + extracted
/// operations + durable store, driven end to end with fakes — no ssh, no
/// sockets, no Keychain, no SwiftUI. This is the plan's Phase B acceptance
/// gate: a fake site walks from each partial state toward `connected` without
/// importing `SteerLabApp`.
struct ClusterLifecycleCoordinatorTests {

    /// The token every redaction assertion hunts for.
    private static let secretToken = "sk-SUPERSECRET-do-not-persist-42"

    /// Every readable file under `root`, as text — the redaction test's
    /// haystack. Synchronous (directory enumeration is unavailable from an
    /// async context).
    private static func allFileContents(under root: URL) -> [String] {
        guard let enumerator = FileManager.default.enumerator(
            at: root, includingPropertiesForKeys: nil)
        else { return [] }
        var out: [String] = []
        for case let url as URL in enumerator {
            if let text = try? String(contentsOf: url, encoding: .utf8) {
                out.append(text)
            }
        }
        return out
    }

    // MARK: Harness

    private struct Harness {
        var repository: ClusterSiteRepository
        var operationStore: ClusterOperationStore
        var shell: FakeClusterShell
        var secrets: FakeSecretStore
        var tunnel: FakeTunnelController
        var launcher: FakeAuthenticationLauncher
        var coordinator: ClusterLifecycleCoordinator
        var root: URL
        var payloadRoot: URL
        /// The bytes the packaged deployment manifest holds locally; the fake
        /// remote `cat` returns the same to make the payload read `current`.
        var manifestBytes: String
    }

    private func temporaryDirectory(_ name: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appending(components: "steerlab-cluster-lifecycle", "\(name)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func slurmProfile() -> ClusterSiteProfile {
        ClusterSiteProfile(
            name: "Test Cluster",
            transport: .ssh(
                host: "login.test", proxyJump: nil, remotePort: 8080, vpnExpected: false),
            topology: .daemonInJob,
            scheduler: .slurm(
                ClusterSiteProfile.SlurmSiteData(
                    partitions: [.init(name: "batch", maxWalltimeHours: 168)],
                    defaultPartition: "batch")),
            constraints: ClusterSiteProfile.SiteConstraints(
                storageRoots: ["workspace": "/scratch/me/ws", "hfCache": "/work/lab/hf"]))
    }

    private func makeHarness(
        _ name: String,
        profile: ClusterSiteProfile? = nil,
        storedToken: String? = nil,
        tunnel: ClusterTunnelObservation = .absent,
        endpoint: FakeEndpointProbe = FakeEndpointProbe(),
        bootstrapTarget: BootstrapExecutionTarget = .slurmBatch,
        tunnelController: (any ClusterTunnelControlling)? = nil,
        runtimeFolder: String? = nil,
        clock: MovableClock? = nil
    ) throws -> Harness {
        let root = try temporaryDirectory(name)
        let payloadRoot = root.appending(component: "payload")
        try FileManager.default.createDirectory(
            at: payloadRoot, withIntermediateDirectories: true)
        let manifestBytes = #"{"schemaVersion":1,"files":[]}"#
        try Data(manifestBytes.utf8).write(
            to: payloadRoot.appending(
                component: ClusterProvisioner.deploymentManifestFileName))

        // The per-machine file is beside the registry's folder, unless a test
        // puts it in a folder of its own under the root.
        let repository = ClusterSiteRepository(
            directory: root.appending(component: "cluster-sites"),
            runtimeStateURL: runtimeFolder.map {
                root.appending(components: $0, "site-runtime.json")
            },
            legacyRegistryData: { nil })
        _ = try repository.upsert(profile: profile ?? slurmProfile())

        let operationStore = ClusterOperationStore(
            rootDirectory: root.appending(component: "cluster-operations"))
        let shell = FakeClusterShell()
        let secrets = FakeSecretStore(
            storedToken.map { ["login.test:8080": $0] } ?? [:])
        // The test double, unless the test brings a controller of its own
        // (the real one, over a runner that records). `Harness.tunnel` is
        // the double either way.
        let fakeTunnel = FakeTunnelController(observation: tunnel)
        let tunnelController: any ClusterTunnelControlling = tunnelController ?? fakeTunnel
        let launcher = FakeAuthenticationLauncher()

        var configuration = ClusterProvisioningConfiguration()
        configuration.localPayloadPath = payloadRoot.path
        configuration.bootstrapExecutionTarget = bootstrapTarget
        configuration.bootstrapJobPartition = "batch"

        // No pause between two readings: the cadence a bootstrap job is
        // followed at is also the pause before a site is read a second time.
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: secrets, bootstrapPollDelay: .zero)
        // The clock reads 1,000 and stands still, unless the test brings one
        // that it moves.
        let now: @Sendable () -> Date = { clock?.now ?? Date(timeIntervalSince1970: 1_000) }
        let inspector = ClusterLifecycleInspector(
            operations: operations, tunnel: tunnelController, endpoint: endpoint,
            secrets: secrets, now: now)
        let coordinator = ClusterLifecycleCoordinator(
            repository: repository, operationStore: operationStore,
            operations: operations, inspector: inspector, tunnel: tunnelController,
            endpointProbe: endpoint, authenticationLauncher: launcher,
            secrets: secrets, configuration: configuration,
            now: now)

        return Harness(
            repository: repository, operationStore: operationStore, shell: shell,
            secrets: secrets, tunnel: fakeTunnel, launcher: launcher,
            coordinator: coordinator, root: root, payloadRoot: payloadRoot,
            manifestBytes: manifestBytes)
    }

    /// Teach the fake shell the answers a fully healthy site would give.
    private func scriptHealthySite(
        _ harness: Harness, controllerState: String = "RUNNING|None",
        daemonHost: String = "c4-12"
    ) async {
        await harness.shell.on("-O check", exit: 0)
        // The command probe behind `-O check`: a live master runs `true`.
        await harness.shell.on("ConnectTimeout", exit: 0)
        await harness.shell.on(
            ClusterProvisioner.deploymentManifestFileName, exit: 0,
            lines: [harness.manifestBytes])
        await harness.shell.on(
            "STEERLAB_PREFIX", exit: 0, lines: ["/home/me/envs/steerlab"])
        await harness.shell.on("squeue", exit: 0, lines: [controllerState])
        await harness.shell.on("serverd.host", exit: 0, lines: [daemonHost])
        // The engine's text form, which always ends with its count line.
        await harness.shell.on(
            "profile validate", exit: 0,
            lines: ["OK   profile: cluster/login/slurm", "0 failure(s), 0 warning(s)"])
        await harness.shell.on(
            ".steerlab-token", exit: 0, lines: [Self.secretToken])
    }

    /// Pre-seed a durable record so inspection has a controller job to
    /// reconcile — exactly what a previous CLI invocation would have left.
    ///
    /// `seenServing` is what an invocation that reached the site's server
    /// would have added, and `stoppedHere` what `cluster controller stop`
    /// would have. `at` is when the record was made: the harness's clock
    /// reads 1,000, and the test profile's controller job runs for 24 hours
    /// at most.
    ///
    /// `endState` is how an invocation saw the scheduler show the job ended,
    /// before the queue forgot it. `recordedInFull: false` is a record that
    /// a build before these fields wrote.
    private func seedControllerJob(
        _ harness: Harness, jobID: String = "4242", seenServing: Bool = false,
        stoppedHere: Bool = false, at: TimeInterval = 900, endState: String? = nil,
        recordedInFull: Bool = true
    ) throws {
        var record = ClusterOperationRecord(
            operationID: "op-seed", siteID: "test-cluster", siteProfileHash: "seed",
            target: .controllerRunning, state: .pending,
            startedAt: Date(timeIntervalSince1970: at),
            updatedAt: Date(timeIntervalSince1970: at))
        record.controllerJobID = jobID
        record.recordsControllerLife = recordedInFull
        if seenServing { record.controllerServingJobID = jobID }
        if let endState {
            record.controllerEndedJobID = jobID
            record.controllerEndedState = endState
        }
        try harness.operationStore.save(record)
        if stoppedHere {
            var stop = ClusterOperationRecord(
                operationID: "op-seed-stop", siteID: "test-cluster",
                siteProfileHash: "seed", target: .controllerRunning, state: .ready,
                startedAt: Date(timeIntervalSince1970: at + 1),
                updatedAt: Date(timeIntervalSince1970: at + 1))
            stop.controllerStoppedJobID = jobID
            try harness.operationStore.save(stop)
        }
    }

    // MARK: Cold site — the human boundary

    @Test func aColdSiteStopsAtTheHumanAuthenticationBoundary() async throws {
        let harness = try makeHarness("cold")
        // No rules at all: every probe fails, so there is no ControlMaster.
        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected,
            permissions: [.push, .bootstrap, .controllerStart, .openAuthTerminal])

        #expect(result.state == .needsHumanAuthentication)
        #expect(result.step == .authenticate)
        #expect(result.retryAfterSeconds == 5)
        #expect(result.nextAction?.requiresHuman == true)
        #expect(result.exitCode == 10)
        // The Terminal is opened ONCE, and nothing remote was attempted.
        #expect(harness.launcher.openCount == 1)
        #expect(await harness.shell.callCount(containing: "/usr/bin/rsync") == 0)
        // "sbatch" is also a substring of the rendered controller
        // script's FILE NAME, which the read-only staleness probe
        // names — so "no submission" has to be asserted about the
        // SUBMISSION, not the substring (§1 field report, 2026-08-20).
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
        // The failing LAYER is named, not just the step.
        #expect(result.message.contains("controlMaster"))
    }

    @Test func theAuthTerminalOpensOnlyWhenSeparatelyAuthorized() async throws {
        let harness = try makeHarness("cold-no-terminal")
        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected,
            permissions: .allMutations)
        #expect(result.state == .needsHumanAuthentication)
        // Every MUTATION permission granted and the window still did not open:
        // opening it is its own authorization.
        #expect(harness.launcher.openCount == 0)
    }

    // MARK: Permission gating, one mutation at a time

    @Test func pushIsNeverRunWithoutItsOwnPermission() async throws {
        let harness = try makeHarness("no-push")
        await harness.shell.on("-O check", exit: 0)
        await harness.shell.on("ConnectTimeout", exit: 0)
        // The remote manifest is absent ⇒ the payload is not deployed.
        await harness.shell.on(ClusterProvisioner.deploymentManifestFileName, exit: 1)

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .codeDeployed,
            permissions: [.bootstrap, .controllerStart])
        #expect(result.state == .needsApproval)
        #expect(result.step == .pushCode)
        #expect(result.nextAction?.missingPermissionFlags == ["--allow-push"])
        #expect(result.exitCode == 11)
        #expect(await harness.shell.callCount(containing: "/usr/bin/rsync") == 0)
        #expect(!result.changed)
    }

    @Test func bootstrapApplyIsNeverRunWithoutItsOwnPermission() async throws {
        let harness = try makeHarness("no-bootstrap")
        await scriptHealthySite(harness)
        // …except the environment, which is absent.
        await harness.shell.on("STEERLAB_PREFIX", exit: 1)
        await harness.shell.on(
            "bootstrap", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped,
            permissions: [.push, .controllerStart])
        #expect(result.state == .needsApproval)
        #expect(result.step == .bootstrapApply)
        #expect(result.nextAction?.missingPermissionFlags == ["--allow-bootstrap"])
        // The read-only DRY RUN did run (reviewing a plan needs no approval)…
        let calls = await harness.shell.joinedCalls()
        #expect(calls.contains { $0.contains("--dry-run") })
        // …and the real one did not.
        #expect(!calls.contains { $0.contains("bootstrap") && !$0.contains("--dry-run") })
    }

    @Test func controllerStartIsNeverRunWithoutItsOwnPermission() async throws {
        let harness = try makeHarness("no-controller")
        await scriptHealthySite(harness)
        // squeue answers that the job left the queue, and no job is recorded.
        await harness.shell.on("squeue", exit: 0, lines: [])
        await harness.shell.on("serverd.host", exit: 1)

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .controllerRunning,
            permissions: [.push, .bootstrap])
        #expect(result.state == .needsApproval)
        #expect(result.step == .controllerStart)
        #expect(result.nextAction?.missingPermissionFlags == ["--allow-controller-start"])
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
    }

    // MARK: A pending bootstrap job never locks the bootstrap rung

    /// A site that is not bootstrapped yet, whose dry run answers and whose
    /// rendered environment can be pushed.
    private func scriptUnbootstrappedSite(_ harness: Harness) async {
        await scriptHealthySite(harness)
        await harness.shell.on("STEERLAB_PREFIX", exit: 1)
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        await harness.shell.on(
            "--dry-run", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])
    }

    /// How many bootstrap jobs were SUBMITTED. The dry run goes through the
    /// same helper, and is not one.
    private func submitCount(_ harness: Harness) async -> Int {
        await harness.shell.joinedCalls().filter {
            $0.contains("submit-bootstrap-job.sh --bootstrap-script")
                && !$0.contains("--dry-run")
        }.count
    }

    /// The site sources its environment once a bootstrap job has been
    /// followed to its end, and not before.
    private func scriptEnvironmentThatSourcesAfterTheJob(_ harness: Harness) async {
        await harness.shell.on("STEERLAB_PREFIX") { earlier in
            earlier.contains { $0.contains("--status") }
                ? ClusterShellResult(exitCode: 0, lines: ["/home/me/envs/steerlab"])
                : ClusterShellResult(exitCode: 1)
        }
    }

    /// **Final review 1.** `ensure` makes its own plan and then applies. A
    /// job this Mac submitted for an EARLIER plan (the profile has changed
    /// since) is still recorded as pending, so applying the new plan is
    /// refused, and nothing in `ensure` could close the record. `ensure`
    /// now follows that job under its own plan's hash: nothing is submitted
    /// and nothing is pushed, and the record is closed.
    ///
    /// **Second review 4.** The job succeeded, so `ensure` goes on up the
    /// ladder on the environment that job built. Its answer says whose
    /// result that is, in the step's own words: the sentence used to be in
    /// the operation record and in nothing a caller reads.
    @Test func ensureFollowsAPendingBootstrapJobUnderItsOwnPlan() async throws {
        let harness = try makeHarness("ensure-pending-job")
        await scriptUnbootstrappedSite(harness)
        await scriptEnvironmentThatSourcesAfterTheJob(harness)
        try harness.operationStore.recordPendingBootstrapJob(
            ClusterPendingBootstrapJob(
                siteID: "test-cluster", jobID: "4242",
                statusFile: "/scratch/me/ws/b.status", planHash: "the-earlier-plan",
                submittedAt: Date(timeIntervalSince1970: 900)))
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                    + #""envFileOutcome":"installed"}"#,
            ])

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        #expect(result.step == .bootstrapApply)
        // The job was followed to its result…
        let probes = await harness.shell.joinedCalls().filter { $0.contains("--status") }
        #expect(probes.count == 1)
        #expect(probes.first?.contains("--job-id 4242") == true)
        // …and nothing new was submitted or pushed.
        #expect(await submitCount(harness) == 0)
        #expect(await harness.shell.callCount(containing: "STEERLAB_RENDERED_ENV_EOF") == 0)

        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == result.operationID })
        #expect(record.failureCode == nil, "the apply was refused: \(record.failureCode ?? "")")
        let step = try #require(record.steps.first { $0.step == .bootstrapApply })
        #expect(step.status == .succeeded)
        #expect(step.message.hasPrefix("bootstrap ok — job 4242"))
        #expect(
            step.message.contains(
                "job 4242 was submitted for the reviewed plan the-earlier-, and that is "
                    + "not the plan this site's profile and settings give now"))
        // The job is recorded under ITS plan, never under the one this
        // invocation made, and no job is pending any more.
        #expect(record.bootstrapJobID == "4242")
        #expect(record.bootstrapPlanHash == "the-earlier-plan")
        #expect(harness.operationStore.pendingBootstrapJob(forSite: "test-cluster") == nil)

        // The environment sources now, so the rung is satisfied, and the
        // answer says that the environment is that job's.
        #expect(result.state == .ready)
        #expect(result.failure == nil)
        #expect(
            result.message.hasPrefix(
                "Test Cluster is bootstrapped; the bootstrap step followed a job that "
                    + "this invocation did not submit, and this is that job's result: "
                    + "bootstrap ok — job 4242 — env /p (job 4242 was submitted for the "
                    + "reviewed plan the-earlier-, and that is not the plan this site's "
                    + "profile and settings give now"))
        #expect(result.message.hasSuffix(step.message))
    }

    /// **Second review 4 and 3.** The same for a job ADOPTED from the site
    /// (a record with no plan hash): it is followed without a push, and the
    /// answer says that it was adopted. A job this invocation submitted
    /// itself adds nothing to the answer.
    @Test func ensureSaysWhoseResultAnAdoptedJobIsAndNothingForItsOwn() async throws {
        let done = [
            "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
            #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                + #""envFileOutcome":"installed"}"#,
        ]
        let adopted = try makeHarness("ensure-adopted-job")
        await scriptUnbootstrappedSite(adopted)
        await scriptEnvironmentThatSourcesAfterTheJob(adopted)
        try adopted.operationStore.recordPendingBootstrapJob(
            ClusterPendingBootstrapJob(
                siteID: "test-cluster", jobID: "4242",
                statusFile: "/scratch/me/ws/b.status",
                submittedAt: Date(timeIntervalSince1970: 900)))
        await adopted.shell.on("--status", exit: 0, lines: done)
        let followed = try await adopted.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        #expect(followed.state == .ready)
        #expect(await submitCount(adopted) == 0)
        #expect(await adopted.shell.callCount(containing: "STEERLAB_RENDERED_ENV_EOF") == 0)
        #expect(
            followed.message.hasPrefix(
                "Test Cluster is bootstrapped; the bootstrap step followed a job that "
                    + "this invocation did not submit, and this is that job's result: "
                    + "bootstrap ok — job 4242 — env /p (job 4242 was ADOPTED"))
        // What the adopted job installed is not called this profile's render.
        #expect(!followed.message.contains("installed from the profile's render"))

        // A job this invocation submits is its own: nothing is added.
        let own = try makeHarness("ensure-own-job")
        await scriptUnbootstrappedSite(own)
        await scriptEnvironmentThatSourcesAfterTheJob(own)
        await own.shell.on(
            "submit-bootstrap-job.sh --bootstrap-script", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4242",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await own.shell.on("--status", exit: 0, lines: done)
        await own.shell.on(
            "--dry-run", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])
        let submitted = try await own.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        #expect(await submitCount(own) == 1)
        #expect(submitted.state == .ready)
        #expect(submitted.message == "Test Cluster is bootstrapped")
    }

    /// A bootstrap job that has reached its verdict is not pending, whatever
    /// state the `ensure` that saw it finish ended in. `ensure`'s own record
    /// names the job, and that record used to be read as a pending job:
    /// every later `ensure` followed the finished job again and never
    /// submitted another.
    ///
    /// **Second review 1.** The price of that rule is that a repeated
    /// `ensure` submits a new job after each failed one. So the invocation
    /// in which the job FAILED says so: `failed` (exit 70), the step's own
    /// message, an error with the step's code, a repair that names this
    /// site and says what a repeat does, and no next action. It used to
    /// answer `planned`, exit 0, "apply the reviewed plan", with the next
    /// action `cluster ensure`. A second `ensure` still submits: that is now
    /// a caller's decision, made with the failure in front of it.
    @Test func aBootstrapJobThatFailedEndsEnsureAsFailedAndIsNotFollowedAgain() async throws {
        let harness = try makeHarness("ensure-finished-job")
        await scriptUnbootstrappedSite(harness)
        await harness.shell.on(
            "submit-bootstrap-job.sh --bootstrap-script", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4242",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-code-1 job=4242 exit=1",
                #"{"ok":false,"steps":{"condaDetect":"failed"},"envFile":"/e","prefix":"/p"}"#,
            ])
        // The dry run goes through the same helper, and must keep its answer.
        await harness.shell.on(
            "--dry-run", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])

        let first = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        #expect(first.step == .bootstrapApply)
        #expect(first.state == .failed)
        #expect(first.exitCode == 70)
        #expect(first.message == "bootstrap step(s) failed: condaDetect")
        #expect(first.nextAction == nil)
        #expect(first.retryAfterSeconds == nil)
        let failure = try #require(first.failure)
        #expect(failure.code == "bootstrapApplyFailed")
        #expect(failure.reason == first.message)
        #expect(
            failure.repairAction
                == "Find the cause first: the message names what failed, and the log of "
                + "bootstrap job 4242 is on the site (`/scratch/me/ws/b.log`). Correct it "
                + "on the site or in the site profile. Then run `steerlab-cli cluster "
                + "ensure --site test-cluster --target bootstrapped --allow-bootstrap` "
                + "again, with any other option this invocation was given, which submits "
                + "a new bootstrap job where the site still has no "
                + "bootstrapped environment. A repeat before the cause is corrected fails "
                + "the same way.")
        #expect(await submitCount(harness) == 1)
        // The job failed, and is finished: nothing is pending.
        #expect(harness.operationStore.pendingBootstrapJob(forSite: "test-cluster") == nil)
        // The record keeps the step's own code and the same repair.
        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == first.operationID })
        #expect(record.state == .failed)
        #expect(record.failureCode == "bootstrapApplyFailed")
        #expect(record.repairAction == failure.repairAction)

        // The next ensure submits a new job. It used to follow job 4242 again.
        let second = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        #expect(await submitCount(harness) == 2)
        #expect(second.state == .failed)
    }

    /// **Second review 1.** A refusal the followed job reported ends `ensure`
    /// as a failure too, under the refusal's own code and with its own
    /// repair, with this site's id in it. Here the job was submitted for an
    /// earlier plan that replaced the environment file, and the file had
    /// changed by the time the job reached it.
    @Test func aRefusalTheFollowedJobReportedEndsEnsureAsFailedUnderItsOwnCode() async throws {
        let harness = try makeHarness("ensure-refusal")
        await scriptUnbootstrappedSite(harness)
        try harness.operationStore.recordPendingBootstrapJob(
            ClusterPendingBootstrapJob(
                siteID: "test-cluster", jobID: "4243",
                statusFile: "/scratch/me/ws/b.status", planHash: "the-earlier-plan",
                submittedAt: Date(timeIntervalSince1970: 900)))
        let found = String(repeating: "c", count: 64)
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-code-1 job=4243 exit=1",
                #"{"ok":false,"steps":{"envFile":"failed"},"#
                    + #""envFile":"/home/me/steerlab-cluster.env","prefix":"/p","#
                    + #""envFileOutcome":"changed","envFileInstalledSha256":"\#(found)"}"#,
            ])

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        #expect(result.state == .failed)
        #expect(result.exitCode == 70)
        #expect(result.step == .bootstrapApply)
        #expect(result.nextAction == nil)
        let failure = try #require(result.failure)
        #expect(failure.code == "environmentFileChanged")
        #expect(result.message == failure.reason)
        // The refusal's own sentence, and whose job it was.
        #expect(
            result.message.hasPrefix(
                "the environment file /home/me/steerlab-cluster.env is not the file the "
                    + "reviewed plan saw (it is now sha256 cccccccccccc), so it was not "
                    + "replaced and the file is as it was (job 4243 was submitted for the "
                    + "reviewed plan the-earlier-"))
        // The refusal's own repair, naming this site, then what a repeat does.
        #expect(
            failure.repairAction.hasPrefix(
                "Plan again: `steerlab-cli cluster bootstrap plan --site test-cluster "
                    + "--replace-env-file` shows the difference against the file as it is "
                    + "now, and prints the plan hash to apply. Then run `steerlab-cli "
                    + "cluster ensure --site test-cluster --target bootstrapped "
                    + "--allow-bootstrap` again, with any other option this invocation "
                    + "was given, which submits a new bootstrap job"))
        #expect(!failure.repairAction.contains("<id>"))
        #expect(await submitCount(harness) == 0)
        #expect(harness.operationStore.pendingBootstrapJob(forSite: "test-cluster") == nil)

        // A second ensure submits a job of its own plan: a caller's decision.
        await harness.shell.on(
            "submit-bootstrap-job.sh --bootstrap-script", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4250",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/c.status",
            ])
        await harness.shell.on(
            "--dry-run", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])
        _ = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        #expect(await submitCount(harness) == 1)
    }

    // MARK: Controller reconciliation

    @Test func aQueuedControllerStaysPendingAndIsNeverResubmitted() async throws {
        let harness = try makeHarness("pending")
        await scriptHealthySite(harness, controllerState: "PENDING|Resources")
        await harness.shell.on("serverd.host", exit: 1)
        try seedControllerJob(harness)

        let first = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .controllerRunning,
            permissions: .allMutations)
        #expect(first.state == .pending)
        #expect(first.step == .controllerWait)
        #expect(first.schedulerJobID == "4242")
        #expect(first.schedulerState == "PENDING")
        #expect(first.retryAfterSeconds == 30)
        #expect(first.exitCode == 12)

        // Polling it again keeps it pending — a wait never decays into a
        // timeout failure, and it never mints a second job.
        let second = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .controllerRunning,
            permissions: .allMutations)
        #expect(second.state == .pending)
        #expect(!second.changed)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
    }

    @Test func anUnreadableSchedulerStateDegradesAndNeverResubmits() async throws {
        let harness = try makeHarness("scheduler-down")
        await scriptHealthySite(harness)
        // ssh itself failed: the probe is unavailable, the job is unknown.
        await harness.shell.on("squeue", exit: 255, lines: ["ssh: connect: timed out"])
        try seedControllerJob(harness)

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .controllerRunning,
            permissions: .allMutations)
        #expect(result.state == .degraded)
        #expect(result.step == .controllerWait)
        #expect(result.exitCode == 13)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
        #expect(result.observed.controller == .unknown(
            reason: "the scheduler probe failed, so the job's state is unknown — "
                + "an unproven death never licenses a resubmit"))
    }

    @Test func controllerReconciliationCoversEveryState() async throws {
        // absent (squeue answered, nothing queued) with no host file.
        let absent = try makeHarness("controller-absent")
        await scriptHealthySite(absent, controllerState: "")
        await absent.shell.on("squeue", exit: 0, lines: [])
        await absent.shell.on("serverd.host", exit: 1)
        // The recorded job was seen serving, so a queue that no longer shows
        // it says no more than that it is gone.
        try seedControllerJob(absent, seenServing: true)
        var observed = try await absent.coordinator.status(siteReference: "test-cluster")
        #expect(observed.controller == .absent)
        #expect(observed.daemonHost == .absent)

        // The same queue, and a recorded job that was never seen serving and
        // cannot have run to its time limit: it ended before serving.
        let early = try makeHarness("controller-ended-early")
        await scriptHealthySite(early, controllerState: "")
        await early.shell.on("squeue", exit: 0, lines: [])
        await early.shell.on("serverd.host", exit: 1)
        try seedControllerJob(early)
        observed = try await early.coordinator.status(siteReference: "test-cluster")
        #expect(observed.controller == .endedBeforeServing(jobID: "4242", state: nil))
        #expect(observed.controller.summary == "ended before serving (4242 not in the queue)")
        #expect(observed.daemonHost == .absent)

        // pending, before any host file exists.
        let pending = try makeHarness("controller-pending")
        await scriptHealthySite(pending, controllerState: "PENDING|Priority")
        await pending.shell.on("serverd.host", exit: 1)
        try seedControllerJob(pending)
        observed = try await pending.coordinator.status(siteReference: "test-cluster")
        #expect(observed.controller == .pending(jobID: "4242", reason: "Priority"))
        #expect(observed.daemonHost == .absent)

        // running, but the host file has not been written yet.
        let starting = try makeHarness("controller-starting")
        await scriptHealthySite(starting)
        await starting.shell.on("serverd.host", exit: 1)
        try seedControllerJob(starting)
        observed = try await starting.coordinator.status(siteReference: "test-cluster")
        #expect(observed.controller == .running(jobID: "4242"))
        #expect(observed.daemonHost == .absent)

        // running WITH a current host file — the only trustworthy shape.
        let healthy = try makeHarness("controller-healthy")
        await scriptHealthySite(healthy)
        try seedControllerJob(healthy)
        observed = try await healthy.coordinator.status(siteReference: "test-cluster")
        #expect(observed.controller == .running(jobID: "4242"))
        #expect(observed.daemonHost == .current(host: "c4-12"))

        // failed.
        let failed = try makeHarness("controller-failed")
        await scriptHealthySite(failed, controllerState: "TIMEOUT|TimeLimit")
        try seedControllerJob(failed)
        observed = try await failed.coordinator.status(siteReference: "test-cluster")
        #expect(observed.controller == .failed(jobID: "4242", state: "TIMEOUT"))
        // A host file that outlived its job is STALE, never proof of life.
        if case .stale(let host, _) = observed.daemonHost {
            #expect(host == "c4-12")
        } else {
            Issue.record("a host file from a dead job must read stale, got \(observed.daemonHost)")
        }

        // A host file with NO recorded job of ours: unattributable, so the
        // state is unknown — which the planner refuses to treat as a start.
        let orphan = try makeHarness("controller-orphan")
        await scriptHealthySite(orphan)
        observed = try await orphan.coordinator.status(siteReference: "test-cluster")
        if case .unknown = observed.controller {} else {
            Issue.record("an unattributable host file must not read absent")
        }
    }

    // MARK: A bootstrap that is not a scheduler job

    /// **Second review 5.** Where the bootstrap is not a scheduler job, the
    /// operation does not look for a pending job, so `ensure` must not
    /// supply an open record's plan hash: it was refused as a stale plan on
    /// every `ensure`. Its own plan is applied, as before the first round.
    @Test func ensureAppliesItsOwnPlanWhereTheBootstrapIsNotASchedulerJob() async throws {
        let harness = try makeHarness("ensure-ssh-host", bootstrapTarget: .sshHost)
        await scriptHealthySite(harness)
        // The site sources its environment once the bootstrap has run on the
        // host, and not before. (A site that still did not source after a
        // bootstrap that reported success is a failure of its own, and is
        // not what this test is about.)
        await harness.shell.on("STEERLAB_PREFIX") { earlier in
            earlier.contains {
                $0.contains("bootstrap.sh") && !$0.contains("--dry-run")
                    && !$0.contains("STEERLAB_RENDERED_ENV_EOF")
            }
                ? ClusterShellResult(exitCode: 0, lines: ["/home/me/envs/steerlab"])
                : ClusterShellResult(exitCode: 1)
        }
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        // The run itself, on the SSH host, and then the dry run, which is
        // registered last so that it keeps its own answer.
        await harness.shell.on(
            "bootstrap.sh", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"ok"},"envFile":"/e","prefix":"/p"}"#])
        await harness.shell.on(
            "--dry-run", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])
        // An open record that names a plan hash: this site was bootstrapped
        // through a scheduler job once, and its target has changed since.
        try harness.operationStore.recordPendingBootstrapJob(
            ClusterPendingBootstrapJob(
                siteID: "test-cluster", jobID: "4242",
                statusFile: "/scratch/me/ws/b.status", planHash: "the-earlier-plan",
                submittedAt: Date(timeIntervalSince1970: 900)))

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        #expect(result.step == .bootstrapApply)
        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == result.operationID })
        #expect(record.failureCode == nil, "refused as \(record.failureCode ?? "")")
        let step = try #require(record.steps.first { $0.step == .bootstrapApply })
        #expect(step.status == .succeeded, "\(step.message)")
        #expect(step.message.hasPrefix("bootstrap ok"))
        // The bootstrap ran once, on the host, and no job was probed.
        let runs = await harness.shell.joinedCalls().filter {
            $0.contains("bootstrap.sh") && !$0.contains("--dry-run")
                && !$0.contains("STEERLAB_RENDERED_ENV_EOF")
        }
        #expect(runs.count == 1)
        #expect(await harness.shell.callCount(containing: "--status") == 0)
    }

    /// **Second review 1.** The apply's own failure, where there is no job:
    /// the bootstrap ran on the SSH host and a step failed. `ensure` ends as
    /// `failed` with the step's message, and the repair says that a repeat
    /// runs the bootstrap again, not that it submits a job.
    @Test func aBootstrapThatFailedOnTheSSHHostEndsEnsureAsFailedToo() async throws {
        let harness = try makeHarness("ensure-ssh-host-failed", bootstrapTarget: .sshHost)
        await scriptHealthySite(harness)
        await harness.shell.on("STEERLAB_PREFIX", exit: 1)
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        await harness.shell.on(
            "bootstrap.sh", exit: 1,
            lines: [#"{"ok":false,"steps":{"pipInstall":"failed"},"envFile":"/e","prefix":"/p"}"#])
        await harness.shell.on(
            "--dry-run", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        #expect(result.state == .failed)
        #expect(result.exitCode == 70)
        #expect(result.message == "bootstrap step(s) failed: pipInstall")
        #expect(result.nextAction == nil)
        let failure = try #require(result.failure)
        #expect(failure.code == "bootstrapApplyFailed")
        #expect(
            failure.repairAction
                == "Find the cause first: the message says what failed. Correct it on the "
                + "site or in the site profile. Then run `steerlab-cli cluster ensure "
                + "--site test-cluster --target bootstrapped --allow-bootstrap` again, "
                + "with any other option this invocation was given, "
                + "which runs the bootstrap again where the site still has no bootstrapped "
                + "environment. A repeat before the cause is corrected fails the same way.")
    }

    // MARK: A step that ran and failed ends the invocation as a failure
    //
    // `ensure` built its answer from the plan made BEFORE the step. So a
    // push whose rsync exited 23 answered `planned`, exit 0, "no server
    // payload is deployed at this site", with the next action `cluster
    // ensure`, and a caller that did as it was told repeated the failure for
    // good. Every step that runs and reaches a failure now ends the
    // invocation as `failed` (exit 70), with the step's own message, the
    // code the single-step verb gives the same failure, and a repair that
    // ends with the command to repeat and what a repeat does. A wait and a
    // boundary answer as they did.

    /// What the answer of a step that ran and failed has, whichever step it
    /// is, and what its operation record keeps.
    private func expectFailed(
        _ result: ClusterLifecycleResult, _ harness: Harness,
        step: ClusterLifecycleStep, code: String, message: String, repair: String,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        #expect(result.state == .failed, sourceLocation: sourceLocation)
        #expect(result.exitCode == 70, sourceLocation: sourceLocation)
        #expect(result.step == step, sourceLocation: sourceLocation)
        #expect(result.message == message, sourceLocation: sourceLocation)
        #expect(result.nextAction == nil, sourceLocation: sourceLocation)
        #expect(result.retryAfterSeconds == nil, sourceLocation: sourceLocation)
        let failure = try #require(result.failure, sourceLocation: sourceLocation)
        #expect(failure.code == code, sourceLocation: sourceLocation)
        #expect(failure.reason == message, sourceLocation: sourceLocation)
        #expect(failure.repairAction == repair, sourceLocation: sourceLocation)
        #expect(!failure.repairAction.contains("<id>"), sourceLocation: sourceLocation)
        // The record keeps the step's own code and the same repair, and the
        // step is recorded as failed with the same message.
        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == result.operationID },
            sourceLocation: sourceLocation)
        #expect(record.state == .failed, sourceLocation: sourceLocation)
        #expect(record.failureCode == code, sourceLocation: sourceLocation)
        #expect(record.repairAction == repair, sourceLocation: sourceLocation)
        let noted = try #require(
            record.steps.first { $0.step == step }, sourceLocation: sourceLocation)
        #expect(noted.status == .failed, sourceLocation: sourceLocation)
        #expect(noted.message == message, sourceLocation: sourceLocation)
    }

    /// What an answer that is not a failure has: no error, whatever else.
    private func expectNoFailure(
        _ result: ClusterLifecycleResult, state: ClusterLifecycleState, exit: Int32,
        step: ClusterLifecycleStep,
        sourceLocation: SourceLocation = #_sourceLocation
    ) {
        #expect(result.failure == nil, sourceLocation: sourceLocation)
        #expect(result.state == state, sourceLocation: sourceLocation)
        #expect(result.exitCode == exit, sourceLocation: sourceLocation)
        #expect(result.step == step, sourceLocation: sourceLocation)
    }

    /// The repair of a step whose command ended with ssh's own exit code,
    /// up to the command to repeat.
    private static let sessionRepair =
        "The SSH session to the site was most likely lost, and then there is nothing to "
        + "correct on the site or in the site profile. Check the session with "
        + "`steerlab-cli cluster auth status --site test-cluster`, and where it is not "
        + "alive authenticate again with `steerlab-cli cluster auth open --site "
        + "test-cluster`. Where it is alive, the command itself ended with 255, and the "
        + "message says how its output ended"

    /// A payload whose manifest verifies, so that a push reaches rsync.
    /// Returns what the site's copy of the manifest reads as once deployed.
    private func installVerifiablePayload(_ harness: Harness) throws -> String {
        let manifest = ResourceManifest(
            appVersion: "0.9.25", serverVersion: "0.9.25", protocolVersion: 1,
            sourceRevision: "0a1b2c3d", files: [:])
        try manifest.write(
            to: harness.payloadRoot.appending(
                component: ClusterProvisioner.deploymentManifestFileName))
        return String(decoding: try manifest.canonicalJSON(), as: UTF8.self)
    }

    /// A site with a live session and no payload deployed.
    private func scriptSiteWithNoPayload(_ harness: Harness) async {
        await scriptHealthySite(harness)
        await harness.shell.on(ClusterProvisioner.deploymentManifestFileName, exit: 1)
    }

    private static let rsyncSaid = [
        "rsync: [sender] change_dir \"/payload/Server\" failed: No such file or directory (2)",
        "",
        "rsync error: some files/attrs were not transferred (see previous errors) "
            + "(code 23) at main.c(1338) [sender=3.2.7]",
        "",
    ]

    @Test func aPushThatFailedEndsEnsureAsFailedAndSaysWhatRsyncSaid() async throws {
        let harness = try makeHarness("push-failed")
        _ = try installVerifiablePayload(harness)
        await scriptSiteWithNoPayload(harness)
        await harness.shell.on("/usr/bin/rsync", exit: 23, lines: Self.rsyncSaid)

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .codeDeployed, permissions: [.push])
        try expectFailed(
            result, harness, step: .pushCode, code: "pushCodeFailed",
            message: "rsync exited 23 — is the ControlMaster still alive? Its output "
                + "ended: rsync error: some files/attrs were not transferred (see "
                + "previous errors) (code 23) at main.c(1338) [sender=3.2.7]",
            repair: "Find the cause first: the message says what failed, and ends with "
                + "how rsync's output ended where rsync ran. Correct it on this Mac, "
                + "where the payload is, or on the site, where it is pushed to. Then run "
                + "`steerlab-cli cluster ensure --site test-cluster --target "
                + "code-deployed --allow-push` again, with any other option this "
                + "invocation was given, which pushes the server payload again. A repeat "
                + "before the cause is corrected fails the same way.")
        #expect(!result.changed)
        #expect(await harness.shell.callCount(containing: "/usr/bin/rsync") == 1)
        // What it used to say is still in the plan, and is no longer the answer.
        #expect(result.plan.next?.reason == "no server payload is deployed at this site")
    }

    /// A step that failed, or that is asked for again, in front of a
    /// controller job that ended before serving names that job in its
    /// message: correcting the step is not all that remains, and the repeat
    /// the answer ends with would answer for the controller. The failure's
    /// reason is the message, and its repair is the step's own.
    @Test func anAnswerForAStepInFrontOfAWithheldControllerNamesIt() async throws {
        let behind = "; behind that step, controller job 4242 ended (FAILED) without "
            + "having been seen serving" + Self.noJobToReplaceIt

        let failing = try makeHarness("push-failed-in-front")
        _ = try installVerifiablePayload(failing)
        await scriptSiteWithNoPayload(failing)
        await failing.shell.on("squeue", exit: 0, lines: ["FAILED|NonZeroExitCode"])
        await failing.shell.on("serverd.host", exit: 1)
        await failing.shell.on("/usr/bin/rsync", exit: 23, lines: Self.rsyncSaid)
        await failing.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        try seedControllerJob(failing)
        let failed = try await failing.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        #expect(failed.state == .failed)
        #expect(failed.exitCode == 70)
        #expect(failed.step == .pushCode)
        #expect(
            failed.message
                == "rsync exited 23 — is the ControlMaster still alive? Its output "
                + "ended: rsync error: some files/attrs were not transferred (see "
                + "previous errors) (code 23) at main.c(1338) [sender=3.2.7]" + behind)
        let failure = try #require(failed.failure)
        #expect(failure.code == "pushCodeFailed")
        #expect(failure.reason == failed.message)
        #expect(failure.repairAction.hasPrefix("Find the cause first: "))
        #expect(!failure.repairAction.contains("behind that step"))
        #expect(!failure.repairAction.contains("4242"))
        #expect(failed.nextAction == nil)
        #expect(failed.retryAfterSeconds == nil)
        // The step's own note in the record is the step's sentence.
        let record = try #require(
            failing.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == failed.operationID })
        #expect(record.failureCode == "pushCodeFailed")
        #expect(
            record.steps.first { $0.step == .pushCode }?.message.contains("behind that step")
                == false)
        #expect(await failing.shell.callCount(containing: "&& sbatch ") == 0)

        // The push reported success, and the site still shows no payload.
        let unmoved = try makeHarness("push-again-in-front")
        _ = try installVerifiablePayload(unmoved)
        await scriptSiteWithNoPayload(unmoved)
        await unmoved.shell.on("squeue", exit: 0, lines: ["FAILED|NonZeroExitCode"])
        await unmoved.shell.on("serverd.host", exit: 1)
        await unmoved.shell.on("/usr/bin/rsync", exit: 0)
        await unmoved.shell.on("BUILD_COMMIT", exit: 0)
        await unmoved.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        try seedControllerJob(unmoved)
        let again = try await unmoved.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        expectNoFailure(again, state: .degraded, exit: 13, step: .pushCode)
        #expect(again.retryAfterSeconds == 15)
        #expect(
            again.message
                == "the pushCode step ran in this invocation and reported success, and "
                + "the plan made after it asks for the same step again: no server "
                + "payload is deployed at this site [payload: absent]" + behind)
        #expect(again.nextAction?.verb == "cluster ensure")
        #expect(await unmoved.shell.callCount(containing: "&& sbatch ") == 0)

        // With nothing withheld behind it, the same failure ends with the
        // step's own sentence.
        let plain = try makeHarness("push-failed-nothing-behind")
        _ = try installVerifiablePayload(plain)
        await scriptSiteWithNoPayload(plain)
        await plain.shell.on("/usr/bin/rsync", exit: 23, lines: Self.rsyncSaid)
        let alone = try await plain.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        #expect(alone.failure?.code == "pushCodeFailed")
        #expect(alone.message.hasSuffix("[sender=3.2.7]"))
        #expect(alone.failure?.reason == alone.message)
    }

    /// A payload that does not verify against its manifest fails the push
    /// before rsync runs. That is a failure of the step too.
    @Test func aPushRefusedBeforeRsyncRanEndsEnsureAsFailedToo() async throws {
        let harness = try makeHarness("push-unverified")
        // The harness's own manifest is not one the payload verifies against.
        await scriptSiteWithNoPayload(harness)

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .codeDeployed, permissions: [.push])
        #expect(result.state == .failed)
        #expect(result.exitCode == 70)
        #expect(result.step == .pushCode)
        #expect(result.failure?.code == "pushCodeFailed")
        #expect(result.message.hasPrefix("the deployment manifest at "))
        #expect(result.message.hasSuffix(
            "rebuild the payload (scripts/make-server-payload.sh) before pushing"))
        #expect(result.nextAction == nil)
        #expect(await harness.shell.callCount(containing: "/usr/bin/rsync") == 0)
    }

    /// Exit 255 is ssh's own: the session was lost. The message says so, and
    /// the repair is about the session, not about the site or its profile.
    @Test func aPushWhoseSessionWasLostSaysSoAndRepairsTheSession() async throws {
        let harness = try makeHarness("push-session")
        _ = try installVerifiablePayload(harness)
        await scriptSiteWithNoPayload(harness)
        await harness.shell.on(
            "/usr/bin/rsync", exit: 255,
            lines: [
                "ssh: connect to host login.test port 22: Operation timed out",
                "rsync: connection unexpectedly closed (0 bytes received so far) [sender]",
                "rsync error: unexplained error (code 255) at io.c(232) [sender=3.2.7]",
            ])

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .codeDeployed, permissions: [.push])
        try expectFailed(
            result, harness, step: .pushCode, code: "pushCodeFailed",
            message: "rsync exited 255 — is the ControlMaster still alive? The SSH "
                + "session to the site was lost, most likely: 255 is the exit code ssh gives for a failure of its own. Its output "
                + "ended: rsync error: unexplained error (code 255) at io.c(232) "
                + "[sender=3.2.7]",
            repair: Self.sessionRepair
                + ". Then run `steerlab-cli cluster ensure --site test-cluster --target "
                + "code-deployed --allow-push` again, with any other option this "
                + "invocation was given, which pushes the server payload again. A repeat "
                + "while the session is not alive stops at the authentication step.")
        #expect(!result.failure!.repairAction.contains("site profile. Correct"))
    }

    /// A bootstrap plan whose dry run failed, and one that was refused under
    /// a code of its own. Neither leaves a plan to apply, and nothing is
    /// submitted.
    @Test func aBootstrapPlanThatFailedOrWasRefusedEndsEnsureAsFailed() async throws {
        let again = "Then run `steerlab-cli cluster ensure --site test-cluster --target "
            + "bootstrapped --allow-bootstrap` again, with any other option this "
            + "invocation was given, which makes the bootstrap plan again, a dry run "
            + "that changes nothing on the site. A repeat before the cause is corrected "
            + "fails the same way."

        // The dry run failed and named no cause of its own.
        let unnamed = try makeHarness("plan-failed")
        await scriptUnbootstrappedSite(unnamed)
        await unnamed.shell.on(
            "--dry-run", exit: 1,
            lines: ["bash: Server/scripts/bootstrap.sh: No such file or directory", ""])
        let failed = try await unnamed.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        try expectFailed(
            failed, unnamed, step: .bootstrapPlan, code: "bootstrapPlanFailed",
            message: "dry run produced no machine-readable plan (exit 1). Its output "
                + "ended: bash: Server/scripts/bootstrap.sh: No such file or directory",
            repair: "Find the cause first: the message says what failed, and "
                + "`steerlab-cli cluster bootstrap plan --site test-cluster` prints the "
                + "whole dry run. Correct it on the site or in the site profile. " + again)
        #expect(!failed.changed)
        #expect(await submitCount(unnamed) == 0)

        // The script's dry run says it will keep a file that this plan says
        // it will install: refused by name, with the refusal's own repair.
        let refused = try makeHarness("plan-refused")
        await scriptUnbootstrappedSite(refused)
        await refused.shell.on(
            "STEERLAB_ENV_FILE_STATE", exit: 0, lines: environmentFileReadAnswer(nil))
        await refused.shell.on(
            "--dry-run", exit: 0,
            lines: [
                #"{"ok":true,"steps":{"condaDetect":"planned","envFile":"skipped"},"#
                    + #""envFile":"/home/me/steerlab-cluster.env","prefix":"/p","#
                    + #""envFileOutcome":"kept","envFileInstalledSha256":"absent"}"#
            ])
        let disagreed = try await refused.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        try expectFailed(
            disagreed, refused, step: .bootstrapPlan, code: "bootstrapPlanDisagrees",
            message: "this plan says the environment file ~/steerlab-cluster.env will be "
                + "installed, and the bootstrap script's own dry run says it will be kept "
                + "— the two must agree, so nothing was planned",
            repair: "Deploy the current payload with `steerlab-cli cluster push --site "
                + "test-cluster`, then plan again; if the site's profile names its own "
                + "bootstrap script (environment.bootstrapPath), that script must pass "
                + "--replace-env-file, --env-file-sha256, and "
                + "--expect-installed-env-sha256 through and print bootstrap.sh's report "
                + "line. " + again)
        #expect(await submitCount(refused) == 0)
    }

    /// The two bootstrap steps, with ssh's own exit code. The repair of the
    /// apply step used to say to correct the site or the site profile for a
    /// submission that had lost its session. It is about the session, for
    /// the plan and for the apply.
    @Test func aBootstrapStepWhoseSessionWasLostRepairsTheSessionAndNotTheSite() async throws {
        let again = "Then run `steerlab-cli cluster ensure --site test-cluster --target "
            + "bootstrapped --allow-bootstrap` again, with any other option this "
            + "invocation was given, which "
        let unrepaired = " A repeat while the session is not alive stops at the "
            + "authentication step."

        // The submission of the bootstrap job was cut off.
        let cut = try makeHarness("apply-session")
        await scriptUnbootstrappedSite(cut)
        await cut.shell.on(
            "submit-bootstrap-job.sh --bootstrap-script", exit: 255,
            lines: ["Connection to login.test closed by remote host."])
        // The dry run goes through the same helper, and must keep its answer.
        await cut.shell.on(
            "--dry-run", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])
        let applied = try await cut.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        try expectFailed(
            applied, cut, step: .bootstrapApply, code: "bootstrapApplyFailed",
            message: "bootstrap submission exited 255. The SSH session to the site was "
                + "lost, most likely: 255 is the exit code ssh gives for a failure of its own. Its output ended: Connection to "
                + "login.test closed by remote host.",
            repair: Self.sessionRepair + ". " + again
                + "submits a new bootstrap job where the site still has no bootstrapped "
                + "environment." + unrepaired)
        #expect(!applied.failure!.repairAction.contains("Correct it on the site"))
        #expect(await submitCount(cut) == 1)
        #expect(cut.operationStore.pendingBootstrapJob(forSite: "test-cluster") == nil)

        // The dry run never reached the site.
        let unreached = try makeHarness("plan-session")
        await scriptUnbootstrappedSite(unreached)
        await unreached.shell.on(
            "--dry-run", exit: 255,
            lines: ["ssh: connect to host login.test port 22: Operation timed out"])
        let planned = try await unreached.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        try expectFailed(
            planned, unreached, step: .bootstrapPlan, code: "bootstrapPlanFailed",
            message: "dry run produced no machine-readable plan (exit 255). The SSH "
                + "session to the site was lost, most likely: 255 is the exit code ssh gives for a failure of its own. Its output "
                + "ended: ssh: connect to host login.test port 22: Operation timed out",
            repair: Self.sessionRepair + ". " + again
                + "makes the bootstrap plan again, a dry run that changes nothing on the "
                + "site." + unrepaired)
        #expect(await submitCount(unreached) == 0)
    }

    /// A validation that ran and failed. Its findings are in the observation
    /// the result carries, and the repair points at them.
    @Test func aValidationThatFailedEndsEnsureAsFailedUnderValidateFailed() async throws {
        let harness = try makeHarness("validate-failed")
        await scriptHealthySite(harness)
        await harness.shell.on(
            "profile validate", exit: 1,
            lines: [
                "OK   profile: cluster/login/slurm",
                "FAIL runRoot: /scratch/me/ws/runs is not writable",
                "1 failure(s), 0 warning(s)",
            ])

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .validated, permissions: [])
        try expectFailed(
            result, harness, step: .validate, code: "validateFailed",
            message: "FAIL runRoot: /scratch/me/ws/runs is not writable (read from the "
                + "engine's text lines, which carry no repairs)",
            // No finding names a repair, so the repair says where they are.
            repair: "Find the cause first: each failed check is listed in advisoryDetails "
                + "(printed as ADVISORY lines without --json), and none of them names a "
                + "repair. Correct what they name on the site or in the site profile. "
                + "Then run `steerlab-cli cluster ensure --site test-cluster --target "
                + "validated` again, with any other option this invocation was given, "
                + "which runs the validation again. A repeat before the cause is "
                + "corrected fails the same way.")
        #expect(!result.changed)
        // The observation carries the validation that just failed.
        #expect(result.observed.profileValidation.summary == "fail (1)")
        #expect(result.observed.profileValidation.findings.map(\.code) == ["runRoot"])
        #expect(await harness.shell.callCount(containing: "profile validate") == 1)
    }

    @Test func aControllerSubmissionThatFailedEndsEnsureAsFailed() async throws {
        let again = "Then run `steerlab-cli cluster ensure --site test-cluster --target "
            + "controller-running --allow-controller-start` again, with any other option "
            + "this invocation was given, which submits a controller job again where "
            + "none is recorded as running or queued for the site, and the last one "
            + "recorded did not end before serving."

        let harness = try makeHarness("controller-failed-submit")
        await scriptHealthySite(harness)
        await harness.shell.on("squeue", exit: 0, lines: [])
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on(
            "&& sbatch ", exit: 1,
            lines: [
                "sbatch: error: Batch job submission failed: Invalid account or "
                    + "account/partition combination specified",
                "",
            ])
        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .controllerRunning,
            permissions: [.controllerStart])
        try expectFailed(
            result, harness, step: .controllerStart, code: "controllerStartFailed",
            message: "sbatch did not report a job id (exit 1) — check "
                + "partition/walltime/account for this site. Its output ended: sbatch: "
                + "error: Batch job submission failed: Invalid account or "
                + "account/partition combination specified",
            repair: "Find the cause first: the message says what failed, and ends with "
                + "how the submission's output ended. Correct it on the site or in the "
                + "site profile. " + again
                + " A repeat before the cause is corrected fails the same way.")
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
        #expect(harness.operationStore.lastControllerJobID(forSite: "test-cluster") == nil)

        // A session lost during the submission: the job may have been queued
        // and not recorded here, and a repeat that finds none recorded
        // submits another. The repair says to look first.
        let cut = try makeHarness("controller-session")
        await scriptHealthySite(cut)
        await cut.shell.on("squeue", exit: 0, lines: [])
        await cut.shell.on("serverd.host", exit: 1)
        await cut.shell.on(
            "&& sbatch ", exit: 255, lines: ["Connection to login.test closed by remote host."])
        let lost = try await cut.coordinator.ensure(
            siteReference: "test-cluster", target: .controllerRunning,
            permissions: [.controllerStart])
        try expectFailed(
            lost, cut, step: .controllerStart, code: "controllerStartFailed",
            message: "sbatch did not report a job id (exit 255) — check "
                + "partition/walltime/account for this site. The SSH session to the site "
                + "was lost, most likely: 255 is the exit code ssh gives for a failure of its own. Its output ended: Connection to "
                + "login.test closed by remote host.",
            repair: Self.sessionRepair
                + ". Then look in the site's queue for a controller job that the "
                + "submission queued before it was cut off, and record one that is there "
                + "with `steerlab-cli cluster controller adopt --site test-cluster "
                + "--job-id <job id>`. " + again
                + " A repeat while the session is not alive stops at the authentication "
                + "step.")
    }

    @Test func aForwardThatCouldNotBeOpenedEndsEnsureAsFailed() async throws {
        let again = "Then run `steerlab-cli cluster ensure --site test-cluster --target "
            + "connected --allow-push --allow-bootstrap --allow-controller-start` again, "
            + "with any other option this invocation was given, which opens the forward "
            + "again."

        let harness = try makeHarness("tunnel-failed", storedToken: Self.secretToken)
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        harness.tunnel.cannotOpen = ClusterTunnelOpenOutcome(
            observation: .conflicted(localPort: 8712, reason: "bind: Address already in use"),
            message: "could not install the SSH forward: bind: Address already in use",
            commandExitCode: 1)
        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        try expectFailed(
            result, harness, step: .tunnelOpen, code: "tunnelOpenFailed",
            message: "could not install the SSH forward: bind: Address already in use",
            repair: "Find the cause first: the message says what kept the forward from "
                + "opening. Correct it on this Mac, where the forward listens. " + again
                + " A repeat before the cause is corrected fails the same way.")
        #expect(harness.tunnel.openCount == 1)
        // Nothing was registered behind a forward that is not there.
        #expect(try harness.repository.site(id: "test-cluster")?.lastEndpoint == nil)

        // The master the forward is asked of is gone: ssh's own exit code.
        let cut = try makeHarness("tunnel-session", storedToken: Self.secretToken)
        await scriptHealthySite(cut)
        try seedControllerJob(cut)
        cut.tunnel.cannotOpen = ClusterTunnelOpenOutcome(
            observation: .conflicted(localPort: 8712, reason: "Control socket connect"),
            message: "could not install the SSH forward: Control socket connect. The SSH "
                + "session to the site was lost, most likely: 255 is the exit code ssh gives for a failure of its own.",
            commandExitCode: 255)
        let lost = try await cut.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        try expectFailed(
            lost, cut, step: .tunnelOpen, code: "tunnelOpenFailed",
            message: "could not install the SSH forward: Control socket connect. The SSH "
                + "session to the site was lost, most likely: 255 is the exit code ssh gives for a failure of its own.",
            repair: Self.sessionRepair + ". " + again
                + " A repeat while the session is not alive stops at the authentication "
                + "step.")
    }

    /// The port is held by a forward the Mac app records as its own.
    ///
    /// Where that forward points at this site's server, the server is most
    /// likely still starting: a wait, with nothing said about closing
    /// anything. Where it points somewhere else, the step has failed, and
    /// the repair is the act in the app that closes the forward, then the
    /// command to repeat. Both used to be one failure that said "close
    /// whatever holds the port".
    @Test func aPortTheMacAppsForwardHoldsIsAWaitOrAFailureByWhereItPoints() async throws {
        let waiting = try makeHarness("tunnel-app-waits", storedToken: Self.secretToken)
        await scriptHealthySite(waiting)
        try seedControllerJob(waiting)
        let awaits = "the forward on 127.0.0.1:8712 is the Mac app's, and it points at "
            + "c4-12:8080, where this site's server is now. The server behind it does "
            + "not answer yet (no answer). A repeat adopts the forward once the server "
            + "answers."
        waiting.tunnel.cannotOpen = ClusterTunnelOpenOutcome(
            observation: .conflicted(localPort: 8712, reason: awaits), message: awaits,
            appForward: .awaitsItsServer)
        let wait = try await waiting.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: [],
            entry: .connect)
        expectNoFailure(wait, state: .degraded, exit: 13, step: .tunnelOpen)
        #expect(wait.message == awaits)
        #expect(wait.retryAfterSeconds == 15)
        #expect(
            wait.nextAction
                == .init(
                    verb: "cluster connect",
                    detail: "Run `steerlab-cli cluster connect --site test-cluster` "
                        + "again, which adopts the Mac app's forward once the server "
                        + "answers through it. Where a repeat keeps answering this, look "
                        + "at \(Self.lookAtAControllerSite)."))
        for text in [wait.message, wait.nextAction?.detail ?? ""] {
            #expect(!text.contains("Disconnect"))
            #expect(!text.contains("close"))
        }
        let waitRecord = try #require(
            waiting.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == wait.operationID })
        #expect(waitRecord.state == .degraded)
        #expect(waitRecord.failureCode == nil)
        #expect(waiting.tunnel.openCount == 1)

        let held = try makeHarness("tunnel-app-elsewhere", storedToken: Self.secretToken)
        await scriptHealthySite(held)
        try seedControllerJob(held)
        let elsewhere = "127.0.0.1:8712 is held by the Mac app's forward, which points at "
            + "c4-11:8080. That is not where this site's server is now (c4-12:8080), and "
            + "nothing answers as a SteerLab server through it (no answer)."
        held.tunnel.cannotOpen = ClusterTunnelOpenOutcome(
            observation: .conflicted(localPort: 8712, reason: elsewhere), message: elsewhere,
            appForward: .pointsElsewhere)
        let failed = try await held.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: [],
            entry: .connect)
        try expectFailed(
            failed, held, step: .tunnelOpen, code: "tunnelOpenFailed", message: elsewhere,
            repair: "In the Mac app, choose Disconnect in the connection menu (the toolbar "
                + "menu that shows the connection's state), which closes the app's "
                + "forward. Where that menu has no Disconnect, an earlier run of the app "
                + "left the forward open: select the SSH site the forward was for, choose "
                + "Connect, which cancels the forward that was left before it opens one, "
                + "and then choose Disconnect. Then run `steerlab-cli cluster connect "
                + "--site test-cluster` again, with any other option this invocation was "
                + "given, which opens the forward again. A repeat before the cause is "
                + "corrected fails the same way.")
        #expect(try held.repository.site(id: "test-cluster")?.lastEndpoint == nil)
    }

    /// The registration step has two failures: a token that was read and
    /// that this Mac did not keep, and a server that answered and refused a
    /// token that is stored. Neither is a token that is not there yet.
    @Test func aTokenThatWasNotStoredOrWasRejectedEndsEnsureAsFailed() async throws {
        let repairAndRepeat =
            "Find the cause first: the message says what failed, and `steerlab-cli "
            + "cluster status --site test-cluster` shows the `tunnel`, `serverHTTP`, and "
            + "`bearerToken` layers. Correct it on this Mac or on the site. Then run "
            + "`steerlab-cli cluster ensure --site test-cluster --target connected "
            + "--allow-push --allow-bootstrap --allow-controller-start` again, with any "
            + "other option this invocation was given, which reads the token from the "
            + "site again and verifies the endpoint with it. A repeat before the cause "
            + "is corrected fails the same way."

        let locked = try makeHarness("token-not-stored", tunnel: .up(localPort: 8712))
        await scriptHealthySite(locked)
        try seedControllerJob(locked)
        locked.secrets.refusesToStore = "the keychain is locked"
        let unsaved = try await locked.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        try expectFailed(
            unsaved, locked, step: .registerConnection, code: "registerConnectionFailed",
            message: "the token could not be saved to the Keychain (the keychain is locked)",
            repair: repairAndRepeat)
        #expect(!unsaved.tokenAvailable)
        #expect(try locked.repository.site(id: "test-cluster")?.lastEndpoint == nil)

        let refusing = try makeHarness(
            "token-rejected", tunnel: .up(localPort: 8712),
            endpoint: FakeEndpointProbe(rejectsEveryToken: true))
        await scriptHealthySite(refusing)
        try seedControllerJob(refusing)
        let rejected = try await refusing.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        try expectFailed(
            rejected, refusing, step: .registerConnection, code: "registerConnectionFailed",
            message: "the endpoint rejected the stored bearer token",
            repair: repairAndRepeat)
        // The token was read from the site in this step, and is the one that
        // was shown to the server.
        #expect(refusing.secrets.token(forKey: "login.test:8080") == Self.secretToken)
        #expect(try refusing.repository.site(id: "test-cluster")?.lastEndpoint == nil)
        // No byte of it is in the answer or in the record.
        for text in [rejected.message, rejected.failure?.repairAction ?? ""]
            + Self.allFileContents(under: refusing.root)
        {
            #expect(!text.contains(Self.secretToken))
        }
    }

    /// The registration's write. It was behind `try?`: a write that threw
    /// was reported as "registered", the invocation ended `ready`, and the
    /// next one found no registration. It is a failure of the step, with
    /// the error's own words, and the endpoint is not called registered.
    @Test func aRegistrationThatCouldNotBeSavedIsAFailureAndIsNotCalledRegistered()
        async throws
    {
        let harness = try makeHarness(
            "registration-unsaved", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        // The per-machine file the registration is written to cannot be
        // written: a folder that is not empty stands where the file goes.
        let runtime = harness.repository.runtime.fileURL
        try? FileManager.default.removeItem(at: runtime)
        try FileManager.default.createDirectory(
            at: runtime.appending(component: "in the way"), withIntermediateDirectories: true)

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        #expect(result.state == .failed)
        #expect(result.exitCode == 70)
        #expect(result.step == .registerConnection)
        #expect(result.nextAction == nil)
        let failure = try #require(result.failure)
        #expect(failure.code == "registerConnectionFailed")
        #expect(
            result.message.hasPrefix(
                "the registration of http://127.0.0.1:8712 could not be saved: the cluster "
                    + "operation store is not writable: "))
        #expect(result.message.contains("site-runtime.json"))
        #expect(failure.reason == result.message)
        // The file is named by its last component, and never by its path:
        // not in the message, the reason, the repair, or the step's note.
        let folder = runtime.deletingLastPathComponent()
        for path in [
            runtime.path, folder.path, folder.resolvingSymlinksInPath().path,
            harness.root.path, harness.root.resolvingSymlinksInPath().path,
            FileManager.default.homeDirectoryForCurrentUser.path,
        ] {
            #expect(!result.message.contains(path), "\(result.message)")
            #expect(!failure.repairAction.contains(path))
        }
        #expect(
            result.message.hasPrefix(
                "the registration of http://127.0.0.1:8712 could not be saved: the cluster "
                    + "operation store is not writable: site-runtime.json: "))
        // The error's own repair, then the command to repeat.
        #expect(
            failure.repairAction.hasPrefix(
                "Check permissions on the SteerLab home's Sites/cluster-sites directory"))
        #expect(
            failure.repairAction.hasSuffix(
                "Then run `steerlab-cli cluster ensure --site test-cluster --target "
                    + "connected --allow-push --allow-bootstrap --allow-controller-start` "
                    + "again, with any other option this invocation was given, which reads "
                    + "the token from the site again and verifies the endpoint with it. A "
                    + "repeat before the cause is corrected fails the same way."))
        // Nothing says "registered", in the answer or in the record.
        #expect(try harness.repository.site(id: "test-cluster")?.lastEndpoint == nil)
        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == result.operationID })
        #expect(record.state == .failed)
        #expect(record.failureCode == "registerConnectionFailed")
        let noted = try #require(record.steps.first { $0.step == .registerConnection })
        #expect(noted.status == .failed)
        #expect(!noted.message.contains("registered http"))
        #expect(noted.message == result.message)
        #expect(!noted.message.contains(harness.root.path))

        // The cause removed, the next invocation registers the endpoint.
        try FileManager.default.removeItem(at: runtime)
        let second = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        #expect(second.state == .ready)
        #expect(
            try harness.repository.site(id: "test-cluster")?.lastEndpoint
                == "http://127.0.0.1:8712")
    }

    /// The same failure where the error names the folder and not the file:
    /// the folder the per-machine file goes in cannot be made, because a
    /// file stands where it goes. The folder is named by its last component
    /// too. The folders are in the list the registration gives for that.
    @Test func aRegistrationWhoseFolderCannotBeMadeNamesTheFolderAndNotItsPath() async throws {
        let harness = try makeHarness(
            "registration-no-folder", storedToken: Self.secretToken,
            tunnel: .up(localPort: 8712), runtimeFolder: "this Mac")
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        let folder = harness.repository.runtime.fileURL.deletingLastPathComponent()
        #expect(folder.lastPathComponent == "this Mac")
        try? FileManager.default.removeItem(at: folder)
        #expect(
            FileManager.default.createFile(
                atPath: folder.path, contents: Data("in the way".utf8)))

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        #expect(result.state == .failed)
        #expect(result.step == .registerConnection)
        #expect(result.failure?.code == "registerConnectionFailed")
        #expect(
            result.message.hasPrefix(
                "the registration of http://127.0.0.1:8712 could not be saved: the cluster "
                    + "operation store is not writable: this Mac: "),
            "\(result.message)")
        for path in [
            folder.path, harness.root.path, harness.root.resolvingSymlinksInPath().path,
            "/private" + harness.root.path,
        ] {
            #expect(!result.message.contains(path), "\(result.message)")
            #expect(result.failure?.repairAction.contains(path) == false)
        }
        #expect(try harness.repository.site(id: "test-cluster")?.lastEndpoint == nil)
    }

    /// The paths an error names are replaced by last components, the longest
    /// first, as written and as the system resolves them, and the home
    /// folder is written `~` wherever else it stands.
    @Test func aPathInAnErrorIsNamedByItsLastComponent() {
        let file = URL(filePath: "/var/tmp/steerlab home/site-runtime.json")
        let folder = file.deletingLastPathComponent()
        let named = ClusterLifecycleCoordinator.namingByLastComponent(
            "not writable: \(file.path): no room. The folder \(folder.path) is full, and "
                + "so is \(file.resolvingSymlinksInPath().path).",
            files: [folder, file])
        #expect(
            named
                == "not writable: site-runtime.json: no room. The folder steerlab home is "
                + "full, and so is site-runtime.json.")
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        #expect(
            ClusterLifecycleCoordinator.namingByLastComponent(
                "see \(home)/notes.txt", files: [file]) == "see ~/notes.txt")
        #expect(
            ClusterLifecycleCoordinator.namingByLastComponent("nothing to name", files: [])
                == "nothing to name")
    }

    /// A path under each folder that macOS links into `/private` (`/var`,
    /// `/tmp`, and `/etc`) is found in its other spelling too, whichever of
    /// the two the list holds. Only `/var` was tested.
    @Test func aPathUnderALinkedFolderIsNamedInEitherSpelling() {
        for root in ["/var", "/tmp", "/etc"] {
            let short = "\(root)/steerlab-naming-test/site-runtime.json"
            for (listed, said) in [(short, "/private" + short), ("/private" + short, short)] {
                #expect(
                    ClusterLifecycleCoordinator.namingByLastComponent(
                        "not writable: \(said): no room", files: [URL(filePath: listed)])
                        == "not writable: site-runtime.json: no room",
                    "\(listed), said as \(said)")
            }
        }
    }

    /// The same for a real file, whose path the system spells two ways: as
    /// it is written (on this Mac a temporary folder is under `/var`) and as
    /// the system resolves it (under `/private/var`). An error may give
    /// either, and the list may hold either. The file is named by its last
    /// component in every pairing, and so is its folder.
    @Test func aPathIsNamedByItsLastComponentHoweverTheSystemSpellsIt() throws {
        let folder = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-naming-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appending(component: "site-runtime.json")
        try Data("{}".utf8).write(to: file)

        func spellings(_ url: URL) throws -> [String] {
            let resolved = try #require(
                try url.resourceValues(forKeys: [.canonicalPathKey]).canonicalPath)
            return url.path == resolved ? [url.path] : [url.path, resolved]
        }
        let files = try spellings(file)
        let folders = try spellings(folder)
        // Where the two spellings are one, the test would show nothing.
        #expect(files.count == 2, "this system spells \(file.path) one way")

        for inTheText in files {
            for inTheList in files {
                #expect(
                    ClusterLifecycleCoordinator.namingByLastComponent(
                        "could not write \(inTheText): no room",
                        files: [URL(filePath: inTheList)])
                        == "could not write site-runtime.json: no room",
                    "text \(inTheText), list \(inTheList)")
            }
        }
        // A file the list names through a link to its folder, and an error
        // names in its folder: the path is looked for as the system
        // resolves it, and not only as it is written.
        let link = folder.deletingLastPathComponent()
            .appending(component: "steerlab-naming-link-\(UUID().uuidString)")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: folder)
        defer { try? FileManager.default.removeItem(at: link) }
        for inTheText in files {
            #expect(
                ClusterLifecycleCoordinator.namingByLastComponent(
                    "could not write \(inTheText): no room",
                    files: [link.appending(component: "site-runtime.json")])
                    == "could not write site-runtime.json: no room",
                "text \(inTheText), list through \(link.lastPathComponent)")
        }
        // The folder, which an error names where the file's own name is
        // not in it (a write that goes through a file beside it).
        for inTheText in folders {
            for inTheList in folders {
                #expect(
                    ClusterLifecycleCoordinator.namingByLastComponent(
                        "the folder \(inTheText) is full, and so is \(inTheText)/a.tmp",
                        files: [URL(filePath: inTheList)])
                        == "the folder \(folder.lastPathComponent) is full, and so is "
                        + "\(folder.lastPathComponent)/a.tmp",
                    "text \(inTheText), list \(inTheList)")
            }
        }
    }

    /// A registration for which nothing was written is not a success. The
    /// write answers "nothing" where the site's own file is gone, which here
    /// happens while the step runs: the file is removed as the token is
    /// read. The answer is the failure, and nothing says "registered".
    @Test func aRegistrationForWhichNothingWasWrittenIsNotASuccess() async throws {
        let harness = try makeHarness("registration-nothing-written", tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        let siteFile = harness.repository.fileURL(forSite: "test-cluster")
        #expect(FileManager.default.fileExists(atPath: siteFile.path))
        await harness.shell.on(".steerlab-token") { _ in
            try? FileManager.default.removeItem(at: siteFile)
            return ClusterShellResult(exitCode: 0, lines: [Self.secretToken])
        }

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: [],
            entry: .connect)
        #expect(result.state == .failed)
        #expect(result.exitCode == 70)
        #expect(result.step == .registerConnection)
        #expect(result.failure?.code == "registerConnectionFailed")
        #expect(
            result.message.hasPrefix(
                "the registration of http://127.0.0.1:8712 could not be saved: "))
        #expect(!result.message.contains("registered"))
        #expect(!result.message.contains(harness.root.path))
        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == result.operationID })
        #expect(record.state == .failed)
        let noted = try #require(record.steps.first { $0.step == .registerConnection })
        #expect(noted.status == .failed)
        #expect(!noted.message.contains("registered http"))
    }

    // MARK: A wait and a boundary are not failures, and answer as they did

    /// Every way `ensure` stops that is not a failure: the state, the exit
    /// code, and the step it had, with no error. (A bootstrap job that is
    /// still pending is the same, and is driven through the command line,
    /// where the poll is short.)
    @Test func aWaitAndABoundaryAreNotFailures() async throws {
        // Authentication needed.
        let cold = try makeHarness("wait-auth")
        let human = try await cold.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        expectNoFailure(human, state: .needsHumanAuthentication, exit: 10, step: .authenticate)
        #expect(human.nextAction?.requiresHuman == true)

        // A permission flag missing.
        let unpermitted = try makeHarness("wait-permission")
        await scriptSiteWithNoPayload(unpermitted)
        let approval = try await unpermitted.coordinator.ensure(
            siteReference: "test-cluster", target: .codeDeployed, permissions: [])
        expectNoFailure(approval, state: .needsApproval, exit: 11, step: .pushCode)
        #expect(approval.nextAction?.missingPermissionFlags == ["--allow-push"])

        // A controller job that is queued.
        let queued = try makeHarness("wait-queued")
        await scriptHealthySite(queued, controllerState: "PENDING|Resources")
        await queued.shell.on("serverd.host", exit: 1)
        try seedControllerJob(queued)
        let pending = try await queued.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        expectNoFailure(pending, state: .pending, exit: 12, step: .controllerWait)
        #expect(pending.retryAfterSeconds == 30)
        #expect(pending.nextAction?.verb == "cluster ensure")

        // A controller job that is running and has not said where.
        let starting = try makeHarness("wait-starting")
        await scriptHealthySite(starting)
        await starting.shell.on("serverd.host", exit: 1)
        try seedControllerJob(starting)
        let unpublished = try await starting.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        expectNoFailure(unpublished, state: .pending, exit: 12, step: .controllerWait)
        #expect(starting.tunnel.openCount == 0)

        // A scheduler that could not be read: no second controller.
        let unreadable = try makeHarness("wait-degraded")
        await scriptHealthySite(unreadable)
        await unreadable.shell.on("squeue", exit: 255, lines: ["ssh: connect: timed out"])
        try seedControllerJob(unreadable)
        let degraded = try await unreadable.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        expectNoFailure(degraded, state: .degraded, exit: 13, step: .controllerWait)
        #expect(degraded.retryAfterSeconds == 15)
        #expect(await unreadable.shell.callCount(containing: "&& sbatch ") == 0)

        // A token that cannot be read from the site yet.
        let tokenless = try makeHarness("wait-token", tunnel: .up(localPort: 8712))
        await scriptHealthySite(tokenless)
        await tokenless.shell.on(".steerlab-token", exit: 1, lines: ["cat: No such file"])
        try seedControllerJob(tokenless)
        let unread = try await tokenless.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        expectNoFailure(unread, state: .planned, exit: 0, step: .registerConnection)
        #expect(unread.nextAction?.verb == "cluster ensure")
        #expect(unread.message.contains("no bearer token has been accepted for this site"))
        let unreadRecord = try #require(
            tokenless.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == unread.operationID })
        #expect(unreadRecord.failureCode == nil)
        #expect(
            unreadRecord.steps.first { $0.step == .registerConnection }?.message
                == "could not read ~/.steerlab-token — complete authentication, then retry")
    }

    // MARK: A step that reported success and is asked for again

    /// A step ran, said that it succeeded, and the plan made after it asks
    /// for the same step again: rsync exited 0 and the site still shows no
    /// payload. The step is not run twice in one invocation. It used to
    /// answer as the plan does, `planned`, exit 0, with nothing to say that
    /// the step had run. It is a wait with an interval, and the answer
    /// names the step, its layer, and what the layer reads now.
    @Test func aStepThatReportedSuccessAndIsAskedForAgainIsAWait() async throws {
        let unmoved = try makeHarness("again-push")
        _ = try installVerifiablePayload(unmoved)
        await scriptSiteWithNoPayload(unmoved)
        await unmoved.shell.on("/usr/bin/rsync", exit: 0)
        await unmoved.shell.on("BUILD_COMMIT", exit: 0)
        let stillAbsent = try await unmoved.coordinator.ensure(
            siteReference: "test-cluster", target: .codeDeployed, permissions: [.push])
        expectNoFailure(stillAbsent, state: .degraded, exit: 13, step: .pushCode)
        #expect(stillAbsent.retryAfterSeconds == 15)
        #expect(
            stillAbsent.message
                == "the pushCode step ran in this invocation and reported success, and "
                + "the plan made after it asks for the same step again: no server "
                + "payload is deployed at this site [payload: absent]")
        #expect(
            stillAbsent.nextAction
                == .init(
                    verb: "cluster ensure",
                    detail: "Run `steerlab-cli cluster ensure --site test-cluster --target "
                        + "code-deployed --allow-push` again. A repeat runs the pushCode "
                        + "step again, which pushes the server payload again. Where a "
                        + "repeat keeps answering this, the step reports a success that "
                        + "the `payload` layer does not show: read the layer with "
                        + "`steerlab-cli cluster status --site test-cluster`."))
        #expect(stillAbsent.changed)
        // The step ran once.
        #expect(await unmoved.shell.callCount(containing: "/usr/bin/rsync") == 1)
        let record = try #require(
            unmoved.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == stillAbsent.operationID })
        #expect(record.state == .degraded)
        #expect(record.failureCode == nil)
        #expect(record.repairAction == nil)
        // The step's own note is the success it reported.
        #expect(record.steps.first { $0.step == .pushCode }?.status == .succeeded)
    }

    /// The forward was opened, and the server does not answer behind it yet:
    /// the plan asks for the forward again. This is the usual way a server
    /// that is still starting is met where a token is already stored.
    @Test func aForwardThatOpenedOntoAServerThatDoesNotAnswerYetIsAWait() async throws {
        let harness = try makeHarness(
            "again-tunnel", storedToken: Self.secretToken,
            endpoint: FakeEndpointProbe(reachableWithToken: false))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: [],
            entry: .connect)
        expectNoFailure(result, state: .degraded, exit: 13, step: .tunnelOpen)
        #expect(result.retryAfterSeconds == 15)
        // The local port is the one the forward was given.
        let port = try #require(result.observed.tunnel.localPort)
        // The forward is up. The layer that says why the plan asks again is
        // `serverHTTP`, with its reason, and not `tunnel`, which reads `up`.
        #expect(
            result.message
                == "the tunnelOpen step ran in this invocation and reported success, and "
                + "the plan made after it asks for the same step again: the forward on "
                + "127.0.0.1:\(port) is up but the server does not answer behind it — "
                + "repair the forward [serverHTTP: unreachable (no answer)]")
        #expect(result.nextAction?.verb == "cluster connect")
        #expect(
            result.nextAction?.detail
                == "Run `steerlab-cli cluster connect --site test-cluster` again. A repeat "
                + "runs the tunnelOpen step again, which opens the forward again. The "
                + "forward is up, and the server behind it does not answer yet. Where a "
                + "repeat keeps answering this, look at \(Self.lookAtAControllerSite).")
        let detail = result.nextAction?.detail ?? ""
        #expect(!detail.contains("`tunnel` layer"))
        #expect(harness.tunnel.openCount == 1)
    }

    // MARK: An SSH site with a token stored, behind whose forward something else answers
    //
    // The observation used to turn every answer that is neither the identity
    // nor a refusal into `unreachable`, and to drop what answered. The plan
    // then asked for the forward, the forward step cancelled the forward and
    // installed it again, the plan asked again, and the answer was `planned`,
    // exit 0, on every repeat. The observation now keeps what answered. The
    // forward step still settles whose listener it is, and where the forward
    // is not at fault the registration step gives its own failure.

    private static let somethingElseAnswered = HTTPClusterEndpointProbe.result(
        forFailure: ClusterClient.ClientError.badResponse(404, #"{"detail":"Not Found"}"#))

    /// With the test double for the forward: the answer, under `ensure` and
    /// under `connect`, three times over.
    @Test func anSSHSiteWithATokenStoredWhoseServerAnswersAsSomethingElseFails()
        async throws
    {
        for entry in [ClusterLifecycleCoordinator.Entry.ensure, .connect] {
            let harness = try makeHarness(
                "mismatch-\(entry.verb)", storedToken: Self.secretToken,
                tunnel: .up(localPort: 8712),
                endpoint: FakeEndpointProbe(always: Self.somethingElseAnswered))
            await scriptHealthySite(harness)
            try seedControllerJob(harness)
            let typed = entry == .ensure
                ? "steerlab-cli cluster ensure --site test-cluster --target connected"
                : "steerlab-cli cluster connect --site test-cluster"

            for _ in 0..<3 {
                let result = try await harness.coordinator.ensure(
                    siteReference: "test-cluster", target: .connected, permissions: [],
                    entry: entry)
                // The registration's own failure, at the registration: the
                // same code and the same repair as on a site reached
                // directly, with what answered.
                try expectFailed(
                    result, harness, step: .registerConnection,
                    code: "registerConnectionFailed",
                    message: "the endpoint did not prove its identity (HTTP 404: Not "
                        + "Found) — an open port is not a connection",
                    repair: "Find out what answers at http://127.0.0.1:8712: look at "
                        + "\(Self.lookAtAControllerSite). Then run `\(typed)` again, with "
                        + "any other option this invocation was given, which reads the "
                        + "token from the site again and verifies the endpoint with it. A "
                        + "repeat before the cause is corrected fails the same way.")
                #expect(result.retryAfterSeconds == nil)
                // What answered is in the observation too.
                #expect(
                    result.observed.serverHTTP
                        == .identityMismatch(reason: "HTTP 404: Not Found"))
                #expect(try harness.repository.site(id: "test-cluster")?.lastEndpoint == nil)
            }
            // The token was not read from the site again: one is stored.
            #expect(await harness.shell.callCount(containing: ".steerlab-token") == 0)
        }
    }

    /// With the real tunnel controller, over a runner that records every
    /// command: this command line's own forward is up, and three repeats do
    /// not open it three times. Nothing is cancelled and nothing is
    /// installed, where every repeat used to cancel the forward and install
    /// it again.
    @Test func threeRepeatsDoNotOpenTheForwardThreeTimes() async throws {
        let profile = slurmProfile()
        let port = try #require(profile.preferredLocalPort)
        for entry in [ClusterLifecycleCoordinator.Entry.ensure, .connect] {
            let runner = RecordingTunnelRunner(busy: [port])
            let forwards = MemoryForwards()
            forwards.records["ssh://login.test:8080"] = ClusterTunnel.ForwardRecord(
                host: "login.test", proxyJump: nil, localPort: port, targetHost: "c4-12",
                remotePort: 8080)
            let probe = FakeEndpointProbe(always: Self.somethingElseAnswered)
            let harness = try makeHarness(
                "mismatch-real-\(entry.verb)", storedToken: Self.secretToken,
                endpoint: probe,
                tunnelController: SSHClusterTunnelController(
                    runner: runner, endpoint: probe, forwards: forwards,
                    appForwards: NoAppForwards()))
            await scriptHealthySite(harness)
            try seedControllerJob(harness)

            for _ in 0..<3 {
                let result = try await harness.coordinator.ensure(
                    siteReference: "test-cluster", target: .connected, permissions: [],
                    entry: entry)
                #expect(result.state == .failed)
                #expect(result.step == .registerConnection)
                #expect(result.failure?.code == "registerConnectionFailed")
                #expect(
                    result.message
                        == "the endpoint did not prove its identity (HTTP 404: Not Found) "
                        + "— an open port is not a connection")
            }
            let calls = await runner.calls
            #expect(calls.filter { $0.contains("forward") }.isEmpty, "\(calls)")
            #expect(calls.filter { $0.contains("cancel") }.isEmpty, "\(calls)")
            // The forward is still this command line's own, where it was.
            #expect(forwards.records["ssh://login.test:8080"]?.localPort == port)
        }
    }

    // MARK: An endpoint already sorted as not this site's server gets no token
    //
    // The registration used to begin with the token: on an SSH site with none
    // stored it read the site's token, stored it, and showed it to the
    // endpoint, and only then said that the endpoint is not this site's
    // server. Where the token could not be read it gave no failure at all.
    // The observation has already asked the endpoint, so the step fails at
    // once with what the observation kept.

    /// The repair of the registration's failure on the controller site, for
    /// `connect`.
    private static let findOutWhatAnswersBehindTheForward =
        "Find out what answers at http://127.0.0.1:8712: look at "
        + "\(lookAtAControllerSite). Then run `steerlab-cli cluster connect --site "
        + "test-cluster` again, with any other option this invocation was given, which "
        + "reads the token from the site again and verifies the endpoint with it. A "
        + "repeat before the cause is corrected fails the same way."

    /// An SSH site with no token stored, whose token the site would give if
    /// asked. Nothing is read from the site, nothing is stored, and nothing
    /// is shown to the endpoint. The endpoint is asked where the site is
    /// observed, which is before the first step and after each step that
    /// reported success (the validation, in the first invocation only, and
    /// the forward step). The registration does not ask it again.
    @Test func anEndpointThatIsNotThisSitesServerIsNeverShownTheSitesToken() async throws {
        let log = ProbeLog()
        let harness = try makeHarness(
            "mismatch-no-token", tunnel: .up(localPort: 8712),
            endpoint: FakeEndpointProbe(always: Self.somethingElseAnswered, log: log))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        #expect(harness.secrets.storedKeys.isEmpty)

        for asked in [3, 5, 7] {
            let result = try await harness.coordinator.ensure(
                siteReference: "test-cluster", target: .connected, permissions: [],
                entry: .connect)
            try expectFailed(
                result, harness, step: .registerConnection,
                code: "registerConnectionFailed",
                message: "the endpoint did not prove its identity (HTTP 404: Not Found) — "
                    + "an open port is not a connection",
                repair: Self.findOutWhatAnswersBehindTheForward)
            #expect(await harness.shell.callCount(containing: ".steerlab-token") == 0)
            #expect(harness.secrets.storedKeys.isEmpty)
            #expect(log.tokens.count == asked)
            #expect(log.tokens.allSatisfy { $0 == nil })
            // The validation ran in the first invocation, and not again.
            #expect(await harness.shell.callCount(containing: "profile validate") == 1)
            #expect(!result.tokenAvailable)
            #expect(try harness.repository.site(id: "test-cluster")?.lastEndpoint == nil)
        }
    }

    /// The same site, where the token file on the site cannot be read. The
    /// answer is the same failure, three times over. It used to be `planned`,
    /// exit 0, with the forward's reason, and the next action `cluster
    /// connect`.
    @Test func anEndpointThatIsNotThisSitesServerFailsWhereTheTokenCannotBeRead()
        async throws
    {
        let harness = try makeHarness(
            "mismatch-unreadable-token", tunnel: .up(localPort: 8712),
            endpoint: FakeEndpointProbe(always: Self.somethingElseAnswered))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        await harness.shell.on(".steerlab-token", exit: 1)

        for _ in 0..<3 {
            let result = try await harness.coordinator.ensure(
                siteReference: "test-cluster", target: .connected, permissions: [],
                entry: .connect)
            try expectFailed(
                result, harness, step: .registerConnection,
                code: "registerConnectionFailed",
                message: "the endpoint did not prove its identity (HTTP 404: Not Found) — "
                    + "an open port is not a connection",
                repair: Self.findOutWhatAnswersBehindTheForward)
        }
        #expect(await harness.shell.callCount(containing: ".steerlab-token") == 0)
        #expect(harness.tunnel.openCount == 3)
    }

    /// A site reached directly: the observation asks the endpoint once, and
    /// the registration gives the failure from that answer and does not ask
    /// again.
    @Test func aDirectEndpointThatIsNotThisSitesServerIsAskedOnce() async throws {
        let log = ProbeLog()
        let harness = try makeHarness(
            "mismatch-direct-once", profile: Self.directProfile,
            endpoint: FakeEndpointProbe(always: Self.somethingElseAnswered, log: log))

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: [],
            entry: .connect)
        try expectFailed(
            result, harness, step: .registerConnection,
            code: "registerConnectionFailed",
            message: "the endpoint did not prove its identity (HTTP 404: Not Found) — an "
                + "open port is not a connection",
            repair: "Find out what answers at http://127.0.0.1:8080: look at "
                + "\(Self.lookAtADirectSite). Then run `steerlab-cli cluster connect "
                + "--site test-cluster` again, with any other option this invocation was "
                + "given, which verifies the endpoint again. A repeat before the cause is "
                + "corrected fails the same way.")
        #expect(log.tokens.count == 1)
    }

    /// The hand-over runs the registration once in an invocation. Here the
    /// registration ran first and saved the endpoint, the forward then went
    /// away and was opened again, and something else now answers behind it.
    /// The registration is not run a second time: the forward step's own
    /// answer stands, and the next invocation gives the failure.
    @Test func theHandOverDoesNotRunARegistrationThatAlreadyRan() async throws {
        let log = ProbeLog()
        let harness = try makeHarness(
            "handover-once", storedToken: Self.secretToken, tunnel: .up(localPort: 8712),
            endpoint: FakeEndpointProbe(log: log))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        let tunnel = harness.tunnel
        let repository = harness.repository
        // The forward is up until the registration has saved the endpoint,
        // and is gone when the site is read after that. The forward step then
        // opens it again.
        tunnel.goesAway = {
            tunnel.openCount == 0
                && (try? repository.site(id: "test-cluster"))??.lastEndpoint != nil
        }
        // This site's server answers until the forward has been opened again,
        // and something else answers from then on.
        log.answer = { tunnel.openCount == 0 ? nil : Self.somethingElseAnswered }

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: [],
            entry: .connect)
        expectNoFailure(result, state: .degraded, exit: 13, step: .tunnelOpen)
        #expect(
            result.message
                == "the tunnelOpen step ran in this invocation and reported success, and "
                + "the plan made after it asks for the same step again: the forward on "
                + "127.0.0.1:8712 is up, and what answers behind it is not this site's "
                + "server (HTTP 404: Not Found): the forward is checked first [tunnel: up "
                + "(127.0.0.1:8712)]")
        // The registration ran once, and what it saved is still saved.
        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == result.operationID })
        #expect(record.steps.first { $0.step == .registerConnection }?.status == .succeeded)
        #expect(
            try harness.repository.site(id: "test-cluster")?.lastEndpoint
                == "http://127.0.0.1:8712")
        #expect(harness.tunnel.openCount == 1)

        // The next invocation: the forward step, and then the registration
        // by the hand-over, which gives the failure.
        let next = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: [],
            entry: .connect)
        #expect(next.state == .failed)
        #expect(next.step == .registerConnection)
        #expect(next.failure?.code == "registerConnectionFailed")
        #expect(harness.tunnel.openCount == 2)
    }

    /// Only that sequence. A step that ran earlier in the invocation, with
    /// another step since, and is asked for again answers as the plan does:
    /// the push went through, the validation ran, and the site then shows
    /// no payload.
    @Test func aStepAskedForAgainAfterAnotherStepAnswersAsThePlanDoes() async throws {
        let harness = try makeHarness("again-later")
        let deployed = try installVerifiablePayload(harness)
        await scriptHealthySite(harness)
        await harness.shell.on("BUILD_COMMIT", exit: 0)
        // The site shows the payload after the push, until the validation
        // has run.
        await harness.shell.on(ClusterProvisioner.deploymentManifestFileName) { earlier in
            let pushed = earlier.contains { $0.contains("/usr/bin/rsync") }
            let validated = earlier.contains { $0.contains("profile validate") }
            return pushed && !validated
                ? ClusterShellResult(exitCode: 0, lines: [deployed])
                : ClusterShellResult(exitCode: 1)
        }
        // Registered last: the rsync command names the manifest too.
        await harness.shell.on("/usr/bin/rsync", exit: 0)

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .validated, permissions: [.push])
        expectNoFailure(result, state: .planned, exit: 0, step: .pushCode)
        #expect(result.retryAfterSeconds == nil)
        #expect(result.nextAction?.verb == "cluster ensure")
        #expect(!result.message.contains("reported success"))
        // Both steps ran, once each.
        #expect(await harness.shell.callCount(containing: "/usr/bin/rsync") == 1)
        #expect(await harness.shell.callCount(containing: "profile validate") == 1)
    }

    /// A controller that was just submitted moves on to a different step,
    /// the wait for the job, and is untouched.
    @Test func aControllerThatWasJustSubmittedIsStillAWaitForTheJob() async throws {
        let harness = try makeHarness("again-not-controller")
        await scriptHealthySite(harness, controllerState: "PENDING|Resources")
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        expectNoFailure(result, state: .pending, exit: 12, step: .controllerWait)
        #expect(result.retryAfterSeconds == 30)
        #expect(!result.message.contains("reported success"))
    }

    // MARK: The two steps whose every run spends a job
    //
    // The same sequence, where the step is the bootstrap apply or the
    // controller submission. A wait with an interval would tell an
    // unattended caller to repeat, and every repeat would spend another
    // scheduler job (or run a whole bootstrap again) for as long as the
    // layer stays as it is. So it is a failure, under the step's own code,
    // with no interval, and its repair begins with a look at the layer.

    /// What the answer of such a step has. The step's own note in the record
    /// is the success it reported: the failure is the invocation's.
    private func expectFailedAfterAReportedSuccess(
        _ result: ClusterLifecycleResult, _ harness: Harness,
        step: ClusterLifecycleStep, code: String, message: String, repair: String,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        #expect(result.state == .failed, sourceLocation: sourceLocation)
        #expect(result.exitCode == 70, sourceLocation: sourceLocation)
        #expect(result.step == step, sourceLocation: sourceLocation)
        #expect(result.message == message, sourceLocation: sourceLocation)
        #expect(result.nextAction == nil, sourceLocation: sourceLocation)
        #expect(result.retryAfterSeconds == nil, sourceLocation: sourceLocation)
        let failure = try #require(result.failure, sourceLocation: sourceLocation)
        #expect(failure.code == code, sourceLocation: sourceLocation)
        #expect(failure.reason == message, sourceLocation: sourceLocation)
        #expect(failure.repairAction == repair, sourceLocation: sourceLocation)
        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == result.operationID },
            sourceLocation: sourceLocation)
        #expect(record.state == .failed, sourceLocation: sourceLocation)
        #expect(record.failureCode == code, sourceLocation: sourceLocation)
        #expect(record.repairAction == repair, sourceLocation: sourceLocation)
        let noted = try #require(
            record.steps.first { $0.step == step }, sourceLocation: sourceLocation)
        #expect(noted.status != .failed, sourceLocation: sourceLocation)
    }

    /// A bootstrap job ended with an ok verdict, and the site still has no
    /// environment that sources. The same for a bootstrap that ran on the
    /// SSH host. A repeat would submit another job, or run the bootstrap
    /// again, so the answer is a failure and says to look first.
    @Test func aBootstrapThatReportedSuccessAndIsAskedForAgainIsAFailure() async throws {
        let again = "Then run `steerlab-cli cluster ensure --site test-cluster --target "
            + "bootstrapped --allow-bootstrap` again, with any other option this "
            + "invocation was given, which "
        let readTheLayer = "Read the `bootstrap` layer first, with `steerlab-cli cluster "
            + "status --site test-cluster`. Where it now shows the step's result, a repeat "
            + "goes on from there and does not run the step. Where it does not, find out "
            + "why before a repeat, because a repeat "

        // A scheduler job.
        let harness = try makeHarness("again-bootstrap-job")
        await scriptUnbootstrappedSite(harness)
        await harness.shell.on(
            "submit-bootstrap-job.sh --bootstrap-script", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4242",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                    + #""envFileOutcome":"installed"}"#,
            ])
        await harness.shell.on(
            "--dry-run", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        try expectFailedAfterAReportedSuccess(
            result, harness, step: .bootstrapApply, code: "bootstrapApplyFailed",
            message: "the bootstrapApply step ran in this invocation and reported success "
                + "(bootstrap job 4242), and the plan made after it asks for the same step "
                + "again: the site has no bootstrapped environment — apply the reviewed "
                + "plan [bootstrap: absent]",
            repair: readTheLayer
                + "submits another bootstrap job: look at the log of bootstrap job 4242 on "
                + "the site (`/scratch/me/ws/b.log`), and at its status file "
                + "(`/scratch/me/ws/b.status`). " + again
                + "submits a new bootstrap job where the site still has no bootstrapped "
                + "environment. A repeat before the cause is corrected submits another "
                + "bootstrap job and ends the same way.")
        // One job was submitted, and the step is not run twice.
        #expect(await submitCount(harness) == 1)
        #expect(harness.operationStore.pendingBootstrapJob(forSite: "test-cluster") == nil)

        // On the SSH host: no job, and no log to name.
        let host = try makeHarness("again-bootstrap-host", bootstrapTarget: .sshHost)
        await scriptHealthySite(host)
        await host.shell.on("STEERLAB_PREFIX", exit: 1)
        await host.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        await host.shell.on(
            "bootstrap.sh", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"ok"},"envFile":"/e","prefix":"/p"}"#])
        await host.shell.on(
            "--dry-run", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])
        let onHost = try await host.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        try expectFailedAfterAReportedSuccess(
            onHost, host, step: .bootstrapApply, code: "bootstrapApplyFailed",
            message: "the bootstrapApply step ran in this invocation and reported success, "
                + "and the plan made after it asks for the same step again: the site has "
                + "no bootstrapped environment — apply the reviewed plan [bootstrap: "
                + "absent]",
            repair: readTheLayer
                + "runs the bootstrap again: look at the `environmentFile` layer beside it, "
                + "and at the file itself on the site (`~/steerlab-cluster.env`). " + again
                + "runs the bootstrap again where the site still has no bootstrapped "
                + "environment. A repeat before the cause is corrected runs the bootstrap "
                + "again and ends the same way.")
        let runs = await host.shell.joinedCalls().filter {
            $0.contains("bootstrap.sh") && !$0.contains("--dry-run")
                && !$0.contains("STEERLAB_RENDERED_ENV_EOF")
        }
        #expect(runs.count == 1)

        // A site with no bootstrapped environment has, as a rule, no
        // controller either, and its queue shows none. The words about a
        // queue that may not show a job yet are for a controller job this
        // invocation submitted, and are not said of a bootstrap: the answer
        // is the one above, word for word. (The two cases above run with a
        // controller in the queue, where the words are said of no step, so
        // they did not hold this.)
        let bare = try makeHarness("again-bootstrap-no-controller", bootstrapTarget: .sshHost)
        await scriptHealthySite(bare)
        await bare.shell.on("squeue", exit: 0, lines: [])
        await bare.shell.on("serverd.host", exit: 1)
        await bare.shell.on("STEERLAB_PREFIX", exit: 1)
        await bare.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        await bare.shell.on(
            "bootstrap.sh", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"ok"},"envFile":"/e","prefix":"/p"}"#])
        await bare.shell.on(
            "--dry-run", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])
        let onBare = try await bare.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        #expect(onBare.message == onHost.message)
        #expect(onBare.failure?.repairAction == onHost.failure?.repairAction)
        #expect(onBare.failure?.code == "bootstrapApplyFailed")
        #expect(!onBare.message.contains("may not show"))

        // A job this invocation did not submit, followed to its ok verdict:
        // the failure still says whose result it is.
        let earlier = try makeHarness("again-bootstrap-followed")
        await scriptUnbootstrappedSite(earlier)
        try earlier.operationStore.recordPendingBootstrapJob(
            ClusterPendingBootstrapJob(
                siteID: "test-cluster", jobID: "4242",
                statusFile: "/scratch/me/ws/b.status", planHash: "the-earlier-plan",
                submittedAt: Date(timeIntervalSince1970: 900)))
        await earlier.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                    + #""envFileOutcome":"installed"}"#,
            ])
        let followed = try await earlier.coordinator.ensure(
            siteReference: "test-cluster", target: .bootstrapped, permissions: [.bootstrap])
        #expect(followed.state == .failed)
        #expect(followed.failure?.code == "bootstrapApplyFailed")
        #expect(
            followed.message.hasPrefix(
                "the bootstrapApply step ran in this invocation and reported success "
                    + "(bootstrap job 4242), and the plan made after it asks for the same "
                    + "step again: the site has no bootstrapped environment — apply the "
                    + "reviewed plan [bootstrap: absent]; the bootstrap step followed a job "
                    + "that this invocation did not submit, and this is that job's result: "
                    + "bootstrap ok — job 4242"))
        #expect(await submitCount(earlier) == 0)
    }

    /// A controller job was submitted, and by the time the site is observed
    /// again it has left the queue: the scheduler shows it ended, or no
    /// longer shows it. The plan asks for a submission again. A repeat would
    /// submit another job that leaves the same way, so the answer is a
    /// failure and says to read the job's log first.
    @Test func aControllerThatWasSubmittedAndHasLeftTheQueueIsAFailure() async throws {
        let readFirst = "Read the `controller` layer first, with `steerlab-cli cluster "
            + "status --site test-cluster`. Where it now shows the step's result, a repeat "
            + "goes on from there and does not run the step. Where it does not, find out "
            + "why before a repeat, because a repeat "
        let again = "Then run `steerlab-cli cluster ensure --site test-cluster --target "
            + "connected --allow-push --allow-bootstrap --allow-controller-start` again, "
            + "with any other option this invocation was given, which submits a controller "
            + "job again where none is recorded as running or queued for the site, and the "
            + "last one recorded did not end before serving. "
        // The job ended on its own, or the queue does not show it. A repeat
        // submits nothing to replace it: a person starts the next controller,
        // and the repair says that it is a person's decision.
        let afterThat = " After that, `steerlab-cli cluster ensure --site test-cluster "
            + "--target connected --allow-push --allow-bootstrap "
            + "--allow-controller-start`, with any other option this invocation was "
            + "given, goes on from the job that is then queued or running."
        let repair = "Read the `controller` layer first, with `steerlab-cli cluster "
            + "status --site test-cluster`. Where it now shows the job queued or running, "
            + "a repeat goes on from there and submits nothing. Where it does not, the "
            + "job ended before serving, and a repeat submits no controller job to "
            + "replace it. " + Self.startedByAPerson(job: "5151") + afterThat
        // The queue does not show the job at all. The first thing is another
        // reading, later, and no cause is known for the person to correct.
        let repairOfAJobTheQueueDoesNotShow = "The queue may only be late in showing "
            + "the job. Read the `controller` layer again after a minute, with "
            + "`steerlab-cli cluster status --site test-cluster`. Where it then shows the "
            + "job queued or running, a repeat goes on from there and submits nothing. "
            + "Where it still does not show the job, the job ended before serving, and a "
            + "repeat submits no controller job to replace it. "
            + Self.startedByAPerson(job: "5151", shown: false) + afterThat
        // The scheduler, or a person, ended the job, and the site's accounting
        // did not say how long it ran. A repeat submits another.
        let repairOfAJobThatWasEnded = readFirst + "submits another controller job: "
            + "`steerlab-cli cluster controller logs --site test-cluster` shows what "
            + "controller job 5151 wrote. How long the job ran could not be read from "
            + "the site's accounting, so it is not known whether it was ended at "
            + "startup. " + again + "A repeat before the cause is "
            + "corrected submits another controller job, which leaves the queue as this "
            + "one did."

        // The scheduler still shows the job, as ended.
        let ended = try makeHarness("again-controller-failed")
        await scriptHealthySite(ended, controllerState: "FAILED|NonZeroExitCode")
        await ended.shell.on("serverd.host", exit: 1)
        await ended.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        let failed = try await ended.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        try expectFailedAfterAReportedSuccess(
            failed, ended, step: .controllerStart, code: "controllerStartFailed",
            message: "the controllerStart step ran in this invocation and reported success "
                + "(controller job 5151), and the plan made after it asks for the same "
                + "step again: " + Self.endedBeforeServing("5151", "FAILED"),
            repair: repair)
        // One job was submitted, and nothing was opened behind it.
        #expect(await ended.shell.callCount(containing: "&& sbatch ") == 1)
        #expect(ended.tunnel.openCount == 0)
        #expect(failed.schedulerJobID == "5151")

        // The scheduler shows the job as cancelled: something outside the job
        // ended it. The site's accounting cannot be read, so it is not known
        // how long the job ran, and the job is left as the scheduler gave
        // it. A repeat submits another, and the repair says so.
        let cancelled = try makeHarness("again-controller-cancelled")
        await scriptHealthySite(cancelled, controllerState: "CANCELLED|None")
        await cancelled.shell.on("serverd.host", exit: 1)
        await cancelled.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        await cancelled.shell.on(
            "ElapsedRaw", exit: 1, lines: ["sacct: error: Problem talking to the database"])
        let stopped = try await cancelled.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        try expectFailedAfterAReportedSuccess(
            stopped, cancelled, step: .controllerStart, code: "controllerStartFailed",
            message: "the controllerStart step ran in this invocation and reported success "
                + "(controller job 5151), and the plan made after it asks for the same "
                + "step again: controller job 5151 is CANCELLED — check its log, then "
                + "submit a new one [controller: failed (5151 CANCELLED)]",
            repair: repairOfAJobThatWasEnded)
        #expect(await cancelled.shell.callCount(containing: "&& sbatch ") == 1)
        #expect(await cancelled.shell.callCount(containing: "ElapsedRaw") > 0)

        // The accounting shows that the cancelled job ran for three seconds:
        // it was ended at startup. A repeat submits nothing to replace it,
        // and the repair is the one for a job that ended before serving.
        let atStartup = try makeHarness("again-controller-cancelled-at-startup")
        await scriptHealthySite(atStartup, controllerState: "CANCELLED|None")
        await atStartup.shell.on("serverd.host", exit: 1)
        await atStartup.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        await atStartup.shell.on("ElapsedRaw", exit: 0, lines: ["5151|CANCELLED by 0|3"])
        let short = try await atStartup.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        try expectFailedAfterAReportedSuccess(
            short, atStartup, step: .controllerStart, code: "controllerStartFailed",
            message: "the controllerStart step ran in this invocation and reported success "
                + "(controller job 5151), and the plan made after it asks for the same "
                + "step again: "
                + Self.endedBeforeServing(
                    "5151", "CANCELLED", ranFor: " after running for 3 seconds"),
            repair: repair)
        #expect(await atStartup.shell.callCount(containing: "&& sbatch ") == 1)

        // The accounting does not show the cancelled job yet, as it does not
        // for a job that has just ended. That is a wait, and no failure: a
        // repeat asks the accounting again, and submits nothing meanwhile.
        let behind = try makeHarness("again-controller-cancelled-accounting-behind")
        await scriptHealthySite(behind, controllerState: "CANCELLED|None")
        await behind.shell.on("serverd.host", exit: 1)
        await behind.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        await behind.shell.on("ElapsedRaw", exit: 0, lines: [])
        for round in 1...2 {
            let waiting = try await behind.coordinator.ensure(
                siteReference: "test-cluster", target: .connected,
                permissions: .allMutations)
            #expect(waiting.state == .degraded, "round \(round)")
            #expect(waiting.step == .controllerWait, "round \(round)")
            #expect(waiting.failure == nil, "round \(round)")
            #expect(waiting.schedulerJobID == "5151", "round \(round)")
            #expect(
                await behind.shell.callCount(containing: "&& sbatch ") == 1,
                "round \(round)")
        }

        // The site was read once more before the failure, and read the same.
        #expect(await Self.queueReadsAfterTheSubmission(ended) == 2)

        // The scheduler does not show the job at all, at either reading. A
        // queue shows an ended job for some minutes, so the likelier reading
        // is a queue that does not show the job yet, and the message says so.
        let gone = try makeHarness("again-controller-gone")
        await scriptHealthySite(gone)
        await gone.shell.on("squeue", exit: 0, lines: [])
        await gone.shell.on("serverd.host", exit: 1)
        await gone.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        let absent = try await gone.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        try expectFailedAfterAReportedSuccess(
            absent, gone, step: .controllerStart, code: "controllerStartFailed",
            // Its own sentence: the plan's reason is about a job found on a
            // later day (too little time for its limit, a person starts the
            // next one), and of a job submitted seconds ago the answer says
            // what is known.
            message: "the controllerStart step ran in this invocation and reported success "
                + "(controller job 5151), and the queue has not shown that job at either "
                + "of two readings since [controller: ended before serving (5151 not in "
                + "the queue)]; the queue may not show job 5151 yet",
            repair: repairOfAJobTheQueueDoesNotShow)
        #expect(!absent.message.contains("time limit"))
        #expect(!absent.message.contains("a person starts the next one"))
        #expect(await gone.shell.callCount(containing: "&& sbatch ") == 1)
        #expect(await Self.queueReadsAfterTheSubmission(gone) == 2)
        // The words are for a job the queue does not show. One it shows as
        // ended has left, and that is what its answer says.
        #expect(!failed.message.contains("may not show"))

        // The queue does not show the job at the first reading after the
        // submission, and shows it ended at the second. The failure is made
        // from the second reading: it says how the job ended, with the
        // repair of a job the queue shows, and it is not the answer for a
        // job the queue does not show.
        let late = try makeHarness("again-controller-ended-at-the-second-reading")
        await scriptHealthySite(late)
        await late.shell.on("serverd.host", exit: 1)
        await late.shell.on("squeue") { earlier in
            guard let submitted = earlier.lastIndex(where: { $0.contains("&& sbatch ") }),
                earlier[(submitted + 1)...].contains(where: { $0.contains("squeue") })
            else { return ClusterShellResult(exitCode: 0, lines: []) }
            return ClusterShellResult(exitCode: 0, lines: ["FAILED|NonZeroExitCode"])
        }
        await late.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        let endedLate = try await late.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        try expectFailedAfterAReportedSuccess(
            endedLate, late, step: .controllerStart, code: "controllerStartFailed",
            message: "the controllerStart step ran in this invocation and reported success "
                + "(controller job 5151), and the plan made after it asks for the same "
                + "step again: " + Self.endedBeforeServing("5151", "FAILED"),
            repair: repair)
        #expect(!endedLate.message.contains("the queue does not show"))
        #expect(await late.shell.callCount(containing: "&& sbatch ") == 1)
        #expect(await Self.queueReadsAfterTheSubmission(late) == 2)

        // Earlier in the same invocation the bootstrap step followed a job
        // this invocation did not submit, and the ladder went on. That
        // sentence is about the bootstrap, and is not said of the controller
        // submission's failure.
        let later = try makeHarness("again-controller-after-followed-job")
        await scriptUnbootstrappedSite(later)
        await scriptEnvironmentThatSourcesAfterTheJob(later)
        try later.operationStore.recordPendingBootstrapJob(
            ClusterPendingBootstrapJob(
                siteID: "test-cluster", jobID: "4242",
                statusFile: "/scratch/me/ws/b.status", planHash: "the-earlier-plan",
                submittedAt: Date(timeIntervalSince1970: 900)))
        await later.shell.on("squeue", exit: 0, lines: ["FAILED|NonZeroExitCode"])
        await later.shell.on("serverd.host", exit: 1)
        await later.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        // The bootstrap helper's commands name the queue command too. They
        // are registered after it, so that each keeps its own answer.
        await later.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                    + #""envFileOutcome":"installed"}"#,
            ])
        await later.shell.on(
            "--dry-run", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])
        let afterFollowed = try await later.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        #expect(afterFollowed.state == .failed)
        #expect(afterFollowed.step == .controllerStart)
        #expect(afterFollowed.failure?.code == "controllerStartFailed")
        #expect(
            afterFollowed.message.hasSuffix(
                "[controller: ended before serving (5151 FAILED)]"))
        #expect(!afterFollowed.message.contains("the bootstrap step followed a job"))
    }

    // MARK: A controller job that ended before serving
    //
    // `ensure` under `--allow-controller-start` used to submit a controller
    // job on every repeat for as long as each one died at startup: one
    // invocation saw the job queued and answered `pending`, the next found it
    // ended and submitted another. No invocation said `failed`.
    //
    // Now a job that this Mac recorded, that no invocation saw serving, and
    // that ended on its own (or left the queue before its time limit could
    // have passed) is not followed by one that `ensure` submits. The answer
    // is a failure under `controllerEndedBeforeServing`, with no interval and
    // no next action, and a repeat spends nothing. A person starts the next
    // controller with `cluster controller start`.

    private static let ensureEverything =
        "steerlab-cli cluster ensure --site test-cluster --target connected --allow-push "
        + "--allow-bootstrap --allow-controller-start"

    /// The middle of both repairs: the step is a person's, and how it is
    /// taken.
    private static func startedByAPerson(job: String, shown: Bool = true) -> String {
        "Starting the next controller is a person's decision. An agent stops here, and "
            + "shows the person this answer and what `steerlab-cli cluster controller "
            + "logs --site test-cluster` prints, which is the end of what controller job "
            + "\(job) wrote to its output file and to its error file. The person "
            + (shown
                ? "corrects the cause on the site or in the site profile"
                : "finds out how the job ended (the site's accounting, or the files the "
                    + "job wrote), corrects the cause where there is one")
            + ", and starts a controller with `steerlab-cli cluster controller start "
            + "--site test-cluster`, which submits one controller job. Where a "
            + "controller for this site is already running that these records do not "
            + "name, the person records it with `steerlab-cli cluster controller adopt "
            + "--site test-cluster --job-id <job id>` instead, and starts none."
    }

    /// `shown`: the queue shows the job, or an earlier record kept how it
    /// ended. Where neither does, no cause is known yet.
    private static func withheldRepair(
        job: String, again: String, shown: Bool = true
    ) -> String {
        startedByAPerson(job: job, shown: shown) + " After that, `\(again)`, with any "
            + "other option this command was given, goes on from the job that is then "
            + "queued or running. A repeat before then submits nothing, and answers as "
            + "this one did."
    }

    private static let noJobToReplaceIt =
        "; `cluster ensure` and `cluster connect` submit no job to replace it, and a "
        + "person starts the next one with `cluster controller start`"

    private static func endedBeforeServing(
        _ job: String, _ state: String, ranFor: String = ""
    ) -> String {
        "controller job \(job) ended (\(state))\(ranFor) without having been seen serving"
            + noJobToReplaceIt + " [controller: ended before serving (\(job) \(state))]"
    }

    private static func notInTheQueue(_ job: String) -> String {
        "the queue does not show controller job \(job), which was never seen serving, "
            + "and too little time has passed for it to have run to its time limit"
            + noJobToReplaceIt
            + " [controller: ended before serving (\(job) not in the queue)]"
    }

    /// What an answer that withholds a controller submission has, and what
    /// its operation record keeps (`cluster plan` writes no record).
    private func expectWithheld(
        _ result: ClusterLifecycleResult, _ harness: Harness, job: String,
        message: String, again: String = ClusterLifecycleCoordinatorTests.ensureEverything,
        shown: Bool = true, recorded: Bool = true,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        let repair = Self.withheldRepair(job: job, again: again, shown: shown)
        #expect(result.state == .failed, sourceLocation: sourceLocation)
        #expect(result.exitCode == 70, sourceLocation: sourceLocation)
        #expect(result.step == .controllerStart, sourceLocation: sourceLocation)
        #expect(result.message == message, sourceLocation: sourceLocation)
        #expect(result.nextAction == nil, sourceLocation: sourceLocation)
        #expect(result.retryAfterSeconds == nil, sourceLocation: sourceLocation)
        #expect(!result.changed, sourceLocation: sourceLocation)
        #expect(result.schedulerJobID == job, sourceLocation: sourceLocation)
        let failure = try #require(result.failure, sourceLocation: sourceLocation)
        #expect(failure.code == "controllerEndedBeforeServing", sourceLocation: sourceLocation)
        #expect(failure.reason == message, sourceLocation: sourceLocation)
        #expect(failure.repairAction == repair, sourceLocation: sourceLocation)
        guard recorded else { return }
        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == result.operationID },
            sourceLocation: sourceLocation)
        #expect(record.state == .failed, sourceLocation: sourceLocation)
        #expect(
            record.failureCode == "controllerEndedBeforeServing",
            sourceLocation: sourceLocation)
        #expect(record.repairAction == repair, sourceLocation: sourceLocation)
        #expect(record.controllerJobID == job, sourceLocation: sourceLocation)
        // The step was not taken, and the record says so.
        let noted = try #require(
            record.steps.first { $0.step == .controllerStart },
            sourceLocation: sourceLocation)
        #expect(noted.status == .skipped, sourceLocation: sourceLocation)
        #expect(noted.message == message, sourceLocation: sourceLocation)
    }

    /// A queue that answers `before` until a controller job is submitted,
    /// shows the job queued at the first reading after that, and answers
    /// `later` from then on.
    private func scriptAQueue(
        _ harness: Harness, before: [String], later: [String] = ["PENDING|Resources"]
    ) async {
        await harness.shell.on("squeue") { earlier in
            guard let submitted = earlier.lastIndex(where: { $0.contains("&& sbatch ") })
            else { return ClusterShellResult(exitCode: 0, lines: before) }
            let reads = earlier[(submitted + 1)...].filter { $0.contains("squeue") }.count
            return ClusterShellResult(
                exitCode: 0, lines: reads == 0 ? ["PENDING|Resources"] : later)
        }
    }

    /// The loop, as a caller that repeats `ensure` ran it: one submission,
    /// and then the same failure for as long as nobody starts a controller.
    @Test func aRepeatedEnsureSubmitsNoControllerOverOneThatEndedBeforeServing() async throws {
        let clock = MovableClock()
        let harness = try makeHarness("controller-loop", clock: clock)
        await scriptHealthySite(harness)
        await harness.shell.on("serverd.host", exit: 1)
        await scriptAQueue(harness, before: [], later: ["FAILED|NonZeroExitCode"])
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])

        // The first invocation submits the job and waits for it.
        let first = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        expectNoFailure(first, state: .pending, exit: 12, step: .controllerWait)
        #expect(first.schedulerJobID == "5151")
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)

        // The job started and ended at once. Every later invocation says so,
        // and submits nothing.
        for _ in 1...3 {
            let repeated = try await harness.coordinator.ensure(
                siteReference: "test-cluster", target: .connected,
                permissions: .allMutations)
            try expectWithheld(
                repeated, harness, job: "5151",
                message: Self.endedBeforeServing("5151", "FAILED"))
            #expect(repeated.schedulerState == "FAILED")
        }
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
        #expect(harness.tunnel.openCount == 0)

        // Each of them recorded how the scheduler showed the job ended.
        let seen = try #require(harness.operationStore.lastController(forSite: "test-cluster"))
        #expect(seen.jobID == "5151")
        #expect(seen.lastSeenEndState == "FAILED")
        #expect(!seen.wasSeenServing)

        // The queue forgets the job after some minutes. The records do not:
        // the job is still one that failed, and the answer is the same one.
        clock.advance(by: 600)
        await harness.shell.on("squeue", exit: 0, lines: [])
        let forgotten = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        try expectWithheld(
            forgotten, harness, job: "5151",
            message: Self.endedBeforeServing("5151", "FAILED"))
        #expect(forgotten.schedulerState == "FAILED")

        // It is the same one after the job's time limit (24 hours) has
        // passed. A job that was seen to fail did not run to its limit.
        clock.advance(by: 2 * 86_400)
        let daysLater = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        try expectWithheld(
            daysLater, harness, job: "5151",
            message: Self.endedBeforeServing("5151", "FAILED"))
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)

        // With no permission the answer is the same one. It does not ask for
        // `--allow-controller-start`, which would not change it.
        let unpermitted = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: [])
        try expectWithheld(
            unpermitted, harness, job: "5151",
            message: Self.endedBeforeServing("5151", "FAILED"),
            again: "steerlab-cli cluster ensure --site test-cluster --target connected")
        let connect = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: [],
            entry: .connect)
        try expectWithheld(
            connect, harness, job: "5151",
            message: Self.endedBeforeServing("5151", "FAILED"),
            again: "steerlab-cli cluster connect --site test-cluster")

        // `cluster plan` says what `ensure` would.
        let planned = try await harness.coordinator.plan(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        try expectWithheld(
            planned, harness, job: "5151",
            message: Self.endedBeforeServing("5151", "FAILED"), recorded: false)
        #expect(planned.plan.next?.gating.isWithheld == true)
        #expect(
            planned.plan.withheld(validation: planned.observed.profileValidation)?.step
                == .controllerStart)

        // A target below the controller is not held back by it.
        let validated = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .validated, permissions: [])
        #expect(validated.state == .ready)
        #expect(validated.failure == nil)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
    }

    /// An invocation that sees the job running, with this site's server
    /// answering, records that. When that job later fails, `ensure` starts
    /// the next one where the caller permits it, as it did before.
    @Test func aControllerThatServedAndThenFailedIsStartedAgain() async throws {
        let clock = MovableClock()
        let harness = try makeHarness(
            "controller-served", storedToken: Self.secretToken, tunnel: .up(localPort: 8712),
            clock: clock)
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        #expect(
            harness.operationStore.lastController(forSite: "test-cluster")?.wasSeenServing
                == false)
        let ready = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        #expect(ready.state == .ready)
        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == ready.operationID })
        #expect(record.controllerServingJobID == "4242")
        #expect(
            harness.operationStore.lastController(forSite: "test-cluster")?.wasSeenServing
                == true)

        // Hours later the job fails.
        clock.advance(by: 6 * 3_600)
        await scriptAQueue(harness, before: ["FAILED|NonZeroExitCode"])
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        let unpermitted = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: [])
        expectNoFailure(unpermitted, state: .needsApproval, exit: 11, step: .controllerStart)
        #expect(unpermitted.observed.controller == .failed(jobID: "4242", state: "FAILED"))
        clock.advance()
        let restarted = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        expectNoFailure(restarted, state: .pending, exit: 12, step: .controllerWait)
        #expect(restarted.schedulerJobID == "5151")
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
    }

    /// A job that ran while nothing answered at the endpoint was not seen
    /// serving: running is not serving. When it fails, nothing is submitted
    /// over it.
    @Test func aControllerThatRanWithoutAnsweringWasNotSeenServing() async throws {
        let harness = try makeHarness(
            "controller-ran-silent", storedToken: Self.secretToken,
            tunnel: .up(localPort: 8712),
            endpoint: FakeEndpointProbe(reachableWithToken: false))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        let waiting = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        #expect(waiting.observed.controller == .running(jobID: "4242"))
        #expect(waiting.state != .ready)
        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == waiting.operationID })
        #expect(record.controllerServingJobID == nil)

        await harness.shell.on("squeue", exit: 0, lines: ["OUT_OF_MEMORY|OutOfMemory"])
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        let ended = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        try expectWithheld(
            ended, harness, job: "4242",
            message: Self.endedBeforeServing("4242", "OUT_OF_MEMORY"))
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
    }

    /// The jobs a new controller may follow, where the caller permits one: a
    /// job that was stopped from this Mac, one that may have run to its time
    /// limit, one that the scheduler, a node, or a person ended, and one
    /// that a build before these records named.
    @Test func aControllerThatWasStoppedOrMayHaveRunToItsLimitIsStartedAgain() async throws {
        struct Case {
            var name: String
            var queue: [String]
            var stoppedHere = false
            var at: TimeInterval = 900
            var endState: String?
            var recordedInFull = true
            /// What the site's accounting answers, for a job whose run time
            /// decides. Nil for a job about which it is not asked.
            var accounting: (exit: Int32, lines: [String])?
        }
        // The harness's clock reads 1,000, and the controller's limit is 24
        // hours: a job recorded 86,400 seconds before that may have run to
        // it, and one recorded a second later cannot have.
        let cases = [
            Case(name: "stopped", queue: [], stoppedHere: true),
            Case(name: "stopped-shown", queue: ["CANCELLED|None"], stoppedHere: true),
            Case(name: "limit", queue: [], at: 1_000 - 86_400),
            // Something outside ended the job, after it had run for five
            // minutes or more.
            Case(
                name: "timeout", queue: ["TIMEOUT|TimeLimit"],
                accounting: (0, ["4242|TIMEOUT|86400"])),
            Case(
                name: "cancelled", queue: ["CANCELLED|None"],
                accounting: (0, ["4242|CANCELLED by 1000|7200"])),
            Case(
                name: "node", queue: ["NODE_FAIL|None"],
                accounting: (0, ["4242|NODE_FAIL|5400"])),
            Case(
                name: "preempted", queue: ["PREEMPTED|None"],
                accounting: (0, ["4242|PREEMPTED|300"])),
            // The queue has forgotten a job that an invocation saw cancelled
            // or timed out: it is still that job, and not one that failed.
            Case(
                name: "cancelled-forgotten", queue: [], endState: "CANCELLED",
                accounting: (0, ["4242|CANCELLED by 1000|7200"])),
            Case(
                name: "timeout-forgotten", queue: [], endState: "TIMEOUT",
                accounting: (0, ["4242|TIMEOUT|86400"])),
            // The accounting cannot be read: how long the job ran is not
            // known, and it is left as the scheduler gave it.
            Case(
                name: "cancelled-unread", queue: ["CANCELLED|None"],
                accounting: (1, ["sacct: error: Problem talking to the database"])),
            // The accounting still gives no row for a job that these records
            // showed as ended 700 seconds ago, which is past the site's
            // grace of 600: it is no longer waited for.
            Case(
                name: "cancelled-accounting-never-showed", queue: [], at: 300,
                endState: "CANCELLED", accounting: (0, [])),
            // A record that a build before these fields wrote says nothing
            // of whether the job served or was stopped, so the job is left
            // as the scheduler says it.
            Case(name: "earlier-build", queue: ["FAILED|NonZeroExitCode"], recordedInFull: false),
            Case(name: "earlier-build-forgotten", queue: [], recordedInFull: false),
        ]
        for item in cases {
            let harness = try makeHarness("controller-restart-\(item.name)")
            await scriptHealthySite(harness)
            await harness.shell.on("serverd.host", exit: 1)
            await scriptAQueue(harness, before: item.queue)
            await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
            if let accounting = item.accounting {
                await harness.shell.on(
                    "ElapsedRaw", exit: accounting.exit, lines: accounting.lines)
            }
            try seedControllerJob(
                harness, stoppedHere: item.stoppedHere, at: item.at,
                endState: item.endState, recordedInFull: item.recordedInFull)
            let result = try await harness.coordinator.ensure(
                siteReference: "test-cluster", target: .connected,
                permissions: .allMutations)
            #expect(result.failure == nil, "\(item.name)")
            #expect(result.state == .pending, "\(item.name)")
            #expect(result.schedulerJobID == "5151", "\(item.name)")
            #expect(
                await harness.shell.callCount(containing: "&& sbatch ") == 1, "\(item.name)")
            // The accounting is asked only of a job whose run time decides.
            #expect(
                (await harness.shell.callCount(containing: "ElapsedRaw") > 0)
                    == (item.accounting != nil), "\(item.name)")
        }
    }

    /// The other side of each of those rules: what does not license a new
    /// controller job.
    @Test func whatDoesNotExcuseAJobThatEndedBeforeServing() async throws {
        struct Case {
            var name: String
            var queue: [String]
            var stoppedHere = false
            var at: TimeInterval = 900
            var endState: String?
            var walltime: String?
            /// The scheduler's word in the answer, or nil for a job the
            /// queue does not show and no invocation saw ended.
            var state: String?
            /// What the site's accounting answers, and what the answer then
            /// says of how long the job ran.
            var accounting: [String]?
            var ranFor = ""
        }
        let cases = [
            // One second short of the limit, the queue's silence is not a
            // job that ran to it.
            Case(name: "short-of-the-limit", queue: [], at: 1_000 - 86_400 + 1),
            // A stop from this Mac does not excuse what the queue shows: a
            // job that `scancel` ended reads `CANCELLED`, and this one
            // failed.
            Case(
                name: "stop-over-a-failed-job", queue: ["FAILED|NonZeroExitCode"],
                stoppedHere: true, state: "FAILED"),
            // Nor what an invocation saw before the queue forgot the job,
            // with the stop or after the time limit.
            Case(
                name: "failed-forgotten-stopped", queue: [], stoppedHere: true,
                endState: "FAILED", state: "FAILED"),
            Case(
                name: "failed-forgotten-after-the-limit", queue: [], at: 1_000 - 3 * 86_400,
                endState: "OUT_OF_MEMORY", state: "OUT_OF_MEMORY"),
            // Slurm reads a time limit of zero as no limit. It is not a
            // limit that has passed.
            Case(name: "no-limit", queue: [], at: 1_000 - 30 * 86_400, walltime: "0"),
            Case(name: "no-limit-spelled-out", queue: [], walltime: "00:00:00"),
            // Something outside ended the job, within five minutes of its
            // start: it was ended at startup, and a new job would most
            // likely be ended the same way.
            Case(
                name: "cancelled-at-startup", queue: ["CANCELLED|None"], state: "CANCELLED",
                accounting: ["4242|CANCELLED by 1000|12"],
                ranFor: " after running for 12 seconds"),
            Case(
                name: "preempted-in-a-second", queue: ["PREEMPTED|None"],
                state: "PREEMPTED", accounting: ["4242|PREEMPTED|1"],
                ranFor: " after running for 1 second"),
            // The same after the queue has forgotten the job, one second
            // short of five minutes.
            Case(
                name: "node-failed-at-startup-forgotten", queue: [], endState: "NODE_FAIL",
                state: "NODE_FAIL", accounting: ["4242|NODE_FAIL|299"],
                ranFor: " after running for 299 seconds"),
        ]
        for item in cases {
            var profile: ClusterSiteProfile?
            if let walltime = item.walltime {
                profile = ClusterSiteProfile(
                    name: "Test Cluster",
                    transport: .ssh(
                        host: "login.test", proxyJump: nil, remotePort: 8080,
                        vpnExpected: false),
                    topology: .daemonInJob,
                    scheduler: .slurm(
                        ClusterSiteProfile.SlurmSiteData(
                            partitions: [.init(name: "batch", maxWalltimeHours: 168)],
                            defaultPartition: "batch",
                            controllerJob: .init(walltime: walltime))),
                    constraints: ClusterSiteProfile.SiteConstraints(
                        storageRoots: ["workspace": "/scratch/me/ws"]))
            }
            let harness = try makeHarness("controller-withheld-\(item.name)", profile: profile)
            await scriptHealthySite(harness)
            await harness.shell.on("serverd.host", exit: 1)
            await harness.shell.on("squeue", exit: 0, lines: item.queue)
            await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
            if let accounting = item.accounting {
                await harness.shell.on("ElapsedRaw", exit: 0, lines: accounting)
            }
            try seedControllerJob(
                harness, stoppedHere: item.stoppedHere, at: item.at, endState: item.endState)
            let withheld = try await harness.coordinator.ensure(
                siteReference: "test-cluster", target: .connected,
                permissions: .allMutations)
            #expect(withheld.failure?.code == "controllerEndedBeforeServing", "\(item.name)")
            #expect(withheld.state == .failed, "\(item.name)")
            #expect(
                withheld.message
                    == (item.state.map {
                        Self.endedBeforeServing("4242", $0, ranFor: item.ranFor)
                    } ?? Self.notInTheQueue("4242")),
                "\(item.name)")
            #expect(
                (await harness.shell.callCount(containing: "ElapsedRaw") > 0)
                    == (item.accounting != nil), "\(item.name)")
            // The repair names a cause to correct only where one is known.
            #expect(
                withheld.failure?.repairAction
                    == Self.withheldRepair(
                        job: "4242", again: Self.ensureEverything,
                        shown: item.state != nil),
                "\(item.name)")
            #expect(
                await harness.shell.callCount(containing: "&& sbatch ") == 0, "\(item.name)")
        }
    }

    /// One invocation submits the job, sees it queued and then running, and
    /// opens the forward. The job then ends, before anything answers. The
    /// submission was not this invocation's last step, so the answer is not
    /// the second reading's: it is the one a later invocation would give,
    /// and it says that this invocation submitted the job.
    @Test func aJobThatEndsAfterTheForwardWasOpenedIsSaidToBeThisInvocations() async throws {
        let harness = try makeHarness("controller-ended-behind-the-forward")
        await scriptHealthySite(harness)
        // The job writes its host record once it runs.
        await harness.shell.on("serverd.host") { earlier in
            earlier.contains(where: { $0.contains("&& sbatch ") })
                ? ClusterShellResult(exitCode: 0, lines: ["c4-12"])
                : ClusterShellResult(exitCode: 1, lines: [])
        }
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        let tunnel = harness.tunnel
        await harness.shell.on("squeue") { earlier in
            guard earlier.contains(where: { $0.contains("&& sbatch ") }) else {
                return ClusterShellResult(exitCode: 0, lines: [])
            }
            // Running until the forward has been opened, and failed after.
            return ClusterShellResult(
                exitCode: 0,
                lines: tunnel.openCount == 0 ? ["RUNNING|None"] : ["FAILED|NonZeroExitCode"])
        }
        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        #expect(harness.tunnel.openCount == 1)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
        #expect(result.state == .failed)
        #expect(result.exitCode == 70)
        #expect(result.step == .controllerStart)
        #expect(result.failure?.code == "controllerEndedBeforeServing")
        #expect(
            result.message
                == Self.endedBeforeServing("5151", "FAILED")
                + "; this invocation submitted the job")
        #expect(
            result.failure?.repairAction
                == Self.withheldRepair(job: "5151", again: Self.ensureEverything))
        #expect(result.nextAction == nil)
        #expect(result.retryAfterSeconds == nil)
        // The step ran, and its record is of its run: it is not noted as
        // one that was not taken.
        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == result.operationID })
        let noted = try #require(record.steps.first { $0.step == .controllerStart })
        #expect(noted.status != .skipped)
        #expect(record.controllerEndedState == "FAILED")
    }

    // MARK: A late view of the site
    //
    // Before the failure of such a step, the site is read once more, after a
    // short pause (none in a test). A queue may not show yet the job it has
    // just taken, and a login node may not show yet a file a compute node
    // wrote. Where the second reading shows what the step did, the
    // invocation goes on as the plan says.

    /// The pause before the second reading is the cadence the operations
    /// poll a job at, and three seconds at most. The operations ship with a
    /// cadence of 15 seconds, so the pause a person waits is three.
    @Test func thePauseBeforeTheSecondReadingIsThreeSecondsAtMost() {
        typealias Coordinator = ClusterLifecycleCoordinator
        #expect(Coordinator.longestLateViewPause == .seconds(3))
        #expect(Coordinator.lateViewPause(pollDelay: .seconds(15)) == .seconds(3))
        #expect(Coordinator.lateViewPause(pollDelay: .seconds(3)) == .seconds(3))
        #expect(Coordinator.lateViewPause(pollDelay: .seconds(1)) == .seconds(1))
        #expect(Coordinator.lateViewPause(pollDelay: .zero) == .zero)
    }

    /// How many times the queue was read after the controller job was
    /// submitted.
    private static func queueReadsAfterTheSubmission(_ harness: Harness) async -> Int {
        let calls = await harness.shell.joinedCalls()
        guard let submitted = calls.lastIndex(where: { $0.contains("&& sbatch ") })
        else { return 0 }
        return calls[(submitted + 1)...].filter { $0.contains("squeue") }.count
    }

    /// The queue shows no job at the first reading after the submission, and
    /// shows the job, queued, at the second. That is not a failure: the
    /// answer is the wait for the job, and one job was submitted.
    @Test func aQueueThatShowsTheJobAtTheSecondReadingIsNotAFailure() async throws {
        let harness = try makeHarness("late-controller")
        await scriptHealthySite(harness)
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on("squeue") { earlier in
            guard let submitted = earlier.lastIndex(where: { $0.contains("&& sbatch ") }),
                earlier[(submitted + 1)...].contains(where: { $0.contains("squeue") })
            else { return ClusterShellResult(exitCode: 0, lines: []) }
            return ClusterShellResult(exitCode: 0, lines: ["PENDING|Resources"])
        }
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        expectNoFailure(result, state: .pending, exit: 12, step: .controllerWait)
        #expect(result.retryAfterSeconds == 30)
        #expect(result.schedulerJobID == "5151")
        #expect(!result.message.contains("reported success"))
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
        #expect(await Self.queueReadsAfterTheSubmission(harness) == 2)
        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == result.operationID })
        #expect(record.failureCode == nil)
        #expect(record.state == .pending)

        // The next invocation finds the job in the queue, and submits nothing.
        let next = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        expectNoFailure(next, state: .pending, exit: 12, step: .controllerWait)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
    }

    /// The bootstrap job ended with an ok verdict, and the environment it
    /// installed does not source at the first reading after it, and does at
    /// the second. That is not a failure: the rung is reached, and one job
    /// was submitted.
    @Test func anEnvironmentThatSourcesAtTheSecondReadingIsNotAFailure() async throws {
        try await anEnvironmentThatSourcesLate(target: .bootstrapped, reached: "bootstrapped")
    }

    /// The same where a step is left after the bootstrap: the validation.
    /// The second reading shows the environment, so the plan's next step is
    /// no longer the bootstrap, and the invocation goes on and runs it. A
    /// second reading that went on only where nothing was left would fail
    /// here, and passed at `bootstrapped`.
    @Test func aSecondReadingThatShowsTheStepsResultGoesOnToTheNextStep() async throws {
        try await anEnvironmentThatSourcesLate(target: .validated, reached: "validated")
    }

    private func anEnvironmentThatSourcesLate(
        target: ClusterLifecycleTarget, reached: String
    ) async throws {
        let harness = try makeHarness("late-bootstrap-\(reached)")
        await scriptUnbootstrappedSite(harness)
        await harness.shell.on("STEERLAB_PREFIX") { earlier in
            guard let ended = earlier.lastIndex(where: { $0.contains("--status") }),
                earlier[(ended + 1)...].contains(where: { $0.contains("STEERLAB_PREFIX") })
            else { return ClusterShellResult(exitCode: 1) }
            return ClusterShellResult(exitCode: 0, lines: ["/home/me/envs/steerlab"])
        }
        await harness.shell.on(
            "submit-bootstrap-job.sh --bootstrap-script", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4242",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                    + #""envFileOutcome":"installed"}"#,
            ])
        await harness.shell.on(
            "--dry-run", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: target, permissions: [.bootstrap])
        #expect(result.failure == nil)
        #expect(result.state == .ready)
        #expect(result.exitCode == 0)
        #expect(result.message.hasPrefix("Test Cluster is \(reached)"))
        #expect(await submitCount(harness) == 1)
        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == result.operationID })
        #expect(record.failureCode == nil)
        #expect(record.steps.first { $0.step == .bootstrapApply }?.status == .succeeded)
        if target == .validated {
            #expect(record.steps.first { $0.step == .validate }?.status == .succeeded)
            #expect(await harness.shell.callCount(containing: "profile validate") == 1)
        }
    }

    // MARK: An endpoint that did not prove its identity
    //
    // It used to answer as the plan does, `planned`, exit 0, whatever came
    // back. It is now told apart by whether an HTTP answer came back.

    /// An SSH site whose server is a daemon on the login node: no controller
    /// job, so no controller log.
    private func loginDaemonProfile() -> ClusterSiteProfile {
        var profile = slurmProfile()
        profile.topology = .loginDaemon
        return profile
    }

    private static let lookAtAControllerSite =
        "`steerlab-cli cluster status --site test-cluster`, which shows the `controller`, "
        + "`tunnel`, and `serverHTTP` layers, and `steerlab-cli cluster controller logs "
        + "--site test-cluster`, which shows what the server wrote"
    private static let lookAtALoginDaemonSite =
        "`steerlab-cli cluster status --site test-cluster`, which shows the `tunnel` and "
        + "`serverHTTP` layers, and the server on the site"
    private static let lookAtADirectSite =
        "the URL in the site profile, which `steerlab-cli cluster sites show --site "
        + "test-cluster` prints, and the server at that URL"

    /// Three sites whose endpoint is asked for its identity at the
    /// registration: a controller in a job, a daemon on the login node, and a
    /// server reached directly.
    ///
    /// The two SSH sites have no token stored. The server asks for one when
    /// the site is observed, which is an answer, so the plan reaches the
    /// registration. The step reads the token from the site, and the probe
    /// made with it gets what `endpoint` scripts. (With a token stored and a
    /// server that does not answer, the plan asks for the forward to be
    /// repaired first, and never reaches the registration.) The direct site
    /// has no forward, and has its token stored.
    private func sitesAtTheRegistration(
        _ name: String, endpoint: FakeEndpointProbe
    ) async throws -> [(harness: Harness, endpoint: String, lookAt: String)] {
        let job = try makeHarness(
            "\(name)-job", tunnel: .up(localPort: 8712), endpoint: endpoint)
        await scriptHealthySite(job)
        try seedControllerJob(job)
        let daemon = try makeHarness(
            "\(name)-daemon", profile: loginDaemonProfile(),
            tunnel: .up(localPort: 8712), endpoint: endpoint)
        await scriptHealthySite(daemon)
        let direct = try makeHarness(
            "\(name)-direct", profile: Self.directProfile, endpoint: endpoint)
        try direct.secrets.store(Self.secretToken, forKey: "127.0.0.1:8080")
        return [
            (job, "http://127.0.0.1:8712", Self.lookAtAControllerSite),
            (daemon, "http://127.0.0.1:8712", Self.lookAtALoginDaemonSite),
            (direct, "http://127.0.0.1:8080", Self.lookAtADirectSite),
        ]
    }

    /// Nothing answered over HTTP at the endpoint (refused, timed out,
    /// reset). A server that has just been started answers like this until
    /// it listens, so it is a wait: `degraded`, exit 13, 15 seconds, no
    /// error. The next action is the command that was typed, and it says
    /// what to look at where a repeat keeps answering the same.
    @Test func anEndpointThatDoesNotAnswerIsAWaitWithItsOwnInterval() async throws {
        let sites = try await sitesAtTheRegistration(
            "identity-silent", endpoint: FakeEndpointProbe(reachableWithToken: false))
        for (harness, endpoint, lookAt) in sites {
            let result = try await harness.coordinator.ensure(
                siteReference: "test-cluster", target: .connected, permissions: [],
                entry: .connect)
            expectNoFailure(result, state: .degraded, exit: 13, step: .registerConnection)
            #expect(
                result.message
                    == "the server at \(endpoint) did not answer (no answer), and may "
                    + "still be starting")
            #expect(result.retryAfterSeconds == 15)
            #expect(
                result.nextAction
                    == .init(
                        verb: "cluster connect",
                        detail: "Run `steerlab-cli cluster connect --site test-cluster` "
                            + "again, which verifies the endpoint again. A server that "
                            + "has just been started takes a short time to answer. Where "
                            + "a repeat keeps answering this, look at \(lookAt)."))
            let record = try #require(
                harness.operationStore.records(forSite: "test-cluster")
                    .first { $0.operationID == result.operationID })
            #expect(record.state == .degraded)
            #expect(record.failureCode == nil)
            #expect(record.repairAction == nil)
            #expect(try harness.repository.site(id: "test-cluster")?.lastEndpoint == nil)
        }
    }

    /// An HTTP answer came back that is neither the engine's description of
    /// itself nor a refusal of the token: a server error, or a page from
    /// something else that holds the port. That does not change by waiting.
    /// It is a failure, with today's sentence and what answered, and a
    /// repair that says where to look and ends with the command to repeat.
    @Test func anEndpointThatAnswersAsSomethingElseIsAFailure() async throws {
        let sites = try await sitesAtTheRegistration(
            "identity-other",
            endpoint: FakeEndpointProbe(answersAsSomethingElse: "HTTP 404: Not Found"))
        for (harness, endpoint, lookAt) in sites {
            let ssh = endpoint.hasSuffix(":8712")
            let result = try await harness.coordinator.ensure(
                siteReference: "test-cluster", target: .connected, permissions: [],
                entry: .connect)
            try expectFailed(
                result, harness, step: .registerConnection,
                code: "registerConnectionFailed",
                message: "the endpoint did not prove its identity (HTTP 404: Not Found) "
                    + "— an open port is not a connection",
                repair: "Find out what answers at \(endpoint): look at \(lookAt). Then run "
                    + "`steerlab-cli cluster connect --site test-cluster` again, with any "
                    + "other option this invocation was given, which "
                    + (ssh
                        ? "reads the token from the site again and verifies the endpoint "
                            + "with it"
                        : "verifies the endpoint again")
                    + ". A repeat before the cause is corrected fails the same way.")
            #expect(try harness.repository.site(id: "test-cluster")?.lastEndpoint == nil)
        }
    }

    /// The URL cannot be used, at the registration, on each kind of site. A
    /// site reached directly has its URL in the site profile, and the repair
    /// says to look there. An SSH site's endpoint is the local end of its
    /// forward, which no profile holds: its repair names the usual places to
    /// look, and never "the URL in the site profile".
    @Test func whereTheURLCannotBeUsedAnSSHSitesRepairDoesNotNameTheProfilesURL()
        async throws
    {
        let untrusted = URLError(.serverCertificateUntrusted)
        let sites = try await sitesAtTheRegistration(
            "identity-url",
            endpoint: FakeEndpointProbe(
                withAToken: HTTPClusterEndpointProbe.result(forFailure: untrusted)))
        for (harness, endpoint, lookAt) in sites {
            let ssh = endpoint.hasSuffix(":8712")
            let result = try await harness.coordinator.ensure(
                siteReference: "test-cluster", target: .connected, permissions: [],
                entry: .connect)
            let again = " Then run `steerlab-cli cluster connect --site test-cluster` again, "
                + "with any other option this invocation was given, which "
                + (ssh
                    ? "reads the token from the site again and verifies the endpoint with it"
                    : "verifies the endpoint again")
                + ". A repeat before the cause is corrected fails the same way."
            try expectFailed(
                result, harness, step: .registerConnection,
                code: "registerConnectionFailed",
                message: "the endpoint at \(endpoint) cannot be reached as it is written "
                    + "(\(untrusted.localizedDescription)), and waiting does not change that",
                repair: ssh
                    ? "Look at \(lookAt)." + again
                    : "Look at the URL in the site profile, which `steerlab-cli cluster "
                        + "sites show --site test-cluster` prints. The message says what "
                        + "is wrong with it: a host name that cannot be found, or a secure "
                        + "connection or a certificate that was not accepted. Correct the "
                        + "URL in the profile, or the certificate of the server at it."
                        + again)
            let repair = result.failure?.repairAction ?? ""
            #expect(repair.contains("the URL in the site profile") == !ssh)
        }
    }

    /// The one sorting of a probe that did not get the engine's description
    /// of itself: a token matter, something waiting may change, something
    /// else that answered, and the URL. No socket is opened.
    @Test func theProbeSortsEachWayItCanFailToProveTheIdentity() {
        typealias Probe = HTTPClusterEndpointProbe
        func refused(_ code: Int, _ body: String, token: String? = nil)
            -> ClusterEndpointProbeResult
        {
            Probe.result(
                forFailure: ClusterClient.ClientError.badResponse(code, body), token: token)
        }
        let enginesOwn = #"{"detail": "STEERLAB_AUTH_TOKEN is not configured"}"#
        let gatewaysPage = "<html>\n  <head><title>Bad Gateway</title></head>\n</html>\n"

        // A token matter is HTTP 401, and nothing else.
        let unauthorized = refused(401, #"{"detail": "missing or invalid bearer token"}"#)
        #expect(unauthorized.failureClass == .tokenRefused)
        #expect(unauthorized.authFailed)
        #expect(unauthorized.httpStatus == 401)
        #expect(unauthorized.detail == nil)

        // A 403 is a refusal that is not about the token. It still counts as
        // a server that answered (`authFailed`), and is sorted as something
        // else that answered, with what it said.
        let forbidden = refused(403, #"{"detail": "non-loopback Host header refused"}"#)
        #expect(forbidden.failureClass == .answeredAsSomethingElse)
        #expect(forbidden.authFailed)
        #expect(forbidden.httpStatus == 403)
        #expect(forbidden.detail == "HTTP 403: non-loopback Host header refused")
        #expect(refused(403, gatewaysPage).failureClass == .answeredAsSomethingElse)

        // A gateway whose server is not there yet: waiting may change it.
        for code in [502, 504] {
            let gateway = refused(code, gatewaysPage)
            #expect(gateway.failureClass == .mayChangeByWaiting)
            #expect(!gateway.authFailed)
            #expect(gateway.httpStatus == code)
            // One line, whatever the body's own lines.
            #expect(
                gateway.detail
                    == "HTTP \(code): <html> <head><title>Bad Gateway</title></head> </html>")
            // Even with the engine's kind of body: these two are a gateway's.
            #expect(refused(code, enginesOwn).failureClass == .mayChangeByWaiting)
        }
        // Too slow, and too many requests: waiting may change both.
        for code in [408, 429] {
            #expect(refused(code, "").failureClass == .mayChangeByWaiting)
            #expect(refused(code, enginesOwn).failureClass == .mayChangeByWaiting)
            #expect(refused(code, "slow down").detail == "HTTP \(code): slow down")
            #expect(!refused(code, "").authFailed)
        }
        // A 503 is a wait too, unless it is the engine's own: a
        // `{"detail": …}` that names one of the engine's settings.
        #expect(refused(503, gatewaysPage).failureClass == .mayChangeByWaiting)
        #expect(refused(503, "").failureClass == .mayChangeByWaiting)
        #expect(refused(503, #"{"error": "upstream"}"#).failureClass == .mayChangeByWaiting)
        #expect(
            refused(503, #"{"detail": "x", "other": 1}"#).failureClass == .mayChangeByWaiting)
        // The shape alone is every FastAPI or Starlette application's.
        let anothers = refused(503, #"{"detail": "Service Unavailable"}"#)
        #expect(anothers.failureClass == .mayChangeByWaiting)
        #expect(anothers.detail == "HTTP 503: Service Unavailable")
        // The engine's words in a body that is not its shape.
        #expect(
            refused(503, "STEERLAB_AUTH_TOKEN is not configured").failureClass
                == .mayChangeByWaiting)
        let notConfigured = refused(503, enginesOwn)
        #expect(notConfigured.failureClass == .answeredAsSomethingElse)
        // The engine's detail is quoted: it says what is not configured.
        #expect(notConfigured.detail == "HTTP 503: STEERLAB_AUTH_TOKEN is not configured")
        // The engine's other 503.
        #expect(
            refused(
                503,
                #"{"detail": "this endpoint requires STEERLAB_AUTH_TOKEN on non-local deployments"}"#
            ).failureClass == .answeredAsSomethingElse)

        // Any other status does not change by waiting.
        for code in [400, 404, 405, 500, 501] {
            #expect(refused(code, "no").failureClass == .answeredAsSomethingElse)
            #expect(refused(code, "no").httpStatus == code)
            #expect(!refused(code, "no").authFailed)
        }
        #expect(refused(404, #"{"detail":"Not Found"}"#).detail == "HTTP 404: Not Found")
        #expect(refused(500, "").detail == "HTTP 500")

        // What is not quoted: a body that holds the token the probe sent,
        // whatever its shape, and a body with the shape of a credential.
        let chosen = "opensesame"
        #expect(refused(500, "you sent \(chosen)", token: chosen).detail == "HTTP 500")
        #expect(
            refused(500, #"{"detail": "bad token \#(chosen)"}"#, token: chosen).detail
                == "HTTP 500")
        #expect(refused(500, "you sent \(chosen)").detail == "HTTP 500: you sent \(chosen)")
        #expect(
            refused(500, "STEERLAB_AUTH_TOKEN=\(Self.secretToken)").detail == "HTTP 500")
        let long = refused(500, String(repeating: "no ", count: 200))
        #expect(long.detail?.count == "HTTP 500: ".count + Probe.quotedBodyLimit + 1)
        #expect(long.detail?.hasSuffix("…") == true)

        // A 2xx answer whose body is not the engine's description of itself.
        let page = Probe.result(
            forFailure: DecodingError.dataCorrupted(
                .init(codingPath: [], debugDescription: "not JSON")))
        #expect(page.failureClass == .answeredAsSomethingElse)
        #expect(!page.reachable)
        #expect(!page.authFailed)
        #expect(page.httpStatus == nil)
        #expect(
            page.detail
                == "an HTTP answer that is not a SteerLab server's description of itself")

        // The URL: a host name that cannot be found or resolved, a secure
        // connection or a certificate that was not accepted, a URL that
        // cannot be used.
        for code in [
            URLError.Code.cannotFindHost, .dnsLookupFailed, .secureConnectionFailed,
            .serverCertificateUntrusted, .serverCertificateHasBadDate,
            .serverCertificateHasUnknownRoot, .serverCertificateNotYetValid,
            .clientCertificateRejected, .clientCertificateRequired,
            .appTransportSecurityRequiresSecureConnection, .badURL, .unsupportedURL,
        ] {
            let url = Probe.result(forFailure: URLError(code))
            #expect(url.failureClass == .urlCannotBeUsed, "\(code)")
            #expect(!url.authFailed)
            #expect(url.detail?.isEmpty == false)
        }
        #expect(
            Probe.result(forFailure: ClusterClient.ClientError.badURL).failureClass
                == .urlCannotBeUsed)

        // Something answered, and it is not an HTTP server in working order
        // at the path: an answer that is not HTTP, a redirect that does not
        // end or leads nowhere, and an answer that asks for a sign-in.
        // Waiting changes none of them.
        let answers: [(URLError.Code, String)] = [
            (.cannotParseResponse, "an answer that is not HTTP"),
            (.badServerResponse, "an answer that is not HTTP"),
            (.httpTooManyRedirects, "a redirect that does not end"),
            (.redirectToNonExistentLocation, "a redirect that leads nowhere"),
            (.userAuthenticationRequired, "an answer that asks for a sign-in"),
        ]
        for (code, what) in answers {
            let answered = Probe.result(forFailure: URLError(code))
            #expect(answered.failureClass == .answeredAsSomethingElse, "\(code)")
            #expect(!answered.reachable)
            #expect(!answered.authFailed)
            #expect(answered.httpStatus == nil)
            #expect(
                answered.detail == "\(what): \(URLError(code).localizedDescription)",
                "\(code)")
        }

        // Nothing answered at the connection: waiting may change it.
        for code in [
            URLError.Code.cannotConnectToHost, .timedOut, .networkConnectionLost,
            .notConnectedToInternet,
        ] {
            let none = Probe.result(forFailure: URLError(code))
            #expect(none.failureClass == .mayChangeByWaiting, "\(code)")
            #expect(!none.reachable)
            #expect(!none.authFailed)
            #expect(none.httpStatus == nil)
            #expect(none.detail?.isEmpty == false)
        }

        // A result that names no class, as a conformer other than the live
        // probe makes: a refusal is a token matter, anything else may change
        // by waiting, and a probe that reached the server has no class.
        #expect(
            ClusterEndpointProbeResult(reachable: false, authFailed: true).failureClass
                == .tokenRefused)
        #expect(
            ClusterEndpointProbeResult(reachable: false, detail: "x").failureClass
                == .mayChangeByWaiting)
        #expect(ClusterEndpointProbeResult(reachable: true).failureClass == nil)
    }

    /// The engine's sentence for a request from a peer that is not on
    /// loopback, where the server authenticates nothing. It is read from the
    /// engine's source, so that the test follows the engine's words.
    private static func enginesRefusalOfAPeerThatIsNotOnLoopback() throws -> String {
        let source = try String(
            contentsOf: URL(filePath: #filePath)
                .deletingLastPathComponent().deletingLastPathComponent()
                .deletingLastPathComponent()
                .appending(path: "Server/steerlab_server/api/app.py"),
            encoding: .utf8)
        let start = try #require(source.range(of: "_OPEN_INSTRUMENT_REFUSAL = (\n"))
        let rest = source[start.upperBound...]
        let end = try #require(rest.range(of: "\n)\n"))
        // Each line is one piece of the sentence, inside double quotes.
        return rest[..<end.lowerBound].split(separator: "\n")
            .map { String($0.trimmingCharacters(in: .whitespaces).dropFirst().dropLast()) }
            .joined()
    }

    /// The engine's own detail is tested for the token the probe sent, for
    /// the shape of a credential, and for a `NAME=` whose name looks like a
    /// secret. The third test passes over one kind of name there: a setting
    /// of the engine's own that is not a secret's
    /// (`HTTPClusterEndpointProbe.isAnEngineSettingThatIsNotASecret`), since
    /// the engine names its settings to say what to set. Its 403 for a peer
    /// that is not on loopback names `STEERLAB_AUTH_MODE=none`, and used to
    /// be answered as a bare "HTTP 403". A body that is not the engine's own
    /// keeps all three tests for every name.
    @Test func theEnginesOwnDetailIsQuotedWhereItNamesASetting() throws {
        typealias Probe = HTTPClusterEndpointProbe
        func refused(_ code: Int, _ body: String, token: String? = nil) -> String? {
            Probe.result(
                forFailure: ClusterClient.ClientError.badResponse(code, body), token: token
            ).detail
        }
        func own(_ detail: String) throws -> String {
            String(
                decoding: try JSONSerialization.data(withJSONObject: ["detail": detail]),
                as: UTF8.self)
        }

        let refusal = try Self.enginesRefusalOfAPeerThatIsNotOnLoopback()
        #expect(refusal.hasPrefix("refusing a non-loopback request: "))
        // What the third test catches in it.
        #expect(refusal.contains("STEERLAB_AUTH_MODE=none"))
        #expect(ClusterEnvironmentRenderer.holdsSecretLikeAssignment(refusal))
        #expect(!ClusterEnvironmentRenderer.looksLikeCredential(refusal))

        let answer = Probe.result(
            forFailure: ClusterClient.ClientError.badResponse(403, try own(refusal)),
            token: "opensesame")
        #expect(answer.failureClass == .answeredAsSomethingElse)
        #expect(answer.authFailed)
        // Quoted, and cut where every quote is cut.
        #expect(
            answer.detail
                == "HTTP 403: " + String(refusal.prefix(Probe.quotedBodyLimit)) + "…")
        #expect(answer.detail?.contains("(STEERLAB_AUTH_MODE=none)") == true)

        // The same words in a short detail, whatever the status.
        let short = "set STEERLAB_AUTH_MODE=token with STEERLAB_AUTH_TOKEN"
        for code in [403, 500, 503] {
            #expect(refused(code, try own(short)) == "HTTP \(code): \(short)")
        }
        // The engine's own detail still has the first two tests: the token
        // the probe sent, and the shape of a credential.
        #expect(refused(403, try own("\(short) (opensesame)"), token: "opensesame") == "HTTP 403")
        #expect(
            refused(403, try own("STEERLAB_AUTH_TOKEN=\(Self.secretToken)")) == "HTTP 403")
        #expect(refused(403, try own("send Authorization: Bearer abcdefgh")) == "HTTP 403")

        // The detail's shape is every FastAPI application's too, so the
        // third test passes over one kind of name alone: a setting of the
        // engine's own that is not a secret's. Any other name that looks
        // like a secret keeps the detail from being quoted, whatever its
        // value: another application's, one of the engine's that is a
        // secret's, and one that only holds the engine's prefix.
        for code in [403, 500, 503] {
            for held in [
                "could not connect: DB_PASSWORD=hunter2", "API_KEY=abc", "TOKEN=abc",
                "STEERLAB_AUTH_TOKEN=hunter2", "MY_STEERLAB_AUTH_MODE=none",
                "\(short), and DB_PASSWORD=hunter2",
            ] {
                #expect(refused(code, try own(held)) == "HTTP \(code)", "\(held)")
            }
        }
        // A setting of the engine's that says where a secret is kept is not
        // a secret's name, and is quoted.
        let kept = "set STEERLAB_AUTH_TOKEN_FILE=/etc/steerlab/token"
        #expect(refused(403, try own(kept)) == "HTTP 403: \(kept)")
        #expect(Probe.isAnEngineSettingThatIsNotASecret("STEERLAB_AUTH_MODE"))
        #expect(Probe.isAnEngineSettingThatIsNotASecret("STEERLAB_DOWNLOAD_CONCURRENCY"))
        #expect(!Probe.isAnEngineSettingThatIsNotASecret("STEERLAB_AUTH_TOKEN"))
        #expect(!Probe.isAnEngineSettingThatIsNotASecret("AUTH_MODE"))

        // A body that is not the engine's own keeps all three: the same
        // words as plain text, and as JSON with another key beside them.
        #expect(refused(403, short) == "HTTP 403")
        #expect(refused(403, #"{"detail": "\#(short)", "status": 403}"#) == "HTTP 403")
        #expect(refused(403, #"{"message": "\#(short)"}"#) == "HTTP 403")
    }

    /// A 2xx answer is the engine's description of itself only where it
    /// carries a `serverVersion` that is a string, which the engine has sent
    /// since its first tagged release. Every key of the description is
    /// optional to the decoder, so `{}` and any other application's JSON
    /// object used to prove the identity, and the site then read `ready`.
    /// Each is something else that answered. No socket is opened: the body
    /// goes through the decoder the client uses and the probe's own sorting.
    @Test func aTwoHundredIsTheEnginesDescriptionOnlyWhereItCarriesItsVersion() {
        typealias Probe = HTTPClusterEndpointProbe
        func answered(_ body: String) -> ClusterEndpointProbeResult {
            do {
                return Probe.result(
                    forDescription: try JSONDecoder().decode(
                        ClusterCapabilities.self, from: Data(body.utf8)))
            } catch {
                return Probe.result(forFailure: error)
            }
        }
        let others = [
            "{}",
            #"{"status": "ok"}"#,
            #"{"detail": "Not Found"}"#,
            // The engine's other keys, without the one it always sends.
            #"{"engine": "python-hf-transformers", "root": "/scratch/me/ws"}"#,
            #"{"runningEngineVersion": "steerlab-server 0.9.24+46bb4f9a"}"#,
            // The key with a value that is not a string.
            #"{"serverVersion": null}"#,
            #"{"serverVersion": 3}"#,
            #"{"serverVersion": {"major": 0}}"#,
            // JSON that is not an object, and a page.
            "[]",
            "<html><body>It works!</body></html>",
        ]
        for body in others {
            let other = answered(body)
            #expect(!other.reachable, "\(body)")
            #expect(other.failureClass == .answeredAsSomethingElse, "\(body)")
            #expect(!other.authFailed, "\(body)")
            #expect(other.serverBuild == nil, "\(body)")
            #expect(
                other.detail
                    == "an HTTP answer that is not a SteerLab server's description of "
                    + "itself",
                "\(body)")
        }

        // The engine's description, with the keys the probe reads.
        let engine = answered(
            #"""
            {"serverVersion": "0.9.24", "engine": "python-hf-transformers",
             "runningEngineVersion": "steerlab-server 0.9.24+46bb4f9a",
             "deployedBuildCommit": "46bb4f9a", "serverRole": "controller",
             "root": "/scratch/me/ws", "apiSchemaVersion": "2026-07-01"}
            """#)
        #expect(engine.reachable)
        #expect(engine.failureClass == nil)
        #expect(engine.serverBuild == "steerlab-server 0.9.24+46bb4f9a")
        #expect(engine.serverRole == "controller")
        #expect(engine.root == "/scratch/me/ws")
        #expect(engine.deployedBuild == "46bb4f9a")
        // The oldest shape that counts: the version, and nothing else.
        let oldest = answered(#"{"serverVersion": "0.9.0"}"#)
        #expect(oldest.reachable)
        #expect(oldest.serverBuild == "0.9.0")
    }

    /// The registration's answer for each class, on a site reached directly,
    /// with the live probe's own sorting of each error. A 502, a 504, and a
    /// gateway's 503 are the wait. The engine's own 503, a 403 with or
    /// without a token stored, and a host name that cannot be found are the
    /// failure, each with what answered.
    @Test func theRegistrationAnswersEachClassOfAProbeThatDidNotProveTheIdentity()
        async throws
    {
        typealias Probe = HTTPClusterEndpointProbe
        func site(
            _ name: String, _ error: any Error, storedToken: Bool = true
        ) throws -> Harness {
            let harness = try makeHarness(
                name, profile: Self.directProfile,
                endpoint: FakeEndpointProbe(
                    always: Probe.result(
                        forFailure: error, token: storedToken ? Self.secretToken : nil)))
            if storedToken {
                try harness.secrets.store(Self.secretToken, forKey: "127.0.0.1:8080")
            }
            return harness
        }
        func connect(_ harness: Harness) async throws -> ClusterLifecycleResult {
            try await harness.coordinator.ensure(
                siteReference: "test-cluster", target: .connected, permissions: [],
                entry: .connect)
        }
        let page = "<html><body>the server is starting</body></html>"
        let again = "Then run `steerlab-cli cluster connect --site test-cluster` again, "
            + "with any other option this invocation was given, which verifies the "
            + "endpoint again. A repeat before the cause is corrected fails the same way."

        // The wait: a gateway whose server is not there yet.
        let waits: [(String, any Error, String)] = [
            ("class-502", ClusterClient.ClientError.badResponse(502, "Bad Gateway"),
                "HTTP 502: Bad Gateway"),
            ("class-504", ClusterClient.ClientError.badResponse(504, "Gateway Timeout"),
                "HTTP 504: Gateway Timeout"),
            ("class-503-gateway", ClusterClient.ClientError.badResponse(503, page),
                "HTTP 503: \(page)"),
            // Another application's 503, in the shape the engine's has.
            ("class-503-other",
                ClusterClient.ClientError.badResponse(
                    503, #"{"detail": "Service Unavailable"}"#),
                "HTTP 503: Service Unavailable"),
            ("class-408", ClusterClient.ClientError.badResponse(408, "Request Timeout"),
                "HTTP 408: Request Timeout"),
            ("class-429", ClusterClient.ClientError.badResponse(429, "Too Many Requests"),
                "HTTP 429: Too Many Requests"),
        ]
        for (name, error, said) in waits {
            let harness = try site(name, error)
            let result = try await connect(harness)
            expectNoFailure(result, state: .degraded, exit: 13, step: .registerConnection)
            #expect(result.retryAfterSeconds == 15)
            #expect(
                result.message
                    == "the server at http://127.0.0.1:8080 did not answer (\(said)), and "
                    + "may still be starting")
        }

        // The failure: the engine's own 503, whose detail says what is not
        // configured.
        let engine = try site(
            "class-503-engine",
            ClusterClient.ClientError.badResponse(
                503, #"{"detail": "STEERLAB_AUTH_TOKEN is not configured"}"#))
        try expectFailed(
            try await connect(engine), engine, step: .registerConnection,
            code: "registerConnectionFailed",
            message: "the endpoint did not prove its identity (HTTP 503: "
                + "STEERLAB_AUTH_TOKEN is not configured) — an open port is not a "
                + "connection",
            repair: "Find out what answers at http://127.0.0.1:8080: look at "
                + "\(Self.lookAtADirectSite). " + again)

        // An answer that is not HTTP: something else answered, and a repeat
        // does not change it.
        let notHTTP = URLError(.cannotParseResponse)
        let other = try site("class-not-http", notHTTP)
        try expectFailed(
            try await connect(other), other, step: .registerConnection,
            code: "registerConnectionFailed",
            message: "the endpoint did not prove its identity (an answer that is not "
                + "HTTP: \(notHTTP.localizedDescription)) — an open port is not a "
                + "connection",
            repair: "Find out what answers at http://127.0.0.1:8080: look at "
                + "\(Self.lookAtADirectSite). " + again)

        // A 403 is not a token matter, with a token stored and without one:
        // the body is quoted, the token is not called rejected, and no one is
        // told to save a token.
        for stored in [true, false] {
            let harness = try site(
                "class-403-\(stored)",
                ClusterClient.ClientError.badResponse(
                    403, #"{"detail": "non-loopback Host header refused"}"#),
                storedToken: stored)
            let result = try await connect(harness)
            try expectFailed(
                result, harness, step: .registerConnection,
                code: "registerConnectionFailed",
                message: "the endpoint did not prove its identity (HTTP 403: non-loopback "
                    + "Host header refused) — an open port is not a connection",
                repair: "Find out what answers at http://127.0.0.1:8080: look at "
                    + "\(Self.lookAtADirectSite). " + again)
            #expect(!result.message.contains("rejected"))
            let repair = result.failure?.repairAction ?? ""
            #expect(!repair.contains("bearer token"))
        }

        // A host name that cannot be found: the URL, and waiting does not
        // change it.
        let unknown = URLError(.cannotFindHost)
        let host = try site("class-host", unknown)
        try expectFailed(
            try await connect(host), host, step: .registerConnection,
            code: "registerConnectionFailed",
            message: "the endpoint at http://127.0.0.1:8080 cannot be reached as it is "
                + "written (\(unknown.localizedDescription)), and waiting does not change "
                + "that",
            repair: "Look at the URL in the site profile, which `steerlab-cli cluster "
                + "sites show --site test-cluster` prints. The message says what is wrong "
                + "with it: a host name that cannot be found, or a secure connection or a "
                + "certificate that was not accepted. Correct the URL in the profile, or "
                + "the certificate of the server at it. " + again)

        // HTTP 401 is the token matter, as it was: with none stored a person
        // is needed, and with one stored it was refused.
        let unauthorized = ClusterClient.ClientError.badResponse(401, "no")
        let none = try site("class-401-none", unauthorized, storedToken: false)
        expectNoFailure(
            try await connect(none), state: .needsHumanAuthentication, exit: 10,
            step: .registerConnection)
        let wrong = try site("class-401-stored", unauthorized)
        #expect(
            try await connect(wrong).message
                == "the endpoint rejected the stored bearer token")
    }

    // MARK: A 403 is not a token matter in the observation or the plan either
    //
    // The registration already answered a 403 as something else that
    // answered. The observation still read it as a token that was rejected,
    // the plan's reason said so, and on an SSH site the registration then
    // read the token from the site again and replaced the stored one, before
    // it said that the endpoint had not proved its identity.

    /// The live probe's sorting of the engine's 403 for a Host header that is
    /// not on loopback, and of its 401.
    private static let forbidden = HTTPClusterEndpointProbe.result(
        forFailure: ClusterClient.ClientError.badResponse(
            403, #"{"detail": "non-loopback Host header refused"}"#))
    private static let unauthorized = HTTPClusterEndpointProbe.result(
        forFailure: ClusterClient.ClientError.badResponse(
            401, #"{"detail": "missing or invalid bearer token"}"#))

    /// The observation and the plan. A 403 is a server that answered
    /// (`serverHTTP` reads `authFailed`, and the forward is not asked for).
    /// The token layer stays as it was: `present` for a stored token, and
    /// `absent` for none. Only a 401 makes a stored token `rejected`.
    @Test func aRefusalThatIsNotAboutTheTokenLeavesTheTokenLayerAsItWas() async throws {
        func read(
            _ name: String, _ answer: ClusterEndpointProbeResult, storedToken: String?
        ) async throws -> ClusterLifecycleResult {
            let harness = try makeHarness(
                name, storedToken: storedToken, tunnel: .up(localPort: 8712),
                endpoint: FakeEndpointProbe(always: answer))
            await scriptHealthySite(harness)
            try seedControllerJob(harness)
            return try await harness.coordinator.plan(siteReference: "test-cluster")
        }
        func reason(
            _ result: ClusterLifecycleResult, _ step: ClusterLifecycleStep
        ) -> String {
            result.plan.transitions.first { $0.step == step }?.reason ?? ""
        }
        let notVerified = "the endpoint's identity is not verified; "
        let noRegistration = "; the site has no current saved registration"

        let stored = try await read("forbidden-stored", Self.forbidden, storedToken: "t")
        #expect(stored.observed.serverHTTP == .authFailed)
        #expect(stored.observed.bearerToken == .present)
        #expect(
            reason(stored, .registerConnection)
                == notVerified + "no bearer token has been accepted for this site"
                + noRegistration)
        #expect(
            reason(stored, .tunnelOpen)
                == "the forward on 127.0.0.1:8712 is up and the server answers behind it")

        let none = try await read("forbidden-none", Self.forbidden, storedToken: nil)
        #expect(none.observed.serverHTTP == .authFailed)
        #expect(none.observed.bearerToken == .absent)
        #expect(
            reason(none, .registerConnection)
                == notVerified + "no bearer token has been accepted for this site"
                + noRegistration)

        // A 401 for a token that was shown is the token that was rejected.
        let refused = try await read("unauthorized-stored", Self.unauthorized, storedToken: "t")
        #expect(refused.observed.serverHTTP == .authFailed)
        #expect(refused.observed.bearerToken == .rejected)
        #expect(
            reason(refused, .registerConnection)
                == notVerified + "the stored bearer token was rejected" + noRegistration)
        let asked = try await read("unauthorized-none", Self.unauthorized, storedToken: nil)
        #expect(asked.observed.bearerToken == .absent)

        // A site reached directly, with a token stored: the plan's reason
        // names the identity, and says nothing of the token.
        let direct = try makeHarness(
            "forbidden-direct", profile: Self.directProfile,
            endpoint: FakeEndpointProbe(always: Self.forbidden))
        try direct.secrets.store(Self.secretToken, forKey: "127.0.0.1:8080")
        let directPlan = try await direct.coordinator.plan(siteReference: "test-cluster")
        #expect(directPlan.observed.bearerToken == .present)
        #expect(
            reason(directPlan, .registerConnection)
                == "the endpoint's identity is not verified; the site has no current "
                + "saved registration")
    }

    /// The registration on an SSH site with a token stored. A 403 gives the
    /// failure with what answered, and the token is not read from the site
    /// again: the stored one is the one that was there. A 401 for the stored
    /// token is still what makes the step read the site's token again.
    @Test func aRefusalThatIsNotAboutTheTokenDoesNotReplaceTheStoredToken() async throws {
        let older = "sk-AN-OLDER-TOKEN-17"
        let harness = try makeHarness(
            "forbidden-registration", storedToken: older, tunnel: .up(localPort: 8712),
            endpoint: FakeEndpointProbe(always: Self.forbidden))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: [],
            entry: .connect)
        try expectFailed(
            result, harness, step: .registerConnection,
            code: "registerConnectionFailed",
            message: "the endpoint did not prove its identity (HTTP 403: non-loopback "
                + "Host header refused) — an open port is not a connection",
            repair: Self.findOutWhatAnswersBehindTheForward)
        #expect(await harness.shell.callCount(containing: ".steerlab-token") == 0)
        #expect(harness.secrets.token(forKey: "login.test:8080") == older)
        // The forward was up and a server answered behind it: it was not
        // opened again.
        #expect(harness.tunnel.openCount == 0)

        let refused = try makeHarness(
            "unauthorized-registration", storedToken: older, tunnel: .up(localPort: 8712),
            endpoint: FakeEndpointProbe(always: Self.unauthorized))
        await scriptHealthySite(refused)
        try seedControllerJob(refused)
        let again = try await refused.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: [],
            entry: .connect)
        #expect(again.message == "the endpoint rejected the stored bearer token")
        #expect(await refused.shell.callCount(containing: ".steerlab-token") == 1)
        #expect(refused.secrets.token(forKey: "login.test:8080") == Self.secretToken)
    }

    /// A site reached directly, whose server asks for a token.
    private static let directProfile = ClusterSiteProfile(
        name: "Test Cluster",
        transport: .direct(baseURL: URL(string: "http://127.0.0.1:8080")!),
        topology: .externalServer)

    /// What the answer says of the Keychain's own prompt.
    private static let theKeychainAsks =
        "macOS asks before a program other than the one that saved a token may read it, "
        + "with the Keychain's own prompt, and a person has to allow it"

    /// Where the Mac app takes a token for the site, as its menu labels it.
    private static let inTheApp =
        "in the Compute menu select “Test Cluster”, choose Edit “Test Cluster”… in the "
        + "same menu, enter the token in the “bearer token” field, and press Connect"

    /// A direct site whose server asks for a token, with none stored at all.
    /// There is no token for the server to have refused, and nothing changes
    /// by waiting: a person has to save the token where this command reads
    /// it. The answer is the state for an act only a person can take (exit
    /// 10), with no error and no interval. It used to be `planned`, exit 0,
    /// "repeat this", and a repeat answered the same for ever.
    @Test func anEndpointThatAsksForATokenWhereNoneIsStoredNeedsAPerson() async throws {
        for entry in [ClusterLifecycleCoordinator.Entry.ensure, .connect] {
            let harness = try makeHarness("direct-no-token", profile: Self.directProfile)
            #expect(harness.secrets.storedKeys.isEmpty)

            let result = try await harness.coordinator.ensure(
                siteReference: "test-cluster", target: .connected, permissions: [],
                entry: entry)
            expectNoFailure(
                result, state: .needsHumanAuthentication, exit: 10,
                step: .registerConnection)
            #expect(
                result.message
                    == "the server at http://127.0.0.1:8080 asks for a bearer token, and "
                    + "none is stored for this site on this Mac")
            // No token was refused: there was none to show.
            #expect(!result.message.contains("rejected"))
            // Nothing changes by waiting.
            #expect(result.retryAfterSeconds == nil)
            let again = entry == .ensure
                ? "steerlab-cli cluster ensure --site test-cluster --target connected"
                : "steerlab-cli cluster connect --site test-cluster"
            #expect(
                result.nextAction
                    == .init(
                        verb: entry == .ensure ? "cluster ensure" : "cluster connect",
                        requiresHuman: true,
                        detail: "Save the server's token for this site in the Mac app, "
                            + "which keeps it in the Keychain where this command reads "
                            + "it: \(Self.inTheApp). Pressing Connect also makes this "
                            + "server the app's active machine. Then run `\(again)` "
                            + "again from a terminal a person is at: "
                            + "\(Self.theKeychainAsks). This command line has no verb "
                            + "that stores a token."))
            #expect(!result.tokenAvailable)
            let record = try #require(
                harness.operationStore.records(forSite: "test-cluster")
                    .first { $0.operationID == result.operationID })
            #expect(record.failureCode == nil)
            #expect(record.repairAction == nil)
            #expect(record.state == .needsHumanAuthentication)
            #expect(
                record.steps.first { $0.step == .registerConnection }?.message
                    == result.message)
            // Nothing was read from a site, nothing was registered, and the
            // Terminal window for an SSH login was not opened: this is not
            // that act.
            #expect(await harness.shell.callCount(containing: ".steerlab-token") == 0)
            #expect(try harness.repository.site(id: "test-cluster")?.lastEndpoint == nil)
            #expect(harness.launcher.openCount == 0)
        }
    }

    /// The Keychain holds a token for the site and the read of it gave
    /// nothing. "None is stored" would not be true of that.
    @Test func aStoredTokenThatCouldNotBeReadIsNotCalledAbsent() async throws {
        let harness = try makeHarness("direct-unread-token", profile: Self.directProfile)
        try harness.secrets.store(Self.secretToken, forKey: "127.0.0.1:8080")
        harness.secrets.readsNothing = true

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: [])
        expectNoFailure(
            result, state: .needsHumanAuthentication, exit: 10, step: .registerConnection)
        #expect(
            result.message
                == "the server at http://127.0.0.1:8080 asks for a bearer token, and the "
                + "one stored for this site on this Mac could not be read from the Keychain")
        #expect(!result.message.contains("none is stored"))
        #expect(result.retryAfterSeconds == nil)
        #expect(
            result.nextAction
                == .init(
                    verb: "cluster ensure", requiresHuman: true,
                    detail: "Run `steerlab-cli cluster ensure --site test-cluster "
                        + "--target connected` again from a terminal a person is at, and "
                        + "allow the read when the Keychain asks: "
                        + "\(Self.theKeychainAsks). This command line has no verb that "
                        + "stores a token."))
        // Saving the token again in the app would not help: the new item
        // would be the app's again. The answer does not say to.
        let detail = result.nextAction?.detail ?? ""
        #expect(!detail.contains("Mac app"))
        #expect(!detail.contains("Compute menu"))
    }

    /// The name the answer tells a person to look for is the one the app's
    /// menu shows, which is the app entry's. For every record the registry
    /// loads the two are the same, because a record's name is its profile's.
    /// A record whose own name is its address (as an older store kept them)
    /// shows in the app under the profile's name, and that is the name the
    /// answer gives.
    @Test func theNameInTheAnswerIsTheOneTheAppsMenuShows() {
        let record = ClusterSiteRecord(
            id: "test-cluster", displayName: "127.0.0.1:8080",
            profile: Self.directProfile, createdAt: Date(timeIntervalSince1970: 900),
            updatedAt: Date(timeIntervalSince1970: 900))
        #expect(ClusterConnectionStore.entry(for: record).name == "Test Cluster")
        let stop = ClusterLifecycleCoordinator.tokenNeeded(
            site: record, endpoint: "http://127.0.0.1:8080", storedButUnread: false)
        let detail = stop.detail("steerlab-cli cluster connect --site test-cluster")
        #expect(detail.contains("select “Test Cluster”, choose Edit “Test Cluster”…"))
        #expect(!detail.contains("“127.0.0.1:8080”"))
    }

    /// The act the answer names is saving the token in the Mac app, and it
    /// is only true where the app saves under the key this command reads.
    /// The app's key for a saved machine is `tokenKey(forEntry:)`, of the
    /// entry it builds from the site's record. For a site reached directly
    /// both are the host and port of the URL in the profile, and for an SSH
    /// site both are the remote host and port.
    @Test func theMacAppSavesATokenUnderTheKeyTheCommandLineReads() throws {
        let profiles: [(ClusterSiteProfile, String)] = [
            (Self.directProfile, "127.0.0.1:8080"),
            (
                ClusterSiteProfile(
                    name: "Workstation",
                    transport: .direct(
                        baseURL: URL(string: "https://gpu.example.edu:8443/steerlab/")!),
                    topology: .externalServer),
                "gpu.example.edu:8443"
            ),
            (
                ClusterSiteProfile(
                    name: "No Port",
                    transport: .direct(baseURL: URL(string: "https://gpu.example.edu")!),
                    topology: .externalServer),
                "gpu.example.edu"
            ),
            (slurmProfile(), "login.test:8080"),
        ]
        for (index, (profile, key)) in profiles.enumerated() {
            let root = try temporaryDirectory("token-key-\(index)")
            let repository = ClusterSiteRepository(
                directory: root.appending(component: "cluster-sites"),
                legacyRegistryData: { nil })
            let record = try repository.upsert(profile: profile)
            // What the command line reads.
            #expect(record.tokenKey == key)
            // What the app's editor saves under, for the entry the app shows
            // for this record (`ClusterConnectionStore.setStoredToken`).
            let entry = ClusterConnectionStore.entry(for: record)
            #expect(ClusterConnectionStore.tokenKey(forEntry: entry) == record.tokenKey)
            // The name the answer tells a person to look for is that entry's.
            #expect(entry.name == profile.name)
        }
    }

    // MARK: A failure, then the cause removed

    /// Two invocations. The first fails at the push and says so. The cause
    /// is removed, and the second goes on from there, to the target.
    @Test func ensureGoesOnFromTheStepThatFailedOnceItsCauseIsRemoved() async throws {
        let harness = try makeHarness("failed-then-on")
        let deployed = try installVerifiablePayload(harness)
        await scriptSiteWithNoPayload(harness)
        try seedControllerJob(harness)
        await harness.shell.on("/usr/bin/rsync", exit: 23, lines: Self.rsyncSaid)

        let first = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        #expect(first.state == .failed)
        #expect(first.step == .pushCode)
        #expect(first.failure?.code == "pushCodeFailed")
        #expect(first.nextAction == nil)
        // Nothing above the push ran.
        #expect(await harness.shell.callCount(containing: "profile validate") == 0)
        #expect(harness.tunnel.openCount == 0)

        // The cause is removed: rsync goes through, and the site then holds
        // the payload this Mac pushed.
        await harness.shell.on("BUILD_COMMIT", exit: 0)
        await harness.shell.on(ClusterProvisioner.deploymentManifestFileName) { earlier in
            earlier.filter { $0.contains("/usr/bin/rsync") }.count >= 2
                ? ClusterShellResult(exitCode: 0, lines: [deployed])
                : ClusterShellResult(exitCode: 1)
        }
        // Registered last: the rsync command names the manifest too, and
        // must have its own answer.
        await harness.shell.on("/usr/bin/rsync", exit: 0)

        let second = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected, permissions: .allMutations)
        #expect(second.state == .ready)
        #expect(second.exitCode == 0)
        #expect(second.failure == nil)
        #expect(second.changed)
        #expect(await harness.shell.callCount(containing: "/usr/bin/rsync") == 2)
        #expect(await harness.shell.callCount(containing: "profile validate") == 1)
        #expect(harness.tunnel.openCount == 1)
        #expect(second.endpoint?.hasPrefix("http://127.0.0.1:") == true)
        // The failed record is closed, and is not taken for work in flight.
        let closed = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == first.operationID })
        #expect(closed.isTerminal)
        #expect(closed.failureCode == "pushCodeFailed")
    }

    // MARK: Idempotence

    @Test func repeatingEnsureAtReadyIsANoOp() async throws {
        let harness = try makeHarness(
            "warm", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        _ = try harness.repository.noteConnection(
            siteID: "test-cluster", endpoint: "http://127.0.0.1:8712",
            serverBuild: "steerlab-server 0.1.0+46bb4f9a")

        let first = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected,
            permissions: .allMutations)
        #expect(first.state == .ready)
        #expect(first.endpoint == "http://127.0.0.1:8712")
        #expect(first.tokenAvailable)
        #expect(first.tokenSource == "keychain")
        #expect(first.serverBuild == "steerlab-server 0.1.0+46bb4f9a")
        // The only step it needed was the read-only validate; nothing mutated.
        #expect(!first.changed)
        #expect(harness.tunnel.openCount == 0)
        #expect(await harness.shell.callCount(containing: "/usr/bin/rsync") == 0)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)

        let validateCalls = await harness.shell.callCount(containing: "profile validate")
        let second = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected,
            permissions: .allMutations)
        #expect(second.state == .ready)
        #expect(!second.changed)
        #expect(second.exitCode == 0)
        // The remembered validation means the second pass does not even
        // re-run the read-only remote check.
        #expect(await harness.shell.callCount(containing: "profile validate") == validateCalls)
        #expect(harness.tunnel.openCount == 0)
    }

    @Test func anExistingForwardIsAdoptedNotDuplicated() async throws {
        let harness = try makeHarness(
            "adopt", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        // The registry does not know the endpoint yet (the APP opened this
        // forward) — the CLI must register it, not open a second one.
        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected,
            permissions: .allMutations)
        #expect(result.state == .ready)
        #expect(harness.tunnel.openCount == 0)
        let stored = try #require(try harness.repository.site(id: "test-cluster"))
        #expect(stored.lastEndpoint == "http://127.0.0.1:8712")
        #expect(stored.lastServerBuild == "steerlab-server 0.1.0+46bb4f9a")
    }

    // MARK: Interprocess exclusion

    @Test func aSecondCallerObservesTheRunningOperationInsteadOfDuplicatingIt()
        async throws
    {
        let harness = try makeHarness("locked")
        await scriptHealthySite(harness)
        // Another process holds the site lock and has a record in flight:
        // `running`, as an `ensure` keeps its record until it ends.
        let lock = try #require(try harness.operationStore.acquireLock(siteID: "test-cluster"))
        defer { lock.release() }
        var running = ClusterOperationRecord(
            operationID: "op-other", siteID: "test-cluster", siteProfileHash: "h",
            target: .connected, state: .running)
        running.controllerJobID = "4242"
        try harness.operationStore.save(running)

        await #expect(throws: ClusterLifecycleError.self) {
            _ = try await harness.coordinator.ensure(
                siteReference: "test-cluster", target: .connected,
                permissions: .allMutations)
        }
        do {
            _ = try await harness.coordinator.ensure(
                siteReference: "test-cluster", target: .connected,
                permissions: .allMutations)
            Issue.record("a second caller must refuse rather than duplicate")
        } catch let error as ClusterLifecycleError {
            #expect(error.code == "operationInProgress")
            #expect(error.errorDescription?.contains("op-other") == true)
        }
        // Nothing was mutated by the refused caller.
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
        #expect(await harness.shell.callCount(containing: "/usr/bin/rsync") == 0)

        // Read-only inspection is ALWAYS allowed, lock or no lock.
        let observed = try await harness.coordinator.status(siteReference: "test-cluster")
        #expect(observed.controlMaster == .alive)
    }

    // MARK: Secrets

    @Test func noSecretReachesAnyRecordResultOrRegistryByte() async throws {
        let harness = try makeHarness("secrets", tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)

        let result = try await harness.coordinator.ensure(
            siteReference: "test-cluster", target: .connected,
            permissions: .allMutations)
        #expect(result.state == .ready)
        // The token WAS imported (that is the point of the step)…
        #expect(harness.secrets.token(forKey: "login.test:8080") == Self.secretToken)
        #expect(result.tokenAvailable)

        // …and appears in NOTHING else. Every produced byte is searched.
        var haystacks: [String] = [
            result.message, result.operationID, result.endpoint ?? "",
            result.tokenSource ?? "", result.serverBuild ?? "",
            result.nextAction?.detail ?? "",
        ]
        haystacks += result.observed.layerSummaries.map { "\($0.layer)=\($0.state)" }
        haystacks += result.plan.transitions.map(\.reason)
        for record in harness.operationStore.records(forSite: "test-cluster") {
            haystacks += record.transcript
            haystacks += record.steps.map(\.message)
            haystacks += [record.tokenSource ?? "", record.repairAction ?? ""]
        }
        // Plus the raw files, which is the assertion that actually matters.
        haystacks += Self.allFileContents(under: harness.root)
        for haystack in haystacks {
            #expect(
                !haystack.contains(Self.secretToken),
                "token material leaked into: \(haystack.prefix(200))")
        }
        // And the record does say the token is available, by presence only.
        let record = try #require(harness.operationStore.latestRecord(forSite: "test-cluster"))
        #expect(record.tokenAvailable)
        #expect(record.tokenSource == "keychain")
    }

    // MARK: Unknown site

    @Test func anUnknownSiteRefusesWithAStableCode() async throws {
        let harness = try makeHarness("unknown-site")
        do {
            _ = try await harness.coordinator.ensure(siteReference: "nope")
            Issue.record("expected a refusal")
        } catch let error as ClusterLifecycleError {
            #expect(error.code == "unknownSite")
        }
    }
}
