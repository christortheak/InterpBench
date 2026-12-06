import Foundation
import Testing

@testable import ExperimentKit

// =============================================================================
// A small harness for the tests of public issues #19 and #20: what `cluster`
// verbs put in their JSON envelope. Everything is a fake — no ssh, no socket,
// no Keychain — and the site is fictional.
// =============================================================================

/// A shell whose answers are scripted by a word the command contains. The
/// rule added last wins, so a test can replace one answer of a healthy site.
actor ScriptedClusterShell: ClusterShellRunner {
    /// A controller job's error file is there and empty until a test
    /// scripts it: the tests of `controller logs` that are about the log
    /// say nothing of the file beside it.
    private var rules: [(needle: String, result: ClusterShellResult)] = [
        (controllerErrorFileNeedle,
            ClusterShellResult(exitCode: 0, lines: controllerLogAnswer([])))
    ]
    private var calls: [[String]] = []

    func on(_ needle: String, exit: Int32 = 0, lines: [String] = []) {
        rules.insert((needle, ClusterShellResult(exitCode: exit, lines: lines)), at: 0)
    }

    func run(_ argv: [String]) async -> ClusterShellResult {
        calls.append(argv)
        let joined = argv.joined(separator: " ")
        for rule in rules where joined.contains(rule.needle) { return rule.result }
        return ClusterShellResult(exitCode: 1)
    }

    func joinedCalls() -> [String] { calls.map { $0.joined(separator: " ") } }
}

private final class StubSecrets: ClusterSecretStore, @unchecked Sendable {
    // @unchecked Sendable: written before the runner starts and read after.
    private var storage: [String: String] = [:]
    func token(forKey key: String) -> String? { storage[key] }
    func hasToken(forKey key: String) -> Bool { storage[key] != nil }
    func store(_ token: String, forKey key: String) throws { storage[key] = token }
    func removeToken(forKey key: String) { storage[key] = nil }
}

private struct StubProbe: ClusterEndpointProbe {
    func probe(baseURL: URL, token: String?) async -> ClusterEndpointProbeResult {
        ClusterEndpointProbeResult(reachable: false, detail: "not probed in this test")
    }
}

private struct StubTunnel: ClusterTunnelControlling {
    func observe(
        site: ClusterSiteProfile, persistedPort: Int?, targetHost: String?
    ) async -> ClusterTunnelObservation { .absent }

    func open(
        site: ClusterSiteProfile, targetHost: String, persistedPort: Int?
    ) async -> ClusterTunnelOpenOutcome {
        ClusterTunnelOpenOutcome(
            observation: .absent, message: "not opened in this test",
            forwardIdentity: nil, changed: false)
    }

    func close(
        site: ClusterSiteProfile, localPort: Int, targetHost: String
    ) async -> String? { nil }
}

private struct StubLauncher: ClusterAuthenticationLauncher {
    func authenticationCommand(for site: ClusterSiteProfile) -> String? {
        ClusterTunnel.authenticationCommand(for: site)
    }
    func openAuthenticationTerminal(for site: ClusterSiteProfile) async -> Bool { false }
}

/// What `cluster controller logs` reads from a site for a log that holds
/// `log`: the lines between the two markers, each with the prefix the site
/// puts on a line of the log, as the marked command prints them. A log that
/// ends with a newline, as a log does, leaves one empty line with no prefix
/// before the end marker.
/// A word only the command that reads a controller job's log holds, and one
/// only the command that reads its error file holds. Both commands are a
/// `tail`, so a rule under that word would answer both.
let controllerLogNeedle = ".out"
let controllerErrorFileNeedle = ".err"

func controllerLogAnswer(_ log: [String], endsWithNewline: Bool = true) -> [String] {
    ["", ClusterCLIRunner.logBeginMarker]
        + log.map { ClusterCLIRunner.logLinePrefix + $0 }
        + (endsWithNewline || log.isEmpty ? [""] : [])
        + [ClusterCLIRunner.logEndMarker]
}

/// What `cluster controller logs` reads from a site for a file that is not
/// there: the absent marker between the two markers, as the marked command
/// prints it, with the exit code zero.
func controllerFileAbsentAnswer() -> [String] {
    [
        "", ClusterCLIRunner.logBeginMarker, ClusterCLIRunner.logAbsentMarker, "",
        ClusterCLIRunner.logEndMarker,
    ]
}

/// A log stream that delivers its lines and ends, counting how often it ran.
final class CountingLogStreamer: ClusterLogStreamer, @unchecked Sendable {
    // @unchecked Sendable: the count is read after the one call returns.
    private(set) var streamCount = 0
    let lines: [String]

    init(lines: [String] = ["first line", "second line"]) { self.lines = lines }

    func stream(
        _ argv: [String], onLine: @escaping @Sendable (String) -> Void
    ) async -> ClusterShellResult {
        streamCount += 1
        for line in lines { onLine(line) }
        return ClusterShellResult(exitCode: 0, lines: lines)
    }
}

/// Collects what a verb sends to `emit`.
final class EmittedLines: @unchecked Sendable {
    // @unchecked Sendable: appended from the one task the runner emits on.
    private(set) var lines: [String] = []
    func record(_ line: String) { lines.append(line) }
}

struct ClusterJSONHarness {
    static let siteID = "example-cluster"

    var runner: ClusterCLIRunner
    var shell: ScriptedClusterShell
    var streamer: CountingLogStreamer
    var operationStore: ClusterOperationStore
    var payloadRoot: URL

    /// A fictional Slurm site with a controller job, saved in a registry of
    /// its own under the temporary directory. With `legacyRegistry`, the
    /// registry starts empty beside an older store holding those bytes, which
    /// the first verb to run absorbs.
    static func make(
        _ name: String, legacyRegistry: Data? = nil,
        site: ClusterSiteProfile = exampleSite
    ) throws -> ClusterJSONHarness {
        let root = FileManager.default.temporaryDirectory
            .appending(components: "steerlab-cluster-json", "\(name)-\(UUID().uuidString)")
        let payloadRoot = root.appending(component: "payload")
        try FileManager.default.createDirectory(
            at: payloadRoot, withIntermediateDirectories: true)
        try Data(manifest.utf8).write(
            to: payloadRoot.appending(
                component: ClusterProvisioner.deploymentManifestFileName))

        let repository = ClusterSiteRepository(
            directory: root.appending(component: "cluster-sites"),
            legacyRegistryData: { legacyRegistry })
        if legacyRegistry == nil {
            _ = try repository.upsert(profile: site)
        }
        let operationStore = ClusterOperationStore(
            rootDirectory: root.appending(component: "cluster-operations"))
        let shell = ScriptedClusterShell()
        let streamer = CountingLogStreamer()
        let runner = ClusterCLIRunner(
            repository: repository, operationStore: operationStore, shell: shell,
            secrets: StubSecrets(), tunnel: StubTunnel(), endpointProbe: StubProbe(),
            authenticationLauncher: StubLauncher(), logStreamer: streamer,
            now: { Date(timeIntervalSince1970: 1_000) },
            bootstrapPollDelay: .zero, bootstrapPollLimit: 3)
        return ClusterJSONHarness(
            runner: runner, shell: shell, streamer: streamer,
            operationStore: operationStore, payloadRoot: payloadRoot)
    }

    static var exampleSite: ClusterSiteProfile {
        ClusterSiteProfile(
            name: "Example Cluster",
            transport: .ssh(
                host: "login.example.edu", proxyJump: nil, remotePort: 8080,
                vpnExpected: false),
            topology: .daemonInJob,
            scheduler: .slurm(
                ClusterSiteProfile.SlurmSiteData(
                    partitions: [.init(name: "batch", maxWalltimeHours: 168)],
                    defaultPartition: "batch")),
            constraints: ClusterSiteProfile.SiteConstraints(
                storageRoots: ["workspace": "/scratch/researcher/ws"]))
    }

    private static let manifest = #"{"schemaVersion":1,"files":[]}"#

    /// Everything below the validation rung answers as a site in good order:
    /// a live session, the deployed payload this Mac would push, and a
    /// bootstrapped environment.
    func scriptSiteUpToValidation() async {
        await shell.on("-O check", exit: 0)
        await shell.on("ConnectTimeout", exit: 0)
        await shell.on(
            ClusterProvisioner.deploymentManifestFileName, exit: 0,
            lines: [Self.manifest])
        await shell.on(
            "STEERLAB_PREFIX", exit: 0, lines: ["/home/someone/envs/steerlab"])
    }

    /// Script what `steerlab-server profile validate --json` prints.
    func scriptValidation(exit: Int32, lines: [String]) async {
        await shell.on("profile validate", exit: exit, lines: lines)
    }

    func recordControllerJob(_ jobID: String = "4242") throws {
        var record = ClusterOperationRecord(
            operationID: "op-seed", siteID: Self.siteID, siteProfileHash: "seed",
            target: .controllerRunning, state: .pending,
            startedAt: Date(timeIntervalSince1970: 900))
        record.controllerJobID = jobID
        try operationStore.save(record)
    }

    func invocation(
        _ verb: ClusterCLIVerb, target: ClusterLifecycleTarget = .connected,
        permissions: ClusterLifecyclePermissions = [], json: Bool = false,
        refresh: Bool = false, redact: Bool = false, follow: Bool = false
    ) -> ClusterCLIInvocation {
        var overrides = ClusterCLIOverrides()
        overrides.localPayloadPath = payloadRoot.path
        overrides.bootstrapPartition = "batch"
        return ClusterCLIInvocation(
            verb: verb, siteReference: Self.siteID, target: target,
            permissions: permissions, json: json, refresh: refresh, redact: redact,
            follow: follow, overrides: overrides)
    }

    /// The envelope as the document a caller parses.
    static func document(_ envelope: ClusterCLIEnvelope) throws -> [String: Any] {
        try #require(
            try JSONSerialization.jsonObject(with: Data(try envelope.jsonText().utf8))
                as? [String: Any])
    }
}
