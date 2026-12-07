import Foundation
import Testing

@testable import ExperimentKit

// =============================================================================
// The `cluster` CLI surface (CLUSTER-CLI-LIFECYCLE-PLAN Phase C).
//
// The plan's Phase C acceptance gate is that a coding agent can determine the
// exact next action from JSON alone, including human-auth, approval, pending,
// repairable, and ready states. Everything here runs against fakes — no ssh, no
// sockets, no Keychain, no process spawn — because the parsing and
// serialization deliberately live in ExperimentKit rather than in the binary.
// =============================================================================

// MARK: - Fakes

private actor FakeCLIShell: ClusterShellRunner {
    private struct Rule {
        var match: @Sendable ([String]) -> Bool
        /// The answer, given the commands that ran before this one.
        var answer: @Sendable ([String]) -> ClusterShellResult
    }

    private var rules: [Rule] = []
    private var calls: [[String]] = []

    func on(_ needle: String, exit: Int32 = 0, lines: [String] = []) {
        let result = ClusterShellResult(exitCode: exit, lines: lines)
        on(needle) { _ in result }
    }

    /// A rule whose answer depends on what ran before it (each earlier
    /// command as one string).
    func on(
        _ needle: String, answer: @escaping @Sendable (_ earlier: [String]) -> ClusterShellResult
    ) {
        rules.insert(
            Rule(match: { $0.joined(separator: " ").contains(needle) }, answer: answer),
            at: 0)
    }

    func run(_ argv: [String]) async -> ClusterShellResult {
        let earlier = calls.map { $0.joined(separator: " ") }
        calls.append(argv)
        for rule in rules where rule.match(argv) { return rule.answer(earlier) }
        return ClusterShellResult(exitCode: 1)
    }

    func joinedCalls() -> [String] { calls.map { $0.joined(separator: " ") } }
    func callCount(containing needle: String) -> Int {
        calls.filter { $0.joined(separator: " ").contains(needle) }.count
    }
}

/// Holds a KNOWN token so every redaction assertion has something to hunt for.
private final class FakeCLISecrets: ClusterSecretStore, @unchecked Sendable {
    // @unchecked Sendable is justified: mutated only from the serialized test
    // body and one task chain, and it never escapes a test.
    private var storage: [String: String]
    /// The two reads are counted SEPARATELY so a presence claim that secretly
    /// reads the value is a failing assertion, not a silent regression: on the
    /// real Keychain the data read is the one that raises a password prompt.
    private(set) var dataReadCount = 0
    private(set) var presenceReadCount = 0
    /// What the store says when it will not take a token: a locked keychain.
    var refusesToStore: String?

    struct Refusal: LocalizedError {
        var errorDescription: String?
    }

    init(_ storage: [String: String] = [:]) { self.storage = storage }
    func token(forKey key: String) -> String? {
        dataReadCount += 1
        return storage[key]
    }
    func hasToken(forKey key: String) -> Bool {
        presenceReadCount += 1
        return storage[key] != nil
    }
    func store(_ token: String, forKey key: String) throws {
        if let refusesToStore { throw Refusal(errorDescription: refusesToStore) }
        storage[key] = token
    }
    func removeToken(forKey key: String) { storage[key] = nil }
}

private struct FakeCLIProbe: ClusterEndpointProbe {
    var reachable = true
    var mismatch = false
    /// The server answers, and accepts no token it is shown.
    var rejectsEveryToken = false
    var build: String? = "steerlab-server 0.1.0+46bb4f9a"
    /// Shown a token, something answers over HTTP that is not this server in
    /// working order, and this is what it said.
    var answersAsSomethingElse: String?
    /// The whole answer, whatever is shown: one the live probe's own sorting
    /// made.
    var always: ClusterEndpointProbeResult?

    func probe(baseURL: URL, token: String?) async -> ClusterEndpointProbeResult {
        if let always { return always }
        if mismatch {
            return ClusterEndpointProbeResult(
                reachable: false, detail: "identity mismatch")
        }
        guard token != nil, !rejectsEveryToken else {
            return ClusterEndpointProbeResult(reachable: false, authFailed: true)
        }
        if let answersAsSomethingElse {
            return ClusterEndpointProbeResult(
                reachable: false, detail: answersAsSomethingElse,
                failure: .answeredAsSomethingElse)
        }
        guard reachable else {
            return ClusterEndpointProbeResult(reachable: false, detail: "no answer")
        }
        return ClusterEndpointProbeResult(
            reachable: true, serverBuild: build, serverRole: "controller",
            root: "/scratch/me/ws")
    }
}

private final class FakeCLITunnel: ClusterTunnelControlling, @unchecked Sendable {
    var observation: ClusterTunnelObservation
    private(set) var openCount = 0
    private(set) var closeCount = 0
    /// What `open` answers when the forward cannot be opened. Nil: it opens.
    var cannotOpen: ClusterTunnelOpenOutcome?
    /// What `close` answers when the listener is still there. Nil: it closes.
    var cannotClose: String?

    init(observation: ClusterTunnelObservation = .absent) {
        self.observation = observation
    }

    func observe(
        site: ClusterSiteProfile, persistedPort: Int?, targetHost: String?
    ) async -> ClusterTunnelObservation { observation }

    func open(
        site: ClusterSiteProfile, targetHost: String, persistedPort: Int?
    ) async -> ClusterTunnelOpenOutcome {
        openCount += 1
        if let cannotOpen { return cannotOpen }
        let port = persistedPort ?? 8712
        observation = .up(localPort: port)
        return ClusterTunnelOpenOutcome(
            observation: observation, message: "forward installed",
            forwardIdentity: "fake://\(targetHost):\(port)", changed: true)
    }

    func close(
        site: ClusterSiteProfile, localPort: Int, targetHost: String
    ) async -> String? {
        closeCount += 1
        if let cannotClose { return cannotClose }
        observation = .absent
        return nil
    }
}

private final class FakeCLILauncher: ClusterAuthenticationLauncher, @unchecked Sendable {
    private(set) var openCount = 0
    func authenticationCommand(for site: ClusterSiteProfile) -> String? {
        ClusterTunnel.authenticationCommand(for: site)
    }
    func openAuthenticationTerminal(for site: ClusterSiteProfile) async -> Bool {
        openCount += 1
        return true
    }
}

private final class FakeCLILogStreamer: ClusterLogStreamer, @unchecked Sendable {
    var lines: [String] = ["controller up", "listening"]
    private(set) var streamCount = 0

    func stream(
        _ argv: [String], onLine: @escaping @Sendable (String) -> Void
    ) async -> ClusterShellResult {
        streamCount += 1
        for line in lines { onLine(line) }
        return ClusterShellResult(exitCode: 0, lines: lines)
    }
}

// MARK: - Parsing

/// Flag parsing is a CONTRACT, not a convenience: an agent that mistypes a
/// permission flag must be refused loudly rather than quietly denied the
/// mutation it asked for.
struct ClusterCLIParsingTests {

    @Test func everyLifecycleTargetParsesInBothSpellings() throws {
        for target in ClusterLifecycleTarget.allCases {
            let kebab = try ClusterCLIParser.parse(
                ["ensure", "--site", "s", "--target", target.cliName])
            #expect(kebab.target == target)
            let camel = try ClusterCLIParser.parse(
                ["ensure", "--site", "s", "--target", target.rawValue])
            #expect(camel.target == target)
        }
    }

    @Test func aBadTargetIsAUsageErrorNamingTheLadder() throws {
        do {
            _ = try ClusterCLIParser.parse(
                ["ensure", "--site", "s", "--target", "sideways"])
            Issue.record("expected a refusal")
        } catch let error as ClusterCLIError {
            #expect(error.code == "invalidTarget")
            #expect(error.exitCode == 64)
            #expect(error.repairAction.contains("controller-running"))
        }
    }

    @Test func theDefaultTargetIsConnected() throws {
        #expect(try ClusterCLIParser.parse(["ensure", "--site", "s"]).target == .connected)
        #expect(try ClusterCLIParser.parse(["plan", "--site", "s"]).target == .connected)
    }

    @Test func eachMutationHasItsOwnFlagAndNoneIsImplied() throws {
        let none = try ClusterCLIParser.parse(["ensure", "--site", "s"])
        #expect(none.permissions.isEmpty)

        let push = try ClusterCLIParser.parse(["ensure", "--site", "s", "--allow-push"])
        #expect(push.permissions == .push)

        let all = try ClusterCLIParser.parse([
            "ensure", "--site", "s", "--allow-push", "--allow-bootstrap",
            "--allow-controller-start",
        ])
        #expect(all.permissions == .allMutations)
        // Opening the Terminal is separately authorized — every MUTATION
        // permission is not the same as permission to open a window (§4.3).
        #expect(!all.permissions.contains(.openAuthTerminal))

        // The plan spells it without `--allow-`; the derived spelling is
        // accepted too so the vocabulary's own `flags` rendering is never a
        // dead end.
        for spelling in ["--open-auth-terminal", "--allow-open-auth-terminal"] {
            let parsed = try ClusterCLIParser.parse(["ensure", "--site", "s", spelling])
            #expect(parsed.permissions == .openAuthTerminal)
        }
    }

    /// §2.3: `ensure` REQUIRES `--allow-controller-start`, and the documented
    /// escape from a payload-gate refusal sends a runner to the granular verb.
    /// Exiting 64 there on the flag they were just told to pass is a papercut
    /// on the one path that exists for people already stuck — so the granular
    /// verb accepts it and ignores it, and its help says so.
    @Test func controllerStartToleratesTheEnsurePermissionFlag() throws {
        let parsed = try ClusterCLIParser.parse([
            "controller", "start", "--site", "s", "--allow-controller-start",
        ])
        #expect(parsed.verb == .controllerStart)
        #expect(parsed.siteReference == "s")
        let help = ClusterCLIVerb.controllerStart.helpText
        #expect(help.contains("--allow-controller-start"))
        #expect(help.contains("Accepted and ignored"))
    }

    @Test func anUnknownVerbOrFlagIsAUsageErrorWithARepairAction() throws {
        for arguments in [["bogus"], ["sites"], ["--site", "s"]] {
            do {
                _ = try ClusterCLIParser.parse(arguments)
                Issue.record("expected a refusal for \(arguments)")
            } catch let error as ClusterCLIError {
                #expect(error.code == "unknownVerb")
                #expect(error.exitCode == 64)
            }
        }
        do {
            _ = try ClusterCLIParser.parse(["ensure", "--site", "s", "--allow-everything"])
            Issue.record("expected a refusal")
        } catch let error as ClusterCLIError {
            #expect(error.code == "unknownFlag")
            #expect(error.exitCode == 64)
        }
        // A flag that belongs to ANOTHER verb is still unknown here — silently
        // ignoring it would let `status --follow` look like it did something.
        do {
            _ = try ClusterCLIParser.parse(["status", "--site", "s", "--follow"])
            Issue.record("expected a refusal")
        } catch let error as ClusterCLIError {
            #expect(error.code == "unknownFlag")
        }
    }

    @Test func requiredArgumentsAreEnforcedBeforeAnythingRuns() throws {
        func expect(_ arguments: [String], code: String) {
            do {
                _ = try ClusterCLIParser.parse(arguments)
                Issue.record("expected a refusal for \(arguments)")
            } catch let error as ClusterCLIError {
                #expect(error.code == code, "\(arguments) gave \(error.code)")
                #expect(error.exitCode == 64)
            } catch {
                Issue.record("unexpected error \(error)")
            }
        }
        expect(["status"], code: "missingSite")
        expect(["sites", "export", "--site", "s"], code: "missingArgument")
        expect(["sites", "import"], code: "missingArgument")
        expect(["bootstrap", "apply", "--site", "s"], code: "missingArgument")
        expect(["controller", "adopt", "--site", "s"], code: "missingArgument")
        expect(["ensure", "--site"], code: "missingFlagValue")
        // The two registry-wide verbs are exempt.
        #expect(try ClusterCLIParser.parse(["sites", "list"]).siteReference == nil)
        // Every controller verb that READS a job may name one; only `start`,
        // which mints one, may not.
        for verb in ["status", "logs", "stop", "adopt"] {
            let parsed = try ClusterCLIParser.parse(
                ["controller", verb, "--site", "s", "--job-id", "4242"])
            #expect(parsed.jobID == "4242")
        }
        expect(
            ["controller", "start", "--site", "s", "--job-id", "1"],
            code: "unknownFlag")
    }

    @Test func twoWordVerbsAreNeverShadowedByTheirFirstWord() throws {
        #expect(try ClusterCLIParser.parse(["sites", "list"]).verb == .sitesList)
        #expect(
            try ClusterCLIParser.parse(["controller", "adopt", "--site", "s",
                                        "--job-id", "1"]).verb == .controllerAdopt)
        #expect(try ClusterCLIParser.parse(["status", "--site", "s"]).verb == .status)
    }

    @Test func provisioningOverridesLayerOntoTheSitesOwnDefaults() throws {
        let parsed = try ClusterCLIParser.parse([
            "push", "--site", "s", "--remote-repo", "/scratch/me/steerlab",
            "--squeue", "gsqueue",
        ])
        #expect(parsed.overrides.remoteRepoPath == "/scratch/me/steerlab")
        let profile = ClusterSiteProfile(
            name: "T",
            transport: .ssh(host: "h", proxyJump: nil, remotePort: 8080, vpnExpected: false),
            topology: .daemonInJob)
        let configuration = parsed.overrides.resolved(for: profile)
        #expect(configuration.remoteRepoPath == "/scratch/me/steerlab")
        #expect(configuration.squeueCommand == "gsqueue")
        // Unset overrides keep the site's defaults rather than blanking them.
        #expect(configuration.bootstrapJobCPUs == 4)
    }

    /// **WP5 Step 7 — materialization is the default, and opting out has to be
    /// typed.** A caller who says nothing installs the environment rendered
    /// from the site profile; `--no-materialize-env` is the one spelling of
    /// "let bootstrap.sh synthesize its own", and `--materialize-env` survives
    /// as an explicit way to name the default (Step 6 scripts keep working).
    @Test func materializeEnvIsTheDefaultAndOptingOutMustBeTyped() throws {
        let profile = ClusterSiteProfile(
            name: "T",
            transport: .ssh(host: "h", proxyJump: nil, remotePort: 8080, vpnExpected: false),
            topology: .daemonInJob)

        let plain = try ClusterCLIParser.parse(["bootstrap", "plan", "--site", "s"])
        #expect(plain.overrides.materializeEnvironmentFile == nil)
        #expect(plain.overrides.resolved(for: profile).materializeEnvironmentFile == true)

        let opted = try ClusterCLIParser.parse([
            "bootstrap", "plan", "--site", "s", "--materialize-env",
        ])
        #expect(opted.overrides.materializeEnvironmentFile == true)
        #expect(opted.overrides.resolved(for: profile).materializeEnvironmentFile == true)

        let refused = try ClusterCLIParser.parse([
            "bootstrap", "plan", "--site", "s", "--no-materialize-env",
        ])
        #expect(refused.overrides.materializeEnvironmentFile == false)
        #expect(refused.overrides.resolved(for: profile).materializeEnvironmentFile == false)

        // A verb that runs no remote command rejects both spellings rather than
        // ignoring them — `preview` renders the SAVED profile and has no
        // bootstrap to gate.
        #expect(throws: ClusterCLIError.self) {
            try ClusterCLIParser.parse(["preview", "--site", "s", "--materialize-env"])
        }
        #expect(throws: ClusterCLIError.self) {
            try ClusterCLIParser.parse(["preview", "--site", "s", "--no-materialize-env"])
        }
        #expect(throws: ClusterCLIError.self) {
            try ClusterCLIParser.parse(["sites", "list", "--no-materialize-env"])
        }
    }

    // MARK: preview (WP5 §3.3)

    @Test func previewParsesEveryJobClassInBothSpellings() throws {
        // No --job-class previews every class; the runner turns nil into
        // `allCases`, which is what the committed header golden covers.
        #expect(try ClusterCLIParser.parse(["preview", "--site", "s"]).jobClass == nil)
        for jobClass in ClusterEnvironmentRenderer.JobClass.allCases {
            for spelling in [jobClass.rawValue, jobClass.cliName, jobClass.cliName.uppercased()] {
                let parsed = try ClusterCLIParser.parse(
                    ["preview", "--site", "s", "--job-class", spelling])
                #expect(parsed.jobClass == jobClass, "\(spelling) did not parse")
            }
        }
        #expect(try ClusterCLIParser.parse(["preview", "--site", "s", "--json"]).json)
        // Reading what will run is never a mutation: the runner may skip the
        // per-site lock for it.
        #expect(ClusterCLIVerb.preview.isReadOnly)
    }

    @Test func aBadJobClassIsAUsageErrorNamingTheClasses() throws {
        do {
            _ = try ClusterCLIParser.parse(
                ["preview", "--site", "s", "--job-class", "sideways"])
            Issue.record("expected a refusal")
        } catch let error as ClusterCLIError {
            #expect(error.code == "invalidJobClass")
            #expect(error.exitCode == 64)
            #expect(error.repairAction.contains("gpu-session"))
            #expect(error.repairAction.contains("study"))
        }
    }

    @Test func previewRefusesAProvisioningOverrideAndRequiresASite() throws {
        // It renders the SAVED profile, so an override would show an
        // environment the stored site does not imply.
        do {
            _ = try ClusterCLIParser.parse(
                ["preview", "--site", "s", "--env-prefix", "/tmp/x"])
            Issue.record("expected a refusal")
        } catch let error as ClusterCLIError {
            #expect(error.code == "unknownFlag")
        }
        do {
            _ = try ClusterCLIParser.parse(["preview"])
            Issue.record("expected a refusal")
        } catch let error as ClusterCLIError {
            #expect(error.code == "missingSite")
        }
    }

    @Test func theWatchVerbIsAbsentFromThisCut() {
        // §0.3: polling ensure/status with retryAfterSeconds IS the v1
        // contract. If `watch` ever lands, this test should be the thing that
        // makes someone decide deliberately.
        #expect(ClusterCLIVerb(rawValue: "watch") == nil)
    }

    @Test func siteAndURLAreMutuallyExclusive() throws {
        #expect(
            try ClusterRemoteSiteResolver.choose(site: "uga", url: nil) == .site("uga"))
        #expect(
            try ClusterRemoteSiteResolver.choose(site: nil, url: "http://x")
                == .url("http://x"))
        #expect(try ClusterRemoteSiteResolver.choose(site: nil, url: nil) == .url(nil))
        do {
            _ = try ClusterRemoteSiteResolver.choose(site: "uga", url: "http://x")
            Issue.record("expected a refusal")
        } catch let error as ClusterCLIError {
            #expect(error.code == "siteAndURLAreMutuallyExclusive")
            #expect(error.exitCode == 64)
        }
    }
}

// MARK: - Envelope

/// The machine protocol (§6.5). The JSON state is authoritative and the exit
/// code is a convenience for shell callers — so they must be derived from the
/// same place, and the required keys must actually be there.
struct ClusterCLIEnvelopeTests {

    @Test func exitCodesFollowTheStateVocabularyExactly() {
        let expected: [ClusterLifecycleState: Int32] = [
            .ready: 0, .planned: 0, .running: 0,
            .needsHumanAuthentication: 10, .needsApproval: 11, .pending: 12,
            .degraded: 13, .blocked: 64, .failed: 70,
        ]
        for state in ClusterLifecycleState.allCases {
            let envelope = ClusterCLIEnvelope(
                verb: "cluster ensure", state: state, message: "m")
            #expect(envelope.exitCode == expected[state])
            // The envelope's own code and the vocabulary's can never diverge.
            #expect(envelope.exitCode == state.exitCode)
        }
    }

    @Test func theRequiredCommonFieldsAreAlwaysPresent() throws {
        let envelope = ClusterCLIEnvelope(
            verb: "cluster status", state: .ready, message: "m")
        let object = try Self.decode(envelope)
        for key in ["schemaVersion", "verb", "state", "changed", "observedAt", "message"] {
            #expect(object[key] != nil, "missing required key \(key)")
        }
        #expect(object["schemaVersion"] as? Int == 1)
        // Absent optionals are OMITTED rather than emitted as null: a caller
        // testing for a key gets a straight answer.
        #expect(object["nextAction"] == nil)
        #expect(object["endpoint"] == nil)
    }

    @Test func aLifecycleResultProjectsEveryDocumentedField() throws {
        let observed = ClusterObservedState(
            siteID: "uga", siteName: "Example HPC",
            controlMaster: .alive, tunnel: .up(localPort: 8718),
            bearerToken: .accepted)
        let plan = ClusterLifecyclePlan(
            target: .connected,
            transitions: [
                ClusterLifecycleTransition(
                    step: .pushCode, reason: "the payload is stale",
                    gating: ClusterTransitionGating(requiredPermission: .push))
            ])
        let result = ClusterLifecycleResult(
            operationID: "cluster-1", siteID: "uga", siteName: "Example HPC",
            target: .connected, state: .needsApproval, step: .pushCode,
            changed: false, message: "approval required",
            nextAction: .init(
                verb: "cluster ensure", missingPermissionFlags: ["--allow-push"]),
            endpoint: "http://127.0.0.1:8718", tokenAvailable: true,
            tokenSource: "keychain", serverBuild: "steerlab-server 0.1.0",
            observed: observed, plan: plan)
        let envelope = ClusterCLIEnvelope.lifecycle(verb: .ensure, result: result)
        let object = try Self.decode(envelope)

        #expect(object["operationID"] as? String == "cluster-1")
        #expect(object["siteID"] as? String == "uga")
        #expect(object["siteName"] as? String == "Example HPC")
        #expect(object["target"] as? String == "connected")
        #expect(object["state"] as? String == "needsApproval")
        #expect(object["step"] as? String == "pushCode")
        #expect(object["endpoint"] as? String == "http://127.0.0.1:8718")
        #expect(object["tokenAvailable"] as? Bool == true)
        #expect(object["tokenSource"] as? String == "keychain")
        #expect(envelope.exitCode == 11)

        // The next action is machine-readable: no prose parsing required.
        let next = try #require(object["nextAction"] as? [String: Any])
        #expect(next["verb"] as? String == "cluster ensure")
        #expect(next["missingPermissionFlags"] as? [String] == ["--allow-push"])

        // Every layer is reported independently — never one `connected` Bool.
        let layers = try #require(object["layers"] as? [[String: Any]])
        #expect(layers.count == observed.layerSummaries.count)
        #expect(layers.contains { $0["layer"] as? String == "controlMaster" })
        #expect(layers.contains { $0["layer"] as? String == "bearerToken" })

        let steps = try #require(object["plan"] as? [[String: Any]])
        #expect(steps.first?["step"] as? String == "pushCode")
        #expect(steps.first?["requiredPermissionFlags"] as? [String] == ["--allow-push"])
    }

    @Test func commandsAreArgvArraysNotShellStrings() throws {
        var envelope = ClusterCLIEnvelope(
            verb: "cluster auth command", state: .ready, message: "m")
        envelope.command = ["ssh", "-o", "ControlMaster=auto", "login.test"]
        let object = try Self.decode(envelope)
        #expect(object["command"] as? [String] != nil)
    }

    @Test func exactlyOneJSONDocumentIsProduced() throws {
        let text = try ClusterCLIEnvelope(
            verb: "cluster status", state: .ready, message: "m").jsonText()
        #expect(text.hasSuffix("\n"))
        // One document: trimming the trailing newline leaves a single parse.
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        #expect(trimmed.hasPrefix("{"))
        #expect(trimmed.hasSuffix("}"))
        #expect(!trimmed.dropLast().contains("}\n{"))
        // No ANSI, ever (§6.5).
        #expect(!text.contains("\u{1B}"))
    }

    @Test func redactionRemovesUsernamesAndHomePathsButKeepsTheDiagnosis() {
        let text = "rsync to someone@login.slurm.example.edu:/home/someone/steerlab"
        let redacted = ClusterCLIRedaction.redact(text)
        #expect(!redacted.contains("someone"))
        #expect(redacted.contains("login.slurm.example.edu"))
        #expect(redacted.contains("/home/<user>/steerlab"))
        #expect(ClusterCLIRedaction.redact("/scratch/me/ws").contains("/scratch/<user>"))
    }

    private static func decode(_ envelope: ClusterCLIEnvelope) throws -> [String: Any] {
        let data = Data(try envelope.jsonText().utf8)
        return try #require(
            try JSONSerialization.jsonObject(with: data) as? [String: Any])
    }
}

// MARK: - Runner

/// Verb dispatch against fakes. The plan's acceptance gate: the exact next
/// action is determinable from the machine output alone.
struct ClusterCLIRunnerTests {

    /// The token every leak assertion hunts for.
    private static let secretToken = "sk-CLI-SECRET-never-print-77"

    /// Every key in a JSON document, lowercased and recursive — so the
    /// "no credential-shaped field" invariant is checked structurally rather
    /// than by grepping prose.
    static func allKeys(in json: String) -> Set<String> {
        func walk(_ value: Any, into keys: inout Set<String>) {
            if let object = value as? [String: Any] {
                for (key, nested) in object {
                    keys.insert(key.lowercased())
                    walk(nested, into: &keys)
                }
            } else if let array = value as? [Any] {
                for element in array { walk(element, into: &keys) }
            }
        }
        var keys: Set<String> = []
        if let parsed = try? JSONSerialization.jsonObject(with: Data(json.utf8)) {
            walk(parsed, into: &keys)
        }
        return keys
    }

    /// A clock a test moves forward between two invocations, as time passes
    /// between two processes. Records are ordered by when they began, so two
    /// invocations that name different controller jobs need different times.
    private final class MovableCLIClock: @unchecked Sendable {
        private(set) var now = Date(timeIntervalSince1970: 1_000)
        func advance(by seconds: TimeInterval = 60) { now = now.addingTimeInterval(seconds) }
    }

    private struct Harness {
        var runner: ClusterCLIRunner
        var repository: ClusterSiteRepository
        var operationStore: ClusterOperationStore
        var shell: FakeCLIShell
        var secrets: FakeCLISecrets
        var tunnel: FakeCLITunnel
        var launcher: FakeCLILauncher
        var streamer: FakeCLILogStreamer
        var root: URL
        var payloadRoot: URL
        var manifestBytes: String
    }

    /// Collects the lines a verb streams through `emit`.
    private final class LineRecorder: @unchecked Sendable {
        private(set) var endpoints: [String] = []
        func record(_ line: String) { endpoints.append(line) }
    }

    private func temporaryDirectory(_ name: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appending(components: "steerlab-cluster-cli", "\(name)-\(UUID().uuidString)")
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
                storageRoots: ["workspace": "/scratch/me/ws"]))
    }

    private func makeHarness(
        _ name: String,
        profile: ClusterSiteProfile? = nil,
        storedToken: String? = nil,
        tunnel: ClusterTunnelObservation = .absent,
        probe: FakeCLIProbe = FakeCLIProbe(),
        now: Date = Date(timeIntervalSince1970: 1_000),
        clock: MovableCLIClock? = nil
    ) throws -> Harness {
        let root = try temporaryDirectory(name)
        let payloadRoot = root.appending(component: "payload")
        try FileManager.default.createDirectory(
            at: payloadRoot, withIntermediateDirectories: true)
        let manifestBytes = #"{"schemaVersion":1,"files":[]}"#
        try Data(manifestBytes.utf8).write(
            to: payloadRoot.appending(
                component: ClusterProvisioner.deploymentManifestFileName))

        let repository = ClusterSiteRepository(
            directory: root.appending(component: "cluster-sites"),
            legacyRegistryData: { nil })
        _ = try repository.upsert(profile: profile ?? slurmProfile())
        let operationStore = ClusterOperationStore(
            rootDirectory: root.appending(component: "cluster-operations"))
        let shell = FakeCLIShell()
        let secrets = FakeCLISecrets(storedToken.map { ["login.test:8080": $0] } ?? [:])
        let tunnelController = FakeCLITunnel(observation: tunnel)
        let launcher = FakeCLILauncher()
        let streamer = FakeCLILogStreamer()

        let runner = ClusterCLIRunner(
            repository: repository, operationStore: operationStore, shell: shell,
            secrets: secrets, tunnel: tunnelController, endpointProbe: probe,
            authenticationLauncher: launcher, logStreamer: streamer,
            now: { clock?.now ?? now },
            // Bootstrap polling is a cadence of separate short commands; a
            // test must not wait it out.
            bootstrapPollDelay: .zero, bootstrapPollLimit: 3)

        return Harness(
            runner: runner, repository: repository, operationStore: operationStore,
            shell: shell, secrets: secrets, tunnel: tunnelController,
            launcher: launcher, streamer: streamer, root: root,
            payloadRoot: payloadRoot, manifestBytes: manifestBytes)
    }

    /// Every override the CLI would pass for this harness's payload.
    private func overrides(_ harness: Harness) -> ClusterCLIOverrides {
        var overrides = ClusterCLIOverrides()
        overrides.localPayloadPath = harness.payloadRoot.path
        overrides.bootstrapPartition = "batch"
        return overrides
    }

    private func invocation(
        _ harness: Harness, _ verb: ClusterCLIVerb,
        target: ClusterLifecycleTarget = .connected,
        permissions: ClusterLifecyclePermissions = [],
        jobID: String? = nil, planHash: String? = nil, outPath: String? = nil,
        jobClass: ClusterEnvironmentRenderer.JobClass? = nil,
        positional: String? = nil, follow: Bool = false, dryRun: Bool = false,
        redact: Bool = false, force: Bool = false,
        renderOnly: Bool = false
    ) -> ClusterCLIInvocation {
        ClusterCLIInvocation(
            verb: verb, siteReference: "test-cluster", target: target,
            permissions: permissions,
            redact: redact, dryRun: dryRun, follow: follow,
            force: force, renderOnly: renderOnly,
            planHash: planHash, jobID: jobID,
            outPath: outPath, jobClass: jobClass, positional: positional,
            overrides: overrides(harness))
    }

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
        await harness.shell.on(".steerlab-token", exit: 0, lines: [Self.secretToken])
        // The rendered controller script vs the deployed template (§1 field
        // report, 2026-08-20). A healthy site's artifact is the current
        // template's child, so the layer reads `current` and no advisory
        // fires — an advisory channel that always speaks is one nobody reads.
        let digest = String(repeating: "a", count: 64)
        await harness.shell.on(
            "rendered-exists", exit: 0,
            lines: [
                "rendered-exists: yes",
                "rendered-stamp: template=controller-job.sbatch.template "
                    + "sha256=\(digest) renderedAt=2026-08-20T09:00:00Z "
                    + "source=52a7176",
                "rendered-chain: template-\(digest)",
                "template-sha256: \(digest)",
            ])
    }

    /// A record that names a controller job, as an earlier invocation left
    /// it. It is dated by the harness's clock (which reads 1,000), so that
    /// what is counted from it is counted in the harness's time.
    /// `recordedInFull: false` is a record that a build before the
    /// controller's life was recorded wrote.
    private func seedControllerJob(
        _ harness: Harness, jobID: String = "4242", recordedInFull: Bool = true
    ) throws {
        var record = ClusterOperationRecord(
            operationID: "op-seed", siteID: "test-cluster", siteProfileHash: "seed",
            target: .controllerRunning, state: .pending,
            startedAt: Date(timeIntervalSince1970: 900),
            updatedAt: Date(timeIntervalSince1970: 900))
        record.controllerJobID = jobID
        record.recordsControllerLife = recordedInFull
        try harness.operationStore.save(record)
    }

    /// The middle of both repairs for a controller job that ended before
    /// serving: the step is a person's, and how it is taken.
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

    /// The planner's reason for a job the scheduler shows (or showed) ended.
    private static func endedBeforeServingReason(_ job: String, _ state: String) -> String {
        "controller job \(job) ended (\(state)) without having been seen serving; "
            + "`cluster ensure` and `cluster connect` submit no job to replace it, and a "
            + "person starts the next one with `cluster controller start`"
    }

    // MARK: sites

    @Test func sitesListReportsPresenceNotSecrets() async throws {
        let harness = try makeHarness("sites-list", storedToken: Self.secretToken)
        let outcome = await harness.runner.run(
            ClusterCLIInvocation(verb: .sitesList))
        #expect(outcome.exitCode == 0)
        let sites = try #require(outcome.envelope.sites)
        #expect(sites.count == 1)
        #expect(sites[0].id == "test-cluster")
        #expect(sites[0].transport == "ssh://login.test:8080")
        #expect(sites[0].tokenAvailable)
        // Presence, never the value — in the JSON or the human rendering.
        let json = try outcome.envelope.jsonText()
        #expect(!json.contains(Self.secretToken))
        #expect(!ClusterCLIRenderer.humanText(outcome.envelope).contains(Self.secretToken))
    }

    /// The keychain-prompt hazard, as a test rather than a warning in a doc.
    ///
    /// `tokenAvailable` on a read-only listing verb is a PRESENCE claim. On the
    /// real Keychain, answering it by reading the secret is an ACL-gated access
    /// that a freshly installed binary — a new binary identity — cannot make
    /// without a system password dialog, and an unattended agent waits at that
    /// dialog forever. So: presence reads, zero data reads.
    @Test func sitesListAnswersTokenPresenceWithoutReadingTheSecret() async throws {
        let harness = try makeHarness("sites-list-presence", storedToken: Self.secretToken)
        let outcome = await harness.runner.run(
            ClusterCLIInvocation(verb: .sitesList))
        #expect(outcome.exitCode == 0)
        let sites = try #require(outcome.envelope.sites)
        #expect(sites[0].tokenAvailable)
        #expect(harness.secrets.presenceReadCount == 1)
        #expect(harness.secrets.dataReadCount == 0)

        // `sites show` reports the same field from the same offline record.
        let shown = await harness.runner.run(invocation(harness, .sitesShow))
        #expect(shown.exitCode == 0)
        #expect(shown.envelope.tokenAvailable == true)
        #expect(harness.secrets.dataReadCount == 0)
    }

    @Test func exportWritesTheProfileAndImportRoundTripsIt() async throws {
        let harness = try makeHarness("sites-export", storedToken: Self.secretToken)
        let out = harness.root.appending(component: "profile.json")
        let exported = await harness.runner.run(
            invocation(harness, .sitesExport, outPath: out.path))
        #expect(exported.exitCode == 0)
        #expect(exported.envelope.outputPath == out.path)

        // No credentials and no ephemeral tunnel detail in the shared document.
        let text = try String(contentsOf: out, encoding: .utf8)
        #expect(!text.contains(Self.secretToken))
        #expect(!text.contains("127.0.0.1"))
        // Nothing token-shaped survives except the site's DECLARED token-file
        // PATH (schema 2, `environment.tokenFilePath`) — an indirection the
        // renderer dereferences on the cluster, never a value here.
        #expect(
            !ClusterProfileTokenScrub.withoutDeclaredTokenPath(text).lowercased()
                .contains("token"))

        // Re-importing over a site the registry already holds REFUSES: the
        // registry is a git repository the researcher syncs between machines,
        // and a silently replaced profile is a conflict found at connect time.
        let refused = await harness.runner.run(
            ClusterCLIInvocation(verb: .sitesImport, positional: out.path))
        #expect(refused.exitCode != 0)
        #expect(refused.envelope.error?.code == "siteFileExists")
        #expect(refused.envelope.error?.repairAction.contains("--force") == true)

        // With --force it dedupes by canonical identity rather than forking.
        let imported = await harness.runner.run(
            ClusterCLIInvocation(
                verb: .sitesImport, force: true, positional: out.path))
        #expect(imported.exitCode == 0)
        #expect(imported.envelope.siteID == "test-cluster")
        #expect(try harness.repository.sites().count == 1)
        // The import names the file it wrote, in the canonical directory.
        #expect(
            imported.envelope.outputPath
                == harness.repository.fileURL(forSite: "test-cluster").path)
    }

    /// `environment.extraExports` (public issue #18): a profile that names a
    /// variable another field declares, or a secret, is refused at import with
    /// its own code and a repair — a document in the wrong shape (64), never
    /// "unexpected failure" — and nothing is saved. A valid list imports and
    /// reaches the render the preview shows.
    @Test func importRefusesAnExtraExportTheProfileAlreadyDeclares() async throws {
        let harness = try makeHarness("sites-import-extra-exports")
        func profileFile(_ name: String, exports: [[String: Any]]) throws -> String {
            let document: [String: Any] = [
                "schemaVersion": 2, "name": name,
                "transport": ["kind": "ssh", "host": "other.test", "remotePort": 8080],
                "environment": ["extraExports": exports],
            ]
            let url = harness.root.appending(component: "\(name).json")
            try JSONSerialization.data(withJSONObject: document).write(to: url)
            return url.path
        }

        let declared = await harness.runner.run(
            ClusterCLIInvocation(
                verb: .sitesImport,
                positional: try profileFile(
                    "Declared", exports: [["name": "HF_HOME", "value": "/work/models"]])))
        #expect(declared.exitCode == 64)
        #expect(declared.envelope.state == "blocked")
        #expect(declared.envelope.error?.code == "extraExportNameDeclared")
        #expect(
            declared.envelope.error?.reason
                == "environment.extraExports names 'HF_HOME', which the profile already "
                + "declares as constraints.storageRoots.hfCache.")
        #expect(
            declared.envelope.error?.repairAction
                == "Set constraints.storageRoots.hfCache instead, and remove the entry.")

        let secret = await harness.runner.run(
            ClusterCLIInvocation(
                verb: .sitesImport,
                positional: try profileFile(
                    "Secret", exports: [["name": "EXAMPLE_API_KEY", "value": "abc"]])))
        #expect(secret.exitCode == 64)
        #expect(secret.envelope.error?.code == "extraExportNameSecret")
        #expect(try harness.repository.sites().count == 1, "neither refused profile was saved")

        let valid = await harness.runner.run(
            ClusterCLIInvocation(
                verb: .sitesImport,
                positional: try profileFile(
                    "Valid", exports: [["name": "STEERLAB_MAX_LOADED_MODELS", "value": "2"]])))
        #expect(valid.exitCode == 0)
        let siteID = try #require(valid.envelope.siteID)
        let preview = await harness.runner.run(
            ClusterCLIInvocation(verb: .preview, siteReference: siteID))
        #expect(
            preview.envelope.preview?.envFile
                .contains(#"export STEERLAB_MAX_LOADED_MODELS="2""#) == true)
    }

    // MARK: preview (WP5 §3.3 — the surface that makes the rest reviewable)

    /// The agent path (WP0): a stable JSON document carrying the complete
    /// environment, the headers per job class, the GPU vocabulary, the
    /// unresolved facts, which default set applied, and the profile's schema —
    /// produced without touching the cluster, because a preview that needed a
    /// live cluster could not be read BEFORE anything runs.
    @Test func profileCoauthoringReturnsQuestionsAndNeverTouchesTheClusterOrRegistry() async throws {
        let harness = try makeHarness("coauthor")
        let before = try harness.repository.sites()
        let guide = await harness.runner.run(ClusterCLIInvocation(verb: .sitesGuide))
        #expect(guide.exitCode == 0)
        let example = try #require(guide.envelope.authoringGuide?.draftExample)
        let path = harness.root.appending(component: "draft.json")
        try JSONEncoder().encode(example).write(to: path)
        let review = await harness.runner.run(ClusterCLIInvocation(verb: .sitesReview, positional: path.path))
        #expect(review.envelope.state == "blocked")
        #expect(review.envelope.error?.code == "profileQuestions")
        #expect(review.envelope.profileAuthoring?.readyForImport == false)
        #expect(review.envelope.changed == false)
        #expect(review.envelope.preview == review.envelope.profileAuthoring?.preview)
        try Data("{}".utf8).write(to: path)
        let malformed = await harness.runner.run(ClusterCLIInvocation(verb: .sitesReview, positional: path.path))
        #expect(malformed.envelope.error?.code == "invalidProfileDraft")
        #expect(malformed.envelope.error?.repairAction.contains("sites guide") == true)
        #expect(await harness.shell.joinedCalls().isEmpty)
        #expect(try harness.repository.sites() == before)
    }

    @Test func previewRendersTheWholeEnvironmentWithoutTouchingTheCluster() async throws {
        let harness = try makeHarness("preview", storedToken: Self.secretToken)
        let outcome = await harness.runner.run(invocation(harness, .preview))
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.state == "ready")
        #expect(outcome.envelope.changed == false)
        // Read-only means read-only: not one command ran.
        #expect(await harness.shell.joinedCalls().isEmpty)

        let json = try outcome.envelope.jsonText()
        guard
            let object = try JSONSerialization.jsonObject(with: Data(json.utf8))
                as? [String: Any],
            let preview = object["preview"] as? [String: Any]
        else {
            Issue.record("the envelope carried no preview object")
            return
        }
        // The documented schema shape.
        for key in [
            "siteName", "schemaVersion", "defaultSet", "defaultSetSummary", "envFile",
            "headers", "schedulerCommands", "gpuVocabulary", "unresolvedFacts",
        ] {
            #expect(preview[key] != nil, "preview is missing \(key)")
        }
        #expect(preview["defaultSet"] as? String == "neutralV2")
        #expect(preview["schemaVersion"] as? Int == ClusterSiteProfile.currentSchemaVersion)
        // The envelope's own schemaVersion is the machine protocol's; the
        // preview's is the PROFILE's. They are different numbers on purpose.
        #expect(object["schemaVersion"] as? Int == ClusterLifecycleResult.schemaVersion)

        let headers = preview["headers"] as? [[String: Any]] ?? []
        #expect(
            headers.compactMap { $0["jobClass"] as? String }
                == ClusterEnvironmentRenderer.JobClass.allCases.map(\.rawValue))
        #expect(headers.allSatisfy { $0["lines"] is [Any] })
        let facts = preview["unresolvedFacts"] as? [[String: Any]] ?? []
        #expect(facts.allSatisfy { $0["key"] is String && $0["detail"] is String })
        // Every pane is the renderer's own bytes — the preview adds no facts.
        let site = try #require(try harness.repository.resolve(reference: "test-cluster"))
        #expect(
            preview["envFile"] as? String
                == ClusterEnvironmentRenderer.renderEnvFile(site.profile))
        // …and the secret stays an indirection even with a token in the store.
        #expect(!json.contains(Self.secretToken))
        #expect((preview["envFile"] as? String)?.contains("$(cat ") == true)
    }

    @Test func previewNarrowsToOneJobClassOnRequest() async throws {
        let harness = try makeHarness("preview-class")
        let outcome = await harness.runner.run(
            invocation(harness, .preview, jobClass: .controller))
        #expect(outcome.envelope.preview?.headers.map(\.jobClass) == ["controller"])
        // The human view prints the panes verbatim, so an admin can copy them.
        let text = ClusterCLIRenderer.humanText(outcome.envelope)
        #expect(text.contains("--- environment file ---"))
        #expect(text.contains("--- unresolved facts"))
        #expect(text.contains("#SBATCH --job-name=steerlab-serverd"))
        #expect(!text.contains("#SBATCH --job-name=steerlab-gpu-session"))
        // Requirement 4: the reader is told which defaults are in play.
        #expect(text.contains("NEUTRAL defaults"))
    }

    @Test func anUnknownSiteRefusesWithARepairAction() async throws {
        let harness = try makeHarness("unknown-site")
        let outcome = await harness.runner.run(
            ClusterCLIInvocation(verb: .status, siteReference: "nope"))
        #expect(outcome.envelope.error?.code == "unknownSite")
        #expect(outcome.envelope.error?.repairAction.contains("cluster sites list") == true)
        #expect(outcome.exitCode == 70)
    }

    // MARK: status

    @Test func statusReportsEveryLayerIndependently() async throws {
        let harness = try makeHarness(
            "status", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        _ = try harness.repository.noteConnection(
            siteID: "test-cluster", endpoint: "http://127.0.0.1:8712",
            serverBuild: "steerlab-server 0.1.0")

        let outcome = await harness.runner.run(invocation(harness, .status))
        let layers = try #require(outcome.envelope.layers)
        let byName = Dictionary(
            uniqueKeysWithValues: layers.map { ($0.layer, $0.state) })
        #expect(byName["controlMaster"] == "alive")
        #expect(byName["controller"] == "running (4242)")
        #expect(byName["daemonHost"] == "current (c4-12)")
        #expect(byName["tunnel"] == "up (127.0.0.1:8712)")
        #expect(byName["serverHTTP"] == "reachable")
        #expect(byName["bearerToken"] == "accepted")
        // Read-only: nothing mutated, and approval is never the answer for a
        // question about what is true.
        #expect(!outcome.envelope.changed)
        #expect(outcome.envelope.state != ClusterLifecycleState.needsApproval.rawValue)
        #expect(byName["controllerScript"] == "current (aaaaaaaaaaaa)")
        #expect(outcome.envelope.advisories == nil)
        #expect(await harness.shell.callCount(containing: "/usr/bin/rsync") == 0)
        // "sbatch" is also a substring of the rendered artifact's FILE NAME,
        // which the read-only controller-script probe names — so the assertion
        // has to be about the SUBMISSION, not the substring.
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
    }

    // MARK: auth — the human boundary (§4.1, release-blocking)

    @Test func authOpenIsIdempotentAndNeverSpawnsASecondWindow() async throws {
        let harness = try makeHarness("auth-open")
        // Cold: no master, so one Terminal opens.
        let first = await harness.runner.run(invocation(harness, .authOpen))
        #expect(first.envelope.state == ClusterLifecycleState.needsHumanAuthentication.rawValue)
        #expect(first.exitCode == 10)
        #expect(harness.launcher.openCount == 1)
        #expect(first.envelope.nextAction?.requiresHuman == true)
        #expect(first.envelope.retryAfterSeconds == 5)
        // The act is the SSH login, and the text says so: for this verb,
        // which has no step, and for `ensure` at its authentication step.
        #expect(
            ClusterCLIRenderer.humanText(first.envelope)
                .contains("  next: cluster auth status  (a human must authenticate)\n"))
        let boundary = await harness.runner.run(invocation(harness, .ensure))
        #expect(boundary.exitCode == 10)
        #expect(boundary.envelope.step == "authenticate")
        #expect(
            ClusterCLIRenderer.humanText(boundary.envelope)
                .contains("  next: cluster ensure  (a human must authenticate)\n"))

        // Repeating inside the window REPORTS the open attempt instead of
        // spawning another window (§6.2).
        let second = await harness.runner.run(invocation(harness, .authOpen))
        #expect(harness.launcher.openCount == 1)
        #expect(second.exitCode == 10)
        #expect(second.envelope.message.contains("already opened"))
        #expect(!second.envelope.changed)

        // A live master returns ready WITHOUT opening anything.
        await harness.shell.on("-O check", exit: 0)
        await harness.shell.on("ConnectTimeout", exit: 0)
        let warm = await harness.runner.run(invocation(harness, .authOpen))
        #expect(warm.exitCode == 0)
        #expect(warm.envelope.state == ClusterLifecycleState.ready.rawValue)
        #expect(harness.launcher.openCount == 1)
    }

    @Test func authVerbsCarryNoCredentialFieldAndOnlyEverPrintACommand() async throws {
        let harness = try makeHarness("auth-command")
        let command = await harness.runner.run(invocation(harness, .authCommand))
        let argv = try #require(command.envelope.command)
        // An argv ARRAY, and the composition the user runs themselves.
        #expect(argv.first == "ssh")
        #expect(argv.contains("ControlMaster=auto"))
        #expect(argv.last == "login.test")
        // No credential-shaped FIELD exists anywhere in the document. (The
        // message may well say the word "password" — it says SteerLab never
        // sees one — so the invariant is about keys, not prose.)
        let keys = Self.allKeys(in: try command.envelope.jsonText())
        for forbidden in ["password", "passcode", "secret", "credential", "token"] {
            #expect(!keys.contains(forbidden), "a '\(forbidden)' field exists")
        }
        // The only token-shaped keys are presence and provenance.
        #expect(keys.filter { $0.contains("token") }.isSubset(
            of: ["tokenavailable", "tokensource"]))

        // auth status classifies the master rather than guessing.
        let cold = await harness.runner.run(invocation(harness, .authStatus))
        #expect(cold.exitCode == 10)
        await harness.shell.on("-O check", exit: 0)
        await harness.shell.on("ConnectTimeout", exit: 0)
        let warm = await harness.runner.run(invocation(harness, .authStatus))
        #expect(warm.exitCode == 0)
    }

    @Test func authCloseTargetsOnlySteerLabsOwnControlPath() async throws {
        let harness = try makeHarness("auth-close")
        await harness.shell.on("-O exit", exit: 0)
        let outcome = await harness.runner.run(invocation(harness, .authClose))
        #expect(outcome.exitCode == 0)
        let argv = try #require(outcome.envelope.command)
        #expect(argv.contains("-O"))
        #expect(argv.contains("exit"))
        // Scoped to SteerLab's control path: it cannot touch another session.
        #expect(argv.contains { $0.contains("steerlab-cm") })
    }

    // MARK: push / bootstrap

    @Test func pushDryRunShowsTheExactCommandAndRunsNothing() async throws {
        let harness = try makeHarness("push-dry")
        let outcome = await harness.runner.run(invocation(harness, .push, dryRun: true))
        #expect(outcome.envelope.state == ClusterLifecycleState.planned.rawValue)
        let argv = try #require(outcome.envelope.command)
        #expect(argv.first == ClusterProvisioner.rsyncExecutablePath)
        #expect(await harness.shell.callCount(containing: "/usr/bin/rsync") == 0)
        #expect(!outcome.envelope.changed)
    }

    /// The 2026-08-24 field report's §2.1, end to end through the verbs.
    ///
    /// A `cluster push --payload <generated dir>` deploys an engine NEWER than
    /// the app bundle's own payload — the route the contract documents. The
    /// push records what it deployed in this machine's runtime cache, and the
    /// next `status` compares the deployed engine against THAT rather than
    /// against the running binary: current, no push offered, no rollback one
    /// flag away. `Sites/` is not touched by any of it.
    @Test func aPushRecordsWhatItDeployedAndStatusComparesAgainstIt() async throws {
        let harness = try makeHarness("push-intent")
        // The generated payload: a manifest naming its revision and a package
        // subtree to stamp — and NOT a git checkout, which is why the stamp
        // has to come from the manifest (§2.2).
        let generated = harness.root.appending(component: "generated-payload")
        let package = generated.appending(path: "Server/steerlab_server")
        try FileManager.default.createDirectory(
            at: package, withIntermediateDirectories: true)
        try Data("# engine\n".utf8).write(to: package.appending(component: "__init__.py"))
        let deployedManifest = try ResourceManifest.generate(
            over: generated, serverVersion: "0.9.1", protocolVersion: 1,
            sourceRevision: "e9a93c9a")
        try deployedManifest.write(
            to: generated.appending(
                component: ClusterProvisioner.deploymentManifestFileName))
        // The app bundle's own payload, which is OLDER.
        let bundleManifest = ResourceManifest(
            appVersion: "0.9.1", serverVersion: "0.9.1", protocolVersion: 1,
            sourceRevision: "5686c2ee", files: [:])
        try bundleManifest.write(
            to: harness.payloadRoot.appending(
                component: ClusterProvisioner.deploymentManifestFileName))

        await harness.shell.on("/usr/bin/rsync", exit: 0)
        await harness.shell.on("BUILD_COMMIT", exit: 0)
        var pushOverrides = overrides(harness)
        pushOverrides.localPayloadPath = generated.path
        let pushed = await harness.runner.run(
            ClusterCLIInvocation(
                verb: .push, siteReference: "test-cluster",
                overrides: pushOverrides))
        #expect(pushed.exitCode == 0)
        #expect(pushed.envelope.message.contains("BUILD_COMMIT stamped e9a93c9a"))

        // Recorded per machine, in the runtime cache — never in `Sites/`.
        let state = harness.repository.runtime.state(forSite: "test-cluster")
        #expect(state.pushedPayloadRevision == "e9a93c9a")
        #expect(state.pushedBuildStamp == "e9a93c9a")
        let siteFile = try String(
            contentsOf: harness.repository.fileURL(forSite: "test-cluster"),
            encoding: .utf8)
        #expect(!siteFile.contains("e9a93c9a"))

        // Now observe with the APP BUNDLE's payload configured, as every
        // later invocation does. The deployed engine differs from it — and is
        // exactly what this Mac pushed.
        await scriptHealthySite(harness)
        await harness.shell.on(
            ClusterProvisioner.deploymentManifestFileName, exit: 0,
            lines: [String(decoding: try deployedManifest.canonicalJSON(), as: UTF8.self)])
        let status = await harness.runner.run(invocation(harness, .status))
        let payload = try #require(
            status.envelope.layers?.first { $0.layer == "payload" }?.state)
        #expect(payload.hasPrefix("current"), "got \(payload)")
        #expect(payload.contains("e9a93c9a"))
        #expect(payload.contains("5686c2ee"))

        // …and the ladder therefore wants no push at all: the repair that
        // would have REPLACED the deployed engine is not offered.
        let planned = await harness.runner.run(invocation(harness, .plan))
        let push = try #require(planned.envelope.plan?.first { $0.step == "pushCode" })
        #expect(push.satisfied, "a rollback must never be planned: \(push.reason)")
        #expect(push.requiredPermissionFlags.isEmpty)
    }

    @Test func bootstrapApplyRefusesAStalePlanHashBeforeAnythingRuns() async throws {
        let harness = try makeHarness("bootstrap-gate")
        await scriptHealthySite(harness)
        await harness.shell.on(
            "bootstrap", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])
        // WP5 Step 7: apply materializes by default, so the rendered env file
        // is pushed before anything is submitted. Matched on the push heredoc's
        // delimiter, which only the push carries — the bootstrap argv now names
        // the rendered file's PATH, so a path needle would swallow it too.
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)

        let planned = await harness.runner.run(invocation(harness, .bootstrapPlan))
        let planHash = try #require(planned.envelope.planHash)
        #expect(planned.envelope.state == ClusterLifecycleState.planned.rawValue)
        #expect(planned.envelope.nextAction?.detail?.contains(planHash) == true)
        // The review is DURABLE: a later process finds it in the store.
        #expect(harness.operationStore.lastBootstrapPlanHash(forSite: "test-cluster")
            == planHash)

        let realCallsBefore = await harness.shell.joinedCalls()
            .filter { $0.contains("bootstrap") && !$0.contains("--dry-run") }.count
        let stale = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: "deadbeef"))
        #expect(stale.envelope.error?.code == "bootstrapPlanMismatch")
        #expect(stale.exitCode == 70)
        let realCallsAfter = await harness.shell.joinedCalls()
            .filter { $0.contains("bootstrap") && !$0.contains("--dry-run") }.count
        #expect(realCallsAfter == realCallsBefore)

        // The real apply is submit → persist → poll (review finding 5): the
        // helper hands back the job id at once, and a SEPARATE status probe
        // carries the verdict. These rules are registered now, after the dry
        // run, because both commands share the helper's path.
        await harness.shell.on(
            "submit-bootstrap-job.sh", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4242",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                #"{"ok":true,"steps":{"condaDetect":"ok"},"envFile":"/e","prefix":"/p"}"#,
            ])

        let applied = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: planHash))
        #expect(applied.exitCode == 0)
        #expect(applied.envelope.changed)
        #expect(applied.envelope.schedulerJobID == "4242")
        // The submitted job is durable BEFORE anything could interrupt it,
        // and closed out once it finished.
        let records = harness.operationStore.records(forSite: "test-cluster")
        #expect(records.contains { $0.bootstrapJobID == "4242" })
        #expect(records.contains {
            $0.bootstrapStatusFile == "/scratch/me/ws/b.status"
        })
        #expect(harness.operationStore.pendingBootstrapJob(forSite: "test-cluster") == nil)
    }

    /// `bootstrap plan` tells the reader to "review the plan above", so the
    /// plan must BE above: the dry run's lines, in both output modes, ahead of
    /// the hash they approve — and never the token.
    @Test func bootstrapPlanPrintsThePlanItAsksTheReaderToReview() async throws {
        let harness = try makeHarness("bootstrap-plan-shown", storedToken: Self.secretToken)
        await scriptHealthySite(harness)
        let torchLine =
            "  [torchInstall]    pip install torch --index-url https://download.pytorch.org/whl/cu128"
        let reportLine =
            #"{"ok":true,"steps":{"torchInstall":"planned"},"envFile":"/e","prefix":"/p"}"#
        await harness.shell.on(
            "bootstrap", exit: 0,
            lines: [
                "bootstrap.sh plan (dry run — nothing executed):",
                "  [envCreate]       conda create -p /p python=3.12  (reused if present)",
                torchLine,
                reportLine,
            ])

        let planned = await harness.runner.run(invocation(harness, .bootstrapPlan))
        #expect(planned.envelope.state == ClusterLifecycleState.planned.rawValue)
        let planHash = try #require(planned.envelope.planHash)
        #expect(planned.envelope.nextAction?.detail?.contains(planHash) == true)

        // --json: the plan travels in the envelope, minus the machine report.
        let json = try planned.envelope.jsonText()
        let object = try #require(
            try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        let transcript = try #require(object["planTranscript"] as? [String])
        #expect(transcript.contains(torchLine))
        #expect(transcript.contains { $0.hasPrefix("$ ") && $0.contains("--dry-run") })
        #expect(!transcript.contains(reportLine))
        #expect(!json.contains(Self.secretToken))

        // Human: the same lines, verbatim, above the hash and the next step.
        let text = ClusterCLIRenderer.humanText(planned.envelope)
        let lines = text.components(separatedBy: "\n")
        let torchIndex = try #require(lines.firstIndex(of: torchLine))
        let hashIndex = try #require(lines.firstIndex(of: "  plan hash: \(planHash)"))
        #expect(torchIndex < hashIndex)
        #expect(!text.contains(reportLine))
        #expect(!text.contains(Self.secretToken))
    }

    @Test func aQueuedBootstrapJobIsResumedByTheNextInvocation() async throws {
        // The recovery the finding asked for: the Mac sleeps while the job is
        // still queued, so the first apply returns `pending` with the job
        // recorded, and the SECOND apply polls that job instead of sbatching
        // a second bootstrap.
        let harness = try makeHarness("bootstrap-resume")
        await scriptHealthySite(harness)
        await harness.shell.on(
            "bootstrap", exit: 0,
            lines: [#"{"ok":true,"steps":{"condaDetect":"planned"},"envFile":"/e","prefix":"/p"}"#])
        // WP5 Step 7: an apply that submits pushes the rendered environment
        // first. Once here: a resume pushes nothing, because the job it
        // follows was handed its render when it was submitted. Matched on the
        // push heredoc's delimiter; see the note in the case above.
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        let planned = await harness.runner.run(invocation(harness, .bootstrapPlan))
        let planHash = try #require(planned.envelope.planHash)

        await harness.shell.on(
            "submit-bootstrap-job.sh", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4242",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0,
            lines: ["STEERLAB_BOOTSTRAP_STATUS=pending job=4242 state=PENDING"])

        let queued = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: planHash))
        #expect(queued.envelope.state == ClusterLifecycleState.pending.rawValue)
        #expect(queued.envelope.schedulerJobID == "4242")
        // A queued job is a WAIT, not an error to repair.
        #expect(queued.envelope.error == nil)
        #expect(queued.envelope.nextAction?.detail?.contains("not be resubmitted") == true)
        let pending = try #require(
            harness.operationStore.pendingBootstrapJob(forSite: "test-cluster"))
        #expect(pending.jobID == "4242")

        let submitsAfterFirst = await harness.shell.callCount(
            containing: "submit-bootstrap-job.sh --bootstrap-script")
        let pushesAfterFirst = await harness.shell.callCount(
            containing: "STEERLAB_RENDERED_ENV_EOF")
        #expect(pushesAfterFirst == 1)
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                #"{"ok":true,"steps":{"condaDetect":"ok"},"envFile":"/e","prefix":"/p"}"#,
            ])
        let resumed = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: planHash))
        #expect(resumed.exitCode == 0)
        #expect(resumed.envelope.schedulerJobID == "4242")
        // NOTHING was submitted the second time, and nothing was pushed.
        #expect(
            await harness.shell.callCount(
                containing: "submit-bootstrap-job.sh --bootstrap-script")
                == submitsAfterFirst)
        #expect(
            await harness.shell.callCount(containing: "STEERLAB_RENDERED_ENV_EOF")
                == pushesAfterFirst)
        #expect(harness.operationStore.pendingBootstrapJob(forSite: "test-cluster") == nil)
    }

    // MARK: ensure, when its bootstrap step fails or follows another's job

    /// A site that is not bootstrapped yet: the source test fails, the
    /// render can be pushed, and no environment file is installed. With
    /// `sourcesAfterTheJob`, the source test passes once a bootstrap job has
    /// been followed (a job that succeeded).
    private func scriptUnbootstrappedSite(
        _ harness: Harness, sourcesAfterTheJob: Bool = false
    ) async {
        await scriptHealthySite(harness)
        await installEnvironmentFile(harness, nil)
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        await harness.shell.on("STEERLAB_PREFIX") { earlier in
            sourcesAfterTheJob && earlier.contains { $0.contains("--status") }
                ? ClusterShellResult(exitCode: 0, lines: ["/home/me/envs/steerlab"])
                : ClusterShellResult(exitCode: 1)
        }
    }

    /// The submit and the status answers of one bootstrap job, with the dry
    /// run's answer registered last so that it keeps it (all three go
    /// through the same helper).
    private func scriptBootstrapJob(
        _ harness: Harness, jobID: String, status: [String], submits: Bool = true
    ) async {
        if submits {
            await harness.shell.on(
                "submit-bootstrap-job.sh --bootstrap-script", exit: 0,
                lines: [
                    "STEERLAB_BOOTSTRAP_JOB_ID=\(jobID)",
                    "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
                ])
        }
        await harness.shell.on("--status", exit: 0, lines: status)
        await harness.shell.on(
            "--dry-run", exit: 0,
            lines: [
                "bootstrap.sh plan (dry run — nothing executed):",
                #"{"ok":true,"steps":{"condaDetect":"planned","envFile":"planned"},"#
                    + #""envFile":"/home/me/steerlab-cluster.env","prefix":"/p","#
                    + #""envFileOutcome":"installed","envFileInstalledSha256":"absent"}"#,
            ])
    }

    private func submitCount(_ harness: Harness) async -> Int {
        await harness.shell.joinedCalls().filter {
            $0.contains("submit-bootstrap-job.sh --bootstrap-script")
                && !$0.contains("--dry-run")
        }.count
    }

    /// **Second review 1.** `ensure --allow-bootstrap` whose bootstrap job
    /// FAILED answers `failed`, exit 70, with the step's own message, an
    /// `error` under the step's code, and a repair that names this site and
    /// says what a repeat does. It used to answer `planned`, exit 0, "apply
    /// the reviewed plan", with the next action `cluster ensure`, and a
    /// caller that did as it was told submitted one more job on every
    /// repeat. A repeat still submits: that is now the caller's decision.
    @Test func ensureWhoseBootstrapJobFailedSaysSoAndDoesNotPointAtARepeat() async throws {
        let harness = try makeHarness("ensure-bootstrap-failed")
        await scriptUnbootstrappedSite(harness)
        await scriptBootstrapJob(
            harness, jobID: "4242",
            status: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-code-1 job=4242 exit=1",
                #"{"ok":false,"steps":{"condaDetect":"failed"},"envFile":"/e","prefix":"/p"}"#,
            ])

        let failed = await harness.runner.run(
            invocation(harness, .ensure, permissions: [.bootstrap]))
        #expect(failed.exitCode == 70)
        #expect(failed.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(failed.envelope.step == "bootstrapApply")
        #expect(failed.envelope.message == "bootstrap step(s) failed: condaDetect")
        #expect(failed.envelope.nextAction == nil)
        #expect(failed.envelope.retryAfterSeconds == nil)
        let error = try #require(failed.envelope.error)
        #expect(error.code == "bootstrapApplyFailed")
        #expect(error.reason == failed.envelope.message)
        #expect(
            error.repairAction
                == "Find the cause first: the message names what failed, and the log of "
                + "bootstrap job 4242 is on the site (`/scratch/me/ws/b.log`). Correct it "
                + "on the site or in the site profile. Then run `steerlab-cli cluster "
                + "ensure --site test-cluster --target connected --allow-bootstrap` again, "
                + "with any other option this invocation was given, "
                + "which submits a new bootstrap job where the site still has no "
                + "bootstrapped environment. A repeat before the cause is corrected fails "
                + "the same way.")
        // The command the repair names parses, and is this invocation.
        let again = try ClusterCLIParser.parse([
            "ensure", "--site", "test-cluster", "--target", "connected", "--allow-bootstrap",
        ])
        #expect(again.verb == .ensure)
        #expect(again.permissions == [.bootstrap])
        // The document and the text both carry the error and its repair.
        let document = try #require(
            try JSONSerialization.jsonObject(with: Data(try failed.envelope.jsonText().utf8))
                as? [String: Any])
        #expect(document["state"] as? String == "failed")
        #expect((document["error"] as? [String: Any])?["code"] as? String == "bootstrapApplyFailed")
        #expect(document["nextAction"] == nil)
        let text = ClusterCLIRenderer.humanText(failed.envelope)
        #expect(text.contains("  error [bootstrapApplyFailed]: bootstrap step(s) failed: condaDetect"))
        #expect(text.contains("  repair: Find the cause first"))
        #expect(await submitCount(harness) == 1)
        #expect(harness.operationStore.pendingBootstrapJob(forSite: "test-cluster") == nil)

        // A second ensure submits a new job, with the failure already said.
        let second = await harness.runner.run(
            invocation(harness, .ensure, permissions: [.bootstrap]))
        #expect(await submitCount(harness) == 2)
        #expect(second.exitCode == 70)

        // A job that is still PENDING when the poll ends is a wait, as it
        // was: not a failure, and no error.
        let waiting = try makeHarness("ensure-bootstrap-pending")
        await scriptUnbootstrappedSite(waiting)
        await scriptBootstrapJob(
            waiting, jobID: "4300",
            status: ["STEERLAB_BOOTSTRAP_STATUS=pending job=4300 state=PENDING"])
        let queued = await waiting.runner.run(
            invocation(waiting, .ensure, permissions: [.bootstrap]))
        #expect(queued.envelope.state == ClusterLifecycleState.planned.rawValue)
        #expect(queued.exitCode == 0)
        #expect(queued.envelope.error == nil)
        #expect(queued.envelope.nextAction?.verb == "cluster ensure")
        #expect(waiting.operationStore.pendingBootstrapJob(forSite: "test-cluster")?.jobID == "4300")
    }

    /// A bootstrap in front of a controller job that ended before serving
    /// names that job too, as a push or a validation in front of it does:
    /// a bootstrap job that failed, one that is still queued when the poll
    /// ends, and one that reported success and is asked for again. The
    /// ending had tests for a push and for a validation, and none for the
    /// bootstrap's three answers. In each, the answer is the bootstrap's
    /// own, its repair is the bootstrap's own, and no controller is
    /// submitted.
    @Test func aBootstrapInFrontOfAWithheldControllerNamesItToo() async throws {
        let behind = "; behind that step, " + Self.endedBeforeServingReason("4242", "FAILED")
        /// A site with no bootstrapped environment, whose records name a
        /// controller job that the queue shows as failed.
        func site(_ name: String) async throws -> Harness {
            let harness = try makeHarness(name)
            await scriptUnbootstrappedSite(harness)
            await harness.shell.on("squeue", exit: 0, lines: ["FAILED|NonZeroExitCode"])
            await harness.shell.on("serverd.host", exit: 1)
            await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
            try seedControllerJob(harness)
            return harness
        }
        let again = "Then run `steerlab-cli cluster ensure --site test-cluster --target "
            + "connected --allow-push --allow-bootstrap --allow-controller-start` again, "
            + "with any other option this invocation was given, which submits a new "
            + "bootstrap job where the site still has no bootstrapped environment. "

        // The bootstrap job failed.
        let failing = try await site("bootstrap-failed-in-front")
        await scriptBootstrapJob(
            failing, jobID: "7001",
            status: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-code-1 job=7001 exit=1",
                #"{"ok":false,"steps":{"condaDetect":"failed"},"envFile":"/e","prefix":"/p"}"#,
            ])
        let failed = await failing.runner.run(
            invocation(failing, .ensure, permissions: .allMutations))
        #expect(failed.exitCode == 70)
        #expect(failed.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(failed.envelope.step == "bootstrapApply")
        #expect(
            failed.envelope.message == "bootstrap step(s) failed: condaDetect" + behind)
        let failure = try #require(failed.envelope.error)
        #expect(failure.code == "bootstrapApplyFailed")
        #expect(failure.reason == failed.envelope.message)
        #expect(
            failure.repairAction
                == "Find the cause first: the message names what failed, and the log of "
                + "bootstrap job 7001 is on the site (`/scratch/me/ws/b.log`). Correct it "
                + "on the site or in the site profile. " + again
                + "A repeat before the cause is corrected fails the same way.")
        #expect(failed.envelope.nextAction == nil)
        #expect(failed.envelope.retryAfterSeconds == nil)
        // The step's own note in the record is the step's sentence.
        let record = try #require(
            failing.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == failed.envelope.operationID })
        #expect(record.failureCode == "bootstrapApplyFailed")
        #expect(
            record.steps.first { $0.step == .bootstrapApply }?.message
                == "bootstrap step(s) failed: condaDetect")

        // The bootstrap job is still queued when the poll ends: a wait, as
        // it is with nothing behind it, and the wait names the controller.
        let waiting = try await site("bootstrap-queued-in-front")
        await scriptBootstrapJob(
            waiting, jobID: "7002",
            status: ["STEERLAB_BOOTSTRAP_STATUS=pending job=7002 state=PENDING"])
        let queued = await waiting.runner.run(
            invocation(waiting, .ensure, permissions: .allMutations))
        #expect(queued.exitCode == 0)
        #expect(queued.envelope.state == ClusterLifecycleState.planned.rawValue)
        #expect(queued.envelope.step == "bootstrapApply")
        #expect(queued.envelope.error == nil)
        #expect(
            queued.envelope.message
                == "the site has no bootstrapped environment — apply the reviewed plan "
                + "[bootstrap: absent]" + behind)
        #expect(queued.envelope.nextAction?.verb == "cluster ensure")
        #expect(
            waiting.operationStore.pendingBootstrapJob(forSite: "test-cluster")?.jobID
                == "7002")

        // The bootstrap job reported success, and the site still has no
        // environment that sources: the step is asked for again, which is a
        // failure of the invocation.
        let unmoved = try await site("bootstrap-again-in-front")
        await scriptBootstrapJob(
            unmoved, jobID: "7003",
            status: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=7003 exit=0",
                #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                    + #""envFileOutcome":"installed"}"#,
            ])
        let asked = await unmoved.runner.run(
            invocation(unmoved, .ensure, permissions: .allMutations))
        #expect(asked.exitCode == 70)
        #expect(asked.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(asked.envelope.step == "bootstrapApply")
        #expect(
            asked.envelope.message
                == "the bootstrapApply step ran in this invocation and reported success "
                + "(bootstrap job 7003), and the plan made after it asks for the same "
                + "step again: the site has no bootstrapped environment — apply the "
                + "reviewed plan [bootstrap: absent]" + behind)
        let askedAgain = try #require(asked.envelope.error)
        #expect(askedAgain.code == "bootstrapApplyFailed")
        #expect(askedAgain.reason == asked.envelope.message)
        #expect(
            askedAgain.repairAction
                == "Read the `bootstrap` layer first, with `steerlab-cli cluster status "
                + "--site test-cluster`. Where it now shows the step's result, a repeat "
                + "goes on from there and does not run the step. Where it does not, find "
                + "out why before a repeat, because a repeat submits another bootstrap "
                + "job: look at the log of bootstrap job 7003 on the site "
                + "(`/scratch/me/ws/b.log`), and at its status file "
                + "(`/scratch/me/ws/b.status`). " + again
                + "A repeat before the cause is corrected submits another bootstrap job "
                + "and ends the same way.")
        #expect(asked.envelope.nextAction == nil)
        #expect(asked.envelope.retryAfterSeconds == nil)

        for (name, harness, repair) in [
            ("failed", failing, failure.repairAction),
            ("queued", waiting, queued.envelope.nextAction?.detail ?? ""),
            ("asked again", unmoved, askedAgain.repairAction),
        ] {
            // One bootstrap job, and no controller job over the one that
            // ended before serving.
            #expect(await submitCount(harness) == 1, "\(name)")
            #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0, "\(name)")
            // What to do next is about the bootstrap alone.
            #expect(!repair.contains("behind that step"), "\(name)")
            #expect(!repair.contains("4242"), "\(name)")
        }

        // With no controller job behind it, the same failure ends with the
        // step's own sentence.
        let plain = try makeHarness("bootstrap-failed-nothing-behind")
        await scriptUnbootstrappedSite(plain)
        await plain.shell.on("serverd.host", exit: 1)
        await plain.shell.on("squeue", exit: 0, lines: [])
        await scriptBootstrapJob(
            plain, jobID: "7004",
            status: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-code-1 job=7004 exit=1",
                #"{"ok":false,"steps":{"condaDetect":"failed"},"envFile":"/e","prefix":"/p"}"#,
            ])
        let alone = await plain.runner.run(
            invocation(plain, .ensure, permissions: .allMutations))
        #expect(alone.exitCode == 70)
        #expect(alone.envelope.message == "bootstrap step(s) failed: condaDetect")
    }

    /// **Second review 1.** A refusal the followed job reported ends `ensure`
    /// as a failure under the refusal's own code, with its own repair, in
    /// which the site is named. The job here was submitted for an earlier
    /// plan that replaced the environment file, and the file had changed by
    /// the time the job reached it.
    @Test func ensureWhoseFollowedJobWasRefusedCarriesTheRefusalsOwnCode() async throws {
        let harness = try makeHarness("ensure-bootstrap-refused")
        await scriptUnbootstrappedSite(harness)
        try harness.operationStore.recordPendingBootstrapJob(
            ClusterPendingBootstrapJob(
                siteID: "test-cluster", jobID: "4243",
                statusFile: "/scratch/me/ws/b.status", planHash: "the-earlier-plan",
                submittedAt: Date(timeIntervalSince1970: 900)))
        let found = String(repeating: "c", count: 64)
        await scriptBootstrapJob(
            harness, jobID: "4243",
            status: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-code-1 job=4243 exit=1",
                #"{"ok":false,"steps":{"envFile":"failed"},"#
                    + #""envFile":"/home/me/steerlab-cluster.env","prefix":"/p","#
                    + #""envFileOutcome":"changed","envFileInstalledSha256":"\#(found)"}"#,
            ],
            submits: false)

        let refused = await harness.runner.run(
            invocation(harness, .ensure, permissions: [.bootstrap]))
        #expect(refused.exitCode == 70)
        #expect(refused.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(refused.envelope.nextAction == nil)
        let error = try #require(refused.envelope.error)
        #expect(error.code == "environmentFileChanged")
        #expect(error.reason == refused.envelope.message)
        #expect(
            refused.envelope.message.hasPrefix(
                "the environment file /home/me/steerlab-cluster.env is not the file the "
                    + "reviewed plan saw (it is now sha256 cccccccccccc), so it was not "
                    + "replaced and the file is as it was (job 4243 was submitted for the "
                    + "reviewed plan the-earlier-"))
        #expect(
            error.repairAction.hasPrefix(
                "Plan again: `steerlab-cli cluster bootstrap plan --site test-cluster "
                    + "--replace-env-file` shows the difference against the file as it is "
                    + "now, and prints the plan hash to apply. Then run `steerlab-cli "
                    + "cluster ensure --site test-cluster --target connected "
                    + "--allow-bootstrap` again, with any other option this invocation "
                    + "was given, which submits a new bootstrap job"))
        #expect(!error.repairAction.contains("<id>"))
        #expect(await submitCount(harness) == 0)
        // `diagnose` lists the operation under the refusal's own code.
        let diagnosed = await harness.runner.run(invocation(harness, .diagnose))
        #expect(
            diagnosed.envelope.operations?.contains {
                $0.failureCode == "environmentFileChanged"
                    && $0.repairAction == error.repairAction
            } == true)

        // A second ensure submits a job for its own plan.
        await scriptBootstrapJob(
            harness, jobID: "4250",
            status: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-code-1 job=4250 exit=1",
                #"{"ok":false,"steps":{"condaDetect":"failed"},"envFile":"/e","prefix":"/p"}"#,
            ])
        _ = await harness.runner.run(invocation(harness, .ensure, permissions: [.bootstrap]))
        #expect(await submitCount(harness) == 1)
    }

    /// **Second review 4.** `ensure` that follows an earlier plan's job to
    /// success goes on up the ladder on the environment that job built, and
    /// its answer says whose result that is. A job it submits itself adds
    /// nothing to the answer.
    @Test func ensureThatFollowedAnEarlierPlansJobToSuccessSaysWhoseResultItIs() async throws {
        let done = [
            "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
            #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                + #""envFileOutcome":"installed"}"#,
        ]
        let harness = try makeHarness("ensure-followed-earlier")
        await scriptUnbootstrappedSite(harness, sourcesAfterTheJob: true)
        try harness.operationStore.recordPendingBootstrapJob(
            ClusterPendingBootstrapJob(
                siteID: "test-cluster", jobID: "4242",
                statusFile: "/scratch/me/ws/b.status", planHash: "the-earlier-plan",
                submittedAt: Date(timeIntervalSince1970: 900)))
        await scriptBootstrapJob(harness, jobID: "4242", status: done, submits: false)

        let followed = await harness.runner.run(
            invocation(harness, .ensure, permissions: [.bootstrap]))
        #expect(followed.envelope.error == nil)
        #expect(followed.envelope.state != ClusterLifecycleState.failed.rawValue)
        #expect(await submitCount(harness) == 0)
        #expect(await harness.shell.callCount(containing: "STEERLAB_RENDERED_ENV_EOF") == 0)
        let sentence =
            "; the bootstrap step followed a job that this invocation did not submit, and "
            + "this is that job's result: bootstrap ok — job 4242 — env /p (job 4242 was "
            + "submitted for the reviewed plan the-earlier-, and that is not the plan this "
            + "site's profile and settings give now"
        #expect(followed.envelope.message.contains(sentence), "\(followed.envelope.message)")
        // The bootstrap rung is satisfied by that job's environment, and the
        // ladder went on past it.
        #expect(followed.envelope.step != "bootstrapPlan")
        #expect(
            followed.envelope.plan?.first { $0.step == "bootstrapApply" }?.satisfied == true)

        // A job this invocation submitted: nothing is added.
        let own = try makeHarness("ensure-own-job")
        await scriptUnbootstrappedSite(own, sourcesAfterTheJob: true)
        await scriptBootstrapJob(own, jobID: "4242", status: done)
        let submitted = await own.runner.run(
            invocation(own, .ensure, permissions: [.bootstrap]))
        #expect(await submitCount(own) == 1)
        #expect(!submitted.envelope.message.contains("did not submit"))
    }

    // MARK: ensure and connect, when any step ran and failed
    //
    // `cluster ensure` and `cluster connect` answered from the plan made
    // before the step, so a step that ran and failed read as `planned`, exit
    // 0, with the next action `cluster ensure`. Each such step now ends the
    // command as `failed` (exit 70), with the step's own message, the code
    // the single-step verb gives the same failure, and a repair that ends
    // with the command to repeat. The single-step verbs answer as they did,
    // apart from what their messages now add.

    /// What the answer of a step that ran and failed has on the command
    /// line, whichever step it is and whichever of `ensure` and `connect`
    /// ran it: in the envelope, in the document, in the text, and in the
    /// operation record.
    private func expectFailedStep(
        _ outcome: ClusterCLIOutcome, _ harness: Harness, step: String, code: String,
        message: String, repair: String,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        #expect(outcome.exitCode == 70, sourceLocation: sourceLocation)
        #expect(
            outcome.envelope.state == ClusterLifecycleState.failed.rawValue,
            sourceLocation: sourceLocation)
        #expect(outcome.envelope.step == step, sourceLocation: sourceLocation)
        #expect(outcome.envelope.message == message, sourceLocation: sourceLocation)
        #expect(outcome.envelope.nextAction == nil, sourceLocation: sourceLocation)
        #expect(outcome.envelope.retryAfterSeconds == nil, sourceLocation: sourceLocation)
        let error = try #require(outcome.envelope.error, sourceLocation: sourceLocation)
        #expect(error.code == code, sourceLocation: sourceLocation)
        #expect(error.reason == message, sourceLocation: sourceLocation)
        #expect(error.repairAction == repair, sourceLocation: sourceLocation)
        #expect(!error.repairAction.contains("<id>"), sourceLocation: sourceLocation)

        let document = try #require(
            try JSONSerialization.jsonObject(with: Data(try outcome.envelope.jsonText().utf8))
                as? [String: Any],
            sourceLocation: sourceLocation)
        #expect(document["state"] as? String == "failed", sourceLocation: sourceLocation)
        #expect(document["step"] as? String == step, sourceLocation: sourceLocation)
        #expect(document["nextAction"] == nil, sourceLocation: sourceLocation)
        let documentError = document["error"] as? [String: Any]
        #expect(documentError?["code"] as? String == code, sourceLocation: sourceLocation)
        #expect(
            documentError?["repairAction"] as? String == repair,
            sourceLocation: sourceLocation)

        let text = ClusterCLIRenderer.humanText(outcome.envelope)
        #expect(
            text.contains("  error [\(code)]: \(message)"), sourceLocation: sourceLocation)
        #expect(
            text.contains("  repair: \(repair.prefix(60))"), sourceLocation: sourceLocation)

        let record = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == outcome.envelope.operationID },
            sourceLocation: sourceLocation)
        #expect(record.state == .failed, sourceLocation: sourceLocation)
        #expect(record.failureCode == code, sourceLocation: sourceLocation)
        #expect(record.repairAction == repair, sourceLocation: sourceLocation)
    }

    /// The repair every single-step verb gives a failure that names none of
    /// its own. Unchanged in this round.
    private static let inspectTheLayer =
        "inspect the failing layer with `cluster status --site test-cluster`"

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

    private static let rsyncSaid = [
        "rsync: [sender] change_dir \"/payload/Server\" failed: No such file or directory (2)",
        "",
        "rsync error: some files/attrs were not transferred (see previous errors) "
            + "(code 23) at main.c(1338) [sender=3.2.7]",
        "",
    ]

    /// The defect as it was reported: a push whose rsync exits 23. `ensure`
    /// answered `planned`, exit 0, "no server payload is deployed at this
    /// site [payload: absent]", next action `cluster ensure`.
    @Test func ensureWhosePushFailedSaysWhatRsyncSaidAndSoDoesPush() async throws {
        let harness = try makeHarness("ensure-push-failed")
        _ = try installVerifiablePayload(harness)
        await scriptHealthySite(harness)
        await harness.shell.on(ClusterProvisioner.deploymentManifestFileName, exit: 1)
        await harness.shell.on("/usr/bin/rsync", exit: 23, lines: Self.rsyncSaid)
        let message = "rsync exited 23 — is the ControlMaster still alive? Its output "
            + "ended: rsync error: some files/attrs were not transferred (see previous "
            + "errors) (code 23) at main.c(1338) [sender=3.2.7]"

        let failed = await harness.runner.run(
            invocation(harness, .ensure, target: .codeDeployed, permissions: [.push]))
        try expectFailedStep(
            failed, harness, step: "pushCode", code: "pushCodeFailed", message: message,
            repair: "Find the cause first: the message says what failed, and ends with "
                + "how rsync's output ended where rsync ran. Correct it on this Mac, "
                + "where the payload is, or on the site, where it is pushed to. Then run "
                + "`steerlab-cli cluster ensure --site test-cluster --target "
                + "code-deployed --allow-push` again, with any other option this "
                + "invocation was given, which pushes the server payload again. A repeat "
                + "before the cause is corrected fails the same way.")
        #expect(!failed.envelope.changed)
        #expect(!failed.envelope.message.contains("no server payload is deployed"))
        // The layer is still reported, and is still what it was.
        #expect(failed.envelope.layers?.first { $0.layer == "payload" }?.state == "absent")
        // The command the repair names parses, and is this invocation.
        let again = try ClusterCLIParser.parse([
            "ensure", "--site", "test-cluster", "--target", "code-deployed", "--allow-push",
        ])
        #expect(again.verb == .ensure)
        #expect(again.target == .codeDeployed)
        #expect(again.permissions == [.push])

        // `cluster push` gives the same failure the same code and the same
        // message. Its state, exit code, and repair are as they were.
        let push = await harness.runner.run(invocation(harness, .push))
        #expect(push.exitCode == 70)
        #expect(push.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(push.envelope.error?.code == "pushCodeFailed")
        #expect(push.envelope.message == message)
        #expect(push.envelope.error?.repairAction == Self.inspectTheLayer)

        // A missing permission is a boundary, as it was.
        let unpermitted = await harness.runner.run(
            invocation(harness, .ensure, target: .codeDeployed))
        #expect(unpermitted.exitCode == 11)
        #expect(unpermitted.envelope.state == ClusterLifecycleState.needsApproval.rawValue)
        #expect(unpermitted.envelope.error == nil)
        #expect(unpermitted.envelope.nextAction?.missingPermissionFlags == ["--allow-push"])
    }

    /// Exit 255 is ssh's own. The message says that the session was lost,
    /// in `ensure` and in `cluster push`, and the repair `ensure` gives is
    /// about the session and not about the site or its profile.
    @Test func ensureWhosePushLostItsSessionSaysSoAndRepairsTheSession() async throws {
        let harness = try makeHarness("ensure-push-session")
        _ = try installVerifiablePayload(harness)
        await scriptHealthySite(harness)
        await harness.shell.on(ClusterProvisioner.deploymentManifestFileName, exit: 1)
        await harness.shell.on(
            "/usr/bin/rsync", exit: 255,
            lines: ["rsync error: unexplained error (code 255) at io.c(232) [sender=3.2.7]"])
        let message = "rsync exited 255 — is the ControlMaster still alive? The SSH "
            + "session to the site was lost, most likely: 255 is the exit code ssh gives for a failure of its own. Its output ended: "
            + "rsync error: unexplained error (code 255) at io.c(232) [sender=3.2.7]"

        let failed = await harness.runner.run(
            invocation(harness, .ensure, target: .codeDeployed, permissions: [.push]))
        try expectFailedStep(
            failed, harness, step: "pushCode", code: "pushCodeFailed", message: message,
            repair: Self.sessionRepair
                + ". Then run `steerlab-cli cluster ensure --site test-cluster --target "
                + "code-deployed --allow-push` again, with any other option this "
                + "invocation was given, which pushes the server payload again. A repeat "
                + "while the session is not alive stops at the authentication step.")
        // Both commands the repair names first parse.
        #expect(try ClusterCLIParser.parse(["auth", "status", "--site", "test-cluster"]).verb
            == .authStatus)
        #expect(try ClusterCLIParser.parse(["auth", "open", "--site", "test-cluster"]).verb
            == .authOpen)

        let push = await harness.runner.run(invocation(harness, .push))
        #expect(push.exitCode == 70)
        #expect(push.envelope.error?.code == "pushCodeFailed")
        #expect(push.envelope.message == message)
        #expect(push.envelope.error?.repairAction == Self.inspectTheLayer)
    }

    /// A bootstrap plan that is refused leaves nothing to apply. `ensure`
    /// and `connect` both run the plan (it is read-only and needs no
    /// permission), and both answer the refusal under its own code, with its
    /// own repair.
    @Test func ensureAndConnectWhoseBootstrapPlanWasRefusedCarryTheRefusalsOwnCode()
        async throws
    {
        let harness = try makeHarness("ensure-plan-refused")
        await scriptUnbootstrappedSite(harness)
        // The script's own dry run says it will keep a file that this plan
        // says it will install.
        await scriptDryRun(harness, outcome: "kept", installed: "absent", needle: "--dry-run")
        let message = "this plan says the environment file ~/steerlab-cluster.env will be "
            + "installed, and the bootstrap script's own dry run says it will be kept — "
            + "the two must agree, so nothing was planned"
        let itsOwnRepair = "Deploy the current payload with `steerlab-cli cluster push "
            + "--site test-cluster`, then plan again; if the site's profile names its "
            + "own bootstrap script (environment.bootstrapPath), that script must pass "
            + "--replace-env-file, --env-file-sha256, and --expect-installed-env-sha256 "
            + "through and print bootstrap.sh's report line. "
        let whatARepeatDoes = " again, with any other option this invocation was given, "
            + "which makes the bootstrap plan again, a dry run that changes nothing on "
            + "the site. A repeat before the cause is corrected fails the same way."

        let ensured = await harness.runner.run(
            invocation(harness, .ensure, permissions: [.bootstrap]))
        try expectFailedStep(
            ensured, harness, step: "bootstrapPlan", code: "bootstrapPlanDisagrees",
            message: message,
            repair: itsOwnRepair
                + "Then run `steerlab-cli cluster ensure --site test-cluster --target "
                + "connected --allow-bootstrap`" + whatARepeatDoes)
        #expect(await submitCount(harness) == 0)

        let connected = await harness.runner.run(invocation(harness, .connect))
        try expectFailedStep(
            connected, harness, step: "bootstrapPlan", code: "bootstrapPlanDisagrees",
            message: message,
            repair: itsOwnRepair
                + "Then run `steerlab-cli cluster connect --site test-cluster`"
                + whatARepeatDoes)

        // `cluster bootstrap plan` answers the same refusal as it did: a
        // request this site cannot carry out as it stands, `blocked`, 64.
        let plan = await harness.runner.run(invocation(harness, .bootstrapPlan))
        #expect(plan.exitCode == 64)
        #expect(plan.envelope.state == ClusterLifecycleState.blocked.rawValue)
        #expect(plan.envelope.error?.code == "bootstrapPlanDisagrees")
        #expect(plan.envelope.message == message)

        // A plan that is made, and an apply that is not permitted: a
        // boundary, as it was, under both commands.
        let planned = try makeHarness("connect-plan-then-boundary")
        await scriptUnbootstrappedSite(planned)
        await scriptDryRun(planned, outcome: "installed", installed: "absent", needle: "--dry-run")
        let stopped = await planned.runner.run(invocation(planned, .connect))
        #expect(stopped.exitCode == 11)
        #expect(stopped.envelope.state == ClusterLifecycleState.needsApproval.rawValue)
        #expect(stopped.envelope.step == "bootstrapApply")
        #expect(stopped.envelope.error == nil)
        #expect(stopped.envelope.nextAction?.missingPermissionFlags == ["--allow-bootstrap"])
    }

    /// A dry run that failed and named no cause: the plan step's own code,
    /// and a message that says how the dry run's output ended.
    @Test func ensureWhoseDryRunFailedSaysHowItsOutputEnded() async throws {
        let harness = try makeHarness("ensure-dry-run-failed")
        await scriptUnbootstrappedSite(harness)
        await harness.shell.on(
            "--dry-run", exit: 127,
            lines: ["bash: Server/scripts/bootstrap.sh: No such file or directory"])
        let message = "dry run produced no machine-readable plan (exit 127). Its output "
            + "ended: bash: Server/scripts/bootstrap.sh: No such file or directory"

        let failed = await harness.runner.run(
            invocation(harness, .ensure, target: .bootstrapped, permissions: [.bootstrap]))
        try expectFailedStep(
            failed, harness, step: "bootstrapPlan", code: "bootstrapPlanFailed",
            message: message,
            repair: "Find the cause first: the message says what failed, and "
                + "`steerlab-cli cluster bootstrap plan --site test-cluster` prints the "
                + "whole dry run. Correct it on the site or in the site profile. Then run "
                + "`steerlab-cli cluster ensure --site test-cluster --target bootstrapped "
                + "--allow-bootstrap` again, with any other option this invocation was "
                + "given, which makes the bootstrap plan again, a dry run that changes "
                + "nothing on the site. A repeat before the cause is corrected fails the "
                + "same way.")

        // The single-step verb: the same code and message, `failed`, 70.
        let plan = await harness.runner.run(invocation(harness, .bootstrapPlan))
        #expect(plan.exitCode == 70)
        #expect(plan.envelope.error?.code == "bootstrapPlanFailed")
        #expect(plan.envelope.message == message)
        #expect(plan.envelope.error?.repairAction == Self.inspectTheLayer)
    }

    @Test func ensureWhoseControllerSubmissionFailedSaysWhatSbatchSaid() async throws {
        let harness = try makeHarness("ensure-controller-failed")
        await scriptHealthySite(harness)
        await harness.shell.on("squeue", exit: 0, lines: [])
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on(
            "&& sbatch ", exit: 1,
            lines: [
                "sbatch: error: Batch job submission failed: Invalid account or "
                    + "account/partition combination specified"
            ])
        let message = "sbatch did not report a job id (exit 1) — check "
            + "partition/walltime/account for this site. Its output ended: sbatch: error: "
            + "Batch job submission failed: Invalid account or account/partition "
            + "combination specified"

        let failed = await harness.runner.run(
            invocation(harness, .ensure, permissions: [.controllerStart]))
        try expectFailedStep(
            failed, harness, step: "controllerStart", code: "controllerStartFailed",
            message: message,
            repair: "Find the cause first: the message says what failed, and ends with "
                + "how the submission's output ended. Correct it on the site or in the "
                + "site profile. Then run `steerlab-cli cluster ensure --site test-cluster "
                + "--target connected --allow-controller-start` again, with any other "
                + "option this invocation was given, which submits a controller job again "
                + "where none is recorded as running or queued for the site, and the last "
                + "one recorded did not end before serving. A repeat before the cause is "
                + "corrected fails the same way.")
        #expect(harness.operationStore.lastControllerJobID(forSite: "test-cluster") == nil)

        // `cluster controller start`: the same code and message, as it was.
        let start = await harness.runner.run(invocation(harness, .controllerStart))
        #expect(start.exitCode == 70)
        #expect(start.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(start.envelope.error?.code == "controllerStartFailed")
        #expect(start.envelope.message == message)
        #expect(start.envelope.error?.repairAction == Self.inspectTheLayer)

        // A job that is queued is a wait, as it was: nothing is submitted
        // beside it, and there is no error.
        let queued = try makeHarness("ensure-controller-queued")
        await scriptHealthySite(queued, controllerState: "PENDING|Resources")
        await queued.shell.on("serverd.host", exit: 1)
        try seedControllerJob(queued)
        let waiting = await queued.runner.run(
            invocation(queued, .ensure, permissions: .allMutations))
        #expect(waiting.exitCode == 12)
        #expect(waiting.envelope.state == ClusterLifecycleState.pending.rawValue)
        #expect(waiting.envelope.step == "controllerWait")
        #expect(waiting.envelope.error == nil)
        #expect(waiting.envelope.retryAfterSeconds == 30)
        #expect(await queued.shell.callCount(containing: "&& sbatch ") == 0)

        // A scheduler that cannot be read is retryable, as it was.
        await queued.shell.on("squeue", exit: 255, lines: ["ssh: timed out"])
        let unread = await queued.runner.run(
            invocation(queued, .ensure, permissions: .allMutations))
        #expect(unread.exitCode == 13)
        #expect(unread.envelope.error == nil)
        #expect(await queued.shell.callCount(containing: "&& sbatch ") == 0)
    }

    /// `cluster controller stop` says what `scancel` said. Its state, its
    /// exit code, and its code are as they were.
    @Test func controllerStopSaysWhatScancelSaid() async throws {
        let harness = try makeHarness("controller-stop-failed")
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        await harness.shell.on(
            "scancel", exit: 1,
            lines: ["scancel: error: Kill job error on job id 4242: Invalid job id specified"])

        let stopped = await harness.runner.run(invocation(harness, .controllerStop))
        #expect(stopped.exitCode == 70)
        #expect(stopped.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(stopped.envelope.error?.code == "controllerStartFailed")
        #expect(
            stopped.envelope.message
                == "scancel exited 1 — the job may already be gone. Its output ended: "
                + "scancel: error: Kill job error on job id 4242: Invalid job id specified")
        #expect(stopped.envelope.error?.repairAction == Self.inspectTheLayer)
        #expect(stopped.envelope.schedulerJobID == "4242")
    }

    /// The forward. `ensure` and `connect` answer `failed` under
    /// `tunnelOpenFailed`; `cluster tunnel open` answers the same outcome as
    /// it did, `degraded` (13) with no error.
    @Test func ensureAndConnectWhoseForwardCouldNotBeOpenedAnswerFailed() async throws {
        let harness = try makeHarness("ensure-tunnel-failed", storedToken: Self.secretToken)
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        harness.tunnel.cannotOpen = ClusterTunnelOpenOutcome(
            observation: .conflicted(localPort: 8712, reason: "bind: Address already in use"),
            message: "could not install the SSH forward: bind: Address already in use",
            commandExitCode: 1)
        let message = "could not install the SSH forward: bind: Address already in use"
        let first = "Find the cause first: the message says what kept the forward from "
            + "opening. Correct it on this Mac, where the forward listens. "
        let last = " again, with any other option this invocation was given, which opens "
            + "the forward again. A repeat before the cause is corrected fails the same "
            + "way."

        let ensured = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        try expectFailedStep(
            ensured, harness, step: "tunnelOpen", code: "tunnelOpenFailed", message: message,
            repair: first
                + "Then run `steerlab-cli cluster ensure --site test-cluster --target "
                + "connected --allow-push --allow-bootstrap --allow-controller-start`"
                + last)

        let connected = await harness.runner.run(invocation(harness, .connect))
        try expectFailedStep(
            connected, harness, step: "tunnelOpen", code: "tunnelOpenFailed",
            message: message,
            repair: first + "Then run `steerlab-cli cluster connect --site test-cluster`"
                + last)
        #expect(try harness.repository.site(id: "test-cluster")?.lastEndpoint == nil)

        // The single-step verb is unchanged.
        let single = await harness.runner.run(invocation(harness, .tunnelOpen))
        #expect(single.exitCode == 13)
        #expect(single.envelope.state == ClusterLifecycleState.degraded.rawValue)
        #expect(single.envelope.error == nil)
        #expect(single.envelope.message == message)
        #expect(single.envelope.retryAfterSeconds == 15)

        // The master the forward is asked of is gone.
        harness.tunnel.cannotOpen = ClusterTunnelOpenOutcome(
            observation: .conflicted(localPort: 8712, reason: "Control socket connect"),
            message: "could not install the SSH forward: Control socket connect. The SSH "
                + "session to the site was lost, most likely: 255 is the exit code ssh gives for a failure of its own.",
            commandExitCode: 255)
        let lost = await harness.runner.run(invocation(harness, .connect))
        try expectFailedStep(
            lost, harness, step: "tunnelOpen", code: "tunnelOpenFailed",
            message: "could not install the SSH forward: Control socket connect. The SSH "
                + "session to the site was lost, most likely: 255 is the exit code ssh gives for a failure of its own.",
            repair: Self.sessionRepair
                + ". Then run `steerlab-cli cluster connect --site test-cluster` again, "
                + "with any other option this invocation was given, which opens the "
                + "forward again. A repeat while the session is not alive stops at the "
                + "authentication step.")
    }

    /// The port is held by a forward the Mac app records as its own. Under
    /// `connect` it is a wait where the forward points at this site's server,
    /// and a failure where it points somewhere else, with the act in the app
    /// that closes it. `cluster tunnel open` keeps its state and exit code
    /// for both, and its message says which it is.
    @Test func aPortTheMacAppsForwardHoldsWaitsOrFailsByWhereItPoints() async throws {
        let awaits = "the forward on 127.0.0.1:8712 is the Mac app's, and it points at "
            + "c4-12:8080, where this site's server is now. The server behind it does "
            + "not answer yet (no answer). A repeat adopts the forward once the server "
            + "answers."
        let elsewhere = "127.0.0.1:8712 is held by the Mac app's forward, which points at "
            + "c4-11:8080. That is not where this site's server is now (c4-12:8080), and "
            + "nothing answers as a SteerLab server through it (no answer)."
        let inTheApp = "In the Mac app, choose Disconnect in the connection menu (the "
            + "toolbar menu that shows the connection's state), which closes the app's "
            + "forward. Where that menu has no Disconnect, an earlier run of the app left "
            + "the forward open: select the SSH site the forward was for, choose Connect, "
            + "which cancels the forward that was left before it opens one, and then "
            + "choose Disconnect"

        let waiting = try makeHarness("connect-app-forward-waits", storedToken: Self.secretToken)
        await scriptHealthySite(waiting)
        try seedControllerJob(waiting)
        waiting.tunnel.cannotOpen = ClusterTunnelOpenOutcome(
            observation: .conflicted(localPort: 8712, reason: awaits), message: awaits,
            appForward: .awaitsItsServer)
        let wait = await waiting.runner.run(invocation(waiting, .connect))
        #expect(wait.exitCode == 13)
        #expect(wait.envelope.state == ClusterLifecycleState.degraded.rawValue)
        #expect(wait.envelope.step == "tunnelOpen")
        #expect(wait.envelope.error == nil)
        #expect(wait.envelope.retryAfterSeconds == 15)
        #expect(wait.envelope.message == awaits)
        #expect(wait.envelope.nextAction?.verb == "cluster connect")
        #expect(wait.envelope.nextAction?.requiresHuman == false)
        #expect(!(try wait.envelope.jsonText()).contains("Disconnect"))
        // The single-step verb: its state and exit code, and the same words.
        let waitAlone = await waiting.runner.run(invocation(waiting, .tunnelOpen))
        #expect(waitAlone.exitCode == 13)
        #expect(waitAlone.envelope.state == ClusterLifecycleState.degraded.rawValue)
        #expect(waitAlone.envelope.error == nil)
        #expect(waitAlone.envelope.retryAfterSeconds == 15)
        #expect(waitAlone.envelope.message == awaits)
        #expect(waitAlone.envelope.nextAction == nil)

        let held = try makeHarness("connect-app-forward-elsewhere", storedToken: Self.secretToken)
        await scriptHealthySite(held)
        try seedControllerJob(held)
        held.tunnel.cannotOpen = ClusterTunnelOpenOutcome(
            observation: .conflicted(localPort: 8712, reason: elsewhere), message: elsewhere,
            appForward: .pointsElsewhere)
        let failed = await held.runner.run(invocation(held, .connect))
        try expectFailedStep(
            failed, held, step: "tunnelOpen", code: "tunnelOpenFailed", message: elsewhere,
            repair: inTheApp + ". Then run `steerlab-cli cluster connect --site "
                + "test-cluster` again, with any other option this invocation was given, "
                + "which opens the forward again. A repeat before the cause is corrected "
                + "fails the same way.")
        let failedAlone = await held.runner.run(invocation(held, .tunnelOpen))
        #expect(failedAlone.exitCode == 13)
        #expect(failedAlone.envelope.state == ClusterLifecycleState.degraded.rawValue)
        #expect(failedAlone.envelope.error == nil)
        // A person has to act, and waiting changes nothing: no interval.
        #expect(failedAlone.envelope.retryAfterSeconds == nil)
        #expect(failedAlone.envelope.message == elsewhere)
        #expect(
            failedAlone.envelope.nextAction
                == .init(
                    verb: "cluster tunnel open", requiresHuman: true,
                    detail: inTheApp + ". Then run `steerlab-cli cluster tunnel open "
                        + "--site test-cluster` again."))
        // The act is not the SSH login, and the text does not call it one.
        let text = ClusterCLIRenderer.humanText(failedAlone.envelope)
        #expect(text.contains("  next: cluster tunnel open  (a person must act)\n"))
        #expect(!text.contains("a human must authenticate"))
        #expect(!text.contains("retry in"))

        // The forward serves another site: the same state and exit, no
        // interval, and the act says what Disconnect ends.
        let other = try makeHarness("connect-app-forward-other-site", storedToken: Self.secretToken)
        await scriptHealthySite(other)
        try seedControllerJob(other)
        let serves = "127.0.0.1:8712 is held by the Mac app's forward, which serves "
            + "another site: it points at localhost:8080 through other.example.edu. That "
            + "is not where this site's server is now (c4-12:8080 through login.test), "
            + "and nothing answers as a SteerLab server through it (no answer)."
        let act = "The Mac app is connected to another site through this forward. In the "
            + "Mac app, choose Disconnect in the connection menu (the toolbar menu that "
            + "shows the connection's state), which ends the app's connection to that "
            + "site through the forward and frees the port. Where that menu has no "
            + "Disconnect, an earlier run of the app left the forward open: select the "
            + "SSH site the forward was for, choose Connect, which cancels the forward "
            + "that was left before it opens one, and then choose Disconnect"
        other.tunnel.cannotOpen = ClusterTunnelOpenOutcome(
            observation: .conflicted(localPort: 8712, reason: serves), message: serves,
            appForward: .servesAnotherSite)
        let otherFailed = await other.runner.run(invocation(other, .connect))
        try expectFailedStep(
            otherFailed, other, step: "tunnelOpen", code: "tunnelOpenFailed",
            message: serves,
            repair: act + ". Then run `steerlab-cli cluster connect --site test-cluster` "
                + "again, with any other option this invocation was given, which opens "
                + "the forward again. A repeat before the cause is corrected fails the "
                + "same way.")
        let otherAlone = await other.runner.run(invocation(other, .tunnelOpen))
        #expect(otherAlone.exitCode == 13)
        #expect(otherAlone.envelope.retryAfterSeconds == nil)
        #expect(
            otherAlone.envelope.nextAction
                == .init(
                    verb: "cluster tunnel open", requiresHuman: true,
                    detail: act + ". Then run `steerlab-cli cluster tunnel open --site "
                        + "test-cluster` again."))
    }

    /// The remembered port is held by a forward that the records say is
    /// another site's. Nothing is asked through it with this site's token:
    /// the observation derives no endpoint from it, so the server layer is
    /// "unreachable" and the token stays "present", where a probe through
    /// the port would have had it accepted. The plan says why the forward
    /// step is next, and `connect` fails at that step with what holds the
    /// port.
    @Test func aPortAnotherSitesForwardHoldsIsNotAskedWithThisSitesToken() async throws {
        let others = "another site's forward: this command line's forward to node7:8080 "
            + "through other.example.edu, whose SSH session is alive"
        let harness = try makeHarness(
            "held-by-another-site", storedToken: Self.secretToken,
            tunnel: .conflicted(localPort: 8712, reason: others))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)

        var refreshed = invocation(harness, .status)
        refreshed.refresh = true
        let status = await harness.runner.run(refreshed)
        func layer(_ name: String) -> String? {
            status.envelope.layers?.first { $0.layer == name }?.state
        }
        #expect(layer("tunnel") == "conflicted (8712: \(others))")
        #expect(layer("serverHTTP") == "unreachable")
        // The fake server accepts every token it is shown. It was shown none.
        #expect(layer("bearerToken") == "present")
        #expect(status.envelope.endpoint == nil)

        let planned = await harness.runner.run(invocation(harness, .plan))
        #expect(
            planned.envelope.plan?.first { $0.step == "tunnelOpen" }?.reason
                == "127.0.0.1:8712 is held by a forward that is not this site's (\(others)): "
                + "the forward step does not adopt it, and says what holds the port")

        let message = "127.0.0.1:8712 is held by \(others). A SteerLab server answers "
            + "through it, and this site's server is at c4-12:8080 through login.test. "
            + "The forward was not adopted for this site, and was left as it is."
        let close = " `steerlab-cli cluster disconnect` for this site clears the port it "
            + "remembers, and a repeat then opens this site's own forward on another "
            + "port. The other forward stays as it is."
        harness.tunnel.cannotOpen = ClusterTunnelOpenOutcome(
            observation: .conflicted(localPort: 8712, reason: message),
            message: message + close, heldByAnotherSitesForward: true)
        let connected = await harness.runner.run(invocation(harness, .connect))
        try expectFailedStep(
            connected, harness, step: "tunnelOpen", code: "tunnelOpenFailed",
            message: message + close,
            repair: "Find the cause first: the message says what kept the forward from "
                + "opening. Correct it on this Mac, where the forward listens. Then run "
                + "`steerlab-cli cluster connect --site test-cluster` again, with any "
                + "other option this invocation was given, which opens the forward "
                + "again. A repeat before the cause is corrected fails the same way.")
        // Nothing was registered, and the token the Keychain holds is as it was.
        #expect(try harness.repository.site(id: "test-cluster")?.lastEndpoint == nil)

        // `tunnel open` and `tunnel status` say the same of the port, with
        // no interval: the port stays held however long a caller waits.
        let opened = await harness.runner.run(invocation(harness, .tunnelOpen))
        #expect(opened.exitCode == 13)
        #expect(opened.envelope.state == ClusterLifecycleState.degraded.rawValue)
        #expect(opened.envelope.message == message + close)
        #expect(opened.envelope.retryAfterSeconds == nil)
        let read = await harness.runner.run(invocation(harness, .tunnelStatus))
        #expect(read.exitCode == 13)
        #expect(read.envelope.message == "tunnel: conflicted (8712: \(others))")
        #expect(read.envelope.retryAfterSeconds == nil)
        // Any other forward that could not be opened keeps its interval.
        harness.tunnel.cannotOpen = ClusterTunnelOpenOutcome(
            observation: .conflicted(localPort: 8712, reason: "no free local port"),
            message: "no free local port")
        let other = await harness.runner.run(invocation(harness, .tunnelOpen))
        #expect(other.exitCode == 13)
        #expect(other.envelope.retryAfterSeconds == 15)
    }

    /// `tunnel close` and `disconnect` for a site whose remembered port
    /// another site's forward holds. The cancel names this site's own
    /// forward, so it removes nothing, and the answer used to be "was not
    /// removed", `degraded`, with an interval, and no word of whose the
    /// forward is. The site has no forward of its own there: that is the
    /// answer, and `disconnect` clears the port the site remembers.
    @Test func aPortAnotherSitesForwardHoldsLeavesNothingOfThisSitesToClose() async throws {
        let others = "another site's forward: this command line's forward to node7:8080 "
            + "through other.example.edu, whose SSH session is what listens on the port"
        let nothing = "no forward of its own on 127.0.0.1:8712 to close: the port is held "
            + "by \(others), and that forward was left as it is"
        let notRemoved = "the forward on 127.0.0.1:8712 was not removed: ssh -O cancel "
            + "exited 255"
        func held(_ name: String) async throws -> Harness {
            let harness = try makeHarness(
                name, storedToken: Self.secretToken,
                tunnel: .conflicted(localPort: 8712, reason: others))
            await scriptHealthySite(harness)
            try seedControllerJob(harness)
            harness.tunnel.cannotClose = notRemoved
            return harness
        }

        let closing = try await held("close-held-by-another-site")
        let closed = await closing.runner.run(invocation(closing, .tunnelClose))
        #expect(closed.exitCode == 0)
        #expect(closed.envelope.state == ClusterLifecycleState.ready.rawValue)
        #expect(closed.envelope.message == "Test Cluster has \(nothing)")
        #expect(!closed.envelope.changed)
        #expect(closed.envelope.retryAfterSeconds == nil)
        #expect(
            closed.envelope.layers?.first { $0.layer == "tunnel" }?.state
                == "conflicted (8712: \(others))")
        // The cancel was still tried: it names this site's own forward.
        #expect(closing.tunnel.closeCount == 1)

        let leaving = try await held("disconnect-held-by-another-site")
        _ = try leaving.repository.noteConnection(
            siteID: "test-cluster", endpoint: "http://127.0.0.1:8712",
            serverBuild: "steerlab-server 0.1.0", now: Date(timeIntervalSince1970: 950))
        let left = await leaving.runner.run(invocation(leaving, .disconnect))
        #expect(left.exitCode == 0)
        #expect(left.envelope.state == ClusterLifecycleState.ready.rawValue)
        #expect(
            left.envelope.message
                == "cleared Test Cluster's registered endpoint (the Keychain token is "
                + "untouched). The site had \(nothing)")
        #expect(left.envelope.changed)
        #expect(left.envelope.retryAfterSeconds == nil)
        #expect(try leaving.repository.site(id: "test-cluster")?.lastEndpoint == nil)

        // A forward of this site's own that the cancel did not remove is
        // the failure it was, for both verbs.
        for verb in [ClusterCLIVerb.tunnelClose, .disconnect] {
            let own = try makeHarness(
                "own-forward-not-removed-\(verb == .disconnect ? "disconnect" : "close")",
                storedToken: Self.secretToken,
                tunnel: .up(localPort: 8712))
            await scriptHealthySite(own)
            try seedControllerJob(own)
            own.tunnel.cannotClose = notRemoved
            let failed = await own.runner.run(invocation(own, verb))
            #expect(failed.exitCode == 13, "\(verb)")
            #expect(failed.envelope.message.hasSuffix(notRemoved), "\(verb)")
            #expect(failed.envelope.retryAfterSeconds == 15, "\(verb)")
        }
    }

    /// `cluster tunnel open` for a forward it left as it is, because what
    /// answers behind it is not this site's server. The forward is up, so
    /// the state stays `ready`, exit 0, with the endpoint. It used to say
    /// what answers only in its message. The envelope now carries an
    /// advisory, as a sentence and as fields: the `serverHTTP` layer, a
    /// warning, what answered, and the repair, which is `cluster connect`.
    /// The text output prints it as it prints every advisory.
    @Test func tunnelOpenAdvisesWhereSomethingElseAnswersBehindAForwardItLeft() async throws {
        let left = "the forward on 127.0.0.1:8712 is this command line's own, and it points "
            + "at c4-12:8080, where this site's server is now. What answers there is not "
            + "this site's server (HTTP 404: Not Found). The forward was left as it is."
        let harness = try makeHarness(
            "tunnel-open-advisory", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        harness.tunnel.cannotOpen = ClusterTunnelOpenOutcome(
            observation: .up(localPort: 8712), message: left, changed: false,
            notThisSitesServer: "HTTP 404: Not Found")

        let outcome = await harness.runner.run(invocation(harness, .tunnelOpen))
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.state == ClusterLifecycleState.ready.rawValue)
        #expect(outcome.envelope.message == left)
        #expect(outcome.envelope.endpoint == "http://127.0.0.1:8712")
        #expect(!outcome.envelope.changed)
        #expect(outcome.envelope.error == nil)
        #expect(outcome.envelope.nextAction == nil)
        #expect(outcome.envelope.retryAfterSeconds == nil)
        let found = "what answers through the forward on 127.0.0.1:8712 is not this site's "
            + "server (HTTP 404: Not Found)"
        let repair = "Run `steerlab-cli cluster connect --site test-cluster`, which says "
            + "what answered and where to look."
        #expect(outcome.envelope.advisories == ["identityMismatch: \(found). \(repair)"])
        #expect(
            outcome.envelope.advisoryDetails
                == [
                    .init(
                        layer: "serverHTTP", code: "identityMismatch", severity: "warning",
                        message: found, repairAction: repair)
                ])
        let text = ClusterCLIRenderer.humanText(outcome.envelope)
        #expect(text.contains("  ADVISORY: identityMismatch: \(found). \(repair)\n"))
        let json = try outcome.envelope.jsonText()
        #expect(json.contains(#""layer":"serverHTTP""#) || json.contains(#""layer" : "serverHTTP""#))

        // A forward that was opened, with nothing said of what answers
        // behind it, carries no advisory.
        let opened = try makeHarness("tunnel-open-no-advisory", storedToken: Self.secretToken)
        await scriptHealthySite(opened)
        try seedControllerJob(opened)
        let plain = await opened.runner.run(invocation(opened, .tunnelOpen))
        #expect(plain.exitCode == 0)
        #expect(plain.envelope.advisories == nil)
        #expect(plain.envelope.advisoryDetails == nil)
    }

    /// An SSH site with a token stored, behind whose forward something else
    /// answers over HTTP. What shipped before 0.9.25 answered `planned`, exit
    /// 0, at the forward step, on every repeat. It is the registration's
    /// failure, with what answered, under `ensure` and under `connect`.
    @Test func anSSHSiteWithATokenStoredWhoseServerAnswersAsSomethingElseFails()
        async throws
    {
        let lookAt = "`steerlab-cli cluster status --site test-cluster`, which shows the "
            + "`controller`, `tunnel`, and `serverHTTP` layers, and `steerlab-cli cluster "
            + "controller logs --site test-cluster`, which shows what the server wrote"
        for (verb, typed) in [
            (ClusterCLIVerb.connect, "steerlab-cli cluster connect --site test-cluster"),
            (.ensure, "steerlab-cli cluster ensure --site test-cluster --target connected"),
        ] {
            let harness = try makeHarness(
                "mismatch-cli-\(verb.rawValue)", storedToken: Self.secretToken,
                tunnel: .up(localPort: 8712),
                probe: FakeCLIProbe(
                    always: HTTPClusterEndpointProbe.result(
                        forFailure: ClusterClient.ClientError.badResponse(
                            404, #"{"detail":"Not Found"}"#))))
            await scriptHealthySite(harness)
            try seedControllerJob(harness)
            for _ in 0..<3 {
                let outcome = await harness.runner.run(invocation(harness, verb))
                try expectFailedStep(
                    outcome, harness, step: "registerConnection",
                    code: "registerConnectionFailed",
                    message: "the endpoint did not prove its identity (HTTP 404: Not "
                        + "Found) — an open port is not a connection",
                    repair: "Find out what answers at http://127.0.0.1:8712: look at "
                        + "\(lookAt). Then run `\(typed)` again, with any other option "
                        + "this invocation was given, which reads the token from the site "
                        + "again and verifies the endpoint with it. A repeat before the "
                        + "cause is corrected fails the same way.")
                // The layer says what answered.
                #expect(
                    outcome.envelope.layers?.first { $0.layer == "serverHTTP" }?.state
                        == "identityMismatch (HTTP 404: Not Found)")
            }
        }
    }

    /// The registration. A token that was read and not kept, and a server
    /// that refused a stored token, are failures. A token that cannot be
    /// read from the site yet is not: it answers as it did.
    @Test func connectWhoseTokenWasNotStoredOrWasRejectedAnswersFailed() async throws {
        let repair = "Find the cause first: the message says what failed, and "
            + "`steerlab-cli cluster status --site test-cluster` shows the `tunnel`, "
            + "`serverHTTP`, and `bearerToken` layers. Correct it on this Mac or on the "
            + "site. Then run `steerlab-cli cluster connect --site test-cluster` again, "
            + "with any other option this invocation was given, which reads the token "
            + "from the site again and verifies the endpoint with it. A repeat before "
            + "the cause is corrected fails the same way."

        let locked = try makeHarness("connect-token-not-stored", tunnel: .up(localPort: 8712))
        await scriptHealthySite(locked)
        try seedControllerJob(locked)
        locked.secrets.refusesToStore = "the keychain is locked"
        let unsaved = await locked.runner.run(invocation(locked, .connect))
        try expectFailedStep(
            unsaved, locked, step: "registerConnection", code: "registerConnectionFailed",
            message: "the token could not be saved to the Keychain (the keychain is locked)",
            repair: repair)
        #expect(!(try unsaved.envelope.jsonText()).contains(Self.secretToken))

        let refusing = try makeHarness(
            "connect-token-rejected", tunnel: .up(localPort: 8712),
            probe: FakeCLIProbe(rejectsEveryToken: true))
        await scriptHealthySite(refusing)
        try seedControllerJob(refusing)
        let rejected = await refusing.runner.run(invocation(refusing, .connect))
        try expectFailedStep(
            rejected, refusing, step: "registerConnection", code: "registerConnectionFailed",
            message: "the endpoint rejected the stored bearer token", repair: repair)
        #expect(!(try rejected.envelope.jsonText()).contains(Self.secretToken))
        #expect(try refusing.repository.site(id: "test-cluster")?.lastEndpoint == nil)

        // A token that is not on the site yet: a wait, as it was.
        let tokenless = try makeHarness("connect-token-unread", tunnel: .up(localPort: 8712))
        await scriptHealthySite(tokenless)
        await tokenless.shell.on(".steerlab-token", exit: 1, lines: ["cat: No such file"])
        try seedControllerJob(tokenless)
        let unread = await tokenless.runner.run(invocation(tokenless, .connect))
        #expect(unread.exitCode == 0)
        #expect(unread.envelope.state == ClusterLifecycleState.planned.rawValue)
        #expect(unread.envelope.step == "registerConnection")
        #expect(unread.envelope.error == nil)
        #expect(unread.envelope.nextAction?.verb == "cluster ensure")
        // What the command printed is not in the answer.
        #expect(!(try unread.envelope.jsonText()).contains("No such file"))

    }

    /// An endpoint that does not prove its identity at the registration, and
    /// has not refused a token. Nothing answering over HTTP is a wait
    /// (`degraded`, 13, 15 seconds, no error): the server may still be
    /// starting. An HTTP answer that is something else is a failure. Both
    /// used to be `planned`, exit 0.
    @Test func connectToAnEndpointThatDoesNotProveItsIdentityWaitsOrFails() async throws {
        let lookAt = "`steerlab-cli cluster status --site test-cluster`, which shows the "
            + "`controller`, `tunnel`, and `serverHTTP` layers, and `steerlab-cli cluster "
            + "controller logs --site test-cluster`, which shows what the server wrote"

        // No token is stored: the server asks for one when the site is
        // observed, which is an answer, so the plan reaches the registration.
        // The step reads the token from the site, and the probe made with it
        // gets no answer.
        let silent = try makeHarness(
            "connect-identity-silent", tunnel: .up(localPort: 8712),
            probe: FakeCLIProbe(reachable: false))
        await scriptHealthySite(silent)
        try seedControllerJob(silent)
        let waiting = await silent.runner.run(invocation(silent, .connect))
        #expect(waiting.exitCode == 13)
        #expect(waiting.envelope.state == ClusterLifecycleState.degraded.rawValue)
        #expect(waiting.envelope.step == "registerConnection")
        #expect(waiting.envelope.error == nil)
        #expect(waiting.envelope.retryAfterSeconds == 15)
        #expect(
            waiting.envelope.message
                == "the server at http://127.0.0.1:8712 did not answer (no answer), and "
                + "may still be starting")
        #expect(
            waiting.envelope.nextAction
                == .init(
                    verb: "cluster connect",
                    detail: "Run `steerlab-cli cluster connect --site test-cluster` again, "
                        + "which verifies the endpoint again. A server that has just been "
                        + "started takes a short time to answer. Where a repeat keeps "
                        + "answering this, look at \(lookAt)."))
        let text = ClusterCLIRenderer.humanText(waiting.envelope)
        #expect(text.contains("  next: cluster connect\n"))
        #expect(text.contains("  retry in 15s"))
        #expect(!text.contains("error ["))
        #expect(try silent.repository.site(id: "test-cluster")?.lastEndpoint == nil)

        let other = try makeHarness(
            "connect-identity-other", tunnel: .up(localPort: 8712),
            probe: FakeCLIProbe(answersAsSomethingElse: "HTTP 404: Not Found"))
        await scriptHealthySite(other)
        try seedControllerJob(other)
        let failed = await other.runner.run(invocation(other, .connect))
        try expectFailedStep(
            failed, other, step: "registerConnection", code: "registerConnectionFailed",
            message: "the endpoint did not prove its identity (HTTP 404: Not Found) — an "
                + "open port is not a connection",
            repair: "Find out what answers at http://127.0.0.1:8712: look at \(lookAt). "
                + "Then run `steerlab-cli cluster connect --site test-cluster` again, with "
                + "any other option this invocation was given, which reads the token from "
                + "the site again and verifies the endpoint with it. A repeat before the "
                + "cause is corrected fails the same way.")
        #expect(try other.repository.site(id: "test-cluster")?.lastEndpoint == nil)
    }

    /// A site reached directly, whose server asks for a token, with none
    /// stored on this Mac. A person has to save the token, so the answer is
    /// the state for that (exit 10) with no error and no interval, and it
    /// names the act. It used to be `planned`, exit 0, "repeat this".
    @Test func connectToAServerThatAsksForATokenWhereNoneIsStoredNeedsAPerson()
        async throws
    {
        let direct = ClusterSiteProfile(
            name: "Test Cluster",
            transport: .direct(baseURL: URL(string: "http://127.0.0.1:8080")!),
            topology: .externalServer)
        let harness = try makeHarness("connect-direct-no-token", profile: direct)
        let message = "the server at http://127.0.0.1:8080 asks for a bearer token, and "
            + "none is stored for this site on this Mac"

        for (verb, typed) in [
            (ClusterCLIVerb.connect, "steerlab-cli cluster connect --site test-cluster"),
            (.ensure, "steerlab-cli cluster ensure --site test-cluster --target connected"),
        ] {
            let outcome = await harness.runner.run(invocation(harness, verb))
            #expect(outcome.exitCode == 10)
            #expect(
                outcome.envelope.state
                    == ClusterLifecycleState.needsHumanAuthentication.rawValue)
            #expect(outcome.envelope.step == "registerConnection")
            #expect(outcome.envelope.message == message)
            #expect(outcome.envelope.error == nil)
            #expect(outcome.envelope.retryAfterSeconds == nil)
            let detail = "Save the server's token for this site in the Mac app, which keeps "
                + "it in the Keychain where this command reads it: in the Compute menu "
                + "select “Test Cluster”, choose Edit “Test Cluster”… in the same menu, "
                + "enter the token in the “bearer token” field, and press Connect. "
                + "Pressing Connect also makes this server the app's active machine. Then "
                + "run `\(typed)` again from a terminal a person is at: macOS asks before "
                + "a program other than the one that saved a token may read it, with the "
                + "Keychain's own prompt, and a person has to allow it. This command line "
                + "has no verb that stores a token."
            #expect(
                outcome.envelope.nextAction
                    == .init(verb: verb.displayName, requiresHuman: true, detail: detail))

            let document = try #require(
                try JSONSerialization.jsonObject(
                    with: Data(try outcome.envelope.jsonText().utf8)) as? [String: Any])
            #expect(document["state"] as? String == "needsHumanAuthentication")
            #expect(document["step"] as? String == "registerConnection")
            #expect(document["error"] == nil)
            #expect(document["retryAfterSeconds"] == nil)
            let next = document["nextAction"] as? [String: Any]
            #expect(next?["requiresHuman"] as? Bool == true)
            #expect(next?["verb"] as? String == verb.displayName)
            #expect(next?["detail"] as? String == detail)

            let text = ClusterCLIRenderer.humanText(outcome.envelope)
            #expect(text.contains(message))
            // The act is not the SSH login, and the text does not call it one.
            #expect(text.contains("  next: \(verb.displayName)  (a person must act)\n"))
            #expect(!text.contains("a human must authenticate"))
            #expect(text.contains("    \(detail)"))
            #expect(!text.contains("retry in"))
            #expect(!text.contains("error ["))

            let record = try #require(
                harness.operationStore.records(forSite: "test-cluster")
                    .first { $0.operationID == outcome.envelope.operationID })
            #expect(record.state == .needsHumanAuthentication)
            #expect(record.failureCode == nil)
        }
        // No Terminal window: the act is not an SSH login.
        #expect(harness.launcher.openCount == 0)
        #expect(try harness.repository.site(id: "test-cluster")?.lastEndpoint == nil)
    }

    /// A step ran, reported success, and the plan made after it asks for the
    /// same step again: rsync exited 0 and the site still shows no payload.
    /// It is a wait with an interval (`degraded`, 13, 15 seconds, no error),
    /// and the answer names the step. It used to be `planned`, exit 0.
    @Test func ensureWhoseStepReportedSuccessAndIsAskedForAgainWaits() async throws {
        let harness = try makeHarness("ensure-step-again")
        _ = try installVerifiablePayload(harness)
        await scriptHealthySite(harness)
        await harness.shell.on(ClusterProvisioner.deploymentManifestFileName, exit: 1)
        await harness.shell.on("BUILD_COMMIT", exit: 0)
        await harness.shell.on("/usr/bin/rsync", exit: 0)

        let outcome = await harness.runner.run(
            invocation(harness, .ensure, target: .codeDeployed, permissions: [.push]))
        #expect(outcome.exitCode == 13)
        #expect(outcome.envelope.state == ClusterLifecycleState.degraded.rawValue)
        #expect(outcome.envelope.step == "pushCode")
        #expect(outcome.envelope.error == nil)
        #expect(outcome.envelope.retryAfterSeconds == 15)
        #expect(
            outcome.envelope.message
                == "the pushCode step ran in this invocation and reported success, and "
                + "the plan made after it asks for the same step again: no server payload "
                + "is deployed at this site [payload: absent]")
        #expect(
            outcome.envelope.nextAction
                == .init(
                    verb: "cluster ensure",
                    detail: "Run `steerlab-cli cluster ensure --site test-cluster --target "
                        + "code-deployed --allow-push` again. A repeat runs the pushCode "
                        + "step again, which pushes the server payload again. Where a "
                        + "repeat keeps answering this, the step reports a success that "
                        + "the `payload` layer does not show: read the layer with "
                        + "`steerlab-cli cluster status --site test-cluster`."))
        #expect(await harness.shell.callCount(containing: "/usr/bin/rsync") == 1)
        let text = ClusterCLIRenderer.humanText(outcome.envelope)
        #expect(text.contains("  next: cluster ensure\n"))
        #expect(text.contains("  retry in 15s"))
        #expect(!text.contains("error ["))
    }

    /// The same sequence for the two steps whose every run spends a job, the
    /// bootstrap apply and the controller submission, is a failure (exit 70,
    /// the step's own code, no interval, no next action), not a wait. A
    /// repeat would submit another job each time.
    @Test func ensureWhoseJobStepReportedSuccessAndIsAskedForAgainFails() async throws {
        let readFirst = "Read the `%@` layer first, with `steerlab-cli cluster status "
            + "--site test-cluster`. Where it now shows the step's result, a repeat goes on "
            + "from there and does not run the step. Where it does not, find out why "
            + "before a repeat, because a repeat "

        // A bootstrap job that ended ok, on a site that still does not source.
        let bootstrap = try makeHarness("ensure-bootstrap-again")
        await scriptUnbootstrappedSite(bootstrap)
        await scriptBootstrapJob(
            bootstrap, jobID: "4242",
            status: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                    + #""envFileOutcome":"installed"}"#,
            ])
        let applied = await bootstrap.runner.run(
            invocation(bootstrap, .ensure, target: .bootstrapped, permissions: [.bootstrap]))
        try expectFailedStep(
            applied, bootstrap, step: "bootstrapApply", code: "bootstrapApplyFailed",
            message: "the bootstrapApply step ran in this invocation and reported success "
                + "(bootstrap job 4242), and the plan made after it asks for the same step "
                + "again: the site has no bootstrapped environment — apply the reviewed "
                + "plan [bootstrap: absent]",
            repair: readFirst.replacingOccurrences(of: "%@", with: "bootstrap")
                + "submits another bootstrap job: look at the log of bootstrap job 4242 on "
                + "the site (`/scratch/me/ws/b.log`), and at its status file "
                + "(`/scratch/me/ws/b.status`). Then run `steerlab-cli cluster ensure "
                + "--site test-cluster --target bootstrapped --allow-bootstrap` again, with "
                + "any other option this invocation was given, which submits a new "
                + "bootstrap job where the site still has no bootstrapped environment. A "
                + "repeat before the cause is corrected submits another bootstrap job and "
                + "ends the same way.")
        #expect(await submitCount(bootstrap) == 1)
        let text = ClusterCLIRenderer.humanText(applied.envelope)
        #expect(!text.contains("retry in"))
        #expect(!text.contains("  next: "))

        // A controller job that has left the queue when the site is observed
        // again.
        let controller = try makeHarness("ensure-controller-again")
        await scriptHealthySite(controller, controllerState: "FAILED|NonZeroExitCode")
        await controller.shell.on("serverd.host", exit: 1)
        await controller.shell.on(
            "&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        let submitted = await controller.runner.run(
            invocation(controller, .ensure, permissions: .allMutations))
        try expectFailedStep(
            submitted, controller, step: "controllerStart", code: "controllerStartFailed",
            message: "the controllerStart step ran in this invocation and reported success "
                + "(controller job 5151), and the plan made after it asks for the same "
                + "step again: " + Self.endedBeforeServingReason("5151", "FAILED")
                + " [controller: ended before serving (5151 FAILED)]",
            repair: "Read the `controller` layer first, with `steerlab-cli cluster status "
                + "--site test-cluster`. Where it now shows the job queued or running, a "
                + "repeat goes on from there and submits nothing. Where it does not, the "
                + "job ended before serving, and a repeat submits no controller job to "
                + "replace it. " + Self.startedByAPerson(job: "5151")
                + " After that, `steerlab-cli cluster ensure --site test-cluster "
                + "--target connected --allow-push --allow-bootstrap "
                + "--allow-controller-start`, with any other option this invocation was "
                + "given, goes on from the job that is then queued or running.")
        #expect(await controller.shell.callCount(containing: "&& sbatch ") == 1)
        #expect(submitted.envelope.schedulerJobID == "5151")
    }

    /// The recorded controller job ended before serving. `ensure` submits
    /// nothing over it and says so as a failure, `plan` and `controller
    /// status` say the same of it, and the repair works: `controller start`
    /// submits the next job because it was typed, and `ensure` goes on from
    /// that job.
    @Test func ensureSubmitsNoControllerOverOneThatEndedBeforeServing() async throws {
        let clock = MovableCLIClock()
        let harness = try makeHarness("ensure-controller-ended", clock: clock)
        await scriptHealthySite(harness, controllerState: "FAILED|NonZeroExitCode")
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        try seedControllerJob(harness)
        let reason = Self.endedBeforeServingReason("4242", "FAILED")
        let message = reason + " [controller: ended before serving (4242 FAILED)]"
        func repair(_ again: String) -> String {
            Self.withheldRepair(job: "4242", again: again)
        }

        for permissions in [ClusterLifecyclePermissions.allMutations, []] {
            let refused = await harness.runner.run(
                invocation(harness, .ensure, permissions: permissions))
            #expect(refused.exitCode == 70)
            #expect(refused.envelope.state == ClusterLifecycleState.failed.rawValue)
            #expect(refused.envelope.step == "controllerStart")
            #expect(refused.envelope.message == message)
            #expect(refused.envelope.nextAction == nil)
            #expect(refused.envelope.retryAfterSeconds == nil)
            #expect(refused.envelope.changed == false)
            #expect(refused.envelope.schedulerJobID == "4242")
            #expect(refused.envelope.schedulerState == "FAILED")
            #expect(refused.envelope.error?.code == "controllerEndedBeforeServing")
            #expect(refused.envelope.error?.reason == message)
            #expect(
                refused.envelope.error?.repairAction
                    == repair(
                        (["steerlab-cli cluster ensure --site test-cluster",
                            "--target connected"] + permissions.flags)
                            .joined(separator: " ")))
            let document = try #require(
                try JSONSerialization.jsonObject(
                    with: Data(try refused.envelope.jsonText().utf8)) as? [String: Any])
            #expect(document["nextAction"] == nil)
            #expect(document["retryAfterSeconds"] == nil)
            #expect(
                (document["error"] as? [String: Any])?["code"] as? String
                    == "controllerEndedBeforeServing")
            let text = ClusterCLIRenderer.humanText(refused.envelope)
            #expect(text.contains("  error [controllerEndedBeforeServing]: \(message)"))
            #expect(!text.contains("retry in"))
            #expect(!text.contains("  next: "))
            #expect(!text.contains("--allow-controller-start` to"))
        }
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)

        // `cluster plan`, in a process of its own. A validation is not
        // remembered from one process to the next, so the plan's next step
        // is the validation, below the controller. `ensure` runs that on
        // its way and then gives the failure, so the answer is the failure,
        // with `ensure`'s code and repair, and it says that the validation
        // comes first. The step is listed as withheld, with the same
        // reason, and asks for no permission flag.
        let behindAValidation = "; `cluster ensure` validates the site profile first, "
            + "and gives this answer where that passes"
        let planned = await harness.runner.run(
            invocation(harness, .plan, permissions: .allMutations))
        #expect(planned.exitCode == 70)
        #expect(planned.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(planned.envelope.step == "controllerStart")
        #expect(planned.envelope.message == message + behindAValidation)
        #expect(planned.envelope.error?.reason == message + behindAValidation)
        #expect(planned.envelope.nextAction == nil)
        #expect(planned.envelope.error?.code == "controllerEndedBeforeServing")
        #expect(
            planned.envelope.error?.repairAction
                == repair(
                    "steerlab-cli cluster ensure --site test-cluster --target connected "
                        + "--allow-push --allow-bootstrap --allow-controller-start"))
        #expect(planned.envelope.plan?.first { !$0.satisfied }?.step == "validate")
        let step = try #require(planned.envelope.plan?.first { $0.step == "controllerStart" })
        #expect(step.gating == ["resourceConsuming", "withheld"])
        #expect(!step.satisfied)
        #expect(step.requiredPermissionFlags.isEmpty)
        #expect(step.reason == reason)

        // `cluster status` says the same with and without `--refresh`, and
        // `cluster diagnose` says it too: the state is `failed`, the layer
        // names the job, and the next action is the read, not `cluster
        // ensure`. None of the three carries an `error`: they only report.
        var refreshed = invocation(harness, .status)
        refreshed.refresh = true
        for reading in [invocation(harness, .status), refreshed, invocation(harness, .diagnose)] {
            let answer = await harness.runner.run(reading)
            let verb = reading.verb.displayName + (reading.refresh ? " --refresh" : "")
            #expect(answer.exitCode == 70, "\(verb)")
            #expect(answer.envelope.state == ClusterLifecycleState.failed.rawValue, "\(verb)")
            #expect(answer.envelope.step == "controllerStart", "\(verb)")
            // A plain `status` runs no validation, and says so. The other
            // two ran it, and it passed.
            let ranTheValidation = reading.refresh || reading.verb == .diagnose
            #expect(
                answer.envelope.message
                    == reason + (ranTheValidation ? "" : behindAValidation), "\(verb)")
            #expect(answer.envelope.error == nil, "\(verb)")
            #expect(answer.envelope.nextAction?.verb == "cluster controller logs", "\(verb)")
            #expect(
                answer.envelope.layers?.first { $0.layer == "controller" }?.state
                    == "ended before serving (4242 FAILED)", "\(verb)")
        }
        // A target below the controller is not held back by it.
        let below = await harness.runner.run(
            invocation(harness, .plan, target: .validated, permissions: .allMutations))
        #expect(below.envelope.state != ClusterLifecycleState.failed.rawValue)
        #expect(below.envelope.error == nil)

        // `cluster controller status` names the job's state, and points at
        // the read.
        let status = await harness.runner.run(invocation(harness, .controllerStatus))
        #expect(status.exitCode == 70)
        #expect(status.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(
            status.envelope.message.hasPrefix(
                "controller: ended before serving (4242 FAILED)"))
        #expect(status.envelope.schedulerJobID == "4242")
        #expect(status.envelope.nextAction?.verb == "cluster controller logs")
        #expect(
            status.envelope.nextAction?.detail
                == "read the end of what the job wrote, to its output file and to its "
                + "error file, before a new controller is started: `cluster ensure` "
                + "submits none to replace a job that ended before serving, and `cluster "
                + "controller start`, which a person types, submits one")
        // Asked about another job by `--job-id`, the records say nothing:
        // they are about the job they name.
        let other = await harness.runner.run(
            invocation(harness, .controllerStatus, jobID: "777"))
        #expect(other.envelope.message.hasPrefix("controller: failed (777 FAILED)"))
        #expect(other.envelope.nextAction?.verb != "cluster controller logs")

        // The repair. `cluster controller start` submits because it was
        // typed, and `ensure` goes on from the job it submitted.
        clock.advance()
        await harness.shell.on("squeue") { earlier in
            let submitted = earlier.contains { $0.contains("&& sbatch ") }
            return ClusterShellResult(
                exitCode: 0,
                lines: [submitted ? "PENDING|Resources" : "FAILED|NonZeroExitCode"])
        }
        let started = await harness.runner.run(invocation(harness, .controllerStart))
        #expect(started.exitCode == 12)
        #expect(started.envelope.schedulerJobID == "5151")
        // The answer says what the new job follows.
        #expect(
            started.envelope.message.hasSuffix(
                "; it replaces controller job 4242, which ended before serving"))
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
        #expect(
            harness.operationStore.lastController(forSite: "test-cluster")?.jobID == "5151")
        clock.advance()
        let onward = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(onward.exitCode == 12)
        #expect(onward.envelope.state == ClusterLifecycleState.pending.rawValue)
        #expect(onward.envelope.error == nil)
        #expect(onward.envelope.schedulerJobID == "5151")
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
    }

    /// Records that name controller jobs, one invocation each, as earlier
    /// invocations left them: the job and when its record was saved.
    private func seedControllerJobs(
        _ harness: Harness, _ jobs: [(jobID: String, at: TimeInterval)]
    ) throws {
        for job in jobs {
            var record = ClusterOperationRecord(
                operationID: "op-seed-\(job.jobID)", siteID: "test-cluster",
                siteProfileHash: "seed", target: .controllerRunning, state: .pending,
                startedAt: Date(timeIntervalSince1970: job.at),
                updatedAt: Date(timeIntervalSince1970: job.at))
            record.controllerJobID = job.jobID
            record.recordsControllerLife = true
            try harness.operationStore.save(record)
        }
    }

    /// A controller job that something outside ended (a cancel, a time
    /// limit, a node that failed) and that was never seen serving. The
    /// scheduler's word says nothing of the job itself, so how long it ran
    /// decides. Under five minutes it was ended at startup: `ensure` submits
    /// nothing over it, as for a job that ended on its own, and the answer
    /// says how long it ran. `ensure` records the run time with how the job
    /// ended, and it is not asked for again: the job stays withheld where
    /// the accounting fails later, and after the queue has forgotten it.
    @Test func ensureSubmitsNoControllerOverOneThatWasEndedFromOutsideAtStartup()
        async throws
    {
        let clock = MovableCLIClock()
        let harness = try makeHarness("ensure-controller-short-run", clock: clock)
        await scriptHealthySite(harness, controllerState: "CANCELLED|None")
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        // The accounting says who cancelled the job, after the word.
        await harness.shell.on("ElapsedRaw", exit: 0, lines: ["4242|CANCELLED by 1000|40"])
        try seedControllerJob(harness)
        let reason = "controller job 4242 ended (CANCELLED) after running for 40 seconds "
            + "without having been seen serving; `cluster ensure` and `cluster connect` "
            + "submit no job to replace it, and a person starts the next one with "
            + "`cluster controller start`"

        // A verb that only reports asks the accounting itself, and records
        // nothing.
        let first = await harness.runner.run(invocation(harness, .status))
        #expect(first.exitCode == 70)
        #expect(first.envelope.message.hasPrefix(reason))
        #expect(first.envelope.controllerRunSeconds == 40)
        #expect(
            harness.operationStore.lastController(forSite: "test-cluster")?
                .recordedRunSeconds == nil)

        let refused = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(refused.exitCode == 70)
        #expect(refused.envelope.step == "controllerStart")
        #expect(refused.envelope.error?.code == "controllerEndedBeforeServing")
        #expect(
            refused.envelope.message
                == reason + " [controller: ended before serving (4242 CANCELLED)]")
        #expect(
            refused.envelope.error?.repairAction
                == Self.withheldRepair(
                    job: "4242",
                    again: "steerlab-cli cluster ensure --site test-cluster --target "
                        + "connected --allow-push --allow-bootstrap "
                        + "--allow-controller-start"))
        #expect(refused.envelope.schedulerJobID == "4242")
        #expect(refused.envelope.schedulerState == "CANCELLED")
        #expect(refused.envelope.controllerRunSeconds == 40)
        // One such job is the usual case of a job that has just ended: it is
        // counted, and nothing more is said of the count.
        #expect(refused.envelope.controllersNotSeenServingInARow == 1)
        #expect(refused.envelope.advisoryDetails?.contains { $0.layer == "controller" } != true)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
        // The accounting was asked about that job, and no other.
        let asked = await harness.shell.joinedCalls().filter { $0.contains("ElapsedRaw") }
        #expect(!asked.isEmpty)
        #expect(
            asked.allSatisfy {
                $0.hasSuffix("sacct -n -X -P -j 4242 -o JobID,State,ElapsedRaw")
            })
        let document = try #require(
            try JSONSerialization.jsonObject(
                with: Data(try refused.envelope.jsonText().utf8)) as? [String: Any])
        #expect(document["controllerRunSeconds"] as? Int == 40)
        #expect(document["controllersNotSeenServingInARow"] as? Int == 1)

        // `ensure` recorded how long the job ran, with how it ended.
        let history = try #require(
            harness.operationStore.lastController(forSite: "test-cluster"))
        #expect(history.recordedRunSeconds == 40)
        #expect(history.lastSeenEndState == "CANCELLED")
        #expect(history.endFirstSeenAt == Date(timeIntervalSince1970: 1_000))

        // A job's run time does not change once it has ended, so it is not
        // asked for again. An accounting that fails from here on does not
        // turn the job into one that a new job may follow, in any verb.
        await harness.shell.on("ElapsedRaw", exit: 1)
        for reading in [
            invocation(harness, .status), invocation(harness, .plan),
            invocation(harness, .diagnose), invocation(harness, .controllerStatus),
            invocation(harness, .ensure, permissions: .allMutations),
            invocation(harness, .connect),
        ] {
            let verb = reading.verb.displayName
            let answer = await harness.runner.run(reading)
            #expect(answer.exitCode == 70, "\(verb)")
            #expect(answer.envelope.controllerRunSeconds == 40, "\(verb)")
            #expect(answer.envelope.controllersNotSeenServingInARow == 1, "\(verb)")
            #expect(
                answer.envelope.advisoryDetails?.contains { $0.layer == "controller" } != true,
                "\(verb)")
        }
        #expect(await harness.shell.callCount(containing: "ElapsedRaw") == asked.count)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)

        // `cluster status` and `cluster controller status` say the same of
        // the job, with how long it ran.
        let status = await harness.runner.run(invocation(harness, .status))
        #expect(status.exitCode == 70)
        #expect(status.envelope.message.hasPrefix(reason))
        #expect(
            status.envelope.layers?.first { $0.layer == "controller" }?.state
                == "ended before serving (4242 CANCELLED)")
        let controller = await harness.runner.run(invocation(harness, .controllerStatus))
        #expect(controller.exitCode == 70)
        #expect(
            controller.envelope.message.hasPrefix(
                "controller: ended before serving (4242 CANCELLED)"))
        #expect(controller.envelope.nextAction?.verb == "cluster controller logs")

        // Some minutes later the queue has forgotten the job. It is still
        // the job that was ended at startup.
        clock.advance(by: 600)
        await harness.shell.on("squeue") { earlier in
            let submitted = earlier.contains { $0.contains("&& sbatch ") }
            return ClusterShellResult(
                exitCode: 0, lines: submitted ? ["PENDING|Resources"] : [])
        }
        let later = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(later.exitCode == 70)
        #expect(later.envelope.error?.code == "controllerEndedBeforeServing")
        #expect(later.envelope.schedulerState == "CANCELLED")
        #expect(later.envelope.controllerRunSeconds == 40)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)

        // The repair is the same one: a person starts the next job. The
        // verb submits because it was typed, and does not ask the
        // accounting.
        let started = await harness.runner.run(invocation(harness, .controllerStart))
        #expect(started.envelope.schedulerJobID == "5151")
        #expect(
            started.envelope.message.hasSuffix(
                "; it replaces controller job 4242, which ended before serving"))
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
        #expect(await harness.shell.callCount(containing: "ElapsedRaw") == asked.count)

        // The accounting gives no second for a job that was ended within a
        // second of starting, and none for one that was ended before it
        // started to run. The figure does not say which, so the answer says
        // both.
        let unstarted = try makeHarness("ensure-controller-no-second")
        await scriptHealthySite(unstarted, controllerState: "CANCELLED|None")
        await unstarted.shell.on("serverd.host", exit: 1)
        await unstarted.shell.on("ElapsedRaw", exit: 0, lines: ["4242|CANCELLED|0"])
        try seedControllerJob(unstarted)
        let noSecond = await unstarted.runner.run(invocation(unstarted, .status))
        #expect(
            noSecond.envelope.message.hasPrefix(
                "controller job 4242 ended (CANCELLED) within a second of starting, or "
                    + "before it started to run, without having been seen serving;"))
        #expect(noSecond.envelope.controllerRunSeconds == 0)
    }

    /// The same job after a run of five minutes or more is left as the
    /// scheduler gave it, and a new job may follow it. So is one whose run
    /// time the accounting could not give: an answer that was not given is
    /// not taken for a short run, and the answer says that it was not read.
    @Test func aJobEndedFromOutsideAfterALongRunOrAnUnreadOneMayBeFollowed() async throws {
        let cases: [(name: String, exit: Int32, lines: [String], seconds: Int?, why: String)] = [
            ("long", 0, ["4242|CANCELLED by 1000|300"], 300, ""),
            ("unread", 1, [], nil, "the accounting command exited 1"),
            (
                "two-rows", 0, ["4242|CANCELLED|40", "4242|CANCELLED|900"], nil,
                "the accounting gave more than one row for the job, and they do not agree"
            ),
            (
                "no-seconds", 0, ["4242|CANCELLED|"], nil,
                "the accounting's row for the job gives no whole number of seconds"
            ),
        ]
        for scripted in cases {
            let name = scripted.name
            let harness = try makeHarness("ensure-controller-\(name)-run")
            await scriptHealthySite(harness, controllerState: "CANCELLED|None")
            await harness.shell.on("serverd.host", exit: 1)
            await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
            await harness.shell.on("ElapsedRaw", exit: scripted.exit, lines: scripted.lines)
            await harness.shell.on("squeue") { earlier in
                let submitted = earlier.contains { $0.contains("&& sbatch ") }
                return ClusterShellResult(
                    exitCode: 0, lines: [submitted ? "PENDING|Resources" : "CANCELLED|None"])
            }
            try seedControllerJob(harness)

            let status = await harness.runner.run(invocation(harness, .status))
            #expect(
                status.envelope.layers?.first { $0.layer == "controller" }?.state
                    == "failed (4242 CANCELLED)", "\(name)")
            #expect(status.envelope.controllerRunSeconds == scripted.seconds, "\(name)")
            let unread = status.envelope.advisoryDetails?.first {
                $0.code == "controllerRunTimeUnread"
            }
            let sentence = status.envelope.advisories?.first {
                $0.hasPrefix("controllerRunTimeUnread: ")
            }
            #expect(
                status.envelope.advisoryDetails?.contains {
                    $0.code == "controllerRunTimeAwaited"
                } != true, "\(name)")
            if scripted.seconds == nil {
                #expect(unread?.layer == "controller", "\(name)")
                #expect(unread?.severity == "warning", "\(name)")
                #expect(
                    unread?.message
                        == "controller job 4242 ended as CANCELLED and was never seen "
                        + "serving, and how long it ran could not be read from the "
                        + "site's accounting (\(scripted.why)). So it is not known "
                        + "whether it was ended at startup, and it is read as a job that "
                        + "a new one may follow", "\(name)")
                #expect(
                    sentence == unread.map {
                        "controllerRunTimeUnread: \($0.message). \($0.repairAction ?? "")"
                    }, "\(name)")
                // The text output prints the sentence.
                #expect(
                    ClusterCLIRenderer.humanText(status.envelope)
                        .contains("controllerRunTimeUnread: controller job 4242"), "\(name)")
            } else {
                #expect(unread == nil, "\(name)")
                #expect(sentence == nil, "\(name)")
            }

            let ensured = await harness.runner.run(
                invocation(harness, .ensure, permissions: .allMutations))
            #expect(ensured.envelope.error?.code != "controllerEndedBeforeServing", "\(name)")
            #expect(ensured.exitCode == 12, "\(name)")
            #expect(ensured.envelope.schedulerJobID == "5151", "\(name)")
            #expect(
                await harness.shell.callCount(containing: "&& sbatch ") == 1, "\(name)")
        }
    }

    /// A site's accounting can be minutes behind its queue. Where it does
    /// not show yet that the job ended (it gives no row for the job, or a
    /// row that still reads `PENDING` or `RUNNING`), its figure is not one
    /// to judge by, and `ensure` neither submits a job nor fails: it waits,
    /// and a repeat asks again. The wait has an end, which is the site's own
    /// figure for how far its accounting can be behind, counted from when
    /// an invocation first recorded the job as ended. After that the run
    /// time is one that could not be read, and a new job may follow.
    @Test func anAccountingThatIsBehindTheQueueIsWaitedForAndNotForEver() async throws {
        let cases: [(name: String, lines: [String], why: String)] = [
            ("no-row", ["Welcome to the cluster"], "the accounting gives no row for the job"),
            ("running", ["4242|RUNNING|12"], "the accounting shows the job as RUNNING"),
            ("pending", ["4242|PENDING|0"], "the accounting shows the job as PENDING"),
        ]
        for scripted in cases {
            let name = scripted.name
            let clock = MovableCLIClock()
            let harness = try makeHarness("ensure-controller-awaited-\(name)", clock: clock)
            await scriptHealthySite(harness, controllerState: "CANCELLED|None")
            await harness.shell.on("serverd.host", exit: 1)
            await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
            await harness.shell.on("ElapsedRaw", exit: 0, lines: scripted.lines)
            await harness.shell.on("squeue") { earlier in
                let submitted = earlier.contains { $0.contains("&& sbatch ") }
                return ClusterShellResult(
                    exitCode: 0, lines: [submitted ? "PENDING|Resources" : "CANCELLED|None"])
            }
            try seedControllerJob(harness)
            let wait = "controller job 4242 ended (CANCELLED) without having been seen "
                + "serving, and the site's accounting does not show yet how long it ran "
                + "(\(scripted.why)). How long it ran decides whether a new job may follow "
                + "it, so none is submitted yet. This is a wait, not a failure: a repeat "
                + "asks the accounting again, and `cluster controller start`, which a "
                + "person types, starts a controller without waiting"
            func sbatchCount() async -> Int {
                await harness.shell.callCount(containing: "&& sbatch ")
            }

            // With every permission, and with none: a wait asks for no flag.
            for permissions in [ClusterLifecyclePermissions.allMutations, []] {
                let waiting = await harness.runner.run(
                    invocation(harness, .ensure, permissions: permissions))
                #expect(waiting.exitCode == 13, "\(name)")
                #expect(
                    waiting.envelope.state == ClusterLifecycleState.degraded.rawValue,
                    "\(name)")
                #expect(waiting.envelope.step == "controllerWait", "\(name)")
                #expect(waiting.envelope.error == nil, "\(name)")
                #expect(waiting.envelope.message.hasPrefix(wait), "\(name)")
                #expect(waiting.envelope.schedulerJobID == "4242", "\(name)")
                #expect(waiting.envelope.schedulerState == "CANCELLED", "\(name)")
                #expect(waiting.envelope.controllerRunSeconds == nil, "\(name)")
                #expect(waiting.envelope.changed == false, "\(name)")
                let awaited = waiting.envelope.advisoryDetails?.first {
                    $0.code == "controllerRunTimeAwaited"
                }
                #expect(awaited?.layer == "controller", "\(name)")
                #expect(awaited?.message.contains("(\(scripted.why))") == true, "\(name)")
                #expect(
                    awaited?.repairAction
                        == "Repeat `steerlab-cli cluster ensure --site test-cluster`: "
                        + "it asks the accounting again. The wait is counted from the "
                        + "first `ensure`, `connect`, or `controller stop` that recorded "
                        + "the job as ended, so a verb that only reads does not end it. "
                        + "`steerlab-cli cluster controller start --site test-cluster`, "
                        + "which a person types, starts a controller without waiting.",
                    "\(name)")
                #expect(
                    waiting.envelope.advisoryDetails?.contains {
                        $0.code == "controllerRunTimeUnread"
                    } != true, "\(name)")
                #expect(
                    ClusterCLIRenderer.humanText(waiting.envelope)
                        .contains("controllerRunTimeAwaited: controller job 4242"),
                    "\(name)")
            }
            #expect(await sbatchCount() == 0, "\(name)")
            // The first of them recorded the end, and the wait is counted
            // from there.
            #expect(
                harness.operationStore.lastController(forSite: "test-cluster")?
                    .endFirstSeenAt == Date(timeIntervalSince1970: 1_000), "\(name)")

            // Half the site's grace later it is still a wait.
            clock.advance(by: 300)
            let still = await harness.runner.run(
                invocation(harness, .ensure, permissions: .allMutations))
            #expect(still.exitCode == 13, "\(name)")
            #expect(still.envelope.step == "controllerWait", "\(name)")
            // `connect`, and the reporting verbs that run the validation,
            // answer the same wait. A plain `status` and a `plan` stand at
            // the validation, which they do not run, and carry the advisory.
            var refreshed = invocation(harness, .status)
            refreshed.refresh = true
            for reading in [
                invocation(harness, .connect), refreshed, invocation(harness, .diagnose),
            ] {
                let answer = await harness.runner.run(reading)
                let verb = "\(name) \(reading.verb.displayName)"
                #expect(answer.exitCode == 13, "\(verb)")
                #expect(answer.envelope.step == "controllerWait", "\(verb)")
                #expect(answer.envelope.error == nil, "\(verb)")
                #expect(answer.envelope.message.hasPrefix(wait), "\(verb)")
            }
            let planned = await harness.runner.run(
                invocation(harness, .plan, permissions: .allMutations))
            #expect(planned.envelope.step == "validate", "\(name)")
            #expect(
                planned.envelope.plan?.first { $0.step == "controllerWait" }?.reason == wait,
                "\(name)")
            #expect(
                planned.envelope.plan?.contains { $0.step == "controllerStart" } != true,
                "\(name)")
            #expect(
                planned.envelope.advisoryDetails?.contains {
                    $0.code == "controllerRunTimeAwaited"
                } == true, "\(name)")
            #expect(await sbatchCount() == 0, "\(name)")
            let reported = await harness.runner.run(invocation(harness, .status))
            #expect(
                reported.envelope.layers?.first { $0.layer == "controller" }?.state
                    == "failed (4242 CANCELLED)", "\(name)")
            #expect(
                reported.envelope.advisoryDetails?.contains {
                    $0.code == "controllerRunTimeAwaited"
                } == true, "\(name)")

            switch name {
            case "running":
                // The accounting catches up, and shows a run of seconds: the
                // job was ended at startup, and nothing follows it.
                await harness.shell.on(
                    "ElapsedRaw", exit: 0, lines: ["4242|CANCELLED by 1000|40"])
                let withheld = await harness.runner.run(
                    invocation(harness, .ensure, permissions: .allMutations))
                #expect(withheld.exitCode == 70)
                #expect(withheld.envelope.error?.code == "controllerEndedBeforeServing")
                #expect(withheld.envelope.controllerRunSeconds == 40)
                #expect(await sbatchCount() == 0)
            case "pending":
                // A person who does not want to wait types the start, which
                // does not ask the accounting.
                let asked = await harness.shell.callCount(containing: "ElapsedRaw")
                let started = await harness.runner.run(
                    invocation(harness, .controllerStart))
                #expect(started.envelope.schedulerJobID == "5151")
                #expect(await sbatchCount() == 1)
                #expect(await harness.shell.callCount(containing: "ElapsedRaw") == asked)
            default:
                // The grace passes, 600 seconds after the first record of
                // the end, and the accounting still gives no row. The run
                // time is one that could not be read: the answer says so,
                // and a new job may follow.
                clock.advance(by: 300)
                let status = await harness.runner.run(invocation(harness, .status))
                let unread = status.envelope.advisoryDetails?.first {
                    $0.code == "controllerRunTimeUnread"
                }
                #expect(
                    unread?.message.contains(
                        "(the accounting gives no row for the job, 600 seconds after "
                            + "these records first showed the job as ended)") == true)
                #expect(
                    status.envelope.advisoryDetails?.contains {
                        $0.code == "controllerRunTimeAwaited"
                    } != true)
                let onward = await harness.runner.run(
                    invocation(harness, .ensure, permissions: .allMutations))
                #expect(onward.exitCode == 12)
                #expect(onward.envelope.error == nil)
                #expect(onward.envelope.schedulerJobID == "5151")
                #expect(await sbatchCount() == 1)
            }
        }
    }

    /// `ensure` submits a controller, and something outside ends the job at
    /// once. The accounting is behind the queue, as it is for a job that has
    /// just ended. A repeat submits nothing while the accounting is waited
    /// for, and nothing once it shows a run of seconds: a site that ends
    /// every controller at startup gets one job, and not one more for each
    /// repeat.
    @Test func aJobThatIsEndedAtOnceAfterEnsureSubmitsItIsNotFollowedOnEachRepeat()
        async throws
    {
        let clock = MovableCLIClock()
        let harness = try makeHarness("ensure-controller-ended-at-once", clock: clock)
        await scriptHealthySite(harness)
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        // No controller before the submission, and the new job as cancelled
        // from the first reading after it.
        await harness.shell.on("squeue") { earlier in
            let submitted = earlier.contains { $0.contains("&& sbatch ") }
            return ClusterShellResult(
                exitCode: 0, lines: submitted ? ["CANCELLED|None"] : [])
        }
        await harness.shell.on("ElapsedRaw", exit: 0, lines: [])
        func ensure() async -> ClusterCLIOutcome {
            await harness.runner.run(invocation(harness, .ensure, permissions: .allMutations))
        }

        let submitted = await ensure()
        #expect(submitted.exitCode == 13)
        #expect(submitted.envelope.state == ClusterLifecycleState.degraded.rawValue)
        #expect(submitted.envelope.step == "controllerWait")
        #expect(submitted.envelope.error == nil)
        #expect(submitted.envelope.schedulerJobID == "5151")
        #expect(submitted.envelope.changed)
        #expect(
            submitted.envelope.message.hasPrefix(
                "controller job 5151 ended (CANCELLED) without having been seen serving, "
                    + "and the site's accounting does not show yet how long it ran (the "
                    + "accounting gives no row for the job)."))
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
        let asked = await harness.shell.joinedCalls().filter { $0.contains("ElapsedRaw") }
        #expect(!asked.isEmpty)
        #expect(
            asked.allSatisfy {
                $0.hasSuffix("sacct -n -X -P -j 5151 -o JobID,State,ElapsedRaw")
            })

        for round in 1...2 {
            clock.advance()
            let again = await ensure()
            #expect(again.exitCode == 13, "round \(round)")
            #expect(again.envelope.step == "controllerWait", "round \(round)")
            #expect(!again.envelope.changed, "round \(round)")
            #expect(
                await harness.shell.callCount(containing: "&& sbatch ") == 1,
                "round \(round)")
        }

        // The accounting catches up: three seconds.
        await harness.shell.on("ElapsedRaw", exit: 0, lines: ["5151|CANCELLED by 0|3"])
        for round in 1...2 {
            clock.advance()
            let withheld = await ensure()
            #expect(withheld.exitCode == 70, "round \(round)")
            #expect(
                withheld.envelope.error?.code == "controllerEndedBeforeServing",
                "round \(round)")
            #expect(
                withheld.envelope.message.hasPrefix(
                    "controller job 5151 ended (CANCELLED) after running for 3 seconds "
                        + "without having been seen serving;"), "round \(round)")
            #expect(withheld.envelope.controllerRunSeconds == 3, "round \(round)")
            #expect(withheld.envelope.controllersNotSeenServingInARow == 1, "round \(round)")
        }
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
    }

    /// Controller jobs in a row that this Mac's records never saw serving
    /// are counted in every answer that reads the controller. At two the
    /// count is raised as an advisory, with a code. Asked about another job
    /// by `--job-id`, `controller status` gives no count: the records are
    /// about the job they name.
    @Test func controllerJobsInARowThatWereNeverSeenServingAreCountedAndSaid() async throws {
        let harness = try makeHarness("controllers-in-a-row")
        await scriptHealthySite(harness, controllerState: "FAILED|NonZeroExitCode")
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        try seedControllerJobs(harness, [("4141", 800), ("4242", 900)])

        for reading in [
            invocation(harness, .ensure, permissions: .allMutations),
            invocation(harness, .status), invocation(harness, .plan),
            invocation(harness, .controllerStatus),
        ] {
            let verb = reading.verb.displayName
            let answer = await harness.runner.run(reading)
            #expect(answer.exitCode == 70, "\(verb)")
            #expect(answer.envelope.controllersNotSeenServingInARow == 2, "\(verb)")
            let detail = answer.envelope.advisoryDetails?.first {
                $0.code == "controllersNotSeenServing"
            }
            #expect(detail?.layer == "controller", "\(verb)")
            #expect(detail?.severity == "warning", "\(verb)")
            #expect(
                detail?.message.hasPrefix(
                    "the last 2 controller jobs this Mac recorded for the site were "
                        + "never seen serving.") == true, "\(verb)")
            #expect(
                detail?.repairAction
                    == "Before a controller is started again and again, a person reads "
                    + "what the last ones wrote: `steerlab-cli cluster controller logs "
                    + "--site test-cluster` reads the newest job these records name, and "
                    + "`--job-id <id>` an earlier one.", "\(verb)")
            #expect(
                answer.envelope.advisories?.filter {
                    $0.hasPrefix("controllersNotSeenServing: the last 2 controller jobs")
                }.count == 1, "\(verb)")
            #expect(
                ClusterCLIRenderer.humanText(answer.envelope)
                    .contains("controllersNotSeenServing: the last 2 controller jobs"),
                "\(verb)")
        }
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)

        let other = await harness.runner.run(
            invocation(harness, .controllerStatus, jobID: "777"))
        #expect(other.envelope.controllersNotSeenServingInARow == nil)
        #expect(other.envelope.advisoryDetails?.contains { $0.layer == "controller" } != true)
    }

    /// A job that is seen serving ends the row. The newest job is not
    /// counted while it runs, the ones before it are, and once `connect`
    /// has seen the job serving the count is zero in every later answer.
    @Test func aControllerThatIsSeenServingEndsTheRow() async throws {
        let harness = try makeHarness(
            "controllers-row-ends", storedToken: Self.secretToken,
            tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJobs(harness, [("4040", 700), ("4141", 800), ("4242", 900)])

        // `controller status` does not ask the server, so it cannot see the
        // job serving: the running job is left out, and the two before it
        // are counted.
        let before = await harness.runner.run(invocation(harness, .controllerStatus))
        #expect(before.exitCode == 0)
        #expect(before.envelope.controllersNotSeenServingInARow == 2)
        #expect(
            before.envelope.advisoryDetails?.map(\.code).contains("controllersNotSeenServing")
                == true)

        let connected = await harness.runner.run(invocation(harness, .connect))
        #expect(connected.exitCode == 0)
        #expect(
            harness.operationStore.lastController(forSite: "test-cluster")?.wasSeenServing
                == true)

        for reading in [invocation(harness, .status), invocation(harness, .controllerStatus)] {
            let after = await harness.runner.run(reading)
            let verb = reading.verb.displayName
            #expect(after.exitCode == 0, "\(verb)")
            #expect(after.envelope.controllersNotSeenServingInARow == 0, "\(verb)")
            #expect(
                after.envelope.advisoryDetails?.contains { $0.layer == "controller" } != true,
                "\(verb)")
        }
    }

    /// Where another step stands in front of the withheld one, `ensure`
    /// answers for that step: a flag it lacks, or its failure. The verbs
    /// that only report say the same of the site, and do not answer with
    /// the controller's failure over it. Each names the withheld step as
    /// standing behind, so the first step is not taken for all that remains.
    @Test func aStepInFrontOfAWithheldControllerIsTheAnswerOfEveryVerb() async throws {
        let reason = Self.endedBeforeServingReason("4242", "FAILED")
        let behind = "; behind that step, " + reason
        let behindAValidation = "; `cluster ensure` validates the site profile first, "
            + "and gives this answer where that passes"

        // A push is needed, which is often the correction for a controller
        // that died at startup.
        let harness = try makeHarness("withheld-behind-a-push")
        await scriptHealthySite(harness, controllerState: "FAILED|NonZeroExitCode")
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on(ClusterProvisioner.deploymentManifestFileName, exit: 1)
        await harness.shell.on("BUILD_COMMIT", exit: 0)
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        try seedControllerJob(harness)
        let askers: [(ClusterCLIVerb, ClusterLifecyclePermissions)] = [
            (.ensure, []), (.ensure, [.controllerStart]), (.connect, []), (.plan, []),
            (.plan, [.controllerStart]),
        ]
        for (verb, permissions) in askers {
            let name = "\(verb.displayName) \(permissions.flags)"
            let answer = await harness.runner.run(
                invocation(harness, verb, permissions: permissions))
            #expect(answer.exitCode == 11, "\(name)")
            #expect(
                answer.envelope.state == ClusterLifecycleState.needsApproval.rawValue,
                "\(name)")
            #expect(answer.envelope.step == "pushCode", "\(name)")
            #expect(answer.envelope.error == nil, "\(name)")
            #expect(
                answer.envelope.nextAction?.missingPermissionFlags == ["--allow-push"],
                "\(name)")
            #expect(answer.envelope.message.hasSuffix(behind), "\(name)")
            #expect(answer.envelope.message.contains("--allow-push"), "\(name)")
        }
        // `status` plans with every permission, so the push is what it
        // reports as next, with the withheld step behind it.
        let status = await harness.runner.run(invocation(harness, .status))
        #expect(status.envelope.state != ClusterLifecycleState.failed.rawValue)
        // Its state is its own: a step to take, where `ensure` and `plan`
        // answer for the flag they lack.
        #expect(status.exitCode == 0)
        #expect(status.envelope.state == ClusterLifecycleState.planned.rawValue)
        #expect(status.envelope.step == "pushCode")
        #expect(status.envelope.message.hasSuffix(behind))
        #expect(status.envelope.nextAction?.verb != "cluster controller logs")
        #expect(
            status.envelope.layers?.first { $0.layer == "controller" }?.state
                == "ended before serving (4242 FAILED)")
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)

        // The validation fails, which is the likeliest cause of a controller
        // that died.
        let failing = try makeHarness("withheld-behind-a-failed-validation")
        await scriptHealthySite(failing, controllerState: "FAILED|NonZeroExitCode")
        await failing.shell.on("serverd.host", exit: 1)
        await failing.shell.on(
            "profile validate", exit: 1,
            lines: [
                "OK   profile: cluster/login/slurm",
                "FAIL runRoot: /scratch/me/ws/runs is not writable",
                "1 failure(s), 0 warning(s)",
            ])
        await failing.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        try seedControllerJob(failing)
        let ensured = await failing.runner.run(
            invocation(failing, .ensure, permissions: .allMutations))
        #expect(ensured.exitCode == 70)
        #expect(ensured.envelope.step == "validate")
        #expect(ensured.envelope.error?.code == "validateFailed")
        #expect(ensured.envelope.message.hasPrefix(
            "FAIL runRoot: /scratch/me/ws/runs is not writable"))
        // The failure is the validation's own, and it names the controller
        // behind it: correcting the validation is not all that remains. The
        // reason is the message, and the repair stays the step's.
        #expect(ensured.envelope.message.hasSuffix(behind))
        #expect(ensured.envelope.error?.reason == ensured.envelope.message)
        let validationRepair = ensured.envelope.error?.repairAction ?? ""
        #expect(validationRepair.hasPrefix("Find the cause first: "))
        #expect(!validationRepair.contains("behind that step"))
        #expect(!validationRepair.contains("4242"))
        #expect(ensured.envelope.nextAction == nil)

        // The two verbs that run the validation lead with it, and not with
        // the controller: the failed check is the first thing to correct.
        var refreshed = invocation(failing, .status)
        refreshed.refresh = true
        for reading in [refreshed, invocation(failing, .diagnose)] {
            let verb = reading.verb.displayName
            let answer = await failing.runner.run(reading)
            #expect(answer.envelope.step == "validate", "\(verb)")
            #expect(
                answer.envelope.message.hasPrefix(
                    "the remote profile last validated with failures (FAIL runRoot: "
                        + "/scratch/me/ws/runs is not writable)"), "\(verb)")
            #expect(answer.envelope.message.hasSuffix(behind), "\(verb)")
            #expect(answer.envelope.nextAction?.verb != "cluster controller logs", "\(verb)")
            #expect(answer.envelope.error == nil, "\(verb)")
            // The state is the reporting verb's own: it takes no step, so
            // the validation is one that would be run, where `ensure` ran
            // it and answers for its failure.
            #expect(answer.exitCode == 0, "\(verb)")
            #expect(
                answer.envelope.state == ClusterLifecycleState.planned.rawValue, "\(verb)")
        }
        // The two that do not run it cannot know that it fails. They give
        // the controller's failure, and say that the validation comes first.
        let plain = await failing.runner.run(invocation(failing, .status))
        #expect(plain.exitCode == 70)
        #expect(plain.envelope.step == "controllerStart")
        #expect(plain.envelope.message == reason + behindAValidation)
        let planned = await failing.runner.run(
            invocation(failing, .plan, permissions: .allMutations))
        #expect(planned.exitCode == 70)
        #expect(planned.envelope.step == "controllerStart")
        #expect(planned.envelope.error?.code == "controllerEndedBeforeServing")
        #expect(planned.envelope.message.hasSuffix(behindAValidation))
        #expect(await failing.shell.callCount(containing: "&& sbatch ") == 0)
    }

    /// `cluster controller stop` records the job it ended. A job that was
    /// stopped here did not fail, and `ensure` starts the next one where the
    /// caller permits it. A stop that failed records nothing of the kind.
    @Test func aControllerStoppedFromThisMacIsStartedAgainByEnsure() async throws {
        let clock = MovableCLIClock()
        let harness = try makeHarness("ensure-after-stop", clock: clock)
        await scriptHealthySite(harness)
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on("scancel", exit: 0, lines: [])
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        try seedControllerJob(harness)
        let stopped = await harness.runner.run(invocation(harness, .controllerStop))
        #expect(stopped.exitCode == 0)
        let history = try #require(
            harness.operationStore.lastController(forSite: "test-cluster"))
        #expect(history.jobID == "4242")
        #expect(history.wasStoppedHere)
        #expect(!history.wasSeenServing)

        // The queue no longer shows the job, which was never seen serving.
        clock.advance()
        await harness.shell.on("squeue") { earlier in
            let submitted = earlier.contains { $0.contains("&& sbatch ") }
            return ClusterShellResult(
                exitCode: 0, lines: submitted ? ["PENDING|Resources"] : [])
        }
        let onward = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(onward.exitCode == 12)
        #expect(onward.envelope.error == nil)
        #expect(onward.envelope.schedulerJobID == "5151")
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)

        let unstopped = try makeHarness("ensure-after-failed-stop")
        await scriptHealthySite(unstopped)
        await unstopped.shell.on("serverd.host", exit: 1)
        await unstopped.shell.on(
            "scancel", exit: 1,
            lines: ["scancel: error: Kill job error on job id 4242: Invalid job id specified"])
        await unstopped.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        try seedControllerJob(unstopped)
        let failed = await unstopped.runner.run(invocation(unstopped, .controllerStop))
        #expect(failed.exitCode == 70)
        #expect(
            unstopped.operationStore.lastController(forSite: "test-cluster")?.wasStoppedHere
                == false)
        await unstopped.shell.on("squeue", exit: 0, lines: [])
        let refused = await unstopped.runner.run(
            invocation(unstopped, .ensure, permissions: .allMutations))
        #expect(refused.exitCode == 70)
        #expect(refused.envelope.error?.code == "controllerEndedBeforeServing")
        #expect(await unstopped.shell.callCount(containing: "&& sbatch ") == 0)
    }

    /// A stop over a job that had already ended on its own cancelled nothing,
    /// though `scancel` exits with zero for it. The stop says so, records no
    /// stop, and `ensure` goes on withholding: a caller that cycles the
    /// controller with stop and ensure does not get a job for each round.
    @Test func aStopOverAJobThatHadAlreadyEndedLicensesNothing() async throws {
        let clock = MovableCLIClock()
        let harness = try makeHarness("stop-over-an-ended-job", clock: clock)
        await scriptHealthySite(harness, controllerState: "FAILED|NonZeroExitCode")
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on("scancel", exit: 0, lines: [])
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        try seedControllerJob(harness)

        for round in 1...3 {
            clock.advance()
            let stopped = await harness.runner.run(invocation(harness, .controllerStop))
            #expect(stopped.exitCode == 0, "round \(round)")
            #expect(
                stopped.envelope.message
                    == "controller job 4242 had already ended (FAILED) before the stop; "
                    + "nothing was cancelled", "round \(round)")
            // Nothing was changed, and the answer carries how the job ended.
            #expect(!stopped.envelope.changed, "round \(round)")
            #expect(stopped.envelope.schedulerState == "FAILED", "round \(round)")
            #expect(
                ClusterCLIRenderer.humanText(stopped.envelope)
                    .contains("  scheduler job 4242 FAILED"), "round \(round)")
            let history = try #require(
                harness.operationStore.lastController(forSite: "test-cluster"))
            #expect(!history.wasStoppedHere, "round \(round)")
            #expect(history.lastSeenEndState == "FAILED", "round \(round)")
            clock.advance()
            let refused = await harness.runner.run(
                invocation(harness, .ensure, permissions: .allMutations))
            #expect(refused.exitCode == 70, "round \(round)")
            #expect(
                refused.envelope.error?.code == "controllerEndedBeforeServing",
                "round \(round)")
        }
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)

        // The queue forgets the job. The stop recorded how it had ended, and
        // a stop over a job the queue no longer shows records no stop
        // either: the answer is the same.
        clock.advance(by: 600)
        await harness.shell.on("squeue", exit: 0, lines: [])
        let late = await harness.runner.run(invocation(harness, .controllerStop))
        #expect(
            late.envelope.message
                == "the queue did not show controller job 4242 before the stop or after "
                + "it, which is a job that has ended or one the queue does not show yet; "
                + "these records do not say that the stop ended it")
        #expect(!late.envelope.changed)
        #expect(late.envelope.schedulerState == nil)
        #expect(
            harness.operationStore.lastController(forSite: "test-cluster")?.wasStoppedHere
                == false)
        clock.advance()
        let still = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(still.exitCode == 70)
        #expect(still.envelope.error?.code == "controllerEndedBeforeServing")
        #expect(still.envelope.schedulerState == "FAILED")
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
    }

    /// The line of the text output that names the scheduler job read "state
    /// unknown" wherever the answer carried no state: for a job the queue
    /// had answered about (one it no longer shows), and for one that had
    /// just been submitted. It names the job alone there. And the queue's
    /// reason word, which was read with the state and carried for a queued
    /// job alone, inside the message, is carried as `schedulerReason` for
    /// any job the queue shows, an ended one among them, and printed after
    /// the state.
    @Test func theQueuesReasonWordIsCarriedAndAJobWithNoStateIsNotCalledUnknown()
        async throws
    {
        func lines(_ outcome: ClusterCLIOutcome) -> [String] {
            ClusterCLIRenderer.humanText(outcome.envelope).components(separatedBy: "\n")
        }
        func keys(_ outcome: ClusterCLIOutcome) throws -> Set<String> {
            Self.allKeys(in: try outcome.envelope.jsonText())
        }
        /// A site whose records name job 4242, and whose queue answers
        /// `line` for it (or nothing).
        func site(_ name: String, queue line: String?) async throws -> Harness {
            let harness = try makeHarness("reason-\(name)")
            await scriptHealthySite(harness)
            await harness.shell.on("serverd.host", exit: 1)
            await harness.shell.on("squeue", exit: 0, lines: line.map { [$0] } ?? [])
            await harness.shell.on("scancel", exit: 0, lines: [])
            try seedControllerJob(harness)
            return harness
        }

        // A job that ended: every verb that reads the queue carries the
        // reason beside the state.
        let ended = try await site("ended", queue: "FAILED|NonZeroExitCode")
        for verb in [ClusterCLIVerb.controllerStatus, .status, .ensure, .controllerStop] {
            let outcome = await ended.runner.run(
                invocation(ended, verb, permissions: .allMutations))
            #expect(outcome.envelope.schedulerJobID == "4242", "\(verb)")
            #expect(outcome.envelope.schedulerState == "FAILED", "\(verb)")
            #expect(outcome.envelope.schedulerReason == "NonZeroExitCode", "\(verb)")
            #expect(try keys(outcome).contains("schedulerreason"), "\(verb)")
            #expect(
                lines(outcome).contains("  scheduler job 4242 FAILED (NonZeroExitCode)"),
                "\(verb)")
        }
        #expect(await ended.shell.callCount(containing: "&& sbatch ") == 0)

        // Each state the queue shows a job under, with its reason.
        for (line, state, reason) in [
            ("TIMEOUT|TimeLimit", "TIMEOUT", "TimeLimit"),
            ("PENDING|Resources", "PENDING", "Resources"),
            ("SUSPENDED|JobHeldAdmin", "SUSPENDED", "JobHeldAdmin"),
        ] {
            let harness = try await site(state.lowercased(), queue: line)
            let status = await harness.runner.run(invocation(harness, .controllerStatus))
            #expect(status.envelope.schedulerState == state)
            #expect(status.envelope.schedulerReason == reason)
            #expect(lines(status).contains("  scheduler job 4242 \(state) (\(reason))"))
        }
        // The reason is the queue's word about the state the queue gave. A
        // job it shows as `COMPLETING` is answered as `RUNNING`, and one it
        // shows as `CONFIGURING` as `PENDING`: beside a word the queue did
        // not give, its reason is not carried.
        for (line, state) in [
            ("COMPLETING|NonZeroExitCode", "RUNNING"), ("CONFIGURING|Resources", "PENDING"),
        ] {
            let harness = try await site(String(line.prefix(4)).lowercased(), queue: line)
            for verb in [ClusterCLIVerb.controllerStatus, .status] {
                let outcome = await harness.runner.run(invocation(harness, verb))
                #expect(outcome.envelope.schedulerState == state, "\(line) \(verb)")
                #expect(outcome.envelope.schedulerReason == nil, "\(line) \(verb)")
                #expect(
                    lines(outcome).contains("  scheduler job 4242 \(state)"),
                    "\(line) \(verb)")
                #expect(
                    try !keys(outcome).contains("schedulerreason"), "\(line) \(verb)")
            }
        }
        // The reason is the scheduler's own text, and an administrator can
        // write it. A report that is shared passes it through the rules
        // the message goes through.
        var held = ClusterCLIEnvelope(
            verb: "cluster diagnose", state: .pending, message: "queued")
        held.schedulerJobID = "4242"
        held.schedulerState = "PENDING"
        held.schedulerReason = "held by someone@login.example.edu, see /home/someone/held.txt"
        let shared = held.redacted()
        #expect(
            shared.schedulerReason == "held by <user>@login.example.edu, see /home/<user>/held.txt")
        #expect(shared.schedulerState == "PENDING")

        // The answer of a start that finds a job there carries it too, and
        // so does an adoption.
        let queued = try await site("queued", queue: "PENDING|Priority")
        let second = await queued.runner.run(
            invocation(queued, .controllerStart, permissions: .allMutations))
        #expect(second.envelope.message.hasSuffix("not submitting a second"))
        #expect(second.envelope.schedulerReason == "Priority")
        #expect(lines(second).contains("  scheduler job 4242 PENDING (Priority)"))
        let adopted = await queued.runner.run(
            invocation(queued, .controllerAdopt, jobID: "4242"))
        #expect(adopted.envelope.error == nil)
        #expect(adopted.envelope.schedulerReason == "Priority")

        // `None` is the queue's word for no reason, and is not carried.
        let running = try await site("running", queue: "RUNNING|None")
        let serving = await running.runner.run(invocation(running, .controllerStatus))
        #expect(serving.envelope.schedulerState == "RUNNING")
        #expect(serving.envelope.schedulerReason == nil)
        #expect(try !keys(serving).contains("schedulerreason"))
        #expect(lines(serving).contains("  scheduler job 4242 RUNNING"))

        // A job the queue does not show: no state is carried, and none is
        // called unknown. The message and the layer say what the queue said.
        let gone = try await site("gone", queue: nil)
        for verb in [ClusterCLIVerb.controllerStatus, .status, .controllerStop] {
            let outcome = await gone.runner.run(invocation(gone, verb))
            #expect(outcome.envelope.schedulerJobID == "4242", "\(verb)")
            #expect(outcome.envelope.schedulerState == nil, "\(verb)")
            #expect(outcome.envelope.schedulerReason == nil, "\(verb)")
            #expect(lines(outcome).contains("  scheduler job 4242"), "\(verb)")
            #expect(
                !ClusterCLIRenderer.humanText(outcome.envelope).contains("state unknown"),
                "\(verb)")
        }
        let status = await gone.runner.run(invocation(gone, .controllerStatus))
        #expect(
            lines(status).contains(
                "    controller: ended before serving (4242 not in the queue)"))

        // A job that was just submitted, and that nothing has asked the
        // queue about, is named alone too.
        let fresh = try makeHarness("reason-submitted")
        await scriptHealthySite(fresh)
        await fresh.shell.on("serverd.host", exit: 1)
        await fresh.shell.on("squeue", exit: 0, lines: [])
        await fresh.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        let started = await fresh.runner.run(
            invocation(fresh, .controllerStart, permissions: .allMutations))
        #expect(started.exitCode == 12)
        #expect(lines(started).contains("  scheduler job 5151"))
        #expect(!ClusterCLIRenderer.humanText(started.envelope).contains("state unknown"))
    }

    /// What `cluster controller stop` records is what the queue showed of
    /// the job, and not `scancel`'s exit code, which is zero for a job that
    /// has already ended. A job that was there to end is recorded as
    /// stopped here, and `ensure` may start the next one. A job that had
    /// ended is recorded with how it ended. Where the reading before the
    /// stop does not say which it was (the queue could not be read, or
    /// showed the job on its way out), the queue is read once more after
    /// the stop, and where that does not say either, the answer says that
    /// nothing was recorded.
    @Test func whatTheQueueShowsAtAStopDecidesWhatIsRecorded() async throws {
        struct Case {
            var name: String
            /// What `squeue` answers before the stop, and after it.
            var before: ClusterShellResult
            var after: ClusterShellResult
            var stoppedHere: Bool
            var endState: String?
            var message: String
            /// Whether the answer says that the stop changed anything. It
            /// does not where the queue showed, before the stop, a job that
            /// had ended or was already ending, or none, and not where it
            /// showed, after a stop it could not be read before, an end that
            /// is not a stop's.
            var changed = true
            /// How many times the queue is read by the stop.
            var reads: Int
            /// Whether `ensure` submits a job once the queue has forgotten
            /// this one.
            var isFollowed: Bool
            /// What the site's accounting answers where `ensure` asks it how
            /// long the job ran. The answer every row has unless it says
            /// otherwise is a run of twelve seconds, over which `ensure`
            /// would submit nothing: a row that is followed all the same is
            /// one whose run time was not what decided.
            var accounting = ["4242|CANCELLED by 1000|12"]
            /// Whether `ensure` asks it: only of a job that something
            /// outside ended, and that was not stopped from this Mac.
            var asksTheAccounting = false
        }
        func shows(_ line: String) -> ClusterShellResult {
            ClusterShellResult(exitCode: 0, lines: [line])
        }
        let nothing = ClusterShellResult(exitCode: 0, lines: [])
        let unread = ClusterShellResult(
            exitCode: 1, lines: ["slurm_load_jobs error: Unable to contact slurm controller"])
        let cancelled = "cancelled controller job 4242"
        // A job that was already ending was not cancelled by the stop, and
        // the answer does not begin as though it had been.
        func wasEnding(_ word: String = "COMPLETING") -> String {
            "controller job 4242 was already ending (\(word)) before the stop; nothing "
                + "was cancelled. "
        }
        let wasUnread = "; the queue could not be read before the stop"
        let wasNotShown = "; the queue did not show the job before the stop"
        // Nothing is promised of `ensure`, which reads the queue itself, and
        // nobody is told to start a controller.
        let ensureJudges = "`cluster ensure` judges the job by what the queue shows of "
            + "it at its next reading, and where it submits no job to replace this one, "
            + "its answer says why, and who starts the next controller"
        let notShownAfter = "The queue does not show how the job ended after the stop. "
            + ensureJudges
        let notRecorded = ", and it does not show how the job ended after it, so these "
            + "records do not say that the stop ended the job. " + ensureJudges
        let cases = [
            // There to end.
            Case(
                name: "queued", before: shows("PENDING|Resources"), after: nothing,
                stoppedHere: true, endState: nil, message: cancelled, reads: 1,
                isFollowed: true),
            Case(
                name: "running", before: shows("RUNNING|None"), after: nothing,
                stoppedHere: true, endState: nil, message: cancelled, reads: 1,
                isFollowed: true),
            // A word that is not an end: the job is there, and a stop ends
            // it. It is not recorded as how the job ended.
            Case(
                name: "suspended", before: shows("SUSPENDED|None"), after: nothing,
                stoppedHere: true, endState: nil, message: cancelled, reads: 1,
                isFollowed: true),
            // Ended from outside before the stop: the word is recorded, and
            // it is the word, not the stop, that lets a new job follow.
            Case(
                name: "timed out", before: shows("TIMEOUT|TimeLimit"), after: nothing,
                stoppedHere: false, endState: "TIMEOUT",
                message: "controller job 4242 had already ended (TIMEOUT) before the "
                    + "stop; nothing was cancelled",
                changed: false, reads: 1, isFollowed: true,
                accounting: ["4242|TIMEOUT|86400"], asksTheAccounting: true),
            // Not in the queue before the stop: a job that has ended, or one
            // the queue does not show yet. The queue is read once more after
            // the stop, as for a queue that could not be read. Where it does
            // not show the job then either, the answer says what was read,
            // and not that nothing was cancelled, and no stop is recorded.
            Case(
                name: "not shown", before: nothing, after: nothing,
                stoppedHere: false, endState: nil,
                message: "the queue did not show controller job 4242 before the stop "
                    + "or after it, which is a job that has ended or one the queue "
                    + "does not show yet; these records do not say that the stop "
                    + "ended it",
                changed: false, reads: 2, isFollowed: false),
            Case(
                name: "not shown, then unread", before: nothing, after: unread,
                stoppedHere: false, endState: nil,
                message: "the queue did not show controller job 4242 before the stop, "
                    + "and could not be read after it, which is a job that has ended "
                    + "or one the queue does not show yet; these records do not say "
                    + "that the stop ended it",
                changed: false, reads: 2, isFollowed: false),
            // A queue that was late in showing the job shows, after the
            // stop, what the stop did. The answer says that the job was
            // cancelled, and the records say that it was stopped from this
            // Mac: `ensure` does not ask how long it ran, and does not hold
            // a new job back over a job that a person stopped.
            Case(
                name: "not shown, then cancelled", before: nothing,
                after: shows("CANCELLED|None"), stoppedHere: true, endState: "CANCELLED",
                message: cancelled + wasNotShown
                    + ", and it shows the job as CANCELLED after it",
                reads: 2, isFollowed: true),
            Case(
                name: "not shown, then failed", before: nothing,
                after: shows("FAILED|NonZeroExitCode"), stoppedHere: false,
                endState: "FAILED",
                message: "the queue did not show controller job 4242 before the stop, "
                    + "and it shows the job as FAILED after it; a job that a stop ends "
                    + "reads CANCELLED, so nothing was cancelled",
                changed: false, reads: 2, isFollowed: false),
            Case(
                name: "not shown, then running", before: nothing,
                after: shows("RUNNING|None"), stoppedHere: true, endState: nil,
                message: cancelled, reads: 2, isFollowed: true),
            // On its way out after a stop over a job the queue did not
            // show: a job the stop ended, or one that was ending on its
            // own. The answer is of the same kind as the others for a job
            // the queue did not show: it does not begin "cancelled", and it
            // does not say that the stop changed anything.
            Case(
                name: "not shown, then ending", before: nothing,
                after: shows("COMPLETING|None"), stoppedHere: false, endState: nil,
                message: "the queue did not show controller job 4242 before the stop, "
                    + "and it shows the job as COMPLETING after it, which does not say "
                    + "how the job ended; these records do not say that the stop "
                    + "ended it. " + ensureJudges,
                changed: false, reads: 2, isFollowed: false),
            // On its way out, which is how a job that ended on its own looks
            // for a moment. What it shows afterwards is what is recorded.
            Case(
                name: "ending, then failed", before: shows("COMPLETING|None"),
                after: shows("FAILED|NonZeroExitCode"), stoppedHere: false,
                endState: "FAILED",
                message: wasEnding() + "The queue shows the job as FAILED after the stop",
                changed: false, reads: 2, isFollowed: false),
            // A burst buffer's stage-out starts when the job completes: its
            // run is over, as it is for one that is completing.
            Case(
                name: "staging out, then failed", before: shows("STAGE_OUT|None"),
                after: shows("FAILED|NonZeroExitCode"), stoppedHere: false,
                endState: "FAILED",
                message: wasEnding("STAGE_OUT")
                    + "The queue shows the job as FAILED after the stop",
                changed: false, reads: 2, isFollowed: false),
            // A federated job's copy that a sibling cluster took over has not
            // ended: it is there, and the word is not recorded as an end.
            Case(
                name: "revoked", before: shows("REVOKED|None"), after: nothing,
                stoppedHere: true, endState: nil, message: cancelled, reads: 1,
                isFollowed: true),
            // A job that was already ending was not ended by this stop:
            // something else cancelled it. How long it ran decides what
            // `ensure` makes of it.
            Case(
                name: "ending, then cancelled", before: shows("COMPLETING|None"),
                after: shows("CANCELLED|None"), stoppedHere: false, endState: "CANCELLED",
                message: wasEnding() + "The queue shows the job as CANCELLED after the stop",
                changed: false, reads: 2, isFollowed: false, asksTheAccounting: true),
            Case(
                name: "ending, then cancelled after two hours",
                before: shows("COMPLETING|None"), after: shows("CANCELLED|None"),
                stoppedHere: false, endState: "CANCELLED",
                message: wasEnding() + "The queue shows the job as CANCELLED after the stop",
                changed: false, reads: 2, isFollowed: true,
                accounting: ["4242|CANCELLED by 1000|7200"], asksTheAccounting: true),
            Case(
                name: "ending, and still ending", before: shows("COMPLETING|None"),
                after: shows("COMPLETING|None"), stoppedHere: false, endState: nil,
                message: wasEnding() + notShownAfter, changed: false, reads: 2,
                isFollowed: false),
            Case(
                name: "ending, then gone", before: shows("COMPLETING|None"), after: nothing,
                stoppedHere: false, endState: nil,
                message: wasEnding() + notShownAfter, changed: false, reads: 2,
                isFollowed: false),
            // A job that is shown as running after having been shown as
            // ending is not a job this stop is known to have ended.
            Case(
                name: "ending, then running", before: shows("COMPLETING|None"),
                after: shows("RUNNING|None"), stoppedHere: false, endState: nil,
                message: wasEnding() + notShownAfter, changed: false, reads: 2,
                isFollowed: false),
            // The queue could not be read before the stop.
            Case(
                name: "unread, then cancelled", before: unread,
                after: shows("CANCELLED|None"), stoppedHere: true, endState: "CANCELLED",
                message: cancelled + wasUnread
                    + ", and it shows the job as CANCELLED after it",
                reads: 2, isFollowed: true),
            // A job that a stop ends reads CANCELLED. One that reads
            // otherwise after the stop ended some other way: nothing was
            // cancelled, and the answer does not begin as though it had been.
            Case(
                name: "unread, then failed", before: unread,
                after: shows("FAILED|NonZeroExitCode"), stoppedHere: false,
                endState: "FAILED",
                message: "the queue could not be read before the stop, and it shows "
                    + "controller job 4242 as FAILED after it; a job that a stop ends "
                    + "reads CANCELLED, so nothing was cancelled",
                changed: false, reads: 2, isFollowed: false),
            Case(
                name: "unread, then timed out", before: unread,
                after: shows("TIMEOUT|TimeLimit"), stoppedHere: false,
                endState: "TIMEOUT",
                message: "the queue could not be read before the stop, and it shows "
                    + "controller job 4242 as TIMEOUT after it; a job that a stop ends "
                    + "reads CANCELLED, so nothing was cancelled",
                changed: false, reads: 2, isFollowed: true,
                accounting: ["4242|TIMEOUT|86400"], asksTheAccounting: true),
            // Still there after the stop was sent: it was there to end.
            Case(
                name: "unread, then running", before: unread, after: shows("RUNNING|None"),
                stoppedHere: true, endState: nil, message: cancelled, reads: 2,
                isFollowed: true),
            Case(
                name: "unread, then ending", before: unread, after: shows("COMPLETING|None"),
                stoppedHere: false, endState: nil,
                message: cancelled + wasUnread + notRecorded, reads: 2, isFollowed: false),
            Case(
                name: "unread, then gone", before: unread, after: nothing,
                stoppedHere: false, endState: nil,
                message: cancelled + wasUnread + notRecorded, reads: 2, isFollowed: false),
            Case(
                name: "unread twice", before: unread, after: unread,
                stoppedHere: false, endState: nil,
                message: cancelled + wasUnread + notRecorded, reads: 2, isFollowed: false),
        ]
        for item in cases {
            let clock = MovableCLIClock()
            let harness = try makeHarness(
                "stop-\(item.name.replacingOccurrences(of: " ", with: "-"))", clock: clock)
            await scriptHealthySite(harness)
            await harness.shell.on("serverd.host", exit: 1)
            await harness.shell.on("scancel", exit: 0, lines: [])
            await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
            await harness.shell.on("ElapsedRaw", exit: 0, lines: item.accounting)
            let before = item.before
            let after = item.after
            await harness.shell.on("squeue") { earlier in
                earlier.contains { $0.contains("scancel") } ? after : before
            }
            try seedControllerJob(harness)

            let stopped = await harness.runner.run(invocation(harness, .controllerStop))
            #expect(stopped.exitCode == 0, "\(item.name)")
            #expect(stopped.envelope.message == item.message, "\(item.name)")
            #expect(stopped.envelope.schedulerJobID == "4242", "\(item.name)")
            #expect(stopped.envelope.changed == item.changed, "\(item.name)")
            // An answer that says nothing was changed does not begin as a
            // cancellation.
            #expect(
                stopped.envelope.message.hasPrefix("cancelled controller job")
                    == item.changed, "\(item.name)")
            // The answer carries how the job ended where the queue showed
            // that, and no state where it did not.
            #expect(stopped.envelope.schedulerState == item.endState, "\(item.name)")
            #expect(!stopped.envelope.message.contains("controller start"), "\(item.name)")
            #expect(
                await harness.shell.callCount(containing: "squeue") == item.reads,
                "\(item.name)")
            #expect(await harness.shell.callCount(containing: "scancel") == 1, "\(item.name)")
            let history = try #require(
                harness.operationStore.lastController(forSite: "test-cluster"),
                "\(item.name)")
            #expect(history.wasStoppedHere == item.stoppedHere, "\(item.name)")
            #expect(history.lastSeenEndState == item.endState, "\(item.name)")
            // The stop does not ask how long the job ran.
            #expect(
                await harness.shell.callCount(containing: "ElapsedRaw") == 0, "\(item.name)")

            // Some minutes later the queue has forgotten the job.
            clock.advance(by: 600)
            await harness.shell.on("squeue") { earlier in
                let submitted = earlier.contains { $0.contains("&& sbatch ") }
                return ClusterShellResult(
                    exitCode: 0, lines: submitted ? ["PENDING|Resources"] : [])
            }
            let next = await harness.runner.run(
                invocation(harness, .ensure, permissions: .allMutations))
            if item.isFollowed {
                #expect(next.exitCode == 12, "\(item.name)")
                #expect(next.envelope.error == nil, "\(item.name)")
                #expect(next.envelope.schedulerJobID == "5151", "\(item.name)")
            } else {
                #expect(next.exitCode == 70, "\(item.name)")
                #expect(
                    next.envelope.error?.code == "controllerEndedBeforeServing",
                    "\(item.name)")
            }
            #expect(
                await harness.shell.callCount(containing: "&& sbatch ")
                    == (item.isFollowed ? 1 : 0), "\(item.name)")
            #expect(
                (await harness.shell.callCount(containing: "ElapsedRaw") > 0)
                    == item.asksTheAccounting, "\(item.name)")
        }
    }

    /// The queue is read once for a job it shows as running, before the
    /// stop. A job that ends on its own between that reading and the stop is
    /// recorded as stopped, which the reference says: `scancel` exits with
    /// zero for it, and nothing here reads the queue again. An `ensure` that
    /// looks while the queue still shows how the job ended records that, and
    /// the end state outranks the stop.
    @Test func aJobThatEndsBetweenTheReadingAndTheStopIsRecordedAsStopped() async throws {
        let clock = MovableCLIClock()
        let harness = try makeHarness("stop-race", clock: clock)
        await scriptHealthySite(harness)
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on("scancel", exit: 0, lines: [])
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        await harness.shell.on("squeue") { earlier in
            earlier.contains { $0.contains("scancel") }
                ? ClusterShellResult(exitCode: 0, lines: ["FAILED|NonZeroExitCode"])
                : ClusterShellResult(exitCode: 0, lines: ["RUNNING|None"])
        }
        try seedControllerJob(harness)
        let stopped = await harness.runner.run(invocation(harness, .controllerStop))
        #expect(stopped.envelope.message == "cancelled controller job 4242")
        #expect(stopped.envelope.changed)
        #expect(await harness.shell.callCount(containing: "squeue") == 1)
        var history = try #require(
            harness.operationStore.lastController(forSite: "test-cluster"))
        #expect(history.wasStoppedHere)
        #expect(history.lastSeenEndState == nil)

        clock.advance()
        let refused = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(refused.exitCode == 70)
        #expect(refused.envelope.error?.code == "controllerEndedBeforeServing")
        history = try #require(harness.operationStore.lastController(forSite: "test-cluster"))
        #expect(history.lastSeenEndState == "FAILED")
        // The queue forgets the job, and the answer stays.
        clock.advance(by: 600)
        await harness.shell.on("squeue", exit: 0, lines: [])
        let still = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(still.exitCode == 70)
        #expect(still.envelope.error?.code == "controllerEndedBeforeServing")
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
    }

    /// The stop runs the cancel command the site profile declares, as the
    /// engine does for its own jobs. It ran a literal `scancel`, so a site
    /// that wraps the command had its wrapper ignored. A declared command
    /// that is a path to an executable is run too, as the engine runs one.
    /// A declared command that is not one executable is not run.
    @Test func aStopRunsTheCancelCommandTheSiteProfileDeclares() async throws {
        func profile(cancel: String) -> ClusterSiteProfile {
            var profile = slurmProfile()
            guard case .slurm(var slurm) = profile.scheduler else { return profile }
            slurm.commands.cancel = cancel
            profile.scheduler = .slurm(slurm)
            return profile
        }
        let harness = try makeHarness(
            "stop-declared-cancel", profile: profile(cancel: "site-cancel"))
        await scriptHealthySite(harness)
        await harness.shell.on("site-cancel", exit: 0, lines: [])
        try seedControllerJob(harness)
        let stopped = await harness.runner.run(invocation(harness, .controllerStop))
        #expect(stopped.exitCode == 0)
        #expect(stopped.envelope.message == "cancelled controller job 4242")
        #expect(await harness.shell.callCount(containing: "site-cancel 4242") == 1)
        #expect(await harness.shell.callCount(containing: "scancel") == 0)
        #expect(
            harness.operationStore.lastController(forSite: "test-cluster")?.wasStoppedHere
                == true)

        // What the declared command said, under its own name.
        await harness.shell.on(
            "site-cancel", exit: 1, lines: ["site-cancel: error: not permitted"])
        let failed = await harness.runner.run(invocation(harness, .controllerStop))
        #expect(failed.exitCode == 70)
        #expect(failed.envelope.message.hasPrefix("site-cancel exited 1"))
        #expect(failed.envelope.message.hasSuffix("site-cancel: error: not permitted"))

        // A profile that declares none runs `scancel`, as before.
        let plain = try makeHarness("stop-default-cancel")
        await scriptHealthySite(plain)
        await plain.shell.on("scancel", exit: 0, lines: [])
        try seedControllerJob(plain)
        _ = await plain.runner.run(invocation(plain, .controllerStop))
        #expect(await plain.shell.callCount(containing: "scancel 4242") == 1)

        // A path to the command, which the engine accepts for its own
        // cancel command: it is run as declared. It was refused as "not
        // one executable name".
        let byPath = try makeHarness(
            "stop-cancel-by-path", profile: profile(cancel: "/opt/site/bin/site-cancel"))
        await scriptHealthySite(byPath)
        await byPath.shell.on("site-cancel", exit: 0, lines: [])
        try seedControllerJob(byPath)
        let pathed = await byPath.runner.run(invocation(byPath, .controllerStop))
        #expect(pathed.exitCode == 0)
        #expect(pathed.envelope.message == "cancelled controller job 4242")
        #expect(
            await byPath.shell.callCount(containing: "/opt/site/bin/site-cancel 4242") == 1)

        // One executable, never a shell string: nothing is run.
        for (index, words) in [
            "scancel; touch /tmp/x", "scancel --signal=KILL", "$(touch /tmp/x)",
            "/opt/site/bin/", "bin//scancel", "'scancel'", "-oProxyCommand",
        ].enumerated() {
            let unsafe = try makeHarness(
                "stop-unsafe-cancel-\(index)", profile: profile(cancel: words))
            await scriptHealthySite(unsafe)
            try seedControllerJob(unsafe)
            let refused = await unsafe.runner.run(invocation(unsafe, .controllerStop))
            #expect(refused.exitCode == 70, "\(words)")
            #expect(
                refused.envelope.message
                    == "the site profile's cancel command is not one executable, by "
                    + "name or by path (scancel, /opt/site/bin/scancel), so nothing "
                    + "was run; correct `scheduler.slurm.commands.cancel` in the site "
                    + "profile", "\(words)")
            #expect(await unsafe.shell.callCount(containing: "touch") == 0, "\(words)")
            #expect(await unsafe.shell.callCount(containing: "scancel") == 0, "\(words)")
            #expect(!refused.envelope.changed, "\(words)")
            #expect(
                unsafe.operationStore.lastController(forSite: "test-cluster")?
                    .wasStoppedHere == false, "\(words)")
        }
        for (words, isOne) in [
            ("scancel", true), ("site-cancel", true), ("scancel.sh", true),
            ("/usr/bin/scancel", true), ("bin/scancel", true), ("g++", true),
            ("", false), ("/", false), ("scancel ", false), ("a b", false),
            ("scancel\nrm", false), ("~/bin/scancel", false), ("$HOME/scancel", false),
            // A line end after the word. Under Foundation's Objective-C
            // matcher `$` lets it by; under the Swift call made here it does
            // not. `\z` refuses it under both.
            ("scancel\n", false),
            // A word `ssh` on this Mac would read as its own option.
            ("-oProxyCommand", false), ("-E/tmp/x", false), ("-v", false),
            ("/-x/scancel", false), ("site-cancel", true), ("/opt/x-y/scancel", true),
            // A folder, and the shell's own command that runs a file.
            (".", false), ("..", false), ("bin/..", false), ("/opt/.", false),
            ("./scancel", true), ("../bin/scancel", true), ("scancel.", true),
        ] {
            #expect(ClusterProvisioningOperations.isOneExecutable(words) == isOne, "\(words)")
        }
    }

    /// A stop whose `scancel` failed records no stop, whatever the queue
    /// showed, and does not read the queue a second time. A job the queue
    /// showed as ended is still recorded with how it ended. A stop names
    /// the job it was given: the recorded job's history is left alone.
    @Test func aStopThatFailedOrNamedAnotherJobRecordsNothingOfTheRecordedJob() async throws {
        let queues = [["RUNNING|None"], ["COMPLETING|None"], ["FAILED|NonZeroExitCode"], []]
        for (index, before) in queues.enumerated() {
            let name = before.first ?? "not shown"
            let harness = try makeHarness("stop-failed-\(index)")
            await scriptHealthySite(harness)
            await harness.shell.on("squeue", exit: 0, lines: before)
            await harness.shell.on("serverd.host", exit: 1)
            await harness.shell.on(
                "scancel", exit: 1, lines: ["scancel: error: Unable to contact slurm controller"])
            try seedControllerJob(harness)
            let failed = await harness.runner.run(invocation(harness, .controllerStop))
            #expect(failed.exitCode == 70, "\(name)")
            // What `scancel` said, and nothing about what the queue showed:
            // a stop that did not run cancelled nothing either way.
            #expect(failed.envelope.message.hasPrefix("scancel exited 1"), "\(name)")
            #expect(!failed.envelope.message.contains("the queue"), "\(name)")
            #expect(!failed.envelope.message.contains("already ended"), "\(name)")
            // Nothing was changed, and the answer still carries how the job
            // had ended where the queue showed that.
            #expect(!failed.envelope.changed, "\(name)")
            #expect(
                failed.envelope.schedulerState == (name.hasPrefix("FAILED") ? "FAILED" : nil),
                "\(name)")
            #expect(await harness.shell.callCount(containing: "squeue") == 1, "\(name)")
            let history = try #require(
                harness.operationStore.lastController(forSite: "test-cluster"))
            #expect(!history.wasStoppedHere, "\(name)")
            #expect(
                history.lastSeenEndState == (name.hasPrefix("FAILED") ? "FAILED" : nil),
                "\(name)")
        }

        let harness = try makeHarness("stop-another-job")
        await scriptHealthySite(harness)
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on("scancel", exit: 0, lines: [])
        try seedControllerJob(harness)
        let other = await harness.runner.run(
            invocation(harness, .controllerStop, jobID: "777"))
        #expect(other.exitCode == 0)
        #expect(other.envelope.message == "cancelled controller job 777")
        #expect(other.envelope.schedulerJobID == "777")
        // The queue showed job 777 running: the stop ended it, and the
        // answer carries no end state.
        #expect(other.envelope.changed)
        #expect(other.envelope.schedulerState == nil)
        #expect(await harness.shell.joinedCalls().contains { $0.hasSuffix("scancel 777") })
        // The records still name 4242 as the site's controller job, and say
        // nothing of a stop of it.
        let history = try #require(
            harness.operationStore.lastController(forSite: "test-cluster"))
        #expect(history.jobID == "4242")
        #expect(!history.wasStoppedHere)
        #expect(history.lastSeenEndState == nil)
    }

    /// A job that an invocation saw cancelled is still one that was
    /// cancelled once the queue has forgotten it: a new job may follow it,
    /// where the caller permits one. The answer does not turn into a
    /// refusal because some minutes passed.
    @Test func aJobSeenCancelledIsStartedAgainAfterTheQueueForgetsIt() async throws {
        let clock = MovableCLIClock()
        let harness = try makeHarness("cancelled-then-forgotten", clock: clock)
        await scriptHealthySite(harness, controllerState: "CANCELLED|None")
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        // The job ran for two hours before it was cancelled.
        await harness.shell.on("ElapsedRaw", exit: 0, lines: ["4242|CANCELLED by 1000|7200"])
        try seedControllerJob(harness)

        // Without the permission the invocation only looks, and records
        // what it saw: how the job ended, and how long it ran.
        let looked = await harness.runner.run(invocation(harness, .ensure))
        #expect(looked.exitCode == 11)
        let seen = try #require(harness.operationStore.lastController(forSite: "test-cluster"))
        #expect(seen.lastSeenEndState == "CANCELLED")
        #expect(seen.recordedRunSeconds == 7_200)
        let asked = await harness.shell.callCount(containing: "ElapsedRaw")
        #expect(asked > 0)

        clock.advance(by: 600)
        await harness.shell.on("squeue") { earlier in
            let submitted = earlier.contains { $0.contains("&& sbatch ") }
            return ClusterShellResult(
                exitCode: 0, lines: submitted ? ["PENDING|Resources"] : [])
        }
        let onward = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(onward.exitCode == 12)
        #expect(onward.envelope.error == nil)
        #expect(onward.envelope.schedulerJobID == "5151")
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
        // The run time was on record, and was not asked for again.
        #expect(await harness.shell.callCount(containing: "ElapsedRaw") == asked)
    }

    /// `ensure` records how a job ended only where the queue's word is an
    /// end. A job the queue shows as suspended has not ended, and nothing is
    /// recorded of it as though it had.
    @Test func aWordThatIsNotAnEndIsNotRecordedAsHowTheJobEnded() async throws {
        for (state, recorded) in [
            ("SUSPENDED|None", nil), ("REVOKED|None", nil), ("TIMEOUT|TimeLimit", "TIMEOUT"),
        ] as [(String, String?)]
        {
            let harness = try makeHarness("end-word-\(state.prefix(4))")
            await scriptHealthySite(harness, controllerState: state)
            await harness.shell.on("serverd.host", exit: 1)
            try seedControllerJob(harness)
            // Without the permission the invocation only looks. A job that
            // ended is a start that lacks its flag, and one that is
            // suspended is a wait.
            let looked = await harness.runner.run(invocation(harness, .ensure))
            #expect(looked.exitCode == (recorded == nil ? 12 : 11), "\(state)")
            let history = try #require(
                harness.operationStore.lastController(forSite: "test-cluster"))
            #expect(history.lastSeenEndState == recorded, "\(state)")
        }
    }

    /// A job the queue shows under a word that is not an end is still
    /// there: suspended, stopped, requeued, being resized, staging out, or
    /// under a word this build does not know. It was read as a job that had
    /// failed, and `ensure` with `--allow-controller-start` submitted a
    /// second controller beside it. Nothing is submitted beside it, by
    /// `ensure` or by `cluster controller start`, and the answer is a wait.
    @Test func aJobTheQueueShowsUnderAWordThatIsNotAnEndGetsNoSecondController()
        async throws
    {
        let words = [
            "SUSPENDED", "STOPPED", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "RESIZING",
            "SIGNALING", "SPECIAL_EXIT", "RESV_DEL_HOLD", "STAGE_OUT", "REVOKED",
            "A_WORD_FROM_LATER",
        ]
        for (index, word) in words.enumerated() {
            let harness = try makeHarness("present-\(index)")
            await scriptHealthySite(harness, controllerState: "\(word)|None")
            await harness.shell.on("serverd.host", exit: 1)
            await harness.shell.on(
                "&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
            try seedControllerJob(harness)
            let sentence = "the queue shows controller job 4242 as \(word), which is not "
                + "an end: the job is still there, so no controller is submitted beside "
                + "it. This is a wait, not a failure; `cluster controller stop` ends the "
                + "job where a new one is wanted [controller: in the queue (4242 \(word))]"
            // With every permission, and with none: it is a wait, and not a
            // step that lacks its flag.
            for permissions in [ClusterLifecyclePermissions.allMutations, []] {
                let waiting = await harness.runner.run(
                    invocation(harness, .ensure, permissions: permissions))
                #expect(waiting.exitCode == 12, "\(word)")
                #expect(
                    waiting.envelope.state == ClusterLifecycleState.pending.rawValue,
                    "\(word)")
                #expect(waiting.envelope.step == "controllerWait", "\(word)")
                #expect(waiting.envelope.error == nil, "\(word)")
                #expect(waiting.envelope.message == sentence, "\(word)")
                #expect(waiting.envelope.schedulerJobID == "4242", "\(word)")
                #expect(waiting.envelope.schedulerState == word, "\(word)")
                #expect(waiting.envelope.retryAfterSeconds == 30, "\(word)")
                #expect(!waiting.envelope.changed, "\(word)")
            }
            // The verb that submits because it was typed submits none
            // either: the job is there.
            let started = await harness.runner.run(
                invocation(harness, .controllerStart, permissions: .allMutations))
            #expect(started.exitCode == 12, "\(word)")
            #expect(
                started.envelope.message
                    == "controller job 4242 is already \(word) — not submitting a second",
                "\(word)")
            #expect(started.envelope.schedulerJobID == "4242", "\(word)")
            #expect(started.envelope.schedulerState == word, "\(word)")
            #expect(started.envelope.retryAfterSeconds == 30, "\(word)")
            let status = await harness.runner.run(invocation(harness, .controllerStatus))
            #expect(status.exitCode == 12, "\(word)")
            #expect(status.envelope.schedulerState == word, "\(word)")
            #expect(
                status.envelope.layers?.first?.state == "in the queue (4242 \(word))",
                "\(word)")
            #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0, "\(word)")
        }

        // A word that is an end is a job that has gone, as before: with the
        // flag, the next one is submitted.
        let ended = try makeHarness("present-ended")
        await scriptHealthySite(ended)
        await ended.shell.on("serverd.host", exit: 1)
        await ended.shell.on("squeue") { earlier in
            let submitted = earlier.contains { $0.contains("&& sbatch ") }
            return ClusterShellResult(
                exitCode: 0, lines: [submitted ? "PENDING|Resources" : "TIMEOUT|TimeLimit"])
        }
        await ended.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        try seedControllerJob(ended)
        let onward = await ended.runner.run(
            invocation(ended, .ensure, permissions: .allMutations))
        #expect(onward.exitCode == 12)
        #expect(onward.envelope.schedulerJobID == "5151")
        #expect(await ended.shell.callCount(containing: "&& sbatch ") == 1)
    }

    /// A site can set the controller's time limit among the class's own
    /// extra `sbatch` options, which come after the header's `--time`. A job
    /// that the queue no longer shows is judged by that limit: once it has
    /// passed, the job may have run to it, and `ensure` starts the next
    /// one. It was judged by the header's limit, and withheld.
    @Test func aTimeLimitAmongTheExtraOptionsIsTheOneAJobIsJudgedBy() async throws {
        func profile(extras: [String]) -> ClusterSiteProfile {
            var profile = slurmProfile()
            guard case .slurm(var slurm) = profile.scheduler else { return profile }
            slurm.controllerJob.extraSbatch = extras
            profile.scheduler = .slurm(slurm)
            return profile
        }
        for (extras, isFollowed) in [(["--time=2:00:00"], true), ([], false)]
            as [([String], Bool)]
        {
            let clock = MovableCLIClock()
            let harness = try makeHarness(
                "limit-extras-\(extras.count)", profile: profile(extras: extras),
                clock: clock)
            await scriptHealthySite(harness)
            await harness.shell.on("serverd.host", exit: 1)
            await harness.shell.on("squeue") { earlier in
                let submitted = earlier.contains { $0.contains("&& sbatch ") }
                return ClusterShellResult(
                    exitCode: 0, lines: submitted ? ["PENDING|Resources"] : [])
            }
            await harness.shell.on(
                "&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
            try seedControllerJob(harness)
            // Three hours on: past two hours, and short of twenty-four.
            clock.advance(by: 3 * 3_600)
            let next = await harness.runner.run(
                invocation(harness, .ensure, permissions: .allMutations))
            if isFollowed {
                #expect(next.exitCode == 12, "\(extras)")
                #expect(next.envelope.schedulerJobID == "5151", "\(extras)")
            } else {
                #expect(next.exitCode == 70, "\(extras)")
                #expect(
                    next.envelope.error?.code == "controllerEndedBeforeServing",
                    "\(extras)")
            }
            #expect(
                await harness.shell.callCount(containing: "&& sbatch ")
                    == (isFollowed ? 1 : 0), "\(extras)")
        }
    }

    /// Records that a build before this one wrote say nothing of whether a
    /// job served or was stopped. A job they name is left as the scheduler
    /// says it, and `ensure` starts the next one as that build would have:
    /// the day of an update is not a day of refusals.
    @Test func aJobThatAnEarlierBuildRecordedIsStartedAgainAsBefore() async throws {
        for queue in [["FAILED|NonZeroExitCode"], []] {
            let harness = try makeHarness("earlier-build-\(queue.count)")
            await scriptHealthySite(harness)
            await harness.shell.on("serverd.host", exit: 1)
            await harness.shell.on("squeue") { earlier in
                let submitted = earlier.contains { $0.contains("&& sbatch ") }
                return ClusterShellResult(
                    exitCode: 0, lines: submitted ? ["PENDING|Resources"] : queue)
            }
            await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
            try seedControllerJob(harness, recordedInFull: false)
            let history = try #require(
                harness.operationStore.lastController(forSite: "test-cluster"))
            #expect(!history.isRecordedInFull)
            let onward = await harness.runner.run(
                invocation(harness, .ensure, permissions: .allMutations))
            #expect(onward.exitCode == 12, "queue: \(queue)")
            #expect(onward.envelope.error == nil, "queue: \(queue)")
            #expect(onward.envelope.schedulerJobID == "5151", "queue: \(queue)")
        }
    }

    /// `cluster controller adopt` records the job as seen serving where the
    /// job runs and this site's server answers through a forward that is
    /// already there, and not where nothing answers yet.
    @Test func anAdoptionRecordsServingOnlyWhereTheServerAnswers() async throws {
        let answering = try makeHarness(
            "adopt-serving", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(answering)
        let adopted = await answering.runner.run(
            invocation(answering, .controllerAdopt, jobID: "6001"))
        #expect(adopted.exitCode == 0)
        let seen = try #require(
            answering.operationStore.lastController(forSite: "test-cluster"))
        #expect(seen.jobID == "6001")
        #expect(seen.wasSeenServing)

        let silent = try makeHarness("adopt-no-forward")
        await scriptHealthySite(silent)
        let recorded = await silent.runner.run(
            invocation(silent, .controllerAdopt, jobID: "6001"))
        #expect(recorded.exitCode == 0)
        let unseen = try #require(
            silent.operationStore.lastController(forSite: "test-cluster"))
        #expect(unseen.jobID == "6001")
        #expect(!unseen.wasSeenServing)
    }

    /// A server that answers through the forward and refuses the token is
    /// not counted as seen serving: an HTTP 401 does not say whose server
    /// answered, and a job counted wrongly would be one `ensure` submits
    /// over again.
    @Test func aServerThatRefusesTheTokenIsNotCountedAsSeenServing() async throws {
        let harness = try makeHarness(
            "serving-401", storedToken: Self.secretToken, tunnel: .up(localPort: 8712),
            probe: FakeCLIProbe(rejectsEveryToken: true))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        let answered = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(
            answered.envelope.layers?.first { $0.layer == "controller" }?.state
                == "running (4242)")
        #expect(
            answered.envelope.layers?.first { $0.layer == "serverHTTP" }?.state
                .hasPrefix("authFailed") == true)
        #expect(
            harness.operationStore.lastController(forSite: "test-cluster")?.wasSeenServing
                == false)
    }

    /// Two invocations, as two processes. The first fails at the push and
    /// says so. The cause is removed, and the second goes on from there to
    /// a connected site.
    @Test func ensureGoesOnFromTheStepThatFailedOnceItsCauseIsRemoved() async throws {
        let harness = try makeHarness("ensure-failed-then-on")
        let deployed = try installVerifiablePayload(harness)
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        await harness.shell.on(ClusterProvisioner.deploymentManifestFileName, exit: 1)
        await harness.shell.on("/usr/bin/rsync", exit: 23, lines: Self.rsyncSaid)

        let first = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(first.exitCode == 70)
        #expect(first.envelope.step == "pushCode")
        #expect(first.envelope.error?.code == "pushCodeFailed")
        #expect(first.envelope.nextAction == nil)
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

        let second = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(second.exitCode == 0)
        #expect(second.envelope.state == ClusterLifecycleState.ready.rawValue)
        #expect(second.envelope.error == nil)
        #expect(second.envelope.changed)
        #expect(second.envelope.endpoint?.hasPrefix("http://127.0.0.1:") == true)
        #expect(await harness.shell.callCount(containing: "/usr/bin/rsync") == 2)
        #expect(harness.tunnel.openCount == 1)
    }

    /// A site whose environment file drifts from the profile, and whose
    /// validation fails. The answer is the validation's failure, and the
    /// drift advisory is still there beside it.
    @Test func aSiteThatDriftsAndFailsItsValidationAnswersTheFailureAndKeepsTheAdvisory()
        async throws
    {
        let harness = try makeHarness("ensure-drift-and-failed-validation")
        await scriptHealthySite(harness)
        await installEnvironmentFile(harness, Self.handKeptEnvironment)
        await harness.shell.on(
            "profile validate", exit: 1,
            lines: [
                "OK   profile: cluster/login/slurm",
                "FAIL runRoot: /scratch/me/ws/runs is not writable",
                "1 failure(s), 0 warning(s)",
            ])

        let outcome = await harness.runner.run(
            invocation(harness, .ensure, target: .validated))
        #expect(outcome.exitCode == 70)
        #expect(outcome.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(outcome.envelope.step == "validate")
        #expect(outcome.envelope.error?.code == "validateFailed")
        #expect(outcome.envelope.message.hasPrefix(
            "FAIL runRoot: /scratch/me/ws/runs is not writable"))
        #expect(outcome.envelope.nextAction == nil)
        // The validation's finding and the drift advisory, both as fields.
        let details = try #require(outcome.envelope.advisoryDetails)
        #expect(details.contains { $0.code == "runRoot" && $0.severity == "failure" })
        let drift = try #require(details.first { $0.code == "environmentFileDrift" })
        #expect(drift.severity == "warning")
        #expect(drift.layer == "environmentFile")
        // And both as sentences.
        let sentences = try #require(outcome.envelope.advisories)
        #expect(sentences.contains { $0.hasPrefix("environmentFileDrift: ") })
        #expect(sentences.contains { $0.contains("runRoot") })
        // The layers say the same two things.
        let layers = try #require(outcome.envelope.layers)
        #expect(layers.first { $0.layer == "profileValidation" }?.state == "fail (1)")
        #expect(
            layers.first { $0.layer == "environmentFile" }?.state
                .hasPrefix("warn (differs from the profile's render") == true)
        // No value of the file that was kept by hand is in the answer.
        #expect(!(try outcome.envelope.jsonText()).contains(Self.handKeptSecret))
    }

    // MARK: the installed environment file (public issue #18)

    /// A file kept by hand: a variable the profile does not declare, a value
    /// under a secret-like name, and a line that is not an export.
    private static let handKeptEnvironment = """
        # kept by hand since first setup
        export STEERLAB_SERVER_PROFILE=cluster
        export STEERLAB_ROOT="/scratch/someone/old-ws"
        export STEERLAB_MAX_LOADED_MODELS=2
        export EXAMPLE_API_TOKEN="never-show-this-value-73"
        module load CUDA/12.8

        """
    private static let handKeptSecret = "never-show-this-value-73"

    private static func digest(_ text: String) -> String {
        ClusterSupportPaths.sha256Hex(Data(text.utf8))
    }

    /// Answer the read of the installed environment file (nil: none there).
    private func installEnvironmentFile(
        _ harness: Harness, _ text: String?, linkTarget: String? = nil
    ) async {
        await harness.shell.on(
            "STEERLAB_ENV_FILE_STATE", exit: 0,
            lines: environmentFileReadAnswer(text, linkTarget: linkTarget))
    }

    /// The dry run of a CURRENT script, which reports the outcome it plans.
    private func scriptDryRun(
        _ harness: Harness, outcome: String, installed: String, needle: String = "bootstrap"
    ) async {
        await harness.shell.on(
            needle, exit: 0,
            lines: [
                "bootstrap.sh plan (dry run — nothing executed):",
                #"{"ok":true,"steps":{"condaDetect":"planned","envFile":"planned"},"#
                    + #""envFile":"/home/me/steerlab-cluster.env","prefix":"/p","#
                    + #""envFileOutcome":"\#(outcome)","envFileInstalledSha256":"\#(installed)"}"#,
            ])
    }

    /// **A1, A2, A9.** `bootstrap plan` on a site whose file differs: the plan
    /// says KEPT, shows the difference in the text and carries it in the
    /// envelope, raises the drift advisory — and neither the output nor the
    /// operation journal holds a masked value or a line of the file.
    @Test func bootstrapPlanSaysADifferingFileWillBeKeptAndCarriesTheDifference()
        async throws
    {
        let harness = try makeHarness("env-plan-keep", storedToken: Self.secretToken)
        await scriptHealthySite(harness)
        await installEnvironmentFile(harness, Self.handKeptEnvironment)
        await scriptDryRun(
            harness, outcome: "kept", installed: Self.digest(Self.handKeptEnvironment))

        let planned = await harness.runner.run(invocation(harness, .bootstrapPlan))
        #expect(planned.exitCode == 0)
        #expect(planned.envelope.state == ClusterLifecycleState.planned.rawValue)
        #expect(planned.envelope.message.contains("will be KEPT"))
        #expect(!planned.envelope.message.contains("will be installed"))
        let file = try #require(planned.envelope.environmentFile)
        #expect(file.state == .differs)
        #expect(file.disposition == .keep)
        #expect(file.onlyOnSite.map(\.name) == ["STEERLAB_MAX_LOADED_MODELS", "EXAMPLE_API_TOKEN"])
        #expect(file.changed.map(\.name) == ["STEERLAB_ROOT"])
        #expect(file.uncomparedLineCount == 1)
        let advisory = try #require(planned.envelope.advisories?.first)
        #expect(advisory.hasPrefix("environmentFileDrift: "))
        #expect(advisory.contains("STEERLAB_MAX_LOADED_MODELS"))
        #expect(advisory.contains("--site test-cluster --replace-env-file"))
        #expect(planned.envelope.bootstrapSteps?.map(\.step) == ["condaDetect", "envFile"])

        // --json: the structured block, with both digests and the three lists.
        let json = try planned.envelope.jsonText()
        let object = try #require(
            try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        let block = try #require(object["environmentFile"] as? [String: Any])
        #expect(block["state"] as? String == "differs")
        #expect(block["disposition"] as? String == "keep")
        #expect(block["installedSHA256"] as? String == Self.digest(Self.handKeptEnvironment))
        #expect(
            block["renderSHA256"] as? String
                == ClusterEnvironmentRenderer.envFileDigest(slurmProfile()))
        #expect((block["onlyOnSite"] as? [[String: Any]])?.count == 2)
        #expect((block["onlyInProfile"] as? [[String: Any]])?.isEmpty == false)
        #expect((block["changed"] as? [[String: Any]])?.count == 1)
        #expect(block["uncomparedLineCount"] as? Int == 1)

        // Text: the difference is under the plan's preamble, once.
        let text = ClusterCLIRenderer.humanText(planned.envelope)
        #expect(text.contains("will be KEPT"))
        #expect(
            text.contains(
                "bootstrap:    STEERLAB_MAX_LOADED_MODELS=2 — declare it in "
                    + "environment.extraExports"))
        #expect(text.contains("EXAMPLE_API_TOKEN=<masked>"))
        #expect(text.components(separatedBy: "STEERLAB_MAX_LOADED_MODELS=2").count == 2)
        #expect(text.contains("ADVISORY: environmentFileDrift: "))

        // Nothing of the installed file but the masked difference, anywhere.
        var written = json + text
        for record in harness.operationStore.records(forSite: "test-cluster") {
            written += record.transcript.joined(separator: "\n")
            written += record.steps.map(\.message).joined(separator: "\n")
        }
        #expect(!written.contains(Self.handKeptSecret))
        #expect(!written.contains("kept by hand since first setup"))
        #expect(!written.contains("module load"))

        // The durable review says what it is: a plan that keeps the file.
        let planHash = try #require(planned.envelope.planHash)
        let reviewed = try #require(
            harness.operationStore.reviewedBootstrapPlan(
                forSite: "test-cluster", planHash: planHash))
        #expect(reviewed.replacesEnvironmentFile == false)
        #expect(reviewed.expectedInstalledEnvironment == nil)
        let dryRun = try #require(
            await harness.shell.joinedCalls().last { $0.contains("--dry-run") })
        #expect(!dryRun.contains("--replace-env-file"))
    }

    /// **A3.** A replacement is asked for on `bootstrap plan` and nowhere
    /// else. The apply takes only that plan's hash, and learns from the
    /// recorded review that it replaces, and which file.
    @Test func aReplacementIsAppliedOnlyThroughThePlanThatShowedIt() async throws {
        // The flag exists on `bootstrap plan` alone.
        #expect(
            try ClusterCLIParser.parse(["bootstrap", "plan", "--site", "s", "--replace-env-file"])
                .replaceEnvironmentFile)
        #expect(
            try !ClusterCLIParser.parse(["bootstrap", "plan", "--site", "s"])
                .replaceEnvironmentFile)
        for arguments in [
            ["bootstrap", "apply", "--site", "s", "--plan-hash", "h", "--replace-env-file"],
            ["ensure", "--site", "s", "--replace-env-file"],
            ["bootstrap", "apply", "--site", "s", "--plan-hash", "h", "--force"],
        ] {
            do {
                _ = try ClusterCLIParser.parse(arguments)
                Issue.record("\(arguments) must not parse")
            } catch let error as ClusterCLIError {
                #expect(error.code == "unknownFlag")
            }
        }

        let harness = try makeHarness("env-replace")
        await scriptHealthySite(harness)
        await installEnvironmentFile(harness, Self.handKeptEnvironment)
        let installed = Self.digest(Self.handKeptEnvironment)
        await scriptDryRun(harness, outcome: "replaced", installed: installed)
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)

        var replacing = invocation(harness, .bootstrapPlan)
        replacing.replaceEnvironmentFile = true
        let planned = await harness.runner.run(replacing)
        #expect(planned.exitCode == 0)
        let planHash = try #require(planned.envelope.planHash)
        #expect(planned.envelope.environmentFile?.disposition == .replace)
        #expect(planned.envelope.message.contains("will be REPLACED"))
        // A replacement is not a drift to be warned about: it is the repair.
        #expect(planned.envelope.advisories == nil)
        let dryRun = try #require(
            await harness.shell.joinedCalls().last { $0.contains("--dry-run") })
        #expect(dryRun.contains("--replace-env-file --expect-installed-env-sha256 \(installed)"))
        let reviewed = try #require(
            harness.operationStore.reviewedBootstrapPlan(
                forSite: "test-cluster", planHash: planHash))
        #expect(reviewed.replacesEnvironmentFile)
        #expect(reviewed.expectedInstalledEnvironment == installed)

        // A keep-plan made for the same site has a different hash. (The
        // script's dry run then says `kept`: a plan is issued only when the
        // script's own report agrees with it.)
        await scriptDryRun(harness, outcome: "kept", installed: installed, needle: "--dry-run")
        let kept = await harness.runner.run(invocation(harness, .bootstrapPlan))
        #expect(kept.envelope.planHash != nil)
        #expect(kept.envelope.planHash != planHash)
        await scriptDryRun(
            harness, outcome: "replaced", installed: installed, needle: "--dry-run")

        // Apply: the hash alone. The submit carries both flags.
        let previous = "/home/me/steerlab-cluster.env.previous-\(installed.prefix(8))"
        await harness.shell.on(
            "submit-bootstrap-job.sh", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4242",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                #"{"ok":true,"steps":{"condaDetect":"ok","envFile":"ok"},"envFile":"/e","#
                    + #""prefix":"/p","envFileOutcome":"replaced","#
                    + #""envFilePrevious":"\#(previous)"}"#,
            ])
        let applied = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: planHash))
        #expect(applied.exitCode == 0)
        #expect(applied.envelope.state == ClusterLifecycleState.ready.rawValue)
        #expect(applied.envelope.environmentFile?.disposition == .replaced)
        #expect(applied.envelope.environmentFile?.previousFile == previous)
        #expect(applied.envelope.message.contains("was replaced with the profile's render"))
        #expect(applied.envelope.message.contains(previous))
        #expect(applied.envelope.advisories == nil)
        let submit = try #require(
            await harness.shell.joinedCalls().last {
                $0.contains("submit-bootstrap-job.sh --bootstrap-script")
            })
        #expect(submit.contains("--replace-env-file --expect-installed-env-sha256 \(installed)"))
        #expect(!submit.contains("--dry-run"))
    }

    /// **A3.** Between the plan and the apply the file is edited. The apply
    /// is refused by name, with the repair to run, and nothing is pushed or
    /// submitted. And a replacement's hash with no recorded review of it
    /// replaces nothing: it is simply not this site's reviewed plan.
    @Test func aReplacementIsRefusedWhenTheFileChangedAfterThePlan() async throws {
        let harness = try makeHarness("env-changed")
        await scriptHealthySite(harness)
        await installEnvironmentFile(harness, Self.handKeptEnvironment)
        await scriptDryRun(
            harness, outcome: "replaced", installed: Self.digest(Self.handKeptEnvironment))
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        var replacing = invocation(harness, .bootstrapPlan)
        replacing.replaceEnvironmentFile = true
        let planned = await harness.runner.run(replacing)
        let planHash = try #require(planned.envelope.planHash)

        // The hand edit.
        await installEnvironmentFile(
            harness, Self.handKeptEnvironment + "export EDITED_SINCE=1\n")
        let pushesBefore = await harness.shell.callCount(containing: "STEERLAB_RENDERED_ENV_EOF")
        let refused = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: planHash))
        #expect(refused.exitCode == 70)
        #expect(refused.envelope.state == ClusterLifecycleState.failed.rawValue)
        let error = try #require(refused.envelope.error)
        #expect(error.code == "environmentFileChanged")
        #expect(error.reason.contains("is not the file the reviewed plan saw"))
        #expect(error.reason.contains("nothing was changed"))
        #expect(
            error.repairAction
                == "plan again: `steerlab-cli cluster bootstrap plan --site test-cluster "
                + "--replace-env-file` shows the difference against the file as it is now, "
                + "and prints the plan hash to apply")
        #expect(
            await harness.shell.callCount(containing: "STEERLAB_RENDERED_ENV_EOF")
                == pushesBefore, "the render was not pushed")
        #expect(
            await harness.shell.joinedCalls().filter {
                $0.contains("submit-bootstrap-job.sh --bootstrap-script")
                    && !$0.contains("--dry-run")
            }.isEmpty, "nothing was submitted")

        // The same hash on a machine that never recorded the review: there is
        // nothing to say it replaces anything, so it is a mismatch.
        let elsewhere = try makeHarness("env-changed-elsewhere")
        await scriptHealthySite(elsewhere)
        await installEnvironmentFile(elsewhere, Self.handKeptEnvironment)
        let stranger = await elsewhere.runner.run(
            invocation(elsewhere, .bootstrapApply, planHash: planHash))
        #expect(stranger.envelope.error?.code == "bootstrapPlanMismatch")
        #expect(
            await elsewhere.shell.joinedCalls().filter { $0.contains("bootstrap.sh") }.isEmpty)
    }

    /// The refusals a replacement can meet, as an agent reads them: each has
    /// its own code, a sentence that says what was found, and a repair that
    /// names this site — and the state says whether anything was attempted.
    @Test func aReplacementsRefusalsCarryTheirOwnCodesAndRepairs() async throws {
        // Two options that cannot both hold: nothing is attempted (64).
        let harness = try makeHarness("env-refusals")
        await scriptHealthySite(harness)
        var contradictory = invocation(harness, .bootstrapPlan)
        contradictory.replaceEnvironmentFile = true
        contradictory.overrides.materializeEnvironmentFile = false
        let noRender = await harness.runner.run(contradictory)
        #expect(noRender.exitCode == 64)
        #expect(noRender.envelope.state == ClusterLifecycleState.blocked.rawValue)
        #expect(noRender.envelope.error?.code == "environmentFileReplaceNeedsRender")
        #expect(
            noRender.envelope.error?.repairAction == "plan again without --no-materialize-env")
        #expect(noRender.envelope.planHash == nil)
        #expect(
            harness.operationStore.lastBootstrapPlanHash(forSite: "test-cluster") == nil,
            "a refused plan records no review")

        // A file that cannot be read: nothing to plan a replacement against.
        var replacing = invocation(harness, .bootstrapPlan)
        replacing.replaceEnvironmentFile = true
        let unreadable = await harness.runner.run(replacing)
        #expect(unreadable.exitCode == 70)
        #expect(unreadable.envelope.error?.code == "environmentFileUnreadable")
        #expect(
            unreadable.envelope.error?.repairAction
                == "check the SSH session with `steerlab-cli cluster auth status --site "
                + "test-cluster`, then plan again")
        #expect(unreadable.envelope.environmentFile?.state == .unknown)

        // The script's own second check refuses: the apply fails by the same
        // name as the client's first check, with the same repair.
        await installEnvironmentFile(harness, Self.handKeptEnvironment)
        let installed = Self.digest(Self.handKeptEnvironment)
        await scriptDryRun(harness, outcome: "replaced", installed: installed)
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        let planned = await harness.runner.run(replacing)
        let planHash = try #require(planned.envelope.planHash)
        await harness.shell.on(
            "submit-bootstrap-job.sh", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4242",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-code-1 job=4242 exit=1",
                "bootstrap.sh: STEP FAILED [envFile]: environmentFileChanged — …",
                #"{"ok":false,"steps":{"condaDetect":"ok","envFile":"failed"},"envFile":"/e","#
                    + #""prefix":"/p","envFileOutcome":"changed","#
                    + #""envFileInstalledSha256":"\#(String(repeating: "e", count: 64))"}"#,
            ])
        let refused = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: planHash))
        #expect(refused.exitCode == 70)
        #expect(refused.envelope.error?.code == "environmentFileChanged")
        #expect(
            refused.envelope.error?.reason.contains("is not the file the reviewed plan saw")
                == true)
        #expect(
            refused.envelope.error?.repairAction.contains(
                "steerlab-cli cluster bootstrap plan --site test-cluster --replace-env-file")
                == true)
        #expect(
            refused.envelope.bootstrapSteps?.contains(.init(step: "envFile", state: "failed"))
                == true)
        #expect(harness.operationStore.pendingBootstrapJob(forSite: "test-cluster") == nil)
    }

    /// **A4.** An apply that keeps a differing file leaves the site `ready`
    /// with the `environmentFileKept` advisory, naming the variables and both
    /// repairs, and carries each step's state from the script's own report.
    @Test func aKeptFileIsReadyWithAnAdvisoryAndTheScriptsOwnSteps() async throws {
        let harness = try makeHarness("env-kept")
        await scriptHealthySite(harness)
        await installEnvironmentFile(harness, Self.handKeptEnvironment)
        await scriptDryRun(
            harness, outcome: "kept", installed: Self.digest(Self.handKeptEnvironment))
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        let planned = await harness.runner.run(invocation(harness, .bootstrapPlan))
        let planHash = try #require(planned.envelope.planHash)

        await harness.shell.on(
            "submit-bootstrap-job.sh", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4242",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                #"{"ok":true,"steps":{"condaDetect":"ok","envCreate":"ok","#
                    + #""serverInstall":"ok","envFile":"skipped","profileValidate":"ok"},"#
                    + #""envFile":"/e","prefix":"/p","envFileOutcome":"kept"}"#,
            ])
        let applied = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: planHash))
        #expect(applied.exitCode == 0)
        #expect(applied.envelope.state == ClusterLifecycleState.ready.rawValue)
        #expect(applied.envelope.error == nil)
        #expect(applied.envelope.message.hasPrefix("bootstrap ok — job 4242 — env /p; "))
        #expect(applied.envelope.message.contains("was KEPT"))
        #expect(applied.envelope.environmentFile?.disposition == .kept)
        let advisory = try #require(applied.envelope.advisories?.first)
        #expect(advisory.hasPrefix("environmentFileKept: "))
        #expect(advisory.contains("STEERLAB_MAX_LOADED_MODELS"))
        #expect(advisory.contains("STEERLAB_ROOT"))
        #expect(advisory.contains("declare the site's variables in the profile"))
        #expect(advisory.contains("--site test-cluster --replace-env-file"))
        #expect(
            applied.envelope.bootstrapSteps
                == [
                    .init(step: "condaDetect", state: "ok"),
                    .init(step: "envCreate", state: "ok"),
                    .init(step: "serverInstall", state: "ok"),
                    .init(step: "envFile", state: "skipped"),
                    .init(step: "profileValidate", state: "ok"),
                ])

        let text = ClusterCLIRenderer.humanText(applied.envelope)
        #expect(text.contains("  bootstrap steps:\n    condaDetect: ok"))
        #expect(text.contains("    envFile: skipped"))
        #expect(text.contains("differs from the profile's render:"))
        #expect(text.contains("STEERLAB_MAX_LOADED_MODELS=2"))
        #expect(text.contains("ADVISORY: environmentFileKept: "))
        let json = try applied.envelope.jsonText()
        #expect(!(json + text).contains(Self.handKeptSecret))
        for record in harness.operationStore.records(forSite: "test-cluster") {
            #expect(!record.transcript.joined().contains(Self.handKeptSecret))
            #expect(!record.steps.map(\.message).joined().contains(Self.handKeptSecret))
        }
    }

    /// **AF2.** No value of the installed file is written to disk on the Mac.
    /// The person who asked sees the difference with its values — in the
    /// text, and in the `--json` document they asked for. What is PERSISTED
    /// (the operation store, for a plan and for an apply) carries the same
    /// difference by variable name and profile field only, with no value on
    /// either side: not a masked one, and not an ordinary one.
    @Test func noValueOfTheInstalledFileIsWrittenToDisk() async throws {
        let harness = try makeHarness("env-recorded")
        await scriptHealthySite(harness)
        await installEnvironmentFile(harness, Self.handKeptEnvironment)
        await scriptDryRun(
            harness, outcome: "kept", installed: Self.digest(Self.handKeptEnvironment))
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        let planned = await harness.runner.run(invocation(harness, .bootstrapPlan))
        let planHash = try #require(planned.envelope.planHash)
        await harness.shell.on(
            "submit-bootstrap-job.sh", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4242",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                #"{"ok":true,"steps":{"envFile":"skipped"},"envFile":"/e","prefix":"/p","#
                    + #""envFileOutcome":"kept"}"#,
            ])
        let applied = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: planHash))
        #expect(applied.exitCode == 0)

        // Shown, live, with values: both verbs.
        let workspace = try #require(planned.envelope.environmentFile?.changed.first)
        #expect(workspace.name == "STEERLAB_ROOT")
        #expect(workspace.siteValue == #""/scratch/someone/old-ws""#)
        for envelope in [planned.envelope, applied.envelope] {
            let shown = ClusterCLIRenderer.humanText(envelope) + (try envelope.jsonText())
            #expect(shown.contains("STEERLAB_MAX_LOADED_MODELS=2"))
            #expect(shown.contains("/scratch/someone/old-ws"))
        }

        // Recorded, on disk: by name and field only.
        let records = harness.operationStore.records(forSite: "test-cluster")
        #expect(records.count >= 2)
        var recorded = ""
        for record in records {
            recorded += record.transcript.joined(separator: "\n") + "\n"
            recorded += record.steps.map(\.message).joined(separator: "\n") + "\n"
        }
        #expect(
            recorded.contains(
                "bootstrap (names only):    STEERLAB_MAX_LOADED_MODELS — declare it in "
                    + "environment.extraExports"))
        #expect(
            recorded.contains(
                "bootstrap (names only):    STEERLAB_ROOT (\(workspace.profileField))"))
        #expect(recorded.contains("bootstrap (names only):    EXAMPLE_API_TOKEN — "))
        for value in [
            "STEERLAB_MAX_LOADED_MODELS=2", "/scratch/someone/old-ws", "<masked>",
            Self.handKeptSecret, "kept by hand since first setup", "module load",
        ] {
            #expect(!recorded.contains(value), "recorded: \(value)")
        }
        // The profile's side of a changed variable is not recorded either.
        #expect(!recorded.contains(workspace.profileValue))
        #expect(!recorded.contains(ClusterEnvironmentFileReport.differenceLinePrefix))
        // …and the same holds of the bytes of every file the store wrote.
        let stored = FileManager.default.enumerator(
            at: harness.root, includingPropertiesForKeys: nil)
        var bytes = ""
        while let url = stored?.nextObject() as? URL {
            guard (try? url.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true,
                url.path.contains("operations") || url.pathExtension == "json"
            else { continue }
            bytes += (try? String(contentsOf: url, encoding: .utf8)) ?? ""
        }
        #expect(bytes.contains("names only"), "the store's files were read")
        #expect(!bytes.contains("old-ws"))
        #expect(!bytes.contains("LOADED_MODELS=2"))
        #expect(!bytes.contains(Self.handKeptSecret))

        // The last fence: a live difference line handed to the store is not
        // written, whoever forgot to convert it.
        var stray = try #require(records.first)
        stray.transcript = [
            "bootstrap: a sentence",
            "bootstrap:    EXAMPLE_VALUE=never-recorded-88 — declare it in x",
            "bootstrap (names only):    EXAMPLE_VALUE — declare it in x",
        ]
        try harness.operationStore.save(stray)
        let reread = try #require(
            harness.operationStore.records(forSite: "test-cluster")
                .first { $0.operationID == stray.operationID })
        #expect(reread.transcript == [
            "bootstrap: a sentence",
            "bootstrap (names only):    EXAMPLE_VALUE — declare it in x",
        ])
    }

    /// **AF5.** An apply that REPLACED the file and then failed a later step
    /// — the likely failure after replacing a hand-kept file — says so: in
    /// the message, with where the old file is; in the repair; and in the
    /// text output, which prints what was done to the file in every state.
    @Test func anApplyThatReplacedTheFileAndThenFailedSaysSo() async throws {
        let harness = try makeHarness("env-replaced-then-failed")
        await scriptHealthySite(harness)
        await installEnvironmentFile(harness, Self.handKeptEnvironment)
        let installed = Self.digest(Self.handKeptEnvironment)
        await scriptDryRun(harness, outcome: "replaced", installed: installed)
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        var replacing = invocation(harness, .bootstrapPlan)
        replacing.replaceEnvironmentFile = true
        let planHash = try #require(await harness.runner.run(replacing).envelope.planHash)

        let previous = "/home/me/steerlab-cluster.env.previous-\(installed.prefix(8))"
        await harness.shell.on(
            "submit-bootstrap-job.sh", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4243",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-code-1 job=4243 exit=1",
                #"{"ok":false,"steps":{"serverInstall":"ok","envFile":"ok","#
                    + #""profileValidate":"failed"},"envFile":"/home/me/steerlab-cluster.env","#
                    + #""prefix":"/p","envFileOutcome":"replaced","#
                    + #""envFilePrevious":"\#(previous)"}"#,
            ])
        let applied = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: planHash))
        #expect(applied.exitCode == 70)
        #expect(applied.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(
            applied.envelope.message.hasPrefix(
                "bootstrap step(s) failed: profileValidate; BEFORE it failed, the "
                    + "environment file ~/steerlab-cluster.env was replaced with the "
                    + "profile's render; the old file is kept as \(previous)"))
        let repair = try #require(applied.envelope.error?.repairAction)
        #expect(repair.contains("The environment file was replaced before the failure"))
        #expect(repair.contains(previous))
        #expect(applied.envelope.environmentFile?.disposition == .replaced)
        #expect(applied.envelope.environmentFile?.previousFile == previous)
        let text = ClusterCLIRenderer.humanText(applied.envelope)
        #expect(
            text.contains(
                "  environment file ~/steerlab-cluster.env: replaced — the old file is "
                    + "kept as \(previous)"))
        #expect(text.contains("    profileValidate: failed"))
    }

    /// **AF6.** A bootstrap job this Mac submitted for ANOTHER plan is not
    /// followed as if it were this plan's. The apply is refused before
    /// anything runs — in the state `operationInProgress` uses — naming the
    /// job, with a repair that can be carried out as written.
    @Test func aJobSubmittedForAnotherPlanIsRefusedByNameThroughTheCLI() async throws {
        let harness = try makeHarness("env-other-plan")
        await scriptHealthySite(harness)
        await installEnvironmentFile(harness, Self.handKeptEnvironment)
        let installed = Self.digest(Self.handKeptEnvironment)
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)

        // Plan R (replace), apply it: the job waits in the queue.
        await scriptDryRun(harness, outcome: "replaced", installed: installed)
        var replacing = invocation(harness, .bootstrapPlan)
        replacing.replaceEnvironmentFile = true
        let replaceHash = try #require(await harness.runner.run(replacing).envelope.planHash)
        await harness.shell.on(
            "submit-bootstrap-job.sh", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4244",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0, lines: ["STEERLAB_BOOTSTRAP_STATUS=pending job=4244"])
        let waiting = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: replaceHash))
        #expect(waiting.envelope.state == ClusterLifecycleState.pending.rawValue)

        // The researcher changes their mind: plan K (keep), apply it.
        await scriptDryRun(harness, outcome: "kept", installed: installed, needle: "--dry-run")
        let keepHash = try #require(
            await harness.runner.run(invocation(harness, .bootstrapPlan)).envelope.planHash)
        #expect(keepHash != replaceHash)
        let callsBefore = await harness.shell.joinedCalls().count
        let refused = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: keepHash))
        #expect(refused.envelope.error?.code == "bootstrapJobForAnotherPlan")
        let inProgress = ClusterCLIEnvelope.failure(
            verb: "x", code: "operationInProgress", reason: "x", repairAction: "x")
        #expect(refused.envelope.state == inProgress.state)
        #expect(refused.exitCode == ClusterCLIOutcome(envelope: inProgress).exitCode)
        #expect(refused.envelope.message.contains("bootstrap job 4244 is already submitted"))
        let repair = try #require(refused.envelope.error?.repairAction)
        #expect(
            repair.contains(
                "`steerlab-cli cluster bootstrap apply --site test-cluster --plan-hash "
                    + "\(replaceHash)` resumes job 4244"))
        #expect(repair.contains("`scancel 4244`"))
        #expect(await harness.shell.joinedCalls().count == callsBefore, "nothing ran")

        // The job's own plan still follows it.
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4244 exit=0",
                #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                    + #""envFileOutcome":"replaced","envFilePrevious":"/e.previous-1"}"#,
            ])
        let followed = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: replaceHash))
        #expect(followed.exitCode == 0)
        #expect(followed.envelope.environmentFile?.disposition == .replaced)
        #expect(!followed.envelope.message.contains("ADOPTED"))
    }

    /// **Final review 1.** A pending bootstrap job never locks a site out.
    /// The job waits in the queue under plan H1, and one field of the profile
    /// then changes, so the current plan is H2. `apply --plan-hash H2` is
    /// refused by name, and the command its repair prints is accepted:
    /// `apply --plan-hash H1` follows the job to its result and closes the
    /// record, submitting and pushing nothing. `apply --plan-hash H2` then
    /// proceeds. What the followed job installed is not called this
    /// profile's render, because the profile has changed since.
    @Test func aPendingJobIsFollowedUnderItsOwnHashAfterTheProfileChanges() async throws {
        let harness = try makeHarness("env-profile-changed-while-pending")
        await scriptHealthySite(harness)
        await installEnvironmentFile(harness, nil)
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        let submits = "submit-bootstrap-job.sh --bootstrap-script"

        // Plan H1, apply it: the job waits in the queue.
        await scriptDryRun(harness, outcome: "installed", installed: "absent")
        let earlier = try #require(
            await harness.runner.run(invocation(harness, .bootstrapPlan)).envelope.planHash)
        let earlierRender = ClusterEnvironmentRenderer.envFileDigest(slurmProfile())
        await harness.shell.on(
            "submit-bootstrap-job.sh", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4245",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0, lines: ["STEERLAB_BOOTSTRAP_STATUS=pending job=4245"])
        let waiting = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: earlier))
        #expect(waiting.envelope.state == ClusterLifecycleState.pending.rawValue)
        #expect(
            harness.operationStore.pendingBootstrapJob(forSite: "test-cluster")?.planHash
                == earlier)

        // One field of the profile changes, and a new plan is made: H2.
        var edited = slurmProfile()
        edited.constraints.storageRoots["hfCache"] = "/work/examplelab/hf"
        _ = try harness.repository.upsert(profile: edited)
        await scriptDryRun(
            harness, outcome: "installed", installed: "absent", needle: "--dry-run")
        let current = try #require(
            await harness.runner.run(invocation(harness, .bootstrapPlan)).envelope.planHash)
        #expect(current != earlier)

        // H2 is refused while the job is pending, and the repair names H1.
        let callsBefore = await harness.shell.joinedCalls().count
        let refused = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: current))
        #expect(refused.envelope.error?.code == "bootstrapJobForAnotherPlan")
        let repair = try #require(refused.envelope.error?.repairAction)
        #expect(
            repair.contains(
                "`steerlab-cli cluster bootstrap apply --site test-cluster --plan-hash "
                    + "\(earlier)` resumes job 4245"))
        #expect(repair.contains("accepted even if the profile has changed"))
        #expect(await harness.shell.joinedCalls().count == callsBefore, "nothing ran")

        // The printed repair, as written: the job is followed and the record
        // is closed. Nothing is submitted and nothing is pushed.
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4245 exit=0",
                #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                    + #""envFileOutcome":"installed","envFileRenderSha256":"\#(earlierRender)"}"#,
            ])
        let submitsBefore = await harness.shell.callCount(containing: submits)
        let pushesBefore = await harness.shell.callCount(
            containing: "STEERLAB_RENDERED_ENV_EOF")
        let followed = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: earlier))
        #expect(followed.envelope.error == nil, "\(followed.envelope.message)")
        #expect(followed.exitCode == 0)
        #expect(followed.envelope.schedulerJobID == "4245")
        #expect(await harness.shell.callCount(containing: submits) == submitsBefore)
        #expect(
            await harness.shell.callCount(containing: "STEERLAB_RENDERED_ENV_EOF")
                == pushesBefore)
        #expect(harness.operationStore.pendingBootstrapJob(forSite: "test-cluster") == nil)
        #expect(
            followed.envelope.message.contains(
                "job 4245 was submitted for the reviewed plan \(earlier.prefix(12))"))
        #expect(followed.envelope.environmentFile?.state == .unknown)
        #expect(followed.envelope.environmentFile?.disposition == .installed)
        #expect(
            followed.envelope.message.contains(
                "the run installed a render that is not this profile's current one"))
        #expect(!followed.envelope.message.contains("installed from the profile's render"))

        // With the record closed, the current plan applies.
        await harness.shell.on(
            "submit-bootstrap-job.sh", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4246",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4246 exit=0",
                #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                    + #""envFileOutcome":"installed"}"#,
            ])
        let applied = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: current))
        #expect(applied.exitCode == 0, "\(applied.envelope.message)")
        #expect(applied.envelope.schedulerJobID == "4246")
        #expect(await harness.shell.callCount(containing: submits) == submitsBefore + 1)
        #expect(!applied.envelope.message.contains("was submitted for the reviewed plan"))
        #expect(harness.operationStore.pendingBootstrapJob(forSite: "test-cluster") == nil)
    }

    /// **AF12.** A file that is installed and does not source is not "no
    /// bootstrapped environment — apply the reviewed plan": an apply keeps
    /// it. `bootstrap status` and `plan` say that a file is there and does
    /// not source, that an apply keeps it, and what to do.
    @Test func aFileThatIsInstalledAndDoesNotSourceIsNotCalledAbsent() async throws {
        let harness = try makeHarness(
            "env-does-not-source", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        await installEnvironmentFile(harness, Self.handKeptEnvironment)
        await harness.shell.on("STEERLAB_PREFIX", exit: 1)   // the source test fails

        let status = await harness.runner.run(invocation(harness, .bootstrapStatus))
        #expect(status.envelope.state == ClusterLifecycleState.planned.rawValue)
        #expect(
            status.envelope.message.hasPrefix(
                "bootstrap environment: invalid (an environment file is installed at "
                    + "~/steerlab-cluster.env and does not source cleanly); environment "
                    + "file: warn (differs"))
        #expect(!status.envelope.message.contains("absent"))
        let next = try #require(status.envelope.nextAction?.detail)
        #expect(next.contains("an apply keeps the file as it is"))
        #expect(next.contains("correct it on the site"))
        #expect(
            next.contains(
                "`steerlab-cli cluster bootstrap plan --site test-cluster --replace-env-file`"))

        let plan = await harness.runner.run(invocation(harness, .plan))
        let text = ClusterCLIRenderer.humanText(plan.envelope) + (try plan.envelope.jsonText())
        #expect(text.contains("is installed at ~/steerlab-cluster.env and does not source"))
        #expect(text.contains("an apply keeps the file as it is"))
        #expect(text.contains("--replace-env-file"))
        #expect(!text.contains("the site has no bootstrapped environment"))
        #expect(!text.contains("apply the reviewed plan"))

        // With NO file there, the old words are still the true ones.
        let empty = try makeHarness(
            "env-none", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(empty)
        await installEnvironmentFile(empty, nil)
        await empty.shell.on("STEERLAB_PREFIX", exit: 1)
        let none = await empty.runner.run(invocation(empty, .plan))
        #expect(
            ClusterCLIRenderer.humanText(none.envelope)
                .contains("the site has no bootstrapped environment"))
    }

    /// **A5.** Drift is reported by every read-only verb, as a WARNING: the
    /// layer says so, the advisory names the variables, the state does not
    /// move, and `plan` no longer calls `bootstrapApply` satisfied without
    /// saying the file differs.
    @Test func everyReadOnlyVerbReportsDriftAsAWarningThatBlocksNothing() async throws {
        func site(_ name: String, file: String?) async throws -> Harness {
            let harness = try makeHarness(
                name, storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
            await scriptHealthySite(harness)
            try seedControllerJob(harness)
            _ = try harness.repository.noteConnection(
                siteID: "test-cluster", endpoint: "http://127.0.0.1:8712",
                serverBuild: "steerlab-server 0.1.0")
            await installEnvironmentFile(harness, file)
            return harness
        }
        let drifted = try await site("env-drift", file: Self.handKeptEnvironment)
        let inStep = try await site(
            "env-in-step", file: ClusterEnvironmentRenderer.renderEnvFile(slurmProfile()))

        for verb in [ClusterCLIVerb.status, .plan, .ensure, .diagnose] {
            let outcome = await drifted.runner.run(
                invocation(drifted, verb, permissions: .allMutations))
            let same = await inStep.runner.run(
                invocation(inStep, verb, permissions: .allMutations))
            // Not a failure and not blocking: the same state, the same exit.
            #expect(outcome.exitCode == same.exitCode, "\(verb.displayName)")
            #expect(outcome.envelope.state == same.envelope.state, "\(verb.displayName)")
            #expect(outcome.exitCode == 0, "\(verb.displayName)")

            let layer = try #require(
                outcome.envelope.layers?.first { $0.layer == "environmentFile" })
            #expect(
                layer.state.hasPrefix("warn (differs from the profile's render: "),
                "\(verb.displayName): \(layer.state)")
            let advisory = try #require(
                outcome.envelope.advisories?.first { $0.hasPrefix("environmentFileDrift: ") },
                "\(verb.displayName)")
            #expect(advisory.contains("STEERLAB_MAX_LOADED_MODELS"))
            #expect(advisory.contains("STEERLAB_ROOT"))
            #expect(outcome.envelope.environmentFile?.state == .differs)
            #expect(outcome.envelope.environmentFile?.disposition == nil)
            let text = ClusterCLIRenderer.humanText(outcome.envelope)
            #expect(text.contains("    environmentFile: warn (differs"))
            #expect(text.contains("differs from the profile's render:"))
            #expect(text.contains("STEERLAB_MAX_LOADED_MODELS=2"))
            #expect(!(try outcome.envelope.jsonText() + text).contains(Self.handKeptSecret))

            // In step: as today — the layer says `identical`, nothing is advised.
            #expect(
                same.envelope.layers?.first { $0.layer == "environmentFile" }?.state
                    == "identical")
            #expect(
                same.envelope.advisories?.contains { $0.contains("environmentFile") } != true)
            #expect(same.envelope.environmentFile?.state == .identical)

            // The plan: satisfied either way, and never again in silence.
            let step = try #require(
                outcome.envelope.plan?.first { $0.step == "bootstrapApply" })
            #expect(step.satisfied, "drift blocks nothing")
            #expect(step.reason.contains("DIFFERS from the profile's render"))
            #expect(step.reason.contains("not blocking"))
            #expect(
                same.envelope.plan?.first { $0.step == "bootstrapApply" }?.reason
                    == "the site's environment file sources cleanly")
        }
        // `ensure` reported it and did nothing about it: nothing was planned,
        // pushed, or bootstrapped on a site that is ready.
        #expect(await drifted.shell.joinedCalls().filter { $0.contains("bootstrap.sh") }.isEmpty)

        // `bootstrap status` says both things: the environment is valid, and
        // its file is not the profile's.
        let status = await drifted.runner.run(invocation(drifted, .bootstrapStatus))
        #expect(status.exitCode == 0)
        #expect(status.envelope.state == ClusterLifecycleState.ready.rawValue)
        #expect(status.envelope.message.hasPrefix("bootstrap environment: valid; environment file: warn"))
        #expect(
            status.envelope.layers?.map(\.layer) == ["bootstrap", "environmentFile"])
        #expect(status.envelope.advisories?.first?.hasPrefix("environmentFileDrift: ") == true)
        let same = await inStep.runner.run(invocation(inStep, .bootstrapStatus))
        #expect(same.envelope.message == "bootstrap environment: valid; environment file: identical")
        #expect(same.envelope.advisories == nil)
    }

    /// **A5.** With no authenticated session the layer says it could not be
    /// checked — the same words the other remote layers use — and no advisory
    /// is invented from a file nobody read.
    @Test func withoutASessionTheEnvironmentFileLayerSaysItCouldNotBeChecked() async throws {
        let harness = try makeHarness("env-cold")
        let status = await harness.runner.run(invocation(harness, .status))
        #expect(
            status.envelope.layers?.first { $0.layer == "environmentFile" }?.state
                == "unknown (no SSH ControlMaster — authenticate first)")
        #expect(status.envelope.advisories?.contains { $0.contains("environmentFile") } != true)
        #expect(status.envelope.environmentFile?.state == .unknown)

        // A session, but a read that fails: unknown again, and the plan says
        // the comparison was not made rather than calling the rung satisfied
        // as if it had been.
        let unread = try makeHarness("env-unread")
        await scriptHealthySite(unread)
        let planned = await unread.runner.run(invocation(unread, .plan))
        let layer = try #require(
            planned.envelope.layers?.first { $0.layer == "environmentFile" })
        #expect(layer.state.hasPrefix("unknown (the site did not answer the read"))
        let step = try #require(planned.envelope.plan?.first { $0.step == "bootstrapApply" })
        #expect(step.satisfied)
        #expect(
            step.reason.hasPrefix(
                "the site's environment file sources cleanly; whether it matches the "
                    + "profile's render could not be checked"))
    }

    /// `diagnose --redact` is pasted into issues. The environment-file block
    /// carries the site's own values, so under redaction every value is one
    /// placeholder, and the block stays diagnosable: names, fields, digests,
    /// and counts survive.
    @Test func diagnoseRedactsTheEnvironmentFileBlock() async throws {
        let harness = try makeHarness(
            "env-redact", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        await installEnvironmentFile(harness, Self.handKeptEnvironment)
        let plain = await harness.runner.run(invocation(harness, .diagnose))
        let redacted = await harness.runner.run(invocation(harness, .diagnose, redact: true))
        let text = try redacted.envelope.jsonText()
        #expect(!text.contains("someone"))
        #expect(!text.contains("old-ws"))
        let file = try #require(redacted.envelope.environmentFile)
        let shown = try #require(plain.envelope.environmentFile)
        #expect(file.changed.first?.name == "STEERLAB_ROOT")
        #expect(file.changed.first?.siteValue == "<redacted>")
        #expect(file.changed.first?.profileValue == "<redacted>")
        #expect(file.changed.first?.profileField == shown.changed.first?.profileField)
        // Every value is the one placeholder, masked or not, on every list.
        #expect(!file.onlyOnSite.isEmpty && !file.onlyInProfile.isEmpty)
        #expect(file.onlyOnSite.allSatisfy { $0.value == "<redacted>" })
        #expect(file.onlyInProfile.allSatisfy { $0.value == "<redacted>" })
        #expect(!text.contains("STEERLAB_MAX_LOADED_MODELS=2"))
        #expect(!text.contains(ClusterEnvironmentFileReport.maskedValue))
        // What makes the report diagnosable is as it was.
        #expect(file.onlyOnSite.map(\.name) == shown.onlyOnSite.map(\.name))
        #expect(file.onlyOnSite.map(\.masked) == shown.onlyOnSite.map(\.masked))
        #expect(file.onlyOnSite.map(\.profileField) == shown.onlyOnSite.map(\.profileField))
        #expect(file.onlyInProfile.map(\.name) == shown.onlyInProfile.map(\.name))
        #expect(file.state == shown.state)
        #expect(file.uncomparedLineCount == shown.uncomparedLineCount)
        #expect(file.installedSHA256 == Self.digest(Self.handKeptEnvironment))
        #expect(file.renderSHA256 == shown.renderSHA256)
        #expect(!text.contains(Self.handKeptSecret))
        // Without --redact the values are shown.
        #expect(shown.changed.first?.siteValue == #""/scratch/someone/old-ws""#)
    }

    /// A link's target is a path on the site. A redacted report replaces it
    /// whole, in the block and in every sentence that quotes it.
    @Test func diagnoseRedactsWhereALinkedEnvironmentFilePoints() async throws {
        let harness = try makeHarness(
            "env-redact-link", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        await installEnvironmentFile(
            harness, Self.handKeptEnvironment,
            linkTarget: "/home/someone/shared/steerlab-cluster.env")
        let plain = await harness.runner.run(invocation(harness, .diagnose))
        #expect(
            plain.envelope.environmentFile?.linkTarget
                == "/home/someone/shared/steerlab-cluster.env")
        #expect((try plain.envelope.jsonText()).contains("a symbolic link to /home/someone/"))
        let redacted = await harness.runner.run(invocation(harness, .diagnose, redact: true))
        #expect(
            redacted.envelope.environmentFile?.linkTarget == "<environmentFile.linkTarget>")
        let text = try redacted.envelope.jsonText()
        #expect(!text.contains("someone"))
        #expect(text.contains("a symbolic link to <environmentFile.linkTarget>"))
    }

    /// **Final review 2.** A value that differs from the profile is not one
    /// of the profile's declared paths, so the rule about paths cannot be
    /// relied on to find an account name in it. With values, a link target,
    /// and a bootstrap prefix that are under none of the four general roots
    /// (and one value that is, with the account second), a redacted report
    /// names the account nowhere: not in the block, and not in the
    /// validation's own sentences, which quote the prefix.
    @Test func aRedactedDiagnoseNamesNoAccountThroughTheEnvironmentFileOrThePrefix()
        async throws
    {
        let harness = try makeHarness(
            "env-redact-outside-roots", storedToken: Self.secretToken,
            tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        let prefix = "/project/lab/someone/envs/steerlab"
        await harness.shell.on("STEERLAB_PREFIX", exit: 0, lines: [prefix])
        await installEnvironmentFile(
            harness,
            """
            export STEERLAB_SERVER_PROFILE=cluster
            export STEERLAB_ROOT="/lustre/lab/someone/ws-old"
            export HF_HOME=/project/lab/someone/hf-cache
            export EXAMPLE_CACHE="/work/lab/someone/hf"
            export EXAMPLE_QUOTA="lfs quota -u someone /lustre"

            """,
            linkTarget: "/gpfs/group/someone/dotfiles/steerlab.env")
        // Output that is not a report: the validation's own finding quotes
        // the command it ran, and so the prefix.
        await harness.shell.on(
            "profile validate", exit: 0, lines: ["Welcome to the example cluster"])

        let plain = await harness.runner.run(invocation(harness, .diagnose))
        let shown = try plain.envelope.jsonText()
        #expect(shown.contains("\(prefix)/bin/steerlab-server profile validate"))
        #expect(shown.contains("lfs quota -u someone /lustre"))
        #expect(plain.envelope.advisoryDetails?.contains {
            $0.code == "profileValidateUnreadable"
        } == true)

        let redacted = await harness.runner.run(invocation(harness, .diagnose, redact: true))
        let text = try redacted.envelope.jsonText()
        #expect(!text.contains("someone"), "the account name is in the redacted report")
        #expect(!ClusterCLIRenderer.humanText(redacted.envelope).contains("someone"))
        #expect(text.contains("<bootstrap prefix>/bin/steerlab-server profile validate"))
        let file = try #require(redacted.envelope.environmentFile)
        #expect(file.state == .differs)
        #expect(file.linkTarget == "<environmentFile.linkTarget>")
        let names = file.onlyOnSite.map(\.name) + file.changed.map(\.name)
        for name in ["STEERLAB_ROOT", "HF_HOME", "EXAMPLE_CACHE", "EXAMPLE_QUOTA"] {
            #expect(names.contains(name), "\(name) is still named")
        }
        #expect(file.onlyOnSite.allSatisfy { $0.value == "<redacted>" })
        #expect(file.changed.allSatisfy {
            $0.siteValue == "<redacted>" && $0.profileValue == "<redacted>"
        })
        // The finding is still a finding, with its code.
        #expect(redacted.envelope.advisoryDetails?.map(\.code).contains(
            "profileValidateUnreadable") == true)
        #expect(redacted.envelope.advisoryDetails?.map(\.code).contains(
            "environmentFileDrift") == true)
    }

    /// An environment-file advisory is a sentence in `advisories` and the same
    /// finding as fields in `advisoryDetails`, the form the validation's
    /// findings have: on every verb that raises one, and once.
    @Test func anEnvironmentFileAdvisoryIsCarriedAsFieldsToo() async throws {
        func details(_ envelope: ClusterCLIEnvelope) -> [ClusterCLIEnvelope.Advisory] {
            (envelope.advisoryDetails ?? []).filter { $0.layer == "environmentFile" }
        }
        func sentences(_ envelope: ClusterCLIEnvelope) -> [String] {
            (envelope.advisories ?? []).filter { $0.hasPrefix("environmentFile") }
        }
        /// One finding, once, and the sentence is made of the fields.
        func expectOne(_ envelope: ClusterCLIEnvelope, code: String, _ verb: String) throws {
            let found = details(envelope)
            #expect(found.count == 1, "\(verb)")
            let detail = try #require(found.first, "\(verb)")
            #expect(detail.code == code, "\(verb)")
            #expect(detail.severity == "warning", "\(verb)")
            #expect(detail.message.contains("STEERLAB_MAX_LOADED_MODELS"), "\(verb)")
            let repair = try #require(detail.repairAction, "\(verb)")
            #expect(repair.contains("--site test-cluster --replace-env-file"), "\(verb)")
            #expect(detail.path == envelope.environmentFile?.path, "\(verb)")
            #expect(
                sentences(envelope) == ["\(code): \(detail.message). \(repair)"], "\(verb)")
            // Names, never a value of the installed file.
            #expect(!(detail.message + repair).contains(Self.handKeptSecret), "\(verb)")
            #expect(!(detail.message + repair).contains("STEERLAB_MAX_LOADED_MODELS="), "\(verb)")
        }

        // A plan that keeps the file, and the apply of it.
        let harness = try makeHarness("env-advisory-fields")
        await scriptHealthySite(harness)
        await installEnvironmentFile(harness, Self.handKeptEnvironment)
        await scriptDryRun(
            harness, outcome: "kept", installed: Self.digest(Self.handKeptEnvironment))
        await harness.shell.on("STEERLAB_RENDERED_ENV_EOF", exit: 0)
        let planned = await harness.runner.run(invocation(harness, .bootstrapPlan))
        try expectOne(planned.envelope, code: "environmentFileDrift", "bootstrap plan")
        let planHash = try #require(planned.envelope.planHash)
        await harness.shell.on(
            "submit-bootstrap-job.sh", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_JOB_ID=4242",
                "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/me/ws/b.status",
            ])
        await harness.shell.on(
            "--status", exit: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                #"{"ok":true,"steps":{"condaDetect":"ok","envFile":"skipped"},"#
                    + #""envFile":"/e","prefix":"/p","envFileOutcome":"kept"}"#,
            ])
        let applied = await harness.runner.run(
            invocation(harness, .bootstrapApply, planHash: planHash))
        #expect(applied.exitCode == 0)
        try expectOne(applied.envelope, code: "environmentFileKept", "bootstrap apply")

        // The verbs that only read.
        func site(_ name: String, file: String) async throws -> Harness {
            let harness = try makeHarness(
                name, storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
            await scriptHealthySite(harness)
            try seedControllerJob(harness)
            _ = try harness.repository.noteConnection(
                siteID: "test-cluster", endpoint: "http://127.0.0.1:8712",
                serverBuild: "steerlab-server 0.1.0")
            await installEnvironmentFile(harness, file)
            return harness
        }
        let drifted = try await site("env-advisory-drift", file: Self.handKeptEnvironment)
        let inStep = try await site(
            "env-advisory-in-step",
            file: ClusterEnvironmentRenderer.renderEnvFile(slurmProfile()))
        for verb in [ClusterCLIVerb.status, .plan, .ensure, .diagnose, .bootstrapStatus] {
            let outcome = await drifted.runner.run(
                invocation(drifted, verb, permissions: .allMutations))
            try expectOne(outcome.envelope, code: "environmentFileDrift", verb.displayName)
            // The document a caller parses carries the fields under their own key.
            let object = try #require(
                try JSONSerialization.jsonObject(
                    with: Data(try outcome.envelope.jsonText().utf8)) as? [String: Any])
            let listed = try #require(object["advisoryDetails"] as? [[String: Any]])
            #expect(
                listed.contains {
                    $0["layer"] as? String == "environmentFile"
                        && $0["code"] as? String == "environmentFileDrift"
                }, "\(verb.displayName)")
            // A file that is the render raises nothing, in either form.
            let same = await inStep.runner.run(
                invocation(inStep, verb, permissions: .allMutations))
            #expect(details(same.envelope).isEmpty, "\(verb.displayName)")
            #expect(sentences(same.envelope).isEmpty, "\(verb.displayName)")
        }
    }

    // MARK: controller

    /// A queue can be late in showing a job it has just taken. `cluster
    /// controller start` read a job it had recorded seconds before, and
    /// that the queue did not show yet, as one that had ended, and submitted
    /// a second controller. For a minute after the records first name a
    /// job, a queue that does not show it is not taken at its word: the
    /// start submits nothing, and `cluster controller status` does not
    /// answer that the job failed. After that minute both answer as before.
    @Test func aJobRecordedSecondsAgoThatTheQueueDoesNotShowYetIsNotReadAsEnded()
        async throws
    {
        let clock = MovableCLIClock()
        let harness = try makeHarness("controller-new-job", clock: clock)
        await scriptHealthySite(harness)
        await harness.shell.on("serverd.host", exit: 1)
        // The queue never shows the job.
        await harness.shell.on("squeue", exit: 0, lines: [])
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        await harness.shell.on("scancel", exit: 0, lines: [])
        let first = await harness.runner.run(
            invocation(harness, .controllerStart, permissions: .allMutations))
        #expect(first.exitCode == 12)
        #expect(first.envelope.schedulerJobID == "5151")

        clock.advance(by: 5)
        let reason = "the queue does not show controller job 5151, which these records "
            + "first named 5 second(s) ago, and a queue can be late in showing a new job"
        let second = await harness.runner.run(
            invocation(harness, .controllerStart, permissions: .allMutations))
        #expect(second.exitCode == 13)
        #expect(second.envelope.state == ClusterLifecycleState.degraded.rawValue)
        #expect(
            second.envelope.message
                == "the existing controller's state could not be read (\(reason)) — an "
                + "unproven death never licenses a resubmit")
        #expect(second.envelope.retryAfterSeconds == 15)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
        let status = await harness.runner.run(invocation(harness, .controllerStatus))
        #expect(status.exitCode == 13)
        #expect(status.envelope.layers?.first?.state == "unknown (\(reason))")
        #expect(status.envelope.retryAfterSeconds == 15)

        // A minute after the job was recorded, a queue that does not show
        // it is believed: the job is read as before, and the verb that
        // submits because it was typed submits.
        clock.advance(by: 55)
        let later = await harness.runner.run(invocation(harness, .controllerStatus))
        #expect(later.exitCode == 70)
        #expect(
            later.envelope.layers?.first?.state
                == "ended before serving (5151 not in the queue)")
        let third = await harness.runner.run(
            invocation(harness, .controllerStart, permissions: .allMutations))
        #expect(third.exitCode == 12)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 2)

        // A job that was stopped from this Mac is not waited for: the queue
        // showed it before the stop, and the next start submits at once.
        let stopping = try makeHarness("controller-new-job-stopped", clock: clock)
        await scriptHealthySite(stopping)
        await stopping.shell.on("serverd.host", exit: 1)
        await stopping.shell.on("squeue") { earlier in
            let stopped = earlier.contains { $0.contains("scancel") }
            let submitted = earlier.contains { $0.contains("&& sbatch ") }
            return ClusterShellResult(
                exitCode: 0, lines: submitted && !stopped ? ["RUNNING|None"] : [])
        }
        await stopping.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        await stopping.shell.on("scancel", exit: 0, lines: [])
        _ = await stopping.runner.run(
            invocation(stopping, .controllerStart, permissions: .allMutations))
        clock.advance(by: 5)
        let stopped = await stopping.runner.run(invocation(stopping, .controllerStop))
        #expect(stopped.envelope.message == "cancelled controller job 5151")
        clock.advance(by: 5)
        let restarted = await stopping.runner.run(
            invocation(stopping, .controllerStart, permissions: .allMutations))
        #expect(restarted.exitCode == 12)
        #expect(await stopping.shell.callCount(containing: "&& sbatch ") == 2)
    }

    @Test func controllerStartNeverSubmitsASecondJob() async throws {
        let harness = try makeHarness("controller-double")
        await scriptHealthySite(harness, controllerState: "PENDING|Resources")
        try seedControllerJob(harness)

        let outcome = await harness.runner.run(invocation(harness, .controllerStart))
        #expect(outcome.exitCode == 12)
        #expect(outcome.envelope.schedulerJobID == "4242")
        #expect(outcome.envelope.retryAfterSeconds == 30)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
    }

    /// The repair for the site that needs it MOST — one whose controller is
    /// already running — so it must run BEFORE the "never submit a second job"
    /// reconcile, or the fix would be a no-op exactly where it matters
    /// (open-issues §1 field report, 2026-08-20).
    @Test func controllerStartRenderOnlyRefreshesTheScriptAndSubmitsNothing() async throws {
        let harness = try makeHarness("controller-render-only")
        await scriptHealthySite(harness, controllerState: "RUNNING|None")
        try seedControllerJob(harness)
        let digest = String(repeating: "d", count: 64)
        await harness.shell.on(
            "> ~/.steerlab/controller-job.sbatch", exit: 0,
            lines: ["template=controller-job.sbatch.template sha256=\(digest)"])

        let outcome = await harness.runner.run(
            invocation(harness, .controllerStart, renderOnly: true))
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.changed)
        #expect(outcome.envelope.message.contains("re-rendered"))
        #expect(outcome.envelope.message.contains("Nothing was submitted"))
        #expect(outcome.envelope.message.contains(digest))
        // The running controller is untouched, and the operator is told the
        // one thing re-rendering does NOT fix.
        #expect(outcome.envelope.nextAction?.detail?.contains("cannot chain") == true)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
    }

    @Test func aQueuedControllerIsPendingNotFailed() async throws {
        let harness = try makeHarness("controller-pending")
        await scriptHealthySite(harness, controllerState: "PENDING|Resources")
        try seedControllerJob(harness)
        let outcome = await harness.runner.run(invocation(harness, .controllerStatus))
        #expect(outcome.envelope.state == ClusterLifecycleState.pending.rawValue)
        #expect(outcome.exitCode == 12)
        #expect(outcome.envelope.retryAfterSeconds == 30)
        // An unreadable scheduler is DEGRADED — retryable, and never a licence
        // to resubmit.
        await harness.shell.on("squeue", exit: 255, lines: ["ssh: timed out"])
        let degraded = await harness.runner.run(invocation(harness, .controllerStatus))
        #expect(degraded.exitCode == 13)
    }

    @Test func controllerAdoptRefusesEveryUnverifiableJob() async throws {
        // The scheduler answered that the job is gone.
        let absent = try makeHarness("adopt-absent")
        await scriptHealthySite(absent)
        await absent.shell.on("squeue", exit: 0, lines: [])
        let gone = await absent.runner.run(
            invocation(absent, .controllerAdopt, jobID: "9999"))
        #expect(gone.envelope.error?.code == "controllerAdoptionUnverified")
        #expect(gone.exitCode == 70)
        // The job is what was refused: the repair is about the job.
        #expect(
            gone.envelope.error?.repairAction
                == "confirm the job id with `squeue` on the cluster, or start a fresh "
                + "controller with `cluster controller start --site <id>`")
        // Nothing was recorded — a poisoned id would break every later
        // reconciliation.
        #expect(absent.operationStore.lastControllerJobID(forSite: "test-cluster") == nil)

        // The scheduler could not be read at all.
        let unknown = try makeHarness("adopt-unknown")
        await scriptHealthySite(unknown)
        await unknown.shell.on("squeue", exit: 255, lines: ["ssh: timed out"])
        let unreadable = await unknown.runner.run(
            invocation(unknown, .controllerAdopt, jobID: "4242"))
        #expect(unreadable.envelope.error?.code == "controllerAdoptionUnverified")
        #expect(unknown.operationStore.lastControllerJobID(forSite: "test-cluster") == nil)

        // Running, but it never published where it runs.
        let hostless = try makeHarness("adopt-hostless")
        await scriptHealthySite(hostless)
        await hostless.shell.on("serverd.host", exit: 1)
        let noHost = await hostless.runner.run(
            invocation(hostless, .controllerAdopt, jobID: "4242"))
        #expect(noHost.envelope.error?.code == "controllerAdoptionUnverified")
        #expect(noHost.envelope.error?.reason.contains("serverd.host") == true)

        // A dead job's leftover host file is not proof of life.
        let dead = try makeHarness("adopt-dead")
        await scriptHealthySite(dead, controllerState: "TIMEOUT|TimeLimit")
        let failed = await dead.runner.run(
            invocation(dead, .controllerAdopt, jobID: "4242"))
        #expect(failed.envelope.error?.code == "controllerAdoptionUnverified")
    }

    /// A forward is up, and what answers through it is not this site's
    /// server. Adopting would attach this site to it, so the adoption is
    /// refused and nothing is recorded. The verb kept a sorting of its own
    /// that never made this answer, so the refusal was never reached and the
    /// job was recorded. It now reads the layer by the one sorting.
    @Test func controllerAdoptRefusesWhereSomethingElseAnswersAtTheEndpoint() async throws {
        func adopt(
            _ name: String, _ answer: ClusterEndpointProbeResult
        ) async throws -> (outcome: ClusterCLIOutcome, recorded: String?) {
            let harness = try makeHarness(
                name, storedToken: Self.secretToken, tunnel: .up(localPort: 8712),
                probe: FakeCLIProbe(always: answer))
            await scriptHealthySite(harness)
            let outcome = await harness.runner.run(
                invocation(harness, .controllerAdopt, jobID: "4242"))
            return (outcome, harness.operationStore.lastControllerJobID(forSite: "test-cluster"))
        }
        func sorted(_ error: any Error) -> ClusterEndpointProbeResult {
            HTTPClusterEndpointProbe.result(forFailure: error, token: Self.secretToken)
        }

        let other = try await adopt(
            "adopt-something-else",
            sorted(ClusterClient.ClientError.badResponse(404, #"{"detail":"Not Found"}"#)))
        #expect(other.outcome.exitCode == 70)
        #expect(other.outcome.envelope.error?.code == "controllerAdoptionUnverified")
        #expect(
            other.outcome.envelope.error?.reason
                == "controller job 4242 could not be verified as this site's live "
                + "controller (what answers at the endpoint is not this site's server in "
                + "working order (HTTP 404: Not Found)) — it was NOT recorded")
        // The queue shows the job running and the site has its host record,
        // so the repair is where to look: the forward, and then the job id.
        // It used to say only to confirm the job id, or to start another
        // controller.
        let lookAtTheForward = "The queue shows the job running and the site has its "
            + "host record. What was refused is what answers through this Mac's "
            + "forward: `steerlab-cli cluster status --site test-cluster` shows the "
            + "`tunnel` and `serverHTTP` layers. Find what answers on the forward's "
            + "port, and adopt the job again once this site's server answers there, or "
            + "once the forward is closed. If the job id may not be this site's "
            + "controller's, confirm it with `squeue` on the cluster first"
        #expect(other.outcome.envelope.error?.repairAction == lookAtTheForward)
        #expect(other.recorded == nil)
        // The repair's command names the site's id, also where the site was
        // named by its display name, which holds a space.
        let named = try makeHarness(
            "adopt-by-name", storedToken: Self.secretToken, tunnel: .up(localPort: 8712),
            probe: FakeCLIProbe(
                always: sorted(
                    ClusterClient.ClientError.badResponse(404, #"{"detail":"Not Found"}"#))))
        await scriptHealthySite(named)
        var byName = invocation(named, .controllerAdopt, jobID: "4242")
        byName.siteReference = "Test Cluster"
        let asNamed = await named.runner.run(byName)
        #expect(asNamed.envelope.error?.code == "controllerAdoptionUnverified")
        #expect(asNamed.envelope.error?.repairAction == lookAtTheForward)
        // The engine's own 503 names a setting that is not configured. That
        // is this site's server, and it is not in working order: the words
        // used to call it "a different identity".
        let unconfigured = try await adopt(
            "adopt-unconfigured",
            sorted(
                ClusterClient.ClientError.badResponse(
                    503, #"{"detail": "STEERLAB_MODEL_ROOT is not configured"}"#)))
        #expect(unconfigured.outcome.exitCode == 70)
        #expect(
            unconfigured.outcome.envelope.error?.reason
                == "controller job 4242 could not be verified as this site's live "
                + "controller (what answers at the endpoint is not this site's server in "
                + "working order (HTTP 503: STEERLAB_MODEL_ROOT is not configured)) — it "
                + "was NOT recorded")
        #expect(unconfigured.outcome.envelope.error?.repairAction == lookAtTheForward)
        #expect(unconfigured.recorded == nil)
        // A 2xx that is not the engine's description is the same answer.
        let page = try await adopt(
            "adopt-a-page",
            HTTPClusterEndpointProbe.result(
                forDescription: try JSONDecoder().decode(
                    ClusterCapabilities.self, from: Data(#"{"status": "ok"}"#.utf8))))
        #expect(page.outcome.envelope.error?.code == "controllerAdoptionUnverified")
        #expect(page.recorded == nil)

        // What is not that answer is adopted as it was: a refusal is a
        // server that answered, and a server that does not answer yet says
        // nothing of whose the port is. The layer says which it was.
        let adopted: [(String, ClusterEndpointProbeResult, String)] = [
            (
                "adopt-forbidden",
                sorted(
                    ClusterClient.ClientError.badResponse(
                        403, #"{"detail": "non-loopback Host header refused"}"#)),
                "authFailed"
            ),
            ("adopt-unauthorized", sorted(ClusterClient.ClientError.badResponse(401, "")),
                "authFailed"),
            ("adopt-gateway", sorted(ClusterClient.ClientError.badResponse(502, "Bad Gateway")),
                "unreachable"),
            ("adopt-silent", ClusterEndpointProbeResult(reachable: false), "unreachable"),
        ]
        for (name, answer, layer) in adopted {
            let result = try await adopt(name, answer)
            #expect(result.outcome.exitCode == 0, "\(name)")
            #expect(result.recorded == "4242", "\(name)")
            #expect(
                result.outcome.envelope.layers?.first { $0.layer == "serverHTTP" }?.state
                    == layer,
                "\(name)")
        }
    }

    @Test func controllerAdoptRecordsAVerifiedJobSoLaterCallsReconcileIt() async throws {
        let harness = try makeHarness(
            "adopt-ok", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        // Nothing is recorded yet: this is exactly the site whose controller
        // predates the operation store.
        #expect(harness.operationStore.lastControllerJobID(forSite: "test-cluster") == nil)

        let outcome = await harness.runner.run(
            invocation(harness, .controllerAdopt, jobID: "4242"))
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.changed)
        #expect(outcome.envelope.schedulerJobID == "4242")
        #expect(outcome.envelope.schedulerState == "RUNNING")
        #expect(harness.operationStore.lastControllerJobID(forSite: "test-cluster") == "4242")

        // And the reconciliation now works: status sees a running controller
        // rather than an unattributable host file.
        let status = await harness.runner.run(invocation(harness, .controllerStatus))
        #expect(status.exitCode == 0)
        #expect(status.envelope.schedulerJobID == "4242")
        // The adoption document names every layer it checked, and leaks nothing.
        let layers = try #require(outcome.envelope.layers).map(\.layer)
        #expect(layers.contains("controller"))
        #expect(layers.contains("daemonHost"))
        #expect(layers.contains("serverHTTP"))
        #expect(!(try outcome.envelope.jsonText()).contains(Self.secretToken))
    }

    @Test func controllerLogsTailsWithoutAJobIdRefusingHelpfully() async throws {
        let harness = try makeHarness("logs")
        await scriptHealthySite(harness)
        let none = await harness.runner.run(invocation(harness, .controllerLogs))
        #expect(none.envelope.nextAction?.verb == "cluster controller adopt")

        try seedControllerJob(harness)
        await harness.shell.on(
            controllerLogNeedle, exit: 0,
            lines: controllerLogAnswer(["line one", "line two"]))
        await harness.shell.on(
            controllerErrorFileNeedle, exit: 0, lines: controllerLogAnswer([]))
        let recorder = LineRecorder()
        let tailed = await harness.runner.run(invocation(harness, .controllerLogs)) {
            recorder.record($0)
        }
        #expect(tailed.exitCode == 0)
        #expect(recorder.endpoints == ["line one", "line two"])
        #expect(tailed.envelope.logPath?.contains("steerlab-serverd.4242.out") == true)

        // --follow goes through the streamer, so lines arrive as they land
        // rather than after the process ends.
        let followed = await harness.runner.run(
            invocation(harness, .controllerLogs, follow: true)) { _ in }
        #expect(harness.streamer.streamCount == 1)
        #expect(followed.exitCode == 0)
    }

    // MARK: tunnel / connect

    @Test func tunnelOpenRefusesWithoutATrustworthyNodeRecord() async throws {
        let harness = try makeHarness("tunnel-stale")
        await scriptHealthySite(harness, controllerState: "PENDING|Resources")
        try seedControllerJob(harness)
        // The host file exists but its job is queued — stale, so there is
        // nothing to forward to.
        let outcome = await harness.runner.run(invocation(harness, .tunnelOpen))
        #expect(outcome.exitCode == 13)
        #expect(harness.tunnel.openCount == 0)
        #expect(outcome.envelope.message.contains("stale"))
    }

    @Test func connectProvesIdentityAndRegistersExactlyOneEndpoint() async throws {
        let harness = try makeHarness("connect", tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)

        let outcome = await harness.runner.run(invocation(harness, .connect))
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.endpoint == "http://127.0.0.1:8712")
        #expect(outcome.envelope.tokenAvailable == true)
        #expect(outcome.envelope.tokenSource == "keychain")
        // One registration, updated in place.
        let stored = try #require(try harness.repository.site(id: "test-cluster"))
        #expect(stored.lastEndpoint == "http://127.0.0.1:8712")
        // The imported token never appears in the document.
        #expect(!(try outcome.envelope.jsonText()).contains(Self.secretToken))
    }

    @Test func disconnectClosesTheForwardAndKeepsTheToken() async throws {
        let harness = try makeHarness(
            "disconnect", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        _ = try harness.repository.noteConnection(
            siteID: "test-cluster", endpoint: "http://127.0.0.1:8712", serverBuild: nil)

        let outcome = await harness.runner.run(invocation(harness, .disconnect))
        #expect(outcome.exitCode == 0)
        #expect(harness.tunnel.closeCount == 1)
        #expect(try harness.repository.site(id: "test-cluster")?.lastEndpoint == nil)
        // The bearer token is the user's credential for a server that is still
        // there — disconnecting a tunnel is not a reason to discard it.
        #expect(harness.secrets.token(forKey: "login.test:8080") == Self.secretToken)
    }

    // MARK: ensure — the boundaries an agent must be able to read

    @Test func ensureStopsAtEachBoundaryWithAMachineReadableNextAction() async throws {
        // Human authentication.
        let cold = try makeHarness("ensure-cold")
        let human = await cold.runner.run(invocation(cold, .ensure))
        #expect(human.exitCode == 10)
        #expect(human.envelope.nextAction?.requiresHuman == true)
        #expect(human.envelope.retryAfterSeconds == 5)
        #expect(human.envelope.step == "authenticate")
        // The Terminal did NOT open: that is its own authorization.
        #expect(cold.launcher.openCount == 0)

        // Approval, with the exact flag to add.
        let approval = try makeHarness("ensure-approval")
        await approval.shell.on("-O check", exit: 0)
        await approval.shell.on("ConnectTimeout", exit: 0)
        await approval.shell.on(ClusterProvisioner.deploymentManifestFileName, exit: 1)
        let needsApproval = await approval.runner.run(
            ClusterCLIInvocation(
                verb: .ensure, siteReference: "test-cluster", target: .codeDeployed,
                overrides: overrides(approval)))
        #expect(needsApproval.exitCode == 11)
        #expect(
            needsApproval.envelope.nextAction?.missingPermissionFlags == ["--allow-push"])
        #expect(await approval.shell.callCount(containing: "/usr/bin/rsync") == 0)

        // Ready, and repeating changes nothing.
        let warm = try makeHarness(
            "ensure-warm", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(warm)
        try seedControllerJob(warm)
        _ = try warm.repository.noteConnection(
            siteID: "test-cluster", endpoint: "http://127.0.0.1:8712",
            serverBuild: "steerlab-server 0.1.0")
        let ready = await warm.runner.run(
            invocation(warm, .ensure, permissions: .allMutations))
        #expect(ready.exitCode == 0)
        let again = await warm.runner.run(
            invocation(warm, .ensure, permissions: .allMutations))
        #expect(again.exitCode == 0)
        #expect(!again.envelope.changed)
        #expect(warm.tunnel.openCount == 0)
    }

    /// open-issues §17: whatever `ensure` re-persists, it must not be the ssh
    /// destination's login. A registry that quietly loses the `user@` half
    /// authenticates as the LOCAL account, and an SSO cluster reports that as
    /// an unenrolled user — the 2026-08-18 Duo loop, which read as an upstream
    /// outage for an afternoon.
    @Test func ensureNeverRewritesTheSSHLoginOutOfTheRegistry() async throws {
        let harness = try makeHarness(
            "ensure-login", storedToken: Self.secretToken,
            tunnel: .up(localPort: 8712))
        // Give the saved site a login, the way the researcher's own registry
        // carries one (same canonical identity, so this refreshes the record).
        var withLogin = slurmProfile()
        withLogin.transport = .ssh(
            host: "alice@login.test", proxyJump: nil, remotePort: 8080,
            vpnExpected: false)
        _ = try harness.repository.upsert(profile: withLogin)
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        _ = try harness.repository.noteConnection(
            siteID: "test-cluster", endpoint: "http://127.0.0.1:8712",
            serverBuild: "steerlab-server 0.1.0")

        _ = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))

        let stored = try #require(try harness.repository.site(id: "test-cluster"))
        guard case .ssh(let host, _, _, _) = stored.profile.transport else {
            Issue.record("the transport stopped being ssh")
            return
        }
        #expect(host == "alice@login.test")
    }

    /// The write-time guard, through the verb that hit it: importing a
    /// login-less profile over the login-carrying site refuses, names the
    /// repair, and leaves the registry exactly as it was.
    @Test func sitesImportRefusesAProfileThatWouldDropTheSSHLogin() async throws {
        let harness = try makeHarness("sites-import-login")
        var withLogin = slurmProfile()
        withLogin.transport = .ssh(
            host: "alice@login.test", proxyJump: nil, remotePort: 8080,
            vpnExpected: false)
        _ = try harness.repository.upsert(profile: withLogin)

        let path = harness.root.appending(component: "loginless.json")
        try slurmProfile().encoded().write(to: path)
        let refused = await harness.runner.run(
            ClusterCLIInvocation(verb: .sitesImport, positional: path.path))
        #expect(refused.exitCode != 0)
        #expect(refused.envelope.error?.code == "sshLoginDropped")
        #expect(refused.envelope.error?.repairAction
            .contains("alice@login.test") == true)

        let stored = try #require(try harness.repository.site(id: "test-cluster"))
        guard case .ssh(let host, _, _, _) = stored.profile.transport else {
            Issue.record("the transport stopped being ssh")
            return
        }
        #expect(host == "alice@login.test")
    }

    /// The other half of the rule: a site that carries no login ANYWHERE is
    /// legal (`~/.ssh/config` can supply `User`) and imports — loudly.
    @Test func sitesImportWarnsButAcceptsALoginlessSite() async throws {
        let harness = try makeHarness("sites-import-warn")
        let path = harness.root.appending(component: "loginless.json")
        try slurmProfile().encoded().write(to: path)
        let imported = await harness.runner.run(
            ClusterCLIInvocation(
                verb: .sitesImport, force: true, positional: path.path))
        #expect(imported.exitCode == 0)
        #expect(imported.envelope.message.contains("WARNING"))
        #expect(imported.envelope.message.contains("~/.ssh/config"))
    }

    @Test func theAuthTerminalOpensFromEnsureOnlyWhenSeparatelyAuthorized() async throws {
        let harness = try makeHarness("ensure-terminal")
        _ = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(harness.launcher.openCount == 0)
        _ = await harness.runner.run(
            invocation(harness, .ensure, permissions: [.openAuthTerminal]))
        #expect(harness.launcher.openCount == 1)
    }

    /// `cluster controller start`, `cluster controller stop`, and `cluster
    /// controller adopt` take the site's lifecycle lock, as `ensure` does.
    /// While another operation holds it they run nothing on the site: a
    /// start beside an `ensure` that is submitting a controller would
    /// submit a second one, and an adoption recorded beside it would stand
    /// in front of the job that `ensure` then submits.
    @Test func controllerStartAndStopRunNothingWhileAnotherOperationHoldsTheSite()
        async throws
    {
        let harness = try makeHarness("controller-locked")
        await scriptHealthySite(harness)
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on("squeue") { earlier in
            let submitted = earlier.contains { $0.contains("&& sbatch ") }
            return ClusterShellResult(exitCode: 0, lines: submitted ? ["RUNNING|None"] : [])
        }
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        await harness.shell.on("scancel", exit: 0, lines: [])
        let lock = try #require(
            try harness.operationStore.acquireLock(siteID: "test-cluster"))
        // An `ensure` that holds the lock has saved a record that is
        // `running`, and keeps it so until it ends.
        var running = ClusterOperationRecord(
            operationID: "op-other", siteID: "test-cluster", siteProfileHash: "h",
            target: .connected, state: .running)
        running.controllerJobID = "4242"
        try harness.operationStore.save(running)

        let attempts = [
            invocation(harness, .controllerStart, permissions: .allMutations),
            invocation(harness, .controllerStart, renderOnly: true),
            invocation(harness, .controllerStop),
            invocation(harness, .controllerAdopt, jobID: "6001"),
        ]
        for attempt in attempts {
            let refused = await harness.runner.run(attempt)
            let name = "\(attempt.verb) renderOnly=\(attempt.renderOnly)"
            #expect(refused.exitCode == 70, "\(name)")
            #expect(refused.envelope.error?.code == "operationInProgress", "\(name)")
            #expect(
                refused.envelope.error?.reason.contains("op-other") == true, "\(name)")
            #expect(
                refused.envelope.error?.repairAction.contains("cluster status") == true,
                "\(name)")
        }
        // Nothing was read, rendered, submitted, cancelled, or recorded.
        #expect(
            harness.operationStore.lastControllerJobID(forSite: "test-cluster") == "4242")
        #expect(await harness.shell.callCount(containing: "squeue") == 0)
        #expect(await harness.shell.callCount(containing: "controller-job.sbatch") == 0)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
        #expect(await harness.shell.callCount(containing: "scancel") == 0)
        // The verbs that only read are answered, lock or no lock.
        let status = await harness.runner.run(invocation(harness, .controllerStatus))
        #expect(status.envelope.error == nil)

        // Once the other operation is over, both run, and release the lock
        // behind them.
        lock.release()
        running.state = .ready
        try harness.operationStore.save(running)
        await harness.shell.on("squeue", exit: 0, lines: ["RUNNING|None"])
        let stopped = await harness.runner.run(invocation(harness, .controllerStop))
        #expect(stopped.exitCode == 0)
        #expect(stopped.envelope.message == "cancelled controller job 4242")
        await harness.shell.on("squeue") { earlier in
            let submitted = earlier.contains { $0.contains("&& sbatch ") }
            return ClusterShellResult(
                exitCode: 0, lines: [submitted ? "PENDING|Resources" : "CANCELLED|None"])
        }
        let started = await harness.runner.run(
            invocation(harness, .controllerStart, permissions: .allMutations))
        #expect(started.exitCode == 12)
        #expect(started.envelope.schedulerJobID == "5151")
        let again = try #require(
            try harness.operationStore.acquireLock(siteID: "test-cluster"))
        again.release()
    }

    /// `ensure` ignored a save of its record that failed. Where the record
    /// cannot be written at the start, nothing is run on the site. Where it
    /// cannot be written after a controller job was submitted, the answer
    /// is a failure that names the job and says how to record it, because a
    /// repeat that does not know of the job may submit a second one.
    /// `cluster controller start` answers the same way for its own record.
    @Test func aRecordThatCannotBeSavedIsAFailureThatNamesTheJob() async throws {
        func siteDirectory(_ harness: Harness) throws -> URL {
            // The lock is the site directory's first file.
            let lock = try #require(
                try harness.operationStore.acquireLock(siteID: "test-cluster"))
            lock.release()
            return lock.lockURL.deletingLastPathComponent()
        }
        @Sendable func setWritable(_ directory: URL, _ writable: Bool) {
            try? FileManager.default.setAttributes(
                [.posixPermissions: writable ? 0o700 : 0o500], ofItemAtPath: directory.path)
        }
        func script(_ harness: Harness, lockingAt directory: URL?) async {
            await scriptHealthySite(harness)
            await harness.shell.on("serverd.host", exit: 1)
            await harness.shell.on("squeue") { earlier in
                let submitted = earlier.contains { $0.contains("&& sbatch ") }
                return ClusterShellResult(
                    exitCode: 0, lines: submitted ? ["PENDING|Resources"] : [])
            }
            await harness.shell.on("&& sbatch ") { _ in
                // The store stops being writable while the job is submitted.
                if let directory { setWritable(directory, false) }
                return ClusterShellResult(exitCode: 0, lines: ["Submitted batch job 5151"])
            }
        }
        let named = "; the record that could not be saved names controller job 5151. Once "
            + "the store is writable, and before `cluster ensure` is repeated, see "
            + "whether these records name the job (`steerlab-cli cluster controller "
            + "status --site test-cluster`), and where they do not, record it with "
            + "`steerlab-cli cluster controller adopt --site test-cluster --job-id 5151`: "
            + "a repeat that does not know of the job may submit a second controller"

        // Not writable at the start: refused before anything is run.
        let closed = try makeHarness("record-unwritable-start")
        let closedDirectory = try siteDirectory(closed)
        await script(closed, lockingAt: nil)
        setWritable(closedDirectory, false)
        let refused = await closed.runner.run(
            invocation(closed, .ensure, permissions: .allMutations))
        setWritable(closedDirectory, true)
        #expect(refused.exitCode == 70)
        #expect(refused.envelope.error?.code == "storeUnwritable")
        #expect(refused.envelope.error?.reason.contains("controller job") == false)
        #expect(await closed.shell.joinedCalls().isEmpty)

        // Not writable once the job is submitted: the answer names the job.
        let harness = try makeHarness("record-unwritable-after")
        let directory = try siteDirectory(harness)
        await script(harness, lockingAt: directory)
        let lost = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        setWritable(directory, true)
        #expect(lost.exitCode == 70)
        #expect(lost.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(lost.envelope.error?.code == "storeUnwritable")
        #expect(lost.envelope.error?.reason.hasSuffix(named) == true)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 1)
        // The record does not name the job, which is what the answer says.
        #expect(harness.operationStore.lastControllerJobID(forSite: "test-cluster") == nil)

        // The verb that submits because it was typed says the same.
        let typed = try makeHarness("record-unwritable-typed")
        let typedDirectory = try siteDirectory(typed)
        await script(typed, lockingAt: typedDirectory)
        let started = await typed.runner.run(
            invocation(typed, .controllerStart, permissions: .allMutations))
        setWritable(typedDirectory, true)
        #expect(started.exitCode == 70)
        #expect(started.envelope.error?.code == "storeUnwritable")
        #expect(
            started.envelope.error?.reason
                == "the cluster operation store is not writable: the record of this "
                + "submission could not be saved" + named)
        #expect(await typed.shell.callCount(containing: "&& sbatch ") == 1)

        // Not writable once an earlier step has run: the invocation stops
        // at that step's save, and takes no later step. A save after a step
        // that was ignored would go on to submit a controller job, and the
        // save at the end would then fail with a job to name.
        let stepped = try makeHarness("record-unwritable-after-a-step")
        let deployed = try installVerifiablePayload(stepped)
        let steppedDirectory = try siteDirectory(stepped)
        await script(stepped, lockingAt: nil)
        await stepped.shell.on("BUILD_COMMIT", exit: 0)
        await stepped.shell.on(ClusterProvisioner.deploymentManifestFileName) { earlier in
            earlier.contains { $0.contains("/usr/bin/rsync") }
                ? ClusterShellResult(exitCode: 0, lines: [deployed])
                : ClusterShellResult(exitCode: 1)
        }
        // Registered last: the rsync command names the manifest too. The
        // store stops being writable while the payload is pushed.
        await stepped.shell.on("/usr/bin/rsync") { _ in
            setWritable(steppedDirectory, false)
            return ClusterShellResult(exitCode: 0)
        }
        let stopped = await stepped.runner.run(
            invocation(stepped, .ensure, permissions: .allMutations))
        setWritable(steppedDirectory, true)
        #expect(stopped.exitCode == 70)
        #expect(stopped.envelope.error?.code == "storeUnwritable")
        #expect(await stepped.shell.callCount(containing: "/usr/bin/rsync") == 1)
        // No step after the push ran, so there is no job to name.
        #expect(await stepped.shell.callCount(containing: "&& sbatch ") == 0)
        #expect(stopped.envelope.error?.reason.contains("controller job") == false)
        #expect(stepped.operationStore.lastControllerJobID(forSite: "test-cluster") == nil)

        // A store that is writable records the job, and the answer is the
        // wait for it, as before.
        let open = try makeHarness("record-writable")
        await script(open, lockingAt: nil)
        let saved = await open.runner.run(
            invocation(open, .ensure, permissions: .allMutations))
        #expect(saved.exitCode == 12)
        #expect(open.operationStore.lastControllerJobID(forSite: "test-cluster") == "5151")
    }

    /// A line in the queue's answer that is not a state word and the
    /// separator (a login banner) is not the queue's. Read as a word this
    /// build does not know, it was a job to wait for, and a stop over it
    /// was recorded as having ended a job that was there. In front of the
    /// queue's own line it is passed over. Alone, it is a queue that could
    /// not be read: no job is submitted, no stop is recorded, and the
    /// answer shows the line. Two lines of the queue's shape that give
    /// different words are not read either: the first was taken, so an
    /// end word a login script printed was a controller that had ended,
    /// and one was submitted beside the one that ran.
    @Test func aLineThatIsNotAStateWordIsAQueueThatWasNotRead() async throws {
        // In front of the answer: the answer is read.
        let noisy = try makeHarness("queue-banner-and-answer")
        await scriptHealthySite(noisy)
        await noisy.shell.on(
            "squeue", exit: 0, lines: ["Last login: Mon from 10.0.0.1", "PENDING|Priority"])
        try seedControllerJob(noisy)
        let read = await noisy.runner.run(invocation(noisy, .controllerStatus))
        #expect(read.exitCode == 12)
        #expect(read.envelope.schedulerState == "PENDING")
        #expect(read.envelope.schedulerReason == "Priority")

        // Alone, and one word, which the pattern for a state would take.
        let harness = try makeHarness("queue-banner")
        await scriptHealthySite(harness)
        await harness.shell.on("serverd.host", exit: 1)
        await harness.shell.on("squeue", exit: 0, lines: ["Welcome"])
        await harness.shell.on("scancel", exit: 0, lines: [])
        await harness.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        try seedControllerJob(harness)

        let status = await harness.runner.run(invocation(harness, .controllerStatus))
        #expect(status.exitCode == 13)
        #expect(status.envelope.schedulerState == nil)
        #expect(status.envelope.schedulerReason == nil)
        #expect(
            ClusterCLIRenderer.humanText(status.envelope).contains(
                "the queue's answer holds no line that gives the job's state (it begins: "
                    + "Welcome)"))
        let ensured = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(ensured.exitCode == 13)
        #expect(ensured.envelope.schedulerState == nil)
        let started = await harness.runner.run(
            invocation(harness, .controllerStart, permissions: .allMutations))
        #expect(started.exitCode == 13)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)

        let stopped = await harness.runner.run(invocation(harness, .controllerStop))
        #expect(stopped.exitCode == 0)
        #expect(
            stopped.envelope.message.contains("the queue could not be read before the stop"))
        #expect(stopped.envelope.schedulerState == nil)
        #expect(
            harness.operationStore.lastController(forSite: "test-cluster")?.wasStoppedHere
                == false)

        // A table a login script printed, in the queue's shape, in front of
        // the queue's line, for a job that had served: read as COMPLETED,
        // the job was one to replace.
        let twice = try makeHarness("queue-two-shaped-lines")
        await scriptHealthySite(twice)
        await twice.shell.on("serverd.host", exit: 1)
        await twice.shell.on(
            "squeue", exit: 0, lines: ["Welcome to the site", "Completed | 12", "RUNNING|None"])
        await twice.shell.on("scancel", exit: 0, lines: [])
        await twice.shell.on("&& sbatch ", exit: 0, lines: ["Submitted batch job 5151"])
        var served = ClusterOperationRecord(
            operationID: "op-seed", siteID: "test-cluster", siteProfileHash: "seed",
            target: .controllerRunning, state: .pending,
            startedAt: Date(timeIntervalSince1970: 900),
            updatedAt: Date(timeIntervalSince1970: 900))
        served.controllerJobID = "4242"
        served.controllerServingJobID = "4242"
        served.recordsControllerLife = true
        try twice.operationStore.save(served)
        let unsure = await twice.runner.run(invocation(twice, .controllerStatus))
        #expect(unsure.exitCode == 13)
        #expect(unsure.envelope.schedulerState == nil)
        #expect(
            ClusterCLIRenderer.humanText(unsure.envelope).contains(
                "the queue's answer holds two lines that give different states for the "
                    + "job (Completed | 12 and RUNNING|None), and which of them is the "
                    + "queue's is not known"))
        let held = await twice.runner.run(
            invocation(twice, .ensure, permissions: .allMutations))
        #expect(held.exitCode == 13)
        #expect(await twice.shell.callCount(containing: "&& sbatch ") == 0)
        let unrecorded = await twice.runner.run(invocation(twice, .controllerStop))
        #expect(
            unrecorded.envelope.message.contains("the queue could not be read before the stop"))
        #expect(
            twice.operationStore.lastController(forSite: "test-cluster")?.wasStoppedHere
                == false)
    }

    /// `cluster controller adopt` and `cluster controller stop` dropped a
    /// save of their record that failed. The adoption answered "recorded
    /// controller job N" with nothing recorded, and it is the command an
    /// answer for a record that could not be saved tells its reader to
    /// run. The stop answered "cancelled controller job N" with no stop
    /// recorded, so `ensure` would read the job as one that ended on its
    /// own. Both now read their record back, and answer `failed`.
    @Test func anAdoptionOrAStopThatCannotBeRecordedIsAFailure() async throws {
        func closedStore(_ harness: Harness) throws -> URL {
            // The lock is the site directory's first file, and it is opened,
            // not made, once it is there.
            let lock = try #require(
                try harness.operationStore.acquireLock(siteID: "test-cluster"))
            lock.release()
            return lock.lockURL.deletingLastPathComponent()
        }
        func setWritable(_ directory: URL, _ writable: Bool) {
            try? FileManager.default.setAttributes(
                [.posixPermissions: writable ? 0o700 : 0o500], ofItemAtPath: directory.path)
        }

        let adopting = try makeHarness("adopt-unwritable")
        await scriptHealthySite(adopting)
        let adoptDirectory = try closedStore(adopting)
        setWritable(adoptDirectory, false)
        let adopted = await adopting.runner.run(
            invocation(adopting, .controllerAdopt, jobID: "6001"))
        setWritable(adoptDirectory, true)
        #expect(adopted.exitCode == 70)
        #expect(adopted.envelope.error?.code == "storeUnwritable")
        #expect(
            adopted.envelope.error?.reason
                == "the cluster operation store is not writable: the record of this "
                + "adoption could not be saved, so these records do not name controller "
                + "job 6001. Once the store is writable, and before `cluster ensure` is "
                + "repeated, run `steerlab-cli cluster controller adopt --site "
                + "test-cluster --job-id 6001` again: a repeat that does not know of the "
                + "job may submit a second controller")
        #expect(adopting.operationStore.lastControllerJobID(forSite: "test-cluster") == nil)
        // With the store writable the same command records the job.
        let again = await adopting.runner.run(
            invocation(adopting, .controllerAdopt, jobID: "6001"))
        #expect(again.envelope.error == nil)
        #expect(
            adopting.operationStore.lastControllerJobID(forSite: "test-cluster") == "6001")

        let stopping = try makeHarness("stop-unwritable")
        await scriptHealthySite(stopping)
        await stopping.shell.on("scancel", exit: 0, lines: [])
        try seedControllerJob(stopping)
        let stopDirectory = try closedStore(stopping)
        setWritable(stopDirectory, false)
        let stopped = await stopping.runner.run(invocation(stopping, .controllerStop))
        setWritable(stopDirectory, true)
        #expect(stopped.exitCode == 70)
        #expect(stopped.envelope.error?.code == "storeUnwritable")
        #expect(
            stopped.envelope.error?.reason
                == "the cluster operation store is not writable: the record of this "
                + "stop could not be saved. What the stop did: cancelled controller job "
                + "4242. These records do not say so. Once the store is writable, "
                + "repeat `steerlab-cli cluster controller stop --site test-cluster "
                + "--job-id 4242` while the queue still shows the job, which records "
                + "how it ended, and not that it was stopped from this Mac. `cluster "
                + "ensure` then judges the job without this stop: a job that no "
                + "invocation saw serving reads as one that ended before serving where "
                + "it ran for less than five minutes, and where the queue no longer "
                + "shows it, inside its time limit, and nothing is recorded of how it "
                + "ended. `ensure` submits none to replace such a job, and `cluster "
                + "controller start`, which a person types, starts the next controller")
        #expect(await stopping.shell.callCount(containing: "scancel") == 1)
        #expect(
            stopping.operationStore.lastController(forSite: "test-cluster")?.wasStoppedHere
                == false)

        // A stop whose cancel command failed keeps its own answer: nothing
        // was done on the site for a record to keep.
        let failing = try makeHarness("stop-failed-unwritable")
        await scriptHealthySite(failing)
        await failing.shell.on(
            "scancel", exit: 1, lines: ["scancel: error: Unable to contact slurm controller"])
        try seedControllerJob(failing)
        let failingDirectory = try closedStore(failing)
        setWritable(failingDirectory, false)
        let failed = await failing.runner.run(invocation(failing, .controllerStop))
        setWritable(failingDirectory, true)
        #expect(failed.exitCode == 70)
        #expect(failed.envelope.error?.code != "storeUnwritable")
        #expect(failed.envelope.message.hasPrefix("scancel exited 1"))
    }

    /// The refusal names an operation only where a record shows it
    /// running. The verbs that take the lock and record nothing until they
    /// end (`controller start`, `stop`, `adopt`) leave no such record, and
    /// the newest unfinished record is then an operation that ended
    /// waiting, perhaps days ago: it was named as the one running. And
    /// `controller stop` takes the lock before it reads which job to stop,
    /// so with nothing recorded it is refused too, where it answered
    /// "nothing to stop" beside an operation that was about to record one.
    @Test func aRefusalNamesNoOperationThatIsNotTheOneRunning() async throws {
        let harness = try makeHarness("lock-holder-unrecorded")
        await scriptHealthySite(harness)
        let lock = try #require(
            try harness.operationStore.acquireLock(siteID: "test-cluster"))
        defer { lock.release() }
        // An `ensure` that ended waiting for its controller job: unfinished,
        // and holding nothing.
        var waited = ClusterOperationRecord(
            operationID: "op-earlier", siteID: "test-cluster", siteProfileHash: "h",
            target: .connected, state: .pending)
        waited.controllerJobID = "4242"
        try harness.operationStore.save(waited)
        let noOperation = "another SteerLab process holds the lifecycle lock for site "
            + "test-cluster: a `cluster ensure`, `cluster connect`, or `cluster "
            + "controller start`, `stop`, or `adopt` that is running now and has "
            + "recorded no operation yet — wait for it to end rather than starting a "
            + "second one"
        for attempt in [
            invocation(harness, .ensure, permissions: .allMutations),
            invocation(harness, .controllerStart, permissions: .allMutations),
            invocation(harness, .controllerStop),
            invocation(harness, .controllerAdopt, jobID: "6001"),
        ] {
            let refused = await harness.runner.run(attempt)
            #expect(refused.exitCode == 70, "\(attempt.verb)")
            #expect(refused.envelope.error?.code == "operationInProgress", "\(attempt.verb)")
            #expect(refused.envelope.error?.reason == noOperation, "\(attempt.verb)")
            #expect(
                refused.envelope.error?.repairAction.contains("cluster status") == true,
                "\(attempt.verb)")
        }

        // A site with no controller job recorded: a stop is refused while
        // the lock is held, and reads no record first.
        let empty = try makeHarness("lock-stop-nothing-recorded")
        await scriptHealthySite(empty)
        let held = try #require(
            try empty.operationStore.acquireLock(siteID: "test-cluster"))
        let refused = await empty.runner.run(invocation(empty, .controllerStop))
        #expect(refused.exitCode == 70)
        #expect(refused.envelope.error?.code == "operationInProgress")
        #expect(refused.envelope.error?.reason == noOperation)
        held.release()
        let free = await empty.runner.run(invocation(empty, .controllerStop))
        #expect(free.exitCode == 0)
        #expect(
            free.envelope.message
                == "no controller job is recorded for this site — nothing to stop")
    }

    @Test func aSecondProcessObservesRatherThanDuplicating() async throws {
        let harness = try makeHarness("ensure-locked")
        await scriptHealthySite(harness)
        let lock = try #require(
            try harness.operationStore.acquireLock(siteID: "test-cluster"))
        defer { lock.release() }
        var running = ClusterOperationRecord(
            operationID: "op-other", siteID: "test-cluster", siteProfileHash: "h",
            target: .connected, state: .running)
        running.controllerJobID = "4242"
        try harness.operationStore.save(running)

        let outcome = await harness.runner.run(
            invocation(harness, .ensure, permissions: .allMutations))
        #expect(outcome.envelope.error?.code == "operationInProgress")
        // The operation is named as what these records show, and not as the
        // holder of the lock: a record an interrupted invocation left as
        // `running` is named the same way.
        #expect(
            outcome.envelope.error?.reason
                == "another SteerLab process is already running a lifecycle operation "
                + "for site test-cluster (these records show operation op-other as "
                + "running) — observe it rather than starting a second one")
        #expect(outcome.envelope.error?.repairAction.contains("cluster status") == true)
        #expect(await harness.shell.callCount(containing: "&& sbatch ") == 0)
        // Inspection is ALWAYS allowed, lock or no lock.
        let status = await harness.runner.run(invocation(harness, .status))
        #expect(status.envelope.error == nil)
    }

    // MARK: diagnose

    @Test func diagnoseRedactsUsersAndPathsWithoutLosingTheDiagnosis() async throws {
        let harness = try makeHarness(
            "diagnose", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)

        let plain = await harness.runner.run(invocation(harness, .diagnose))
        #expect(plain.envelope.command?.first == "ssh")
        #expect(plain.envelope.logPath?.contains("/scratch/me/ws") == true)
        // The error file's path beside it: where a job that died at startup
        // wrote why.
        #expect(
            plain.envelope.errorLogPath == "/scratch/me/ws/runs/steerlab-serverd.4242.err")

        let redacted = await harness.runner.run(invocation(harness, .diagnose, redact: true))
        let text = try redacted.envelope.jsonText()
        #expect(!text.contains("/scratch/me/"))
        // The site's declared workspace is replaced whole, by a name that
        // says which of the site's folders it is; the rest of the path stays,
        // so the report still says where the log is.
        #expect(redacted.envelope.logPath
            == "<storageRoots.workspace>/runs/steerlab-serverd.4242.out")
        #expect(redacted.envelope.errorLogPath
            == "<storageRoots.workspace>/runs/steerlab-serverd.4242.err")
        // Still diagnosable: the layers and their states survive.
        #expect(redacted.envelope.layers?.count == plain.envelope.layers?.count)
        #expect(!text.contains(Self.secretToken))
    }

    // MARK: Secrets, across the whole surface

    @Test func noVerbEverEmitsTokenMaterial() async throws {
        let harness = try makeHarness(
            "no-leak", storedToken: Self.secretToken, tunnel: .up(localPort: 8712))
        await scriptHealthySite(harness)
        try seedControllerJob(harness)
        _ = try harness.repository.noteConnection(
            siteID: "test-cluster", endpoint: "http://127.0.0.1:8712", serverBuild: nil)

        let verbs: [ClusterCLIVerb] = [
            .sitesList, .sitesShow, .preview, .status, .diagnose, .authCommand, .authStatus,
            .bootstrapPlan, .bootstrapStatus, .validate, .controllerStatus, .tunnelStatus,
            .plan, .ensure,
        ]
        for verb in verbs {
            let outcome = await harness.runner.run(
                invocation(harness, verb, permissions: .allMutations))
            let json = try outcome.envelope.jsonText()
            #expect(
                !json.contains(Self.secretToken),
                "\(verb.displayName) leaked token material into its JSON")
            #expect(
                !ClusterCLIRenderer.humanText(outcome.envelope).contains(Self.secretToken),
                "\(verb.displayName) leaked token material into its human output")
        }
        // Nor into any durable byte the surface wrote.
        for record in harness.operationStore.records(forSite: "test-cluster") {
            #expect(!record.transcript.joined().contains(Self.secretToken))
            #expect(!record.steps.map(\.message).joined().contains(Self.secretToken))
        }
    }
}

// MARK: - remote --site

/// `remote … --site <id>` (§5.4): an agent should not need the ephemeral local
/// port or the bearer token to use the data plane.
struct ClusterRemoteSiteResolutionTests {

    private static let token = "sk-REMOTE-SECRET-13"

    private func harness(
        _ name: String, endpoint: String? = "http://127.0.0.1:8712",
        storedToken: String? = ClusterRemoteSiteResolutionTests.token,
        tunnel: ClusterTunnelObservation = .up(localPort: 8712)
    ) throws -> (ClusterSiteRepository, FakeCLISecrets, FakeCLITunnel) {
        let root = FileManager.default.temporaryDirectory
            .appending(components: "steerlab-remote-site", "\(name)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let repository = ClusterSiteRepository(
            directory: root.appending(component: "cluster-sites"),
            legacyRegistryData: { nil })
        let profile = ClusterSiteProfile(
            name: "Test Cluster",
            transport: .ssh(
                host: "login.test", proxyJump: nil, remotePort: 8080, vpnExpected: false),
            topology: .daemonInJob)
        _ = try repository.upsert(profile: profile)
        if let endpoint {
            _ = try repository.noteConnection(
                siteID: "test-cluster", endpoint: endpoint, serverBuild: nil)
        }
        return (
            repository,
            FakeCLISecrets(storedToken.map { ["login.test:8080": $0] } ?? [:]),
            FakeCLITunnel(observation: tunnel)
        )
    }

    @Test func aConnectedSiteResolvesEndpointAndTokenWithoutRevealingEither()
        async throws
    {
        let (repository, secrets, tunnel) = try harness("connected")
        let resolved = try await ClusterRemoteSiteResolver.resolve(
            reference: "test-cluster", repository: repository, secrets: secrets,
            tunnel: tunnel)
        #expect(resolved.siteID == "test-cluster")
        #expect(resolved.baseURL.absoluteString == "http://127.0.0.1:8712")
        // The token IS resolved (the transport needs it) …
        #expect(resolved.token == Self.token)
        #expect(resolved.tokenAvailable)
        // … and the only thing anything may PRINT is presence and provenance.
        #expect(!resolved.redactedSummary.contains(Self.token))
        #expect(resolved.redactedSummary.contains("keychain"))
        #expect(resolved.tokenSource == "keychain")
    }

    @Test func siteReferencesResolveByIdOrUniqueDisplayName() async throws {
        let (repository, secrets, tunnel) = try harness("by-name")
        let byName = try await ClusterRemoteSiteResolver.resolve(
            reference: "Test Cluster", repository: repository, secrets: secrets,
            tunnel: tunnel)
        #expect(byName.siteID == "test-cluster")
    }

    @Test func anUnconnectedSiteRefusesWithTheExactEnsureCommand() async throws {
        // No endpoint has ever been registered.
        let (noEndpoint, secrets, tunnel) = try harness("no-endpoint", endpoint: nil)
        do {
            _ = try await ClusterRemoteSiteResolver.resolve(
                reference: "test-cluster", repository: noEndpoint, secrets: secrets,
                tunnel: tunnel)
            Issue.record("expected a refusal")
        } catch let error as ClusterCLIError {
            #expect(error.code == "siteNotConnected")
            #expect(error.exitCode == 13)
            #expect(
                error.repairAction
                    == "run `steerlab-cli cluster ensure --site test-cluster --target connected`")
        }

        // A registered endpoint whose forward is gone is STALE, not usable:
        // sending a request at a dead port would just time out later.
        let (stale, staleSecrets, staleTunnel) = try harness(
            "stale",
            tunnel: .stale(localPort: 8712, reason: "nothing is listening on the port"))
        do {
            _ = try await ClusterRemoteSiteResolver.resolve(
                reference: "test-cluster", repository: stale, secrets: staleSecrets,
                tunnel: staleTunnel)
            Issue.record("expected a refusal")
        } catch let error as ClusterCLIError {
            #expect(error.code == "siteNotConnected")
            #expect(error.reason.contains("stale"))
        }

        // The remembered port is held by a forward that the records say is
        // another site's. A request sent there would carry this site's token
        // to that site's server: no endpoint and no token are given.
        let others = "another site's forward: this command line's forward to node7:8080 "
            + "through other.example.edu, whose SSH session is alive"
        let (held, heldSecrets, heldTunnel) = try harness(
            "held-by-another", tunnel: .conflicted(localPort: 8712, reason: others))
        do {
            _ = try await ClusterRemoteSiteResolver.resolve(
                reference: "test-cluster", repository: held, secrets: heldSecrets,
                tunnel: heldTunnel)
            Issue.record("expected a refusal")
        } catch let error as ClusterCLIError {
            #expect(error.code == "siteNotConnected")
            #expect(
                error.reason.hasSuffix("127.0.0.1:8712 is held by something else (\(others))"))
        }

        // Connected, but no token: refuse rather than send an unauthenticated
        // request that the server will reject confusingly.
        let (noToken, emptySecrets, liveTunnel) = try harness(
            "no-token", storedToken: nil)
        do {
            _ = try await ClusterRemoteSiteResolver.resolve(
                reference: "test-cluster", repository: noToken, secrets: emptySecrets,
                tunnel: liveTunnel)
            Issue.record("expected a refusal")
        } catch let error as ClusterCLIError {
            #expect(error.reason.contains("Keychain"))
        }
    }

    @Test func anUnknownSiteRefusesWithTheStableLifecycleCode() async throws {
        let (repository, secrets, tunnel) = try harness("unknown")
        do {
            _ = try await ClusterRemoteSiteResolver.resolve(
                reference: "nope", repository: repository, secrets: secrets,
                tunnel: tunnel)
            Issue.record("expected a refusal")
        } catch let error as ClusterLifecycleError {
            #expect(error.code == "unknownSite")
        }
    }

}
