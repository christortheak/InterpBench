import Foundation
#if canImport(AppKit)
import AppKit
#endif

// =============================================================================
// The headless provisioning operations (CLUSTER-CLI-LIFECYCLE-PLAN Phase B).
//
// These are the SAME steps the setup wizard performs — push, bootstrap
// plan/apply, profile validate, controller submit/status, tunnel, token import
// — lifted out of `ClusterProvisioner`'s observable, main-actor, UI-oriented
// state so a CLI (and the coordinator) can run them with no SwiftUI, no
// Observation, and no window. `ClusterProvisioner` keeps its API and delegates
// here: one implementation, two owners.
//
// The argv COMPOSITION deliberately stays on `ClusterProvisioner` as pure
// `nonisolated static` builders. It is already the shared, exhaustively
// asserted command vocabulary; re-typing it here is exactly the "second
// cluster implementation" the plan's review checklist warns about.
//
// Security: no operation takes, returns, logs, or stores a credential. The
// token import reads the remote file straight into the secret store and
// returns only whether it succeeded.
// =============================================================================

// MARK: - Seams

/// One completed command. Every external process the lifecycle runs goes
/// through this seam, so the whole engine is testable with canned transcripts.
public struct ClusterShellResult: Sendable, Equatable {
    public var exitCode: Int32
    public var lines: [String]

    public init(exitCode: Int32, lines: [String] = []) {
        self.exitCode = exitCode
        self.lines = lines
    }

    public var text: String {
        lines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public var succeeded: Bool { exitCode == 0 }
}

/// The injectable process seam for headless lifecycle work.
public protocol ClusterShellRunner: Sendable {
    func run(_ argv: [String]) async -> ClusterShellResult
    /// Run a command whose OUTPUT must not be shown or kept: the read of a
    /// site's installed environment file (public issue #18), whose lines may
    /// hold values nobody has masked yet. The result comes back to the caller
    /// and goes nowhere else — no live tee into a transcript on screen.
    /// Defaults to `run`, which is right for any runner with no tee.
    func runPrivately(_ argv: [String]) async -> ClusterShellResult
}

extension ClusterShellRunner {
    public func runPrivately(_ argv: [String]) async -> ClusterShellResult {
        await run(argv)
    }
}

/// Adapter over the wizard's existing streaming runner, so the live path uses
/// `SystemProvisionRunner` and tests reuse the scripted runners they already
/// have.
public struct ProvisionShellRunner: ClusterShellRunner {
    private let runner: any ProvisionCommandRunner
    /// Optional live tee. The wizard passes one so its observable transcript
    /// still fills in as a long command runs; headless callers pass none.
    private let sink: (@Sendable (String) -> Void)?

    public init(
        _ runner: any ProvisionCommandRunner = SystemProvisionRunner(),
        sink: (@Sendable (String) -> Void)? = nil
    ) {
        self.runner = runner
        self.sink = sink
    }

    public func run(_ argv: [String]) async -> ClusterShellResult {
        let buffer = ProvisionLineBuffer()
        let sink = self.sink
        do {
            let code = try await runner.run(argv) { line in
                buffer.append(line)
                sink?(line)
            }
            return ClusterShellResult(exitCode: code, lines: buffer.snapshot())
        } catch {
            // A process that cannot START is not a remote failure — say so
            // rather than inventing an exit status the far side never gave.
            return ClusterShellResult(
                exitCode: 127,
                lines: buffer.snapshot() + ["could not run: \(error.localizedDescription)"])
        }
    }

    /// The same command with the live tee OFF: the wizard's observable
    /// transcript never sees a line of it.
    public func runPrivately(_ argv: [String]) async -> ClusterShellResult {
        await ProvisionShellRunner(runner, sink: nil).run(argv)
    }
}

/// How a probe ended where it did not get the engine's description of
/// itself, sorted by what the registration has to answer for it: a token
/// matter, something that waiting may change, or something that it does not.
public enum ClusterEndpointProbeFailure: String, Sendable, Equatable {
    /// HTTP 401, which is what the engine answers for a missing or wrong
    /// bearer token. Nothing else is a token matter: a 403 is the engine
    /// refusing for another reason (a peer that is not on loopback where the
    /// server authenticates nothing, a host header, a cross-site request), or
    /// a proxy's refusal.
    case tokenRefused
    /// Waiting may change it. Nothing answered at the connection (refused,
    /// timed out, reset, lost), or what answered said to come back later:
    /// HTTP 502 and 504 (a gateway whose server is not there yet), HTTP 408
    /// and 429 (too slow, or too many requests), and an HTTP 503 that is not
    /// the engine's own.
    case mayChangeByWaiting
    /// Waiting does not change it, and something answered: any other HTTP
    /// status (a 403 among them), the engine's own 503, whose detail names
    /// the setting that is not configured, a 2xx that is not the engine's
    /// description of itself, an answer that is not HTTP, a redirect that
    /// does not end or leads nowhere, and an answer that asks for a sign-in.
    case answeredAsSomethingElse
    /// Waiting does not change it, and the matter is the URL: a host name
    /// that cannot be found or resolved, a TLS or certificate failure, or a
    /// URL that cannot be used at all.
    case urlCannotBeUsed
}

/// What answered at an endpoint. Identity, not "the port is open".
public struct ClusterEndpointProbeResult: Sendable, Equatable {
    public var reachable: Bool
    /// A server answered and refused: HTTP 401 or 403. This is what the
    /// tunnel's identity probe and the observation count as "a server
    /// answered". Which of the two it was is in `httpStatus`, and only a 401
    /// is a token matter (`failureClass`).
    public var authFailed: Bool
    public var serverBuild: String?
    public var serverRole: String?
    public var root: String?
    public var detail: String?
    public var deployedBuild: String?
    /// The status of an HTTP answer that was not the engine's description.
    /// Nil where the description came back, and where nothing answered over
    /// HTTP.
    public var httpStatus: Int?
    /// How the probe ended, where the live probe sorted it. See
    /// `failureClass`.
    public var failure: ClusterEndpointProbeFailure?

    public init(
        reachable: Bool, authFailed: Bool = false, serverBuild: String? = nil,
        serverRole: String? = nil, root: String? = nil, detail: String? = nil, deployedBuild: String? = nil,
        httpStatus: Int? = nil, failure: ClusterEndpointProbeFailure? = nil
    ) {
        self.reachable = reachable
        self.authFailed = authFailed
        self.serverBuild = serverBuild
        self.serverRole = serverRole
        self.root = root
        self.detail = detail
        self.deployedBuild = deployedBuild
        self.httpStatus = httpStatus
        self.failure = failure
    }

    /// The one sorting of a probe that did not prove the endpoint's
    /// identity. Nil for a probe that did. A result that names no class (a
    /// conformer other than the live probe) is a token matter where the
    /// server refused, and may change by waiting otherwise.
    public var failureClass: ClusterEndpointProbeFailure? {
        if reachable { return nil }
        return failure ?? (authFailed ? .tokenRefused : .mayChangeByWaiting)
    }

    /// What the `serverHTTP` layer reads for this probe, by that one
    /// sorting: the engine's description, a refusal (HTTP 401 or 403, a
    /// server that answered), something else that answered, with what it
    /// said, or nothing that answered. The observation and `cluster
    /// controller adopt` both read the layer here, so that neither keeps a
    /// sorting of its own. `noAnswer` is the reason given where nothing
    /// answered and the probe has no words for it.
    func serverHTTP(noAnswer: String) -> ClusterServerHTTPObservation {
        if reachable {
            return .reachable(
                build: serverBuild.flatMap { $0.isEmpty ? nil : $0 },
                role: serverRole, root: root)
        }
        if authFailed { return .authFailed }
        if failureClass == .answeredAsSomethingElse {
            // Something answered, and it is not this site's server in
            // working order. What answered is kept: the registration gives
            // it as a failure, and an adoption is refused with it.
            return .identityMismatch(
                reason: detail ?? "an answer that is not this site's server")
        }
        return .unreachable(reason: detail ?? noAnswer)
    }
}

public protocol ClusterEndpointProbe: Sendable {
    /// `token` is passed straight to the transport and never retained,
    /// echoed, or logged by any conformer.
    func probe(baseURL: URL, token: String?) async -> ClusterEndpointProbeResult
}

/// Live probe: `GET /api/capabilities` through the existing typed client.
public struct HTTPClusterEndpointProbe: ClusterEndpointProbe {
    public init() {}

    public func probe(baseURL: URL, token: String?) async -> ClusterEndpointProbeResult {
        let client = ClusterClient(
            profile: ClusterConnectionProfile(baseURL: baseURL), token: token)
        do {
            return Self.result(forDescription: try await client.capabilities())
        } catch {
            return Self.result(forFailure: error, token: token)
        }
    }

    /// What a 2xx answer that decoded amounts to. Pure, as `result(forFailure:)`
    /// is.
    ///
    /// Every key of the engine's description is optional to the decoder, so
    /// `{}` decodes, and so does the JSON object of any other application
    /// that answers 2xx at the path. Such an answer used to prove the
    /// identity, and the site was then registered and read `ready`. The
    /// engine has sent `serverVersion`, a string, in its description since
    /// its first tagged release (`capability_snapshot` in the engine's
    /// `api/profile.py`), so an answer is the engine's description only
    /// where it carries that key. Any other is something else that answered.
    /// (A `serverVersion` that is not a string does not decode, and is the
    /// same answer by `result(forFailure:)`.)
    static func result(
        forDescription capabilities: ClusterCapabilities
    ) -> ClusterEndpointProbeResult {
        guard capabilities.serverVersion != nil else { return notADescription }
        return ClusterEndpointProbeResult(
            reachable: true,
            serverBuild: capabilities.runningEngineVersion ?? [capabilities.engine, capabilities.serverVersion]
                .compactMap { $0 }
                .joined(separator: " ")
                .trimmingCharacters(in: .whitespaces),
            serverRole: capabilities.serverRole,
            root: capabilities.root, deployedBuild: capabilities.deployedBuildCommit)
    }

    /// A 2xx answer that is not the engine's description of itself.
    static let notADescription = ClusterEndpointProbeResult(
        reachable: false,
        detail: "an HTTP answer that is not a SteerLab server's description of itself",
        failure: .answeredAsSomethingElse)

    /// What a probe that did not return the engine's description amounts to,
    /// with its class (`ClusterEndpointProbeFailure`). Pure, so that each
    /// case is tested without a socket.
    ///
    /// `token` is the one the probe sent. It is used for one thing: a body
    /// that holds it is not quoted.
    ///
    /// - HTTP 401: the engine refused the token, or asks for one. Also
    ///   `authFailed`, as before.
    /// - HTTP 403: a refusal that is not about the token. `authFailed` as
    ///   before, so that it still counts as a server that answered, and
    ///   sorted as something else that answered, with its body.
    /// - HTTP 502 and 504: a gateway whose server is not there yet. HTTP 408
    ///   and 429: what answered was too slow, or has had too many requests.
    ///   A 503 that is not the engine's own: a gateway's, or another
    ///   application's. Waiting may change each of them.
    /// - The engine's own 503: its `{"detail": …}` names the setting that is
    ///   not configured, and every setting of the engine's begins
    ///   `STEERLAB_`. The shape alone does not make a 503 the engine's:
    ///   every FastAPI or Starlette application answers `{"detail": …}`.
    /// - Any other HTTP status, and a 2xx whose body is not the engine's
    ///   description: something else answered.
    /// - An answer that is not HTTP, a redirect that does not end or leads
    ///   nowhere, and an answer that asks for a sign-in (`answeredCodes`):
    ///   something else answered, too.
    /// - A host name that cannot be found, a TLS or certificate failure, and
    ///   a URL that cannot be used: the URL.
    /// - Anything else (refused, timed out, reset, connection lost): nothing
    ///   answered, and waiting may change it.
    static func result(
        forFailure error: any Error, token: String? = nil
    ) -> ClusterEndpointProbeResult {
        if case ClusterClient.ClientError.badResponse(let code, let body) = error {
            let enginesOwn = enginesOwnDetail(inBody: body)
            let quoted = said(
                inBody: enginesOwn ?? body, token: token,
                isTheEnginesOwnDetail: enginesOwn != nil)
            let detail = "HTTP \(code)" + (quoted.map { ": \($0)" } ?? "")
            switch code {
            case 401:
                return ClusterEndpointProbeResult(
                    reachable: false, authFailed: true, httpStatus: code,
                    failure: .tokenRefused)
            case 403:
                return ClusterEndpointProbeResult(
                    reachable: false, authFailed: true, detail: detail, httpStatus: code,
                    failure: .answeredAsSomethingElse)
            case 408, 429, 502, 504:
                return ClusterEndpointProbeResult(
                    reachable: false, detail: detail, httpStatus: code,
                    failure: .mayChangeByWaiting)
            case 503:
                let namesASetting = enginesOwn?.contains("STEERLAB_") == true
                return ClusterEndpointProbeResult(
                    reachable: false, detail: detail, httpStatus: code,
                    failure: namesASetting ? .answeredAsSomethingElse : .mayChangeByWaiting)
            default:
                return ClusterEndpointProbeResult(
                    reachable: false, detail: detail, httpStatus: code,
                    failure: .answeredAsSomethingElse)
            }
        }
        if error is DecodingError { return notADescription }
        if case ClusterClient.ClientError.badURL = error {
            return ClusterEndpointProbeResult(
                reachable: false, detail: "the URL cannot be used as a server's address",
                failure: .urlCannotBeUsed)
        }
        if let urlError = error as? URLError, urlCodes.contains(urlError.code) {
            return ClusterEndpointProbeResult(
                reachable: false, detail: error.localizedDescription,
                failure: .urlCannotBeUsed)
        }
        if let urlError = error as? URLError, let what = answeredCodes[urlError.code] {
            return ClusterEndpointProbeResult(
                reachable: false, detail: "\(what): \(error.localizedDescription)",
                failure: .answeredAsSomethingElse)
        }
        return ClusterEndpointProbeResult(
            reachable: false, detail: error.localizedDescription,
            failure: .mayChangeByWaiting)
    }

    /// The transport's errors for something that did answer, and that is not
    /// an HTTP server in working order at this path, each with what it is.
    /// Waiting changes none of them, and none is about the URL as it is
    /// written: the host was found and the connection was made. They are
    /// sorted as something else that answered, so the repair is to find out
    /// what answers at the endpoint.
    static let answeredCodes: [URLError.Code: String] = [
        .cannotParseResponse: "an answer that is not HTTP",
        .badServerResponse: "an answer that is not HTTP",
        .httpTooManyRedirects: "a redirect that does not end",
        .redirectToNonExistentLocation: "a redirect that leads nowhere",
        .userAuthenticationRequired: "an answer that asks for a sign-in",
    ]

    /// The transport's errors that are about the URL, and that waiting does
    /// not change: the host name, the secure connection and its certificates,
    /// and a URL that cannot be loaded at all.
    static let urlCodes: Set<URLError.Code> = [
        .cannotFindHost, .dnsLookupFailed,
        .secureConnectionFailed, .serverCertificateHasBadDate,
        .serverCertificateUntrusted, .serverCertificateHasUnknownRoot,
        .serverCertificateNotYetValid, .clientCertificateRejected,
        .clientCertificateRequired, .appTransportSecurityRequiresSecureConnection,
        .badURL, .unsupportedURL,
    ]

    /// The `detail` of a body that is the engine's own way of refusing: a
    /// JSON object whose `detail` is a string, and nothing else. Nil for any
    /// other body (a gateway's page, another service's JSON).
    static func enginesOwnDetail(inBody body: String) -> String? {
        guard let object = try? JSONSerialization.jsonObject(with: Data(body.utf8))
                as? [String: Any],
            object.count == 1, let detail = object["detail"] as? String
        else { return nil }
        return detail
    }

    /// The most of an answer's body that a detail quotes.
    static let quotedBodyLimit = 200

    /// What the body of an HTTP answer adds to its status, on one line: the
    /// body with each run of white space made one space, cut to a length a
    /// person can read. Nil for an empty body. Nil too for a body that is
    /// not to be quoted: one that holds the token the probe sent, one with
    /// the shape of a credential, and one that holds a `NAME=` whose name
    /// looks like a secret. The detail goes into a message, and a message
    /// goes into an envelope, a record, and a log.
    ///
    /// In the engine's own detail (`enginesOwnDetail`) the third test passes
    /// over one kind of name: a setting of the engine's own that is not a
    /// secret's (`isAnEngineSettingThatIsNotASecret`). The engine names its
    /// settings there to say what to set: its 403 for a peer that is not on
    /// loopback names `STEERLAB_AUTH_MODE=none`, and that sentence is what
    /// says what the refusal is. Every other name keeps the test there.
    /// The shape of that detail is also every FastAPI application's, and a
    /// `DB_PASSWORD=` in another application's detail is not to be quoted.
    /// The first two tests apply to every body.
    static func said(
        inBody body: String, token: String? = nil, isTheEnginesOwnDetail: Bool = false
    ) -> String? {
        if let token, !token.isEmpty, body.contains(token) { return nil }
        let line = body.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        guard !line.isEmpty, !ClusterEnvironmentRenderer.looksLikeCredential(line)
        else { return nil }
        var remaining = line.startIndex..<line.endIndex
        while let match = line.range(
            of: #"[A-Za-z_][A-Za-z0-9_]*="#, options: .regularExpression, range: remaining)
        {
            let name = String(line[match].dropLast())
            if ClusterEnvironmentRenderer.isSecretLikeName(name),
                !(isTheEnginesOwnDetail && isAnEngineSettingThatIsNotASecret(name))
            {
                return nil
            }
            remaining = match.upperBound..<line.endIndex
        }
        return line.count > quotedBodyLimit
            ? String(line.prefix(quotedBodyLimit)) + "…" : line
    }

    /// Whether `name` is one of the engine's own settings, all of which begin
    /// `STEERLAB_`, and is not a secret's name by the precise rule a site
    /// profile's exports are refused by (`secretWord(inDeclaredName:)`).
    /// `STEERLAB_AUTH_MODE` is one. `STEERLAB_AUTH_TOKEN` is not, and neither
    /// is a name that only holds the prefix (`MY_STEERLAB_AUTH_MODE`).
    static func isAnEngineSettingThatIsNotASecret(_ name: String) -> Bool {
        name.hasPrefix("STEERLAB_")
            && ClusterEnvironmentRenderer.secretWord(inDeclaredName: name) == nil
    }
}

/// The Keychain seam. Values enter and leave ONLY through this protocol, so
/// the lifecycle's "no secret ever reaches a record" property is testable with
/// a fake that holds a known token.
public protocol ClusterSecretStore: Sendable {
    /// Reads the SECRET. Only for callers that will actually authenticate with
    /// it — on the real Keychain this is an ACL-gated access that can put up a
    /// system password prompt (see `ClusterTokenStore.presence`).
    func token(forKey key: String) -> String?
    /// Answers "is a token stored?" WITHOUT reading it, so presence claims —
    /// every envelope's `tokenAvailable` on a read-only listing verb — cannot
    /// block an unattended agent on a keychain prompt. Deliberately has no
    /// default implementation: a conformer that forwards to `token(forKey:)`
    /// rebuilds exactly the bug this seam exists to prevent, so every
    /// conformer must say so explicitly.
    func hasToken(forKey key: String) -> Bool
    func store(_ token: String, forKey key: String) throws
    func removeToken(forKey key: String)
}

/// The dev-checkout default (plan §0.2): the app and CLI run unsigned from one
/// user account, so same-user Keychain access suffices. There is deliberately
/// no plaintext fallback.
public struct KeychainClusterSecretStore: ClusterSecretStore {
    public init() {}

    public func token(forKey key: String) -> String? {
        ClusterTokenStore.load(key: key)
    }

    public func hasToken(forKey key: String) -> Bool {
        ClusterTokenStore.presence(key: key)
    }

    public func store(_ token: String, forKey key: String) throws {
        try ClusterTokenStore.save(token, key: key)
    }

    public func removeToken(forKey key: String) {
        ClusterTokenStore.delete(key: key)
    }
}

/// Opening the visible authentication Terminal. The CLI may open it; it may
/// never read it, type into it, or select a Duo option (plan §4.1).
public protocol ClusterAuthenticationLauncher: Sendable {
    func authenticationCommand(for site: ClusterSiteProfile) -> String?
    /// True when a Terminal window was opened.
    func openAuthenticationTerminal(for site: ClusterSiteProfile) async -> Bool
}

public struct TerminalAuthenticationLauncher: ClusterAuthenticationLauncher {
    public init() {}

    public func authenticationCommand(for site: ClusterSiteProfile) -> String? {
        ClusterTunnel.authenticationCommand(for: site)
    }

    public func openAuthenticationTerminal(for site: ClusterSiteProfile) async -> Bool {
        guard let command = ClusterTunnel.authenticationCommand(for: site) else {
            return false
        }
        do {
            let url = try ClusterTunnel.writeAuthCommandFile(
                command: command, siteName: site.name)
            #if canImport(AppKit)
            return await MainActor.run { NSWorkspace.shared.open(url) }
            #else
            _ = url
            return false
            #endif
        } catch {
            return false
        }
    }
}

// MARK: - Configuration

/// Everything the provisioning steps need beyond the site profile — the
/// wizard's editable fields, as plain data an operation record can stamp.
public struct ClusterProvisioningConfiguration: Codable, Sendable, Equatable {
    /// Local payload root the server bundle is pushed FROM.
    public var localPayloadPath: String
    /// Remote bundle root containing `Server/` (bootstrap's `--repo`).
    public var remoteRepoPath: String
    public var envPrefix: String
    public var pythonVersion: String
    public var bootstrapExecutionTarget: BootstrapExecutionTarget
    public var bootstrapJobPartition: String
    public var bootstrapJobCPUs: Int
    public var bootstrapJobMemory: String
    public var bootstrapJobWalltime: String
    /// Some sites ship a wrapper instead of raw `squeue`.
    public var squeueCommand: String
    /// Plan a replacement of the environment file already on the site with
    /// the profile's render (public issue #18; `cluster bootstrap plan
    /// --replace-env-file`, and the wizard's toggle). Off — always, unless
    /// asked — an existing file is kept. Part of the plan hash, together with
    /// the installed file's digest as the plan saw it.
    public var replaceEnvironmentFile: Bool
    public var bootstrapHello: Bool
    /// The environment file the validate and controller steps source. The
    /// bootstrap report names it once bootstrap has run; before that it is
    /// the script's own default. Deliberately NOT part of the plan hash — it
    /// is an output of bootstrap, not an input to it.
    public var bootstrapEnvFile: String
    /// **WP5 Step 7 — materialization. DEFAULT ON.**
    ///
    /// On (the default since Step 7): `bootstrapApply` pushes
    /// `ClusterEnvironmentRenderer.renderEnvFile`'s output to
    /// `ClusterProvisioner.renderedEnvironmentPath(for:)` and invokes bootstrap
    /// with `--env-file-from <that path> --env-file-sha256 <digest>`. The digest
    /// is part of the argv, hence part of the reviewed plan hash, so approving a
    /// plan approves the environment (audit §3.3, §6.4). The env file the
    /// cluster sources is then the SITE PROFILE's — including the facts
    /// `bootstrap.sh` never knew (archive root, purge window, GPU vocabulary,
    /// compute egress: audit a1–a7).
    ///
    /// The bytes do not change for an existing site: a schema-1 profile renders
    /// the renderer's `legacyV1` default set, which reproduces `bootstrap.sh`'s
    /// own constants (pinned by
    /// `ClusterEnvironmentRendererTests.v1MaximalRendersTheGoldenEnvFile`).
    /// What changes is WHERE they come from.
    ///
    /// Off: the historical argv, word for word, and `bootstrap.sh` writes its
    /// built-in fallback heredoc instead — values that are the script's
    /// defaults, not this site's declared facts. That is the manual path, and
    /// the plan transcript says so out loud.
    public var materializeEnvironmentFile: Bool

    public init(
        localPayloadPath: String = ClusterProvisioner.defaultLocalRepoPath(),
        remoteRepoPath: String = "~/steerlab",
        envPrefix: String = "",
        pythonVersion: String = "",
        bootstrapExecutionTarget: BootstrapExecutionTarget = .sshHost,
        bootstrapJobPartition: String = "",
        bootstrapJobCPUs: Int = 4,
        bootstrapJobMemory: String = "16G",
        bootstrapJobWalltime: String = "02:00:00",
        squeueCommand: String = "squeue",
        replaceEnvironmentFile: Bool = false,
        bootstrapHello: Bool = false,
        bootstrapEnvFile: String = ClusterProvisioningConfiguration.defaultEnvFile,
        materializeEnvironmentFile: Bool = true
    ) {
        self.localPayloadPath = localPayloadPath
        self.remoteRepoPath = remoteRepoPath
        self.envPrefix = envPrefix
        self.pythonVersion = pythonVersion
        self.bootstrapExecutionTarget = bootstrapExecutionTarget
        self.bootstrapJobPartition = bootstrapJobPartition
        self.bootstrapJobCPUs = bootstrapJobCPUs
        self.bootstrapJobMemory = bootstrapJobMemory
        self.bootstrapJobWalltime = bootstrapJobWalltime
        self.squeueCommand = squeueCommand
        self.replaceEnvironmentFile = replaceEnvironmentFile
        self.bootstrapHello = bootstrapHello
        self.bootstrapEnvFile = bootstrapEnvFile
        self.materializeEnvironmentFile = materializeEnvironmentFile
    }

    /// The wizard's own defaults for a site (Slurm sites bootstrap in a CPU
    /// job; everything else on the SSH host). Since WP5 Step 9 the setup job's
    /// RESOURCES come from the site too (`scheduler.setupJob`, audit c19) —
    /// they were wizard constants, so a site could describe its bootstrap job
    /// and be ignored.
    public static func defaults(for site: ClusterSiteProfile?) -> Self {
        let placement = ClusterProvisioner.bootstrapExecutionDefaults(for: site)
        var configuration = ClusterProvisioningConfiguration()
        configuration.bootstrapExecutionTarget = placement.target
        configuration.bootstrapJobPartition = placement.partition
        if let site, case .slurm(let slurm) = site.scheduler {
            let setup = ClusterProvisioner.setupJobDefaults(for: slurm)
            configuration.bootstrapJobCPUs = setup.cpus
            configuration.bootstrapJobMemory = setup.memory
            configuration.bootstrapJobWalltime = setup.walltime
        }
        return configuration
    }

    /// Env file / prefix the validate and controller steps source. The
    /// bootstrap report supplies them when one is at hand; otherwise the
    /// script's own default.
    public static let defaultEnvFile = "~/steerlab-cluster.env"
}

// MARK: - Outcomes

/// The common shape of a completed operation: did it work, what to say about
/// it, and the transcript (redacted by construction — no operation here ever
/// puts a secret on a command line).
public struct ClusterOperationOutcome: Sendable, Equatable {
    public var succeeded: Bool
    public var message: String
    public var transcript: [String]
    public var exitCode: Int32
    /// The step did not apply here (direct transport, wrong topology). Kept
    /// distinct from success so the wizard can stamp it LOUDLY — a skip is
    /// never silent.
    public var wasSkipped: Bool
    /// What a successful `push` DEPLOYED, for the caller to record as the
    /// site's per-machine deploy intent. Nil on every other operation, and on
    /// a push whose payload names no revision at all.
    public var deployed: ClusterProvisioningOperations.ClusterDeployIntent?
    /// A refusal that has its own NAME: the stable code a caller matches on,
    /// and the repair to carry out. Nil for an ordinary failure, which the
    /// caller codes by the step that failed.
    public var failureCode: String?
    public var repairAction: String?

    public init(
        succeeded: Bool, message: String, transcript: [String] = [],
        exitCode: Int32 = 0, wasSkipped: Bool = false,
        failureCode: String? = nil, repairAction: String? = nil
    ) {
        self.succeeded = succeeded
        self.message = message
        self.transcript = transcript
        self.exitCode = exitCode
        self.wasSkipped = wasSkipped
        self.failureCode = failureCode
        self.repairAction = repairAction
    }

    public static func skipped(_ reason: String) -> Self {
        ClusterOperationOutcome(succeeded: true, message: reason, wasSkipped: true)
    }
}

public struct ClusterBootstrapPlanOutcome: Sendable, Equatable {
    /// Canonical hash of the reviewed plan. Nil when the dry run did not
    /// produce a machine-readable plan — there is then nothing to approve.
    public var planHash: String?
    public var report: BootstrapReport?
    public var outcome: ClusterOperationOutcome
    /// The installed environment file against the profile's render, and what
    /// this plan will do to it (public issue #18). Nil on direct transport.
    public var environmentFile: ClusterEnvironmentFileReport?
    /// The installed file's digest (or `absent`) this plan was made against —
    /// set only for a plan that REPLACES the file. The plan hash covers it,
    /// and the apply must be given it back.
    public var expectedInstalledEnvironment: String?

    public init(
        planHash: String?, report: BootstrapReport?, outcome: ClusterOperationOutcome,
        environmentFile: ClusterEnvironmentFileReport? = nil,
        expectedInstalledEnvironment: String? = nil
    ) {
        self.planHash = planHash
        self.report = report
        self.outcome = outcome
        self.environmentFile = environmentFile
        self.expectedInstalledEnvironment = expectedInstalledEnvironment
    }
}

/// What `submit-bootstrap-job.sh` said when it returned from submitting.
///
/// The helper prints these markers immediately after `sbatch` and then EXITS
/// (review finding 5, 2026-08-13) — the job id reaches us before anything can
/// be interrupted, which is exactly what the old streaming wait could lose.
public struct ClusterBootstrapSubmission: Sendable, Equatable {
    public var jobID: String
    public var statusFile: String?
    /// The helper found a bootstrap job already in flight for this workspace
    /// and attached to it instead of queueing a second one.
    public var adopted: Bool

    public init(jobID: String, statusFile: String? = nil, adopted: Bool = false) {
        self.jobID = jobID
        self.statusFile = statusFile
        self.adopted = adopted
    }

    static func value(ofMarker marker: String, in lines: [String]) -> String? {
        let prefix = marker + "="
        return lines.last { $0.hasPrefix(prefix) }
            .map { String($0.dropFirst(prefix.count)) }
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .flatMap { $0.isEmpty ? nil : $0 }
    }

    public static func parse(lines: [String]) -> ClusterBootstrapSubmission? {
        guard let jobID = value(ofMarker: "STEERLAB_BOOTSTRAP_JOB_ID", in: lines)
        else { return nil }
        return ClusterBootstrapSubmission(
            jobID: jobID,
            statusFile: value(ofMarker: "STEERLAB_BOOTSTRAP_STATUS_FILE", in: lines),
            adopted: value(ofMarker: "STEERLAB_BOOTSTRAP_ADOPT", in: lines) != nil)
    }
}

/// One reading of a submitted bootstrap job, from the helper's `--status`
/// mode. Each reading is a separate short-lived command, so an interrupted
/// poll loop costs nothing but the poll.
public enum ClusterBootstrapJobVerdict: Sendable, Equatable {
    case pending(state: String?)
    case running(state: String?)
    /// The job wrote a status record. `exitCode == 0` is a successful
    /// bootstrap.
    case completed(exitCode: Int)
    /// The job left the queue without writing a status record.
    case vanished(state: String?)
    /// The status could not be read. NEVER treated as death — an unproven
    /// death never licenses a resubmit.
    case unknown(reason: String)

    /// Whether this verdict ends the poll. `unknown` deliberately does not.
    public var isTerminal: Bool {
        switch self {
        case .completed, .vanished: true
        case .pending, .running, .unknown: false
        }
    }

    public var summary: String {
        switch self {
        case .pending(let state): "queued\(state.map { " (\($0))" } ?? "")"
        case .running(let state): "running\(state.map { " (\($0))" } ?? "")"
        case .completed(let code):
            code == 0 ? "completed successfully" : "completed with exit \(code)"
        case .vanished(let state):
            "left the queue without a status record"
                + (state.map { " (last state \($0))" } ?? "")
        case .unknown(let reason): "state unknown: \(reason)"
        }
    }

    /// Parse the helper's single verdict line:
    /// `STEERLAB_BOOTSTRAP_STATUS=<verdict> job=<id> [exit=N] [statusFile=…]
    /// [state=…]`. Later lines (the forwarded job log) cannot displace it.
    public static func parse(lines: [String]) -> ClusterBootstrapJobVerdict? {
        let marker = "STEERLAB_BOOTSTRAP_STATUS="
        guard let line = lines.last(where: {
            $0.trimmingCharacters(in: .whitespaces).hasPrefix(marker)
        }) else { return nil }
        let fields = line.trimmingCharacters(in: .whitespaces)
            .split(separator: " ")
            .map(String.init)
        guard let head = fields.first else { return nil }
        let verdict = String(head.dropFirst(marker.count))
        var values: [String: String] = [:]
        for field in fields.dropFirst() {
            let parts = field.split(separator: "=", maxSplits: 1).map(String.init)
            if parts.count == 2 { values[parts[0]] = parts[1] }
        }
        let state = values["state"]
        switch verdict {
        case "pending": return .pending(state: state)
        case "running": return .running(state: state)
        case "completed-ok": return .completed(exitCode: 0)
        case "vanished": return .vanished(state: state)
        case "unknown":
            return .unknown(reason: "the cluster could not read the job's state")
        default:
            let prefix = "completed-code-"
            guard verdict.hasPrefix(prefix),
                let code = Int(verdict.dropFirst(prefix.count))
            else { return nil }
            return .completed(exitCode: code)
        }
    }
}

public struct ClusterBootstrapApplyOutcome: Sendable, Equatable {
    public var jobID: String?
    public var report: BootstrapReport?
    public var outcome: ClusterOperationOutcome
    /// Where the job records its exit code, when a scheduler job carries it.
    /// Persisted with the job id so a later process can poll without
    /// re-deriving the path.
    public var statusFile: String?
    /// The apply attached to a job that was ALREADY in flight — either from
    /// this app's durable record or from the helper's own cluster-side
    /// breadcrumb — instead of submitting a second one.
    public var adopted: Bool = false
    /// The job is submitted and durably recorded but has not reached a
    /// verdict inside this invocation's poll budget. NOT a failure: running
    /// the step again resumes the same job.
    public var stillPending: Bool = false
    /// The last verdict the status probe returned, when there was a job.
    public var verdict: ClusterBootstrapJobVerdict?
    /// What became of the environment file, and — where it was kept and
    /// differs — how (public issue #18). Nil while the job is still pending,
    /// on direct transport, and when the run never reported.
    public var environmentFile: ClusterEnvironmentFileReport?
    /// The job that was followed is one the SITE had in flight and this Mac
    /// had no record of submitting (now, or when it was first adopted). What
    /// plan it was submitted for is not known here, so its result is that
    /// job's and the message says so; it is recorded with no plan hash.
    public var adoptedFromSite: Bool = false
    /// The job that was followed was submitted for the plan hash supplied,
    /// and that plan is not the one the site's profile and the caller's
    /// settings give now. Its result is that job's, and the message says so.
    public var followedEarlierPlan: Bool = false
}

public struct ClusterValidateOutcome: Sendable, Equatable {
    public var observation: ClusterProfileValidationObservation
    public var lines: [ProfileValidateLine]
    public var outcome: ClusterOperationOutcome
}

public struct ClusterControllerStartOutcome: Sendable, Equatable {
    public var jobID: String?
    public var outcome: ClusterOperationOutcome
}

/// What `cluster controller adopt` learned about a hand-started job.
///
/// `verified` is the ONLY thing that licenses recording the job id. Everything
/// else is reported so the refusal names the layer that failed.
public struct ClusterControllerAdoptionOutcome: Sendable, Equatable {
    public var jobID: String
    public var verified: Bool
    /// Nil when verification passed.
    public var refusalReason: String?
    public var controller: ClusterControllerObservation
    /// The queue's reason word for the job (`carriedReason`), where the
    /// queue showed the job and gave one.
    public var queueReason: String? = nil
    public var daemonHost: ClusterDaemonHostObservation
    /// What the endpoint said, when there was one to ask. Nil means no forward
    /// is up yet — which is not a failure, just nothing to prove there.
    public var serverHTTP: ClusterServerHTTPObservation?
    public var outcome: ClusterOperationOutcome
    /// The scheduler and the host record vouch for the job, and the refusal
    /// is for what answers at the endpoint. The repair is then to look
    /// there, and not at the job.
    public var refusedAtTheEndpoint: Bool = false
}

/// What the token import did. There is no case that carries the token.
public enum ClusterTokenImportOutcome: Sendable, Equatable {
    case imported
    case alreadyPresent
    /// The token could not be read from the site: there is none there yet,
    /// or there is no session to read it over. Nothing was attempted here.
    case unavailable(reason: String)
    /// The token was read from the site and this Mac's secret store did not
    /// take it. That is a failure of the import, and not a token that is not
    /// there yet.
    case notStored(reason: String)

    public var succeeded: Bool {
        switch self {
        case .imported, .alreadyPresent: true
        case .unavailable, .notStored: false
        }
    }
}

// MARK: - What a failed command said

/// The words a failure's message takes from the command that failed. A
/// message that gives an exit code and a guess at the cause ("rsync exited
/// 23", and a question about the ControlMaster) leaves out the one thing
/// the command said for itself, which is in its output.
enum ClusterCommandWords {

    /// The exit code `ssh` gives for a failure of its own: the connection
    /// could not be made, or it was lost. Every remote command here runs
    /// through `ssh`, so a step that ends with it most likely did not fail on
    /// the site. Not certainly: `ssh` also ends with 255 when a live master
    /// refuses a forward or a session, and a remote command can end with 255
    /// of its own. So the words say "most likely", and the repair says what
    /// to do where the session turns out to be alive.
    static let sshOwnExitCode: Int32 = 255

    /// What the message of such a step says.
    static let sessionLost =
        "The SSH session to the site was lost, most likely: 255 is the exit code ssh "
        + "gives for a failure of its own."

    /// The most of one output line that a message quotes.
    static let quotedLineLimit = 240

    /// What is said in place of a line that has the shape of a credential.
    static let lineNotQuoted =
        "Its last line of output is not quoted, because it has the shape of a credential."

    /// Whether `exitCode` says that the SSH session was lost.
    static func sessionWasLost(_ exitCode: Int32) -> Bool { exitCode == sshOwnExitCode }

    /// The last line of `lines` that says anything, trimmed, and cut to a
    /// length a person can read. Nil when the command printed nothing.
    static func lastLine(of lines: [String]) -> String? {
        lastWholeLine(of: lines).map(cut)
    }

    /// The same line, whole. The test for the shape of a credential is made
    /// on this, before the cut: a token that the cut divides would otherwise
    /// be quoted in part.
    static func lastWholeLine(of lines: [String]) -> String? {
        lines.lazy
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .last { !$0.isEmpty }
    }

    /// `line`, cut to the length a message quotes.
    static func cut(_ line: String) -> String {
        line.count > quotedLineLimit ? String(line.prefix(quotedLineLimit)) + "…" : line
    }

    /// `sentence` after `message`, with a full stop between them where the
    /// message does not end with one.
    static func appending(_ sentence: String, to message: String) -> String {
        let closed = message.hasSuffix(".") || message.hasSuffix("?")
        return message + (closed ? " " : ". ") + sentence
    }

    /// `message`, then that the session was lost where `exitCode` says so,
    /// then how the command's output ended. The message's own words are kept
    /// as they are. A line with the shape of a credential is not quoted: a
    /// message goes into an envelope, a record, and a log.
    static func describing(
        _ message: String, exitCode: Int32, lines: [String]
    ) -> String {
        var out = message
        if sessionWasLost(exitCode) { out = appending(sessionLost, to: out) }
        if let line = lastWholeLine(of: lines) {
            let shown = !ClusterEnvironmentRenderer.looksLikeCredential(line)
                && !ClusterEnvironmentRenderer.holdsSecretLikeAssignment(line)
            out = appending(
                shown ? "Its output ended: \(cut(line))" : lineNotQuoted, to: out)
        }
        return out
    }
}

// MARK: - Operations

/// The headless provisioning operations. A value type: hold one, call it from
/// anywhere, inject a scripted shell in tests.
public struct ClusterProvisioningOperations: Sendable {

    public let shell: any ClusterShellRunner
    public let secrets: any ClusterSecretStore
    /// Gap between bootstrap status probes. Each probe is its own short-lived
    /// command, so this is a cadence, not a held connection. Tests use `.zero`.
    public let bootstrapPollDelay: Duration
    /// How many probes one invocation makes before returning "still pending"
    /// with the job durably recorded. The default covers the helper's default
    /// two-hour setup walltime; exhausting it is not a failure.
    public let bootstrapPollLimit: Int

    public init(
        shell: any ClusterShellRunner,
        secrets: any ClusterSecretStore = KeychainClusterSecretStore(),
        bootstrapPollDelay: Duration = .seconds(15),
        bootstrapPollLimit: Int = 480
    ) {
        self.shell = shell
        self.secrets = secrets
        self.bootstrapPollDelay = bootstrapPollDelay
        self.bootstrapPollLimit = bootstrapPollLimit
    }

    /// Where bootstrap writes the server's API token. Read over the
    /// authenticated ControlMaster straight into the secret store.
    public static let remoteTokenPath = "~/.steerlab-token"

    // MARK: Authenticate (observation only — the human owns the credential)

    /// `ssh -O check`, then one cheap REAL command through the master. This
    /// is the ENTIRE extent of the lifecycle's involvement in authentication.
    ///
    /// The second probe is load-bearing: a master that survives a network
    /// change (observed live 2026-08-12) keeps answering `-O check` from its
    /// local socket while every actual command fails — and an "alive" answer
    /// here licenses the whole remote probe cascade. Only an executed command
    /// proves the mux still carries sessions.
    public func checkControlMaster(
        site: ClusterSiteProfile
    ) async -> ClusterControlMasterObservation {
        guard case .ssh(let host, _, _, _) = site.transport else { return .notApplicable }
        let trimmed = host.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return .absent }
        let result = await shell.run(ClusterProvisioner.masterCheckArgv(host: trimmed))
        guard result.succeeded else {
            // 255 is ssh's own "could not talk to the master" — the socket may
            // exist but be wedged; anything else means no master at all.
            return result.exitCode == 255
                && result.text.localizedCaseInsensitiveContains("control")
                ? .unresponsive : .absent
        }
        let command = await shell.run(
            ClusterProvisioner.masterCommandProbeArgv(host: trimmed))
        return command.succeeded ? .alive : .unresponsive
    }

    // MARK: Deployment identity (§7.8)

    /// The local payload's identity: its deployment manifest's content hash,
    /// or nil for a plain dev checkout (which has no manifest and therefore
    /// no reproducible identity — reported honestly, never faked).
    public static func localDeploymentIdentity(payloadRoot: String) -> String? {
        let url = URL(filePath: payloadRoot)
            .appending(component: ClusterProvisioner.deploymentManifestFileName)
        guard let data = try? Data(contentsOf: url) else { return nil }
        return ClusterSupportPaths.sha256Hex(data)
    }

    /// The local payload's own name for itself: the `sourceRevision` its
    /// deployment manifest was stamped with at packaging time. Nil for a dev
    /// checkout (no manifest) and for a payload built outside a git checkout
    /// (the stamp is omitted rather than invented).
    ///
    /// This is the identity `cluster status` prints beside the deployed one,
    /// so a reader can see WHICH two things `payload: current` compares.
    public static func localPayloadRevision(payloadRoot: String) -> String? {
        let url = URL(filePath: payloadRoot)
            .appending(component: ClusterProvisioner.deploymentManifestFileName)
        guard let manifest = try? ResourceManifest.load(from: url) else { return nil }
        guard let revision = manifest.sourceRevision, !revision.isEmpty else {
            return nil
        }
        return revision
    }

    /// The same field read out of a manifest's BYTES — used for the copy the
    /// cluster answered with, which never lands on this disk.
    static func payloadRevision(inManifestText text: String) -> String? {
        guard
            let manifest = try? JSONDecoder().decode(
                ResourceManifest.self, from: Data(text.utf8)),
            let revision = manifest.sourceRevision, !revision.isEmpty
        else { return nil }
        return revision
    }

    /// The python package's path relative to the payload root — where the
    /// engine's `BUILD_COMMIT` stamp lives (`build_identity.py` reads it as
    /// the deployed build identity). Nil when the payload holds no package.
    static func packageSubpath(payloadRoot: String) -> String? {
        for candidate in ["Server/steerlab_server", "steerlab_server"]
        where FileManager.default.fileExists(
            atPath: URL(filePath: payloadRoot)
                .appending(path: candidate).path)
        {
            return candidate
        }
        return nil
    }

    /// A DEV checkout's payload identity: `<sha8>` of the checkout's HEAD,
    /// `-dirty` when the pushed subtree has uncommitted changes — the same
    /// vocabulary `build_identity.py` speaks, because the remote
    /// `BUILD_COMMIT` stamp is both the engine's build identity and the
    /// deployed-payload marker this identity is compared against. Nil when
    /// the payload root is not a git checkout (then nothing can be proven,
    /// and the observation stays honestly unknown).
    ///
    /// Dirty payloads compare loosely (two different dirts share a stamp);
    /// the `-dirty` suffix is the warning label, per plan §7.8: "a dirty
    /// development payload must be identified honestly."
    func devPayloadStamp(payloadRoot: String) async -> String? {
        let head = await shell.run(
            ["/usr/bin/git", "-C", payloadRoot, "rev-parse", "--short=8", "HEAD"])
        guard head.succeeded else { return nil }
        let sha = head.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !sha.isEmpty else { return nil }
        // Dirty is scoped to what the push actually ships (the server
        // subtree), mirroring build_identity.py's own scoping — an edited
        // SwiftUI view must not mark the PYTHON payload dirty.
        let scope = Self.packageSubpath(payloadRoot: payloadRoot)
            .map { $0.hasPrefix("Server/") ? "Server" : $0 } ?? "."
        let status = await shell.run(
            ["/usr/bin/git", "-C", payloadRoot, "status", "--porcelain",
             "--", scope])
        let dirty = status.succeeded
            && !status.text.trimmingCharacters(in: .whitespacesAndNewlines)
                .isEmpty
        return dirty ? sha + "-dirty" : sha
    }

    /// The identity a push STAMPS as `BUILD_COMMIT`, for any payload shape.
    ///
    /// Git first (a dev checkout, where `-dirty` is the warning label), then
    /// the payload's own `deployment-manifest.json` `sourceRevision`. The
    /// second source is what a `cluster push --payload <dir>` deploy has: a
    /// generated payload is not a checkout, so the git probe finds nothing and
    /// the push used to skip the stamp entirely ("no git identity to stamp"),
    /// leaving the deployed engine to record runs with no build identity — on
    /// the exact route the contract documents. The manifest is not a guess: it
    /// is the payload's own statement of which revision built it.
    func payloadBuildStamp(payloadRoot: String) async -> String? {
        if let git = await devPayloadStamp(payloadRoot: payloadRoot) { return git }
        return Self.localPayloadRevision(payloadRoot: payloadRoot)
    }

    /// The remote path of the engine's `BUILD_COMMIT` stamp for this
    /// configuration, or nil when the local payload carries no package (there
    /// is then nothing to stamp or compare).
    func remoteBuildCommitPath(
        configuration: ClusterProvisioningConfiguration
    ) -> String? {
        let localPath = configuration.localPayloadPath
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let subpath = Self.packageSubpath(payloadRoot: localPath) else {
            return nil
        }
        return configuration.remoteRepoPath + "/" + subpath + "/BUILD_COMMIT"
    }

    /// What this machine last deployed to a site — the recorded deploy INTENT
    /// the staleness comparison prefers over the app bundle's own identity.
    ///
    /// Read from the per-machine runtime cache by the caller and passed in, the
    /// same way the durably recorded controller job id is: these operations
    /// stay a pure value type over a shell.
    public struct ClusterDeployIntent: Sendable, Equatable {
        /// `sourceRevision` of the payload that was pushed (manifest form).
        public var payloadRevision: String?
        /// The `BUILD_COMMIT` that push stamped (dev/no-manifest form).
        public var buildStamp: String?

        public init(payloadRevision: String? = nil, buildStamp: String? = nil) {
            self.payloadRevision = payloadRevision
            self.buildStamp = buildStamp
        }

        public var isEmpty: Bool {
            (payloadRevision?.isEmpty ?? true) && (buildStamp?.isEmpty ?? true)
        }
    }

    /// Compare the deployed payload against what this machine INTENDED to
    /// deploy — falling back to the app bundle's payload only for a site this
    /// machine has never pushed to.
    ///
    /// The fallback is the whole of what this check used to be, and it is
    /// direction-blind: it asks "was the deployed engine built from the binary
    /// I am running?", which is false both when the engine is OLDER than the
    /// bundle (a push is genuinely wanted) and when it is NEWER (deployed from
    /// a generated payload, per the documented route — nothing is wrong). On
    /// 2026-08-24 that made `ensure --target connected` and `connect` refuse on
    /// the happy path and recommend a flag that would have replaced a
    /// just-deployed engine with an older one. Neither revision can be ordered
    /// against the other (two identities, no shared repository to ask), so the
    /// answer is not a comparison to invent — it is a fact to record, at push
    /// time, and read back here.
    public func observePayload(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        intent: ClusterDeployIntent = ClusterDeployIntent()
    ) async -> ClusterPayloadObservation {
        guard site.isSSHTransport else { return .notApplicable }
        let localPath = configuration.localPayloadPath
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !localPath.isEmpty else {
            return .unknown(reason: "no local server payload is configured")
        }
        let remoteManifest = configuration.remoteRepoPath
            + "/" + ClusterProvisioner.deploymentManifestFileName
        let argv = ClusterProvisioner.sshRemoteArgv(
            site: site, remoteWords: ["cat", remoteManifest])
        guard !argv.isEmpty else {
            return .unknown(reason: "site has no SSH host configured")
        }
        let result = await shell.run(argv)
        guard let local = Self.localDeploymentIdentity(payloadRoot: localPath) else {
            // A development checkout has no manifest — compare git identity
            // against the deployed BUILD_COMMIT stamp instead (the stamp a
            // successful push writes). Without this, a dev checkout could
            // never prove currency and `ensure --target connected` was
            // unreachable without pushing on EVERY invocation (found live,
            // 2026-08-11 shakedown).
            return await observeDevPayload(
                site: site, configuration: configuration,
                payloadRoot: localPath, intent: intent)
        }
        guard result.succeeded, !result.text.isEmpty else {
            return .absent
        }
        let remote = ClusterSupportPaths.sha256Hex(Data(result.text.utf8))
        let localRevision = Self.localPayloadRevision(payloadRoot: localPath)
        guard remote != local else {
            return .current(deploymentHash: local, localIdentity: localRevision)
        }
        // Name both sides. "does not match the local one" leaves the reader to
        // guess which local one — and the answer (the app bundle's payload,
        // never the checkout) is exactly what gets misread.
        let deployedRevision = Self.payloadRevision(inManifestText: result.text)
        let deployed = deployedRevision ?? ClusterProvisioner.shortDigest(remote)
        let mine = localRevision ?? ClusterProvisioner.shortDigest(local)
        // The deployed engine IS what this machine last pushed: current, and
        // no push is offered. The bundle's identity is still printed — a
        // reader must be able to see that the two differ and why that is fine.
        if let pushed = intent.payloadRevision, !pushed.isEmpty,
            let deployedRevision, deployedRevision == pushed
        {
            var detail = "deployed \(deployed) = last pushed; app bundle \(mine)"
            if deployed != mine {
                detail += " — " + Self.engineLagConsequence
            }
            return .current(
                deploymentHash: remote, localIdentity: localRevision,
                detail: detail)
        }
        return .stale(reason: Self.forwardSkewReason(
            deployed: deployed, bundle: mine,
            lastPushed: intent.payloadRevision))
    }

    /// The staleness sentence, which must state the CONSEQUENCE rather than
    /// the symmetric fact.
    ///
    /// "deployed X does not match the local payload Y — re-run with
    /// `--allow-push`" reads as a repair in either direction. It is one only
    /// when the deployed engine is older; when it is newer, following it
    /// replaces a good engine with an old one. The message therefore says what
    /// pushing WOULD DO, and names the last push from this machine when there
    /// was one (a deployed engine matching neither is a third machine's, or a
    /// hand deploy).
    static func forwardSkewReason(
        deployed: String, bundle: String, lastPushed: String?,
        localLabel: String = "this app bundle"
    ) -> String {
        var reason = "deployed \(deployed) was not produced by \(localLabel) "
            + "(\(bundle))"
        if let lastPushed, !lastPushed.isEmpty {
            reason += ", and does not match the payload this Mac last pushed "
                + "(\(lastPushed))"
        }
        return reason + " — pushing will REPLACE deployed \(deployed) with "
            + "the bundle's \(bundle)"
    }

    /// The forward-lag ADVISORY's consequence clause (2026-08-27 field
    /// incident: `payload: current` read clean all day while the deployed
    /// engine trailed the app bundle by 8 commits of engine-side semantics,
    /// and six GPU sweeps ran on stale selection logic).
    ///
    /// The §8.1 answer stands: deployed == last pushed IS current, no push is
    /// offered, and no rollback ever will be. What "current" cannot say alone
    /// is that this build has moved on since that push — so the detail gains
    /// this sentence, a warning and never a state change. Ancestry between the
    /// two revisions is deliberately not claimed (the deployed sha may not
    /// exist in any repository on this Mac), so every use of the clause sits
    /// after a plain-inequality statement, never an "older than" one.
    static let engineLagConsequence =
        "server-side changes since that push are NOT running; "
        + "push a fresh payload if the study needs them"

    /// The submit-time twin of the status detail's warning, computed WITHOUT
    /// touching the cluster (a submit verb must not grow an SSH probe): the
    /// recorded deploy intent — what this Mac last pushed, the same record the
    /// currency gate trusts — against the local payload's own identity. Nil
    /// when either identity is unknowable, or when they agree: an advisory is
    /// never invented.
    ///
    /// The local identity is read the way the STATUS path reads it (review
    /// round 10, finding 4): the deployment manifest's `sourceRevision` first,
    /// and — when there is no manifest — the dev checkout's git stamp, via the
    /// very `devPayloadStamp` `observeDevPayload` calls. There is no second
    /// mechanism here. Without the fallback this advisory was structurally
    /// silent in developer mode, where `defaultLocalRepoPath()` resolves to
    /// the checkout itself and a checkout carries no manifest — that is, it
    /// was silent for exactly the payload shape of the 2026-08-27 stale-engine
    /// incident. Only the shell probe forces this to be async; a payload root
    /// that is neither a manifest nor a checkout still yields nil.
    public func engineLagAdvisory(
        intent: ClusterDeployIntent, bundlePayloadRoot: String
    ) async -> String? {
        let pushed = [intent.payloadRevision, intent.buildStamp]
            .compactMap { $0 }.first { !$0.isEmpty }
        guard let pushed else { return nil }
        var local = Self.localPayloadRevision(payloadRoot: bundlePayloadRoot)
        if local == nil {
            local = await devPayloadStamp(payloadRoot: bundlePayloadRoot)
        }
        guard let local, local != pushed else { return nil }
        return "the engine this Mac last pushed (\(pushed)) is not this "
            + "build's payload (\(local)) — " + Self.engineLagConsequence
    }

    /// Dev-checkout payload comparison: local git stamp vs the deployed
    /// `BUILD_COMMIT`. Every mismatch names both sides — "push to be sure"
    /// is only ever suggested about a payload we could actually read.
    private func observeDevPayload(
        site: ClusterSiteProfile,
        configuration: ClusterProvisioningConfiguration,
        payloadRoot: String,
        intent: ClusterDeployIntent = ClusterDeployIntent()
    ) async -> ClusterPayloadObservation {
        guard let local = await devPayloadStamp(payloadRoot: payloadRoot) else {
            return .unknown(
                reason: "the local payload is a development checkout with no "
                    + "deployment manifest and no readable git identity, so "
                    + "its identity cannot be proven")
        }
        guard let remotePath = remoteBuildCommitPath(
            configuration: configuration)
        else {
            return .unknown(
                reason: "the local payload carries no python package to stamp")
        }
        let argv = ClusterProvisioner.sshRemoteArgv(
            site: site, remoteWords: ["cat", remotePath])
        guard !argv.isEmpty else {
            return .unknown(reason: "site has no SSH host configured")
        }
        let result = await shell.run(argv)
        guard result.succeeded else {
            return .unknown(
                reason: "the deployed tree carries no BUILD_COMMIT stamp to "
                    + "compare — one push stamps it")
        }
        let remote = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !remote.isEmpty else {
            return .unknown(
                reason: "the deployed BUILD_COMMIT stamp is empty — one push "
                    + "restamps it")
        }
        if remote == local {
            return .current(deploymentHash: local, localIdentity: local)
        }
        // Same intent rule as the manifest path: a deployed stamp this machine
        // wrote is current, whatever the local checkout is sitting on now.
        if let pushed = intent.buildStamp, !pushed.isEmpty, remote == pushed {
            // remote != local here (the equal case returned above), so the
            // lag warning always applies.
            return .current(
                deploymentHash: remote, localIdentity: local,
                detail: "deployed \(remote) = last pushed; local payload "
                    + "\(local) — " + Self.engineLagConsequence)
        }
        return .stale(reason: Self.forwardSkewReason(
            deployed: remote, bundle: local, lastPushed: intent.buildStamp,
            localLabel: "the local development payload"))
    }

    // MARK: Push

    public func push(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration
    ) async -> ClusterOperationOutcome {
        let localPath = configuration.localPayloadPath
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !localPath.isEmpty else {
            let reason = (try? CodeResources.clusterPayload().path).map {
                "\($0) resolved but the local payload path is blank — set it"
            } ?? "no deployable server payload is available in this build"
            return ClusterOperationOutcome(succeeded: false, message: reason)
        }
        guard let argv = ClusterProvisioner.pushArgv(
            site: site, localRepoPath: localPath,
            remoteRepoPath: configuration.remoteRepoPath,
            includeDeploymentManifest: ClusterProvisioner.deploymentManifestExists(
                atPayloadRoot: localPath))
        else {
            return .skipped(
                "no SSH path to push over (direct transport or blank host) — "
                    + "place the server bundle on the box yourself")
        }
        // Verify the payload against its manifest BEFORE any bytes move, so a
        // drifted payload never reaches the cluster.
        if let failure = ClusterProvisioner.deploymentManifestFailure(
            atPayloadRoot: localPath)
        {
            return ClusterOperationOutcome(
                succeeded: false, message: failure, transcript: [failure])
        }
        let result = await shell.run(argv)
        var transcript = ["$ " + ClusterProvisioner.displayCommand(argv)] + result.lines
        guard result.succeeded else {
            // The exit code and a question say less than rsync did: its own
            // last line names the file or the folder it stopped at.
            return ClusterOperationOutcome(
                succeeded: false,
                message: ClusterCommandWords.describing(
                    "rsync exited \(result.exitCode) — is the ControlMaster still alive?",
                    exitCode: result.exitCode, lines: result.lines),
                transcript: transcript, exitCode: result.exitCode)
        }
        let hostLabel: String
        if case .ssh(let host, _, _, _) = site.transport {
            hostLabel = host.trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            hostLabel = "?"
        }

        // The push template's `--delete` removes remote files the payload
        // does not carry — including the BUILD_COMMIT stamp every deploy
        // must (re)write, or the engine records runs with no build identity
        // (the first live CLI push silently un-stamped the engine,
        // 2026-08-11 shakedown). Stamp in the same operation. The stamp is
        // also the deployed-payload marker `observePayload` compares dev
        // checkouts against, so a stamped push reads back `current`.
        var stampNote = ""
        var stampedIdentity: String?
        if let remotePath = remoteBuildCommitPath(configuration: configuration) {
            if let stamp = await payloadBuildStamp(payloadRoot: localPath) {
                // Both words are shell-safe by construction (a short git hex
                // stamp; a config path) and the path must stay UNQUOTED in
                // the far shell so a `~/` prefix still expands there.
                let stampArgv = ClusterProvisioner.sshRemoteArgv(
                    site: site,
                    remoteWords: ["sh", "-c",
                                  "printf %s \(stamp) > \(remotePath)"])
                let stamped = await shell.run(stampArgv)
                transcript.append(
                    "$ " + ClusterProvisioner.displayCommand(stampArgv))
                if stamped.succeeded {
                    stampNote = ", BUILD_COMMIT stamped \(stamp)"
                    stampedIdentity = stamp
                } else {
                    transcript.append(contentsOf: stamped.lines)
                    stampNote = " — WARNING: the BUILD_COMMIT stamp could not "
                        + "be written (exit \(stamped.exitCode)); the deployed "
                        + "engine has no build identity until it is"
                }
            } else {
                stampNote = " — note: no identity to stamp (the payload carries "
                    + "neither a deployment manifest nor a git checkout)"
            }
        }
        // A deploy ships a new controller-job TEMPLATE and leaves last week's
        // RENDERED child of it sitting in the metadata root, re-submittable by
        // hand — the gap that cost serverd 47564632 its successor
        // (open-issues §1 field report, 2026-08-20). This flow may write, so
        // it repairs rather than merely reporting: the rendered artifact is
        // brought back into step with the template that just landed. Nothing
        // is submitted, and a running controller is untouched (its successor
        // reads the file at USR1 time, which is the point).
        let renderNote = await refreshRenderedControllerScript(
            site: site, configuration: configuration, transcript: &transcript)
        var outcome = ClusterOperationOutcome(
            succeeded: true,
            message: "server bundle pushed to "
                + "\(hostLabel):\(configuration.remoteRepoPath)\(stampNote)"
                + renderNote + ". A running controller keeps its loaded code; this push does not restart it. Inspect cluster status, then arrange a reviewed restart when active work permits.",
            transcript: transcript)
        // What was deployed, for the caller to record as this site's intended
        // engine identity (see `ClusterDeployIntent`). Read from the payload
        // that landed and from the stamp that was written — never invented.
        outcome.deployed = ClusterDeployIntent(
            payloadRevision: Self.localPayloadRevision(payloadRoot: localPath),
            buildStamp: stampedIdentity)
        return outcome
    }

    /// Post-deploy repair of the rendered controller script. Returns the
    /// sentence to append to the push message (empty when there is nothing to
    /// say), and appends its own commands to the push transcript.
    ///
    /// It NEVER fails the push: a deploy that landed is a deploy that landed.
    /// A render that could not run becomes a WARNING naming the one re-render
    /// command, because the alternative — silence — is the failure mode this
    /// whole change exists to end.
    private func refreshRenderedControllerScript(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        transcript: inout [String]
    ) async -> String {
        guard site.topology == .daemonInJob, site.isSSHTransport else { return "" }
        let observed = await observeControllerScript(
            site: site, configuration: configuration)
        switch observed {
        case .current, .notApplicable:
            return ""
        case .absent:
            // Nothing rendered yet: `controller start` will render one. Not a
            // defect, and not this verb's business to pre-create.
            return ""
        case .unknown(let reason):
            transcript.append("controller script: \(reason)")
            return " — NOTE: the rendered controller script could not be "
                + "checked against the template just deployed (\(reason)); "
                + "re-render before the next controller cycle with "
                + "`\(ClusterProvisioner.renderControllerCommand(siteID: ""))`"
        case .stale(let reason):
            let envFile = ClusterLifecycleInspector.envFile(for: configuration)
            var prefix: String?
            if case .valid(_, let value) = await observeBootstrap(
                site: site, configuration: configuration, envFile: envFile)
            {
                prefix = value
            }
            let outcome = await controllerRender(
                site: site, configuration: configuration,
                envFile: envFile, prefix: prefix)
            transcript.append(contentsOf: outcome.transcript)
            guard outcome.succeeded else {
                return " — WARNING: the rendered controller script is STALE "
                    + "(\(reason)) and the automatic re-render failed "
                    + "(\(outcome.message)). A hand `sbatch` of it launches a "
                    + "controller that may not self-chain at walltime — "
                    + "re-render with "
                    + "`\(ClusterProvisioner.renderControllerCommand(siteID: ""))`"
            }
            return " — the stale rendered controller script was re-rendered "
                + "against the template just deployed (was: \(reason))"
        }
    }

    // MARK: Bootstrap (§7.9 — the dry-run-before-real gate, made durable)

    /// The canonical plan hash for a site + configuration. Any site, payload,
    /// root, resource, or command change invalidates it — it is a hash of the
    /// exact composed dry-run command PLUS the site profile's own hash.
    ///
    /// **WP5 §3.3 / §6.4:** under materialization (the default since Step 7)
    /// the composed command carries `--env-file-sha256 <digest of the rendered
    /// env file>`, so the rendered environment is INSIDE this hash and approving
    /// a plan approves the environment, not just the argv. A profile edit that
    /// only the ENVIRONMENT sees — a module list, an archive root — therefore
    /// invalidates the plan, which is the firewall working. With materialization
    /// off the flag is absent and this value is the pre-WP5 one.
    ///
    /// **Public issue #18:** a plan that REPLACES the installed environment
    /// file (`configuration.replaceEnvironmentFile`) also carries
    /// `--replace-env-file --expect-installed-env-sha256 <digest>`, so the
    /// hash covers the flag and the installed file's digest as the plan saw
    /// it. `expectedInstalledEnvironment` is that digest (or `absent`); it is
    /// ignored for a plan that keeps the file, whose result does not depend
    /// on what the file holds.
    public static func bootstrapPlanHash(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        expectedInstalledEnvironment: String? = nil
    ) -> String? {
        guard let argv = bootstrapArgv(
            site: site, configuration: configuration, dryRun: true,
            expectedInstalledEnvironment: expectedInstalledEnvironment)
        else { return nil }
        let profileHash = (try? site.encoded()).map(ClusterSupportPaths.sha256Hex) ?? ""
        let canonical = ([profileHash] + argv).joined(separator: "\u{1F}")
        return ClusterSupportPaths.sha256Hex(Data(canonical.utf8))
    }

    /// The rendered environment this configuration implies, or nil when
    /// materialization is off — the manual, no-profile path, on which
    /// `bootstrap.sh` falls back to its own built-in heredoc.
    static func renderedEnvironment(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration
    ) -> ClusterProvisioner.RenderedEnvironmentPlan? {
        guard configuration.materializeEnvironmentFile else { return nil }
        return ClusterProvisioner.renderedEnvironmentPlan(for: site)
    }

    static func bootstrapArgv(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        dryRun: Bool, forceNewJob: Bool = false,
        expectedInstalledEnvironment: String? = nil
    ) -> [String]? {
        ClusterProvisioner.bootstrapArgv(
            site: site,
            remoteRepoPath: configuration.remoteRepoPath,
            envPrefix: configuration.envPrefix,
            pythonVersion: configuration.pythonVersion,
            executionTarget: configuration.bootstrapExecutionTarget,
            jobPartition: configuration.bootstrapJobPartition,
            jobCPUs: configuration.bootstrapJobCPUs,
            jobMemory: configuration.bootstrapJobMemory,
            jobWalltime: configuration.bootstrapJobWalltime,
            squeueCommand: configuration.squeueCommand,
            replaceEnvironmentFile: configuration.replaceEnvironmentFile,
            hello: configuration.bootstrapHello,
            dryRun: dryRun,
            renderedEnvironment: renderedEnvironment(
                site: site, configuration: configuration),
            expectedInstalledEnvironment: expectedInstalledEnvironment,
            forceNewJob: forceNewJob)
    }

    // MARK: The installed environment file (public issue #18)

    /// Read the environment file installed on the site: its digest and its
    /// text, in memory. The text never leaves the caller — it is compared and
    /// dropped; see `observeEnvironmentFile`.
    func readInstalledEnvironmentFile(
        site: ClusterSiteProfile, envFile: String
    ) async -> ClusterInstalledEnvironmentFile {
        guard site.isSSHTransport else { return .notApplicable }
        let argv = ClusterProvisioner.sshRemoteArgv(
            site: site,
            remoteWords: [
                "bash", "-lc", ClusterEnvironmentFileComparison.readCommand(envFile: envFile),
            ])
        guard !argv.isEmpty else {
            return .unknown(reason: "site has no SSH host configured", cause: .connection)
        }
        // PRIVATELY: the file's lines may hold values nobody has masked yet,
        // so they are never teed into a transcript on screen.
        return ClusterEnvironmentFileComparison.installedFile(
            from: await shell.runPrivately(argv), envFile: envFile)
    }

    /// The installed environment file compared with the profile's render.
    /// Read-only, and total: a file that could not be read is `unknown` with
    /// the reason, never a guess. What comes back holds no unmasked value
    /// under a secret-like name and none of the file's other text.
    public func observeEnvironmentFile(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        envFile: String
    ) async -> ClusterEnvironmentFileReport {
        guard site.isSSHTransport else {
            return ClusterEnvironmentFileReport(state: .notApplicable, path: envFile)
        }
        guard let render = Self.renderedEnvironment(site: site, configuration: configuration)
        else {
            return ClusterEnvironmentFileReport(
                state: .notCompared, path: envFile,
                detail: "environment materialization is off, so there is no render to "
                    + "compare it with")
        }
        switch await readInstalledEnvironmentFile(site: site, envFile: envFile) {
        case .notApplicable:
            return ClusterEnvironmentFileReport(state: .notApplicable, path: envFile)
        case .absent(let linkTarget):
            return ClusterEnvironmentFileReport(
                state: .absent, path: envFile, renderSHA256: render.sha256,
                linkTarget: linkTarget)
        case .unknown(let reason, let cause):
            return ClusterEnvironmentFileReport(
                state: .unknown, path: envFile, renderSHA256: render.sha256, detail: reason,
                cause: cause)
        case .present(let text, let digest, let linkTarget):
            var compared = ClusterEnvironmentFileComparison.compare(
                installedText: text, installedSHA256: digest,
                renderedText: render.text, renderSHA256: render.sha256, path: envFile)
            compared.linkTarget = linkTarget
            return compared
        }
    }

    /// A plan that cannot be made, as an outcome: nothing ran, nothing changed.
    private static func refusedPlan(
        _ message: String, code: String, repair: String, exitCode: Int32,
        environmentFile: ClusterEnvironmentFileReport? = nil
    ) -> ClusterBootstrapPlanOutcome {
        ClusterBootstrapPlanOutcome(
            planHash: nil, report: nil,
            outcome: ClusterOperationOutcome(
                succeeded: false, message: message, exitCode: exitCode,
                failureCode: code, repairAction: repair),
            environmentFile: environmentFile)
    }

    /// Render + run the dry run. Returns the plan's hash so the caller can
    /// persist it: the review must survive process exit.
    ///
    /// **Public issue #18.** Before the dry run, the installed environment
    /// file is read and compared with the profile's render, so the plan says
    /// which of three holds — identical, differs and will be KEPT, differs and
    /// will be REPLACED — and, where it differs, shows the difference. A plan
    /// made with `replaceEnvironmentFile` records the installed file's digest
    /// and carries it in the composed command, so the hash a reviewer approves
    /// names the exact file that will be replaced.
    public func bootstrapPlan(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration
    ) async -> ClusterBootstrapPlanOutcome {
        guard Self.bootstrapArgv(site: site, configuration: configuration, dryRun: true) != nil
        else {
            return ClusterBootstrapPlanOutcome(
                planHash: nil, report: nil,
                outcome: .skipped(
                    "direct transport — run Server/scripts/bootstrap.sh on the box "
                        + "yourself"))
        }
        let envFile = ClusterLifecycleInspector.envFile(for: configuration)
        if configuration.replaceEnvironmentFile, !configuration.materializeEnvironmentFile {
            return Self.refusedPlan(
                "a replacement installs the profile's render, and environment "
                    + "materialization is off for this plan, so there is no render to "
                    + "replace the file with — nothing was planned",
                code: "environmentFileReplaceNeedsRender",
                repair: "plan again without --no-materialize-env",
                // A request in the wrong shape: two options that cannot both hold.
                exitCode: 64)
        }
        // The render must be something the site can SOURCE. An extra export
        // with an unclosed `$(` or quote renders a file `bash -n` refuses;
        // found here, at the plan, it costs nothing — found at the apply's
        // env-file step, conda and pip have already run.
        if let render = Self.renderedEnvironment(site: site, configuration: configuration),
            let problem = Self.shellSyntaxProblem(inRender: render.text)
        {
            return Self.refusedPlan(
                "the profile's rendered environment file is not valid shell, so the "
                    + "site could not source it (\(problem)) — nothing was planned",
                code: "environmentRenderInvalid",
                repair: "correct the profile — the usual cause is an "
                    + "environment.extraExports value with an unclosed `$(`, `${`, or "
                    + "quote; `steerlab-cli cluster preview --site <id>` prints the "
                    + "render — then plan again",
                exitCode: 64)
        }
        var environmentFile = await observeEnvironmentFile(
            site: site, configuration: configuration, envFile: envFile)
        // A symbolic link is never replaced: the file is kept by something
        // else. A plan that would put a file of its own in the link's place —
        // a replacement, or an install over a link whose target is gone — is
        // refused by name. A plan that KEEPS the file says that it is a link.
        if let linkTarget = environmentFile.linkTarget,
            environmentFile.state == .absent
                || (configuration.replaceEnvironmentFile && environmentFile.state == .differs),
            let refusal = Self.environmentFileRefusal(
                outcome: "isLink", envFile: envFile, installedDigest: nil,
                linkTarget: linkTarget, atPlan: true)
        {
            return Self.refusedPlan(
                refusal.message, code: refusal.code, repair: refusal.repair,
                exitCode: Self.planRefusalExitCode(refusal.code),
                environmentFile: environmentFile)
        }
        var expected: String?
        if configuration.replaceEnvironmentFile {
            guard let digest = environmentFile.plannedInstalledDigest else {
                // The repair follows from WHY it could not be read, not always
                // "check the SSH session".
                let code: String
                let repair: String
                switch environmentFile.cause {
                case .unreadable:
                    code = "environmentFileUnreadable"
                    repair = "make the file readable by this account on the site (or "
                        + "move it aside), then plan again"
                case .directory:
                    code = "environmentFileIsDirectory"
                    repair = "move the directory aside on the site, or pass --env-file "
                        + "with the path of a file, then plan again"
                case .noDigestTool:
                    code = "environmentFileUnverifiable"
                    repair = "make sha256sum, shasum, or openssl available on the "
                        + "account's login shell PATH at the site, then plan again"
                case .notIntact:
                    code = "environmentFileUnreadable"
                    repair = "plan again; if it repeats, check that the account's login "
                        + "profile prints nothing while a command runs, and that base64 "
                        + "or openssl is on its PATH at the site"
                case .connection, nil:
                    code = "environmentFileUnreadable"
                    repair = "check the SSH session with `steerlab-cli cluster auth "
                        + "status --site <id>`, then plan again"
                }
                return Self.refusedPlan(
                    "the environment file \(envFile) could not be read "
                        + "(\(environmentFile.detail ?? "not read")), so a replacement "
                        + "cannot be planned against it — nothing was planned",
                    code: code, repair: repair,
                    exitCode: Self.planRefusalExitCode(code),
                    environmentFile: environmentFile)
            }
            expected = digest
        }
        guard let argv = Self.bootstrapArgv(
            site: site, configuration: configuration, dryRun: true,
            expectedInstalledEnvironment: expected)
        else {
            return ClusterBootstrapPlanOutcome(
                planHash: nil, report: nil, outcome: .skipped("nothing to bootstrap"))
        }
        let result = await shell.run(argv)
        // Under materialization the plan a human approves must name the
        // environment it approves. The dry run itself prints the install step
        // (bootstrap.sh's `[envFile] install …`); this line names the digest so
        // it can be compared against `steerlab-cli cluster preview`, which
        // prints the same render's bytes and the same hash.
        //
        // WP5 Step 7: materialization is the default, so the interesting case
        // is now the OPT-OUT. A plan that will let `bootstrap.sh` synthesize
        // its own environment must say so — silently shipping the script's
        // fallback constants to a site whose profile declares otherwise is the
        // split-brain this step retired.
        let report = BootstrapReport.parse(fromTranscript: result.lines)
        var preamble: [String] = []
        if let plan = Self.renderedEnvironment(site: site, configuration: configuration) {
            preamble = [
                "bootstrap: materializing the site environment — \(plan.remotePath) "
                    + "(sha256 \(plan.sha256)) will be pushed at apply, and this digest is "
                    + "part of the plan hash below"
            ]
        } else {
            // Materialization is off, so the file was not read from here: what
            // the script will do to it is taken from the dry run's own report.
            // It does NOT say "write" for a file the script will keep.
            let lost = "This site's declared GPU vocabulary, purge window, archive root, "
                + "egress, and node staging will NOT reach the cluster. Re-plan without "
                + "--no-materialize-env to install the rendered profile instead."
            switch report?.envFileOutcome {
            case "kept":
                preamble = [
                    "bootstrap: WARNING — environment materialization is OFF for this "
                        + "plan, and an environment file is already installed, so it will "
                        + "be KEPT as it is: bootstrap.sh writes nothing, and the file is "
                        + "not compared with the profile. " + lost
                ]
            case "installed", "replaced":
                preamble = [
                    "bootstrap: WARNING — environment materialization is OFF for this "
                        + "plan, so bootstrap.sh will write its own built-in fallback env "
                        + "file. " + lost
                ]
            default:
                preamble = [
                    "bootstrap: WARNING — environment materialization is OFF for this "
                        + "plan, so bootstrap.sh writes its own built-in fallback env file "
                        + "where none is installed, and keeps one that is. " + lost
                ]
            }
        }

        // What the plan will DO to the file, from the comparison made here.
        // It does not rest on the script's own line: a site whose deployed
        // `bootstrap.sh` predates the report still gets a true plan.
        switch environmentFile.state {
        case .absent: environmentFile.disposition = .install
        case .identical: environmentFile.disposition = .unchanged
        case .differs:
            environmentFile.disposition =
                configuration.replaceEnvironmentFile ? .replace : .keep
        case .notCompared:
            // Not read from here: the dry run's report is what is known.
            switch report?.envFileOutcome {
            case "kept": environmentFile.disposition = .keep
            case "installed": environmentFile.disposition = .install
            default: break
            }
        case .unknown, .notApplicable: break
        }
        if environmentFile.disposition == .replace {
            environmentFile.previousFile = report?.envFilePrevious
                ?? Self.previousEnvironmentFilePath(
                    envFile: report?.envFile ?? envFile,
                    installedSHA256: environmentFile.installedSHA256)
        }
        if environmentFile.state != .notCompared {
            preamble.append("bootstrap: \(environmentFile.planSentence)")
            preamble += environmentFile.differenceLines.map { "bootstrap:" + $0 }
        }
        // An older script prints `[envFile] install … verbatim` whatever is
        // installed. Say so above its line rather than leave the two to argue.
        if result.succeeded, let report, report.envFileOutcome == nil,
            environmentFile.state == .identical || environmentFile.state == .differs
        {
            preamble.append(
                "bootstrap: NOTE the bootstrap script deployed at this site predates the "
                    + "environment-file report, so its `[envFile] install` line below is "
                    + "not what will happen: an existing file is kept. Deploy the current "
                    + "script with `cluster push`.")
        }
        let transcript = preamble
            + ["$ " + ClusterProvisioner.displayCommand(argv)] + result.lines

        // The script and this comparison must be talking about the same file.
        // If the script saw another digest, the file changed while the plan
        // was being made, or the script acts on a different path than the one
        // that was read — either way the difference shown is not the plan.
        if let scriptDigest = report?.envFileInstalledSha256?.lowercased(),
            scriptDigest != "unknown", scriptDigest != "unreadable",
            let plannedDigest = environmentFile.plannedInstalledDigest,
            scriptDigest != plannedDigest
        {
            return ClusterBootstrapPlanOutcome(
                planHash: nil, report: report,
                outcome: ClusterOperationOutcome(
                    succeeded: false,
                    message: "the environment file the bootstrap script acts on "
                        + "(\(report?.envFile ?? envFile), "
                        + "\(ClusterLifecycleError.digestWords(scriptDigest))) is not the "
                        + "file that was compared (\(envFile), "
                        + "\(ClusterLifecycleError.digestWords(plannedDigest))): it changed "
                        + "while the plan was being made, or the two paths differ — "
                        + "nothing was planned",
                    transcript: transcript, exitCode: 70,
                    failureCode: "environmentFileChanged",
                    repairAction: "plan again; if the two paths differ, pass --env-file "
                        + "\(report?.envFile ?? envFile)"),
                environmentFile: environmentFile)
        }
        // The script refused the env-file step in its dry run: a link, a
        // directory, a file it cannot read or cannot hash. By name, with the
        // repair for that cause — not "dry run exited 1".
        if let refusal = Self.environmentFileRefusal(
            outcome: report?.envFileOutcome, envFile: report?.envFile ?? envFile,
            installedDigest: report?.envFileInstalledSha256,
            linkTarget: report?.envFileLinkTarget ?? environmentFile.linkTarget,
            atPlan: true)
        {
            return ClusterBootstrapPlanOutcome(
                planHash: nil, report: report,
                outcome: ClusterOperationOutcome(
                    succeeded: false, message: refusal.message, transcript: transcript,
                    exitCode: Self.planRefusalExitCode(refusal.code),
                    failureCode: refusal.code, repairAction: refusal.repair),
                environmentFile: environmentFile)
        }
        // The plan and the script agree, or there is no plan. What this
        // comparison says will become of the file must be what the script's
        // own dry run says it will do — otherwise the hash a reviewer
        // approves stands for a sentence the run will not carry out (a site
        // whose `bootstrapPath` is a wrapper that accepts `--replace-env-file`
        // and ignores it, say). A script that reports nothing is tolerated for
        // a plan that keeps the file (the note above says so), and never for
        // one that replaces it.
        if result.succeeded, let report {
            let planned: String?
            switch environmentFile.disposition {
            case .install: planned = "installed"
            case .unchanged: planned = "unchanged"
            case .keep: planned = "kept"
            case .replace: planned = "replaced"
            default: planned = nil
            }
            var disagreement: (code: String, message: String)?
            if let planned, let script = report.envFileOutcome, script != planned {
                disagreement = (
                    "bootstrapPlanDisagrees",
                    "this plan says the environment file \(envFile) will be \(planned), "
                        + "and the bootstrap script's own dry run says it will be "
                        + "\(script) — the two must agree, so nothing was planned")
            } else if configuration.replaceEnvironmentFile, report.envFileOutcome == nil {
                disagreement = (
                    "bootstrapScriptOutdated",
                    "the bootstrap script at this site does not report what it will do "
                        + "to the environment file, so a replacement cannot be planned "
                        + "with it — nothing was planned")
            }
            if let disagreement {
                return ClusterBootstrapPlanOutcome(
                    planHash: nil, report: report,
                    outcome: ClusterOperationOutcome(
                        succeeded: false, message: disagreement.message,
                        transcript: transcript, exitCode: 64,
                        failureCode: disagreement.code,
                        repairAction: "deploy the current payload with `steerlab-cli "
                            + "cluster push --site <id>`, then plan again; if the site's "
                            + "profile names its own bootstrap script "
                            + "(environment.bootstrapPath), that script must pass "
                            + "--replace-env-file, --env-file-sha256, and "
                            + "--expect-installed-env-sha256 through and print "
                            + "bootstrap.sh's report line"),
                    environmentFile: environmentFile)
            }
        }
        guard result.succeeded, report != nil else {
            let scriptLacksTheFlag = result.lines.contains {
                $0.contains("unknown flag: --replace-env-file")
            }
            // What the dry run said for itself, after the exit code. The
            // script's machine report is parsed and is not a line to quote.
            let unnamed = ClusterCommandWords.describing(
                report == nil
                    ? "dry run produced no machine-readable plan (exit \(result.exitCode))"
                    : "dry run exited \(result.exitCode)",
                exitCode: result.exitCode,
                lines: BootstrapReport.readableLines(ofTranscript: result.lines))
            return ClusterBootstrapPlanOutcome(
                planHash: nil, report: report,
                outcome: ClusterOperationOutcome(
                    succeeded: false,
                    message: scriptLacksTheFlag
                        ? "the bootstrap script deployed at this site does not know "
                            + "--replace-env-file, so a replacement cannot be planned "
                            + "with it — nothing was planned"
                        : unnamed,
                    transcript: transcript, exitCode: result.exitCode,
                    failureCode: scriptLacksTheFlag ? "bootstrapScriptOutdated" : nil,
                    repairAction: scriptLacksTheFlag
                        ? "deploy the current payload with `cluster push --site <id>`, "
                            + "then plan again"
                        : nil),
                environmentFile: environmentFile)
        }
        return ClusterBootstrapPlanOutcome(
            planHash: Self.bootstrapPlanHash(
                site: site, configuration: configuration,
                expectedInstalledEnvironment: expected),
            report: report,
            outcome: ClusterOperationOutcome(
                succeeded: true,
                message: environmentFile.state == .notCompared
                    && environmentFile.disposition == nil
                    ? "bootstrap plan ready for review"
                    : "bootstrap plan ready for review — \(environmentFile.planSentence)",
                transcript: transcript),
            environmentFile: environmentFile,
            expectedInstalledEnvironment: expected)
    }

    /// The exit code a refused PLAN carries, by its code — the same whoever
    /// found the cause (this Mac's read, or the script's dry run). 64, which
    /// the envelope reports as `blocked`: the request cannot be carried out
    /// on this site as it stands (a link, a directory). 70, `failed`: the
    /// file could not be read, identified, or was not the one compared.
    static func planRefusalExitCode(_ code: String) -> Int32 {
        ["environmentFileIsLink", "environmentFileIsDirectory"].contains(code) ? 64 : 70
    }

    /// What `bash -n` says is wrong with a rendered environment file, or nil
    /// when it parses — and when there is no `bash` here to ask, in which
    /// case the site's own check at the apply still stands. The render is
    /// piped to `bash -n` from memory; it is written nowhere, and nothing in
    /// it is executed.
    static func shellSyntaxProblem(inRender text: String) -> String? {
        let bash = "/bin/bash"
        guard FileManager.default.isExecutableFile(atPath: bash) else { return nil }
        let process = Process()
        process.executableURL = URL(filePath: bash)
        process.arguments = ["-n"]
        let input = Pipe()
        let errors = Pipe()
        process.standardInput = input
        process.standardOutput = FileHandle.nullDevice
        process.standardError = errors
        // `bash -n` stops reading at the first line it cannot parse and
        // exits. A render larger than the pipe's buffer is then written to a
        // pipe nobody reads, and that write raises SIGPIPE, which ends THIS
        // process. The signal is turned off for this one descriptor (the
        // process-wide disposition is untouched), so the write fails with an
        // error instead, which is ignored: what bash said is still read.
        #if canImport(Darwin)
        _ = fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        #endif
        do { try process.run() } catch { return nil }
        try? input.fileHandleForWriting.write(contentsOf: Data(text.utf8))
        try? input.fileHandleForWriting.close()
        let message = errors.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus != 0 else { return nil }
        let first = String(decoding: message, as: UTF8.self)
            .split(separator: "\n").first.map(String.init)
            ?? "bash -n exited \(process.terminationStatus)"
        return ClusterEnvironmentFileComparison.displayable(
            first.replacingOccurrences(of: "/bin/bash: ", with: "")
                .replacingOccurrences(of: "bash: ", with: ""))
    }

    /// Where a replaced environment file's old bytes are kept: beside it,
    /// named by the first 8 hex of their own SHA-256 — `bootstrap.sh`'s rule.
    static func previousEnvironmentFilePath(
        envFile: String, installedSHA256: String?
    ) -> String? {
        guard let digest = installedSHA256, digest.count >= 8 else { return nil }
        return "\(envFile).previous-\(digest.prefix(8))"
    }

    /// The plan saw one environment file; another is installed now.
    ///
    /// A replacement is made only on the file that was compared. So this
    /// refuses exactly when replacing WOULD overwrite something nobody
    /// compared: a file is installed, it is not the profile's render, and it
    /// is not the file the plan saw. A file that has gone (the render is then
    /// installed into an empty place) or has become the render (nothing is
    /// left to replace) overwrites nothing, and the apply proceeds —
    /// `bootstrap.sh` draws the same line when it checks again.
    static func environmentFileChanged(
        expected: String, current: ClusterEnvironmentFileReport
    ) -> ClusterLifecycleError? {
        switch current.state {
        case .absent, .identical, .notApplicable, .notCompared:
            return nil
        case .differs:
            guard let found = current.installedSHA256, found != expected.lowercased()
            else { return nil }
            return .environmentFileChanged(
                path: current.path, planned: expected, found: found)
        case .unknown:
            return .environmentFileChanged(
                path: current.path, planned: expected,
                found: "unreadable (\(current.detail ?? "not read"))")
        }
    }

    /// Run the real bootstrap — ONLY against the exact plan that was reviewed.
    /// A mismatched or missing hash throws before any command runs.
    ///
    /// On a SLURM site this is three separable acts, never one long-held SSH
    /// session (review finding 5, 2026-08-13):
    ///
    ///   1. SUBMIT — one short command that sbatches and returns the job id;
    ///   2. PERSIST — the pending job goes to the durable journal BEFORE the
    ///      first poll, so a Mac that sleeps here leaves an adoptable record;
    ///   3. POLL — repeated short `--status` commands, each its own
    ///      connection. Interrupting the poll loses nothing.
    ///
    /// A pending record therefore RESUMES rather than resubmits, and even
    /// without a journal the helper's own cluster-side breadcrumb refuses to
    /// queue a second bootstrap for the same workspace.
    ///
    /// **One job, one plan.** A pending record names the plan its job was
    /// submitted for. The hash of that plan follows the job to its result
    /// whatever has changed since, the profile included: a resume submits
    /// nothing and pushes nothing, so the current-plan gate has nothing to
    /// protect, and the record is closed as soon as the job's end can be
    /// read (its status file, the queue, or the scheduler's answer that it
    /// no longer knows the job). Any other hash is
    /// refused as `bootstrapJobForAnotherPlan` while the record is open
    /// (after the current-plan gate, so a hash that is no plan at all is
    /// still `bootstrapPlanMismatch`). A record with no plan hash is a job
    /// adopted from the site, and is followed under the current plan.
    ///
    /// The SSH-host execution target has no job to record and keeps its old
    /// single-command behaviour.
    ///
    /// **Public issue #18.** A plan that replaces the installed environment
    /// file is applied only with `expectedInstalledEnvironment`, the digest
    /// that plan was made against: the hash is checked with it, the file is
    /// read again before anything is pushed or submitted (a file that is no
    /// longer the one the plan saw throws `environmentFileChanged`, and
    /// nothing has changed), and `bootstrap.sh` checks it a second time
    /// immediately before it replaces. With `replaceEnvironmentFile` off no
    /// apply ever replaces a file. Either way the outcome says what became of
    /// the file — never just "bootstrap ok".
    public func bootstrapApply(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        reviewedPlanHash: String?,
        expectedInstalledEnvironment: String? = nil,
        journal: (any ClusterBootstrapJobJournal)? = nil,
        siteID: String? = nil,
        forceNewJob: Bool = false
    ) async throws -> ClusterBootstrapApplyOutcome {
        guard let expected = Self.bootstrapPlanHash(
            site: site, configuration: configuration,
            expectedInstalledEnvironment: expectedInstalledEnvironment)
        else {
            return ClusterBootstrapApplyOutcome(
                jobID: nil, report: nil,
                outcome: .skipped(
                    "direct transport — run Server/scripts/bootstrap.sh on the box "
                        + "yourself"))
        }
        guard let reviewedPlanHash, !reviewedPlanHash.isEmpty else {
            throw ClusterLifecycleError.bootstrapPlanMissing
        }
        // The bootstrap job this Mac has recorded as pending for the site,
        // when there is one. It is looked up BEFORE the current-plan gate
        // below, because a job that is already submitted outlives the plan it
        // was submitted for: the profile may have changed since.
        var pending: ClusterPendingBootstrapJob?
        if Self.looksForAPendingBootstrapJob(configuration, forceNewJob: forceNewJob),
            let journal, let siteID
        {
            pending = journal.pendingBootstrapJob(forSite: siteID)
        }
        // The hash supplied is the pending job's own, and it is no longer the
        // current plan's. The job is FOLLOWED to its result: nothing is
        // submitted, nothing is pushed, and the installed file is not read
        // for a replacement, so no gate on the current plan applies. Without
        // this, a profile edit made while a job was pending left the record
        // open for good: its own hash was refused as stale, and every other
        // hash was refused because of the record.
        if let pending, let jobPlanHash = pending.planHash,
            jobPlanHash == reviewedPlanHash, reviewedPlanHash != expected
        {
            return await bootstrapApplyViaScheduler(
                site: site, configuration: configuration, submitArgv: nil,
                planHash: reviewedPlanHash, journal: journal, siteID: siteID,
                pending: pending, followsEarlierPlan: true)
        }
        guard reviewedPlanHash == expected else {
            throw ClusterLifecycleError.bootstrapPlanMismatch(
                expected: expected, supplied: reviewedPlanHash)
        }
        // A replacement is made against a digest or not at all. The hash gate
        // above cannot pass without one (no plan is ever issued for the
        // digest-less command), so this is the same gate, stated outright.
        if configuration.replaceEnvironmentFile, expectedInstalledEnvironment == nil {
            throw ClusterLifecycleError.bootstrapPlanMissing
        }
        guard let argv = Self.bootstrapArgv(
            site: site, configuration: configuration, dryRun: false,
            forceNewJob: forceNewJob,
            expectedInstalledEnvironment: expectedInstalledEnvironment)
        else {
            return ClusterBootstrapApplyOutcome(
                jobID: nil, report: nil, outcome: .skipped("nothing to bootstrap"))
        }
        let envFile = ClusterLifecycleInspector.envFile(for: configuration)
        // A job that is already submitted is FOLLOWED, never re-checked: its
        // own run may have replaced the file by now, which is the plan having
        // worked, not the file having changed under it.
        var resuming = false
        if let pending, let siteID {
            // …but only a job submitted for THIS plan. A job recorded under
            // another plan's hash may keep a file this plan replaces, or
            // replace one this plan keeps; following it here would report
            // that result as this plan's. Refused before anything runs. The
            // job's own hash follows it (above), so the repair is that
            // command.
            if let jobPlanHash = pending.planHash, jobPlanHash != reviewedPlanHash {
                throw ClusterLifecycleError.bootstrapJobForAnotherPlan(
                    siteID: siteID, jobID: pending.jobID, jobPlanHash: jobPlanHash)
            }
            resuming = true
        }
        // The FIRST of the two checks (the script makes the second): read the
        // file again, now, before anything is pushed or submitted.
        if configuration.replaceEnvironmentFile, !resuming,
            let expectedInstalledEnvironment
        {
            let current = await observeEnvironmentFile(
                site: site, configuration: configuration, envFile: envFile)
            if let changed = Self.environmentFileChanged(
                expected: expectedInstalledEnvironment, current: current)
            {
                throw changed
            }
        }
        // WP5 Step 6 — materialization, opt-in. The rendered file is pushed
        // AFTER the plan-hash gate and BEFORE anything is submitted: the bytes
        // whose digest the approved plan carries are the bytes that land, and
        // an unreviewed plan never gets this far.
        //
        // A RESUME pushes nothing. The job that is followed was handed a
        // render's digest when it was submitted, and it checks the staged
        // file against that digest. A job adopted from the site may have
        // been handed another render, so pushing the current one under it
        // makes that job fail its own check. And nothing new is submitted,
        // so there is nothing for a push to serve.
        var prefixTranscript: [String] = []
        if !resuming,
            let plan = Self.renderedEnvironment(site: site, configuration: configuration)
        {
            switch await pushRenderedEnvironment(site: site, plan: plan) {
            case .pushed(let lines):
                prefixTranscript = lines
            case .refused(let outcome):
                return ClusterBootstrapApplyOutcome(
                    jobID: nil, report: nil, outcome: outcome)
            }
        }
        if configuration.bootstrapExecutionTarget == .slurmBatch {
            return await bootstrapApplyViaScheduler(
                site: site, configuration: configuration, submitArgv: argv,
                planHash: reviewedPlanHash, journal: journal, siteID: siteID,
                pending: pending, transcriptPrefix: prefixTranscript)
        }
        let result = await shell.run(argv)
        let transcript = prefixTranscript
            + ["$ " + ClusterProvisioner.displayCommand(argv)] + result.lines
        let report = BootstrapReport.parse(fromTranscript: result.lines)
        if result.succeeded, let report, report.ok {
            var summary = "bootstrap ok"
            if let prefix = report.prefix { summary += " — env \(prefix)" }
            return await describingEnvironmentFile(
                ClusterBootstrapApplyOutcome(
                    jobID: nil, report: report,
                    outcome: ClusterOperationOutcome(
                        succeeded: true, message: summary, transcript: transcript)),
                site: site, configuration: configuration, envFile: envFile)
        }
        let failed = report?.failedStepNames.joined(separator: ", ") ?? ""
        return await describingEnvironmentFile(
            ClusterBootstrapApplyOutcome(
                jobID: nil, report: report,
                outcome: ClusterOperationOutcome(
                    succeeded: false,
                    // A run that names no failed step is described by how its
                    // output ended. One that names them is not: the names
                    // are what it said.
                    message: failed.isEmpty
                        ? ClusterCommandWords.describing(
                            "bootstrap exited \(result.exitCode)",
                            exitCode: result.exitCode,
                            lines: BootstrapReport.readableLines(
                                ofTranscript: result.lines))
                        : "bootstrap step(s) failed: \(failed)",
                    transcript: transcript, exitCode: result.exitCode)),
            site: site, configuration: configuration, envFile: envFile)
    }

    /// Whether `bootstrapApply` looks for a pending bootstrap job before it
    /// does anything else: only where the bootstrap is a scheduler job, and
    /// not when a new job is forced. `ensure` asks the same question before
    /// it supplies a pending job's plan hash, so that the two agree.
    static func looksForAPendingBootstrapJob(
        _ configuration: ClusterProvisioningConfiguration, forceNewJob: Bool = false
    ) -> Bool {
        configuration.bootstrapExecutionTarget == .slurmBatch && !forceNewJob
    }

    /// Say what became of the environment file (public issue #18).
    ///
    /// The run's own report names the outcome. Where the file was KEPT — or
    /// the deployed script predates the report and says only "skipped" — the
    /// file is read once more and compared, so the result can name the
    /// variables that differ. A replacement the script refused becomes the
    /// named refusal `environmentFileChanged`, whatever else the run reported.
    ///
    /// `planIsCurrent` is false for a job this plan is not known to have
    /// submitted: one that was followed under its own plan's hash after that
    /// plan stopped being the current one, and one adopted from the site,
    /// whose plan is not known at all. Its report is then the only evidence
    /// of which render it was handed: when the report names none, the file
    /// is not said to be this profile's render.
    private func describingEnvironmentFile(
        _ applied: ClusterBootstrapApplyOutcome,
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        envFile: String, planIsCurrent: Bool = true
    ) async -> ClusterBootstrapApplyOutcome {
        guard site.isSSHTransport else { return applied }
        var applied = applied
        guard let report = applied.report else {
            // The run succeeded but its report could not be read back (a job
            // log that is gone). What it DID to the file is not known; what
            // the file IS can still be read, and is said. A file that differs
            // after a successful run can only have been kept.
            guard applied.outcome.succeeded else { return applied }
            var observed = await observeEnvironmentFile(
                site: site, configuration: configuration, envFile: envFile)
            if observed.state == .differs { observed.disposition = .kept }
            applied.environmentFile = observed
            applied.outcome.message += "; " + (
                observed.disposition == .kept
                    ? observed.applySentence : observed.observedSentence)
            return applied
        }
        let render = Self.renderedEnvironment(site: site, configuration: configuration)
        let step = report.steps["envFile"]

        // The script refused the env-file step: by name, each with its own
        // sentence and a repair that can be carried out.
        if let refusal = Self.environmentFileRefusal(
            outcome: report.envFileOutcome, envFile: report.envFile ?? envFile,
            installedDigest: report.envFileInstalledSha256,
            linkTarget: report.envFileLinkTarget, atPlan: false)
        {
            applied.outcome.succeeded = false
            applied.outcome.failureCode = refusal.code
            applied.outcome.repairAction = refusal.repair
            applied.outcome.message = refusal.message
            return applied
        }

        // What the run installed is the render IT was handed. For a job this
        // Mac did not submit (adopted from the site), that may not be this
        // profile's current render, and nothing here says it is.
        // A job followed under an earlier plan was handed that plan's render,
        // and an adopted job was handed one nobody here knows, so a report
        // that names none does not stand for the current one.
        let installedRender = report.envFileRenderSha256?.lowercased()
            ?? (planIsCurrent ? render?.sha256 : nil)
        let isCurrentRender = render != nil && installedRender == render?.sha256
        func written(_ disposition: ClusterEnvironmentFileReport.Disposition)
            -> ClusterEnvironmentFileReport
        {
            guard let render else {
                return ClusterEnvironmentFileReport(
                    state: .notCompared, disposition: disposition, path: envFile,
                    detail: "environment materialization is off",
                    previousFile: report.envFilePrevious,
                    linkTarget: report.envFileLinkTarget)
            }
            guard isCurrentRender else {
                return ClusterEnvironmentFileReport(
                    state: .unknown, disposition: disposition, path: envFile,
                    installedSHA256: installedRender, renderSHA256: render.sha256,
                    detail: installedRender == nil
                        ? "the run is not known to have been submitted for this plan, "
                            + "and it does not say which render it was handed, so the "
                            + "file is not known to be this profile's current render ("
                            + ClusterLifecycleError.digestWords(render.sha256) + ")"
                        : "the run installed a render that is not this profile's "
                            + "current one ("
                            + ClusterLifecycleError.digestWords(installedRender ?? "unknown")
                            + ", against \(ClusterLifecycleError.digestWords(render.sha256)))",
                    previousFile: report.envFilePrevious,
                    linkTarget: report.envFileLinkTarget)
            }
            return ClusterEnvironmentFileReport(
                state: .identical, disposition: disposition, path: envFile,
                installedSHA256: render.sha256, renderSHA256: render.sha256,
                previousFile: report.envFilePrevious,
                linkTarget: report.envFileLinkTarget)
        }

        var environmentFile: ClusterEnvironmentFileReport?
        switch report.envFileOutcome ?? (step == "ok" ? "installed" : step == "skipped" ? "kept" : "") {
        case "installed":
            environmentFile = written(.installed)
        case "unchanged":
            environmentFile = written(.unchanged)
        case "replaced":
            environmentFile = written(.replaced)
        case "kept":
            // Read it: the result has to NAME what differs.
            var compared = await observeEnvironmentFile(
                site: site, configuration: configuration, envFile: envFile)
            compared.disposition = compared.state == .identical ? .unchanged : .kept
            environmentFile = compared
        default:
            break
        }
        applied.environmentFile = environmentFile
        guard let environmentFile else { return applied }
        if applied.outcome.succeeded {
            applied.outcome.message += "; \(environmentFile.applySentence)"
            // The same difference text the plan shows, where the run's output
            // is shown: masked, and nothing else of the installed file.
            if environmentFile.state == .differs {
                applied.outcome.transcript.append(
                    "bootstrap: \(environmentFile.applySentence)")
                applied.outcome.transcript +=
                    environmentFile.differenceLines.map { "bootstrap:" + $0 }
            }
        } else if environmentFile.disposition == .replaced {
            // The run REPLACED the file and then failed a later step — the
            // likely failure after replacing a hand-kept file, since the
            // render lacks what the hand edits supplied. The failure must not
            // hide the replacement: say it, and where the old file is.
            applied.outcome.message += "; BEFORE it failed, "
                + environmentFile.applySentence
            applied.outcome.transcript.append(
                "bootstrap: \(environmentFile.applySentence)")
            if applied.outcome.repairAction == nil {
                let previous = environmentFile.previousFile ?? "the kept copy beside it"
                applied.outcome.repairAction =
                    "inspect the step that failed. The environment file was replaced "
                    + "before the failure: the file that was installed until this run "
                    + "is kept on the site as \(previous), and copying it back over "
                    + "\(envFile) there restores it"
            }
        }
        return applied
    }

    /// A refusal of the env-file step that `bootstrap.sh` reported
    /// (`envFileOutcome`), as a code, a sentence, and a repair — the same for
    /// a plan's dry run and for an apply. Nil for an outcome that is not a
    /// refusal. At a plan nothing has run, so "nothing was changed" is true;
    /// at an apply, conda and pip may have, and what is true is that the file
    /// is as it was.
    static func environmentFileRefusal(
        outcome: String?, envFile: String, installedDigest: String?, linkTarget: String?,
        atPlan: Bool
    ) -> (code: String, message: String, repair: String)? {
        let untouched = atPlan ? "nothing was planned" : "the file is as it was"
        let replan = "`steerlab-cli cluster bootstrap plan --site <id>`"
        switch outcome {
        case "changed":
            let found = installedDigest ?? "unknown"
            return (
                "environmentFileChanged",
                "the environment file \(envFile) is not the file the reviewed plan saw "
                    + "(it is now \(ClusterLifecycleError.digestWords(found))), so it was "
                    + "not replaced and \(untouched)",
                ClusterLifecycleError.environmentFileChangedRepair)
        case "unverifiable":
            return (
                "environmentFileUnverifiable",
                "the environment file \(envFile) exists, and the site has no sha256 tool "
                    + "(sha256sum, shasum, or openssl) where the bootstrap ran, so it "
                    + "could not be shown to be the file the reviewed plan saw; it was "
                    + "not replaced and \(untouched)",
                "make sha256sum, shasum, or openssl available where the bootstrap runs "
                    + "(the login shell's PATH, or the job's), then plan again with "
                    + "\(replan.dropLast()) --replace-env-file`")
        case "unreadable":
            return (
                "environmentFileUnreadable",
                "the environment file \(envFile) exists and the account the bootstrap "
                    + "ran as cannot read it, so it could not be shown to be the file "
                    + "the reviewed plan saw; it was not replaced and \(untouched)",
                "make the file readable by this account on the site (or move it "
                    + "aside), then plan again")
        case "isLink":
            return (
                "environmentFileIsLink",
                "the environment file \(envFile) is a symbolic link"
                    + (linkTarget.map { " to \($0)" } ?? "")
                    + ", so the file is kept by something else and is never replaced "
                    + "from here; \(untouched)",
                "to change what it holds, change the file the link points to. If this "
                    + "account should have its own file, remove the link yourself on "
                    + "the site, then run \(replan)")
        case "isDirectory":
            return (
                "environmentFileIsDirectory",
                "\(envFile) is a directory, not a file, so no environment file was "
                    + "installed; \(untouched)",
                "move the directory aside on the site, or pass --env-file with the "
                    + "path of a file, then run \(replan)")
        default:
            return nil
        }
    }

    /// Push the rendered env file to its staging path. Returns the transcript
    /// lines on success, or the failure outcome to return as-is.
    ///
    /// The transcript deliberately carries a DESCRIPTION rather than
    /// `displayCommand(argv)`: the argv embeds the whole env file in a heredoc,
    /// and a wizard transcript is not where a reader should meet it. The exact
    /// bytes are what `steerlab-cli cluster preview` prints, and the digest
    /// below identifies which render this was.
    private enum RenderedEnvironmentPushOutcome {
        case pushed([String])
        case refused(ClusterOperationOutcome)
    }

    private func pushRenderedEnvironment(
        site: ClusterSiteProfile, plan: ClusterProvisioner.RenderedEnvironmentPlan
    ) async -> RenderedEnvironmentPushOutcome {
        guard let argv = ClusterProvisioner.renderedEnvironmentPushArgv(
            site: site, plan: plan)
        else {
            return .refused(
                ClusterOperationOutcome(
                    succeeded: false,
                    message: "the rendered environment could not be composed for transfer "
                        + "— the site has no SSH transport, or a site fact contains the "
                        + "transfer delimiter; nothing was submitted",
                    exitCode: 64))
        }
        let description = "$ ssh … install rendered environment → \(plan.remotePath) "
            + "(sha256 \(plan.sha256))"
        let result = await shell.run(argv)
        guard result.succeeded else {
            return .refused(
                ClusterOperationOutcome(
                    succeeded: false,
                    message: ClusterCommandWords.describing(
                        "could not push the rendered environment to "
                            + "\(plan.remotePath) (exit \(result.exitCode)) — nothing was "
                            + "submitted",
                        exitCode: result.exitCode, lines: result.lines),
                    transcript: [description] + result.lines, exitCode: result.exitCode))
        }
        return .pushed(
            [description] + result.lines
                + [
                    "bootstrap: bootstrap.sh will verify that digest before installing the "
                        + "file; a mismatch refuses rather than sourcing unreviewed bytes"
                ])
    }

    /// Submit → persist → poll, for the Slurm execution target.
    ///
    /// `pending` is the job this Mac has recorded as pending for the site,
    /// which the caller has already looked up: it is resumed, and nothing is
    /// submitted. `followsEarlierPlan` says that the job was submitted for
    /// the plan hash supplied and that this hash is no longer the current
    /// plan's. Such a call has no `submitArgv`, so it cannot submit.
    private func bootstrapApplyViaScheduler(
        site: ClusterSiteProfile,
        configuration: ClusterProvisioningConfiguration,
        submitArgv: [String]?,
        planHash: String,
        journal: (any ClusterBootstrapJobJournal)?,
        siteID: String?,
        pending: ClusterPendingBootstrapJob?,
        followsEarlierPlan: Bool = false,
        transcriptPrefix: [String] = []
    ) async -> ClusterBootstrapApplyOutcome {
        var transcript: [String] = transcriptPrefix
        var submission: ClusterBootstrapSubmission?
        // Set when the SITE had a bootstrap job in flight that this Mac has
        // no record of: it is followed, and every sentence about it says
        // that it was adopted and was submitted earlier — its result is that
        // job's, whatever plan it was submitted for.
        var adoptedNote = ""
        // Set when the job was submitted for the plan hash supplied and that
        // plan is no longer the current one: its result is that job's.
        var earlierPlanNote = ""

        // 1. RESUME. A durable pending record outranks submitting: the job it
        //    names is either still queued or already has a verdict waiting.
        if let pending {
            submission = ClusterBootstrapSubmission(
                jobID: pending.jobID, statusFile: pending.statusFile, adopted: true)
            transcript.append(
                "bootstrap: resuming job \(pending.jobID) from the durable record — "
                    + "a submitted job is polled, never resubmitted")
            // Recorded with no plan hash: it was adopted from the site by an
            // earlier apply, and what plan it was submitted for is not known.
            if pending.planHash == nil {
                adoptedNote = Self.adoptedNote(jobID: pending.jobID)
            }
            // Submitted for a plan that is no longer the current one. Every
            // sentence about the job says so, as an adopted job's does.
            if followsEarlierPlan {
                earlierPlanNote = Self.earlierPlanNote(
                    jobID: pending.jobID, planHash: planHash)
                transcript.append(
                    "bootstrap: job \(pending.jobID) was submitted for the reviewed plan "
                        + "\(planHash.prefix(12)), which is not the plan this site's "
                        + "profile and settings give now. It is followed to its result. "
                        + "Nothing is submitted, and no environment file is pushed.")
            }
        }

        // 2. SUBMIT. The helper sbatches, prints the job id and status file,
        //    and exits; nothing is held open across the bootstrap itself.
        if submission == nil {
            guard let submitArgv else {
                return ClusterBootstrapApplyOutcome(
                    jobID: nil, report: nil,
                    outcome: ClusterOperationOutcome(
                        succeeded: false, message: "no bootstrap job to follow",
                        transcript: transcript))
            }
            let result = await shell.run(submitArgv)
            transcript += ["$ " + ClusterProvisioner.displayCommand(submitArgv)]
                + result.lines
            guard result.succeeded,
                let parsed = ClusterBootstrapSubmission.parse(lines: result.lines)
            else {
                return ClusterBootstrapApplyOutcome(
                    jobID: nil,
                    report: BootstrapReport.parse(fromTranscript: result.lines),
                    outcome: ClusterOperationOutcome(
                        succeeded: false,
                        message: ClusterCommandWords.describing(
                            result.succeeded
                                ? "the bootstrap helper reported no job id — nothing was "
                                    + "queued to follow"
                                : "bootstrap submission exited \(result.exitCode)",
                            exitCode: result.exitCode,
                            lines: BootstrapReport.readableLines(
                                ofTranscript: result.lines)),
                        transcript: transcript, exitCode: result.exitCode))
            }
            submission = parsed
            if parsed.adopted {
                transcript.append(
                    "bootstrap: the cluster already had bootstrap job \(parsed.jobID) "
                        + "in flight for this workspace — adopted, not resubmitted")
                adoptedNote = Self.adoptedNote(jobID: parsed.jobID)
            }
            // 3. PERSIST, before the first poll. Everything after this point
            //    can be interrupted without losing the job.
            if let journal, let siteID {
                do {
                    // An adopted job is recorded with NO plan hash: this plan
                    // did not submit it, and saying it did would let a later
                    // apply report its result as this plan's.
                    try journal.recordPendingBootstrapJob(
                        ClusterPendingBootstrapJob(
                            siteID: siteID, jobID: parsed.jobID,
                            statusFile: parsed.statusFile,
                            planHash: parsed.adopted ? nil : planHash))
                } catch {
                    transcript.append(
                        "bootstrap: WARNING job \(parsed.jobID) is submitted but its "
                            + "pending record could not be saved "
                            + "(\(error.localizedDescription)) — the cluster-side "
                            + "breadcrumb still identifies it")
                }
            }
        }
        guard let submission else {
            return ClusterBootstrapApplyOutcome(
                jobID: nil, report: nil,
                outcome: ClusterOperationOutcome(
                    succeeded: false, message: "no bootstrap job to follow",
                    transcript: transcript))
        }

        // 4. POLL, as separate short-lived status commands.
        guard let statusArgv = ClusterProvisioner.bootstrapJobStatusArgv(
            site: site, remoteRepoPath: configuration.remoteRepoPath,
            squeueCommand: configuration.squeueCommand,
            jobID: submission.jobID, statusFile: submission.statusFile)
        else {
            return pendingApplyOutcome(
                submission: submission, verdict: .unknown(
                    reason: "this site has no workspace to read the job's status from"),
                transcript: transcript, adoptedNote: adoptedNote,
                earlierPlanNote: earlierPlanNote)
        }
        var verdict = ClusterBootstrapJobVerdict.pending(state: nil)
        var terminalLines: [String] = []
        var lastSummary = ""
        for attempt in 0..<max(1, bootstrapPollLimit) {
            if attempt > 0, bootstrapPollDelay > .zero {
                try? await Task.sleep(for: bootstrapPollDelay)
            }
            let probe = await shell.run(statusArgv)
            guard let parsed = ClusterBootstrapJobVerdict.parse(lines: probe.lines)
            else {
                // A failed probe is a failed PROBE. The job keeps running and
                // the record keeps pointing at it.
                verdict = .unknown(
                    reason: probe.succeeded
                        ? "the status probe printed no verdict"
                        : "the status probe exited \(probe.exitCode)")
                if verdict.summary != lastSummary {
                    transcript.append("bootstrap: job \(submission.jobID) \(verdict.summary)")
                    lastSummary = verdict.summary
                }
                continue
            }
            verdict = parsed
            if parsed.summary != lastSummary {
                transcript.append("bootstrap: job \(submission.jobID) \(parsed.summary)")
                lastSummary = parsed.summary
            }
            if parsed.isTerminal {
                // The terminal probe forwards the job log, which carries
                // bootstrap's own JSON report.
                terminalLines = probe.lines
                break
            }
        }

        guard verdict.isTerminal else {
            return pendingApplyOutcome(
                submission: submission, verdict: verdict, transcript: transcript,
                adoptedNote: adoptedNote, earlierPlanNote: earlierPlanNote)
        }
        transcript += terminalLines
        let report = BootstrapReport.parse(fromTranscript: terminalLines)
        var succeeded = false
        var message: String
        switch verdict {
        case .completed(let code) where code == 0:
            succeeded = report?.ok ?? true
            if succeeded {
                message = "bootstrap ok — job \(submission.jobID)"
                if let prefix = report?.prefix { message += " — env \(prefix)" }
                if report == nil {
                    message += " (the job's own report could not be read back)"
                }
            } else {
                let failed = report?.failedStepNames.joined(separator: ", ") ?? ""
                message = failed.isEmpty
                    ? "bootstrap job \(submission.jobID) reported failure"
                    : "bootstrap step(s) failed: \(failed)"
            }
        case .completed(let code):
            let failed = report?.failedStepNames.joined(separator: ", ") ?? ""
            message = failed.isEmpty
                ? "bootstrap job \(submission.jobID) exited \(code)"
                : "bootstrap step(s) failed: \(failed)"
        default:
            message = "bootstrap job \(submission.jobID) \(verdict.summary) — inspect "
                + "the job log on the cluster"
        }
        message += adoptedNote + earlierPlanNote
        // The job's own report says what became of the environment file. It is
        // folded in BEFORE the journal is closed, so the durable record carries
        // the same sentence — and the same named refusal — the caller is given.
        var applied = await describingEnvironmentFile(
            ClusterBootstrapApplyOutcome(
                jobID: submission.jobID, report: report,
                outcome: ClusterOperationOutcome(
                    succeeded: succeeded, message: message, transcript: transcript),
                statusFile: submission.statusFile, adopted: submission.adopted,
                stillPending: false, verdict: verdict),
            site: site, configuration: configuration,
            envFile: ClusterLifecycleInspector.envFile(for: configuration),
            planIsCurrent: !followsEarlierPlan && adoptedNote.isEmpty)
        applied.adoptedFromSite = !adoptedNote.isEmpty
        applied.followedEarlierPlan = followsEarlierPlan
        // A refusal of the env-file step replaces the message with its own
        // sentence. Whose job this was is said after that sentence too:
        // "the reviewed plan" it speaks of is that job's.
        let whoseJob = adoptedNote + earlierPlanNote
        if !whoseJob.isEmpty, !applied.outcome.message.contains(whoseJob) {
            applied.outcome.message += whoseJob
        }
        if let journal, let siteID {
            journal.finishPendingBootstrapJob(
                forSite: siteID, jobID: submission.jobID,
                succeeded: applied.outcome.succeeded, message: applied.outcome.message)
        }
        return applied
    }

    /// The job is submitted and durably recorded, but this invocation did not
    /// see it finish. Deliberately `succeeded: false` — nothing downstream may
    /// treat the environment as bootstrapped — with a message that says this
    /// is a WAIT, not a failure, and names the resumption.
    private func pendingApplyOutcome(
        submission: ClusterBootstrapSubmission,
        verdict: ClusterBootstrapJobVerdict,
        transcript: [String],
        adoptedNote: String = "",
        earlierPlanNote: String = ""
    ) -> ClusterBootstrapApplyOutcome {
        var outcome = ClusterBootstrapApplyOutcome(
            jobID: submission.jobID, report: nil,
            outcome: ClusterOperationOutcome(
                succeeded: false,
                message: "bootstrap job \(submission.jobID) \(verdict.summary) — it is "
                    + "recorded, so running bootstrap apply again resumes following "
                    + "this job instead of submitting another" + adoptedNote
                    + earlierPlanNote,
                transcript: transcript),
            statusFile: submission.statusFile, adopted: submission.adopted,
            stillPending: true, verdict: verdict)
        outcome.adoptedFromSite = !adoptedNote.isEmpty
        outcome.followedEarlierPlan = !earlierPlanNote.isEmpty
        return outcome
    }

    /// What every sentence about an ADOPTED job carries: the job was already
    /// in flight on the site, it was submitted earlier, and this Mac has no
    /// record of the plan it was submitted for — so the result is that job's,
    /// and what is said about the environment file describes that job's run.
    static func adoptedNote(jobID: String) -> String {
        " (job \(jobID) was ADOPTED: it was already in flight on the site, submitted "
            + "earlier, and this Mac has no record of the plan it was submitted for, so "
            + "this is that job's result — what is said about the environment file "
            + "describes that job's run, and not necessarily this plan)"
    }

    /// What every sentence carries about a job that was submitted for the
    /// plan hash supplied, when that plan is not the one the site's profile
    /// and the caller's settings give now (the profile, or a setting the plan
    /// covers, has changed since). The job is followed, and the result is
    /// that job's.
    static func earlierPlanNote(jobID: String, planHash: String) -> String {
        " (job \(jobID) was submitted for the reviewed plan \(planHash.prefix(12)), "
            + "and that is not the plan this site's profile and settings give now, so "
            + "this is that job's result. What is said about the environment file "
            + "describes that job's run. Make a new plan before applying anything else)"
    }

    /// Whether the bootstrapped environment file exists and sources cleanly.
    public func observeBootstrap(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        envFile: String
    ) async -> ClusterBootstrapObservation {
        guard site.isSSHTransport else { return .notApplicable }
        // The same path word the read of the file uses, so that the two agree
        // about WHICH file: a path that begins `~/` and holds a space is
        // found by both, and a file that sources is not then called one that
        // "is installed and does not source".
        let payload =
            ". \(ClusterEnvironmentFileComparison.remotePathWord(envFile)) >/dev/null 2>&1 && "
            + "printf '%s' \"${STEERLAB_PREFIX:-}\""
        let argv = ClusterProvisioner.sshRemoteArgv(
            site: site, remoteWords: ["bash", "-lc", payload])
        guard !argv.isEmpty else {
            return .unknown(reason: "site has no SSH host configured")
        }
        let result = await shell.run(argv)
        guard result.succeeded else {
            return result.exitCode == 255
                ? .unknown(reason: "the SSH connection failed, so \(envFile) was not read")
                : .absent
        }
        let prefix = result.text.isEmpty ? nil : result.text
        return .valid(envFile: envFile, prefix: prefix)
    }

    // MARK: Validate

    /// `siteID` is the saved site's id, where the caller knows it: the engine
    /// words its repairs with `--site <id>`, and with the id given, the
    /// findings, the lines, and the transcript name the site instead, so a
    /// command printed in any of them can be run as it is printed.
    public func validate(
        site: ClusterSiteProfile, envFile: String, prefix: String?,
        siteID: String? = nil
    ) async -> ClusterValidateOutcome {
        guard site.isSSHTransport else {
            return ClusterValidateOutcome(
                observation: .notApplicable, lines: [],
                outcome: .skipped(
                    "direct transport — run `steerlab-server profile validate` on the box"))
        }
        let argv = ClusterProvisioner.validateArgv(
            site: site, envFile: envFile, prefix: prefix)
        let result = await shell.run(argv)
        // The engine's machine report when it sent one, its text lines when
        // it did not (public issue #19). Either way every finding keeps the
        // engine's check name, and a repair is the engine's or it is absent.
        let reading = ProfileValidationReading(outputLines: result.lines)
            .addressed(toSite: siteID)
        let lines = reading.displayLines.map(ProfileValidateLine.classify)
        let transcript =
            ["$ " + ClusterProvisioner.displayCommand(argv)] + reading.displayLines
        let failures = reading.findings.filter { $0.severity == .failure }
        let warnings = reading.findings.filter { $0.severity == .warning }
        let readOnSite = ClusterProvisioner.validateCommand(envFile: envFile, prefix: prefix)

        // What the engine reported is the answer wherever it could be read:
        // a failed check fails the validation whatever the command's exit
        // code was, and a report with none is a pass only when the command
        // also ended without an error.
        if reading.wasRead, failures.isEmpty, result.succeeded {
            var message = "profile validate passed"
            if !warnings.isEmpty {
                // The count, then which checks: the sentence that used to
                // stop at the number.
                message += " with \(warnings.count) warning(s): "
                    + warnings.map(\.code).joined(separator: ", ")
                if let note = reading.missingRepairNote { message += " (\(note))" }
            }
            return ClusterValidateOutcome(
                observation: warnings.isEmpty ? .pass : .warn(findings: warnings),
                lines: lines,
                outcome: ClusterOperationOutcome(
                    succeeded: true, message: message, transcript: transcript))
        }
        // A failed check that was read fails the validation, whether or not
        // the rest of the output was read to its end: a text form cut short
        // after a `FAIL` line is still a failure, never an unreadable pass.
        if !failures.isEmpty {
            var message = failures.map(\.engineLine).joined(separator: " · ")
            // The same note the passing path gives, so that a failure from an
            // engine that names no repairs says why none is offered.
            if let note = reading.missingRepairNote { message += " (\(note))" }
            return ClusterValidateOutcome(
                observation: .fail(findings: failures + warnings),
                lines: lines,
                outcome: ClusterOperationOutcome(
                    succeeded: false, message: message, transcript: transcript,
                    exitCode: result.exitCode))
        }
        // What is left is this client's own finding, with its own repair.
        // Output that could not be read is never a pass: with an error, the
        // command most likely never ran to a report; without one, the engine
        // found no failure, and which warnings it named is not known.
        var finding: ClusterProfileValidationFinding
        if reading.wasRead {
            finding = ProfileValidationReading.exitedNonzero(
                exitCode: result.exitCode, outputLines: reading.displayLines,
                readOnSite: readOnSite)
        } else if result.succeeded {
            finding = ProfileValidationReading.unreadableReport(
                outputLines: reading.displayLines, readOnSite: readOnSite)
        } else {
            finding = ProfileValidationReading.didNotReport(
                exitCode: result.exitCode, outputLines: reading.displayLines,
                readOnSite: readOnSite)
        }
        // The command ended with ssh's own exit code: the session was lost,
        // and the finding says so. Its message already ends with how the
        // output ended.
        if ClusterCommandWords.sessionWasLost(result.exitCode) {
            finding.message = ClusterCommandWords.appending(
                ClusterCommandWords.sessionLost, to: finding.message)
        }
        let named = finding.addressed(toSite: siteID)
        // Said under the shell's own lines, in the engine's form, so that the
        // wizard's list and the transcript carry the finding and its repair
        // as an envelope does.
        let said =
            [named.engineLine] + (named.repairAction.map { ["     repair: \($0)"] } ?? [])
        let shown = lines + said.map(ProfileValidateLine.classify)
        if named.severity == .warning {
            return ClusterValidateOutcome(
                observation: .warn(findings: [named]),
                lines: shown,
                outcome: ClusterOperationOutcome(
                    succeeded: true, message: named.message,
                    transcript: transcript + said))
        }
        return ClusterValidateOutcome(
            observation: .fail(findings: [named] + warnings),
            lines: shown,
            outcome: ClusterOperationOutcome(
                succeeded: false, message: named.message,
                transcript: transcript + said, exitCode: result.exitCode))
    }

    // MARK: Controller (§7.10 — submit and RETURN; never hold a foreground wait)

    public func controllerStart(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        envFile: String, prefix: String?
    ) async -> ClusterControllerStartOutcome {
        guard site.topology == .daemonInJob else {
            return ClusterControllerStartOutcome(
                jobID: nil,
                outcome: .skipped(
                    "topology is \(site.topology.rawValue) — no controller job needed"))
        }
        guard site.isSSHTransport else {
            return ClusterControllerStartOutcome(
                jobID: nil, outcome: .skipped("direct transport — no scheduler access"))
        }
        let argv = ClusterProvisioner.sshRemoteArgv(
            site: site,
            rawCommand: ClusterProvisioner.controllerRemoteCommand(
                site: site, remoteRepoPath: configuration.remoteRepoPath,
                envPrefix: prefix, envFile: envFile))
        let result = await shell.run(argv)
        let transcript = ["$ " + ClusterProvisioner.displayCommand(argv)] + result.lines
        guard result.succeeded,
            let jobID = ClusterProvisioner.parseSbatchJobID(from: result.lines)
        else {
            return ClusterControllerStartOutcome(
                jobID: nil,
                outcome: ClusterOperationOutcome(
                    succeeded: false,
                    // What sbatch said, after the guess at what to check.
                    message: ClusterCommandWords.describing(
                        "sbatch did not report a job id (exit \(result.exitCode)) — "
                            + "check partition/walltime/account for this site",
                        exitCode: result.exitCode, lines: result.lines),
                    transcript: transcript, exitCode: result.exitCode))
        }
        return ClusterControllerStartOutcome(
            jobID: jobID,
            outcome: ClusterOperationOutcome(
                succeeded: true,
                message: "controller job \(jobID) submitted — its queue state is "
                    + "observed later, not waited on here",
                transcript: transcript))
    }

    // MARK: Rendered controller script (open-issues §1 field report, 2026-08-20)

    /// Read-only: is `<metadataRoot>/controller-job.sbatch` the child of the
    /// template currently deployed here?
    public func observeControllerScript(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration
    ) async -> ClusterControllerScriptObservation {
        guard site.topology == .daemonInJob, site.isSSHTransport else {
            return .notApplicable
        }
        let argv = ClusterProvisioner.sshRemoteArgv(
            site: site,
            rawCommand: ClusterProvisioner.controllerScriptProbeCommand(
                site: site, remoteRepoPath: configuration.remoteRepoPath))
        guard !argv.isEmpty else {
            return .unknown(reason: "site has no SSH host configured")
        }
        let result = await shell.run(argv)
        return ClusterProvisioner.parseControllerScriptProbe(
            exitCode: result.exitCode, lines: result.lines)
    }

    /// Re-render the controller script WITHOUT submitting anything.
    ///
    /// The same command `controllerStart` runs, stopped before `sbatch`. That
    /// identity is the point: two renderers would be exactly the drift this
    /// change exists to close, and the mode a running site needs is "fix the
    /// artifact, do not add a second controller to the queue".
    public func controllerRender(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        envFile: String, prefix: String?
    ) async -> ClusterOperationOutcome {
        guard site.topology == .daemonInJob else {
            return .skipped(
                "topology is \(site.topology.rawValue) — no controller script to render")
        }
        guard site.isSSHTransport else {
            return .skipped("direct transport — no remote metadata root to render into")
        }
        let argv = ClusterProvisioner.sshRemoteArgv(
            site: site,
            rawCommand: ClusterProvisioner.controllerRemoteCommand(
                site: site, remoteRepoPath: configuration.remoteRepoPath,
                envPrefix: prefix, envFile: envFile, submit: false))
        let result = await shell.run(argv)
        let transcript = ["$ " + ClusterProvisioner.displayCommand(argv)] + result.lines
        guard result.succeeded else {
            return ClusterOperationOutcome(
                succeeded: false,
                message: ClusterCommandWords.describing(
                    "the controller script could not be re-rendered "
                        + "(exit \(result.exitCode)) — is the template deployed and "
                        + "the ControlMaster alive?",
                    exitCode: result.exitCode, lines: result.lines),
                transcript: transcript, exitCode: result.exitCode)
        }
        // The render-only command echoes the stamp it just wrote; report it
        // verbatim so the operator sees the identity, not a claim about it.
        let stamp = result.lines
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .last { !$0.isEmpty } ?? ""
        return ClusterOperationOutcome(
            succeeded: true,
            message: "controller script re-rendered at "
                + "\(site.metadataRoot)/\(ClusterProvisioner.controllerScriptFileName)"
                + (stamp.isEmpty ? "" : " — \(stamp)")
                + ". Nothing was submitted; the next controller generation "
                + "reads this file.",
            transcript: transcript)
    }

    /// One scheduler state probe, classified by the existing (tested) rule.
    public func controllerProbe(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        jobID: String
    ) async -> ControllerJobProbe {
        let argv = ClusterProvisioner.controllerStateArgv(
            site: site, squeueCommand: configuration.squeueCommand, jobID: jobID)
        let result = await shell.run(argv)
        return ClusterProvisioner.parseControllerJobProbe(
            exitCode: result.exitCode, lines: result.lines)
    }

    /// Reconcile the durable job id with the scheduler. A FAILED QUERY yields
    /// `.unknown`, never `.absent`: the repository's doctrine is that an
    /// unproven death never licenses a resubmit.
    ///
    /// `history` is what this Mac's records say of that job's life
    /// (`ClusterOperationStore.lastController(forSite:)`), or nil where the
    /// job asked about is not the one they name. It is not defaulted: a
    /// caller that left it out would read a job that ended before serving
    /// as one a new job may follow.
    public func observeController(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        recordedJobID: String?, history: ClusterControllerHistory?,
        daemonHostPresent: Bool, now: Date
    ) async -> ClusterControllerObservation {
        await observeControllerAndReason(
            site: site, configuration: configuration, recordedJobID: recordedJobID,
            history: history, daemonHostPresent: daemonHostPresent, now: now
        ).controller
    }

    /// `observeController`, and beside it the queue's reason word for the
    /// job (`carriedReason`), where the queue showed the job and gave one.
    /// The word was read with the state and then dropped for every job but
    /// a queued one, so an answer for a job that had ended carried `FAILED`
    /// and not what the scheduler said of the failure.
    ///
    /// `askingTheAccounting` is false for a verb that does nothing with how
    /// long the job ran (`cluster controller start`, which submits because
    /// it was typed, and the tunnel verbs, which read only where the
    /// controller runs): the accounting command is then not run. A run time
    /// that an earlier invocation recorded is used either way.
    public func observeControllerAndReason(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        recordedJobID: String?, history: ClusterControllerHistory?,
        daemonHostPresent: Bool, now: Date, askingTheAccounting: Bool = true
    ) async -> (
        controller: ClusterControllerObservation, reason: String?,
        runTime: ClusterControllerRunTime?
    ) {
        let (scheduler, reason) = await observeControllerAndReasonInTheQueue(
            site: site, configuration: configuration, recordedJobID: recordedJobID,
            daemonHostPresent: daemonHostPresent)
        let reconciled = Self.reconciledController(
            scheduler, recordedJobID: recordedJobID, history: history,
            timeLimit: ClusterEnvironmentRenderer.controllerTimeLimit(site), now: now)
        // A job that something outside ended, and that was never seen
        // serving: how long it ran says whether it was ended at startup.
        // The accounting is asked for that job alone.
        guard
            let decides = Self.jobWhoseRunTimeDecides(
                scheduler, recordedJobID: recordedJobID, history: history)
        else { return (reconciled, reason, nil) }
        // A job's run time does not change once it has ended. One that an
        // invocation read and recorded is not asked for again, so a later
        // failure of the accounting command does not undo what was read.
        let reading: ClusterControllerRunTime.Reading
        if let recorded = history?.recordedRunSeconds {
            reading = .seconds(recorded)
        } else if askingTheAccounting {
            reading = Self.settled(
                await controllerRunTime(site: site, jobID: decides.jobID),
                endFirstSeenAt: history?.endFirstSeenAt,
                grace: Self.accountingGrace(site), now: now)
        } else {
            return (reconciled, reason, nil)
        }
        let runTime = ClusterControllerRunTime(
            jobID: decides.jobID, endState: decides.state, reading: reading)
        return (Self.heldBackOverAShortRun(reconciled, runTime: runTime), reason, runTime)
    }

    /// How long an accounting that does not show a job as ended yet is
    /// waited for: the site's own figure for how far its accounting can be
    /// behind (`scheduler.slurm.accountingVisibilityGraceSeconds`).
    static func accountingGrace(_ site: ClusterSiteProfile) -> TimeInterval {
        guard case .slurm(let slurm) = site.scheduler else { return 0 }
        return TimeInterval(max(0, slurm.accountingVisibilityGraceSeconds))
    }

    /// An accounting that does not show the job as ended yet (`awaited`) is
    /// waited for only for so long: the grace, counted from when an
    /// invocation first recorded the job as ended, or from now where none
    /// has. After that the answer is one that could not be read, and the
    /// job is left as the scheduler gave it. So it is at once on a site
    /// whose profile gives no grace. Every other reading is as it was given.
    ///
    /// Without the wait, a site whose accounting is a minute behind and that
    /// ends every controller job at startup would get one more job from
    /// every repeat: each look would ask about the newest job only, which
    /// the accounting would not show yet.
    static func settled(
        _ reading: ClusterControllerRunTime.Reading, endFirstSeenAt: Date?,
        grace: TimeInterval, now: Date
    ) -> ClusterControllerRunTime.Reading {
        guard case .awaited(let reason) = reading else { return reading }
        guard grace > 0 else {
            return .unreadable(
                reason: reason + ", and the site profile gives its accounting no time "
                    + "to be behind the queue")
        }
        let waited = endFirstSeenAt.map { max(0, now.timeIntervalSince($0)) } ?? 0
        guard waited < grace else {
            return .unreadable(
                reason: reason + ", \(Int(waited)) seconds after these records first "
                    + "showed the job as ended")
        }
        return reading
    }

    // MARK: A job ended from outside, soon after it started

    /// A controller job that ran for less than this, that something outside
    /// the job ended, and that was never seen serving, is read as one that
    /// ended before serving. The server needs about this long to start and
    /// answer; a job ended sooner was ended at startup, and a new job would
    /// most likely be ended the same way.
    static let shortRunFloor = 300

    /// The recorded job whose run time decides how it is read, with the
    /// scheduler's word for how it ended, or nil where the run time decides
    /// nothing.
    ///
    /// `reconciledController` withholds a new submission over a job that
    /// ended on its own before serving. It leaves a job that something
    /// outside ended (`CANCELLED`, `TIMEOUT`, `PREEMPTED`, `NODE_FAIL`,
    /// `BOOT_FAIL`, `DEADLINE`) as the scheduler gave it, because that word
    /// says nothing about the job itself. Where every controller job is
    /// ended from outside within moments of starting (a site rule, an
    /// account limit, a node that fails each job it is given), `cluster
    /// ensure` under `--allow-controller-start` then submitted one more on
    /// every repeat.
    ///
    /// The run time is asked for only where the records name the job, the
    /// record that first named it was written by a build that records a
    /// job's life, no invocation saw it serving, it was not stopped from
    /// this Mac (a person who stops a job has said why it ended), and:
    /// - the queue shows that it ended with such a word, or
    /// - the queue does not show it, and an invocation saw it ended with
    ///   such a word before the queue forgot it.
    static func jobWhoseRunTimeDecides(
        _ scheduler: ClusterControllerObservation, recordedJobID: String?,
        history: ClusterControllerHistory?
    ) -> (jobID: String, state: String)? {
        guard let recordedJobID, let history, history.jobID == recordedJobID,
            history.isRecordedInFull, !history.wasSeenServing, !history.wasStoppedHere
        else { return nil }
        switch scheduler {
        case .failed(let jobID, let state) where jobID == recordedJobID:
            return endedOnItsOwnStates.contains(state) ? nil : (jobID, state)
        case .absent:
            guard let seen = history.lastSeenEndState, !endedOnItsOwnStates.contains(seen)
            else { return nil }
            return (recordedJobID, seen)
        case .failed, .pending, .running, .present, .endedBeforeServing, .unknown,
            .notApplicable:
            return nil
        }
    }

    /// The reading of a job in light of how long it ran. A job that ran for
    /// less than `shortRunFloor` is read as ended before serving, under the
    /// scheduler's own word for how it ended. A run time that could not be
    /// read changes nothing: an answer that was not given is not taken for
    /// a short run, and the observation says that it was not given
    /// (`ClusterObservedState.controllerAdvisories`).
    static func heldBackOverAShortRun(
        _ reconciled: ClusterControllerObservation, runTime: ClusterControllerRunTime
    ) -> ClusterControllerObservation {
        guard case .seconds(let seconds) = runTime.reading, seconds < shortRunFloor
        else { return reconciled }
        return .endedBeforeServing(jobID: runTime.jobID, state: runTime.endState)
    }

    /// `sacct -n -X -P -j <job> -o JobID,State,ElapsedRaw`: the job's own
    /// row and no step's, as `<job>|<state>|<seconds>`. The command is the
    /// one the site profile declares (`scheduler.slurm.commands.accounting`),
    /// and the built-in name where the profile leaves it empty. Nil where
    /// the site has no Slurm scheduler, the command is not one executable
    /// (a word that begins with `-` would be read by `ssh` on this Mac as
    /// an option of its own), or the job's number is not a number.
    static func controllerRunTimeArgv(site: ClusterSiteProfile, jobID: String) -> [String]? {
        guard let command = accountingCommand(site),
            jobID.range(of: #"\A[0-9]+\z"#, options: .regularExpression) != nil
        else { return nil }
        let argv = ClusterProvisioner.sshRemoteArgv(
            site: site,
            remoteWords: [
                command, "-n", "-X", "-P", "-j", jobID, "-o", "JobID,State,ElapsedRaw",
            ])
        return argv.isEmpty ? nil : argv
    }

    /// The site's accounting command, where it is one executable.
    static func accountingCommand(_ site: ClusterSiteProfile) -> String? {
        guard case .slurm(let slurm) = site.scheduler else { return nil }
        let declared = slurm.commands.accounting.trimmingCharacters(in: .whitespaces)
        let command = declared.isEmpty
            ? ClusterSiteProfile.SlurmSiteData.SchedulerCommands().accounting : declared
        return isOneExecutable(command) ? command : nil
    }

    /// The accounting's answer, read. Only a row that names the job counts,
    /// so a line a login script prints is passed over.
    ///
    /// - A row whose state is an end (`CANCELLED by 1000` is the
    ///   accounting's way of saying who), with a whole number of seconds:
    ///   that is how long the job ran.
    /// - No row for the job, or one row whose state is not an end
    ///   (`PENDING`, `RUNNING`): the accounting is behind the queue, which
    ///   showed the job as ended. Its figure is not one to judge by yet
    ///   (`awaited`): a pending row gives zero for a job that ran, and a
    ///   running one a figure that still grows.
    /// - Rows that do not agree, or a row with no whole number of seconds:
    ///   an answer that could not be read.
    ///
    /// The same row twice is one answer, whatever it says: two rows count as
    /// one where their state word and their seconds are the same. Neither of
    /// the last two readings is taken for a short run.
    static func parseControllerRunTime(
        exitCode: Int32, lines: [String], jobID: String
    ) -> ClusterControllerRunTime.Reading {
        guard exitCode == 0 else {
            return .unreadable(reason: "the accounting command exited \(exitCode)")
        }
        var seconds: Set<Int> = []
        var notEnded: [String] = []
        var rows = 0
        var unread = false
        var seen: Set<String> = []
        for line in lines {
            let fields = line.split(separator: "|", omittingEmptySubsequences: false)
                .map { $0.trimmingCharacters(in: .whitespaces) }
            guard fields.count == 3, fields[0] == jobID else { continue }
            let state = fields[1].split(separator: " ").first.map { $0.uppercased() } ?? ""
            guard seen.insert(state + "|" + fields[2]).inserted else { continue }
            rows += 1
            guard endStates.contains(state) else {
                notEnded.append(
                    state.isEmpty
                        ? "the accounting's row for the job gives no state"
                        : "the accounting shows the job as \(state)")
                continue
            }
            guard let value = Int(fields[2]), value >= 0 else {
                unread = true
                continue
            }
            seconds.insert(value)
        }
        if rows == 0 { return .awaited(reason: "the accounting gives no row for the job") }
        if notEnded.isEmpty, !unread, seconds.count == 1, let only = seconds.first {
            return .seconds(only)
        }
        if rows == 1, let why = notEnded.first { return .awaited(reason: why) }
        return .unreadable(
            reason: rows == 1
                ? "the accounting's row for the job gives no whole number of seconds"
                : "the accounting gave more than one row for the job, and they do not "
                    + "agree")
    }

    /// Ask the site's accounting how long a controller job ran. One short
    /// command, read once.
    public func controllerRunTime(
        site: ClusterSiteProfile, jobID: String
    ) async -> ClusterControllerRunTime.Reading {
        guard let argv = Self.controllerRunTimeArgv(site: site, jobID: jobID) else {
            return .unreadable(
                reason: Self.accountingCommand(site) == nil
                    ? "the site profile's accounting command is not one executable that "
                        + "can be run"
                    : "the job's id is not a plain number")
        }
        let result = await shell.run(argv)
        return Self.parseControllerRunTime(
            exitCode: result.exitCode, lines: result.lines, jobID: jobID)
    }

    // MARK: Controller jobs in a row that were never seen serving

    /// How many of the site's controller jobs in a row, the newest first,
    /// these records never saw serving. `controllers` is
    /// `ClusterOperationStore.controllers(forSite:)`, and `newest` is what
    /// was just observed of its first job.
    ///
    /// - The newest job is judged by what was just observed, because the
    ///   records are written after the look: one that is serving now ends
    ///   the row at once (the count is 0), and one that is queued, running,
    ///   still in the queue, or unread is not counted yet.
    /// - A job that was seen serving ends the row. So does a job about whose
    ///   life nothing is recorded (one that an older build recorded).
    /// - A job that was stopped from this Mac is passed over: a person ended
    ///   it, and it says nothing of the jobs before or after it.
    ///
    /// Nil where the site has no controller job, or the records name none.
    /// "Seen" is the word: a job is seen serving only by this Mac's `cluster
    /// ensure` or `cluster connect` run as far as the server, or by `cluster
    /// controller adopt` of a job that serves, so a job that served while
    /// none of them was run is counted.
    static func controllersNotSeenServingInARow(
        _ controllers: [ClusterControllerHistory], newest: ClusterControllerObservation,
        servingNow: Bool
    ) -> Int? {
        if case .notApplicable = newest { return nil }
        guard !controllers.isEmpty else { return nil }
        var count = 0
        for (index, job) in controllers.enumerated() {
            guard job.isRecordedInFull, !job.wasSeenServing else { break }
            if index == 0 {
                switch newest {
                case .running where servingNow:
                    return 0
                case .pending, .running, .present, .unknown:
                    continue
                case .failed, .absent, .endedBeforeServing, .notApplicable:
                    break
                }
            }
            if job.wasStoppedHere { continue }
            count += 1
        }
        return count
    }

    /// The queue's reason word for a job (`squeue`'s `%r`: `Resources`,
    /// `NonZeroExitCode`, `TimeLimit`), as an answer carries it: nil where
    /// the queue gave none, or gave `None`, which is its word for no
    /// reason.
    static func carriedReason(_ reason: String) -> String? {
        let word = reason.trimmingCharacters(in: .whitespaces)
        guard !word.isEmpty, word.caseInsensitiveCompare("None") != .orderedSame
        else { return nil }
        return word
    }

    /// The scheduler states of a controller job that ended on its own: the
    /// script or the server exited (`FAILED`, and `COMPLETED` where it
    /// exited with zero), or the job ran out of memory. A job the scheduler
    /// or a person ended (`TIMEOUT`, `CANCELLED`, `PREEMPTED`, `NODE_FAIL`,
    /// `BOOT_FAIL`, `DEADLINE`) is not among them: nothing about the job
    /// itself says a new one would end the same way.
    static let endedOnItsOwnStates: Set<String> = ["FAILED", "OUT_OF_MEMORY", "COMPLETED"]

    /// The scheduler's words for a job that has ended, however it ended. Any
    /// other word the queue shows is of a job that is still there: queued,
    /// running, suspended, held, or on its way out (`endingStates`).
    ///
    /// `REVOKED` is not among them. It is the word for a federated job's
    /// copy on one cluster, withdrawn there because a sibling cluster
    /// started the job: the job's work has not ended, and nothing is
    /// submitted beside it.
    static let endStates: Set<String> = [
        "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
        "OUT_OF_MEMORY", "PREEMPTED", "TIMEOUT",
    ]

    /// The scheduler's words for a job whose run is over and that has not
    /// left yet: `COMPLETING` (cleanup, and the epilog), and `STAGE_OUT` (a
    /// burst buffer's stage-out, which starts when the job completes, even
    /// where it failed). How the job ended is not shown until it has gone,
    /// and a stop does not end such a job.
    static let endingStates: Set<String> = ["COMPLETING", "STAGE_OUT"]

    /// What the queue shows of a controller job, as `cluster controller
    /// stop` needs it: whether the job is there for a stop to end.
    public enum ControllerQueueReading: Sendable, Equatable {
        /// The job is there to end: queued, running, suspended, or held.
        case live(state: String)
        /// `COMPLETING` or `STAGE_OUT`: the job is already on its way out,
        /// and how it ended is not shown until it has gone. A stop does not
        /// end such a job. `state` is the word the queue showed.
        case ending(state: String)
        /// The job has ended, and this is the scheduler's word for how.
        case ended(state: String)
        /// The queue answered, and does not show the job.
        case absent
        /// The queue could not be read.
        case unread
        /// The site has no controller job.
        case notApplicable
    }

    /// What one probe of the queue says of a job, for a stop.
    static func queueReading(_ probe: ControllerJobProbe) -> ControllerQueueReading {
        switch probe {
        case .state(let state, _):
            if endingStates.contains(state) { return .ending(state: state) }
            return endStates.contains(state) ? .ended(state: state) : .live(state: state)
        case .absent: return .absent
        case .unavailable, .unreadable, .conflicting: return .unread
        }
    }

    /// Read the queue once for a controller job, for a stop.
    public func controllerQueueReading(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        jobID: String
    ) async -> ControllerQueueReading {
        await controllerQueueReadingAndReason(
            site: site, configuration: configuration, jobID: jobID
        ).reading
    }

    /// `controllerQueueReading`, and beside it the queue's reason word for
    /// the job (`carriedReason`), where the queue showed the job and gave
    /// one.
    public func controllerQueueReadingAndReason(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        jobID: String
    ) async -> (reading: ControllerQueueReading, reason: String?) {
        guard site.topology == .daemonInJob, site.isSSHTransport else {
            return (.notApplicable, nil)
        }
        let probe = await controllerProbe(
            site: site, configuration: configuration, jobID: jobID)
        var reason: String?
        if case .state(_, let word) = probe { reason = Self.carriedReason(word) }
        return (Self.queueReading(probe), reason)
    }

    /// The scheduler's answer about the recorded controller job, in light of
    /// what this Mac's records say of that job's life.
    ///
    /// Two of the scheduler's answers license a new controller job: the job
    /// has ended (`failed`), or the queue does not show it (`absent`). For a
    /// job that never got as far as serving, a new job most likely ends as
    /// that one did, and `cluster ensure` under `--allow-controller-start`
    /// would submit one on every repeat. So such a job is read as
    /// `endedBeforeServing`, which the planner withholds a new submission
    /// over.
    ///
    /// A job is read that way only where the records name it, the record
    /// that first named it was written by a build that records a job's life
    /// (`isRecordedInFull`), no invocation saw it serving, and one of these
    /// holds:
    /// - the queue shows that it ended on its own (`endedOnItsOwnStates`).
    ///   What the queue shows is not excused by a stop: a job that
    ///   `scancel` ended reads `CANCELLED`;
    /// - the queue does not show it, and an invocation saw it ended on its
    ///   own before the queue forgot it;
    /// - the queue does not show it, no invocation saw how it ended, it was
    ///   not stopped from this Mac, and its time limit cannot have passed
    ///   since it was recorded. A job that could have run to its limit is
    ///   taken to have done so. Where the limit is not known, or is not a
    ///   positive length of time (Slurm reads zero as no limit), the job is
    ///   not taken to have reached it.
    ///
    /// Everything else is left as the scheduler said it: a job that served
    /// and then failed, one that ended at its time limit, one that was
    /// cancelled (while the queue shows it so, or where an invocation saw it
    /// so), and one about whose life nothing is recorded here.
    static func reconciledController(
        _ scheduler: ClusterControllerObservation, recordedJobID: String?,
        history: ClusterControllerHistory?, timeLimit: TimeInterval?, now: Date
    ) -> ClusterControllerObservation {
        guard let recordedJobID, let history, history.jobID == recordedJobID,
            history.isRecordedInFull, !history.wasSeenServing
        else { return scheduler }
        switch scheduler {
        case .failed(let jobID, let state) where jobID == recordedJobID:
            return endedOnItsOwnStates.contains(state)
                ? .endedBeforeServing(jobID: jobID, state: state) : scheduler
        case .absent:
            if let seen = history.lastSeenEndState {
                // The queue has forgotten the job, and the records have
                // not: the job is what it was when it was last seen.
                return endedOnItsOwnStates.contains(seen)
                    ? .endedBeforeServing(jobID: recordedJobID, state: seen) : scheduler
            }
            if history.wasStoppedHere { return scheduler }
            if let timeLimit, timeLimit > 0,
                now.timeIntervalSince(history.recordedAt) >= timeLimit
            {
                return scheduler
            }
            return .endedBeforeServing(jobID: recordedJobID, state: nil)
        case .failed, .pending, .running, .present, .endedBeforeServing, .unknown,
            .notApplicable:
            return scheduler
        }
    }

    /// How long after these records first named a controller job a queue
    /// that does not show the job is not taken at its word by the verbs
    /// that act on one reading (`leavingANewJobUnjudged`).
    static let newJobQueueGrace: TimeInterval = 60

    /// A queue can be late in showing a job it has just taken (a queue
    /// command that answers from a cache, say). `cluster controller start`
    /// read a job recorded seconds ago that the queue did not show yet as
    /// one that had ended, and submitted a second controller, and `cluster
    /// controller status` answered that it had failed.
    ///
    /// For those two verbs, a job that the records first named less than
    /// `newJobQueueGrace` ago, that the queue does not show, that was not
    /// stopped from this Mac, and that no invocation saw ended, is read as
    /// `unknown`: nothing is submitted over it, and the answer is a retry.
    ///
    /// `cluster ensure` does not use this. A job it submitted itself and
    /// then does not find is read a second time and answered as a failure
    /// (a ruling of its own), and one that another invocation submitted is
    /// withheld over, so it submits nothing either way.
    static func leavingANewJobUnjudged(
        _ controller: ClusterControllerObservation, history: ClusterControllerHistory?,
        now: Date
    ) -> ClusterControllerObservation {
        guard let history, !history.wasStoppedHere, history.lastSeenEndState == nil
        else { return controller }
        let age = now.timeIntervalSince(history.recordedAt)
        guard age >= 0, age < newJobQueueGrace else { return controller }
        switch controller {
        case .absent, .endedBeforeServing(_, nil):
            return .unknown(
                reason: "the queue does not show controller job \(history.jobID), which "
                    + "these records first named \(Int(age)) second(s) ago, and a queue "
                    + "can be late in showing a new job")
        case .endedBeforeServing, .pending, .running, .present, .failed, .unknown,
            .notApplicable:
            return controller
        }
    }

    /// What the scheduler alone says of the recorded controller job, and
    /// its reason word for the job (`carriedReason`), where it showed the
    /// job and gave one.
    private func observeControllerAndReasonInTheQueue(
        site: ClusterSiteProfile, configuration: ClusterProvisioningConfiguration,
        recordedJobID: String?, daemonHostPresent: Bool
    ) async -> (ClusterControllerObservation, String?) {
        guard site.topology == .daemonInJob, site.isSSHTransport else {
            return (.notApplicable, nil)
        }
        guard let recordedJobID, !recordedJobID.isEmpty else {
            // No job of OURS. A host file we cannot attribute is not proof of
            // life — but it is also not proof of death, so refuse to claim
            // `absent` (which would license starting a second controller).
            return (
                daemonHostPresent
                    ? .unknown(
                        reason: "a serverd.host record exists but no controller job is "
                            + "recorded for this site — it cannot be attributed")
                    : .absent,
                nil
            )
        }
        let probe = await controllerProbe(
            site: site, configuration: configuration, jobID: recordedJobID)
        let observation = Self.observation(of: probe, jobID: recordedJobID)
        // The reason is the queue's word about the state the queue gave.
        // Two states are answered under another word (`COMPLETING` as
        // `RUNNING`, `CONFIGURING` as `PENDING`), and beside that word the
        // reason would read as one for a state the queue did not give: a
        // job on its way out after a failure was `RUNNING`, with the reason
        // `NonZeroExitCode`.
        var reason: String?
        if case .state(let state, let word) = probe, observation.schedulerState == state {
            reason = Self.carriedReason(word)
        }
        return (observation, reason)
    }

    /// One probe of the queue for a recorded controller job, as an
    /// observation of that job.
    static func observation(
        of probe: ControllerJobProbe, jobID recordedJobID: String
    ) -> ClusterControllerObservation {
        switch probe {
        case .state(let state, let reason) where state == "PENDING" || state == "CONFIGURING":
            return .pending(jobID: recordedJobID, reason: reason)
        case .state(let state, _) where state == "RUNNING" || state == "COMPLETING":
            return .running(jobID: recordedJobID)
        case .state(let state, _) where Self.endStates.contains(state):
            return .failed(jobID: recordedJobID, state: state)
        case .state(let state, _):
            // The queue shows the job, and not as ended: suspended, stopped,
            // requeued, being resized, staging out, or a word this build
            // does not know. Read as `failed`, it licensed a new controller
            // job beside one that is still there.
            return .present(jobID: recordedJobID, state: state)
        case .absent:
            return .absent
        case .unavailable:
            return .unknown(
                reason: "the scheduler probe failed, so the job's state is unknown — "
                    + "an unproven death never licenses a resubmit")
        case .unreadable(let line):
            // What came back is shown: a site whose login script prints a
            // line on every command gets this answer on every repeat, and
            // the line is what says why.
            return .unknown(
                reason: "the queue's answer holds no line that gives the job's state "
                    + "(it begins: \(line)), so the job's state is unknown — an "
                    + "unproven death never licenses a resubmit")
        case .conflicting(let first, let second):
            return .unknown(
                reason: "the queue's answer holds two lines that give different states "
                    + "for the job (\(first) and \(second)), and which of them is the "
                    + "queue's is not known, so the job's state is unknown — an "
                    + "unproven death never licenses a resubmit")
        }
    }

    // MARK: Controller adoption (Phase C)

    /// The command that cancels a job on the site: the one the site profile
    /// declares (`scheduler.slurm.commands.cancel`), which is `scancel`
    /// unless the profile says otherwise. The engine cancels its own jobs
    /// with the same one (`STEERLAB_SLURM_SCANCEL`). The stop ran a literal
    /// `scancel`, so a site that wraps the command could declare its
    /// wrapper and have the stop ignore it.
    static func cancelCommand(for site: ClusterSiteProfile) -> String {
        guard case .slurm(let slurm) = site.scheduler else { return "scancel" }
        let declared = slurm.commands.cancel.trimmingCharacters(in: .whitespaces)
        return declared.isEmpty ? "scancel" : declared
    }

    /// Whether a declared cancel command is one word that names an
    /// executable: a name (`scancel`, `site-cancel`) or a path to one
    /// (`/opt/site/bin/scancel`), of letters, digits, `_`, `.`, `+`, and
    /// `-`, with `/` between the names of a path. The engine accepts a path
    /// for its own cancel command (`STEERLAB_SLURM_SCANCEL`), so a profile
    /// that declares one is a profile the engine works with. A word with a
    /// space, a quote, a line end, or anything a shell reads is not run,
    /// and neither is one that begins with `-`: the command is handed to
    /// `ssh` after the host, and `ssh` on this Mac reads a word that begins
    /// that way as an option of its own, so nothing would run on the site
    /// and the stop could still be answered as a cancellation. A word whose
    /// last name is `.` or `..` names a folder, and a shell reads `.` alone
    /// as its own command, which runs the lines of a file: the job's
    /// number would be the file's name.
    static func isOneExecutable(_ command: String) -> Bool {
        guard
            command.range(
                of: #"\A/?[A-Za-z0-9_.+][A-Za-z0-9_.+-]*(/[A-Za-z0-9_.+-]+)*\z"#,
                options: .regularExpression) != nil
        else { return false }
        let last = command.split(separator: "/").last.map(String.init) ?? command
        return last != "." && last != ".."
    }

    /// Stop a controller job. Narrowly typed, like every other remote step —
    /// there is deliberately no general `cluster exec` (§4.4).
    public func controllerStop(
        site: ClusterSiteProfile, jobID: String
    ) async -> ClusterOperationOutcome {
        guard site.topology == .daemonInJob, site.isSSHTransport else {
            return .skipped(
                "topology is \(site.topology.rawValue) — there is no controller job to stop")
        }
        let cancel = Self.cancelCommand(for: site)
        // One executable, by name or by path: never a shell string.
        guard Self.isOneExecutable(cancel) else {
            return ClusterOperationOutcome(
                succeeded: false,
                message: "the site profile's cancel command is not one executable, "
                    + "by name or by path (scancel, /opt/site/bin/scancel), so "
                    + "nothing was run; correct `scheduler.slurm.commands.cancel` "
                    + "in the site profile")
        }
        let argv = ClusterProvisioner.sshRemoteArgv(
            site: site, remoteWords: [cancel, jobID])
        guard !argv.isEmpty else {
            return ClusterOperationOutcome(
                succeeded: false, message: "site has no SSH host configured")
        }
        let result = await shell.run(argv)
        let transcript = ["$ " + ClusterProvisioner.displayCommand(argv)] + result.lines
        guard result.succeeded else {
            return ClusterOperationOutcome(
                succeeded: false,
                // What the command said: whether the job is gone is in its
                // words.
                message: ClusterCommandWords.describing(
                    "\(cancel) exited \(result.exitCode) — the job may already be gone",
                    exitCode: result.exitCode, lines: result.lines),
                transcript: transcript, exitCode: result.exitCode)
        }
        return ClusterOperationOutcome(
            succeeded: true,
            message: "cancelled controller job \(jobID)", transcript: transcript)
    }

    /// Whether a hand-started job may be recorded as this site's controller.
    /// Pure, so every branch is covered by fixtures rather than by ssh.
    ///
    /// The doctrine mirrors the rest of the controller layer: the SCHEDULER is
    /// the authority on whether the job exists, and a host record only counts
    /// once the scheduler says the job that owns it is running. A job the
    /// scheduler will not vouch for is never adopted — recording it would make
    /// every later inspection believe in a controller that may not exist, and
    /// the planner would then never start the real one.
    ///
    /// Returns nil when the job is adoptable, or the refusal reason.
    public static func controllerAdoptionRefusal(
        controller: ClusterControllerObservation,
        daemonHost: ClusterDaemonHostObservation,
        serverHTTP: ClusterServerHTTPObservation?
    ) -> String? {
        switch controller {
        case .notApplicable:
            return "this site's topology has no controller job to adopt"
        case .absent:
            return "the scheduler does not know this job — it has left the queue"
        case .failed(_, let state):
            return "the scheduler reports the job as \(state)"
        case .endedBeforeServing(_, let state):
            return state.map { "the scheduler reports the job as \($0)" }
                ?? "the scheduler does not know this job — it has left the queue"
        case .unknown(let reason):
            return "the job's state could not be read (\(reason)), so it cannot be verified"
        case .pending, .present:
            // A queued job IS this site's controller-to-be. Recording it is
            // exactly what stops a later `ensure` submitting a second one.
            // So is one the queue shows under another word that is not an
            // end (suspended, requeued): it is still there.
            return nil
        case .running:
            break
        }
        // A RUNNING controller must have published where it runs; otherwise
        // the forward has nowhere to point and "adopted" would mean nothing.
        switch daemonHost {
        case .current:
            break
        case .absent:
            return "the job is running but has not published a serverd.host record yet"
        case .stale(_, let reason):
            return "the serverd.host record cannot be trusted (\(reason))"
        case .notApplicable:
            return "this site's topology publishes no serverd.host record"
        }
        // If something IS answering on the endpoint, it must be this site's
        // server in working order. What is not is another server, to which
        // adopting would attach this site, or this site's own server saying
        // that it is not configured (the engine's 503). The words cover
        // both: they used to say "a different identity" of either.
        if case .identityMismatch(let reason) = serverHTTP {
            return "what answers at the endpoint is not this site's server in working "
                + "order (\(reason))"
        }
        return nil
    }

    /// Verify a hand-started controller job against the scheduler, the
    /// `serverd.host` record, and (when a forward is already up) the endpoint's
    /// identity. Does NOT record anything — persistence is the caller's, so
    /// this stays a pure observation with a verdict.
    public func adoptController(
        site: ClusterSiteProfile,
        configuration: ClusterProvisioningConfiguration,
        jobID: String,
        endpointProbe: (any ClusterEndpointProbe)? = nil,
        baseURL: URL? = nil,
        token: String? = nil
    ) async -> ClusterControllerAdoptionOutcome {
        let trimmed = jobID.trimmingCharacters(in: .whitespacesAndNewlines)
        let host = await readDaemonHost(site: site)
        // The scheduler's answer alone: the job a person names to adopt is
        // not one whose life this Mac's records describe.
        let (controller, queueReason) = await observeControllerAndReasonInTheQueue(
            site: site, configuration: configuration, recordedJobID: trimmed,
            daemonHostPresent: host != nil)
        let daemonHost = site.topology == .daemonInJob
            ? Self.classifyDaemonHost(host: host, controller: controller)
            : .notApplicable
        var serverHTTP: ClusterServerHTTPObservation?
        if let endpointProbe, let baseURL {
            // The one sorting of a probe. This used to be a sorting of its
            // own that never made `identityMismatch`, so the refusal for an
            // endpoint that answers as something else was never reached, and
            // a controller was recorded while something else answered.
            serverHTTP = await endpointProbe.probe(baseURL: baseURL, token: token)
                .serverHTTP(noAnswer: "no answer")
        }
        let refusal = Self.controllerAdoptionRefusal(
            controller: controller, daemonHost: daemonHost, serverHTTP: serverHTTP)
        return ClusterControllerAdoptionOutcome(
            jobID: trimmed,
            verified: refusal == nil,
            refusalReason: refusal,
            controller: controller,
            queueReason: queueReason,
            daemonHost: daemonHost,
            serverHTTP: serverHTTP,
            outcome: ClusterOperationOutcome(
                succeeded: refusal == nil,
                message: refusal ?? "controller job \(trimmed) verified — "
                    + "\(controller.summary), host \(daemonHost.summary)"),
            refusedAtTheEndpoint: refusal != nil
                && Self.controllerAdoptionRefusal(
                    controller: controller, daemonHost: daemonHost, serverHTTP: nil) == nil)
    }

    /// The daemon-host read command — the TUNNEL's own remote-read
    /// convention (`ssh … <host> cat <quoted path>`), so the setup path and
    /// the tunnel ask the far side the same question the same way.
    public static func daemonHostReadArgv(site: ClusterSiteProfile) -> [String]? {
        guard case .ssh(let host, let proxyJump, _, _) = site.transport else { return nil }
        let trimmed = host.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        return [ClusterProvisioner.sshExecutablePath]
            + ClusterTunnel.remoteReadArguments(
                host: trimmed, proxyJump: proxyJump, path: site.daemonHostFilePath)
    }

    /// Read `<metadataRoot>/serverd.host`. Nil when there is nothing to read
    /// (or the read failed) — the caller decides what that means.
    public func readDaemonHost(site: ClusterSiteProfile) async -> String? {
        guard site.topology == .daemonInJob, site.isSSHTransport else { return nil }
        guard let argv = Self.daemonHostReadArgv(site: site) else { return nil }
        let result = await shell.run(argv)
        guard result.succeeded, !result.text.isEmpty else { return nil }
        return result.text
    }

    /// Read `<metadataRoot>/serverd.host` and decide whether it can be
    /// trusted, given what the scheduler says about the controller job.
    public func observeDaemonHost(
        site: ClusterSiteProfile, controller: ClusterControllerObservation
    ) async -> ClusterDaemonHostObservation {
        guard site.topology == .daemonInJob, site.isSSHTransport else {
            return .notApplicable
        }
        return Self.classifyDaemonHost(
            host: await readDaemonHost(site: site), controller: controller)
    }

    /// Pure half: a host record is only CURRENT when the scheduler says the
    /// job that owns it is running. Every other answer is stale-with-a-reason
    /// — a stale host file must never pass for proof of life (§7.10).
    public static func classifyDaemonHost(
        host: String?, controller: ClusterControllerObservation
    ) -> ClusterDaemonHostObservation {
        guard let host, !host.isEmpty else { return .absent }
        switch controller {
        case .running:
            return .current(host: host)
        case .pending:
            return .stale(
                host: host,
                reason: "written by an earlier controller job — the current job is "
                    + "still queued")
        case .present(_, let state):
            return .stale(
                host: host,
                reason: "the queue shows the controller job as \(state), which is "
                    + "not running")
        case .absent, .failed, .endedBeforeServing:
            return .stale(
                host: host,
                reason: "the controller job that wrote it is no longer running")
        case .unknown, .notApplicable:
            return .stale(
                host: host,
                reason: "the controller job's state could not be read, so this "
                    + "record cannot be confirmed current")
        }
    }

    // MARK: Token import (§7.11 — straight into the secret store)

    /// Read the remote token over the authenticated ControlMaster and put it
    /// in the secret store. The value never enters a return value, a record,
    /// a transcript, or a log line.
    public func importRemoteToken(
        site: ClusterSiteProfile, tokenKey: String, overwriteExisting: Bool = false
    ) async -> ClusterTokenImportOutcome {
        guard site.isSSHTransport else {
            return .unavailable(reason: "direct transport — no remote token to import")
        }
        // Presence, not the value: "do we already have one?" must not read
        // (and so must not prompt for) a secret this branch immediately drops.
        if !overwriteExisting, secrets.hasToken(forKey: tokenKey) {
            return .alreadyPresent
        }
        let argv = ClusterProvisioner.sshRemoteArgv(
            site: site, remoteWords: ["cat", Self.remoteTokenPath])
        guard !argv.isEmpty else {
            return .unavailable(reason: "site has no SSH host configured")
        }
        let result = await shell.run(argv)
        guard result.succeeded, !result.text.isEmpty else {
            // No line of this command's output is quoted, here or anywhere:
            // what it prints is the token.
            return .unavailable(
                reason: "could not read \(Self.remoteTokenPath) — complete "
                    + "authentication, then retry")
        }
        do {
            try secrets.store(result.text, forKey: tokenKey)
        } catch {
            // Deliberately does not interpolate the value into the reason.
            // The token WAS read: this is not a token that is not there yet.
            return .notStored(
                reason: "the token could not be saved to the Keychain "
                    + "(\(error.localizedDescription))")
        }
        return .imported
    }
}
