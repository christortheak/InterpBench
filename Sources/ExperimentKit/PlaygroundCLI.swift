import Foundation
import SteeringKit

/// `steerlab-cli playground` — the app's playground from the command line
/// (public issue #23): start a GPU session, load a model, steer it, and
/// converse, on a cluster site (`--site`), on this Mac's Python engine
/// (`--local`), or on any other workbench engine by address (`--url`).
///
/// One implementation over the routes the app's playground already uses. A
/// cluster and a Mac differ in one step: a cluster needs a GPU session before
/// a model can load, and a workstation's engine loads it directly. Everything
/// after the load is the same request.
///
/// The family is exploratory and says so everywhere. Strengths are free here:
/// there is no cap, and no sweep or validation is asked for first. What a
/// transcript records is what makes a setting that looked interesting
/// repeatable, never evidence (`PlaygroundTranscript`).
enum PlaygroundCLI {

    static let program = "steerlab-cli"
    static let verbs = [
        "start", "status", "stop", "load", "unload", "say", "seed", "edit", "branch", "show",
    ]
    /// The verbs that read or write a transcript, and so need a workspace.
    static let transcriptVerbs: Set<String> = ["say", "seed", "edit", "branch", "show"]
    /// The permission flag a GPU session needs: a session spends allocation.
    static let allowSessionFlag = "--allow-gpu-session"
    /// The permission flag a load that downloads first needs.
    static let allowDownloadFlag = "--allow-download"
    static let defaultMaxTokens = 512
    static let defaultPromptMode = "chatAssistant"

    /// A refusal, a wait, or a failure, with its own state and exit code.
    struct Refusal: Error, Sendable {
        var state: SteerLabCLIState
        var code: String
        var reason: String
        var repairAction: String
        var payload: [String: JSONValue] = [:]
        /// True when the command changed something before it stopped: a
        /// session that was asked for and is still queued is a wait, and the
        /// request for it was made.
        var changed = false
    }

    // MARK: - Arguments

    struct Arguments {
        let verb: String
        /// Each flag as typed, in order, with its value when it takes one.
        let flags: [(name: String, value: String?)]
        /// The tokens that are neither a flag nor a flag's value.
        let positionals: [String]

        /// Walk the tokens once, by the verb's declared flags: a flag that
        /// takes a value takes the token after it, and every other token is
        /// a flag of its own or a bare word. The shared parser has already
        /// refused a value that is one of the verb's own flags (`--text
        /// --continue`), so a turn that begins with one goes in `--text-file`.
        init(_ args: [String]) {
            verb = args.first ?? ""
            let tokens = Array(args.dropFirst())
            let valueFlags =
                ExperimentCLIParser.spec(namespace: "playground", verb: verb)?.valueFlags ?? []
            var flags: [(name: String, value: String?)] = []
            var positionals: [String] = []
            var index = 0
            while index < tokens.count {
                let token = tokens[index]
                if valueFlags.contains(token) {
                    flags.append((token, index + 1 < tokens.count ? tokens[index + 1] : nil))
                    index += 2
                } else if token.hasPrefix("--") {
                    flags.append((token, nil))
                    index += 1
                } else {
                    positionals.append(token)
                    index += 1
                }
            }
            self.flags = flags
            self.positionals = positionals
        }

        func value(_ name: String) -> String? {
            flags.first { $0.name == name }?.value
        }

        func has(_ name: String) -> Bool { flags.contains { $0.name == name } }

        /// The named flags that were typed with a value, as a shell reads
        /// them back, each with a leading space: ` --gres a100:1 --walltime
        /// 02:00:00`. Empty when none was typed. A repair that stands in
        /// for this command, with one flag added, repeats what it asked for.
        func repeating(_ names: [String]) -> String {
            names.compactMap { name in
                value(name).map { " \(name) \(CommandLineLink.shellQuoted($0))" }
            }.joined()
        }
    }

    /// What `playground start` asks the cluster for.
    static let sessionSettingFlags = [
        "--gres", "--partition", "--walltime", "--idle-minutes", "--memory", "--cpus",
    ]
    /// What `playground load` asks of the model beside its name.
    static let loadSettingFlags = ["--revision", "--dtype"]

    /// One steering cell as it was typed: `--vector`, then its `--layer`,
    /// `--strength`, and optionally `--mode` and `--centering`.
    struct CellRequest: Equatable {
        var vector: String
        /// Nil for `--layer all`, which only an ablation takes.
        var layer: Int?
        var allLayers = false
        var strength: Double?
        var mode: InterventionPlan.Mode = .add
        var centering: String?
    }

    static func usage(_ verb: String) -> String {
        ExperimentCLIParser.spec(namespace: "playground", verb: verb)
            .map { ExperimentCLIHelp.synopsis($0) } ?? "\(program) playground --help"
    }

    /// Read the steering cells in the order they were typed. Each `--vector`
    /// starts a cell, and the cell flags after it belong to it.
    static func cellRequests(_ arguments: Arguments) throws -> [CellRequest] {
        var cells: [CellRequest] = []
        func malformed(_ reason: String) -> ExperimentError {
            .malformed(
                reason,
                repair: "Give each cell as --vector <artifact> --layer <n> --strength <s> "
                    + "[--mode add|ablate] [--centering neutralMean]; repeat the group for "
                    + "another cell.")
        }
        for (flag, value) in arguments.flags {
            switch flag {
            case "--vector":
                guard let value else { throw malformed("--vector needs a vector artifact.") }
                cells.append(CellRequest(vector: value))
            case "--layer", "--strength", "--mode", "--centering":
                guard let value else { throw malformed("\(flag) needs a value.") }
                guard !cells.isEmpty else {
                    throw malformed(
                        "\(flag) came before any --vector, so there is no cell for it "
                            + "to belong to.")
                }
                var cell = cells[cells.count - 1]
                switch flag {
                case "--layer":
                    if value == "all" {
                        cell.allLayers = true
                        cell.layer = nil
                    } else if let layer = Int(value), layer >= 0 {
                        cell.layer = layer
                        cell.allLayers = false
                    } else {
                        throw malformed(
                            "--layer \(value) is not a layer: give a whole number from 0, "
                                + "or `all` for an ablation at every layer.")
                    }
                case "--strength":
                    guard let strength = Double(value), strength.isFinite else {
                        throw malformed("--strength \(value) is not a number.")
                    }
                    cell.strength = strength
                case "--mode":
                    guard let mode = InterventionPlan.Mode(rawValue: value) else {
                        throw malformed("--mode \(value) is not a mode: use add or ablate.")
                    }
                    cell.mode = mode
                default:
                    guard ["neutralMean", "none"].contains(value) else {
                        throw malformed(
                            "--centering \(value) is not a centering: use neutralMean or none.")
                    }
                    cell.centering = value == "none" ? nil : value
                }
                cells[cells.count - 1] = cell
            default:
                continue
            }
        }
        for cell in cells {
            guard cell.strength != nil else {
                throw malformed("The cell for \(cell.vector) has no --strength.")
            }
            guard cell.layer != nil || cell.allLayers else {
                throw malformed("The cell for \(cell.vector) has no --layer.")
            }
            if cell.allLayers, cell.mode != .ablate {
                throw malformed(
                    "--layer all is for an ablation. A cell that adds a vector adds it "
                        + "at one layer (and the layers --band-width puts around it).")
            }
            if cell.centering != nil, cell.mode != .ablate {
                throw malformed(
                    "--centering changes the direction an ablation removes, and the cell "
                        + "for \(cell.vector) adds its vector.")
            }
        }
        return cells
    }

    // MARK: - Where the engine is

    struct Target {
        var client: ClusterClient
        var endpoint: URL
        /// `site`, `url`, or `local`.
        var kind: String
        var siteID: String?
        /// The flags that name this engine again, as the command gave them.
        var flags: String
        /// The same, for a command handed back to be run: a local engine is
        /// found through the workspace it serves, so the command names that
        /// workspace. A command that left it out, run from another shell,
        /// found no engine or another workspace's.
        var repairFlags: String

        var payload: [String: JSONValue] {
            var payload: [String: JSONValue] = [
                "target": .string(kind), "endpoint": .string(endpoint.absoluteString),
            ]
            if let siteID { payload["site"] = .string(siteID) }
            return payload
        }
    }

    /// Test seam: the stored token for an address, in place of the Keychain,
    /// so a test never reads a person's credentials.
    @TaskLocal static var storedTokenOverride: (@Sendable (String) -> String?)?

    static let localEngineRepair =
        "Start the Python engine for this workspace from the app (Engine Setup, then "
        + "Start), then run this command again. An agent does not start a server on its own."

    static func resolveTarget(
        _ arguments: Arguments, sink: ExperimentCLISink, workspaceRoot: URL,
        workspaceResolved: Bool
    ) async throws -> Target {
        let site = arguments.value("--site")
        let url = arguments.value("--url")
        let local = arguments.has("--local")
        let chosen = [site != nil, url != nil, local].filter { $0 }.count
        guard chosen == 1 else {
            throw ExperimentError.malformed(
                chosen == 0
                    ? "playground \(arguments.verb) needs to know which engine to use."
                    : "playground \(arguments.verb) takes one engine, and more than one "
                        + "of --site, --url, and --local was given.",
                repair: "Pass exactly one of --site <id> (a saved cluster site), --local "
                    + "(the Python engine on this Mac), or --url <server> (any other "
                    + "workbench engine).")
        }
        let session = ExperimentCLIRunner.remoteSessionOverride
        func client(_ endpoint: URL, token: String?) -> ClusterClient {
            ClusterClient(
                profile: ClusterConnectionProfile(baseURL: endpoint), token: token,
                session: session ?? .shared, streamSession: session)
        }
        if let site {
            let resolved: ClusterRemoteSiteResolution
            do {
                resolved = try await ClusterRemoteSiteResolver.resolve(reference: site)
            } catch ClusterLifecycleError.unknownSite(let reference) {
                throw Refusal(
                    state: .notFound, code: "unknownSite",
                    reason: "There is no saved cluster site named \(reference).",
                    repairAction: "\(program) cluster sites --json  (the saved sites)")
            }
            // Presence and provenance only, never the token.
            sink.err("playground: \(resolved.redactedSummary)\n")
            return Target(
                client: client(resolved.baseURL, token: resolved.token),
                endpoint: resolved.baseURL, kind: "site", siteID: resolved.siteID,
                flags: "--site \(resolved.siteID)", repairFlags: "--site \(resolved.siteID)")
        }
        if let url {
            guard let parsed = URL(string: url), parsed.scheme != nil, parsed.host != nil else {
                throw ExperimentError.malformed(
                    "--url \(url) is not a server address.",
                    repair: "Give the engine's address with its scheme, for example "
                        + "--url http://127.0.0.1:8080.")
            }
            // A token is never typed on the command line: it comes from the
            // Keychain item saved for this address, or from the environment.
            let token =
                (storedTokenOverride
                    ?? { ClusterTokenStore.load(key: ClusterTokenStore.key(forURLString: $0)) })(
                    parsed.absoluteString)
                ?? ProcessInfo.processInfo.environment["STEERLAB_AUTH_TOKEN"]
            return Target(
                client: client(parsed, token: token), endpoint: parsed, kind: "url",
                flags: "--url \(parsed.absoluteString)",
                repairFlags: "--url \(parsed.absoluteString)")
        }
        guard workspaceResolved else {
            throw Refusal(
                state: .refused, code: ExperimentCLIRunner.noWorkspaceCode,
                reason: "--local finds this Mac's Python engine through the workspace it "
                    + "serves, and no workspace is resolved.",
                repairAction: ExperimentCLIRunner.noWorkspaceRepair)
        }
        let pidfile = LocalServerPidfile.url(workspaceRoot: workspaceRoot)
        guard let contents = try? String(contentsOf: pidfile, encoding: .utf8),
            let record = LocalServerPidfile.parse(contents),
            let endpoint = URL(string: "http://127.0.0.1:\(record.port)")
        else {
            throw Refusal(
                state: .notFound, code: "localEngineNotRunning",
                reason: "No Python engine is recorded as running for the workspace at "
                    + "\(workspaceRoot.path).",
                repairAction: localEngineRepair)
        }
        let target = Target(
            client: client(endpoint, token: nil), endpoint: endpoint, kind: "local",
            flags: "--local",
            repairFlags: "--local --workspace "
                + CommandLineLink.shellQuoted(workspaceRoot.path))
        // The record names a port. What answers there has to be the engine
        // that serves THIS workspace: a record left behind by an engine that
        // has stopped can name a port that another workspace's engine, or
        // another program, has since taken.
        let info: RemoteServerInfo
        do {
            info = try await target.client.serverInfo()
        } catch {
            // Nothing listens, or what listens is not the engine the app
            // starts for a workspace (which asks for no token), or is not a
            // SteerLab engine at all.
            var said =
                (error as? URLError).map { "nothing answers there (\($0.localizedDescription))" }
                ?? "what answers there is not this workspace's engine"
            if case .badResponse(let status, _)? = error as? ClusterClient.ClientError,
                status == 401 || status == 403
            {
                // Only a 401 is about a token. A 403 is a refusal for another
                // reason, and the app's engine gives this client neither.
                said =
                    "what answers there "
                    + (status == 401 ? "asks for a token" : "refuses this client")
                    + " (HTTP \(status)), which the engine the app starts for a "
                    + "workspace does not, so it is not this workspace's engine"
            }
            throw Refusal(
                state: .notFound, code: "localEngineNotRunning",
                reason: "The Python engine recorded for the workspace at "
                    + "\(workspaceRoot.path) is on \(endpoint.absoluteString), and \(said).",
                repairAction: localEngineRepair, payload: target.payload)
        }
        guard let serves = info.root, sameFolder(serves, workspaceRoot.path) else {
            throw Refusal(
                state: .notFound, code: "localEngineNotRunning",
                reason: "The record of a Python engine for the workspace at "
                    + "\(workspaceRoot.path) names \(endpoint.absoluteString), and the "
                    + "engine that answers there serves "
                    + (info.root ?? "a place it does not name")
                    + ". The record is left over from an engine that has stopped.",
                repairAction: localEngineRepair, payload: target.payload)
        }
        return target
    }

    /// Whether two paths name one folder on this Mac. Where both are there,
    /// it is asked of the folders themselves, so a spelling through a link,
    /// or in another letter case on a volume that ignores case, is the same
    /// folder. Where one is not there, by where the two paths lead.
    static func sameFolder(_ one: String, _ other: String) -> Bool {
        var first = stat()
        var second = stat()
        if stat(one, &first) == 0, stat(other, &second) == 0 {
            return first.st_dev == second.st_dev && first.st_ino == second.st_ino
        }
        return PlaygroundTranscript.leadsTo(PlaygroundTranscript.lexical(one))
            == PlaygroundTranscript.leadsTo(PlaygroundTranscript.lexical(other))
    }

    // MARK: - Talking to the engine

    /// The engine's own sentence out of an error body, when it wrote one.
    static func detail(_ body: String) -> String {
        // A refusal the engine typed (`{"code", "reason", "repairAction"}`).
        if let typed = ClusterClient.engineRefusal(status: 400, data: Data(body.utf8)) {
            return typed.reason
        }
        if case .badResponse(_, let text) = ClusterClient.unwrappingDetail(
            .badResponse(0, body))
        {
            return text
        }
        return body
    }

    /// Run one engine call, and give every way it can go wrong a state.
    static func engine<T>(
        _ target: Target, _ what: String, _ call: () async throws -> T
    ) async throws -> T {
        do {
            return try await call()
        } catch let refusal as Refusal {
            throw refusal
        } catch let refusal as ClusterClient.EngineRefusal {
            throw refusal
        } catch let error as ClusterClient.ClientError {
            switch error {
            case .badResponse(401, _):
                throw Refusal(
                    state: .needsHumanAuthentication, code: "tokenRefused",
                    reason: "The engine at \(target.endpoint.absoluteString) refused "
                        + "this client's token (HTTP 401) while \(what).",
                    repairAction: target.kind == "site"
                        ? "A person stores the site's current token: \(program) cluster "
                            + "token set \(target.siteID ?? "<site>")"
                        : "A person stores the engine's token in the Keychain for this "
                            + "address, or sets STEERLAB_AUTH_TOKEN in this shell.",
                    payload: target.payload)
            case .badResponse(let status, let body) where (400..<500).contains(status):
                throw Refusal(
                    state: .refused, code: "engineRefused",
                    reason: "The engine refused \(what) (HTTP \(status)): \(detail(body))",
                    repairAction: "Read the engine's sentence above. Check the engine "
                        + "with: \(program) playground status \(target.repairFlags) --json",
                    payload: target.payload)
            case .badResponse(let status, let body):
                throw Refusal(
                    state: .failed, code: "engineFailed",
                    reason: "The engine failed while \(what) (HTTP \(status)): "
                        + detail(body),
                    repairAction: "Read the engine's sentence above. Where it names "
                        + "something in the request, change that and run the command "
                        + "again. Otherwise check the engine with: \(program) playground "
                        + "status \(target.repairFlags) --json",
                    payload: target.payload)
            case .interruptedStream:
                throw Refusal(
                    state: .failed, code: "streamInterrupted",
                    reason: "The engine's answer stopped before it was complete while "
                        + "\(what): the GPU session ended or was cancelled, its time "
                        + "limit ran out, or the connection dropped.",
                    repairAction: "Check the session with: \(program) playground status "
                        + "\(target.repairFlags) --json",
                    payload: target.payload)
            default:
                throw Refusal(
                    state: .failed, code: "engineFailed",
                    reason: "\(what) failed: \(error.description)",
                    repairAction: "Check the engine with: \(program) playground status "
                        + "\(target.repairFlags) --json",
                    payload: target.payload)
            }
        } catch is DecodingError {
            // An answer that is not the one this route gives: the address is
            // not a SteerLab engine, or the engine is one this client cannot
            // read.
            throw Refusal(
                state: .failed, code: "unexpectedAnswer",
                reason: "What answered at \(target.endpoint.absoluteString) while \(what) "
                    + "was not an answer a SteerLab engine gives.",
                repairAction: target.kind == "url"
                    ? "Check the address given with --url. \(program) remote capabilities "
                        + "\(target.repairFlags) --json says what answers there."
                    : "\(program) remote capabilities \(target.repairFlags) --json says what "
                        + "answers there, and the engine's version.",
                payload: target.payload)
        } catch let error as URLError {
            // A connection that was made and then lost is an answer that
            // stopped, on any engine. Only a connection that could not be
            // made says a local engine is not running.
            if error.code == .networkConnectionLost {
                throw Refusal(
                    state: .failed, code: "streamInterrupted",
                    reason: "The connection to the engine at "
                        + "\(target.endpoint.absoluteString) was lost while \(what) "
                        + "(\(error.localizedDescription)).",
                    repairAction: "Check the engine with: \(program) playground status "
                        + "\(target.repairFlags) --json",
                    payload: target.payload)
            }
            if target.kind == "local", error.code == .cannotConnectToHost {
                throw Refusal(
                    state: .notFound, code: "localEngineNotRunning",
                    reason: "The Python engine recorded for this workspace does not "
                        + "answer at \(target.endpoint.absoluteString) "
                        + "(\(error.localizedDescription)).",
                    repairAction: localEngineRepair, payload: target.payload)
            }
            throw Refusal(
                state: .degraded, code: "engineUnreachable",
                reason: "The engine at \(target.endpoint.absoluteString) could not be "
                    + "reached while \(what) (\(error.localizedDescription)).",
                repairAction: target.kind == "site"
                    ? "\(program) cluster ensure \(target.siteID ?? "<site>") --json  "
                        + "(reports what the site needs), then run this command again."
                    : "Check that the engine is running at that address, then run this "
                        + "command again.",
                payload: target.payload)
        }
    }

    static func json<T: Encodable>(_ value: T) -> JSONValue {
        guard let data = try? JSONEncoder().encode(value),
            let decoded = try? JSONDecoder().decode(JSONValue.self, from: data)
        else { return .null }
        return decoded
    }

    static func enginePayload(_ capabilities: ClusterCapabilities) -> JSONValue {
        var engine: [String: JSONValue] = [:]
        if let name = capabilities.engine { engine["name"] = .string(name) }
        if let version = capabilities.runningEngineVersion ?? capabilities.serverVersion {
            engine["version"] = .string(version)
        }
        if let commit = capabilities.deployedBuildCommit { engine["buildCommit"] = .string(commit) }
        if let role = capabilities.serverRole { engine["role"] = .string(role) }
        engine["gpuSessions"] = .bool(capabilities.supportsGPUSession)
        return .object(engine)
    }

    static func loadedModelsPayload(_ models: [RemoteLoadedModel]) -> JSONValue {
        .array(
            models.map { model in
                var entry: [String: JSONValue] = ["modelID": .string(model.modelID)]
                if let revision = model.revision { entry["revision"] = .string(revision) }
                if let dtype = model.dtype { entry["dtype"] = .string(dtype) }
                if let device = model.device { entry["device"] = .string(device) }
                if let layers = model.numLayers { entry["layers"] = .number(Double(layers)) }
                if model.loading == true { entry["loading"] = .bool(true) }
                if model.busy == true { entry["busy"] = .bool(true) }
                return .object(entry)
            })
    }

    // MARK: - GPU sessions

    enum SessionReading: Equatable {
        /// `ready`, `busy`, or `idle`: a model can load and generate.
        case usable
        /// `queued` or `starting`.
        case coming
        case ending
        /// `ended`, `failed`, or no record at all.
        case none
        /// A state this client does not know, or the controller's `unknown`.
        case unclear
    }

    static func reading(_ record: GPUSessionRecord?) -> SessionReading {
        guard let record else { return .none }
        switch record.state {
        case "ready", "busy", "idle": return .usable
        case "queued", "starting": return .coming
        case "ending": return .ending
        case "ended", "failed": return .none
        default: return .unclear
        }
    }

    static func sessionSentence(_ record: GPUSessionRecord) -> String {
        var parts = ["GPU session is \(record.state)"]
        if let job = record.slurmJobID { parts.append("scheduler job \(job)") }
        if let gpu = record.gpuType ?? record.gres { parts.append(gpu) }
        if let idle = record.idleRemainingSeconds {
            parts.append("\(max(idle / 60, 0)) min of idle time left")
        }
        if let left = record.remainingWalltimeDescription() { parts.append(left) }
        var sentence = parts.joined(separator: ", ")
        if let detail = record.stateDetail, !detail.isEmpty { sentence += " (\(detail))" }
        return sentence
    }

    /// Refuse, or say to wait, unless a model can load and generate now.
    static func requireUsableSession(
        _ target: Target, capabilities: ClusterCapabilities, for what: String
    ) async throws -> GPUSessionRecord? {
        guard capabilities.supportsGPUSession else { return nil }
        let record = try await engine(target, "reading the GPU session") {
            try await target.client.gpuSessionStatus()
        }
        var payload = target.payload
        if let record { payload["session"] = json(record) }
        switch reading(record) {
        case .usable:
            return record
        case .coming:
            throw Refusal(
                state: .pending, code: "sessionStarting",
                reason: "The \(sessionSentence(record!)), so \(what) has to wait for it.",
                repairAction: "\(program) playground status \(target.repairFlags) --json  "
                    + "(repeat until it reports the session ready), then run this "
                    + "command again.",
                payload: payload)
        case .ending, .none:
            let ending = reading(record) == .ending
            throw Refusal(
                state: .refused, code: "noGPUSession",
                reason: "This engine runs models in a GPU session, and none is running"
                    + (record.map { " (the last one is \($0.state))" } ?? "")
                    + ", so \(what) has nowhere to run.",
                repairAction: (ending
                    ? "The last session is still ending, and a new one starts once it "
                        + "is gone (\(program) playground status \(target.repairFlags) --json "
                        + "says when). "
                    : "")
                    + "A session spends allocation, so starting one needs the "
                    + "researcher's approval: \(program) playground start \(target.repairFlags) "
                    + "\(allowSessionFlag) --json",
                payload: payload)
        case .unclear:
            throw Refusal(
                state: .degraded, code: "sessionStateUnknown",
                reason: "The \(sessionSentence(record!)), and this client cannot tell "
                    + "from that whether a model can run.",
                repairAction: "\(program) playground status \(target.repairFlags) --json  "
                    + "(repeat in a minute; show the person the session's detail if it "
                    + "does not settle).",
                payload: payload)
        }
    }

    // MARK: - Entry point

    static func run(
        _ invocation: ExperimentCLIInvocation, sink: ExperimentCLISink, workspaceRoot: URL,
        workspaceResolved: Bool, now: Date
    ) async throws -> ExperimentCLIResult {
        guard let verb = invocation.args.first, verbs.contains(verb) else {
            throw Refusal(
                state: .blocked, code: "usage",
                reason: invocation.args.first.map { "playground has no verb \($0)." }
                    ?? "playground needs a verb.",
                repairAction: "The verbs: " + verbs.joined(separator: " | ")
                    + ". \(program) playground --help describes them.")
        }
        let arguments = Arguments(invocation.args)
        // Only `load` and `unload` take a bare word (the model). Anywhere
        // else one is a mistake, most often a turn's text typed without
        // `--text`, and `say` would go on to answer the turn before it.
        if !["load", "unload"].contains(verb), let stray = arguments.positionals.first {
            throw Refusal(
                state: .blocked, code: "usage",
                reason: "playground \(verb) takes no bare word, and was given "
                    + "\"\(stray)\"."
                    + (transcriptVerbs.contains(verb) && verb != "show" && verb != "branch"
                        ? " A turn's text goes after --text." : ""),
                repairAction: usage(verb))
        }
        do {
            switch verb {
            case "seed": return try seed(arguments, sink: sink, workspaceRoot: workspaceRoot)
            case "edit": return try edit(arguments, sink: sink, workspaceRoot: workspaceRoot)
            case "branch": return try branch(arguments, sink: sink, workspaceRoot: workspaceRoot)
            case "show": return try show(arguments, sink: sink, workspaceRoot: workspaceRoot)
            default: break
            }
            // What a turn's command and its transcript decide on their own
            // is settled before an engine is looked for: a turn that cannot
            // be asked for is refused the same way whether or not an engine
            // is there to answer it.
            let asked = verb == "say"
                ? try sayCommand(arguments, workspaceRoot: workspaceRoot) : nil
            let target = try await resolveTarget(
                arguments, sink: sink, workspaceRoot: workspaceRoot,
                workspaceResolved: workspaceResolved)
            switch verb {
            case "start": return try await start(arguments, target: target, sink: sink)
            case "status": return try await status(target: target, sink: sink)
            case "stop": return try await stop(target: target, sink: sink)
            case "load": return try await load(arguments, target: target, sink: sink)
            case "unload": return try await unload(arguments, target: target, sink: sink)
            default:
                return try await say(
                    arguments, asked: asked ?? sayCommand(arguments, workspaceRoot: workspaceRoot),
                    target: target, sink: sink, workspaceRoot: workspaceRoot, now: now)
            }
        } catch let refusal as PlaygroundTranscript.Refusal {
            throw Refusal(
                state: state(for: refusal.kind), code: code(for: refusal.kind),
                reason: refusal.reason, repairAction: refusal.repairAction)
        } catch let error as ExperimentError {
            // A new family: a command that cannot be read exits 64 in both
            // modes, as every other state here exits with its own code.
            guard let malformed = error.malformedInvocation else { throw error }
            throw Refusal(
                state: .blocked, code: "usage", reason: error.reason,
                repairAction: malformed.repairAction)
        }
    }

    static func state(for kind: PlaygroundTranscript.Refusal.Kind) -> SteerLabCLIState {
        switch kind {
        case .notFound: .notFound
        case .emptyText, .turnOutOfRange, .outsidePlayground: .blocked
        case .unreadable, .newerSchema, .editedByHand, .exists, .malformedTurn,
            .nothingToContinue, .changedMeanwhile:
            .refused
        }
    }

    static func code(for kind: PlaygroundTranscript.Refusal.Kind) -> String {
        switch kind {
        case .notFound: "transcriptNotFound"
        case .unreadable: "transcriptUnreadable"
        case .newerSchema: "transcriptNewerSchema"
        case .editedByHand: "transcriptEditedByHand"
        case .outsidePlayground: "transcriptOutsidePlayground"
        case .exists: "transcriptExists"
        case .changedMeanwhile: "transcriptChangedMeanwhile"
        case .turnOutOfRange: "turnOutOfRange"
        case .malformedTurn: "transcriptMalformed"
        case .nothingToContinue: "nothingToContinue"
        case .emptyText: "usage"
        }
    }

    static func result(
        _ message: String, changed: Bool = false, payload: [String: JSONValue],
        nextAction: SteerLabCLIEnvelope.NextAction? = nil
    ) -> ExperimentCLIResult {
        var payload = payload
        payload["exploratory"] = .bool(true)
        payload["notice"] = .string(PlaygroundTranscript.notice)
        return ExperimentCLIResult(
            message: message, changed: changed, payload: payload, nextAction: nextAction)
    }

    // MARK: - start, status, stop

    static func start(
        _ arguments: Arguments, target: Target, sink: ExperimentCLISink
    ) async throws -> ExperimentCLIResult {
        let capabilities = try await engine(target, "reading the engine's capabilities") {
            try await target.client.capabilities()
        }
        var payload = target.payload
        payload["engine"] = enginePayload(capabilities)
        guard capabilities.supportsGPUSession else {
            // A workstation loads a model directly: there is nothing to start.
            let state = try await engine(target, "reading the engine's state") {
                try await target.client.state()
            }
            payload["loadedModels"] = loadedModelsPayload(state.loadedModels)
            let message =
                "The engine at \(target.endpoint.absoluteString) loads a model directly, "
                + "so there is no GPU session to start. It is running and ready for "
                + "`playground load`."
            sink.out(message)
            return result(
                message, payload: payload,
                nextAction: .init(verb: "playground load <model> \(target.flags)"))
        }
        let existing = try await engine(target, "reading the GPU session") {
            try await target.client.gpuSessionStatus()
        }
        // Not a session to use, and not yet room for a new one. `load`
        // sends a caller here, so the answer is a wait, not a success.
        func stillEnding(_ session: GPUSessionRecord, asked: Bool) -> Refusal {
            var answer = payload
            answer["session"] = json(session)
            return Refusal(
                state: .pending, code: "sessionEnding",
                reason: "The last \(sessionSentence(session)), so "
                    + (asked ? "the cluster started no new session" : "no new session was asked for")
                    + ". One can start once it is gone.",
                repairAction: "\(program) playground status \(target.repairFlags) --json  "
                    + "(repeat until it reports no session), then run this command again.",
                payload: answer)
        }
        if let existing, reading(existing) == .ending {
            throw stillEnding(existing, asked: false)
        }
        if let existing, reading(existing) != .none {
            return try sessionAnswer(
                existing, target: target, payload: payload, sink: sink, changed: false,
                lead: "A GPU session already exists, so none was started. The ")
        }
        guard arguments.has(allowSessionFlag) else {
            throw Refusal(
                state: .needsApproval, code: "approvalRequired",
                reason: "A GPU session spends allocation on the cluster, so `playground "
                    + "start` starts one only with \(allowSessionFlag).",
                repairAction: "Once the researcher approves the session, run: \(program) "
                    + "playground start \(target.repairFlags)"
                    + arguments.repeating(sessionSettingFlags)
                    + " \(allowSessionFlag) --json",
                payload: payload)
        }
        func whole(_ flag: String) throws -> Int? {
            guard let text = arguments.value(flag) else { return nil }
            guard let number = Int(text), number > 0 else {
                throw ExperimentError.malformed(
                    "\(flag) \(text) is not a whole number above zero.",
                    repair: usage("start"))
            }
            return number
        }
        let request = GPUSessionStartRequest(
            gres: arguments.value("--gres"), partition: arguments.value("--partition"),
            walltime: arguments.value("--walltime"),
            idleMinutes: try whole("--idle-minutes"), memory: arguments.value("--memory"),
            cpus: try whole("--cpus"))
        let record: GPUSessionRecord
        var started = true
        do {
            record = try await target.client.startGPUSession(request)
        } catch ClusterClient.ClientError.badResponse(409, let body) {
            // Another client started one in the meantime: adopt it.
            guard let live = GPUSessionRecord.record(fromResponseBody: body) else {
                throw Refusal(
                    state: .refused, code: "engineRefused",
                    reason: "The engine refused to start a GPU session (HTTP 409): "
                        + detail(body),
                    repairAction: "\(program) playground status \(target.repairFlags) --json",
                    payload: payload)
            }
            // The session the engine names is one that is ending (it began
            // to end after the look above): the same wait as there.
            if reading(live) == .ending { throw stillEnding(live, asked: true) }
            record = live
            started = false
        } catch {
            record = try await engine(target, "starting a GPU session") { throw error }
        }
        return try sessionAnswer(
            record, target: target, payload: payload, sink: sink, changed: started,
            lead: started
                ? "Asked the cluster for a GPU session. The "
                : "A GPU session already exists, so none was started. The ")
    }

    /// Answer with a session's state: ready is success, queued or starting is
    /// a wait (12), and an unknown state is a retry (13).
    static func sessionAnswer(
        _ record: GPUSessionRecord, target: Target, payload: [String: JSONValue],
        sink: ExperimentCLISink, changed: Bool, lead: String,
        loadedModels: [RemoteLoadedModel]? = nil
    ) throws -> ExperimentCLIResult {
        var payload = payload
        payload["session"] = json(record)
        if let loadedModels { payload["loadedModels"] = loadedModelsPayload(loadedModels) }
        let sentence = lead + sessionSentence(record) + "."
        switch reading(record) {
        case .usable:
            sink.out(sentence)
            return result(
                sentence, changed: changed, payload: payload,
                nextAction: loadedModels?.contains(where: { $0.loading != true }) == true
                    ? nil : .init(verb: "playground load <model> \(target.flags)"))
        case .coming:
            payload["exploratory"] = .bool(true)
            throw Refusal(
                state: .pending, code: "sessionStarting",
                reason: sentence + " A model can load once it is ready.",
                repairAction: "\(program) playground status \(target.repairFlags) --json  "
                    + "(repeat until it reports the session ready)",
                payload: payload, changed: changed)
        case .ending:
            sink.out(sentence)
            return result(sentence, changed: changed, payload: payload)
        case .none:
            throw Refusal(
                state: .failed, code: "sessionFailed",
                reason: sentence + " It will not come back on its own.",
                repairAction: "Read the session's detail above; a person checks the "
                    + "scheduler job where one is named. To try again: \(program) "
                    + "playground start \(target.repairFlags) \(allowSessionFlag) --json",
                payload: payload)
        case .unclear:
            throw Refusal(
                state: .degraded, code: "sessionStateUnknown",
                reason: sentence + " This client cannot tell from that whether a model "
                    + "can run.",
                repairAction: "\(program) playground status \(target.repairFlags) --json  "
                    + "(repeat in a minute; show the person the session's detail if it "
                    + "does not settle)",
                payload: payload)
        }
    }

    static func status(target: Target, sink: ExperimentCLISink) async throws
        -> ExperimentCLIResult
    {
        let capabilities = try await engine(target, "reading the engine's capabilities") {
            try await target.client.capabilities()
        }
        var payload = target.payload
        payload["engine"] = enginePayload(capabilities)
        func modelsSentence(_ models: [RemoteLoadedModel]) -> String {
            let ready = models.filter { $0.loading != true }
            let loading = models.filter { $0.loading == true }
            var parts: [String] = []
            if ready.isEmpty, loading.isEmpty { parts.append("No model is loaded") }
            if !ready.isEmpty {
                parts.append(
                    "Loaded: "
                        + ready.map { model in
                            model.modelID + (model.device.map { " on \($0)" } ?? "")
                        }.joined(separator: ", "))
            }
            if !loading.isEmpty {
                parts.append("Loading: " + loading.map(\.modelID).joined(separator: ", "))
            }
            return parts.joined(separator: ". ") + "."
        }
        guard capabilities.supportsGPUSession else {
            let state = try await engine(target, "reading the engine's state") {
                try await target.client.state()
            }
            payload["loadedModels"] = loadedModelsPayload(state.loadedModels)
            let message =
                "The engine at \(target.endpoint.absoluteString) loads a model directly "
                + "(no GPU session). " + modelsSentence(state.loadedModels)
            sink.out(message)
            return result(message, payload: payload)
        }
        let record = try await engine(target, "reading the GPU session") {
            try await target.client.gpuSessionStatus()
        }
        guard let record, reading(record) != .none else {
            if let record { payload["session"] = json(record) }
            let message =
                "No GPU session is running"
                + (record.map { " (the last one: \(sessionSentence($0)))" } ?? "") + "."
            sink.out(message)
            return result(
                message, payload: payload,
                nextAction: .init(
                    verb: "playground start \(target.flags)",
                    missingPermissionFlags: [allowSessionFlag],
                    detail: "A session spends allocation, so starting one needs the "
                        + "researcher's approval."))
        }
        var models: [RemoteLoadedModel]?
        if reading(record) == .usable {
            models = try await engine(target, "reading the engine's state") {
                try await target.client.state()
            }.loadedModels
        }
        return try sessionAnswer(
            record, target: target, payload: payload, sink: sink, changed: false,
            lead: models.map { modelsSentence($0) + " The " } ?? "The ",
            loadedModels: models)
    }

    static func stop(target: Target, sink: ExperimentCLISink) async throws
        -> ExperimentCLIResult
    {
        let capabilities = try await engine(target, "reading the engine's capabilities") {
            try await target.client.capabilities()
        }
        var payload = target.payload
        payload["engine"] = enginePayload(capabilities)
        guard capabilities.supportsGPUSession else {
            // A workstation has no session: free the model, leave the engine.
            let unloaded = try await engine(target, "unloading the model") {
                try await target.client.unloadModels()
            }
            payload["unloaded"] = .number(Double(unloaded.unloaded))
            if let loading = unloaded.loading, !loading.isEmpty {
                payload["stillLoading"] = .array(loading.map(JSONValue.string))
            }
            var message =
                "Unloaded \(unloaded.unloaded) model\(unloaded.unloaded == 1 ? "" : "s"). "
                + "The engine keeps running."
            if let hint = unloaded.hint, !hint.isEmpty { message += " " + hint }
            sink.out(message)
            return result(message, changed: unloaded.unloaded > 0, payload: payload)
        }
        let record = try await engine(target, "reading the GPU session") {
            try await target.client.gpuSessionStatus()
        }
        guard let record, reading(record) != .none else {
            if let record { payload["session"] = json(record) }
            let message = "No GPU session is running, so there is nothing to stop."
            sink.out(message)
            return result(message, payload: payload)
        }
        guard reading(record) != .unclear else {
            payload["session"] = json(record)
            throw Refusal(
                state: .degraded, code: "sessionStateUnknown",
                reason: "The \(sessionSentence(record)), and this command does not end "
                    + "a session whose state it cannot read: a failed conversation with "
                    + "the scheduler is not proof of what the job is doing.",
                repairAction: "\(program) playground status \(target.repairFlags) --json  "
                    + "(repeat in a minute). If it does not settle, a person checks the "
                    + "scheduler job named in the session's detail.",
                payload: payload)
        }
        let ended = try await engine(target, "ending the GPU session") {
            try await target.client.stopGPUSession()
        }
        payload["session"] = json(ended ?? record)
        let message =
            "Asked the cluster to end the GPU session"
            + (record.slurmJobID.map { " (scheduler job \($0))" } ?? "") + "."
        sink.out(message)
        return result(message, changed: true, payload: payload)
    }

    // MARK: - load, unload

    /// A dtype word in its one spelling (`bf16` is `bfloat16`), or nil for
    /// `auto` and for a word that is not a dtype. The engine reports the
    /// dtype a model runs in with or without a `torch.` before it.
    static func canonicalDtype(_ word: String) -> String? {
        var name = word.trimmingCharacters(in: .whitespaces).lowercased()
        if name.hasPrefix("torch.") { name.removeFirst("torch.".count) }
        return ManifestDeclarationPolicy.judgeDtypeAliases[name]
    }

    static func gibibytes(_ bytes: Int64) -> String {
        String(format: "%.1f GiB", Double(bytes) / Double(1 << 30))
    }

    static func load(
        _ arguments: Arguments, target: Target, sink: ExperimentCLISink
    ) async throws -> ExperimentCLIResult {
        guard let model = arguments.positionals.first, arguments.positionals.count == 1 else {
            throw ExperimentError.malformed(
                "playground load takes one model.", repair: usage("load"))
        }
        let revision = arguments.value("--revision")
        let dtype = arguments.value("--dtype") ?? "auto"
        let wantedDtype = canonicalDtype(dtype)
        guard dtype == "auto" || wantedDtype != nil else {
            throw ExperimentError.malformed(
                "--dtype \(dtype) is not a dtype: use auto, "
                    + ManifestDeclarationPolicy.judgeDtypeVocabulary.joined(separator: ", ")
                    + ", or their short forms (bf16, fp16, fp32).",
                repair: usage("load"))
        }
        let capabilities = try await engine(target, "reading the engine's capabilities") {
            try await target.client.capabilities()
        }
        var payload = target.payload
        payload["engine"] = enginePayload(capabilities)
        payload["model"] = .string(model)
        let session = try await requireUsableSession(
            target, capabilities: capabilities, for: "loading \(model)")
        let state = try await engine(target, "reading the engine's state") {
            try await target.client.state()
        }
        // The copies of the model the engine holds, at the revision asked
        // for where one was. An engine can hold more than one, so each is
        // looked at: the one that runs in the precision asked for is the
        // answer, whichever comes first in the engine's list.
        let copies = state.loadedModels.filter {
            $0.modelID == model && $0.loading != true
                && (revision == nil || $0.revision == revision)
        }
        let asked = copies.first { copy in
            wantedDtype == nil || copy.dtype.flatMap(canonicalDtype) == wantedDtype
        }
        if let loaded = asked ?? copies.first {
            payload["loadedModels"] = loadedModelsPayload(state.loadedModels)
            // A dtype that was asked for is not passed over in silence: the
            // model stays as it is loaded, and the answer says which that is.
            if let wantedDtype, let held = loaded.dtype.flatMap(canonicalDtype),
                held != wantedDtype
            {
                let heldAs = Set(copies.compactMap { $0.dtype.flatMap(canonicalDtype) })
                    .sorted().joined(separator: " and as ")
                throw Refusal(
                    state: .refused, code: "loadedWithAnotherDtype",
                    reason: "\(model) is already loaded"
                        + (revision == nil ? "" : " at that revision")
                        + " as \(heldAs), and --dtype asks for \(wantedDtype). The same "
                        + "model is not loaded a second time in another precision.",
                    repairAction: "Leave --dtype out to use the model as it is loaded, or "
                        + "unload it first: \(program) playground unload \(model) "
                        + "\(target.repairFlags) --json",
                    payload: payload)
            }
            let message =
                "\(model) is already loaded" + (loaded.device.map { " on \($0)" } ?? "")
                + (loaded.dtype.map { " as \($0)" } ?? "") + "."
            sink.out(message)
            return result(message, payload: payload)
        }
        // The memory check, before anything is committed to the load.
        let modelBytes = state.modelSizesBytes?[model]
        var profileVRAMGB: Int?
        if let siteID = target.siteID, let gpuType = session?.gpuType,
            let site = try? ClusterSiteRepository().resolve(reference: siteID),
            case .slurm(let slurm) = site.profile.scheduler
        {
            profileVRAMGB = slurm.gpuVRAMGB[gpuType]
        }
        let capacity = SessionModelFit.capacityBytes(
            actualBytes: session?.gpuTotalMemoryBytes, profileVRAMGB: profileVRAMGB)
        if let modelBytes { payload["modelBytes"] = .number(Double(modelBytes)) }
        if let capacity { payload["gpuMemoryBytes"] = .number(Double(capacity)) }
        if let modelBytes, let capacity,
            SessionModelFit.tooBigNote(modelBytes: modelBytes, capacityBytes: capacity) != nil
        {
            throw Refusal(
                state: .refused, code: "modelTooBig",
                reason: "\(model) needs about \(gibibytes(modelBytes)) for its weights, "
                    + "plus working memory, and this session's GPU has "
                    + "\(gibibytes(capacity)). It cannot fit, so nothing was loaded.",
                repairAction: "Load a smaller model, or end this session (\(program) "
                    + "playground stop \(target.repairFlags)) and start one on a larger GPU "
                    + "(\(program) playground start \(target.repairFlags) --gres <gres> "
                    + "\(allowSessionFlag)).",
                payload: payload)
        }
        // The same load, with leave to download: what every approval
        // repair below names. It repeats the revision and the precision
        // that were asked for, so that what is approved is this load.
        let approved =
            "\(program) playground load \(CommandLineLink.shellQuoted(model)) "
            + "\(target.repairFlags)" + arguments.repeating(loadSettingFlags)
            + " \(allowDownloadFlag) --json"
        let mayDownload = arguments.has(allowDownloadFlag)
        // The engine's word on its cache is an estimate, taken before the
        // load. What keeps a load without approval from downloading is the
        // engine being TOLD not to (`allowDownload: false`), which only an
        // engine that announces the ability keeps.
        let heldToCache = capabilities.supportsLoadWithoutDownload
        if capabilities.supportsLoadPreflight {
            let preflight = try await engine(target, "checking the engine's model cache") {
                try await target.client.modelLoadPreflight(model, revision: revision)
            }
            payload["cached"] = .bool(preflight.cached)
            if let bytes = preflight.downloadBytes {
                payload["downloadBytes"] = .number(Double(bytes))
            }
            if !preflight.cached, !mayDownload {
                let size =
                    preflight.downloadBytes.map { "about \(gibibytes($0))" }
                    ?? "a size the engine could not learn"
                throw Refusal(
                    state: .needsApproval, code: "approvalRequired",
                    reason: "\(model) is not in the engine's cache, so loading it "
                        + "downloads it first (\(size)). A download happens only with "
                        + "\(allowDownloadFlag).",
                    repairAction: "Once the researcher approves the download, run: "
                        + approved,
                    payload: payload)
            }
            if !heldToCache, !mayDownload {
                // The engine says the model is cached, and cannot be held to
                // that: a file its cache turns out to lack is downloaded
                // inside the load.
                throw Refusal(
                    state: .needsApproval, code: "approvalRequired",
                    reason: "This engine says \(model) is in its cache, and it cannot "
                        + "be told to load without downloading (an engine from before "
                        + "0.9.25 cannot), so a file the cache turns out to lack would "
                        + "be downloaded inside the load. A load that may download "
                        + "happens only with \(allowDownloadFlag).",
                    repairAction: "Once the researcher approves a download, run: "
                        + approved + "  (a newer engine loads from its cache alone "
                        + "without the flag)",
                    payload: payload)
            }
        } else if !mayDownload {
            // An engine that cannot say what is in its cache downloads what
            // is not there as part of the load, and nothing says so first.
            throw Refusal(
                state: .needsApproval, code: "approvalRequired",
                reason: "This engine cannot say whether \(model) is in its cache, so "
                    + "loading it may download it first. A load that may download "
                    + "happens only with \(allowDownloadFlag).",
                repairAction: "Once the researcher approves a download, run: "
                    + approved + "  (a newer engine says what is cached before it "
                    + "loads)",
                payload: payload)
        }
        // Nil to an engine that does not know the key: it loads as it
        // always did, and the checks above have asked for the flag.
        let allowDownload: Bool? = heldToCache ? mayDownload : nil
        sink.err("playground: loading \(model); a cold load can take minutes\n")
        do {
            if capabilities.supportsStreamingLoad {
                try await target.client.streamLoadModel(
                    model, revision: revision, dtype: dtype,
                    allowDownload: allowDownload, readsErrorStatus: true
                ) {
                    status in sink.err("playground: \(status)\n")
                }
            } else {
                try await target.client.loadModel(
                    model, revision: revision, dtype: dtype, allowDownload: allowDownload)
            }
        } catch {
            // The engine was told not to download, and kept to it: its cache
            // lacks the model, or a part of it, whatever the check above
            // said (the cache changed, or the check could not see what was
            // missing). Nothing was fetched.
            let typed = (error as? ClusterClient.ClientError)
                .flatMap(ClusterClient.engineRefusal(in:))
            if allowDownload == false, let typed, typed.code == "modelNotCached" {
                payload["cached"] = .bool(false)
                throw Refusal(
                    state: .needsApproval, code: "approvalRequired",
                    reason: typed.reason + " A download happens only with "
                        + "\(allowDownloadFlag).",
                    repairAction: "Once the researcher approves the download, run: "
                        + approved,
                    payload: payload)
            }
            // The site's controller announces the ability, and the GPU
            // session's worker is the one that has to keep it. A worker
            // that started before the engine was updated cannot, and the
            // controller does not send it the load.
            if allowDownload == false, let typed,
                typed.code == "sessionLacksLoadWithoutDownload"
            {
                throw Refusal(
                    state: .needsApproval, code: "approvalRequired",
                    reason: typed.reason + " A load that may download happens only "
                        + "with \(allowDownloadFlag).",
                    repairAction: "Once the researcher approves a download, run: "
                        + approved + "  (a new GPU session runs the engine the site "
                        + "has now, which loads from its cache alone without the flag)",
                    payload: payload)
            }
            _ = try await engine(target, "loading \(model)") { throw error }
        }
        let after = try await engine(target, "reading the engine's state") {
            try await target.client.state()
        }
        payload["loadedModels"] = loadedModelsPayload(after.loadedModels)
        let loaded =
            after.loadedModels.first {
                $0.modelID == model && $0.loading != true
                    && (revision == nil || $0.revision == revision)
            } ?? after.loadedModels.first { $0.modelID == model }
        let message =
            "Loaded \(model)" + (loaded?.device.map { " on \($0)" } ?? "")
            + (loaded?.revision.map { " (revision \($0))" } ?? "") + "."
        sink.out(message)
        return result(
            message, changed: true, payload: payload,
            nextAction: .init(
                verb: "playground say --transcript <name> --text <text> \(target.flags)"))
    }

    static func unload(
        _ arguments: Arguments, target: Target, sink: ExperimentCLISink
    ) async throws -> ExperimentCLIResult {
        guard arguments.positionals.count <= 1 else {
            throw ExperimentError.malformed(
                "playground unload takes one model, or none for every idle model.",
                repair: usage("unload"))
        }
        let model = arguments.positionals.first
        let capabilities = try await engine(target, "reading the engine's capabilities") {
            try await target.client.capabilities()
        }
        var payload = target.payload
        payload["engine"] = enginePayload(capabilities)
        if capabilities.supportsGPUSession {
            // A model is loaded only inside a session. With none to use,
            // there is nothing to unload, and nothing here is a reason to
            // start a session.
            let record = try await engine(target, "reading the GPU session") {
                try await target.client.gpuSessionStatus()
            }
            if let record { payload["session"] = json(record) }
            switch reading(record) {
            case .usable: break
            case .unclear:
                _ = try await requireUsableSession(
                    target, capabilities: capabilities, for: "unloading a model")
            case .coming, .ending, .none:
                payload["unloaded"] = .number(0)
                let message =
                    (record.map { "The \(sessionSentence($0))" } ?? "No GPU session is running")
                    + ", so no model is loaded and there is nothing to unload."
                sink.out(message)
                return result(message, payload: payload)
            }
        }
        let unloaded = try await engine(target, "unloading the model") {
            try await target.client.unloadModels(model)
        }
        payload["unloaded"] = .number(Double(unloaded.unloaded))
        if let loading = unloaded.loading, !loading.isEmpty {
            payload["stillLoading"] = .array(loading.map(JSONValue.string))
        }
        var message =
            "Unloaded \(unloaded.unloaded) model\(unloaded.unloaded == 1 ? "" : "s")."
        if let hint = unloaded.hint, !hint.isEmpty { message += " " + hint }
        sink.out(message)
        return result(message, changed: unloaded.unloaded > 0, payload: payload)
    }

    // MARK: - Transcript verbs that send nothing

    static func transcriptURL(_ arguments: Arguments, workspaceRoot: URL) throws -> URL {
        guard let reference = arguments.value("--transcript") else {
            throw ExperimentError.malformed(
                "playground \(arguments.verb) needs --transcript <name>.",
                repair: usage(arguments.verb))
        }
        return try PlaygroundTranscript.location(for: reference, workspaceRoot: workspaceRoot)
    }

    /// The turn's text: `--text`, or the contents of `--text-file`.
    static func text(_ arguments: Arguments) throws -> String? {
        let typed = arguments.value("--text")
        let file = arguments.value("--text-file")
        if typed != nil, file != nil {
            throw ExperimentError.malformed(
                "Give the turn's text once: --text or --text-file, not both.",
                repair: usage(arguments.verb))
        }
        guard let file else { return typed }
        guard let contents = try? String(contentsOf: URL(filePath: file), encoding: .utf8) else {
            throw Refusal(
                state: .notFound, code: "textFileNotFound",
                reason: "The file \(file) for --text-file could not be read as UTF-8 text.",
                repairAction: "Name a readable text file, or pass the turn with --text.")
        }
        return contents
    }

    static func turnPayload(_ turn: PlaygroundTranscript.Turn, number: Int) -> JSONValue {
        var entry: [String: JSONValue] = [
            "turn": .number(Double(number)), "role": .string(turn.role.rawValue),
            "origin": .string(turn.origin.rawValue), "text": .string(turn.text),
            "marks": .array(turn.marks.map(JSONValue.string)),
        ]
        if let generation = turn.generation { entry["generation"] = json(generation) }
        if let first = turn.firstVersion { entry["firstVersion"] = .string(first.text) }
        if let continuations = turn.continuations, !continuations.isEmpty {
            entry["continuations"] = json(continuations)
        }
        return .object(entry)
    }

    static func transcriptPayload(
        _ transcript: PlaygroundTranscript, url: URL, workspaceRoot: URL
    ) -> [String: JSONValue] {
        [
            "transcript": .string(
                PlaygroundTranscript.displayPath(url, workspaceRoot: workspaceRoot)),
            "transcriptPath": .string(url.path),
            "turns": .number(Double(transcript.turns.count)),
        ]
    }

    /// The model a transcript last generated with, for the template check.
    static func lastModel(_ transcript: PlaygroundTranscript) -> String? {
        for turn in transcript.turns.reversed() {
            if let last = turn.continuations?.last { return last.generation.model.id }
            if let generation = turn.generation { return generation.model.id }
        }
        return nil
    }

    /// The reason the model's chat template would refuse these turns, as the
    /// app's playground gives it, or nil.
    static func templateProblem(roles: [PlaygroundTranscript.Role], model: String) -> String? {
        ExperimentTasks.conversationConstraintViolation(
            roles: roles.map { $0 == .user ? .user : .assistant }, modelID: model)
    }

    static func seed(
        _ arguments: Arguments, sink: ExperimentCLISink, workspaceRoot: URL
    ) throws -> ExperimentCLIResult {
        let url = try transcriptURL(arguments, workspaceRoot: workspaceRoot)
        guard let roleText = arguments.value("--role"),
            let role = PlaygroundTranscript.Role(rawValue: roleText)
        else {
            throw ExperimentError.malformed(
                "playground seed needs --role user or --role assistant.",
                repair: usage("seed"))
        }
        guard let text = try text(arguments) else {
            throw ExperimentError.malformed(
                "playground seed needs the turn's text.", repair: usage("seed"))
        }
        let found = try PlaygroundTranscript.readIfPresent(url)
        let exists = found != nil
        var transcript = found?.transcript ?? PlaygroundTranscript()
        if let model = arguments.value("--model") ?? lastModel(transcript),
            let problem = templateProblem(
                roles: transcript.turns.map(\.role) + [role], model: model)
        {
            throw Refusal(
                state: .refused, code: "templateRefusesTurnOrder",
                reason: "This turn cannot be added for \(model): \(problem).",
                repairAction: "Add the turn the template needs first (\(program) "
                    + "playground seed --role \(role == .user ? "assistant" : "user") …), "
                    + "or see the turns with \(program) playground show --transcript "
                    + PlaygroundTranscript.displayPath(url, workspaceRoot: workspaceRoot))
        }
        try transcript.appendWritten(role: role, text: text)
        try save(
            transcript, to: url, expecting: found.map { .bytes($0.bytes) } ?? .absent,
            workspaceRoot: workspaceRoot, unsaved: "The turn was not added.")
        var payload = transcriptPayload(transcript, url: url, workspaceRoot: workspaceRoot)
        payload["turn"] = turnPayload(transcript.turns[transcript.turns.count - 1],
            number: transcript.turns.count)
        payload["created"] = .bool(!exists)
        let message =
            "Added turn \(transcript.turns.count) (\(role.rawValue)"
            + (role == .assistant ? ", marked seeded" : "") + ") to "
            + PlaygroundTranscript.displayPath(url, workspaceRoot: workspaceRoot)
            + " without generating."
        sink.out(message)
        return result(message, changed: true, payload: payload)
    }

    /// Write a transcript. A file that cannot be written is a failure with
    /// a name, and says what was not done.
    static func save(
        _ transcript: PlaygroundTranscript, to url: URL,
        expecting expected: PlaygroundTranscript.Expected, workspaceRoot: URL,
        branch: Bool = false, unsaved: String
    ) throws {
        do {
            try transcript.save(
                to: url, expecting: expected, workspaceRoot: workspaceRoot, branch: branch)
        } catch var refusal as PlaygroundTranscript.Refusal {
            // Another command wrote the transcript after this one read it.
            // Its copy stands, and this command says what it did not do.
            if refusal.kind == .changedMeanwhile { refusal.reason += " " + unsaved }
            throw refusal
        } catch {
            throw Refusal(
                state: .failed, code: "transcriptNotSaved",
                reason: "The transcript could not be written to \(url.path) "
                    + "(\(error.localizedDescription)). \(unsaved)",
                repairAction: "Check that \(url.deletingLastPathComponent().path) can be "
                    + "written, then run this command again.",
                payload: ["transcriptChanged": .bool(false)])
        }
    }

    static func turnNumber(_ arguments: Arguments, flag: String) throws -> Int {
        guard let text = arguments.value(flag), let number = Int(text) else {
            throw ExperimentError.malformed(
                "playground \(arguments.verb) needs \(flag) <n>, a turn's number counted "
                    + "from 1.",
                repair: usage(arguments.verb))
        }
        return number
    }

    static func edit(
        _ arguments: Arguments, sink: ExperimentCLISink, workspaceRoot: URL
    ) throws -> ExperimentCLIResult {
        let url = try transcriptURL(arguments, workspaceRoot: workspaceRoot)
        let number = try turnNumber(arguments, flag: "--turn")
        guard let text = try text(arguments) else {
            throw ExperimentError.malformed(
                "playground edit needs the turn's new text.", repair: usage("edit"))
        }
        let read = try PlaygroundTranscript.read(url)
        var transcript = read.transcript
        let changed = try transcript.edit(turn: number, text: text, path: url.path)
        if changed {
            try save(
                transcript, to: url, expecting: .bytes(read.bytes),
                workspaceRoot: workspaceRoot, unsaved: "The turn was not changed.")
        }
        var payload = transcriptPayload(transcript, url: url, workspaceRoot: workspaceRoot)
        payload["turn"] = turnPayload(transcript.turns[number - 1], number: number)
        let stale = transcript.turnsWithChangedContext
        payload["turnsWithChangedContext"] = .array(stale.map { .number(Double($0)) })
        var message =
            changed
            ? "Changed turn \(number) of "
                + PlaygroundTranscript.displayPath(url, workspaceRoot: workspaceRoot)
                + " and marked it edited"
                + (transcript.turns[number - 1].firstVersion != nil
                    ? "; its first version is kept." : ".")
            : "Turn \(number) already says that, so nothing was changed."
        let later = stale.filter { $0 > number }
        if changed, !later.isEmpty {
            message +=
                " Turn\(later.count == 1 ? "" : "s") "
                + later.map(String.init).joined(separator: ", ")
                + " \(later.count == 1 ? "was" : "were") written by the model before "
                + "this change, under the earlier text. To see what the model writes after the new "
                + "text, branch from turn \(number) and run `playground say`."
        }
        sink.out(message)
        return result(message, changed: changed, payload: payload)
    }

    static func branch(
        _ arguments: Arguments, sink: ExperimentCLISink, workspaceRoot: URL
    ) throws -> ExperimentCLIResult {
        let url = try transcriptURL(arguments, workspaceRoot: workspaceRoot)
        let number = try turnNumber(arguments, flag: "--from")
        guard let destination = arguments.value("--to") else {
            throw ExperimentError.malformed(
                "playground branch needs --to <name> for the new transcript.",
                repair: usage("branch"))
        }
        let target = try PlaygroundTranscript.location(
            for: destination, workspaceRoot: workspaceRoot)
        // One reading of the source: the turns that are copied and the
        // digest that is recorded are of the same bytes.
        let (transcript, bytes) = try PlaygroundTranscript.read(url)
        let source = PlaygroundTranscript.displayPath(url, workspaceRoot: workspaceRoot)
        let branched = try transcript.branch(
            through: number, source: source,
            sourceFileSHA256: PlaygroundTranscript.sha256Hex(bytes), path: url.path)
        try save(
            branched, to: target, expecting: .absent, workspaceRoot: workspaceRoot,
            branch: true, unsaved: "The branch was not written.")
        var payload = transcriptPayload(branched, url: target, workspaceRoot: workspaceRoot)
        payload["branchedFrom"] = json(branched.branchedFrom)
        let shown = PlaygroundTranscript.displayPath(target, workspaceRoot: workspaceRoot)
        let message =
            "Wrote \(shown) with turns 1 to \(number) of \(source). \(source) is unchanged."
        sink.out(message)
        return result(
            message, changed: true, payload: payload,
            nextAction: .init(verb: "playground say --transcript \(shown) <engine>"))
    }

    static func show(
        _ arguments: Arguments, sink: ExperimentCLISink, workspaceRoot: URL
    ) throws -> ExperimentCLIResult {
        let url = try transcriptURL(arguments, workspaceRoot: workspaceRoot)
        let transcript = try PlaygroundTranscript.load(url)
        var payload = transcriptPayload(transcript, url: url, workspaceRoot: workspaceRoot)
        payload["conversation"] = .array(
            transcript.turns.enumerated().map { turnPayload($1, number: $0 + 1) })
        if let origin = transcript.branchedFrom { payload["branchedFrom"] = json(origin) }
        let stale = transcript.turnsWithChangedContext
        payload["turnsWithChangedContext"] = .array(stale.map { .number(Double($0)) })
        let shown = PlaygroundTranscript.displayPath(url, workspaceRoot: workspaceRoot)
        sink.out("\(shown) — exploratory, not a study's evidence")
        if let origin = transcript.branchedFrom {
            sink.out("branched from \(origin.transcript) at turn \(origin.turn)")
        }
        for (index, turn) in transcript.turns.enumerated() {
            var label = "[\(index + 1)] \(turn.role.rawValue)"
            if !turn.marks.isEmpty { label += " (" + turn.marks.joined(separator: ", ") + ")" }
            if stale.contains(index + 1) {
                label += " (written by the model before an earlier turn was changed)"
            }
            sink.out(label)
            sink.out(turn.text)
            sink.out("")
        }
        var message =
            "\(shown) has \(transcript.turns.count) turn"
            + (transcript.turns.count == 1 ? "" : "s") + ", and every turn matches its digest."
        if !stale.isEmpty {
            message +=
                " Turn\(stale.count == 1 ? "" : "s") "
                + stale.map(String.init).joined(separator: ", ")
                + " \(stale.count == 1 ? "was" : "were") written by the model before an "
                + "earlier turn was changed."
        }
        return result(message, payload: payload)
    }

    // MARK: - say

    /// The slot the engine says generated a turn, set from the stream.
    final class AnsweringSlot: @unchecked Sendable {
        private let lock = NSLock()
        private var slot: RemoteLoadedModel?
        private var turn: VariantChatTurnRecord?
        func set(_ slot: RemoteLoadedModel) { lock.withLock { self.slot = slot } }
        func set(_ turn: VariantChatTurnRecord) { lock.withLock { self.turn = turn } }
        var value: RemoteLoadedModel? { lock.withLock { slot } }
        /// What the engine said of the turn when it was done: the process
        /// that generated, and the effort the turn was rendered at.
        var record: VariantChatTurnRecord? { lock.withLock { turn } }
    }

    /// What one `say` sends, resolved against the engine's own catalogs.
    struct Steering {
        var selection: ClusterClient.VariantChatSelection
        var record: PlaygroundTranscript.Generation.Steering
        var model: String
        /// The revision the request pins: `--revision`, or a stored agent's
        /// own. Nil where it pins none.
        var revision: String?
        var temperature: Double
        var promptMode: String
        var systemPrompt: String?
        var thinking: Bool
    }

    static func number(_ arguments: Arguments, _ flag: String) throws -> Double? {
        guard let text = arguments.value(flag) else { return nil }
        guard let value = Double(text), value.isFinite else {
            throw ExperimentError.malformed(
                "\(flag) \(text) is not a number.", repair: usage(arguments.verb))
        }
        return value
    }

    static func resolveVector(
        _ reference: String, in catalog: [RemoteVectorRecord], model: String, target: Target
    ) throws -> RemoteVectorRecord {
        let listing = "\(program) remote capabilities \(target.repairFlags)"
        // A vector is a direction in one model's activations. Added to
        // another model of the same width it is an arbitrary direction, at a
        // strength measured against the wrong model's norms, and nothing in
        // the engine's answer would say so.
        func otherModel(_ row: RemoteVectorRecord) -> Refusal {
            Refusal(
                state: .refused, code: "vectorFromAnotherModel",
                reason: "\(row.workspaceRelativeID ?? row.id) was extracted from "
                    + "\(row.modelID), and this turn is answered by \(model). A vector "
                    + "only means something in the model it was extracted from.",
                repairAction: "Extract the concept from \(model) on this engine and name "
                    + "that artifact, or load \(row.modelID) and pass --model "
                    + "\(row.modelID).",
                payload: target.payload)
        }
        if let exact = catalog.first(where: {
            $0.id == reference || $0.workspaceRelativeID == reference
        }) {
            guard exact.modelID == model else { throw otherModel(exact) }
            return exact
        }
        let named = catalog.filter { $0.name == reference || $0.concept == reference }
        let candidates = named.filter { $0.modelID == model }
        if candidates.count == 1 { return candidates[0] }
        if candidates.isEmpty {
            // Vectors of that name from other models are not offered.
            if let other = named.first {
                if named.count == 1 { throw otherModel(other) }
                let models = Set(named.map(\.modelID)).sorted().joined(separator: ", ")
                throw Refusal(
                    state: .refused, code: "vectorFromAnotherModel",
                    reason: "The engine's vectors named \(reference) were extracted from "
                        + "\(models), and this turn is answered by \(model). A vector "
                        + "only means something in the model it was extracted from.",
                    repairAction: "Extract the concept from \(model) on this engine and "
                        + "name that artifact, or load the model a vector was "
                        + "extracted from and pass it with --model.",
                    payload: target.payload)
            }
            throw Refusal(
                state: .notFound, code: "vectorNotFound",
                reason: "The engine has no vector artifact named \(reference). A cell "
                    + "steers with a vector the engine holds, named by its path there "
                    + "(runs/<run>/<name>) or by its concept.",
                repairAction: "Extract the vector on this engine, or send the study that "
                    + "holds it, then name it as the engine lists it. (\(listing) shows "
                    + "the engine; the app's Vectors panel lists its artifacts.)",
                payload: target.payload)
        }
        throw Refusal(
            state: .blocked, code: "vectorAmbiguous",
            reason: "\(candidates.count) vector artifacts on the engine are named "
                + "\(reference): "
                + candidates.prefix(8).map { $0.workspaceRelativeID ?? $0.id }
                    .joined(separator: ", ")
                + (candidates.count > 8 ? ", and more" : "") + ".",
            repairAction: "Name the one you mean by its path, as listed above.",
            payload: target.payload)
    }

    /// `--prompt-mode`, which is one of the engine's two renderings. Any
    /// other word would be rendered as a chat by the engine and recorded as
    /// typed.
    static func promptMode(_ arguments: Arguments) throws -> String? {
        guard let typed = arguments.value("--prompt-mode") else { return nil }
        guard ExperimentManifest.PromptMode(rawValue: typed) != nil else {
            throw ExperimentError.malformed(
                "--prompt-mode \(typed) is not a prompt mode: use "
                    + ExperimentManifest.PromptMode.allCases.map(\.rawValue)
                        .joined(separator: " or ") + ".",
                repair: usage("say"))
        }
        return typed
    }

    /// `--band-width`: the cell's layer and the same number of layers on
    /// each side, so an odd number. The engine reads an even width as the
    /// next odd one, and the transcript would record a width the turn was
    /// not generated under.
    static func bandWidth(_ arguments: Arguments) throws -> Int {
        guard let text = arguments.value("--band-width") else { return 1 }
        guard let width = Int(text), width >= 1, width % 2 == 1 else {
            throw ExperimentError.malformed(
                "--band-width \(text) is not an odd whole number (1, 3, 5, …): a "
                    + "band is the cell's layer and the same number of layers on "
                    + "each side of it.",
                repair: usage("say"))
        }
        return width
    }

    /// Everything about a turn's settings that the command alone decides,
    /// checked before any engine is asked: a command that cannot be read is
    /// named without a session, a model, or a connection.
    static func checkSayFlags(_ arguments: Arguments) throws {
        let cells = try cellRequests(arguments)
        let agent = arguments.value("--agent")
        if agent != nil, !cells.isEmpty {
            throw ExperimentError.malformed(
                "Steer with a stored agent (--agent) or with cells given by hand "
                    + "(--vector …), not both in one turn.",
                repair: usage("say"))
        }
        if let temperature = try number(arguments, "--temperature"), temperature < 0 {
            throw ExperimentError.malformed(
                "--temperature \(temperature) is below zero.", repair: usage("say"))
        }
        if agent != nil,
            arguments.has("--thinking") || arguments.value("--band-width") != nil
                || arguments.value("--revision") != nil
        {
            throw ExperimentError.malformed(
                "A stored agent carries its own thinking setting, band width, and "
                    + "model revision, so --thinking, --band-width, and --revision do "
                    + "not apply with --agent.",
                repair: "Leave them out, or steer with cells given by hand "
                    + "(--vector …) to set them yourself.")
        }
        _ = try bandWidth(arguments)
        _ = try promptMode(arguments)
    }

    static func resolveSteering(
        _ arguments: Arguments, target: Target, state: RemoteState
    ) async throws -> Steering {
        try checkSayFlags(arguments)
        let cells = try cellRequests(arguments)
        let agentName = arguments.value("--agent")
        let temperature = try number(arguments, "--temperature")
        let loaded = state.loadedModels.filter { $0.loading != true }

        if let agentName {
            let variants = try await engine(target, "listing the engine's agents") {
                try await target.client.variants()
            }
            let matches = variants.filter { $0.name == agentName || $0.path == agentName }
            guard matches.count == 1, let match = matches.first else {
                throw Refusal(
                    state: matches.isEmpty ? .notFound : .blocked,
                    code: matches.isEmpty ? "agentNotFound" : "agentAmbiguous",
                    reason: matches.isEmpty
                        ? "The engine holds no agent named \(agentName)."
                        : "\(matches.count) agents on the engine are named \(agentName): "
                            + matches.map(\.path).joined(separator: ", ") + ".",
                    repairAction: matches.isEmpty
                        ? "\(program) remote variants \(target.repairFlags)  (the agents the "
                            + "engine holds). An agent reaches an engine with the study "
                            + "that uses it."
                        : "Name the one you mean by its path, as listed above.",
                    payload: target.payload)
            }
            let detail = try await engine(target, "reading the agent \(agentName)") {
                try await target.client.variantDetail(path: match.path)
            }
            let variant = detail.variant
            if let model = arguments.value("--model"), model != variant.baseModelID {
                throw ExperimentError.malformed(
                    "The agent \(agentName) is built on \(variant.baseModelID), and "
                        + "--model names \(model).",
                    repair: "Leave --model out with --agent, or name the agent's own "
                        + "model.")
            }
            var catalog: [RemoteVectorRecord] = []
            if !variant.injections.isEmpty {
                catalog =
                    (try? await target.client.vectorArtifacts()) ?? []
            }
            let record = PlaygroundTranscript.Generation.Steering(
                kind: "agent",
                agent: .init(name: variant.name, path: match.path, sha256: detail.hash),
                strengthUnits: variant.injections.isEmpty
                    ? nil : (variant.alphaInNormUnits ? "residualNorm" : "raw"),
                bandWidth: variant.bandWidth,
                cells: variant.injections.map { injection in
                    let row = catalog.first {
                        $0.id == injection.vectorArtifactID
                            || $0.workspaceRelativeID == injection.vectorArtifactID
                    }
                    return .init(
                        vector: injection.vectorArtifactID,
                        workspaceRelativeID: row?.workspaceRelativeID,
                        concept: injection.concept, tensorSHA256: row?.tensorSha256,
                        sidecarSHA256: row?.sidecarSha256, layer: injection.layer,
                        strength: injection.alpha,
                        mode: injection.effectiveMode.rawValue,
                        layers: injection.effectiveMode == .ablate
                            ? injection.declaredAblationLayers : nil,
                        allLayers: injection.effectiveMode == .ablate
                            && injection.declaredAblationLayers == nil ? true : nil,
                        centering: injection.effectiveMode == .ablate
                            ? injection.centering : nil)
                })
            return Steering(
                selection: .stored(path: match.path, hash: detail.hash), record: record,
                model: variant.baseModelID, revision: variant.baseRevision,
                temperature: temperature ?? variant.temperature,
                promptMode: try promptMode(arguments) ?? variant.promptMode,
                systemPrompt: arguments.value("--system") ?? variant.systemPrompt,
                // The one reading of an agent's thinking: its declared
                // level, else the legacy boolean's meaning.
                thinking: variant.resolvedReasoningEffort.isOn)
        }

        // Cells given by hand, or nothing: an inline spec on the same route.
        // One model can be loaded more than once (two revisions, two
        // precisions): that is still one model to answer with, and the
        // engine says which copy did.
        let loadedIDs = Set(loaded.map(\.modelID)).sorted()
        let model: String
        if let named = arguments.value("--model") {
            model = named
        } else if loadedIDs.count == 1 {
            model = loadedIDs[0]
        } else if loaded.isEmpty {
            throw Refusal(
                state: .refused, code: "modelNotLoaded",
                reason: "No model is loaded on the engine, and `playground say` does not "
                    + "load a model on its own.",
                repairAction: "\(program) playground load <model> \(target.repairFlags) --json",
                payload: target.payload)
        } else {
            throw Refusal(
                state: .blocked, code: "modelRequired",
                reason: "\(loadedIDs.count) models are loaded on the engine "
                    + "(\(loadedIDs.joined(separator: ", "))), and --model "
                    + "does not say which one answers.",
                repairAction: "Pass --model <id> with one of the loaded models.",
                payload: target.payload)
        }
        let bandWidth = try bandWidth(arguments)
        var slots: [InlineVariantComposer.Slot] = []
        var records: [PlaygroundTranscript.Generation.Steering.Cell] = []
        if !cells.isEmpty {
            let catalog = try await engine(target, "listing the engine's vectors") {
                try await target.client.vectorArtifacts()
            }
            for cell in cells {
                let row = try resolveVector(cell.vector, in: catalog, model: model, target: target)
                let name = row.workspaceRelativeID ?? row.id
                if row.substrate == "swift-mlx" {
                    throw Refusal(
                        state: .refused, code: "vectorWrongEngine",
                        reason: "\(name) was extracted by the Mac's MLX engine, and a "
                            + "vector only means something to the engine that extracted "
                            + "it. This engine cannot steer with it.",
                        repairAction: "Extract the concept on this engine, then name "
                            + "that artifact.",
                        payload: target.payload)
                }
                if let layer = cell.layer, layer >= row.layerCount {
                    throw Refusal(
                        state: .blocked, code: "layerOutOfRange",
                        reason: "\(name) has layers 0 to \(row.layerCount - 1), and the "
                            + "cell asks for layer \(layer).",
                        repairAction: "Choose a layer from 0 to \(row.layerCount - 1).",
                        payload: target.payload)
                }
                if cell.mode == .add, let center = cell.layer {
                    // Every layer the band reaches, as the engine clips it.
                    let half = bandWidth / 2
                    let band = max(0, center - half)...min(row.layerCount - 1, center + half)
                    let missing: Int?
                    if let norms = row.residualNormPerLayer {
                        missing = band.first { $0 >= norms.count || !(norms[$0] > 0) }
                    } else {
                        missing = row.hasResidualNorms != false ? nil : center
                    }
                    if let layer = missing {
                        throw Refusal(
                            state: .refused, code: "noResidualNorm",
                            reason: "\(name) records no residual norm at layer \(layer)"
                                + (layer == center
                                    ? "" : ", which the band around layer \(center) reaches")
                                + ", so a strength in residual-norm units has nothing to "
                                + "be measured against there.",
                            repairAction: "Measure the vector's residual norms first "
                                + "(\(program) vectors backfill-norms on the Mac, or "
                                + "steerlab-server vectors backfill-norms where the "
                                + "model is installed), then name the new artifact.",
                            payload: target.payload)
                    }
                }
                slots.append(
                    .init(
                        concept: row.concept, vectorPath: row.id, layer: cell.layer ?? 0,
                        alpha: cell.strength ?? 0, mode: cell.mode,
                        centering: cell.centering))
                records.append(
                    .init(
                        vector: row.id, workspaceRelativeID: row.workspaceRelativeID,
                        concept: row.concept, tensorSHA256: row.tensorSha256,
                        sidecarSHA256: row.sidecarSha256, layer: cell.layer ?? 0,
                        strength: cell.strength ?? 0, mode: cell.mode.rawValue,
                        layers: cell.mode == .ablate
                            ? (cell.allLayers ? nil : [cell.layer ?? 0]) : nil,
                        allLayers: cell.mode == .ablate && cell.allLayers ? true : nil,
                        centering: cell.centering))
            }
        }
        let promptMode = try promptMode(arguments) ?? defaultPromptMode
        let system = arguments.value("--system")
        let thinking = arguments.has("--thinking")
        var spec = InlineVariantComposer.compose(
            .init(
                baseModelID: model, slots: slots, bandWidth: bandWidth,
                alphaInNormUnits: true, promptMode: promptMode,
                qwenThinkingEnabled: thinking, temperature: temperature ?? 0,
                systemPrompt: system ?? ""),
            name: "playground")
        spec.baseRevision = arguments.value("--revision")
        // An ablation covers every layer unless its layers are listed. A cell
        // typed with one layer ablates at that layer, and says so on the wire.
        for (index, cell) in cells.enumerated() where cell.mode == .ablate && !cell.allLayers {
            spec.injections[index].layers = [cell.layer ?? 0]
        }
        return Steering(
            selection: .inline(spec),
            record: records.isEmpty
                ? .none
                : .init(
                    kind: "cells", agent: nil, strengthUnits: "residualNorm",
                    bandWidth: bandWidth, cells: records),
            model: model, revision: spec.baseRevision, temperature: temperature ?? 0,
            promptMode: promptMode, systemPrompt: system, thinking: thinking)
    }

    /// What a `say` command asks for, as far as the command and the
    /// transcript on disk decide it: where the transcript is, the turn to
    /// answer, and the flags that need no engine to be judged.
    struct SayCommand {
        var url: URL
        var shown: String
        var continuing: Bool
        var maxTokens: Int
        /// Whether the transcript's file was there before this command.
        var exists: Bool
        /// The file as this command read it: what its write, after the
        /// model has answered, expects to replace.
        var expected: PlaygroundTranscript.Expected
        /// The transcript with this command's user turn added, where it
        /// brought one. Nothing is written until the model has answered.
        var transcript: PlaygroundTranscript
    }

    /// Read a `say` command. Nothing here asks an engine anything.
    static func sayCommand(_ arguments: Arguments, workspaceRoot: URL) throws -> SayCommand {
        let url = try transcriptURL(arguments, workspaceRoot: workspaceRoot)
        let shown = PlaygroundTranscript.displayPath(url, workspaceRoot: workspaceRoot)
        let continuing = arguments.has("--continue")
        let typed = try text(arguments)
        if continuing, typed != nil {
            throw ExperimentError.malformed(
                "--continue continues the last assistant turn from where it stops, so it "
                    + "takes no new text.",
                repair: "Leave --text out with --continue. To add to the turn yourself "
                    + "first, use `playground edit`.")
        }
        var maxTokens = defaultMaxTokens
        if let text = arguments.value("--max-tokens") {
            guard let limit = Int(text), limit > 0 else {
                throw ExperimentError.malformed(
                    "--max-tokens \(text) is not a whole number above zero.",
                    repair: usage("say"))
            }
            maxTokens = limit
        }
        try checkSayFlags(arguments)
        let found = try PlaygroundTranscript.readIfPresent(url)
        let exists = found != nil
        var transcript = found?.transcript ?? PlaygroundTranscript()
        if continuing {
            _ = try transcript.turnToContinue()
        } else if let typed {
            try transcript.appendWritten(role: .user, text: typed)
        } else if transcript.turns.last?.role != .user {
            throw Refusal(
                state: .blocked, code: "nothingToAnswer",
                reason: transcript.turns.isEmpty
                    ? "The transcript \(shown) has no turns yet, and no --text was given, "
                        + "so there is nothing for the model to answer."
                    : "The transcript \(shown) ends with an assistant turn, and no "
                        + "--text was given, so there is nothing for the model to answer.",
                repairAction: "Pass --text <text> for the next user turn, or --continue "
                    + "to continue the last assistant turn from where it stops.")
        }
        return SayCommand(
            url: url, shown: shown, continuing: continuing, maxTokens: maxTokens,
            exists: exists, expected: found.map { .bytes($0.bytes) } ?? .absent,
            transcript: transcript)
    }

    static func say(
        _ arguments: Arguments, asked: SayCommand, target: Target, sink: ExperimentCLISink,
        workspaceRoot: URL, now: Date
    ) async throws -> ExperimentCLIResult {
        let (url, shown, continuing) = (asked.url, asked.shown, asked.continuing)
        let (maxTokens, exists) = (asked.maxTokens, asked.exists)
        var transcript = asked.transcript

        let capabilities = try await engine(target, "reading the engine's capabilities") {
            try await target.client.capabilities()
        }
        var basePayload = target.payload
        basePayload["transcript"] = .string(shown)
        // A turn is generated by a model that is already loaded. An engine
        // that cannot be told so loads the model inside the request where it
        // finds none to reuse (minutes of silence), and downloads what is
        // not in its cache (which nobody approved). Which loaded model it
        // would reuse depends on things its state does not report, so this
        // client cannot rule that out from here.
        guard capabilities.supportsRequireLoaded else {
            throw Refusal(
                state: .refused, code: "engineLacksRequireLoaded",
                reason: "This engine cannot be told to generate only with a model that "
                    + "is already loaded. Asked for a turn, it loads the model on its "
                    + "own where it finds none to reuse, and downloads what is not in "
                    + "its cache. `playground say` does not generate on such an engine.",
                repairAction: target.kind == "site"
                    ? "A person updates the site's engine to this version of SteerLab "
                        + "(\(program) cluster push --site \(target.siteID ?? "<site>")), "
                        + "then run this command again."
                    : "Update the engine to this version of SteerLab and start it again, "
                        + "then run this command again.",
                payload: basePayload)
        }
        _ = try await requireUsableSession(
            target, capabilities: capabilities, for: "generating a turn")
        let state = try await engine(target, "reading the engine's state") {
            try await target.client.state()
        }
        let steering = try await resolveSteering(arguments, target: target, state: state)

        // The engine decides whether the model is loaded (the request is
        // sent with `requireLoaded`, and a pinned revision is the engine's to
        // match: it knows the name a revision was loaded under, and its
        // state reports only the commit that name resolved to). This look
        // answers the plain case before anything is sent.
        func notLoaded(_ sentence: String) -> Refusal {
            Refusal(
                state: .refused, code: "modelNotLoaded",
                reason: sentence + " `playground say` does not load a model on its own.",
                repairAction: "\(program) playground load \(steering.model) "
                    + (steering.revision.map { "--revision \($0) " } ?? "")
                    + "\(target.repairFlags) --json"
                    + (steering.revision == nil
                        ? ""
                        : "  (where the model is loaded at another revision, unload it "
                            + "first: \(program) playground unload \(steering.model) "
                            + "\(target.repairFlags))"),
                payload: basePayload)
        }
        guard state.loadedModels.contains(where: {
            $0.modelID == steering.model && $0.loading != true
        }) else {
            throw notLoaded("\(steering.model) is not loaded on the engine.")
        }
        if let problem = templateProblem(
            roles: transcript.turns.map(\.role) + (continuing ? [] : [.assistant]),
            model: steering.model)
        {
            throw Refusal(
                state: .refused, code: "templateRefusesTurnOrder",
                reason: "\(steering.model) cannot answer this transcript: \(problem).",
                repairAction: "See the turns with \(program) playground show --transcript "
                    + "\(shown), then add the turn the template needs with `playground "
                    + "seed`, or branch from an earlier turn.",
                payload: basePayload)
        }
        if transcript.turns.contains(where: { $0.origin == .seeded }),
            !capabilities.supportsSeededChatTurns
        {
            throw Refusal(
                state: .refused, code: "engineLacksSeededTurns",
                reason: "The transcript holds an assistant turn a researcher wrote, and "
                    + "this engine does not take such turns.",
                repairAction: "Update the engine, or branch from before the seeded turn.",
                payload: basePayload)
        }
        if continuing, !capabilities.supportsAssistantPrefillContinuation {
            throw Refusal(
                state: .refused, code: "engineLacksContinuation",
                reason: "This engine cannot continue an assistant turn from the middle "
                    + "of the turn.",
                repairAction: "Update the engine, or run `playground say` without "
                    + "--continue.",
                payload: basePayload)
        }

        let messages = transcript.turns.map { turn in
            ChatWireMessage(
                role: turn.role.rawValue, content: turn.text,
                seeded: turn.origin == .seeded ? true : nil,
                edited: turn.origin == .generated && turn.isEdited ? true : nil)
        }
        let context = PlaygroundTranscript.contextDigest(
            transcript.context(upTo: transcript.turns.count))
        let collected = StreamedOutput()
        let answeredBy = AnsweringSlot()
        let human = sink
        do {
            try await target.client.streamVariantChat(
                selection: steering.selection, messages: messages, maxTokens: maxTokens,
                temperature: steering.temperature, promptMode: steering.promptMode,
                systemPrompt: steering.systemPrompt, stripInterventions: false,
                continueFinalMessage: continuing, requireLoaded: true,
                onLoadedModel: { slot in answeredBy.set(slot) },
                onTurnRecord: { record in answeredBy.set(record) },
                onStatus: { status in human.err("playground: \(status)\n") },
                onChunk: { chunk in
                    collected.append(chunk)
                    human.outRaw(chunk)
                })
        } catch {
            // The transcript on disk is as it was: nothing partial is kept
            // as a turn. What arrived is reported, marked as cut short.
            let partial = collected.snapshot.pieces.joined()
            // The engine's own word that the model is not there: unloaded
            // since the look above, or loaded at another revision than the
            // one this turn pins.
            let typed = (error as? ClusterClient.ClientError)
                .flatMap(ClusterClient.engineRefusal(in:))
            if let typed, typed.code == "modelNotLoaded" {
                var refusal = notLoaded(typed.reason + ".")
                refusal.payload["transcriptChanged"] = .bool(false)
                refusal.reason += " The transcript was not changed."
                throw refusal
            }
            // The site's controller announces `requireLoaded`, and the GPU
            // session's worker is the one that has to keep it. A worker that
            // started before the engine was updated cannot, and the
            // controller does not send it the turn.
            if let typed, typed.code == "sessionLacksRequireLoaded" {
                var payload = basePayload
                payload["transcriptChanged"] = .bool(false)
                throw Refusal(
                    state: .refused, code: "sessionLacksRequireLoaded",
                    reason: typed.reason + " `playground say` does not generate on such "
                        + "a session. The transcript was not changed.",
                    repairAction: "A new session runs the engine the site has now. "
                        + "Ending this one ends it for everything that uses it, the Mac "
                        + "app included, and starting another spends allocation, so both "
                        + "are the researcher's to decide. Once the researcher approves: "
                        + "\(program) playground stop \(target.repairFlags) --json, then "
                        + "\(program) playground start \(target.repairFlags) "
                        + "\(allowSessionFlag) --json (with the --gres and the other "
                        + "settings the session needs), then \(program) playground load "
                        + "\(steering.model) "
                        + (steering.revision.map { "--revision \($0) " } ?? "")
                        + "\(target.repairFlags) --json, and run this command again.",
                    payload: payload)
            }
            do {
                _ = try await engine(target, "generating a turn") { throw error }
            } catch var refusal as Refusal {
                refusal.payload["transcript"] = .string(shown)
                refusal.payload["transcriptChanged"] = .bool(false)
                if !partial.isEmpty { refusal.payload["partialText"] = .string(partial) }
                if let last = refusal.reason.last, !".!?".contains(last) {
                    refusal.reason += "."
                }
                refusal.reason += " The transcript was not changed."
                throw refusal
            }
            throw error
        }
        sink.out("")
        let generated = collected.snapshot.pieces.joined()

        // Where the turn really ran: the slot the engine says generated it.
        // Several slots can hold one model, so the state alone does not say.
        // An engine that generates only with a loaded model always names the
        // slot. One that does not name it did not keep to that (its
        // capabilities said it would), so it cannot be said that nothing was
        // loaded for the turn, or which copy wrote it. The turn is not
        // recorded under a guess.
        guard let slot = answeredBy.value else {
            var payload = basePayload
            payload["transcriptChanged"] = .bool(false)
            payload["text"] = .string(generated)
            throw Refusal(
                state: .failed, code: "engineDidNotNameTheModel",
                reason: "The engine answered the turn and did not say which loaded "
                    + "model wrote it. An engine that generates only with a model that "
                    + "is already loaded always says so, and this one announced that "
                    + "it does. So it is not known which copy of \(steering.model) "
                    + "wrote the turn, or whether a model was loaded for it. The turn "
                    + "was not recorded. The transcript was not changed.",
                repairAction: "See what the engine holds now: \(program) playground "
                    + "status \(target.repairFlags) --json. Update the engine and start it "
                    + "again before generating"
                    + (target.kind == "site"
                        ? " (on a cluster, a GPU session that started before the "
                            + "update is ended and a new one started)" : "")
                    + ". What the model wrote is in this answer's `text`.",
                payload: payload)
        }

        // A model that wrote nothing, or whitespace alone, wrote no turn: the
        // engine leaves such a turn out of every later context. Nothing is
        // recorded, and the answer says what happened.
        if PlaygroundTranscript.isEmptyAnswer(generated) {
            var payload = basePayload
            payload["emptyAnswer"] = .bool(true)
            payload["transcriptChanged"] = .bool(false)
            payload["text"] = .string(generated)
            let message =
                "\(steering.model) wrote nothing"
                + (continuing ? " after the turn it was asked to continue" : "")
                + ", so there is no turn to record. The transcript \(shown) was not "
                + "changed. Exploratory: not a study's evidence."
            sink.out(message)
            return result(message, changed: false, payload: payload)
        }

        let generation = PlaygroundTranscript.Generation(
            generatedAt: ISO8601DateFormatter().string(from: now), target: target.kind,
            site: target.siteID, endpoint: target.endpoint.absoluteString,
            model: .init(
                id: steering.model, revision: slot.revision, dtype: slot.dtype,
                device: slot.device),
            engine: .init(
                name: capabilities.engine,
                version: capabilities.runningEngineVersion ?? capabilities.serverVersion,
                buildCommit: capabilities.deployedBuildCommit, role: capabilities.serverRole,
                // The capabilities above are the endpoint's (a cluster's
                // controller), and its commit on disk is not the build of
                // the process that wrote the turn. That process names
                // itself when the turn is done.
                generatedBy: answeredBy.record?.generatedBy.map {
                    .init(name: $0.engine, version: $0.version, role: $0.role)
                }),
            steering: steering.record,
            sampling: .init(
                temperature: steering.temperature, maxTokens: maxTokens,
                promptMode: steering.promptMode, systemPrompt: steering.systemPrompt,
                thinking: steering.thinking,
                reasoningEffort: answeredBy.record?.reasoningEffort,
                repeatable: steering.temperature == 0),
            contextSHA256: context)
        if continuing {
            try transcript.continueLast(with: generated, generation: generation)
        } else {
            try transcript.appendGenerated(text: generated, generation: generation)
        }
        do {
            try transcript.save(
                to: url, expecting: asked.expected, workspaceRoot: workspaceRoot)
        } catch let refusal as PlaygroundTranscript.Refusal where refusal.kind == .changedMeanwhile {
            // The model answered, and another command wrote the transcript
            // while it did (an edit, a seeded turn, another answer). That
            // command's file stands. The text is in the answer, so it is
            // not lost with the turn.
            var payload = basePayload
            payload["transcriptChanged"] = .bool(false)
            payload["text"] = .string(generated)
            throw Refusal(
                state: .refused, code: "transcriptChangedMeanwhile",
                reason: "\(steering.model) answered, and the transcript \(shown) was "
                    + "written by another command while it did, so this turn was not "
                    + "recorded over that command's work. The transcript is as that "
                    + "command left it.",
                repairAction: "What the model wrote is in this answer's `text`, and it "
                    + "answered the transcript as it was before the other change. To "
                    + "answer the transcript as it is now, run this command again. To "
                    + "keep this answer beside it, branch the transcript (\(program) "
                    + "playground branch --transcript \(shown) --from <n> --to <name>) "
                    + "and record the text there with \(program) playground seed "
                    + "--role assistant.",
                payload: payload)
        } catch {
            // The model answered and the file could not be written. The text
            // is in the answer, so it is not lost with the turn.
            var payload = basePayload
            payload["transcriptChanged"] = .bool(false)
            payload["text"] = .string(generated)
            throw Refusal(
                state: .failed, code: "transcriptNotSaved",
                reason: "\(steering.model) answered, and the transcript could not be "
                    + "written to \(url.path) (\(error.localizedDescription)). The turn "
                    + "was not recorded. The transcript was not changed.",
                repairAction: "Check that \(url.deletingLastPathComponent().path) can be "
                    + "written, then generate the turn again. What the model wrote is "
                    + "in this answer's `text`.",
                payload: payload)
        }

        var payload = basePayload
        payload["transcriptPath"] = .string(url.path)
        payload["turns"] = .number(Double(transcript.turns.count))
        payload["created"] = .bool(!exists)
        payload["text"] = .string(generated)
        payload["turn"] = turnPayload(
            transcript.turns[transcript.turns.count - 1], number: transcript.turns.count)
        payload["generation"] = json(generation)
        if !generation.sampling.repeatable {
            payload["note"] = .string(
                "This turn was sampled at a temperature above zero, and the engine's "
                    + "route takes no seed, so it cannot be generated again exactly.")
        }
        let steered: String
        switch steering.record.kind {
        case "agent": steered = "through the agent \(steering.record.agent?.name ?? "")"
        case "cells":
            steered =
                "steered by \(steering.record.cells.count) cell"
                + (steering.record.cells.count == 1 ? "" : "s")
        default: steered = "unsteered"
        }
        let message =
            (continuing
                ? "Continued turn \(transcript.turns.count)"
                : "Generated turn \(transcript.turns.count)")
            + " with \(steering.model), \(steered), and recorded it in \(shown). "
            + "Exploratory: not a study's evidence."
        sink.out(message)
        return result(message, changed: true, payload: payload)
    }
}
