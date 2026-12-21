import Foundation
import Testing
import SteeringKit

@testable import ExperimentKit

// `steerlab-cli playground` (issue #23) against an engine stubbed below the
// client: what goes on the wire, what a person reads, what an agent gets in
// the envelope, and what is left on disk. The transcript's own rules are in
// `PlaygroundTranscriptTests`.
@Suite(.serialized) struct PlaygroundCLITests {

    // MARK: - The stubbed engine

    /// One request the client made.
    struct Call: Sendable {
        var method: String
        var path: String
        var query: String
        var authorization: String?
        var body: Data

        var route: String { "\(method) \(path)" }
        var json: [String: Any] {
            (try? JSONSerialization.jsonObject(with: body)) as? [String: Any] ?? [:]
        }
    }

    /// One answer the stubbed engine gives.
    enum Answer {
        case json(Int, Any)
        /// An event stream, or any other body sent as it is.
        case text(Int, String)
        /// The connection fails before any answer.
        case unreachable
    }

    struct Outcome {
        var envelope: SteerLabCLIEnvelope
        var exitCode: Int32
        var stdout: String
        var stderr: String
        var calls: [Call]

        var routes: [String] { calls.map(\.route) }
        var code: String? { envelope.error?.code }
        func result(_ key: String) -> JSONValue? { envelope.result?[key] }
        func made(_ route: String) -> Call? { calls.last { $0.route == route } }
    }

    static var workstation: [String: Any] { [
        "apiSchemaVersion": "2026-07-01", "engine": "python-hf-transformers",
        "serverVersion": "0.9.25", "serverRole": "workstation",
        "chat": [
            "seededTurns": true, "continueFinalMessage": true, "loadStream": true,
            "loadPreflight": true, "requireLoaded": true, "loadWithoutDownload": true,
        ] as [String: Any],
    ] }

    static var controller: [String: Any] { [
        "apiSchemaVersion": "2026-07-01", "engine": "python-hf-transformers",
        "serverVersion": "0.9.25", "serverRole": "controller",
        "chat": [
            "seededTurns": true, "continueFinalMessage": true, "loadStream": true,
            "loadPreflight": true, "gpuSession": true, "requireLoaded": true,
            "loadWithoutDownload": true,
        ] as [String: Any],
    ] }

    /// An engine from before it had one of these abilities.
    static func engine(
        _ base: [String: Any] = Self.workstation, without ability: String
    ) -> [String: Any] {
        var engine = base
        var chat = engine["chat"] as? [String: Any] ?? [:]
        chat[ability] = nil
        engine["chat"] = chat
        return engine
    }

    static func state(
        loaded: [String] = ["stub/model"], sizes: [String: Int] = [:]
    ) -> [String: Any] {
        [
            "models": loaded, "isBusy": false, "jobs": [Any](),
            "loadedModels": loaded.map {
                [
                    "modelID": $0, "revision": "rev1", "dtype": "bf16", "device": "mps",
                    "numLayers": 24,
                ] as [String: Any]
            },
            "modelSizesBytes": sizes,
        ]
    }

    static func session(_ state: String, extra: [String: Any] = [:]) -> [String: Any] {
        var record: [String: Any] = [
            "sessionGeneration": "g1", "state": state, "slurmJobID": "9001",
            "gpuType": "A100",
        ]
        for (key, value) in extra { record[key] = value }
        return ["session": record]
    }

    static func vector(
        _ concept: String, run: String = "run-a", layerCount: Int = 24,
        substrate: String = "python-hf-transformers", norms: [Double]? = nil,
        hasNorms: Bool? = true, model: String = "stub/model"
    ) -> [String: Any] {
        var row: [String: Any] = [
            "id": "/srv/workspace/runs/\(run)/\(concept)", "runDirectory": "runs/\(run)",
            "name": concept, "concept": concept, "modelID": model,
            "layerCount": layerCount, "hiddenSize": 64, "substrate": substrate,
            "workspaceRelativeID": "runs/\(run)/\(concept)",
            "tensorSha256": "tensor-\(concept)", "sidecarSha256": "sidecar-\(concept)",
        ]
        if let hasNorms { row["hasResidualNorms"] = hasNorms }
        if let norms { row["residualNormPerLayer"] = norms }
        return row
    }

    /// The copy of the model the stubbed engine's state reports
    /// (`state()`), as an engine that generates only with a loaded model
    /// names it when a turn is done.
    static var loadedCopy: [String: Any] {
        ["modelID": "stub/model", "revision": "rev1", "dtype": "bf16", "device": "mps"]
    }

    /// An event stream that writes these pieces and then finishes, naming
    /// the copy of the model that answered, as an engine that keeps
    /// `requireLoaded` always does. `answeredBy: nil` is an engine that
    /// names none.
    static func stream(
        _ pieces: [String], finished: Bool = true,
        answeredBy slot: [String: Any]? = Self.loadedCopy,
        also extra: [String: Any] = [:]
    ) -> Answer {
        func line(_ event: [String: Any]) -> String {
            let data = try! JSONSerialization.data(withJSONObject: event)
            return "data: " + String(decoding: data, as: UTF8.self)
        }
        var lines = pieces.map { line(["chunk": $0]) }
        if finished {
            var done: [String: Any] = ["done": true, "variant": ["source": "inline"]]
            if let slot { done["loadedModel"] = slot }
            for (key, value) in extra { done[key] = value }
            lines.append(line(done))
        }
        return .text(200, lines.joined(separator: "\n\n") + "\n\n")
    }

    /// A stream in which the engine reports an error, with the HTTP status
    /// it gives a request it turned down when there is one.
    static func streamError(_ sentence: String, status: Int? = nil) -> Answer {
        var event: [String: Any] = ["error": sentence]
        if let status { event["errorStatus"] = status }
        let data = try! JSONSerialization.data(withJSONObject: event)
        return .text(200, "data: " + String(decoding: data, as: UTF8.self) + "\n\n")
    }

    static let generate = "POST /api/variant/generate/stream"

    /// Run one playground command against the stubbed engine. A route answers
    /// with its list in order, and repeats the last answer after that.
    func run(
        _ args: [String], engine: [String: Any] = Self.workstation,
        routes: [String: [Answer]] = [:], workspace: URL? = nil, target: [String] = Self.url,
        token: String? = nil, during: (@Sendable (Call) -> Void)? = nil
    ) async throws -> Outcome {
        var prepared: [String: [(Int, Data)?]] = [:]
        var table = routes
        if table["GET /api/capabilities"] == nil { table["GET /api/capabilities"] = [.json(200, engine)] }
        for (route, answers) in table {
            prepared[route] = try answers.map { answer in
                switch answer {
                case .json(let status, let body):
                    (status, try JSONSerialization.data(withJSONObject: body))
                case .text(let status, let body): (status, Data(body.utf8))
                case .unreachable: nil
                }
            }
        }
        let served = prepared
        let calls = WiringLocked<[Call]>([])
        let counts = WiringLocked<[String: Int]>([:])
        PlaygroundStubURLProtocol.handler = { request in
            var body = request.httpBody ?? Data()
            if let stream = request.httpBodyStream {
                stream.open()
                defer { stream.close() }
                var buffer = [UInt8](repeating: 0, count: 4096)
                while stream.hasBytesAvailable {
                    let read = stream.read(&buffer, maxLength: buffer.count)
                    guard read > 0 else { break }
                    body.append(buffer, count: read)
                }
            }
            let call = Call(
                method: request.httpMethod ?? "GET", path: request.url?.path ?? "",
                query: request.url?.query ?? "",
                authorization: request.value(forHTTPHeaderField: "Authorization"), body: body)
            calls.withLock { $0.append(call) }
            // What another command does while this one waits on the engine.
            during?(call)
            guard let answers = served[call.route], !answers.isEmpty else {
                return (Data(#"{"detail":"the stub has no such route"}"#.utf8), 404)
            }
            let index = counts.withLock { counts -> Int in
                let index = counts[call.route, default: 0]
                counts[call.route] = index + 1
                return index
            }
            guard let (status, data) = answers[min(index, answers.count - 1)] else {
                throw URLError(.cannotConnectToHost)
            }
            return (data, status)
        }
        defer { PlaygroundStubURLProtocol.handler = nil }
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [PlaygroundStubURLProtocol.self]
        let session = URLSession(configuration: configuration)

        let stdout = WiringLocked("")
        let stderr = WiringLocked("")
        let sink = ExperimentCLISink(
            out: { text in stdout.withLock { $0 += text + "\n" } },
            outRaw: { text in stdout.withLock { $0 += text } },
            err: { text in stderr.withLock { $0 += text } })
        ExperimentRootOverrideLock.acquire()
        let temp =
            workspace
            ?? FileManager.default.temporaryDirectory
            .appending(component: "playground-cli-\(UUID().uuidString)")
        ExperimentStore.rootOverride = temp
        defer {
            ExperimentStore.rootOverride = nil
            if workspace == nil { try? FileManager.default.removeItem(at: temp) }
            ExperimentRootOverrideLock.release()
        }
        let result = await ExperimentCLIRunner.$remoteSessionOverride.withValue(session) {
            await PlaygroundCLI.$storedTokenOverride.withValue({ _ in token }) {
                await ExperimentCLIRunner(sink: sink, workspaceIsResolved: { true })
                    .run(
                        namespace: "playground",
                        args + (Self.engineVerbs.contains(args.first ?? "") ? target : []))
            }
        }
        return Outcome(
            envelope: result.envelope, exitCode: result.exitCode,
            stdout: stdout.withLock { $0 }, stderr: stderr.withLock { $0 },
            calls: calls.withLock { $0 })
    }

    static let url = ["--url", "http://127.0.0.1:1"]
    /// The verbs that talk to an engine. The others read and write a
    /// transcript only, and take no engine flag.
    static let engineVerbs: Set<String> = ["start", "status", "stop", "load", "unload", "say"]

    func workspace() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appending(component: "playground-ws-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    func transcript(_ name: String, in workspace: URL) throws -> PlaygroundTranscript {
        try PlaygroundTranscript.load(
            try PlaygroundTranscript.location(for: name, workspaceRoot: workspace))
    }

    // MARK: - Which engine

    @Test func exactlyOneEngineIsNamed() async throws {
        let none = try await run(["status"], target: [])
        #expect(none.exitCode == 64)
        #expect(none.envelope.error?.repairAction.contains("--site <id>") == true)
        #expect(none.calls.isEmpty)
        let two = try await run(["status"], target: Self.url + ["--local"])
        #expect(two.exitCode == 64)
        #expect(two.envelope.message.contains("more than one of --site, --url, and --local"))
        #expect(two.calls.isEmpty)
    }

    @Test func aTokenIsNeverTypedAndTheStoredOneIsSent() async throws {
        let typed = try await run(["status", "--token", "secret"])
        #expect(typed.exitCode == 64)
        #expect(typed.calls.isEmpty)
        let stored = try await run(
            ["status"], routes: ["GET /api/state": [.json(200, Self.state())]],
            token: "stored-token")
        #expect(stored.exitCode == 0)
        #expect(stored.calls.allSatisfy { $0.authorization == "Bearer stored-token" })
        #expect(!stored.stdout.contains("stored-token"))
        #expect(!stored.stderr.contains("stored-token"))
    }

    @Test func aRefusedTokenIsAPersonsToFix() async throws {
        let outcome = try await run(
            ["status"],
            routes: ["GET /api/capabilities": [.json(401, ["detail": "bad token"])]])
        #expect(outcome.exitCode == 10)
        #expect(outcome.code == "tokenRefused")
        #expect(outcome.envelope.state == .needsHumanAuthentication)
    }

    @Test func anEngineThatDoesNotAnswerIsARetry() async throws {
        let outcome = try await run(
            ["status"], routes: ["GET /api/capabilities": [.unreachable]])
        #expect(outcome.exitCode == 13)
        #expect(outcome.code == "engineUnreachable")
    }

    @Test func localFindsTheEngineThroughTheWorkspaceAndNeverStartsOne() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let absent = try await run(["status"], workspace: root, target: ["--local"])
        #expect(absent.exitCode == 66)
        #expect(absent.code == "localEngineNotRunning")
        #expect(absent.envelope.error?.repairAction.contains("An agent does not start a server") == true)
        #expect(absent.calls.isEmpty)

        try Data("4242 8765\n".utf8).write(to: LocalServerPidfile.url(workspaceRoot: root))
        func info(_ served: String?) -> Answer {
            var body: [String: Any] = ["service": "steerlab-server"]
            if let served { body["root"] = served }
            return .json(200, body)
        }
        func status(_ info: Answer?) async throws -> Outcome {
            var routes: [String: [Answer]] = ["GET /api/state": [.json(200, Self.state())]]
            if let info { routes["GET /api/info"] = [info] }
            return try await run(["status"], routes: routes, workspace: root, target: ["--local"])
        }
        let present = try await status(info(root.path))
        #expect(present.exitCode == 0)
        #expect(present.result("endpoint") == .string("http://127.0.0.1:8765"))
        #expect(present.result("target") == .string("local"))
        #expect(present.stdout.contains("Loaded: stub/model on mps."))
        #expect(present.routes.first == "GET /api/info")

        // The engine may name the same folder through a link.
        let link = FileManager.default.temporaryDirectory
            .appending(component: "playground-link-\(UUID().uuidString)")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: root)
        defer { try? FileManager.default.removeItem(at: link) }
        #expect(try await status(info(link.path)).exitCode == 0)

        // Or in another letter case, on a volume that ignores case: the
        // folder is asked, not the letters of its name.
        let shouted = root.deletingLastPathComponent()
            .appending(component: root.lastPathComponent.uppercased())
        if FileManager.default.fileExists(atPath: shouted.path) {
            #expect(try await status(info(shouted.path)).exitCode == 0)
        }
        #expect(PlaygroundCLI.sameFolder(root.path, link.path))
        #expect(!PlaygroundCLI.sameFolder(root.path, root.deletingLastPathComponent().path))
        // Two paths that are not there are compared by where they lead.
        #expect(PlaygroundCLI.sameFolder("/not/there/a", "/not/there/./b/../a"))
        #expect(!PlaygroundCLI.sameFolder("/not/there/a", "/not/there/b"))

        // The record names a port, and a record outlives its engine. What
        // answers there now serves another workspace, names none, asks for a
        // token (which the engine the app starts does not), or is not a
        // SteerLab engine: nothing more is asked of it.
        for (answer, phrase) in [
            (info("/somewhere/else"), "serves /somewhere/else"),
            (info(nil), "serves a place it does not name"),
            (nil, "what answers there is not this workspace's engine"),
            (Answer.json(401, ["detail": "bad token"]), "asks for a token (HTTP 401)"),
            // Only a 401 is about a token: a 403 is a refusal for another reason.
            (
                Answer.json(403, ["detail": "non-loopback Host header refused"]),
                "refuses this client (HTTP 403)"
            ),
            (Answer.unreachable, "nothing answers there"),
        ] {
            let stale = try await status(answer)
            #expect(stale.exitCode == 66, "\(phrase)")
            #expect(stale.code == "localEngineNotRunning", "\(phrase)")
            #expect(stale.envelope.message.contains(phrase), "\(stale.envelope.message)")
            #expect(stale.routes == ["GET /api/info"], "\(phrase)")
            #expect(stale.result("exploratory") == .bool(true))
        }
    }

    // MARK: - A workstation: no session, the same verbs

    @Test func aWorkstationHasNoSessionToStart() async throws {
        let outcome = try await run(
            ["start"], routes: ["GET /api/state": [.json(200, Self.state(loaded: []))]])
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.changed == false)
        #expect(outcome.envelope.message.contains("there is no GPU session to start"))
        #expect(outcome.envelope.nextAction?.verb == "playground load <model> --url http://127.0.0.1:1")
        #expect(!outcome.routes.contains("POST /api/session/start"))
        #expect(outcome.result("exploratory") == .bool(true))
    }

    @Test func aLoadedModelIsNotLoadedAgain() async throws {
        let outcome = try await run(
            ["load", "stub/model"], routes: ["GET /api/state": [.json(200, Self.state())]])
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.changed == false)
        #expect(outcome.envelope.message == "stub/model is already loaded on mps as bf16.")
        #expect(!outcome.routes.contains { $0.hasPrefix("POST") })
    }

    @Test func aPrecisionThatWasAskedForIsNotPassedOver() async throws {
        func load(_ dtype: String) async throws -> Outcome {
            try await run(
                ["load", "stub/model", "--dtype", dtype],
                routes: ["GET /api/state": [.json(200, Self.state())]])
        }
        // The same precision under its longer name is the same load.
        let same = try await load("bfloat16")
        #expect(same.exitCode == 0)
        #expect(same.envelope.changed == false)

        let other = try await load("float32")
        #expect(other.exitCode == 65)
        #expect(other.code == "loadedWithAnotherDtype")
        #expect(other.envelope.message.contains("already loaded as bfloat16, and --dtype asks for float32"))
        #expect(other.envelope.error?.repairAction.contains("playground unload stub/model") == true)
        #expect(!other.routes.contains { $0.hasPrefix("POST") })

        let word = try await load("double")
        #expect(word.exitCode == 64)
        #expect(word.envelope.message.contains("--dtype double is not a dtype"))
        #expect(word.calls.isEmpty)

        // An engine can hold two copies of one model. The one that runs in
        // the precision asked for is the answer, wherever it is in the
        // engine's list, and a precision that neither runs in names both.
        var two = Self.state()
        two["loadedModels"] = [
            ["modelID": "stub/model", "revision": "rev1", "dtype": "bf16", "device": "mps"],
            ["modelID": "stub/model", "revision": "rev2", "dtype": "float32", "device": "mps"],
        ]
        func loadBesideTwo(_ extra: [String]) async throws -> Outcome {
            try await run(
                ["load", "stub/model"] + extra,
                routes: ["GET /api/state": [.json(200, two)]])
        }
        let second = try await loadBesideTwo(["--dtype", "float32"])
        #expect(second.exitCode == 0)
        #expect(second.envelope.changed == false)
        #expect(second.envelope.message == "stub/model is already loaded on mps as float32.")
        let neither = try await loadBesideTwo(["--dtype", "float16"])
        #expect(neither.exitCode == 65)
        #expect(neither.code == "loadedWithAnotherDtype")
        #expect(
            neither.envelope.message.contains(
                "already loaded as bfloat16 and as float32, and --dtype asks for float16"))
        // At a revision that was named, only the copy at that revision counts.
        let pinned = try await loadBesideTwo(["--revision", "rev1", "--dtype", "float32"])
        #expect(pinned.exitCode == 65)
        #expect(
            pinned.envelope.message.contains(
                "already loaded at that revision as bfloat16, and --dtype asks for float32"))
        #expect(!pinned.routes.contains { $0.hasPrefix("POST") })
    }

    /// An engine that cannot say what is in its cache downloads what is not
    /// there as part of the load, so every load on it needs the flag.
    @Test func anEngineThatCannotSayWhatIsCachedLoadsOnlyWithTheDownloadFlag() async throws {
        let old = Self.engine(without: "loadPreflight")
        let routes: [String: [Answer]] = [
            "GET /api/state": [
                .json(200, Self.state(loaded: [])), .json(200, Self.state(loaded: ["stub/big"])),
            ],
            "POST /api/load/stream": [.text(200, #"data: {"done": true}"# + "\n\n")],
        ]
        let refused = try await run(["load", "stub/big"], engine: old, routes: routes)
        #expect(refused.exitCode == 11)
        #expect(refused.code == "approvalRequired")
        #expect(refused.envelope.message.contains("cannot say whether stub/big is in its cache"))
        #expect(refused.envelope.error?.repairAction.contains("--allow-download") == true)
        #expect(!refused.routes.contains("POST /api/load/stream"))
        #expect(!refused.routes.contains("GET /api/models/preflight"))

        let allowed = try await run(
            ["load", "stub/big", "--allow-download"], engine: old, routes: routes)
        #expect(allowed.exitCode == 0)
        #expect(allowed.routes.contains("POST /api/load/stream"))
        #expect(!allowed.routes.contains("GET /api/models/preflight"))
    }

    @Test func aLoadTheEngineTurnsDownIsARefusalAndOneThatBreaksIsAFailure() async throws {
        func load(_ answer: Answer) async throws -> Outcome {
            try await run(
                ["load", "stub/nope", "--allow-download"],
                routes: [
                    "GET /api/state": [.json(200, Self.state(loaded: []))],
                    "GET /api/models/preflight": [
                        .json(200, ["modelID": "stub/nope", "cached": true])
                    ],
                    "POST /api/load/stream": [answer],
                ])
        }
        let refused = try await load(
            Self.streamError("stub/nope is not a model this engine can find", status: 400))
        #expect(refused.exitCode == 65)
        #expect(refused.code == "engineRefused")
        #expect(refused.envelope.message.contains("stub/nope is not a model this engine can find"))

        let failed = try await load(Self.streamError("CUDA out of memory"))
        #expect(failed.exitCode == 70)
        #expect(failed.code == "engineFailed")
    }

    @Test func aLoadThatWouldDownloadNeedsItsFlag() async throws {
        let routes: [String: [Answer]] = [
            "GET /api/state": [
                .json(200, Self.state(loaded: [])), .json(200, Self.state(loaded: ["stub/big"])),
            ],
            "GET /api/models/preflight": [
                .json(200, ["modelID": "stub/big", "cached": false, "downloadBytes": 5 << 30])
            ],
            "POST /api/load/stream": [
                .text(
                    200,
                    #"data: {"status": "downloading"}"# + "\n\n" + #"data: {"done": true}"#
                        + "\n\n")
            ],
        ]
        let refused = try await run(["load", "stub/big"], routes: routes)
        #expect(refused.exitCode == 11)
        #expect(refused.code == "approvalRequired")
        #expect(refused.envelope.message.contains("about 5.0 GiB"))
        #expect(refused.envelope.error?.repairAction.contains("--allow-download") == true)
        #expect(!refused.routes.contains("POST /api/load/stream"))
        #expect(refused.made("GET /api/models/preflight")?.query == "model=stub/big")

        let allowed = try await run(["load", "stub/big", "--allow-download"], routes: routes)
        #expect(allowed.exitCode == 0)
        #expect(allowed.envelope.changed)
        #expect(allowed.envelope.message == "Loaded stub/big on mps (revision rev1).")
        let body = try #require(allowed.made("POST /api/load/stream")).json
        #expect(body["model"] as? String == "stub/big")
        #expect(body["dtype"] as? String == "auto")
        #expect(body["allowDownload"] as? Bool == true)
        #expect(allowed.stderr.contains("playground: downloading"))
    }

    /// The engine's word on its cache is an estimate taken before the load.
    /// What keeps a load without approval from downloading is the engine
    /// being told not to: the load carries the decision.
    @Test func aLoadWithoutTheFlagTellsTheEngineNotToDownload() async throws {
        for stream in [true, false] {
            let engine = stream ? Self.workstation : Self.engine(without: "loadStream")
            let route = stream ? "POST /api/load/stream" : "POST /api/load"
            let routes: [String: [Answer]] = [
                "GET /api/state": [
                    .json(200, Self.state(loaded: [])),
                    .json(200, Self.state(loaded: ["stub/big"])),
                ],
                "GET /api/models/preflight": [
                    .json(200, ["modelID": "stub/big", "cached": true])
                ],
                route: [
                    stream
                        ? .text(200, #"data: {"done": true}"# + "\n\n") : .json(200, ["ok": true])
                ],
            ]
            let plain = try await run(["load", "stub/big"], engine: engine, routes: routes)
            #expect(plain.exitCode == 0)
            #expect(try #require(plain.made(route)).json["allowDownload"] as? Bool == false)
            let allowed = try await run(
                ["load", "stub/big", "--allow-download"], engine: engine, routes: routes)
            #expect(allowed.exitCode == 0)
            #expect(try #require(allowed.made(route)).json["allowDownload"] as? Bool == true)
        }
    }

    /// The check said the model was cached, and the engine, told not to
    /// download, finds that it is not whole there: before the stream, inside
    /// it, or on the plain route. Nothing was fetched, and the answer asks
    /// for the approval with the load that was asked for.
    @Test func aCacheThatLacksTheModelAfterAllIsAnApprovalAndNotADownload() async throws {
        let sentence = "'stub/big' at revision abc is not whole in this engine's cache"
        let typed: [String: Any] = [
            "detail": [
                "code": "modelNotCached", "reason": sentence + ".",
                "repairAction": "Send the load again with allowDownload true.",
            ]
        ]
        let event = try JSONSerialization.data(withJSONObject: [
            "error": sentence, "errorStatus": 409, "code": "modelNotCached",
        ])
        let cases: [(engine: [String: Any], route: String, answer: Answer)] = [
            (Self.workstation, "POST /api/load/stream", .json(409, typed)),
            (
                Self.workstation, "POST /api/load/stream",
                .text(200, "data: " + String(decoding: event, as: UTF8.self) + "\n\n")
            ),
            (Self.engine(without: "loadStream"), "POST /api/load", .json(409, typed)),
        ]
        for (engine, route, answer) in cases {
            let refused = try await run(
                ["load", "stub/big", "--revision", "abc", "--dtype", "bf16"], engine: engine,
                routes: [
                    "GET /api/state": [.json(200, Self.state(loaded: []))],
                    "GET /api/models/preflight": [
                        .json(200, ["modelID": "stub/big", "cached": true])
                    ],
                    route: [answer],
                ])
            #expect(refused.exitCode == 11)
            #expect(refused.code == "approvalRequired")
            #expect(refused.envelope.changed == false)
            #expect(refused.envelope.message.contains(sentence))
            #expect(refused.envelope.message.contains("A download happens only with --allow-download."))
            #expect(refused.result("cached") == .bool(false))
            #expect(
                refused.envelope.error?.repairAction
                    == "Once the researcher approves the download, run: steerlab-cli "
                    + "playground load stub/big --url http://127.0.0.1:1 --revision abc "
                    + "--dtype bf16 --allow-download --json")
            #expect(try #require(refused.made(route)).json["allowDownload"] as? Bool == false)
        }
        // The same answer to a load that had leave to download is the
        // engine's refusal as it stands, and not a request for the flag.
        let withLeave = try await run(
            ["load", "stub/big", "--allow-download"],
            routes: [
                "GET /api/state": [.json(200, Self.state(loaded: []))],
                "GET /api/models/preflight": [
                    .json(200, ["modelID": "stub/big", "cached": true])
                ],
                "POST /api/load/stream": [.json(409, typed)],
            ])
        #expect(withLeave.exitCode == 65)
        #expect(withLeave.code == "engineRefused")
    }

    /// An engine from before `allowDownload` downloads what its cache lacks
    /// inside any load, whatever it said of its cache first. So every load
    /// on it needs the flag, and the key is not sent to it.
    @Test func anEngineThatCannotBeHeldToItsCacheLoadsOnlyWithTheDownloadFlag() async throws {
        let old = Self.engine(without: "loadWithoutDownload")
        let routes: [String: [Answer]] = [
            "GET /api/state": [
                .json(200, Self.state(loaded: [])), .json(200, Self.state(loaded: ["stub/big"])),
            ],
            "GET /api/models/preflight": [.json(200, ["modelID": "stub/big", "cached": true])],
            "POST /api/load/stream": [.text(200, #"data: {"done": true}"# + "\n\n")],
        ]
        let refused = try await run(
            ["load", "stub/big", "--revision", "abc"], engine: old, routes: routes)
        #expect(refused.exitCode == 11)
        #expect(refused.code == "approvalRequired")
        #expect(refused.envelope.message.contains("cannot be told to load without downloading"))
        #expect(refused.result("cached") == .bool(true))
        #expect(
            refused.envelope.error?.repairAction.contains(
                "playground load stub/big --url http://127.0.0.1:1 --revision abc "
                    + "--allow-download --json") == true)
        #expect(!refused.routes.contains("POST /api/load/stream"))

        let allowed = try await run(
            ["load", "stub/big", "--revision", "abc", "--allow-download"], engine: old,
            routes: routes)
        #expect(allowed.exitCode == 0)
        #expect(try #require(allowed.made("POST /api/load/stream")).json["allowDownload"] == nil)
    }

    /// The site's controller announces the ability and the GPU session's
    /// worker has to keep it. A worker from before it is not sent the load.
    @Test func aSessionWhoseWorkerCannotBeHeldToItsCacheAsksForTheFlag() async throws {
        let refused = try await run(
            ["load", "stub/big"], engine: Self.controller,
            routes: [
                "GET /api/session": [.json(200, Self.session("ready"))],
                "GET /api/state": [.json(200, Self.state(loaded: []))],
                "GET /api/models/preflight": [
                    .json(200, ["modelID": "stub/big", "cached": true])
                ],
                "POST /api/load/stream": [
                    .json(
                        409,
                        [
                            "detail": [
                                "code": "sessionLacksLoadWithoutDownload",
                                "reason": "The GPU session's worker does not announce "
                                    + "that it can be told to load a model without "
                                    + "downloading it. The request was not sent to it.",
                                "repairAction": "Send the load with allowDownload true.",
                            ]
                        ])
                ],
            ])
        #expect(refused.exitCode == 11)
        #expect(refused.code == "approvalRequired")
        #expect(refused.envelope.message.contains("was not sent to it"))
        #expect(refused.envelope.error?.repairAction.contains("--allow-download --json") == true)
        #expect(refused.envelope.error?.repairAction.contains("a new GPU session") == true)
    }

    /// An approval repair stands in for the command that was refused, with
    /// one flag added. It repeats what that command asked for: a repair
    /// that left the revision out would load another checkpoint.
    @Test func anApprovalRepairRepeatsTheLoadThatWasAskedFor() async throws {
        let refused = try await run(
            ["load", "stub/big", "--dtype", "bf16", "--revision", "feature branch"],
            routes: [
                "GET /api/state": [.json(200, Self.state(loaded: []))],
                "GET /api/models/preflight": [
                    .json(200, ["modelID": "stub/big", "cached": false])
                ],
            ])
        #expect(refused.exitCode == 11)
        #expect(
            refused.envelope.error?.repairAction
                == "Once the researcher approves the download, run: steerlab-cli playground "
                + "load stub/big --url http://127.0.0.1:1 --revision 'feature branch' "
                + "--dtype bf16 --allow-download --json")
        #expect(refused.made("GET /api/models/preflight")?.query.contains("revision=") == true)

        let unknown = try await run(
            ["load", "stub/big", "--revision", "abc"],
            engine: Self.engine(without: "loadPreflight"),
            routes: ["GET /api/state": [.json(200, Self.state(loaded: []))]])
        #expect(unknown.exitCode == 11)
        #expect(
            unknown.envelope.error?.repairAction.contains(
                "playground load stub/big --url http://127.0.0.1:1 --revision abc "
                    + "--allow-download --json") == true)
    }

    @Test func stopOnAWorkstationFreesTheModelAndLeavesTheEngine() async throws {
        let outcome = try await run(
            ["stop"], routes: ["POST /api/models/unload": [.json(200, ["ok": true, "unloaded": 1])]])
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.changed)
        #expect(outcome.envelope.message == "Unloaded 1 model. The engine keeps running.")
        #expect(!outcome.routes.contains("DELETE /api/session"))
    }

    // MARK: - A cluster: a GPU session first

    @Test func aSessionIsStartedOnlyWithItsFlag() async throws {
        let routes: [String: [Answer]] = [
            "GET /api/session": [.json(200, ["session": NSNull()])],
            "POST /api/session/start": [.json(200, Self.session("queued"))],
        ]
        let refused = try await run(["start"], engine: Self.controller, routes: routes)
        #expect(refused.exitCode == 11)
        #expect(refused.code == "approvalRequired")
        #expect(refused.envelope.changed == false)
        #expect(!refused.routes.contains("POST /api/session/start"))
        #expect(
            refused.envelope.error?.repairAction
                == "Once the researcher approves the session, run: steerlab-cli playground "
                + "start --url http://127.0.0.1:1 --allow-gpu-session --json")

        // The repair is the command that was refused, with the flag added:
        // the GPU, the partition, the time, the memory, the processors, and
        // the idle time that were asked for are asked for again.
        let asked = try await run(
            ["start", "--cpus", "8", "--gres", "gpu:A100:1", "--partition", "gpu_p",
             "--walltime", "02:00:00", "--memory", "64G", "--idle-minutes", "20"],
            engine: Self.controller, routes: routes)
        #expect(asked.exitCode == 11)
        #expect(!asked.routes.contains("POST /api/session/start"))
        #expect(
            asked.envelope.error?.repairAction
                == "Once the researcher approves the session, run: steerlab-cli playground "
                + "start --url http://127.0.0.1:1 --gres gpu:A100:1 --partition gpu_p "
                + "--walltime 02:00:00 --idle-minutes 20 --memory 64G --cpus 8 "
                + "--allow-gpu-session --json")

        // Asked for and still queued: a wait, and the request was made.
        let started = try await run(
            ["start", "--allow-gpu-session", "--gres", "gpu:A100:1", "--walltime", "02:00:00",
             "--idle-minutes", "20"],
            engine: Self.controller, routes: routes)
        #expect(started.exitCode == 12)
        #expect(started.code == "sessionStarting")
        #expect(started.envelope.changed)
        #expect(started.envelope.error?.repairAction.contains("playground status --url") == true)
        let body = try #require(started.made("POST /api/session/start")).json
        #expect(body["gres"] as? String == "gpu:A100:1")
        #expect(body["walltime"] as? String == "02:00:00")
        #expect(body["idleMinutes"] as? Int == 20)
        #expect(body["partition"] == nil)
        guard case .object(let session)? = started.result("session") else {
            Issue.record("the wait carries no session record")
            return
        }
        #expect(session["slurmJobID"] == .string("9001"))
    }

    @Test func anExistingSessionIsReportedAndNoneIsStarted() async throws {
        let outcome = try await run(
            ["start", "--allow-gpu-session"], engine: Self.controller,
            routes: ["GET /api/session": [.json(200, Self.session("ready"))]])
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.changed == false)
        #expect(outcome.envelope.message.hasPrefix("A GPU session already exists, so none was started."))
        #expect(!outcome.routes.contains("POST /api/session/start"))

        // A session that is ending is not one to use, and there is not yet
        // room for another: a wait, not "already exists".
        let ending = try await run(
            ["start", "--allow-gpu-session"], engine: Self.controller,
            routes: [
                "GET /api/session": [.json(200, Self.session("ending"))],
                "POST /api/session/start": [.json(200, Self.session("queued"))],
            ])
        #expect(ending.exitCode == 12)
        #expect(ending.code == "sessionEnding")
        #expect(ending.envelope.changed == false)
        #expect(ending.envelope.message.contains("no new session was asked for"))
        #expect(!ending.routes.contains("POST /api/session/start"))
    }

    @Test func aSessionAnotherClientStartedMeanwhileIsAdopted() async throws {
        var conflict = Self.session("starting")
        conflict["detail"] = "a session already exists"
        let outcome = try await run(
            ["start", "--allow-gpu-session"], engine: Self.controller,
            routes: [
                "GET /api/session": [.json(200, ["session": NSNull()])],
                "POST /api/session/start": [.json(409, conflict)],
            ])
        #expect(outcome.exitCode == 12)
        #expect(outcome.envelope.changed == false)
        #expect(outcome.envelope.message.hasPrefix("A GPU session already exists"))

        // The session the cluster names in its answer is one that is ending
        // (it began to end after `start` looked): the same wait as where
        // `start` finds it first, and not "already exists" with exit 0.
        var gone = Self.session("ending")
        gone["detail"] = "a session already exists"
        let ending = try await run(
            ["start", "--allow-gpu-session"], engine: Self.controller,
            routes: [
                "GET /api/session": [.json(200, ["session": NSNull()])],
                "POST /api/session/start": [.json(409, gone)],
            ])
        #expect(ending.exitCode == 12)
        #expect(ending.code == "sessionEnding")
        #expect(ending.envelope.changed == false)
        #expect(ending.envelope.message.contains("the cluster started no new session"))
        #expect(!ending.envelope.message.contains("already exists"))
        #expect(ending.result("session") != nil)
    }

    @Test func statusSaysWhatTheSessionIsDoing() async throws {
        func status(_ answer: Answer) async throws -> Outcome {
            try await run(
                ["status"], engine: Self.controller,
                routes: [
                    "GET /api/session": [answer],
                    "GET /api/state": [.json(200, Self.state())],
                ])
        }
        let none = try await status(.json(200, ["session": NSNull()]))
        #expect(none.exitCode == 0)
        #expect(none.envelope.message == "No GPU session is running.")
        #expect(none.envelope.nextAction?.missingPermissionFlags == ["--allow-gpu-session"])

        let queued = try await status(.json(200, Self.session("queued")))
        #expect(queued.exitCode == 12)
        #expect(queued.envelope.changed == false)
        #expect(!queued.routes.contains("GET /api/state"))

        let ready = try await status(
            .json(200, Self.session("ready", extra: ["idleRemainingSeconds": 1200])))
        #expect(ready.exitCode == 0)
        #expect(
            ready.envelope.message
                == "Loaded: stub/model on mps. The GPU session is ready, scheduler job 9001, "
                + "A100, 20 min of idle time left.")
        #expect(ready.envelope.nextAction == nil)

        let ended = try await status(
            .json(200, Self.session("failed", extra: ["stateDetail": "job 9001 timed out"])))
        #expect(ended.exitCode == 0)
        #expect(ended.envelope.message.contains("the last one: GPU session is failed"))
        #expect(ended.envelope.message.contains("job 9001 timed out"))

        let unknown = try await status(.json(200, Self.session("unknown")))
        #expect(unknown.exitCode == 13)
        #expect(unknown.code == "sessionStateUnknown")
    }

    @Test func stopEndsASessionItCanReadAndNoOther() async throws {
        let ready = try await run(
            ["stop"], engine: Self.controller,
            routes: [
                "GET /api/session": [.json(200, Self.session("ready"))],
                "DELETE /api/session": [.json(200, Self.session("ending"))],
            ])
        #expect(ready.exitCode == 0)
        #expect(ready.envelope.changed)
        #expect(ready.envelope.message == "Asked the cluster to end the GPU session (scheduler job 9001).")
        #expect(ready.made("DELETE /api/session")?.query == "")

        let unknown = try await run(
            ["stop"], engine: Self.controller,
            routes: ["GET /api/session": [.json(200, Self.session("unknown"))]])
        #expect(unknown.exitCode == 13)
        #expect(!unknown.routes.contains("DELETE /api/session"))

        let none = try await run(
            ["stop"], engine: Self.controller,
            routes: ["GET /api/session": [.json(200, Self.session("ended"))]])
        #expect(none.exitCode == 0)
        #expect(none.envelope.changed == false)
        #expect(!none.routes.contains("DELETE /api/session"))
    }

    @Test func aModelLoadsOnlyIntoASessionThatIsUp() async throws {
        let none = try await run(
            ["load", "stub/model"], engine: Self.controller,
            routes: ["GET /api/session": [.json(200, ["session": NSNull()])]])
        #expect(none.exitCode == 65)
        #expect(none.code == "noGPUSession")
        #expect(none.envelope.error?.repairAction.contains("--allow-gpu-session") == true)

        let queued = try await run(
            ["load", "stub/model"], engine: Self.controller,
            routes: ["GET /api/session": [.json(200, Self.session("starting"))]])
        #expect(queued.exitCode == 12)
        #expect(queued.code == "sessionStarting")
        #expect(!queued.routes.contains { $0.hasPrefix("POST") })
    }

    /// A model is loaded only inside a session, so with no session there is
    /// nothing to unload, and nothing here is a reason to start one.
    @Test func unloadWithNoSessionHasNothingToUnload() async throws {
        func unload(_ session: [String: Any], _ extra: [String] = []) async throws -> Outcome {
            try await run(
                ["unload"] + extra, engine: Self.controller,
                routes: [
                    "GET /api/session": [.json(200, session)],
                    "POST /api/models/unload": [.json(200, ["ok": true, "unloaded": 1])],
                ])
        }
        for session in [
            ["session": NSNull()] as [String: Any], Self.session("ended"),
            Self.session("failed"), Self.session("queued"), Self.session("ending"),
        ] {
            let outcome = try await unload(session)
            #expect(outcome.exitCode == 0, "\(session)")
            #expect(outcome.envelope.changed == false)
            #expect(outcome.result("unloaded") == .number(0))
            #expect(outcome.envelope.message.hasSuffix("there is nothing to unload."))
            #expect(outcome.envelope.nextAction == nil)
            #expect(!outcome.routes.contains("POST /api/models/unload"))
        }
        let unknown = try await unload(Self.session("unknown"))
        #expect(unknown.exitCode == 13)
        #expect(unknown.code == "sessionStateUnknown")
        #expect(!unknown.routes.contains("POST /api/models/unload"))

        let ready = try await unload(Self.session("ready"), ["stub/model"])
        #expect(ready.exitCode == 0)
        #expect(ready.envelope.changed)
        #expect(ready.made("POST /api/models/unload")?.json["modelID"] as? String == "stub/model")
    }

    @Test func aModelTooBigForTheSessionsGPUIsRefusedBeforeTheLoad() async throws {
        let outcome = try await run(
            ["load", "stub/huge", "--allow-download"], engine: Self.controller,
            routes: [
                "GET /api/session": [
                    .json(200, Self.session("ready", extra: ["gpuTotalMemoryBytes": 24 << 30]))
                ],
                "GET /api/state": [
                    .json(200, Self.state(loaded: [], sizes: ["stub/huge": 54 << 30]))
                ],
            ])
        #expect(outcome.exitCode == 65)
        #expect(outcome.code == "modelTooBig")
        #expect(outcome.envelope.message.contains("about 54.0 GiB"))
        #expect(outcome.envelope.message.contains("has 24.0 GiB"))
        #expect(!outcome.routes.contains { $0.hasPrefix("POST") })
        #expect(!outcome.routes.contains("GET /api/models/preflight"))
    }

    // MARK: - say

    @Test func sayAnswersTheTurnAndRecordsHowItWasWritten() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let outcome = try await run(
            ["say", "--transcript", "first", "--text", "Hello.", "--max-tokens", "40"],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream(["Hello", " back."])],
            ], workspace: root)
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.changed)
        #expect(outcome.stdout.hasPrefix("Hello back.\n"))
        #expect(
            outcome.envelope.message
                == "Generated turn 2 with stub/model, unsteered, and recorded it in "
                + "playground/first.json. Exploratory: not a study's evidence.")
        #expect(outcome.result("text") == .string("Hello back."))
        #expect(outcome.result("exploratory") == .bool(true))
        #expect(outcome.result("note") == nil)

        let body = try #require(outcome.made(Self.generate)).json
        // Every turn asks for a model that is already loaded, and no other.
        #expect(body["requireLoaded"] as? Bool == true)
        #expect(body["maxTokens"] as? Int == 40)
        #expect(body["temperature"] as? Double == 0)
        #expect(body["promptMode"] as? String == "chatAssistant")
        #expect(body["stripInterventions"] as? Bool == false)
        #expect(body["continueFinalMessage"] == nil)
        #expect(body["variantPath"] == nil)
        let variant = try #require(body["variant"] as? [String: Any])
        #expect(variant["baseModelID"] as? String == "stub/model")
        #expect((variant["injections"] as? [Any])?.isEmpty == true)
        let messages = try #require(body["messages"] as? [[String: Any]])
        #expect(messages.count == 1)
        #expect(messages[0]["role"] as? String == "user")
        #expect(messages[0]["content"] as? String == "Hello.")

        let saved = try transcript("first", in: root)
        #expect(saved.turns.map(\.origin) == [.typed, .generated])
        #expect(saved.turns[1].text == "Hello back.")
        let generation = try #require(saved.turns[1].generation)
        #expect(generation.target == "url")
        #expect(generation.endpoint == "http://127.0.0.1:1")
        #expect(generation.model == .init(id: "stub/model", revision: "rev1", dtype: "bf16", device: "mps"))
        #expect(generation.engine.name == "python-hf-transformers")
        #expect(generation.engine.version == "0.9.25")
        // An engine that names neither the process that generated nor the
        // effort leaves both out of the record: nothing is guessed.
        #expect(generation.engine.generatedBy == nil)
        #expect(generation.sampling.reasoningEffort == nil)
        #expect(generation.steering == .none)
        #expect(generation.sampling.maxTokens == 40)
        #expect(generation.sampling.repeatable)
        #expect(
            generation.contextSHA256
                == PlaygroundTranscript.contextDigest([(.user, "Hello.")]))
        #expect(saved.turnsWithChangedContext.isEmpty)
    }

    @Test func aSampledTurnSaysItCannotBeGeneratedAgainExactly() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let outcome = try await run(
            ["say", "--transcript", "first", "--text", "Hello.", "--temperature", "0.8"],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream(["Hi."])],
            ], workspace: root)
        #expect(outcome.exitCode == 0)
        guard case .string(let note)? = outcome.result("note") else {
            Issue.record("a sampled turn carries no note")
            return
        }
        #expect(note.contains("cannot be generated again exactly"))
        #expect(try transcript("first", in: root).turns[1].generation?.sampling.repeatable == false)
    }

    @Test func aCellSteersInResidualNormUnitsAndIsRecorded() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let outcome = try await run(
            ["say", "--transcript", "steered", "--text", "Hello.", "--vector", "happy",
             "--layer", "12", "--strength", "0.4", "--band-width", "3"],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                // A vector of the same name from another model is not offered,
                // so the name still means one artifact.
                "GET /api/vectors": [
                    .json(
                        200,
                        [
                            "vectors": [
                                Self.vector("happy"),
                                Self.vector("happy", run: "run-z", model: "other/model"),
                            ]
                        ])
                ],
                Self.generate: [Self.stream(["Joy!"])],
            ], workspace: root)
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.message.contains("steered by 1 cell"))
        let variant = try #require(
            outcome.made(Self.generate)?.json["variant"] as? [String: Any])
        #expect(variant["alphaInNormUnits"] as? Bool == true)
        #expect(variant["bandWidth"] as? Int == 3)
        let injections = try #require(variant["injections"] as? [[String: Any]])
        #expect(injections.count == 1)
        #expect(injections[0]["vectorArtifactID"] as? String == "/srv/workspace/runs/run-a/happy")
        #expect(injections[0]["layer"] as? Int == 12)
        #expect(injections[0]["alpha"] as? Double == 0.4)
        #expect(injections[0]["layers"] == nil)

        let steering = try #require(try transcript("steered", in: root).turns[1].generation?.steering)
        #expect(steering.kind == "cells")
        #expect(steering.strengthUnits == "residualNorm")
        #expect(steering.bandWidth == 3)
        #expect(steering.cells.count == 1)
        #expect(steering.cells[0].workspaceRelativeID == "runs/run-a/happy")
        #expect(steering.cells[0].tensorSHA256 == "tensor-happy")
        #expect(steering.cells[0].sidecarSHA256 == "sidecar-happy")
        #expect(steering.cells[0].layer == 12)
        #expect(steering.cells[0].strength == 0.4)
        #expect(steering.cells[0].mode == "add")
    }

    /// The playground is where a strength is found, so none is too large and a
    /// negative one is a direction, not a mistake.
    @Test func aStrengthIsNotCapped() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let outcome = try await run(
            ["say", "--transcript", "strong", "--text", "Hello.", "--vector", "happy",
             "--layer", "3", "--strength", "25", "--vector", "runs/run-b/sad", "--layer", "4",
             "--strength", "-1.5"],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                "GET /api/vectors": [
                    .json(200, ["vectors": [Self.vector("happy"), Self.vector("sad", run: "run-b")]])
                ],
                Self.generate: [Self.stream(["…"])],
            ], workspace: root)
        #expect(outcome.exitCode == 0)
        let injections = try #require(
            (outcome.made(Self.generate)?.json["variant"] as? [String: Any])?["injections"]
                as? [[String: Any]])
        #expect(injections.map { $0["alpha"] as? Double } == [25, -1.5])
        #expect(injections.map { $0["layer"] as? Int } == [3, 4])
    }

    @Test func anAblationAtOneLayerSaysSoOnTheWire() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        func injection(_ layer: String, _ extra: [String] = []) async throws -> (
            [String: Any], PlaygroundTranscript.Generation.Steering.Cell
        ) {
            let name = "ablate-\(layer)"
            let outcome = try await run(
                ["say", "--transcript", name, "--text", "Hello.", "--vector", "happy",
                 "--layer", layer, "--strength", "1", "--mode", "ablate"] + extra,
                routes: [
                    "GET /api/state": [.json(200, Self.state())],
                    "GET /api/vectors": [.json(200, ["vectors": [Self.vector("happy")]])],
                    Self.generate: [Self.stream(["Flat."])],
                ], workspace: root)
            #expect(outcome.exitCode == 0)
            let variant = try #require(
                outcome.made(Self.generate)?.json["variant"] as? [String: Any])
            let wire = try #require((variant["injections"] as? [[String: Any]])?.first)
            let cell = try #require(
                try transcript(name, in: root).turns[1].generation?.steering.cells.first)
            return (wire, cell)
        }
        let (one, oneCell) = try await injection("7", ["--centering", "neutralMean"])
        #expect(one["mode"] as? String == "ablate")
        #expect(one["layers"] as? [Int] == [7])
        #expect(one["centering"] as? String == "neutralMean")
        #expect(oneCell.layers == [7])
        #expect(oneCell.allLayers == nil)
        #expect(oneCell.centering == "neutralMean")

        let (all, allCell) = try await injection("all")
        #expect(all["mode"] as? String == "ablate")
        #expect(all["layers"] == nil)
        #expect(allCell.layers == nil)
        #expect(allCell.allLayers == true)
    }

    @Test func aCellThatCannotBeSentIsRefusedBeforeAnythingIsGenerated() async throws {
        func refusal(_ cell: [String], vectors: [[String: Any]]) async throws -> Outcome {
            let outcome = try await run(
                ["say", "--transcript", "t", "--text", "Hello."] + cell,
                routes: [
                    "GET /api/state": [.json(200, Self.state())],
                    "GET /api/vectors": [.json(200, ["vectors": vectors])],
                    Self.generate: [Self.stream(["never"])],
                ])
            #expect(!outcome.routes.contains(Self.generate))
            return outcome
        }
        let happy = Self.vector("happy")
        let cell = ["--vector", "happy", "--layer", "3", "--strength", "0.2"]

        let missing = try await refusal(cell, vectors: [])
        #expect(missing.exitCode == 66)
        #expect(missing.code == "vectorNotFound")

        let twice = try await refusal(cell, vectors: [happy, Self.vector("happy", run: "run-b")])
        #expect(twice.exitCode == 64)
        #expect(twice.code == "vectorAmbiguous")
        #expect(twice.envelope.message.contains("runs/run-a/happy, runs/run-b/happy"))

        let mac = try await refusal(cell, vectors: [Self.vector("happy", substrate: "swift-mlx")])
        #expect(mac.exitCode == 65)
        #expect(mac.code == "vectorWrongEngine")

        let deep = try await refusal(
            ["--vector", "happy", "--layer", "24", "--strength", "0.2"], vectors: [happy])
        #expect(deep.exitCode == 64)
        #expect(deep.code == "layerOutOfRange")
        #expect(deep.envelope.message.contains("layers 0 to 23"))

        let unmeasured = try await refusal(cell, vectors: [Self.vector("happy", hasNorms: false)])
        #expect(unmeasured.exitCode == 65)
        #expect(unmeasured.code == "noResidualNorm")
        #expect(
            unmeasured.envelope.error?.repairAction
                == ResidualNormConvention.measureNormsRepair)

        let unmeasuredAtThree = Self.vector(
            "happy", norms: [1, 1, 1, 0] + Array(repeating: 1, count: 20))
        let zero = try await refusal(cell, vectors: [unmeasuredAtThree])
        #expect(zero.code == "noResidualNorm")

        // A band reaches the layers beside the cell's own, and a strength in
        // residual-norm units needs the norm at each of them.
        let band = try await refusal(
            ["--vector", "happy", "--layer", "2", "--strength", "0.2", "--band-width", "3"],
            vectors: [unmeasuredAtThree])
        #expect(band.exitCode == 65)
        #expect(band.code == "noResidualNorm")
        #expect(
            band.envelope.message.contains(
                "no residual norm at layer 3, which the band around layer 2 reaches"))
        // The engine reads an even width as the next odd one, and the
        // transcript would record a width the turn was not generated under.
        let even = try await refusal(cell + ["--band-width", "2"], vectors: [happy])
        #expect(even.exitCode == 64)
        #expect(even.envelope.message.contains("--band-width 2 is not an odd whole number"))
        #expect(even.calls.isEmpty)

        // A vector is a direction in the model it was extracted from.
        let foreign = Self.vector("happy", model: "other/model")
        let another = try await refusal(cell, vectors: [foreign])
        #expect(another.exitCode == 65)
        #expect(another.code == "vectorFromAnotherModel")
        #expect(
            another.envelope.message.contains(
                "runs/run-a/happy was extracted from other/model, and this turn is answered by stub/model"))
        let byPath = try await refusal(
            ["--vector", "runs/run-a/happy", "--layer", "3", "--strength", "0.2"],
            vectors: [foreign])
        #expect(byPath.code == "vectorFromAnotherModel")
        let others = try await refusal(
            cell,
            vectors: [
                Self.vector("happy", model: "other/a"),
                Self.vector("happy", run: "run-b", model: "other/b"),
            ])
        #expect(others.code == "vectorFromAnotherModel")
        #expect(others.envelope.message.contains("extracted from other/a, other/b"))

        // Flags that do not make a cell are named before the engine is asked.
        for (flags, phrase) in [
            (["--layer", "3", "--strength", "0.2"], "came before any --vector"),
            (["--vector", "happy", "--layer", "3"], "has no --strength"),
            (["--vector", "happy", "--strength", "0.2"], "has no --layer"),
            (["--vector", "happy", "--layer", "all", "--strength", "0.2"], "--layer all is for an ablation"),
            (["--vector", "happy", "--layer", "3", "--strength", "0.2", "--centering", "neutralMean"],
             "--centering changes the direction an ablation removes"),
            (["--agent", "calm"] + cell, "not both in one turn"),
            (["--agent", "calm", "--revision", "rev1"], "do not apply with --agent"),
            (["--prompt-mode", "raw"], "--prompt-mode raw is not a prompt mode"),
        ] {
            let outcome = try await refusal(flags, vectors: [happy])
            #expect(outcome.exitCode == 64, "\(flags)")
            #expect(outcome.envelope.message.contains(phrase), "\(outcome.envelope.message)")
            #expect(outcome.calls.isEmpty, "\(flags)")
        }
    }

    @Test func sayDoesNotLoadAModelOnItsOwn() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        func say(
            _ extra: [String], state: [String: Any], engine: [String: Any] = Self.workstation,
            generate: Answer = Self.stream(["never"])
        ) async throws -> Outcome {
            try await run(
                ["say", "--transcript", "t", "--text", "Hello."] + extra, engine: engine,
                routes: ["GET /api/state": [.json(200, state)], Self.generate: [generate]],
                workspace: root)
        }
        let none = try await say([], state: Self.state(loaded: []))
        #expect(none.exitCode == 65)
        #expect(none.code == "modelNotLoaded")
        #expect(none.envelope.error?.repairAction.contains("playground load <model>") == true)

        let two = try await say([], state: Self.state(loaded: ["stub/a", "stub/b"]))
        #expect(two.exitCode == 64)
        #expect(two.code == "modelRequired")
        #expect(two.envelope.message.contains("stub/a, stub/b"))

        let other = try await say(["--model", "stub/other"], state: Self.state())
        #expect(other.exitCode == 65)
        #expect(other.code == "modelNotLoaded")
        #expect(other.envelope.error?.repairAction.contains("playground load stub/other") == true)

        // A model whose load is not finished is not one to answer with.
        var loading = Self.state()
        loading["loadedModels"] = [["modelID": "stub/model", "loading": true] as [String: Any]]
        let unfinished = try await say(["--model", "stub/model"], state: loading)
        #expect(unfinished.exitCode == 65)
        #expect(unfinished.code == "modelNotLoaded")

        // An engine that cannot be told "a loaded model only" loads one
        // inside the request where it finds none to reuse, and downloads
        // what is not in its cache. It is not asked for a turn at all.
        let old = try await say(
            [], state: Self.state(), engine: Self.engine(without: "requireLoaded"))
        #expect(old.exitCode == 65)
        #expect(old.code == "engineLacksRequireLoaded")
        #expect(old.envelope.error?.repairAction.contains("Update the engine") == true)
        #expect(!old.routes.contains("GET /api/state"))

        for outcome in [none, two, other, unfinished, old] {
            #expect(!outcome.routes.contains(Self.generate))
            #expect(outcome.result("exploratory") == .bool(true))
        }

        // Whether a copy of the model answers a pinned revision is the
        // engine's to say: its state names the commit a revision resolved
        // to, not the name it was loaded under. The request carries the
        // revision and "a loaded model only", and the engine's refusal is
        // the answer.
        let refusal: [String: Any] = [
            "detail": [
                "code": "modelNotLoaded",
                "reason": "stub/model at revision rev9 is not loaded on this engine (it "
                    + "holds stub/model at rev1), and this request asked for a loaded "
                    + "model only, so nothing was loaded for it",
                "repairAction": "Load the model first.",
            ] as [String: Any]
        ]
        let revision = try await say(
            ["--revision", "rev9"], state: Self.state(), generate: .json(409, refusal))
        #expect(revision.exitCode == 65)
        #expect(revision.code == "modelNotLoaded")
        #expect(revision.envelope.message.contains("it holds stub/model at rev1"))
        #expect(revision.envelope.message.hasSuffix("The transcript was not changed."))
        #expect(
            revision.envelope.error?.repairAction.contains(
                "playground load stub/model --revision rev9") == true)
        #expect(revision.result("transcriptChanged") == .bool(false))
        let sent = try #require(revision.made(Self.generate)).json
        #expect(sent["requireLoaded"] as? Bool == true)
        #expect((sent["variant"] as? [String: Any])?["baseRevision"] as? String == "rev9")

        // Nothing was generated, so no transcript was started.
        #expect(!FileManager.default.fileExists(atPath: root.appending(path: "playground/t.json").path))
    }

    /// One model can be loaded twice (two revisions, two precisions). The
    /// engine says which copy answered, and that is the one recorded.
    @Test func theTurnRecordsTheCopyOfTheModelTheEngineSaysAnswered() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        var state = Self.state()
        let first: [String: Any] = [
            "modelID": "stub/model", "revision": "rev1", "dtype": "bf16", "device": "mps",
        ]
        let second: [String: Any] = [
            "modelID": "stub/model", "revision": "rev2", "dtype": "float16",
            "device": "cuda:0",
        ]
        state["loadedModels"] = [first, second]
        let outcome = try await run(
            ["say", "--transcript", "which", "--text", "Hello."],
            routes: [
                "GET /api/state": [.json(200, state)],
                Self.generate: [Self.stream(["Hi."], answeredBy: second)],
            ], workspace: root)
        // Two copies of one model are one model: --model is not needed.
        #expect(outcome.exitCode == 0)
        let generation = try #require(try transcript("which", in: root).turns[1].generation)
        #expect(
            generation.model
                == .init(id: "stub/model", revision: "rev2", dtype: "float16", device: "cuda:0"))
    }

    /// The engine leaves a turn of nothing out of every later context, so a
    /// model that wrote nothing wrote no turn.
    @Test func anAnswerOfNothingIsReportedAndNotRecorded() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let routes: [String: [Answer]] = [
            "GET /api/state": [.json(200, Self.state())],
            Self.generate: [Self.stream([" ", "\n"])],
        ]
        let fresh = try await run(
            ["say", "--transcript", "quiet", "--text", "Hello."], routes: routes,
            workspace: root)
        #expect(fresh.exitCode == 0)
        #expect(fresh.envelope.changed == false)
        #expect(fresh.result("emptyAnswer") == .bool(true))
        #expect(fresh.result("transcriptChanged") == .bool(false))
        #expect(fresh.result("exploratory") == .bool(true))
        #expect(fresh.envelope.message.contains("stub/model wrote nothing"))
        #expect(
            !FileManager.default.fileExists(
                atPath: root.appending(path: "playground/quiet.json").path))

        // The same for a continuation: the turn stays as it was.
        _ = try await run(
            ["seed", "--transcript", "pre", "--role", "user", "--text", "Finish this."],
            workspace: root)
        _ = try await run(
            ["seed", "--transcript", "pre", "--role", "assistant", "--text", "The answer is"],
            workspace: root)
        let file = root.appending(path: "playground/pre.json")
        let before = try Data(contentsOf: file)
        let continued = try await run(
            ["say", "--transcript", "pre", "--continue"], routes: routes, workspace: root)
        #expect(continued.exitCode == 0)
        #expect(continued.result("emptyAnswer") == .bool(true))
        #expect(continued.envelope.message.contains("after the turn it was asked to continue"))
        #expect(try Data(contentsOf: file) == before)
    }

    @Test func aTurnThatCannotBeSavedIsAFailureThatKeepsWhatTheModelWrote() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appending(component: "playground")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o555], ofItemAtPath: folder.path)
        defer {
            try? FileManager.default.setAttributes(
                [.posixPermissions: 0o755], ofItemAtPath: folder.path)
        }
        // An account that may write anywhere cannot be shown this.
        guard !FileManager.default.isWritableFile(atPath: folder.path) else { return }
        let outcome = try await run(
            ["say", "--transcript", "locked", "--text", "Hello."],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream(["Kept."])],
            ], workspace: root)
        #expect(outcome.exitCode == 70)
        #expect(outcome.code == "transcriptNotSaved")
        #expect(outcome.result("text") == .string("Kept."))
        #expect(outcome.result("transcriptChanged") == .bool(false))
        #expect(outcome.envelope.error?.repairAction.contains("in this answer's `text`") == true)
    }

    /// A turn typed without `--text` would be dropped, and `say` would go on
    /// to answer the turn before it.
    @Test func aCommandThatCannotBeReadIsNamedBeforeAnyEngineIsAsked() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let stray = try await run(["say", "--transcript", "t", "Hello."], workspace: root)
        #expect(stray.exitCode == 64)
        #expect(stray.envelope.message.contains("Hello."))
        #expect(stray.calls.isEmpty)
        let extra = try await run(["status", "now"])
        #expect(extra.exitCode == 64)
        #expect(extra.calls.isEmpty)
        let unknown = try await run(["dance"], target: [])
        #expect(unknown.exitCode == 64)
        #expect(unknown.calls.isEmpty)

        // What a turn's command and its transcript decide on their own is
        // refused before an engine is looked for. With `--local` and no
        // engine recorded for the workspace, the answer is the command's
        // (64), and not that no engine is running (66).
        let none = try await run(
            ["say", "--transcript", "t", "--text", "Hello."], workspace: root,
            target: ["--local"])
        #expect(none.exitCode == 66)
        #expect(none.code == "localEngineNotRunning")
        for (flags, phrase) in [
            (["--text", "Hello.", "--prompt-mode", "raw"], "is not a prompt mode"),
            (["--text", "Hello.", "--max-tokens", "0"], "--max-tokens 0"),
            (["--text", "Hello.", "--agent", "a", "--thinking"], "do not apply with --agent"),
            (["--continue", "--text", "x"], "takes no new text"),
            ([], "nothing for the model to answer"),
        ] {
            let unread = try await run(
                ["say", "--transcript", "t"] + flags, workspace: root, target: ["--local"])
            #expect(unread.exitCode == 64, "\(flags)")
            #expect(unread.envelope.message.contains(phrase), "\(unread.envelope.message)")
            #expect(unread.calls.isEmpty, "\(flags)")
        }
        let outside = try await run(
            ["say", "--transcript", "../runs/t", "--text", "Hello."], workspace: root,
            target: ["--local"])
        #expect(outside.exitCode == 64)
        #expect(outside.envelope.message.contains("outside it"))
    }

    /// `--local` finds the engine through the workspace, so a command a
    /// local answer hands back names that workspace. Without it, the command
    /// run from another shell finds no engine, or another workspace's.
    @Test func aLocalEnginesRepairCommandNamesItsWorkspace() async throws {
        let root = FileManager.default.temporaryDirectory
            .appending(component: "playground ws \(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("4242 8765\n".utf8).write(to: LocalServerPidfile.url(workspaceRoot: root))
        let named = "--local --workspace '\(root.path)'"
        let routes: [String: [Answer]] = [
            "GET /api/info": [.json(200, ["service": "steerlab-server", "root": root.path])],
            "GET /api/state": [.json(200, Self.state(loaded: []))],
            "GET /api/models/preflight": [
                .json(200, ["modelID": "stub/big", "cached": false, "downloadBytes": 1024])
            ],
        ]
        let refused = try await run(
            ["load", "stub/big", "--revision", "abc", "--dtype", "bf16"], routes: routes,
            workspace: root, target: ["--local"])
        #expect(refused.exitCode == 11)
        #expect(refused.code == "approvalRequired")
        #expect(refused.made("POST /api/load/stream") == nil)
        #expect(
            refused.envelope.error?.repairAction
                == "Once the researcher approves the download, run: steerlab-cli "
                + "playground load stub/big \(named) --revision abc --dtype bf16 "
                + "--allow-download --json")

        // Every other command a local answer hands back does the same.
        let none = try await run(
            ["say", "--transcript", "t", "--text", "Hello."],
            routes: [
                "GET /api/info": [.json(200, ["service": "steerlab-server", "root": root.path])],
                "GET /api/state": [.json(200, Self.state(loaded: []))],
            ], workspace: root, target: ["--local"])
        #expect(none.exitCode != 0)
        #expect(
            none.envelope.error?.repairAction.contains(named) == true,
            "\(none.envelope.error?.repairAction ?? "no repair")")

        // An engine named by its address is found without a workspace, and
        // its commands are as they were.
        let byAddress = try await run(
            ["load", "stub/big"],
            routes: [
                "GET /api/state": [.json(200, Self.state(loaded: []))],
                "GET /api/models/preflight": [
                    .json(200, ["modelID": "stub/big", "cached": false])
                ],
            ])
        #expect(byAddress.envelope.error?.repairAction.contains("--workspace") == false)
    }

    @Test func sayNeedsSomethingToAnswer() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let empty = try await run(["say", "--transcript", "t"], workspace: root)
        #expect(empty.exitCode == 64)
        #expect(empty.code == "nothingToAnswer")
        #expect(empty.calls.isEmpty)
        let both = try await run(
            ["say", "--transcript", "t", "--continue", "--text", "x"], workspace: root)
        #expect(both.exitCode == 64)
        #expect(both.calls.isEmpty)
        let nothing = try await run(["say", "--transcript", "t", "--continue"], workspace: root)
        #expect(nothing.exitCode == 65)
        #expect(nothing.code == "nothingToContinue")
        let unnamed = try await run(["say", "--text", "Hello."], workspace: root)
        #expect(unnamed.exitCode == 64)
    }

    /// A longer turn, or one the shell would mangle, comes from a file. A
    /// turn that is itself a flag's spelling is refused by the shared parser,
    /// and the file is the way to send it.
    @Test func aTurnCanComeFromAFile() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(component: "turn.txt")
        try Data("--continue\nand a second line".utf8).write(to: file)
        let typed = try await run(
            ["say", "--transcript", "t", "--text", "--continue"], workspace: root)
        #expect(typed.exitCode == 64)
        #expect(typed.calls.isEmpty)
        let outcome = try await run(
            ["say", "--transcript", "t", "--text-file", file.path],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream(["Go on."])],
            ], workspace: root)
        #expect(outcome.exitCode == 0)
        let body = try #require(outcome.made(Self.generate)).json
        #expect(body["continueFinalMessage"] == nil)
        #expect(
            (body["messages"] as? [[String: Any]])?.first?["content"] as? String
                == "--continue\nand a second line")
        let both = try await run(
            ["say", "--transcript", "t", "--text", "x", "--text-file", file.path],
            workspace: root)
        #expect(both.exitCode == 64)
        let missing = try await run(
            ["say", "--transcript", "t", "--text-file", root.appending(component: "no.txt").path],
            workspace: root)
        #expect(missing.exitCode == 66)
        #expect(missing.code == "textFileNotFound")
    }

    @Test func aSeededTurnIsSentMarkedAndContinuedFromWhereItStops() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let user = try await run(
            ["seed", "--transcript", "pre", "--role", "user", "--text", "Finish this."],
            workspace: root)
        #expect(user.exitCode == 0)
        #expect(user.calls.isEmpty)
        #expect(user.result("created") == .bool(true))
        let seeded = try await run(
            ["seed", "--transcript", "pre", "--role", "assistant", "--text", "The answer is"],
            workspace: root)
        #expect(seeded.envelope.message.contains("(assistant, marked seeded)"))
        #expect(seeded.envelope.message.contains("without generating"))

        let outcome = try await run(
            ["say", "--transcript", "pre", "--continue"],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream([" forty-two."])],
            ], workspace: root)
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.message.hasPrefix("Continued turn 2 with stub/model"))
        let body = try #require(outcome.made(Self.generate)).json
        #expect(body["continueFinalMessage"] as? Bool == true)
        let messages = try #require(body["messages"] as? [[String: Any]])
        #expect(messages.map { $0["role"] as? String } == ["user", "assistant"])
        #expect(messages[1]["content"] as? String == "The answer is")
        #expect(messages[1]["seeded"] as? Bool == true)
        #expect(messages[0]["seeded"] == nil)

        let saved = try transcript("pre", in: root)
        #expect(saved.turns.count == 2)
        #expect(saved.turns[1].text == "The answer is forty-two.")
        #expect(saved.turns[1].marks == ["seeded", "continued"])
        #expect(saved.turns[1].generation == nil)
        #expect(saved.turnsWithChangedContext.isEmpty)

        // An engine without these abilities is told so, and nothing is sent.
        let old = Self.engine(without: "seededTurns")
        let refused = try await run(
            ["say", "--transcript", "pre", "--text", "And?"], engine: old,
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream(["never"])],
            ], workspace: root)
        #expect(refused.exitCode == 65)
        #expect(refused.code == "engineLacksSeededTurns")
        #expect(!refused.routes.contains(Self.generate))
    }

    @Test func anEditedGeneratedTurnIsSentMarked() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let routes: [String: [Answer]] = [
            "GET /api/state": [.json(200, Self.state())],
            Self.generate: [Self.stream(["First answer."]), Self.stream(["Second answer."])],
        ]
        _ = try await run(
            ["say", "--transcript", "e", "--text", "Hello."], routes: routes, workspace: root)
        let edit = try await run(
            ["edit", "--transcript", "e", "--turn", "2", "--text", "A changed answer."],
            workspace: root)
        #expect(edit.exitCode == 0)
        #expect(edit.calls.isEmpty)
        #expect(edit.envelope.message.contains("marked it edited; its first version is kept."))
        let again = try await run(
            ["say", "--transcript", "e", "--text", "Go on."],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream(["Second answer."])],
            ], workspace: root)
        #expect(again.exitCode == 0)
        let messages = try #require(
            again.made(Self.generate)?.json["messages"] as? [[String: Any]])
        #expect(messages.map { $0["content"] as? String }
            == ["Hello.", "A changed answer.", "Go on."])
        #expect(messages[1]["edited"] as? Bool == true)
        #expect(messages[0]["edited"] == nil)

        // Editing the first turn leaves the turns after it as they were, and
        // says which of them the model wrote under the earlier text.
        let earlier = try await run(
            ["edit", "--transcript", "e", "--turn", "1", "--text", "Goodbye."], workspace: root)
        #expect(earlier.envelope.message.contains("Turns 2, 4 were written by the model before this change"))
        #expect(earlier.result("turnsWithChangedContext") == .array([.number(2), .number(4)]))
        let shown = try await run(["show", "--transcript", "e"], workspace: root)
        #expect(shown.exitCode == 0)
        #expect(shown.envelope.changed == false)
        #expect(shown.stdout.contains("[2] assistant (edited) (written by the model before an earlier turn was changed)"))
        #expect(shown.stdout.contains("exploratory, not a study's evidence"))
    }

    @Test func aBranchKeepsTheTurnsAndLeavesTheSourceAlone() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try await run(
            ["say", "--transcript", "a", "--text", "Hello."],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream(["Hi."])],
            ], workspace: root)
        let source = root.appending(path: "playground/a.json")
        let before = try Data(contentsOf: source)
        let branch = try await run(
            ["branch", "--transcript", "a", "--from", "1", "--to", "b"], workspace: root)
        #expect(branch.exitCode == 0)
        #expect(branch.calls.isEmpty)
        #expect(
            branch.envelope.message
                == "Wrote playground/b.json with turns 1 to 1 of playground/a.json. "
                + "playground/a.json is unchanged.")
        #expect(try Data(contentsOf: source) == before)
        let branched = try transcript("b", in: root)
        #expect(branched.turns.count == 1)
        #expect(branched.branchedFrom?.transcript == "playground/a.json")
        #expect(branched.branchedFrom?.fileSHA256 == PlaygroundTranscript.sha256Hex(before))

        let again = try await run(
            ["branch", "--transcript", "a", "--from", "1", "--to", "b"], workspace: root)
        #expect(again.exitCode == 65)
        #expect(again.code == "transcriptExists")
        let outside = try await run(
            ["branch", "--transcript", "a", "--from", "1", "--to", "../runs/x"], workspace: root)
        #expect(outside.exitCode == 64)
        #expect(outside.code == "transcriptOutsidePlayground")
        let far = try await run(
            ["branch", "--transcript", "a", "--from", "9", "--to", "c"], workspace: root)
        #expect(far.exitCode == 64)
        #expect(far.code == "turnOutOfRange")
    }

    /// The capabilities a client reads are the endpoint's: on a cluster the
    /// controller's, with the commit on its disk now. The process that
    /// wrote the turn (the GPU session's worker, from the build it started
    /// with) names itself when the turn is done, and the record keeps the
    /// three apart. The effort is the one the engine says it rendered.
    @Test func aTurnRecordsTheProcessThatGeneratedItAndTheEffortItUsed() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        var controller = Self.controller
        controller["runningEngineVersion"] = "steerlab-server 0.9.25+controller"
        controller["deployedBuildCommit"] = "ondisk"
        let outcome = try await run(
            ["say", "--transcript", "a", "--text", "Hello."], engine: controller,
            routes: [
                "GET /api/session": [.json(200, Self.session("ready"))],
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [
                    Self.stream(
                        ["Hi."],
                        also: [
                            "generatedBy": [
                                "engine": "python-hf-transformers",
                                "version": "steerlab-server 0.9.24+worker", "role": "worker",
                            ],
                            "reasoningEffort": "low",
                        ])
                ],
            ], workspace: root)
        #expect(outcome.exitCode == 0)
        let generation = try #require(try transcript("a", in: root).turns[1].generation)
        #expect(generation.engine.version == "steerlab-server 0.9.25+controller")
        #expect(generation.engine.buildCommit == "ondisk")
        #expect(generation.engine.role == "controller")
        #expect(
            generation.engine.generatedBy
                == .init(
                    name: "python-hf-transformers", version: "steerlab-server 0.9.24+worker",
                    role: "worker"))
        #expect(generation.sampling.reasoningEffort == "low")
        // The answer carries the same record.
        guard case .object(let answered)? = outcome.result("generation"),
            case .object(let engine)? = answered["engine"],
            case .object(let sampling)? = answered["sampling"]
        else {
            Issue.record("the answer carries no generation record")
            return
        }
        #expect(
            engine["generatedBy"]
                == .object([
                    "name": .string("python-hf-transformers"),
                    "version": .string("steerlab-server 0.9.24+worker"),
                    "role": .string("worker"),
                ]))
        #expect(sampling["reasoningEffort"] == .string("low"))
        // The file reads back, and its turn still matches its digest.
        let shown = try await run(["show", "--transcript", "a"], workspace: root)
        #expect(shown.exitCode == 0)
    }

    /// `say` reads the transcript, waits on the model (minutes, for a long
    /// answer), and writes the whole transcript back. A turn that a
    /// researcher edits in that time is not written over by the copy `say`
    /// read before the edit: the edit stands, and the answer is not lost.
    @Test func anEditMadeWhileTheModelAnswersIsNotWrittenOver() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try await run(
            ["say", "--transcript", "a", "--text", "original"],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream(["First."])],
            ], workspace: root)
        let url = root.appending(path: "playground/a.json")
        let outcome = try await run(
            ["say", "--transcript", "a", "--text", "And then?"],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream(["Second."])],
            ], workspace: root,
            during: { call in
                guard call.route == Self.generate else { return }
                // Another command, while the model writes.
                var read = try! PlaygroundTranscript.read(url)
                _ = try! read.transcript.edit(
                    turn: 1, text: "accepted correction", path: url.path)
                try! read.transcript.save(
                    to: url, expecting: .bytes(read.bytes), workspaceRoot: root)
            })
        #expect(outcome.exitCode == 65)
        #expect(outcome.code == "transcriptChangedMeanwhile")
        #expect(outcome.envelope.changed == false)
        #expect(outcome.envelope.message.contains("written by another command while it did"))
        #expect(outcome.envelope.error?.repairAction.contains("this answer's `text`") == true)
        // The answer is in the envelope, and the edit is in the file.
        #expect(outcome.result("text") == .string("Second."))
        #expect(outcome.result("transcriptChanged") == .bool(false))
        let after = try transcript("a", in: root)
        #expect(after.turns.map(\.text) == ["accepted correction", "First."])
        #expect(after.turns[0].isEdited)

        // Run again, the turn is asked of the transcript as it is now.
        let again = try await run(
            ["say", "--transcript", "a", "--text", "And then?"],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream(["Second."])],
            ], workspace: root)
        #expect(again.exitCode == 0)
        #expect(
            try transcript("a", in: root).turns.map(\.text)
                == ["accepted correction", "First.", "And then?", "Second."])
    }

    /// Two commands that each found no transcript: the one that writes
    /// second does not replace what the first created.
    @Test func aTranscriptAnotherCommandCreatedWhileTheModelAnsweredIsNotReplaced() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appending(path: "playground/new.json")
        let outcome = try await run(
            ["say", "--transcript", "new", "--text", "Hello."],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream(["Hi."])],
            ], workspace: root,
            during: { call in
                guard call.route == Self.generate else { return }
                var other = PlaygroundTranscript()
                try! other.appendWritten(role: .user, text: "seeded meanwhile")
                try! other.save(to: url, expecting: .absent, workspaceRoot: root)
            })
        #expect(outcome.exitCode == 65)
        #expect(outcome.code == "transcriptChangedMeanwhile")
        #expect(outcome.result("text") == .string("Hi."))
        #expect(try transcript("new", in: root).turns.map(\.text) == ["seeded meanwhile"])
    }

    @Test func aTranscriptChangedByHandIsRefusedByEveryVerbThatReadsIt() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try await run(
            ["say", "--transcript", "h", "--text", "Hello."],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream(["The model's own words."])],
            ], workspace: root)
        let file = root.appending(path: "playground/h.json")
        let text = try String(contentsOf: file, encoding: .utf8)
        try text.replacingOccurrences(of: "The model's own words.", with: "A person's words.")
            .write(to: file, atomically: true, encoding: .utf8)
        for args in [
            ["show", "--transcript", "h"],
            ["edit", "--transcript", "h", "--turn", "1", "--text", "x"],
            ["branch", "--transcript", "h", "--from", "1", "--to", "h2"],
            ["seed", "--transcript", "h", "--role", "user", "--text", "x"],
            ["say", "--transcript", "h", "--text", "x"],
        ] {
            let outcome = try await run(args, workspace: root)
            #expect(outcome.exitCode == 65, "\(args)")
            #expect(outcome.code == "transcriptEditedByHand", "\(args)")
            #expect(outcome.envelope.error?.repairAction.contains("playground edit") == true)
            #expect(outcome.calls.isEmpty, "\(args)")
        }
    }

    @Test func anAnswerCutShortLeavesTheTranscriptAsItWas() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try await run(
            ["seed", "--transcript", "cut", "--role", "user", "--text", "Hello."],
            workspace: root)
        let file = root.appending(path: "playground/cut.json")
        let before = try Data(contentsOf: file)
        let cut = try await run(
            ["say", "--transcript", "cut"],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.stream(["Half an ans"], finished: false)],
            ], workspace: root)
        #expect(cut.exitCode == 70)
        #expect(cut.code == "streamInterrupted")
        #expect(cut.envelope.message.hasSuffix("The transcript was not changed."))
        #expect(cut.result("partialText") == .string("Half an ans"))
        #expect(cut.result("transcriptChanged") == .bool(false))
        #expect(try Data(contentsOf: file) == before)

        let failed = try await run(
            ["say", "--transcript", "cut"],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [.text(200, #"data: {"error": "CUDA out of memory"}"# + "\n\n")],
            ], workspace: root)
        #expect(failed.exitCode == 70)
        #expect(failed.code == "engineFailed")
        #expect(
            failed.envelope.message.hasSuffix("CUDA out of memory. The transcript was not changed."))
        #expect(try Data(contentsOf: file) == before)

        // A request the engine itself turned down, told inside the stream,
        // is a refusal with the engine's sentence, not a failed engine.
        let turnedDown = try await run(
            ["say", "--transcript", "cut"],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [Self.streamError("layer 99 is out of range", status: 400)],
            ], workspace: root)
        #expect(turnedDown.exitCode == 65)
        #expect(turnedDown.code == "engineRefused")
        #expect(turnedDown.envelope.message.contains("layer 99 is out of range"))
        #expect(turnedDown.result("transcriptChanged") == .bool(false))
        #expect(try Data(contentsOf: file) == before)

        let refused = try await run(
            ["say", "--transcript", "cut"],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [.json(409, ["detail": "the engine is busy with another turn"])],
            ], workspace: root)
        #expect(refused.exitCode == 65)
        #expect(refused.code == "engineRefused")
        #expect(refused.envelope.message.contains("the engine is busy with another turn"))
        #expect(try Data(contentsOf: file) == before)
    }

    @Test func aTemplateThatRefusesTheTurnOrderIsNamedBeforeAnythingIsSent() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let seeded = try await run(
            ["seed", "--transcript", "g", "--role", "assistant", "--text", "I begin.",
             "--model", "google/gemma-3-4b-it"], workspace: root)
        #expect(seeded.exitCode == 65)
        #expect(seeded.code == "templateRefusesTurnOrder")
        // Without a model named there is no template to ask.
        let free = try await run(
            ["seed", "--transcript", "g", "--role", "assistant", "--text", "I begin."],
            workspace: root)
        #expect(free.exitCode == 0)
        let said = try await run(
            ["say", "--transcript", "g", "--text", "Hello."],
            routes: [
                "GET /api/state": [.json(200, Self.state(loaded: ["google/gemma-3-4b-it"]))],
                Self.generate: [Self.stream(["never"])],
            ], workspace: root)
        #expect(said.exitCode == 65)
        #expect(said.code == "templateRefusesTurnOrder")
        #expect(!said.routes.contains(Self.generate))
    }

    @Test func aStoredAgentIsSentByItsPathAndHash() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let spec = InlineVariantComposer.compose(
            .init(
                baseModelID: "stub/model",
                slots: [
                    .init(
                        concept: "calm", vectorPath: "runs/run-a/calm", layer: 9, alpha: 0.3,
                        mode: .add, centering: nil)
                ],
                bandWidth: 1, alphaInNormUnits: true, promptMode: "chatAssistant",
                qwenThinkingEnabled: false, temperature: 0.7, systemPrompt: ""),
            name: "calm-agent")
        let detail: [String: Any] = [
            "variant": try JSONSerialization.jsonObject(with: JSONEncoder().encode(spec)),
            "hash": "agent-hash",
        ]
        let routes: [String: [Answer]] = [
            "GET /api/state": [.json(200, Self.state())],
            "GET /api/variants": [
                .json(
                    200,
                    [
                        "variants": [
                            [
                                "name": "calm-agent", "baseModelID": "stub/model",
                                "path": "variants/calm-agent.json", "injections": 1,
                            ] as [String: Any]
                        ]
                    ])
            ],
            "GET /api/variant/detail": [.json(200, detail)],
            "GET /api/vectors": [.json(200, ["vectors": [Self.vector("calm")]])],
            Self.generate: [Self.stream(["Easy now."])],
        ]
        let outcome = try await run(
            ["say", "--transcript", "agent", "--text", "Hello.", "--agent", "calm-agent"],
            routes: routes, workspace: root)
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.message.contains("through the agent calm-agent"))
        let body = try #require(outcome.made(Self.generate)).json
        #expect(body["variantPath"] as? String == "variants/calm-agent.json")
        #expect(body["variantHash"] as? String == "agent-hash")
        #expect(body["variant"] == nil)
        // The agent's own temperature, since none was typed.
        #expect(body["temperature"] as? Double == 0.7)

        let steering = try #require(try transcript("agent", in: root).turns[1].generation?.steering)
        #expect(steering.kind == "agent")
        #expect(steering.agent == .init(name: "calm-agent", path: "variants/calm-agent.json", sha256: "agent-hash"))
        #expect(steering.strengthUnits == "residualNorm")
        #expect(steering.cells.count == 1)
        #expect(steering.cells[0].layer == 9)
        #expect(steering.cells[0].strength == 0.3)
        #expect(steering.cells[0].tensorSHA256 == "tensor-calm")

        let missing = try await run(
            ["say", "--transcript", "agent2", "--text", "Hello.", "--agent", "nobody"],
            routes: routes, workspace: root)
        #expect(missing.exitCode == 66)
        #expect(missing.code == "agentNotFound")
        let wrong = try await run(
            ["say", "--transcript", "agent2", "--text", "Hello.", "--agent", "calm-agent",
             "--model", "stub/other"], routes: routes, workspace: root)
        #expect(wrong.exitCode == 64)
        #expect(!wrong.routes.contains(Self.generate))
    }

    @Test func aTurnOnAClusterNeedsASession() async throws {
        let outcome = try await run(
            ["say", "--transcript", "t", "--text", "Hello."], engine: Self.controller,
            routes: [
                "GET /api/session": [.json(200, ["session": NSNull()])],
                Self.generate: [Self.stream(["never"])],
            ])
        #expect(outcome.exitCode == 65)
        #expect(outcome.code == "noGPUSession")
        #expect(!outcome.routes.contains(Self.generate))
    }

    /// An engine that generates only with a loaded model names the copy that
    /// wrote the turn. One that announced the ability and names none did not
    /// keep to it, so it is not known which copy wrote the turn, or whether
    /// a model was loaded for it. The turn is not recorded under a guess,
    /// and what was written is in the answer.
    @Test func aTurnWhoseModelTheEngineDoesNotNameIsNotRecorded() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        for (name, pieces) in [("unnamed", ["Written."]), ("quiet", [" ", "\n"])] {
            let outcome = try await run(
                ["say", "--transcript", name, "--text", "Hello."],
                routes: [
                    "GET /api/state": [.json(200, Self.state())],
                    Self.generate: [Self.stream(pieces, answeredBy: nil)],
                ], workspace: root)
            #expect(outcome.exitCode == 70, "\(name)")
            #expect(outcome.code == "engineDidNotNameTheModel", "\(name)")
            #expect(outcome.result("text") == .string(pieces.joined()), "\(name)")
            #expect(outcome.result("transcriptChanged") == .bool(false), "\(name)")
            #expect(outcome.result("exploratory") == .bool(true), "\(name)")
            #expect(
                outcome.envelope.message.contains("whether a model was loaded for it"),
                "\(name)")
            #expect(
                outcome.envelope.error?.repairAction.contains("in this answer's `text`")
                    == true, "\(name)")
            #expect(
                !FileManager.default.fileExists(
                    atPath: root.appending(path: "playground/\(name).json").path), "\(name)")
        }
    }

    /// On a cluster the controller announces `requireLoaded`, and the GPU
    /// session's worker is the one that has to keep it. A worker that
    /// started before the engine was updated cannot, and the controller
    /// does not send it the turn. The answer is a refusal that says how to
    /// get a session that can.
    @Test func aSessionWhoseWorkerCannotKeepThePromiseIsNotGeneratedOn() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let refusal: [String: Any] = [
            "detail": [
                "code": "sessionLacksRequireLoaded",
                "reason": "The GPU session's worker runs an engine from before "
                    + "requireLoaded, so it cannot be told to generate only with a model "
                    + "that is already loaded. The request was not sent to it.",
                "repairAction": "End the GPU session and start a new one.",
            ] as [String: Any]
        ]
        let outcome = try await run(
            ["say", "--transcript", "old", "--text", "Hello."], engine: Self.controller,
            routes: [
                "GET /api/session": [.json(200, Self.session("ready"))],
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [.json(409, refusal)],
            ], workspace: root)
        #expect(outcome.exitCode == 65)
        #expect(outcome.code == "sessionLacksRequireLoaded")
        #expect(outcome.envelope.message.contains("The request was not sent to it."))
        #expect(outcome.envelope.message.hasSuffix("The transcript was not changed."))
        // Ending a session ends it for everything that uses it, and a new
        // one spends allocation: the repair is the researcher's to approve,
        // and its `start` carries the flag without which it answers 11.
        let repair = try #require(outcome.envelope.error?.repairAction)
        #expect(repair.contains("Once the researcher approves"))
        #expect(repair.contains("the Mac app included"))
        #expect(repair.contains("playground stop --url http://127.0.0.1:1 --json"))
        #expect(
            repair.contains(
                "playground start --url http://127.0.0.1:1 --allow-gpu-session --json"))
        #expect(repair.contains("playground load stub/model"))
        #expect(outcome.result("transcriptChanged") == .bool(false))
        #expect(outcome.result("exploratory") == .bool(true))
        #expect(
            !FileManager.default.fileExists(
                atPath: root.appending(path: "playground/old.json").path))
    }

    /// A model that is unloaded, or put out for another, after the engine
    /// accepted the turn: the engine says so inside the stream, with the
    /// status it gives the same thing before one. It is the same refusal,
    /// with the same repair.
    @Test func aModelUnloadedAfterTheTurnWasAcceptedIsTheSameRefusal() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let outcome = try await run(
            ["say", "--transcript", "gone", "--text", "Hello."],
            routes: [
                "GET /api/state": [.json(200, Self.state())],
                Self.generate: [
                    Self.streamError(
                        "stub/model is not loaded on this engine (it holds no model), and "
                            + "this request asked for a loaded model only, so nothing was "
                            + "loaded for it", status: 409)
                ],
            ], workspace: root)
        #expect(outcome.exitCode == 65)
        #expect(outcome.code == "modelNotLoaded")
        #expect(outcome.envelope.message.contains("it holds no model"))
        #expect(outcome.envelope.message.hasSuffix("The transcript was not changed."))
        #expect(
            outcome.envelope.error?.repairAction.contains("playground load stub/model") == true)
        #expect(outcome.result("transcriptChanged") == .bool(false))
    }

    /// A transcript that cannot be written is a failure with a name for the
    /// verbs that write one without an engine, and says what was not done.
    @Test func aTranscriptThatCannotBeWrittenIsNamedByEveryVerbThatWritesOne() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try await run(
            ["seed", "--transcript", "kept", "--role", "user", "--text", "Hello."],
            workspace: root)
        let folder = root.appending(component: "playground")
        let file = folder.appending(component: "kept.json")
        let before = try Data(contentsOf: file)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o555], ofItemAtPath: folder.path)
        defer {
            try? FileManager.default.setAttributes(
                [.posixPermissions: 0o755], ofItemAtPath: folder.path)
        }
        // An account that may write anywhere cannot be shown this.
        guard !FileManager.default.isWritableFile(atPath: folder.path) else { return }
        for (args, unsaved) in [
            (["seed", "--transcript", "kept", "--role", "assistant", "--text", "Hi."],
                "The turn was not added."),
            (["edit", "--transcript", "kept", "--turn", "1", "--text", "Hello there."],
                "The turn was not changed."),
            (["branch", "--transcript", "kept", "--from", "1", "--to", "copy"],
                "The branch was not written."),
        ] {
            let outcome = try await run(args, workspace: root)
            #expect(outcome.exitCode == 70, "\(args[0])")
            #expect(outcome.code == "transcriptNotSaved", "\(args[0])")
            #expect(outcome.envelope.message.hasSuffix(unsaved), "\(args[0])")
            #expect(outcome.result("transcriptChanged") == .bool(false), "\(args[0])")
            #expect(outcome.result("exploratory") == .bool(true), "\(args[0])")
        }
        #expect(try Data(contentsOf: file) == before)
        #expect(try FileManager.default.contentsOfDirectory(atPath: folder.path) == ["kept.json"])
    }

    /// Every answer of the family says it is exploratory, the ones that
    /// never reach the family included: a flag the parser does not know, a
    /// transcript verb with no workspace, a help page.
    @Test func everyAnswerOfTheFamilySaysItIsExploratory() async throws {
        let flag = try await run(["status", "--no-such-flag"], target: [])
        #expect(flag.exitCode == 64)
        #expect(flag.result("exploratory") == .bool(true))
        #expect(flag.calls.isEmpty)

        let help = try await run(["say", "--help"], target: [])
        #expect(help.exitCode == 0)
        #expect(help.result("exploratory") == .bool(true))

        let runner = ExperimentCLIRunner(
            sink: ExperimentCLISink(out: { _ in }, outRaw: { _ in }, err: { _ in }),
            workspaceIsResolved: { false })
        let nowhere = await runner.run(
            namespace: "playground", ["show", "--transcript", "t"])
        #expect(nowhere.envelope.error?.code == ExperimentCLIRunner.noWorkspaceCode)
        #expect(nowhere.envelope.result?["exploratory"] == .bool(true))

        // The mark is this family's alone.
        let other = await runner.run(namespace: "experiment", ["list", "--no-such-flag"])
        #expect(other.exitCode == 64)
        #expect(other.envelope.result?["exploratory"] == nil)
    }

    // MARK: - The declared surface

    @Test func helpNamesTheFamilyAsExploratory() async throws {
        let note = try #require(ExperimentCLIHelp.familyNotes["playground"])
        #expect(note.hasPrefix("Exploratory: nothing this family writes is a study's evidence."))
        for verb in PlaygroundCLI.verbs {
            let outcome = try await run([verb, "--help"], target: [])
            #expect(outcome.exitCode == 0, "\(verb)")
            #expect(outcome.calls.isEmpty, "\(verb)")
            let spec = try #require(ExperimentCLIParser.spec(namespace: "playground", verb: verb))
            #expect(ExperimentCLIHelp.text(for: spec).contains(note), "\(verb)")
            #expect(ExperimentCLIHelp.payload(for: spec)["note"] == .string(note), "\(verb)")
        }
        #expect(ExperimentCLIHelp.familyText(for: "playground").contains(note))
        #expect(ExperimentCLIHelp.familyPayload(for: "playground")["note"] == .string(note))
        // The note is this family's alone.
        #expect(!ExperimentCLIHelp.familyText(for: "experiment").contains("Exploratory"))
        #expect(
            Set(PlaygroundCLI.verbs)
                == Set(
                    ExperimentCLIParser.specs.filter { $0.namespace == "playground" }
                        .map(\.verb)))
    }
}

private final class PlaygroundStubURLProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var handler: (@Sendable (URLRequest) throws -> (Data, Int))?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let handler = Self.handler else {
            client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
            return
        }
        do {
            let (data, status) = try handler(request)
            let response = HTTPURLResponse(
                url: request.url!, statusCode: status, httpVersion: "HTTP/1.1",
                headerFields: ["Content-Type": "application/json"])!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}
}
