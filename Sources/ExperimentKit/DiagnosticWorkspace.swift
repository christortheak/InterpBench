import Foundation

/// The Python archive owner is the portable format authority. Mac adapters call
/// its local-only process entry point; no HTTP, model load or shell is involved.
/// Release builds read the bundled ServerPayload; only the interpreter and
/// client dependencies live outside the signed bundle.
public enum DiagnosticWorkspace {
    public static let actions = ["evidence-analyze", "policy-list", "policy-inspect", "policy-review", "policy-publish", "policy-attach-review", "policy-attach", "measurements-review", "measurements-save", "probe-list", "probe-inspect", "staged-request", "corpus-preview", "corpus-publish", "artifact-plan", "artifact-import", "setup-start", "setup-inspect", "sae-check", "sae-show", "sae-pin-plan", "sae-pin", "interview", "draft", "publish", "input-plan", "package", "import", "custody", "verify-custody", "results-export", "report", "results-report", "results-check-choices"]

    /// Actions only this Mac's own command line and app reach. They are not
    /// in `actions`, so the local HTTP service (`http`) never serves them:
    /// `lens-copy` reads a second folder on this machine, which a caller of
    /// that service must not be able to name. Python twin:
    /// `diagnostic_commands.LOCAL_ACTIONS`.
    public static let localActions = ["lens-push-plan", "lens-record", "lens-copy"]

    /// Asks the Python client only to confirm that its files are the source
    /// this build was compiled against: nothing is imported, read, or
    /// written. Internal to the bridge, so not one of the `actions` the
    /// command line routes.
    static let identityCheckAction = "client-identity"

    /// A well-formed action the Python client declined — a run folder with no
    /// report, an archive that fails custody, a plan that changed. The command
    /// line answers it `refused` (65) with this code and repair, as the Python
    /// client's own `science` verbs do. A request in the wrong shape is not
    /// one of these: it stays the `blocked` (64) malformed invocation it has
    /// always been. The Python client decides which is which, in one place
    /// (`diagnostic_commands.refusal_fields`), and says so in its answer.
    ///
    /// A third answer has its own state: a file named for a verb to read
    /// that is not there, or is there and cannot be read (`ScienceFiles`).
    /// It is `notFound` (66) with its own code, as a missing file is
    /// everywhere else on this command line.
    public struct Refusal: Error, Sendable, Equatable, CustomStringConvertible {
        public let code: String
        public let reason: String
        public let repairAction: String
        public let state: SteerLabCLIState

        /// A well-formed request that was declined: `refused` (65).
        init(code: String, reason: String, repairAction: String) {
            self.init(code: code, reason: reason, repairAction: repairAction, answering: .refused)
        }

        /// A file that is not there, or cannot be read: `notFound` (66).
        static func notFound(code: String, reason: String, repairAction: String) -> Refusal {
            Refusal(code: code, reason: reason, repairAction: repairAction, answering: .notFound)
        }

        private init(code: String, reason: String, repairAction: String, answering state: SteerLabCLIState) {
            self.code = code
            self.reason = reason
            self.repairAction = repairAction
            self.state = state
        }

        public var description: String { reason }
    }

    /// The error a declined answer from the Python client amounts to.
    static func failure(from object: [String: JSONValue]) -> any Error {
        let reason: String = if case .string(let text) = object["reason"] { text } else { "Diagnostic workspace operation refused." }
        let repair: String = if case .string(let text) = object["repairAction"] { text } else { ScientificPythonRuntime.setupHint }
        // A file that is not there keeps its code and its state, as it does
        // when this command line finds it missing itself.
        if case .string("notFound") = object["state"], case .string(let code) = object["code"],
           ScienceFiles.codes.contains(code)
        {
            return Refusal.notFound(code: code, reason: reason, repairAction: repair)
        }
        guard case .string("refused") = object["state"] else {
            return ExperimentError.malformed(reason, repair: repair)
        }
        let code: String = if case .string(let text) = object["code"], !text.isEmpty { text } else { "refused" }
        return Refusal(code: code, reason: reason, repairAction: repair)
    }

    /// Confirms, locally, that the Python client files match this build, and
    /// throws the same typed failure `perform` would. A remote step that
    /// ends in a local one calls this first, so a mismatch is found before
    /// the server has done any work.
    public static func confirmClientIdentity(python: URL? = nil, source: URL? = nil) async throws {
        _ = try await perform(identityCheckAction, payload: [:], python: python, source: source)
    }

    public static func perform(_ action: String, payload: [String: JSONValue],
                               python: URL? = nil, source: URL? = nil) async throws -> JSONValue {
        guard actions.contains(action) || localActions.contains(action)
            || action == identityCheckAction
        else {
            throw ExperimentError(reason: "Unknown diagnostic workspace action.")
        }
        // The Python client runs in a scratch directory that is removed when
        // it exits. A relative path it would open or write there is refused
        // here, before it runs, whoever asked (`ScienceFiles.requireFullPaths`).
        try ScienceFiles.requireFullPaths(payload)
        let source = try source ?? CodeResources.serverPayload()
        guard FileManager.default.fileExists(atPath: source.appending(path: "steerlab_server/__init__.py").path),
              FileManager.default.fileExists(atPath: source.appending(path: "steerlab_server/client/diagnostic_workspace.py").path) else {
            throw ExperimentError.malformed("The scientific Python payload is incomplete.", repair: ScientificPythonRuntime.setupHint)
        }
        guard let interpreter = python ?? ScientificPythonRuntime.interpreter,
              FileManager.default.isExecutableFile(atPath: interpreter.path) else {
            throw ExperimentError.malformed("Scientific workspace actions require a local Python client environment.", repair: ScientificPythonRuntime.setupHint)
        }
        let expected = PythonClientIdentity.sourceSHA256
        let input = try JSONEncoder().encode(JSONValue.object(["action": .string(action), "payload": .object(payload), "clientSHA256": .string(expected)]))
        return try await Task.detached {
            let temporary = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
            try FileManager.default.createDirectory(at: temporary, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
            defer { try? FileManager.default.removeItem(at: temporary) }
            let inputURL = temporary.appending(component: "input.json")
            try input.write(to: inputURL)
            let errorsURL = temporary.appending(component: "errors.txt")
            FileManager.default.createFile(atPath: errorsURL.path, contents: Data())
            let stdin = try FileHandle(forReadingFrom: inputURL)
            let stderr = try FileHandle(forWritingTo: errorsURL)
            defer { try? stdin.close(); try? stderr.close() }
            let process = Process(); let output = Pipe()
            process.executableURL = interpreter
            process.arguments = ["-B", "-s", "-m", "steerlab_server.client.diagnostic_workspace"]
            process.currentDirectoryURL = temporary
            var environment = ProcessInfo.processInfo.environment
            environment["PYTHONPATH"] = source.path
            environment.removeValue(forKey: "PYTHONHOME")
            process.environment = environment
            process.standardInput = stdin; process.standardOutput = output; process.standardError = stderr
            try process.run()
            let bytes = output.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            let answer = try? JSONDecoder().decode(JSONValue.self, from: bytes)
            if let failure = identityFailure(
                answer: answer, expected: expected, source: source,
                interpreter: interpreter, exitStatus: process.terminationStatus,
                errorOutput: { errorTail(errorsURL) })
            {
                throw ExperimentError.clientIdentity(failure)
            }
            guard case .object(let object) = answer else {
                throw ExperimentError(reason: "The local Python client returned no result.")
            }
            guard process.terminationStatus == 0, object["ok"] == .bool(true), let result = object["result"] else {
                throw failure(from: object)
            }
            return result
        }.value
    }

    /// The identity failure an answer from the Python client amounts to, or
    /// nil when it confirmed this build's identity. One cause per shape of
    /// answer (`ClientIdentityFailure.Cause`): no answer at all, an answer
    /// that stopped before it named an identity, or an identity that is not
    /// this build's.
    static func identityFailure(
        answer: JSONValue?, expected: String, source: URL, interpreter: URL,
        exitStatus: Int32, errorOutput: () -> String?
    ) -> ClientIdentityFailure? {
        let (layout, installation) = ClientIdentityFailure.classify(payload: source)
        func failure(_ cause: ClientIdentityFailure.Cause, actual: String? = nil,
                     reported: String? = nil, reason: String? = nil,
                     withOutput: Bool) -> ClientIdentityFailure {
            ClientIdentityFailure(
                cause: cause, expected: expected, actual: actual,
                payloadPath: reported ?? source.path, layout: layout,
                replacedWhileRunning: cause == .sourcesDiffer
                    && ClientIdentityFailure.replacedSinceLaunch(
                        payload: source, layout: layout, installation: installation),
                pythonReason: reason, errorOutput: withOutput ? errorOutput() : nil,
                exitStatus: cause == .sourcesDiffer ? nil : exitStatus,
                interpreterPath: interpreter.path)
        }
        guard case .object(let object) = answer else {
            return failure(.noAnswer, withOutput: true)
        }
        let reported: String? = if case .string(let path) = object["clientRoot"] { path } else { nil }
        let reason: String? = if case .string(let text) = object["reason"] { text } else { nil }
        guard case .string(let actual) = object["clientSHA256"] else {
            return failure(.identityNotReported, reported: reported, reason: reason,
                           withOutput: true)
        }
        guard actual == expected else {
            return failure(.sourcesDiffer, actual: actual, reported: reported,
                           reason: reason, withOutput: false)
        }
        return nil
    }

    /// The last few lines the Python client wrote to its error stream, for a
    /// failure that has nothing better to show.
    static func errorTail(_ url: URL) -> String? {
        guard let data = try? Data(contentsOf: url), !data.isEmpty else { return nil }
        let text = String(decoding: data.suffix(600), as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let lines = text.split(separator: "\n", omittingEmptySubsequences: true).suffix(3)
        let tail = lines.joined(separator: " | ")
        return tail.isEmpty ? nil : tail
    }

    static func http(_ action: String, body: Data, root: URL) async -> StudyAuthoringHTTP.Response {
        do {
            guard actions.contains(action) else {
                throw ExperimentError(reason: "Unknown diagnostic workspace action.")
            }
            let payload = try JSONDecoder().decode([String: JSONValue].self, from: body)
            guard case .string(let path) = payload["workspaceRoot"],
                  try ManifestFileTransaction.canonicalPath(URL(filePath: path)) == ManifestFileTransaction.canonicalPath(root) else {
                throw ExperimentError(reason: "The workbench is serving another workspace.")
            }
            if action.hasPrefix("artifact-"), case .string(let source) = payload["descriptionFile"] {
                let file = URL(filePath: source, relativeTo: root).standardizedFileURL.resolvingSymlinksInPath()
                let base = root.standardizedFileURL.resolvingSymlinksInPath()
                guard file.path.hasPrefix(base.path + "/") else {
                    throw ExperimentError(reason: "Stage the description and source files in this workbench workspace first.")
                }
            }
            return .json(try await perform(action, payload: payload))
        } catch { return StudyAuthoringHTTP.failure(error) }
    }
}

struct DiagnosticArguments {
    let verb: String
    let positional: String?
    let flags: [String: String]
    init(_ args: [String], namespace: String, takesValue: Bool) throws {
        guard let verb = args.first, let spec = ExperimentCLIParser.spec(namespace: namespace, verb: verb) else { throw ExperimentError(reason: "Unknown diagnostic command.") }
        self.verb = verb
        var flags: [String: String] = [:]; var positionals: [String] = []; var index = 1
        // A flag given twice is one of the things a command line can get
        // wrong, said with the rest and not instead of them. (It used to stop
        // the reading here, as an untyped failure, 70.)
        var repeated: Set<String> = []
        while index < args.count {
            let word = args[index]
            if spec.valueFlags.contains(word) || spec.booleanFlags.contains(word) {
                if flags[word] != nil { repeated.insert(word) }
                if spec.valueFlags.contains(word) {
                    guard args.indices.contains(index + 1), !args[index + 1].hasPrefix("--") else { throw ExperimentError(reason: "Missing value for " + word) }
                    flags[word] = args[index + 1]; index += 2
                } else { flags[word] = ""; index += 1 }
            } else { positionals.append(word); index += 1 }
        }
        // An incomplete command line is refused by name: the positional it
        // lacks, each required flag it lacks, and each flag given twice, with
        // where a missing plan hash comes from. Python twin:
        // `diagnostic_commands.validate`, sentence for sentence.
        let missing = spec.requiredFlags.filter { flags[$0] == nil }.sorted()
        guard positionals.count == (takesValue ? 1 : 0), missing.isEmpty, repeated.isEmpty else {
            let command = namespace + " " + verb
            let positional = takesValue ? (spec.positional.isEmpty ? "<argument>" : spec.positional) : ""
            throw ExperimentError.malformed(
                ScienceFiles.usageReason(
                    command: command, positional: positional, given: positionals.count, missing: missing,
                    repeated: repeated.sorted()),
                repair: ScienceFiles.usageRepair(
                    command: command, verb: namespace == "science" ? verb : nil,
                    planMissing: missing.contains(ScienceFiles.planFlag)))
        }
        self.flags = flags; self.positional = positionals.first
    }
}

enum DiagnosticWorkspaceCLI {
    /// The value flags carried to the Python action as request fields. Python
    /// twin: `diagnostic_commands.local`; its `workspace_action` allows each field.
    static let flagFields: [(flag: String, key: String)] = [
        ("--experiment", "experiment"), ("--destination", "destination"), ("--archive", "archivePath"),
        ("--sha256", "archiveSHA256"), ("--plan-sha256", "planSHA256"), ("--custom-code-sha256", "customCodeSHA256"),
    ]

    /// `science lens-copy`: the lens, and the workspace that holds it. The
    /// folder is made absolute here, because the Python client runs in a
    /// scratch directory of its own.
    static func lensCopyPayload(_ arguments: DiagnosticArguments, root: URL, directory: URL) -> [String: JSONValue] {
        let from = ScienceFiles.absolute(arguments.flags["--from"] ?? "", directory: directory)
        var payload: [String: JSONValue] = [
            "workspaceRoot": .string(root.path), "lensID": .string(arguments.positional ?? ""),
            "fromWorkspace": .string(from),
        ]
        if let digest = arguments.flags["--plan-sha256"] { payload["planSHA256"] = .string(digest) }
        return payload
    }

    /// `science lens-copy` says what is missing in its own words, before the
    /// family's one sentence for every malformed request. Python twin:
    /// `diagnostic_commands._lens_copy_arguments`.
    static func checkLensCopyArguments(_ args: [String]) throws {
        let usage = "steerlab-cli science lens-copy <lensID> --from <workspace directory>"
        var positionals = 0
        var from: String?
        var index = 1
        while index < args.count {
            let word = args[index]
            if word == "--from" || word == "--plan-sha256" {
                let value = args.indices.contains(index + 1) && !args[index + 1].hasPrefix("--")
                    ? args[index + 1] : nil
                if word == "--from" { from = value }
                index += value == nil ? 1 : 2
            } else {
                if !word.hasPrefix("--") { positionals += 1 }
                index += 1
            }
        }
        guard positionals == 1 else { throw ExperimentError.malformed(LensLibrary.copyNeedsLens, repair: usage) }
        guard from?.isEmpty == false else { throw ExperimentError.malformed(LensLibrary.copyNeedsFrom, repair: usage) }
    }

    /// The request the Python action receives for one `science` verb: its
    /// positional under the action's own field name, the value flags of
    /// `flagFields`, and `lensReference` only when `--lens-reference` was
    /// typed.
    ///
    /// This is the one place a path typed on the command line is resolved.
    /// `directory` is the caller's current directory. A file this command
    /// line reads itself (settings, a corpus specification, answers) is read
    /// from there. A file the Python client opens (the request file, an
    /// evidence archive, the archive to write) is handed to it absolute,
    /// because that client runs in a scratch directory of its own. Every
    /// other path a verb takes is read from the workspace by its owner and
    /// is carried as typed.
    static func payload(_ arguments: DiagnosticArguments, root: URL, directory: URL) throws -> [String: JSONValue] {
        var payload: [String: JSONValue] = ["workspaceRoot": .string(root.path)]
        if let value = arguments.positional {
            let key = ["policy-inspect", "evidence-analyze"].contains(arguments.verb) ? "path" : arguments.verb.hasPrefix("policy-") ? "settingsText" : arguments.verb.hasPrefix("measurements-") ? "experiment" : arguments.verb == "corpus-preview" ? "specText" : arguments.verb == "corpus-publish" ? "previewID" : arguments.verb.hasPrefix("artifact-") ? "descriptionFile" : (arguments.verb.hasPrefix("sae-") || arguments.verb == "probe-inspect") ? "path" : ["interview", "draft", "publish"].contains(arguments.verb) ? "operation" : (["input-plan", "package"].contains(arguments.verb) ? "requestFile" : (arguments.verb == "import" ? "archivePath" : "receiptSHA256"))
            switch key {
            case "settingsText":
                payload[key] = .string(try ScienceFiles.readText(value, role: ScienceFiles.settings, directory: directory))
            case "specText":
                payload[key] = .string(try ScienceFiles.readText(value, role: ScienceFiles.corpusSpec, directory: directory))
            case "requestFile":
                payload[key] = .string(try ScienceFiles.locate(value, role: ScienceFiles.request, directory: directory))
            case "archivePath":
                payload[key] = .string(try ScienceFiles.locate(value, role: ScienceFiles.archive, directory: directory))
            default:
                payload[key] = .string(value)
            }
        }
        if let path = arguments.flags["--settings"] {
            payload["settingsText"] = .string(try ScienceFiles.readText(path, role: ScienceFiles.settings, directory: directory))
        }
        if let path = arguments.flags["--answers"] {
            payload["answersText"] = .string(try ScienceFiles.readText(path, role: ScienceFiles.answers, directory: directory))
        }
        for (flag, key) in flagFields {
            guard let value = arguments.flags[flag] else { continue }
            // The archive `science package` writes: a path, and the only one
            // among these flags. An empty value stays empty, so that the
            // Python client names the flag that was given nothing.
            let resolves = flag == "--archive" && !value.isEmpty
            payload[key] = .string(resolves ? ScienceFiles.absolute(value, directory: directory) : value)
        }
        // A request that refers to its lens. Absent, the field is not sent:
        // carry mode is asked for exactly as before the flag existed.
        if arguments.flags["--lens-reference"] != nil { payload["lensReference"] = .bool(true) }
        return payload
    }

    /// Where the caller is: every path typed on this command line that is
    /// not read from the workspace is read from here.
    static func callerDirectory() -> URL {
        URL(filePath: FileManager.default.currentDirectoryPath)
    }

    /// The request `run` hands to the Python client for one invocation,
    /// built from the process's own current directory. `run` makes no
    /// request any other way, so this is where the command of public issue
    /// #21 is held: the directory the command was typed in reaches `payload`.
    static func request(for arguments: DiagnosticArguments, root: URL) throws -> [String: JSONValue] {
        let directory = callerDirectory()
        return arguments.verb == "lens-copy"
            ? lensCopyPayload(arguments, root: root, directory: directory)
            : try payload(arguments, root: root, directory: directory)
    }

    /// The sentence a natural language autoencoder's import answers with, or
    /// nil for any other instrument. The import owner writes it (what was
    /// imported, the file a request names, and that the tensor files are not
    /// in the workspace), so both command lines say the same thing.
    static func instrumentImportMessage(for result: [String: JSONValue]) -> String? {
        guard result["kind"] == .string("nla"), case .string(let said)? = result["message"] else { return nil }
        return said
    }

    static func run(_ invocation: ExperimentCLIInvocation, sink: ExperimentCLISink) async throws -> ExperimentCLIResult {
        if invocation.verb == "lens-copy" { try checkLensCopyArguments(invocation.args) }
        let arguments = try DiagnosticArguments(invocation.args, namespace: "science", takesValue: !["custody", "probe-list", "policy-list"].contains(invocation.verb ?? ""))
        // `science report` owns its `--out` (the page) and its own result sentence.
        if arguments.verb == ScienceReport.action { return try await ScienceReport.run(arguments, root: ExperimentStore.workspaceRoot, sink: sink) }
        if arguments.verb == "lens-copy" {
            let result = try await DiagnosticWorkspace.perform(
                "lens-copy", payload: try request(for: arguments, root: ExperimentStore.workspaceRoot))
            sink.out(String(decoding: try JSONEncoder().encode(result), as: UTF8.self))
            var changed = false
            if case .object(let object) = result, case .bool(let value) = object["changed"] { changed = value }
            return .init(
                message: LensLibrary.copyMessage(for: result) ?? "Diagnostic workspace operation completed.",
                changed: changed, payload: ["response": result])
        }
        let result = try await DiagnosticWorkspace.perform(
            arguments.verb, payload: try request(for: arguments, root: ExperimentStore.workspaceRoot))
        sink.out(String(decoding: try JSONEncoder().encode(result), as: UTF8.self))
        var changed = ["package", "import"].contains(arguments.verb)
        var message = "Diagnostic workspace operation completed."
        if case .object(let object) = result {
            if case .bool(let value) = object["changed"] { changed = value }
            // A lens the workspace already held: say so, and say when its
            // converted file was put back.
            if arguments.verb == "artifact-import", let found = LensLibrary.importMessage(for: object) {
                message = found
            }
            if arguments.verb == "artifact-import", let said = instrumentImportMessage(for: object) {
                message = said
            }
        }
        return .init(message: message, changed: changed, payload: ["response": result])
    }
}
