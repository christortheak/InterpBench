import Foundation
import Testing

@testable import ExperimentKit

/// A file a `science` verb is given by its path, a command line that is
/// incomplete, and the repair each refusal carries (public issue #21).
///
/// The Python client that does this command line's work runs in a scratch
/// directory of its own, so a relative path handed to it as typed could never
/// be found: `science input-plan requests/<name>/request.json`, run from the
/// workspace root where the file was, answered "No such file or directory".
/// Every such path is now made absolute first, in one place
/// (`DiagnosticWorkspaceCLI.payload`). A file that is not there is said in
/// words, with the path as typed and the path that was looked for, and the
/// repair of every refusal is about the verb that was asked.
///
/// What both clients say is held to one file,
/// `prompts/fixtures/science-files/refusals.json`. Python twin:
/// `Server/tests/test_science_files.py`.
@Suite(.serialized) struct ScienceFilesTests {

    private static var repository: URL {
        URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private static func fixture() throws -> [String: JSONValue] {
        let url = repository.appending(path: "prompts/fixtures/science-files/refusals.json")
        return try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
    }

    private static func object(_ value: JSONValue?) throws -> [String: JSONValue] {
        guard case .object(let object)? = value else { throw ExperimentError(reason: "the fixture has no such object") }
        return object
    }

    private static func array(_ value: JSONValue?) throws -> [JSONValue] {
        guard case .array(let array)? = value else { throw ExperimentError(reason: "the fixture has no such list") }
        return array
    }

    private static func text(_ value: JSONValue?, _ key: String) throws -> String {
        guard case .string(let text)? = try object(value)[key] else {
            throw ExperimentError(reason: "the fixture has no text for \(key)")
        }
        return text
    }

    private static func texts(_ value: JSONValue?) throws -> [String] {
        try array(value).map { item -> String in
            guard case .string(let text) = item else { throw ExperimentError(reason: "the fixture's list is not text") }
            return text
        }
    }

    private static let roles: [String: ScienceFiles.Role] = [
        "request": ScienceFiles.request, "archive": ScienceFiles.archive, "settings": ScienceFiles.settings,
        "corpusSpec": ScienceFiles.corpusSpec, "answers": ScienceFiles.answers,
    ]

    private static let custody =
        "Review the diagnostic archive, originating job and exact local workspace; retain remote originals until custody verifies."

    /// A scratch directory that is the caller's, removed afterwards.
    private static func scratch() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
            .resolvingSymlinksInPath()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private static func arguments(_ words: [String]) throws -> DiagnosticArguments {
        try DiagnosticArguments(words, namespace: "science", takesValue: true)
    }

    // MARK: - The twin fixture

    @Test func theSentencesAreThePythonClientsWordForWord() throws {
        let fixture = try Self.fixture()
        #expect(ScienceFiles.notFoundCode == (try Self.text(fixture["codes"], "notFound")))
        #expect(ScienceFiles.unreadableCode == (try Self.text(fixture["codes"], "unreadable")))
        #expect(ScienceFiles.codes == [ScienceFiles.notFoundCode, ScienceFiles.unreadableCode])
        // A file that is not there is `notFound`, 66: the state a missing
        // file has everywhere else on this command line.
        let state = try #require(SteerLabCLIState(rawValue: try Self.text(.object(fixture), "state")))
        #expect(state == .notFound && fixture["exit"] == .number(66))
        let refusal = ScienceFiles.refusal(ScienceFiles.notFoundCode, "a reason", ScienceFiles.request)
        #expect(refusal.state == state)
        #expect(fixture["pathRule"] == .string(ScienceFiles.pathRule))
        #expect(fixture["unknownCause"] == .string(ScienceFiles.unknownCause))
        #expect(ScienceFiles.cause(of: ExperimentError(reason: "no words from the system")) == ScienceFiles.unknownCause)
        let roles = try Self.object(fixture["roles"])
        #expect(Set(roles.keys) == Set(Self.roles.keys))
        for (name, role) in Self.roles {
            #expect(role.noun == (try Self.text(roles[name], "noun")), "\(name)")
            #expect(role.repair == (try Self.text(roles[name], "repairAction")), "\(name)")
            #expect(role.repair.hasSuffix(ScienceFiles.pathRule) && role.repair != Self.custody)
            // What a caller with no current directory is told. The Python
            // client says it; the two are the same words.
            #expect(role.fullPathRepair == (try Self.text(roles[name], "fullPathRepairAction")), "\(name)")
            #expect(!role.fullPathRepair.contains("current directory"))
        }
        for item in try Self.array(fixture["paths"]) {
            let fields = try Self.object(item)
            let home: String = if case .string(let text)? = fields["home"] { text } else { "/unused/house" }
            let made = ScienceFiles.absolute(
                try Self.text(item, "typed"), directory: URL(filePath: try Self.text(item, "directory")), home: home)
            let note = try Self.text(item, "note")
            #expect(made == (try Self.text(item, "absolute")), "\(note)")
        }
        // The one sentence only this Mac says: a caller with no current
        // directory sent a relative path.
        let relative = fixture["relativePath"]
        #expect(ScienceFiles.helperPathFields == (try Self.texts(try Self.object(relative)["fields"])))
        #expect(ScienceFiles.relativePathReason(
            field: try Self.text(relative, "field"), value: try Self.text(relative, "value"))
            == (try Self.text(relative, "reason")))
        #expect(ScienceFiles.relativePathRepair(field: try Self.text(relative, "field"))
            == (try Self.text(relative, "repairAction")))
        var kinds: Set<String> = []
        for item in try Self.array(fixture["sentences"]) {
            let kind = try Self.text(item, "kind")
            kinds.insert(kind)
            let role = try #require(Self.roles[try Self.text(item, "role")])
            let typed = try Self.text(item, "typed")
            let absolute = try Self.text(item, "absolute")
            let reason: String
            switch kind {
            case "notFound": reason = ScienceFiles.notFoundReason(role.noun, typed: typed, absolute: absolute)
            case "empty": reason = ScienceFiles.emptyReason(role.noun)
            case "folder": reason = ScienceFiles.folderReason(role.noun, typed: typed, absolute: absolute)
            case "notRegular": reason = ScienceFiles.notRegularReason(role.noun, typed: typed, absolute: absolute)
            case "unreadable":
                reason = ScienceFiles.unreadableReason(
                    role.noun, typed: typed, absolute: absolute, cause: try Self.text(item, "cause"))
            case "notText": reason = ScienceFiles.notTextReason(role.noun, typed: typed, absolute: absolute)
            default: reason = ""
            }
            #expect(reason == (try Self.text(item, "reason")), "\(kind)")
        }
        #expect(kinds == ["notFound", "empty", "folder", "notRegular", "unreadable", "notText"])

        var sources: [String: String] = [:]
        for (verb, source) in try Self.object(fixture["planSources"]) {
            if case .string(let text) = source { sources[verb] = text }
        }
        #expect(ScienceFiles.planSources == sources)
        for item in try Self.array(fixture["usage"]) {
            let fields = try Self.object(item)
            let command = try Self.text(item, "command")
            let missing = try Self.texts(fields["missing"])
            let verb: String? = if case .string(let text)? = fields["verb"] { text } else { nil }
            guard case .number(let given)? = fields["given"] else { Issue.record("no count"); continue }
            let note = try Self.text(item, "note")
            let repeated = try fields["repeated"].map { try Self.texts($0) } ?? []
            let reason = ScienceFiles.usageReason(
                command: command, positional: try Self.text(item, "positional"), given: Int(given),
                missing: missing, repeated: repeated)
            #expect(reason == (try Self.text(item, "reason")), "\(note)")
            let repair = ScienceFiles.usageRepair(
                command: command, verb: verb, planMissing: missing.contains(ScienceFiles.planFlag))
            #expect(repair == (try Self.text(item, "repairAction")), "\(note)")
        }
        for item in try Self.array(fixture["pathNotes"]) {
            let named = try Self.texts(try Self.object(item)["arguments"])
            let note = named.count == 1 ? ScienceFiles.pathNote(named[0]) : ScienceFiles.pathNote(named[0], named[1])
            #expect(note == (try Self.text(item, "note")))
        }
    }

    /// The help of each verb that reads a path from the current directory
    /// says so, and no other science verb claims it: every other path a
    /// verb takes is read from the workspace.
    @Test func theHelpSaysWhichPathsAreReadFromTheCurrentDirectory() throws {
        let noted = try Self.object(try Self.fixture()["pathNoteVerbs"])
        for spec in ExperimentCLIParser.specs where spec.namespace == "science" {
            let claims = spec.purpose.contains("relative to the current directory")
            #expect(claims == (noted[spec.verb] != nil), "\(spec.verb)")
            guard let arguments = noted[spec.verb] else { continue }
            let named = try Self.texts(arguments)
            let note = named.count == 1 ? ScienceFiles.pathNote(named[0]) : ScienceFiles.pathNote(named[0], named[1])
            #expect(spec.purpose.contains(note), "\(spec.verb)")
        }
        #expect(noted.count == 13)
    }

    /// Every verb that must be given a plan hash has a review named for it,
    /// and that review is a science verb that needs none itself.
    @Test func everyReviewNamedForAPlanHashIsAVerbThatGivesOne() throws {
        let specs = ExperimentCLIParser.specs.filter { $0.namespace == "science" }
        let needing = Set(specs.filter { $0.requiredFlags.contains(ScienceFiles.planFlag) }.map(\.verb))
        #expect(needing == Set(ScienceFiles.planSources.keys))
        for (verb, source) in ScienceFiles.planSources {
            let words = source.split(separator: " ").map(String.init)
            let review = try #require(specs.first { $0.verb == words[1] }, "\(verb)")
            #expect(words[0] == "science" && !review.requiredFlags.contains(ScienceFiles.planFlag), "\(verb)")
        }
    }

    // MARK: - Paths: read from the caller's current directory

    /// The defect of public issue #21: the path was handed on as typed.
    @Test func aPathTypedOnTheCommandLineIsMadeAbsoluteBeforeThePythonClientSeesIt() throws {
        let here = try Self.scratch()
        defer { try? FileManager.default.removeItem(at: here) }
        let root = URL(filePath: "/workspace")
        try FileManager.default.createDirectory(
            at: here.appending(path: "requests/pilot"), withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: here.appending(path: "requests/pilot/request.json"))
        try Data("archive".utf8).write(to: here.appending(component: "evidence.tar.gz"))
        let request = here.appending(path: "requests/pilot/request.json").path

        let planned = try DiagnosticWorkspaceCLI.payload(
            Self.arguments(["input-plan", "requests/pilot/request.json"]), root: root, directory: here)
        #expect(planned == ["workspaceRoot": .string("/workspace"), "requestFile": .string(request)])
        // From inside the folder, and by a path that climbs out and back.
        // The two dots are handed on as typed, for the system to resolve.
        let nested = try DiagnosticWorkspaceCLI.payload(
            Self.arguments(["input-plan", "../pilot/./request.json"]), root: root,
            directory: here.appending(path: "requests/pilot"))
        #expect(nested["requestFile"]
            == .string(here.appending(path: "requests/pilot").path + "/../pilot/request.json"))
        // An absolute path is unchanged.
        let absolute = try DiagnosticWorkspaceCLI.payload(
            Self.arguments(["input-plan", request]), root: root, directory: URL(filePath: "/somewhere/else"))
        #expect(absolute["requestFile"] == .string(request))

        // The archive `science package` writes goes where the caller is,
        // not into the Python client's scratch directory.
        let packaged = try DiagnosticWorkspaceCLI.payload(
            Self.arguments(["package", "requests/pilot/request.json", "--archive", "out/request.tar.gz",
                            "--plan-sha256", "abc"]), root: root, directory: here)
        #expect(packaged["requestFile"] == .string(request))
        #expect(packaged["archivePath"] == .string(here.appending(path: "out/request.tar.gz").path))
        #expect(packaged["planSHA256"] == .string("abc"))
        // An empty value stays empty, for the Python client to name.
        let unnamed = try DiagnosticWorkspaceCLI.payload(
            Self.arguments(["package", request, "--archive", "", "--plan-sha256", ""]), root: root, directory: here)
        #expect(unnamed["archivePath"] == .string("") && unnamed["planSHA256"] == .string(""))

        let imported = try DiagnosticWorkspaceCLI.payload(
            Self.arguments(["import", "evidence.tar.gz", "--sha256", "abc"]), root: root, directory: here)
        #expect(imported["archivePath"] == .string(here.appending(component: "evidence.tar.gz").path))
        #expect(imported["archiveSHA256"] == .string("abc"))
    }

    /// The files this command line reads itself are read from the same place.
    @Test func theFilesThisCommandLineReadsAreReadFromTheCurrentDirectory() throws {
        let here = try Self.scratch()
        defer { try? FileManager.default.removeItem(at: here) }
        let root = URL(filePath: "/workspace")
        try FileManager.default.createDirectory(at: here.appending(component: "inputs"), withIntermediateDirectories: true)
        let text = #"{"given": "é"}"#
        try Data(text.utf8).write(to: here.appending(path: "inputs/given.json"))
        let cases: [(words: [String], field: String)] = [
            (["policy-review", "inputs/given.json"], "settingsText"),
            (["policy-publish", "inputs/given.json", "--plan-sha256", "abc"], "settingsText"),
            (["policy-attach-review", "inputs/given.json"], "settingsText"),
            (["policy-attach", "inputs/given.json", "--plan-sha256", "abc"], "settingsText"),
            (["measurements-review", "a-study", "--settings", "inputs/given.json"], "settingsText"),
            (["measurements-save", "a-study", "--settings", "inputs/given.json", "--plan-sha256", "abc"], "settingsText"),
            (["corpus-preview", "inputs/given.json"], "specText"),
            (["draft", "jlens-fit", "--answers", "inputs/given.json"], "answersText"),
            (["publish", "jlens-fit", "--answers", "inputs/given.json", "--destination", "requests/new",
              "--plan-sha256", "abc"], "answersText"),
        ]
        for (words, field) in cases {
            let payload = try DiagnosticWorkspaceCLI.payload(Self.arguments(words), root: root, directory: here)
            #expect(payload[field] == .string(text), "\(words[0])")
            // Elsewhere the same words name nothing, and say where they looked.
            let elsewhere = URL(filePath: "/nowhere/at/all")
            do {
                _ = try DiagnosticWorkspaceCLI.payload(Self.arguments(words), root: root, directory: elsewhere)
                Issue.record("\(words[0]) read a file that is not there")
            } catch let refusal as DiagnosticWorkspace.Refusal {
                #expect(refusal.code == "inputFileNotFound" && refusal.state == .notFound, "\(words[0])")
                #expect(refusal.reason.hasSuffix(
                    " was found at inputs/given.json (looked for at /nowhere/at/all/inputs/given.json)."))
            }
        }
        // A path the workspace owns is carried as typed: its owner reads it
        // from the workspace folder, wherever the caller is.
        for words in [["policy-inspect", "runs/policy/policy.json"], ["evidence-analyze", "runs/a-run"],
                      ["probe-inspect", "runs/a-run/a.probe.json"], ["sae-check", "prompts/roster.json"],
                      ["artifact-plan", "imports/description.json"]] {
            let payload = try DiagnosticWorkspaceCLI.payload(Self.arguments(words), root: root, directory: here)
            #expect(payload.values.contains(.string(words[1])), "\(words[0])")
        }
        let published = try DiagnosticWorkspaceCLI.payload(
            Self.arguments(["corpus-publish", "abc", "--destination", "prompts/fitting/new", "--plan-sha256", "abc"]),
            root: root, directory: here)
        #expect(published["destination"] == .string("prompts/fitting/new"))
    }

    // MARK: - A file that is not there, or cannot be read

    @Test func aFileThatIsNotThereIsRefusedInWords() throws {
        let here = try Self.scratch()
        defer { try? FileManager.default.removeItem(at: here) }
        let root = URL(filePath: "/workspace")
        try FileManager.default.createDirectory(at: here.appending(component: "requests"), withIntermediateDirectories: true)

        func refused(_ words: [String]) throws -> DiagnosticWorkspace.Refusal {
            do {
                _ = try DiagnosticWorkspaceCLI.payload(Self.arguments(words), root: root, directory: here)
            } catch let refusal as DiagnosticWorkspace.Refusal {
                #expect(refusal.state == .notFound && !refusal.reason.contains("Errno"))
                return refusal
            }
            throw ExperimentError(reason: "\(words) was not refused")
        }

        let missing = try refused(["input-plan", "requests/pilot/request.json"])
        #expect(missing.code == "inputFileNotFound")
        #expect(missing.reason == "No request file was found at requests/pilot/request.json (looked for at "
            + here.appending(path: "requests/pilot/request.json").path + ").")
        #expect(missing.repairAction == ScienceFiles.request.repair)
        // An absolute path is named once.
        let absolute = try refused(["input-plan", "/nowhere/request.json"])
        #expect(absolute.reason == "No request file was found at /nowhere/request.json.")
        let folder = try refused(["package", "requests", "--archive", "out.tar.gz", "--plan-sha256", "abc"])
        #expect(folder.code == "inputFileUnreadable")
        #expect(folder.reason == "The request file must be a file, and requests (looked for at "
            + here.appending(component: "requests").path + ") is a folder.")
        let archive = try refused(["import", "evidence.tar.gz", "--sha256", "abc"])
        #expect(archive.code == "inputFileNotFound" && archive.repairAction == ScienceFiles.archive.repair)
        #expect(archive.reason.hasPrefix("No evidence archive was found at evidence.tar.gz (looked for at "))
        let answers = try refused(["draft", "jlens-fit", "--answers", "answers.json"])
        #expect(answers.code == "inputFileNotFound" && answers.repairAction == ScienceFiles.answers.repair)
        // An empty path is said as the Python client says it.
        let unnamed = try refused(["input-plan", ""])
        #expect(unnamed.code == "inputFileNotFound")
        #expect(unnamed.reason == "No request file was named: the path given is empty.")
        let unnamedArchive = try refused(["import", "", "--sha256", "abc"])
        #expect(unnamedArchive.reason == "No evidence archive was named: the path given is empty.")

        try Data([0xFF, 0xFE, 0x00, 0x41]).write(to: here.appending(component: "binary.json"))
        let binary = try refused(["policy-review", "binary.json"])
        #expect(binary.code == "inputFileUnreadable")
        #expect(binary.reason == "The settings file at binary.json (looked for at "
            + here.appending(component: "binary.json").path + ") is not UTF-8 text.")

        let locked = here.appending(component: "locked.json")
        try Data("{}".utf8).write(to: locked)
        try FileManager.default.setAttributes([.posixPermissions: 0], ofItemAtPath: locked.path)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: locked.path) }
        if !FileManager.default.isReadableFile(atPath: locked.path) {   // an administrator can read anything
            let unreadable = try refused(["corpus-preview", "locked.json"])
            #expect(unreadable.code == "inputFileUnreadable")
            #expect(unreadable.reason == "The corpus specification at locked.json (looked for at " + locked.path
                + ") could not be read: Permission denied.")
        }
    }

    /// `notFound`, 66 in JSON mode, with its own code; human mode keeps exit 1.
    @Test func theCommandLineAnswersAMissingFileWith66AndItsOwnCode() {
        let refusal = ScienceFiles.refusal(
            ScienceFiles.notFoundCode, "No request file was found at /nowhere/request.json.", ScienceFiles.request)
        let outcome = ExperimentCLIRunner(sink: .discarding).outcome(
            for: refusal, namespace: "science", verb: "science input-plan")
        #expect(outcome.envelope.state == .notFound)
        #expect(outcome.exitCode(json: true) == 66)
        #expect(outcome.exitCode(json: false) == 1)
        #expect(outcome.envelope.error?.code == "inputFileNotFound")
        #expect(outcome.envelope.error?.reason == "No request file was found at /nowhere/request.json.")
        #expect(outcome.envelope.error?.repairAction == ScienceFiles.request.repair)
    }

    /// This Mac's local web service answers it as not found, as it answers
    /// a missing study or input file; a refusal stays a 409, and a request
    /// in the wrong shape a 400.
    @Test func theLocalWebServiceAnswersAMissingFileAsNotFound() throws {
        let missing = StudyAuthoringHTTP.failure(ScienceFiles.refusal(
            ScienceFiles.notFoundCode, "No request file was found at /nowhere/request.json.", ScienceFiles.request))
        #expect(missing.status == "404 Not Found")
        let body = try JSONDecoder().decode([String: JSONValue].self, from: missing.body)
        #expect(body["code"] == .string("inputFileNotFound"))
        #expect(body["error"] == .string("No request file was found at /nowhere/request.json."))
        #expect(body["repairAction"] == .string(ScienceFiles.request.repair))
        let refused = StudyAuthoringHTTP.failure(DiagnosticWorkspace.Refusal(
            code: "reportRefused", reason: "This folder holds no report.", repairAction: "Give a run folder."))
        #expect(refused.status == "409 Conflict")
        var relative: (any Error)?
        do { try ScienceFiles.requireFullPaths(["archivePath": .string("out/request.tar.gz")]) } catch { relative = error }
        let malformed = StudyAuthoringHTTP.failure(try #require(relative))
        #expect(malformed.status == "400 Bad Request")
        #expect(try JSONDecoder().decode([String: JSONValue].self, from: malformed.body)["code"] == .string("usage"))
    }

    /// When the Python client finds the file missing (the app, or the local
    /// web service, named it), its answer keeps the same code here.
    @Test func aMissingFileThePythonClientFindsKeepsItsCode() throws {
        for code in [ScienceFiles.notFoundCode, ScienceFiles.unreadableCode] {
            let error = DiagnosticWorkspace.failure(from: [
                "ok": .bool(false), "state": .string("notFound"), "code": .string(code),
                "reason": .string("No request file was found at /nowhere/request.json."),
                "repairAction": .string(ScienceFiles.request.fullPathRepair),
            ])
            let refusal = try #require(error as? DiagnosticWorkspace.Refusal)
            #expect(refusal.code == code && refusal.state == .notFound)
            #expect(refusal.repairAction == ScienceFiles.request.fullPathRepair)
        }
        // `notFound` is for the two file codes only: any other code under it
        // is the malformed invocation an unknown state has always been.
        let other = DiagnosticWorkspace.failure(from: [
            "ok": .bool(false), "state": .string("notFound"), "code": .string("somethingElse"),
            "reason": .string("A reason."), "repairAction": .string("A repair."),
        ])
        #expect((other as? ExperimentError)?.malformedInvocation != nil)
        // Every other request in the wrong shape is the malformed invocation it was.
        let usage = DiagnosticWorkspace.failure(from: [
            "ok": .bool(false), "state": .string("blocked"), "code": .string("usage"),
            "reason": .string("science package needs a nonempty planSHA256 (--plan-sha256)."),
            "repairAction": .string("Run `science input-plan <request.json>`."),
        ])
        #expect((usage as? ExperimentError)?.malformedInvocation != nil)
        // And a refusal is still `refused`.
        let refused = DiagnosticWorkspace.failure(from: [
            "ok": .bool(false), "state": .string("refused"), "code": .string("reportRefused"),
            "reason": .string("This folder holds no report."), "repairAction": .string("Give a run folder."),
        ])
        #expect((refused as? DiagnosticWorkspace.Refusal)?.state == .refused)
    }

    // MARK: - A command line that is incomplete

    @Test func anIncompleteCommandLineNamesWhatItLacks() throws {
        func malformed(_ words: [String], namespace: String = "science", takesValue: Bool = true) throws -> ExperimentError {
            do {
                _ = try DiagnosticArguments(words, namespace: namespace, takesValue: takesValue)
            } catch let error as ExperimentError {
                #expect(error.malformedInvocation != nil, "\(words)")
                return error
            }
            throw ExperimentError(reason: "\(words) was accepted")
        }
        let package = try malformed(["package", "request.json"])
        #expect(package.reason == "science package needs --archive and --plan-sha256.")
        #expect(package.malformedInvocation?.repairAction
            == "Run `science input-plan <request.json>`, review what it shows, and pass its planSHA256 as "
            + "--plan-sha256. `science package --help` shows everything the command takes.")
        let plan = try malformed(["input-plan"])
        #expect(plan.reason == "science input-plan takes one <request.json>, and none was given.")
        #expect(plan.malformedInvocation?.repairAction == "`science input-plan --help` shows everything the command takes.")
        let custody = try malformed(["custody", "extra"], takesValue: false)
        #expect(custody.reason == "science custody takes no positional argument, and 1 was given.")
        // A custody verb's usage error names the flag, not the archive.
        let imported = try malformed(["import", "evidence.tar.gz"])
        #expect(imported.reason == "science import needs --sha256.")
        #expect(imported.malformedInvocation?.repairAction == "`science import --help` shows everything the command takes.")
        // A flag given twice is a malformed command line too (it was an
        // untyped failure, 70), in the Python client's words.
        let twice = try malformed(
            ["package", "request.json", "--archive", "a.tar.gz", "--archive", "b.tar.gz", "--plan-sha256", "abc"])
        #expect(twice.reason == "--archive was given more than once.")
        #expect(twice.malformedInvocation?.repairAction == "`science package --help` shows everything the command takes.")
        // Several faults are said at once, as the Python client says them:
        // the reading no longer stops at the first flag given twice.
        let several = try malformed(["package", "--plan-sha256", "a", "--plan-sha256", "b"])
        #expect(several.reason == "science package takes one <request.json>, and none was given. "
            + "science package needs --archive. --plan-sha256 was given more than once.")
        #expect(several.malformedInvocation?.repairAction == "`science package --help` shows everything the command takes.")
        // A flag given twice keeps its value out of the positionals.
        let counted = try malformed(
            ["package", "request.json", "--archive", "a.tar.gz", "--archive", "b.tar.gz", "--lens-reference",
             "--lens-reference"])
        #expect(counted.reason == "science package needs --plan-sha256. --archive was given more than once. "
            + "--lens-reference was given more than once.")
        // The same words serve the `remote` verbs this parser also reads.
        let cleanup = try malformed(
            ["cleanup-apply", "example-job", "--receipt-sha256", "a", "--plan-sha256", "b"], namespace: "remote")
        #expect(cleanup.reason == "remote cleanup-apply needs --confirm-removal.")
        #expect(cleanup.malformedInvocation?.repairAction == "`remote cleanup-apply --help` shows everything the command takes.")
    }

    // MARK: - Two dots, a pipe, a byte-order mark, and a caller with no directory

    /// `link/../file` is the file beside the folder the link points at.
    /// Folding the two dots as text names another file, in the caller's own
    /// directory.
    @Test func aPathThroughASymbolicLinkNamesTheFileTheSystemResolves() throws {
        let here = try Self.scratch()
        let elsewhere = try Self.scratch()
        defer {
            try? FileManager.default.removeItem(at: here)
            try? FileManager.default.removeItem(at: elsewhere)
        }
        let root = URL(filePath: "/workspace")
        try FileManager.default.createDirectory(at: elsewhere.appending(component: "inside"), withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: elsewhere.appending(component: "beside.json"))
        try FileManager.default.createSymbolicLink(
            at: here.appending(component: "link"), withDestinationURL: elsewhere.appending(component: "inside"))
        #expect(!FileManager.default.fileExists(atPath: here.appending(component: "beside.json").path))

        let planned = try DiagnosticWorkspaceCLI.payload(
            Self.arguments(["input-plan", "link/../beside.json"]), root: root, directory: here)
        let handed = try #require({ () -> String? in
            if case .string(let path)? = planned["requestFile"] { return path } else { return nil }
        }())
        #expect(handed == here.path + "/link/../beside.json")
        // What was handed on is the file the system shows.
        #expect(try Data(contentsOf: URL(filePath: handed)) == Data("{}".utf8))
        // An absolute path with the same two dots in it is used as typed.
        let absolute = try DiagnosticWorkspaceCLI.payload(
            Self.arguments(["input-plan", handed]), root: root, directory: URL(filePath: "/somewhere/else"))
        #expect(absolute["requestFile"] == .string(handed))
        // And the archive to write is named where the system resolves it.
        let packaged = try DiagnosticWorkspaceCLI.payload(
            Self.arguments(["package", handed, "--archive", "link/../packed.tar.gz", "--plan-sha256", "abc"]),
            root: root, directory: here)
        #expect(packaged["archivePath"] == .string(here.path + "/link/../packed.tar.gz"))
        try Data("x".utf8).write(to: URL(filePath: here.path + "/link/../packed.tar.gz"))
        #expect(FileManager.default.fileExists(atPath: elsewhere.appending(component: "packed.tar.gz").path))
        #expect(!FileManager.default.fileExists(atPath: here.appending(component: "packed.tar.gz").path))
    }

    /// Opening a named pipe to read it waits for a writer, for ever. Nothing
    /// that is not a regular file is opened at all.
    @Test func aPipeIsRefusedWithoutBeingOpened() throws {
        let here = try Self.scratch()
        defer { try? FileManager.default.removeItem(at: here) }
        let pipe = here.appending(component: "evidence.tar.gz").path
        #expect(mkfifo(pipe, 0o600) == 0)
        // Let go of a reader that is waiting, so that it does not outlive the test.
        defer {
            let writer = open(pipe, O_WRONLY | O_NONBLOCK)
            if writer >= 0 { close(writer) }
        }
        let finished = DispatchSemaphore(value: 0)
        let answer = Answer()
        Thread.detachNewThread {
            do {
                _ = try ScienceFiles.locate("evidence.tar.gz", role: ScienceFiles.archive, directory: here)
            } catch { answer.set(error) }
            finished.signal()
        }
        try #require(
            finished.wait(timeout: .now() + 20) == .success, "locate opened the pipe and is waiting for a writer")
        let refusal = try #require(answer.error as? DiagnosticWorkspace.Refusal)
        #expect(refusal.code == "inputFileUnreadable" && refusal.state == .notFound)
        #expect(refusal.reason == "The evidence archive must be a file, and evidence.tar.gz (looked for at "
            + pipe + ") is a pipe, a socket, or a device.")
        #expect(refusal.repairAction == ScienceFiles.archive.repair)
    }

    /// What a thread found, for the one test that must not wait on it.
    private final class Answer: @unchecked Sendable {
        private let lock = NSLock()
        private var found: (any Error)?
        var error: (any Error)? { lock.withLock { found } }
        func set(_ error: any Error) { lock.withLock { found = error } }
    }

    /// A byte-order mark at the start is not part of the text, as it is not
    /// for the Python client (`utf-8-sig`).
    @Test func aByteOrderMarkIsNotPartOfTheText() throws {
        let here = try Self.scratch()
        defer { try? FileManager.default.removeItem(at: here) }
        try (Data([0xEF, 0xBB, 0xBF]) + Data(#"{"marked": true}"#.utf8)).write(to: here.appending(component: "marked.json"))
        let text = try ScienceFiles.readText("marked.json", role: ScienceFiles.corpusSpec, directory: here)
        #expect(text == #"{"marked": true}"# && text.unicodeScalars.first != "\u{FEFF}")
        let payload = try DiagnosticWorkspaceCLI.payload(
            Self.arguments(["corpus-preview", "marked.json"]), root: URL(filePath: "/workspace"), directory: here)
        #expect(payload["specText"] == .string(#"{"marked": true}"#))
    }

    /// `~` follows `HOME` when it is set, as it does for the Python client.
    @Test func aTildeFollowsHome() {
        let here = URL(filePath: "/work/study")
        #expect(ScienceFiles.absolute("~/request.json", directory: here, home: "/elsewhere/house/")
            == "/elsewhere/house/request.json")
        #expect(ScienceFiles.absolute("~", directory: here, home: "/") == "/")
        #expect(ScienceFiles.absolute("~/x", directory: here, home: "") == "/x")
        // With no `HOME`, and for `~name`, the account's own answer.
        #expect(ScienceFiles.absolute("~/request.json", directory: here, home: nil)
            == NSString(string: "~/request.json").expandingTildeInPath)
        #expect(ScienceFiles.absolute("~no-such-account-here/x", directory: here, home: "/elsewhere/house")
            == "/work/study/~no-such-account-here/x")
        // And the process's own `HOME` is what the default reads.
        if let home = ProcessInfo.processInfo.environment["HOME"], home.hasPrefix("/"), !home.hasSuffix("/") {
            #expect(ScienceFiles.absolute("~/request.json", directory: here) == home + "/request.json")
        }
    }

    /// A relative path from a caller that is not the command line can never
    /// be right: the Python client runs in a scratch folder this Mac removes.
    /// It is refused before that client runs, as a request in the wrong
    /// shape, naming the field. (The local web service's `package` used to
    /// write the archive into that folder and answer success.)
    @Test func aRelativePathFromACallerWithNoDirectoryIsRefusedBeforeTheClientRuns() async throws {
        for (action, field, value) in [
            ("package", "archivePath", "out/request.tar.gz"), ("input-plan", "requestFile", "requests/request.json"),
            ("import", "archivePath", "evidence.tar.gz"), ("lens-copy", "fromWorkspace", "../other"),
            ("input-plan", "requestFile", "~/request.json"),
        ] {
            // No interpreter and no payload are given: the refusal comes
            // before either is looked for.
            var error: ExperimentError?
            do {
                _ = try await DiagnosticWorkspace.perform(
                    action, payload: ["workspaceRoot": .string("/workspace"), field: .string(value)],
                    python: URL(filePath: "/no/such/python"), source: URL(filePath: "/no/such/payload"))
            } catch let refused as ExperimentError { error = refused }
            #expect(error?.reason == "\(field) is a relative path (\(value)), and only a command line has a "
                + "current directory to read one from.", "\(action)")
            #expect(error?.malformedInvocation?.repairAction == "Give \(field) as a full path, starting with /.")
        }
        // A full path, an empty value (which the Python client names), and
        // every other field pass.
        try ScienceFiles.requireFullPaths([
            "requestFile": .string("/work/request.json"), "archivePath": .string(""), "path": .string("runs/a-run"),
            "destination": .string("requests/new"),
        ])
        // The command line's own requests always pass.
        let here = try Self.scratch()
        defer { try? FileManager.default.removeItem(at: here) }
        try Data("{}".utf8).write(to: here.appending(component: "request.json"))
        try ScienceFiles.requireFullPaths(try DiagnosticWorkspaceCLI.payload(
            Self.arguments(["package", "request.json", "--archive", "out.tar.gz", "--plan-sha256", "abc"]),
            root: URL(filePath: "/workspace"), directory: here))
        try ScienceFiles.requireFullPaths(DiagnosticWorkspaceCLI.lensCopyPayload(
            Self.arguments(["lens-copy", "a-lens", "--from", "../other"]),
            root: URL(filePath: "/workspace"), directory: here))
        // Through the local web service: a bad request, and nothing ran.
        let response = await DiagnosticWorkspace.http(
            "package",
            body: try JSONEncoder().encode(JSONValue.object([
                "workspaceRoot": .string(here.path), "requestFile": .string(here.appending(component: "request.json").path),
                "archivePath": .string("out.tar.gz"), "planSHA256": .string("abc"),
            ])),
            root: here)
        #expect(response.status == "400 Bad Request")
        let body = try JSONDecoder().decode([String: JSONValue].self, from: response.body)
        #expect(body["code"] == .string("usage"))
        #expect(body["error"] == .string("archivePath is a relative path (out.tar.gz), and only a command line has a "
            + "current directory to read one from."))
    }

    /// The command of public issue #21, held where `run` builds its request:
    /// the directory the process is in is the directory `payload` is given.
    /// The process's current directory is changed for this one test and put
    /// back; the suite is serialized.
    @Test func theProcessCurrentDirectoryIsTheDirectoryARequestIsBuiltFrom() throws {
        let here = try Self.scratch()
        defer { try? FileManager.default.removeItem(at: here) }
        try FileManager.default.createDirectory(
            at: here.appending(path: "requests/pilot"), withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: here.appending(path: "requests/pilot/request.json"))
        let before = FileManager.default.currentDirectoryPath
        #expect(FileManager.default.changeCurrentDirectoryPath(here.path))
        defer { _ = FileManager.default.changeCurrentDirectoryPath(before) }

        #expect(DiagnosticWorkspaceCLI.callerDirectory().resolvingSymlinksInPath().path == here.path)
        let root = URL(filePath: "/workspace")
        let planned = try DiagnosticWorkspaceCLI.request(
            for: Self.arguments(["input-plan", "requests/pilot/request.json"]), root: root)
        #expect(planned["requestFile"] == .string(
            DiagnosticWorkspaceCLI.callerDirectory().path + "/requests/pilot/request.json"))
        let packaged = try DiagnosticWorkspaceCLI.request(
            for: Self.arguments(["package", "requests/pilot/request.json", "--archive", "out/request.tar.gz",
                                 "--plan-sha256", "abc"]), root: root)
        #expect(packaged["archivePath"] == .string(
            DiagnosticWorkspaceCLI.callerDirectory().path + "/out/request.tar.gz"))
        let copied = try DiagnosticWorkspaceCLI.request(
            for: Self.arguments(["lens-copy", "a-lens", "--from", "other"]), root: root)
        #expect(copied["fromWorkspace"] == .string(DiagnosticWorkspaceCLI.callerDirectory().path + "/other"))
        // And a file that is not there is looked for in that directory.
        do {
            _ = try DiagnosticWorkspaceCLI.request(for: Self.arguments(["input-plan", "none.json"]), root: root)
            Issue.record("a file that is not there was located")
        } catch let refusal as DiagnosticWorkspace.Refusal {
            #expect(refusal.reason == "No request file was found at none.json (looked for at "
                + DiagnosticWorkspaceCLI.callerDirectory().path + "/none.json).")
        }
    }

    // MARK: - Through the real Python client

    private static func python() throws -> URL {
        URL(filePath: try #require(
            ProcessInfo.processInfo.environment["STEERLAB_TEST_PYTHON"],
            "Set STEERLAB_TEST_PYTHON to run the real Python client."))
    }

    /// A workspace with one request the planner can read: a standalone
    /// battery over one small file.
    private static func workspace() throws -> (root: URL, request: URL) {
        let root = try scratch()
        try FileManager.default.createDirectory(
            at: root.appending(path: "prompts/batteries"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(
            at: root.appending(path: "requests/pilot"), withIntermediateDirectories: true)
        var rows: [[String: Any]] = [[
            "batteryFormat": 3, "scoring": "choiceProbability",
            "generativeProtocol": ["temperature": 0.7, "maxTokens": 512, "samplesPerItem": 3],
        ]]
        for index in 0..<12 {
            rows.append(["id": "g\(index)", "prompt": "Plain question \(index)?", "answer": "a",
                         "options": ["a", "b", "c", "d"]])
        }
        for index in 0..<4 {
            rows.append(["id": "h\(index)", "prompt": "Explain topic \(index) in a few paragraphs.",
                         "scoring": "generationHealth"])
        }
        var lines = Data()
        for row in rows {
            lines.append(try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]))
            lines.append(Data("\n".utf8))
        }
        try lines.write(to: root.appending(path: "prompts/batteries/example.jsonl"))
        let request: [String: Any] = [
            "operation": "battery",
            "parameters": ["batteryFile": "prompts/batteries/example.jsonl", "agents": ["baseline"],
                           "modelID": "example/model", "revision": String(repeating: "a", count: 40)],
        ]
        let file = root.appending(path: "requests/pilot/request.json")
        try JSONSerialization.data(withJSONObject: request).write(to: file)
        return (root, file)
    }

    /// The whole of issue #21's first half, through the real bridge: the
    /// command line's own arguments, a relative path, and the Python client
    /// in its scratch directory.
    @Test func aRelativeRequestFileIsPlannedAndPackagedThroughTheRealBridge() async throws {
        let python = try Self.python()
        let source = Self.repository.appending(path: "Server")
        let (root, _) = try Self.workspace()
        let elsewhere = try Self.scratch()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: elsewhere)
        }
        // Run from the workspace root, as the issue did.
        let planned = try await DiagnosticWorkspace.perform(
            "input-plan",
            payload: try DiagnosticWorkspaceCLI.payload(
                Self.arguments(["input-plan", "requests/pilot/request.json"]), root: root, directory: root),
            python: python, source: source)
        guard case .object(let plan) = planned, case .string(let digest)? = plan["planSHA256"] else {
            Issue.record("the plan has no digest"); return
        }
        // Packaged from another directory, to a relative archive there.
        let packaged = try await DiagnosticWorkspace.perform(
            "package",
            payload: try DiagnosticWorkspaceCLI.payload(
                Self.arguments(["package", "../\(root.lastPathComponent)/requests/pilot/request.json",
                                "--archive", "out/request.tar.gz", "--plan-sha256", digest]),
                root: root, directory: elsewhere),
            python: python, source: source)
        let archive = elsewhere.appending(path: "out/request.tar.gz")
        guard case .object(let bundle) = packaged else { Issue.record("no bundle"); return }
        #expect(bundle["bundlePath"] == .string(archive.path))
        #expect(FileManager.default.fileExists(atPath: archive.path))
        #expect(!FileManager.default.fileExists(atPath: root.appending(component: "out").path))
    }

    /// The repairs the Python client chooses arrive here unchanged: about
    /// the verb that was asked, and about custody only on a custody verb.
    @Test func theRealBridgeGivesEachRefusalARepairThatFits() async throws {
        let python = try Self.python()
        let source = Self.repository.appending(path: "Server")
        let (root, request) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: root) }

        func declined(_ action: String, _ payload: [String: JSONValue]) async throws -> any Error {
            do {
                _ = try await DiagnosticWorkspace.perform(
                    action, payload: payload.merging(["workspaceRoot": .string(root.path)]) { _, new in new },
                    python: python, source: source)
            } catch { return error }
            throw ExperimentError(reason: "\(action) was not declined")
        }

        // An empty plan hash: a usage error that says where the hash comes from.
        let empty = try #require(try await declined("package", [
            "requestFile": .string(request.path), "archivePath": .string(root.appending(component: "a.tar.gz").path),
            "planSHA256": .string(""),
        ]) as? ExperimentError)
        #expect(empty.reason == "science package needs a nonempty planSHA256 (--plan-sha256).")
        #expect(empty.malformedInvocation?.repairAction
            == "Run `science input-plan <request.json>`, review what it shows, and pass its planSHA256 as "
            + "--plan-sha256. `science package --help` shows everything the command takes.")

        // A plan that is not the reviewed one.
        let stale = try #require(try await declined("package", [
            "requestFile": .string(request.path), "archivePath": .string(root.appending(component: "a.tar.gz").path),
            "planSHA256": .string(String(repeating: "0", count: 64)),
        ]) as? DiagnosticWorkspace.Refusal)
        #expect(stale.code == "diagnosticTransportRefused" && stale.state == .refused)
        #expect(stale.reason == "Input source plan changed; re-review before packaging.")
        #expect(stale.repairAction.hasPrefix("Run `science input-plan <request.json>` again"))

        // A file the Python client is told to open and cannot find.
        let missing = try #require(try await declined("input-plan", [
            "requestFile": .string("/nowhere/request.json"),
        ]) as? DiagnosticWorkspace.Refusal)
        #expect(missing.code == "inputFileNotFound" && missing.state == .notFound)
        #expect(missing.reason == "No request file was found at /nowhere/request.json.")
        // The Python client found it missing, for a caller that is not a
        // command line: the repair asks for the full path.
        #expect(missing.repairAction == ScienceFiles.request.fullPathRepair)

        // A request that is read and is not one: repaired in the request.
        try Data(#"{"operation": "no-such-operation", "parameters": {}}"#.utf8).write(to: request)
        let shape = try #require(try await declined("input-plan", [
            "requestFile": .string(request.path),
        ]) as? DiagnosticWorkspace.Refusal)
        #expect(shape.code == "scientificExecutionRefused")
        #expect(shape.repairAction.hasPrefix("Correct the request file") && !shape.repairAction.contains("runner"))
        try Data("{not json".utf8).write(to: request)
        let broken = try #require(try await declined("input-plan", [
            "requestFile": .string(request.path),
        ]) as? DiagnosticWorkspace.Refusal)
        #expect(broken.code == "diagnosticTransportRefused")
        #expect(broken.reason.hasPrefix("The request file is not valid JSON ("))
        #expect(broken.repairAction == "Correct the JSON in the request file, then run the command again.")

        // An authoring step.
        let interview = try #require(try await declined("interview", [
            "operation": .string("no-such-operation"),
        ]) as? DiagnosticWorkspace.Refusal)
        #expect(interview.repairAction.hasPrefix("Name one of the operations that has an interview: "))

        // A roster that does not validate, and the local note of a staged
        // request: the answers the Python client's own verbs now give too.
        try FileManager.default.createDirectory(at: root.appending(component: "prompts"), withIntermediateDirectories: true)
        try Data(#"{"schemaVersion": 1, "surprise": true}"#.utf8).write(to: root.appending(path: "prompts/roster.json"))
        let roster = try #require(try await declined("sae-check", [
            "path": .string("prompts/roster.json"),
        ]) as? DiagnosticWorkspace.Refusal)
        #expect(roster.code == "diagnosticTransportRefused" && roster.state == .refused)
        #expect(roster.reason.hasPrefix("the candidate manifest has unknown key(s) surprise"))
        #expect(roster.repairAction.hasPrefix("Correct what the reason names in the roster, then run `science sae-check"))
        try FileManager.default.createDirectory(at: root.appending(component: ".steerlab"), withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(
            at: root.appending(path: ".steerlab/diagnostic-requests"), withDestinationURL: root.appending(component: "prompts"))
        let note = try #require(try await declined("staged-request", [
            "bundleSHA256": .string(String(repeating: "c", count: 64)),
        ]) as? DiagnosticWorkspace.Refusal)
        #expect(note.reason.hasPrefix("Transport and custody refuse symlinks or non-directory ancestors: "))
        #expect(note.repairAction.hasPrefix("Put the file or folder the reason names in the workspace"))

        // Custody stays custody's.
        let receipt = try #require(try await declined("verify-custody", [
            "receiptSHA256": .string(String(repeating: "b", count: 64)),
        ]) as? DiagnosticWorkspace.Refusal)
        #expect(receipt.code == "diagnosticTransportRefused" && receipt.repairAction == Self.custody)
        for refusal in [stale, missing, shape, broken, interview, roster, note] {
            #expect(refusal.repairAction != Self.custody && !refusal.reason.contains("Errno"))
        }
    }
}
