import Foundation

/// A file a `science` verb is given by its path, and what both clients say
/// when it is not there, cannot be read, or the command line is incomplete.
///
/// A path typed on a command line is read from the caller's current
/// directory unless it is absolute. The Python client that does this command
/// line's work runs in a scratch directory of its own
/// (`DiagnosticWorkspace.perform`), so a relative path handed to it as typed
/// could never be found there. Every such path is made absolute here first,
/// in one place (`DiagnosticWorkspaceCLI.payload`), and a file this command
/// line reads itself is read through `readText`, so a file that is not there
/// is said in the same words wherever it is found missing.
///
/// Paths that are read from the WORKSPACE (a probe, a policy, a roster, a
/// report, a publication destination) are not this type's: their owners
/// resolve them against the workspace folder, and no working directory takes
/// part.
///
/// Python twin: `steerlab_server/client/science_files.py`. The two are held
/// to the same bytes by `prompts/fixtures/science-files/refusals.json`.
public enum ScienceFiles {
    /// No file is at the path that was given.
    public static let notFoundCode = "inputFileNotFound"
    /// Something is there, and it cannot be read as the file that was asked
    /// for: a folder, a pipe or a device, a file this user may not read, or
    /// bytes that are not text.
    public static let unreadableCode = "inputFileUnreadable"
    /// Both are the envelope's `notFound` (66): the project's convention is
    /// that a missing file is `notFound` and a bad name or flag value is
    /// `usage` (64). A declined answer from the Python client that carries
    /// one of these keeps it (`DiagnosticWorkspace.failure`).
    static let codes: Set<String> = [notFoundCode, unreadableCode]

    /// Ends every repair that asks a command line for a path. Python twin:
    /// `PATH_RULE`.
    static let pathRule = "A relative path is read from the current directory."
    /// What a file's cause reads when the operating system gives no words.
    /// Python twin: `UNKNOWN_CAUSE`.
    static let unknownCause = "the file could not be opened"

    /// What a file is to the verb that reads it: the noun a sentence uses,
    /// and what to give, said after "Give the path" or "Give the full path".
    /// Python twin: `Role`.
    public struct Role: Sendable, Equatable {
        public let noun: String
        public let what: String

        /// For a command line, which has a current directory.
        public var repair: String { "Give the path " + what + " " + ScienceFiles.pathRule }
        /// For a caller that has none: the app, a web service, an engine's
        /// route. The Python client says this one; it is here for the twin.
        public var fullPathRepair: String { "Give the full path " + what }
    }

    /// `science input-plan` and `science package`.
    static let request = Role(
        noun: "request file", what: "of the request file: `science publish` prints it as requestFile.")
    /// `science import`.
    static let archive = Role(
        noun: "evidence archive", what: "of the evidence archive (.tar.gz) on this machine.")
    /// The policy verbs' settings, and `--settings`.
    static let settings = Role(noun: "settings file", what: "of the settings file (JSON).")
    /// `science corpus-preview`.
    static let corpusSpec = Role(noun: "corpus specification", what: "of the corpus specification (JSON).")
    /// `--answers`.
    static let answers = Role(
        noun: "answers file",
        what: "of the answers file (JSON): `science interview <operation>` shows the questions and "
            + "fields it answers.")

    // MARK: - Where a typed path is looked for

    /// `~` and `~/…` follow `HOME` when it is set, as a shell's do; `~name`
    /// is the named account's home folder. Python twin: `os.path.expanduser`,
    /// which this follows case for case.
    static func expandingHome(
        _ typed: String, home: String? = ProcessInfo.processInfo.environment["HOME"]
    ) -> String {
        guard typed.hasPrefix("~") else { return typed }
        let name = typed.prefix { $0 != "/" }
        guard name == "~", var folder = home else { return NSString(string: typed).expandingTildeInPath }
        while folder.hasSuffix("/") { folder.removeLast() }
        let expanded = folder + typed.dropFirst()
        return expanded.isEmpty ? "/" : expanded
    }

    /// Where a path typed on the command line is looked for. After `~`, an
    /// absolute path is used exactly as it was typed. A relative one is
    /// `directory`, the caller's current directory, joined to what was typed,
    /// with `.` segments and repeated slashes dropped from the typed part.
    ///
    /// `..` is never folded: through a symbolic link, `link/../file` is the
    /// file beside the folder the link points at, and only the operating
    /// system knows which that is. Python twin: `absolute`, by the same rule
    /// byte for byte.
    static func absolute(
        _ typed: String, directory: URL, home: String? = ProcessInfo.processInfo.environment["HOME"]
    ) -> String {
        let named = expandingHome(typed, home: home)
        if named.hasPrefix("/") { return named }
        let kept = named.split(separator: "/", omittingEmptySubsequences: true).filter { $0 != "." }
        var base = directory.path
        while base.hasSuffix("/") { base.removeLast() }
        if kept.isEmpty { return base.isEmpty ? "/" : base }
        return base + "/" + kept.joined(separator: "/")
    }

    /// How a sentence names a path: as it was typed, and where that was
    /// looked for when the two differ.
    static func whereLooked(_ typed: String, _ absolute: String) -> String {
        typed == absolute ? absolute : "\(typed) (looked for at \(absolute))"
    }

    // MARK: - The sentences both clients say

    static func emptyReason(_ noun: String) -> String {
        "No \(noun) was named: the path given is empty."
    }

    static func notFoundReason(_ noun: String, typed: String, absolute: String) -> String {
        "No \(noun) was found at \(whereLooked(typed, absolute))."
    }

    static func folderReason(_ noun: String, typed: String, absolute: String) -> String {
        "The \(noun) must be a file, and \(whereLooked(typed, absolute)) is a folder."
    }

    static func notRegularReason(_ noun: String, typed: String, absolute: String) -> String {
        "The \(noun) must be a file, and \(whereLooked(typed, absolute)) is a pipe, a socket, or a device."
    }

    /// `cause` is the operating system's own words, such as "Permission
    /// denied".
    static func unreadableReason(_ noun: String, typed: String, absolute: String, cause: String) -> String {
        "The \(noun) at \(whereLooked(typed, absolute)) could not be read: \(cause)."
    }

    static func notTextReason(_ noun: String, typed: String, absolute: String) -> String {
        "The \(noun) at \(whereLooked(typed, absolute)) is not UTF-8 text."
    }

    /// A file that is not there, or is there and cannot be read: `notFound`
    /// (66). Nothing ran, and the repair says what to give.
    static func refusal(_ code: String, _ reason: String, _ role: Role) -> DiagnosticWorkspace.Refusal {
        DiagnosticWorkspace.Refusal.notFound(code: code, reason: reason, repairAction: role.repair)
    }

    // MARK: - A caller with no current directory

    /// The fields of a request that name a path the Python client opens
    /// itself, in its own scratch directory.
    static let helperPathFields = ["requestFile", "archivePath", "fromWorkspace"]

    static func relativePathReason(field: String, value: String) -> String {
        "\(field) is a relative path (\(value)), and only a command line has a current directory to "
            + "read one from."
    }

    static func relativePathRepair(field: String) -> String {
        "Give \(field) as a full path, starting with /."
    }

    /// A relative path in one of `helperPathFields` can never be right by
    /// the time a request reaches the Python client: that client runs in a
    /// scratch directory this Mac removes afterwards, so a file would be
    /// looked for there, and an archive written there would be lost. The
    /// command line has made each of these absolute already (`absolute`), so
    /// only a caller with no current directory (the app, the local web
    /// service) can get here with one. It is a request in the wrong shape
    /// (`usage`; 400 on the web service), refused before the client runs.
    static func requireFullPaths(_ payload: [String: JSONValue]) throws {
        for field in helperPathFields {
            guard case .string(let value)? = payload[field], !value.isEmpty, !value.hasPrefix("/") else { continue }
            throw ExperimentError.malformed(
                relativePathReason(field: field, value: value), repair: relativePathRepair(field: field))
        }
    }

    // MARK: - Reading

    /// The absolute path of a regular file that is there and can be opened,
    /// or the refusal that says where it was looked for. Python twin:
    /// `locate`.
    static func locate(_ typed: String, role: Role, directory: URL) throws -> String {
        guard !typed.isEmpty else { throw refusal(notFoundCode, emptyReason(role.noun), role) }
        let path = absolute(typed, directory: directory)
        var information = stat()
        guard stat(path, &information) == 0 else {            // follows symbolic links
            throw refusal(notFoundCode, notFoundReason(role.noun, typed: typed, absolute: path), role)
        }
        let kind = information.st_mode & S_IFMT
        guard kind != S_IFDIR else {
            throw refusal(unreadableCode, folderReason(role.noun, typed: typed, absolute: path), role)
        }
        // Before anything is opened: opening a named pipe waits for a writer.
        guard kind == S_IFREG else {
            throw refusal(unreadableCode, notRegularReason(role.noun, typed: typed, absolute: path), role)
        }
        // Opened and closed, nothing read: a file this user may not read is
        // said here, in the operating system's own words.
        let descriptor = open(path, O_RDONLY)
        guard descriptor >= 0 else {
            let cause = strerror(errno).map { String(cString: $0) } ?? unknownCause
            throw refusal(
                unreadableCode, unreadableReason(role.noun, typed: typed, absolute: path, cause: cause), role)
        }
        close(descriptor)
        return path
    }

    /// The file's text, read as UTF-8 on both clients. A byte-order mark at
    /// the start is not part of the text, on both: Foundation's decoder
    /// drops it, and the Python client decodes `utf-8-sig`. A test holds it
    /// here (`aByteOrderMarkIsNotPartOfTheText`).
    static func readText(_ typed: String, role: Role, directory: URL) throws -> String {
        let path = try locate(typed, role: role, directory: directory)
        let data: Data
        do {
            data = try Data(contentsOf: URL(filePath: path))
        } catch {
            throw refusal(
                unreadableCode,
                unreadableReason(role.noun, typed: typed, absolute: path, cause: cause(of: error)), role)
        }
        guard let text = String(data: data, encoding: .utf8) else {
            throw refusal(unreadableCode, notTextReason(role.noun, typed: typed, absolute: path), role)
        }
        return text
    }

    /// The operating system's own words for why a read failed.
    static func cause(of error: any Error) -> String {
        let outer = error as NSError
        let posix = outer.domain == NSPOSIXErrorDomain
            ? outer : outer.userInfo[NSUnderlyingErrorKey] as? NSError
        if let posix, posix.domain == NSPOSIXErrorDomain, let words = strerror(Int32(posix.code)) {
            return String(cString: words)
        }
        return unknownCause
    }

    // MARK: - A command line that is incomplete

    /// The review each `--plan-sha256` comes from: what to run to get the
    /// hash a verb was not given. Python twin: `PLAN_SOURCES`.
    static let planSources: [String: String] = [
        "policy-publish": "science policy-review <settings.json>",
        "policy-attach": "science policy-attach-review <settings.json>",
        "measurements-save": "science measurements-review <experiment> --settings <settings.json>",
        "corpus-publish": "science corpus-preview <spec.json>",
        "artifact-import": "science artifact-plan <description.json>",
        "sae-pin": "science sae-pin-plan <roster-path> --experiment <experiment>",
        "publish": "science draft <operation> --answers <answers.json>",
        "package": "science input-plan <request.json>",
    ]
    static let planFlag = "--plan-sha256"

    /// `a`, `a and b`, or `a, b, and c`. Python twin: `listed`.
    static func listed(_ items: [String]) -> String {
        guard items.count > 2, let last = items.last else { return items.joined(separator: " and ") }
        return items.dropLast().joined(separator: ", ") + ", and " + last
    }

    private static func given(_ count: Int) -> String {
        count == 0 ? "none was given" : count == 1 ? "1 was given" : "\(count) were given"
    }

    /// What a command line lacks, by name. `command` is the family and verb
    /// (`science package`), `positional` the verb's declared positional
    /// (`<request.json>`, or empty when it takes none), `given` how many
    /// positional arguments were typed. Python twin: `usage_reason`.
    static func usageReason(
        command: String, positional: String, given count: Int, missing: [String], repeated: [String] = []
    ) -> String {
        var sentences: [String] = []
        if !positional.isEmpty, count != 1 {
            sentences.append("\(command) takes one \(positional), and \(given(count)).")
        } else if positional.isEmpty, count > 0 {
            sentences.append("\(command) takes no positional argument, and \(given(count)).")
        }
        if !missing.isEmpty {
            sentences.append("\(command) needs \(listed(missing.sorted())).")
        }
        for flag in repeated.sorted() {
            sentences.append("\(flag) was given more than once.")
        }
        return sentences.isEmpty ? "\(command) was not given what it takes." : sentences.joined(separator: " ")
    }

    /// How to complete the command line: where a missing plan hash comes
    /// from, then where the verb's whole surface is shown. Python twin:
    /// `usage_repair`.
    static func usageRepair(command: String, verb: String?, planMissing: Bool) -> String {
        var repair = ""
        if planMissing, let verb, let source = planSources[verb] {
            repair = "Run `\(source)`, review what it shows, and pass its planSHA256 as \(planFlag). "
        }
        return repair + "`\(command) --help` shows everything the command takes."
    }

    // MARK: - Help

    /// What a verb's help says about the paths it reads from the current
    /// directory. Python twin: `path_note`.
    static func pathNote(_ arguments: String...) -> String {
        arguments.count == 1
            ? "\(arguments[0]) is a path relative to the current directory, or absolute."
            : "\(listed(arguments)) are paths relative to the current directory, or absolute."
    }
}
