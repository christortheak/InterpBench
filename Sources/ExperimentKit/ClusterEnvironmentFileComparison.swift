import Foundation

// =============================================================================
// The installed environment file, compared with the profile's render
// (public issue #18).
//
// `cluster bootstrap apply` kept an existing `~/steerlab-cluster.env` and
// reported success, so a profile change never reached the server and nothing
// said so. Everything that now tells the truth about that file — the bootstrap
// plan, the apply's result, and the drift the read-only verbs report — is built
// from ONE comparison, made here.
//
// It is a pure function of two texts and two digests. The installed file's
// text reaches it in memory, over the existing SSH transport, and goes no
// further: what leaves is a `ClusterEnvironmentFileReport`, in which every
// value under a secret-like name is already masked. Nothing else about the
// installed file is written to disk, journalled, or put in a transcript.
// =============================================================================

/// What is known about a site's installed environment file against the
/// profile's render. The envelope's `environmentFile` block is this type.
public struct ClusterEnvironmentFileReport: Encodable, Sendable, Equatable {

    /// Which of these holds for the installed file.
    public enum State: String, Encodable, Sendable, CaseIterable {
        /// No file is installed.
        case absent
        /// The installed file is byte for byte the profile's render.
        case identical
        /// A file is installed and it is not the render.
        case differs
        /// It could not be read or hashed; `detail` says why.
        case unknown
        /// There is no render to compare it with (materialization is off).
        case notCompared
        /// Direct transport: the file is on the box, not read from here.
        case notApplicable
    }

    /// What a plan will do to the file, or what an apply did. Absent for the
    /// read-only verbs, which do nothing to it.
    public enum Disposition: String, Encodable, Sendable, CaseIterable {
        // A plan.
        case install, keep, replace
        // An apply.
        case installed, kept, replaced
        // Either: the file already is the render.
        case unchanged
    }

    /// A variable one side sets and the other does not.
    public struct Variable: Encodable, Sendable, Equatable {
        public var name: String
        /// As written in the file, quotes included — or `<masked>`.
        public var value: String
        /// True when the name looks like a secret, or the value has the shape
        /// of a credential, so `value` is not shown.
        public var masked: Bool
        /// The profile field that declares this variable — where to state it
        /// when only the site sets it. ABSENT when the profile will not carry
        /// the variable at all: its name is a secret's, so
        /// `environment.extraExports` refuses it, and a replacement drops it
        /// from the file.
        public var profileField: String?
    }

    /// Why the file could not be compared, where a repair depends on it.
    public enum Cause: String, Encodable, Sendable, CaseIterable {
        /// The SSH connection failed, or there is no session.
        case connection
        /// The file exists and this account cannot read it.
        case unreadable
        /// The path is a directory.
        case directory
        /// The site has no sha256 tool to identify the file with.
        case noDigestTool
        /// What arrived is not the file the site identified: it was cut
        /// short, mixed with other output, or changed while it was read.
        case notIntact
    }

    /// A variable both sides set, to different values.
    public struct ChangedVariable: Encodable, Sendable, Equatable {
        public var name: String
        public var siteValue: String
        public var profileValue: String
        public var masked: Bool
        public var profileField: String
    }

    public var state: State
    public var disposition: Disposition?
    /// The file, as the site names it.
    public var path: String
    public var installedSHA256: String?
    public var renderSHA256: String?
    /// "Set on the site, not declared by the profile."
    public var onlyOnSite: [Variable]
    /// "Set by the profile's render, not on the site."
    public var onlyInProfile: [Variable]
    /// "Set by both, with different values."
    public var changed: [ChangedVariable]
    /// Lines of the installed file that are neither blank, nor a comment, nor
    /// a plain `export NAME=value`. They may change what sourcing the file
    /// does, and they were not compared.
    public var uncomparedLineCount: Int
    /// Why the state is `unknown` or `notCompared`.
    public var detail: String?
    /// What kind of reason `detail` is, when the state is `unknown`.
    public var cause: Cause?
    /// Where the replaced file's old bytes are kept (`replace` / `replaced`).
    public var previousFile: String?
    /// Where the path points, when it is a symbolic link. A link is never
    /// replaced: the file is kept by something else.
    public var linkTarget: String?

    public init(
        state: State, disposition: Disposition? = nil, path: String,
        installedSHA256: String? = nil, renderSHA256: String? = nil,
        onlyOnSite: [Variable] = [], onlyInProfile: [Variable] = [],
        changed: [ChangedVariable] = [], uncomparedLineCount: Int = 0,
        detail: String? = nil, cause: Cause? = nil, previousFile: String? = nil,
        linkTarget: String? = nil
    ) {
        self.state = state
        self.disposition = disposition
        self.path = path
        self.installedSHA256 = installedSHA256
        self.renderSHA256 = renderSHA256
        self.onlyOnSite = onlyOnSite
        self.onlyInProfile = onlyInProfile
        self.changed = changed
        self.uncomparedLineCount = uncomparedLineCount
        self.detail = detail
        self.cause = cause
        self.previousFile = previousFile
        self.linkTarget = linkTarget
    }

    /// The variables only the site sets that the profile will not carry: a
    /// replacement drops them from the file.
    public var droppedByReplacement: [String] {
        onlyOnSite.filter { $0.profileField == nil }.map(\.name)
    }

    /// What stands in for a value whose variable's name looks like a secret.
    public static let maskedValue = "<masked>"

    /// The literal a plan carries for "no file was installed".
    public static let absentDigest = "absent"

    /// The installed file's identity as a plan sees it: its digest, or
    /// `absent`. Nil when the file could not be read — nothing can then be
    /// planned against it.
    public var plannedInstalledDigest: String? {
        switch state {
        case .absent: Self.absentDigest
        case .identical, .differs: installedSHA256
        case .unknown, .notCompared, .notApplicable: nil
        }
    }

    /// Every variable that differs, by name, in the order the lists hold them.
    public var differingVariableNames: [String] {
        onlyOnSite.map(\.name) + onlyInProfile.map(\.name) + changed.map(\.name)
    }

    // MARK: Words

    /// The layer's one-line state, for `layers[]` and the text output. A
    /// differing file is a WARNING: the site keeps working on it.
    public var summary: String {
        switch state {
        case .absent: return "absent"
        case .identical: return "identical"
        case .differs: return "warn (differs from the profile's render: \(differenceCounts))"
        case .unknown: return "unknown (\(detail ?? "not read"))"
        case .notCompared: return "notCompared (\(detail ?? "no render"))"
        case .notApplicable: return "notApplicable"
        }
    }

    /// "2 set only on the site, 1 set only by the profile, and 1 with
    /// different values" — or what a difference with none of those is.
    public var differenceCounts: String {
        var parts: [String] = []
        if !onlyOnSite.isEmpty { parts.append("\(onlyOnSite.count) set only on the site") }
        if !onlyInProfile.isEmpty {
            parts.append("\(onlyInProfile.count) set only by the profile")
        }
        if !changed.isEmpty { parts.append("\(changed.count) with different values") }
        if parts.isEmpty {
            return uncomparedLineCount > 0
                ? "no compared variable differs; \(uncomparedLineCount) line(s) were not compared"
                : "no variable differs; only comments or spacing do"
        }
        return Self.joined(parts)
    }

    /// The difference, one line per variable, as the plan and the text output
    /// print it. Empty unless the file differs.
    public var differenceLines: [String] { differenceLines(showingValues: true) }

    /// The same difference with NO value on either side: each variable by
    /// name and profile field only. This is the form that is written to disk
    /// on the Mac (the operation record, a journal) — a value of the
    /// installed file is shown to the person who asked, and kept nowhere.
    public var recordedDifferenceLines: [String] { differenceLines(showingValues: false) }

    /// What to do about a variable only the site sets. Never an instruction
    /// that cannot be carried out: a name the profile refuses is not told to
    /// be declared.
    static func howToDeclare(_ variable: Variable, showingValues: Bool) -> String {
        guard let field = variable.profileField else {
            return "the profile does not carry it (its name is a secret's): a replacement "
                + "drops it from the file, and the old file is kept beside the new one"
        }
        guard field == ClusterEnvironmentRenderer.extraExportsField else {
            return "declare it as \(field)"
        }
        return variable.masked && showingValues
            ? "declare it in \(field); its value is not shown here"
            : "declare it in \(field)"
    }

    private func differenceLines(showingValues: Bool) -> [String] {
        guard state == .differs else { return [] }
        var lines: [String] = []
        if let installedSHA256 { lines.append("  installed sha256 \(installedSHA256)") }
        if let renderSHA256 { lines.append("  render    sha256 \(renderSHA256)") }
        if !onlyOnSite.isEmpty {
            lines.append("  set on the site, not declared by the profile (\(onlyOnSite.count)):")
            for variable in onlyOnSite {
                let how = Self.howToDeclare(variable, showingValues: showingValues)
                lines.append(
                    showingValues
                        ? "    \(variable.name)=\(variable.value) — \(how)"
                        : "    \(variable.name) — \(how)")
            }
        }
        if !onlyInProfile.isEmpty {
            lines.append(
                "  set by the profile's render, not on the site (\(onlyInProfile.count)):")
            for variable in onlyInProfile {
                let field = variable.profileField ?? ClusterEnvironmentRenderer.extraExportsField
                lines.append(
                    showingValues
                        ? "    \(variable.name)=\(variable.value) (\(field))"
                        : "    \(variable.name) (\(field))")
            }
        }
        if !changed.isEmpty {
            lines.append("  set by both, with different values (\(changed.count)):")
            for variable in changed {
                lines.append(
                    showingValues
                        ? "    \(variable.name): site \(variable.siteValue), profile "
                            + "\(variable.profileValue) (\(variable.profileField))"
                        : "    \(variable.name) (\(variable.profileField))")
            }
        }
        if differingVariableNames.isEmpty {
            lines.append("  no compared variable differs; only comments, spacing, or the "
                + "lines below do")
        }
        if uncomparedLineCount > 0 {
            lines.append(
                "  \(uncomparedLineCount) line(s) of the installed file are not blank, a "
                    + "comment, or a plain `export NAME=value`, and were not compared")
        }
        return lines
    }

    /// The differing variables, named, as one clause for a message or an
    /// advisory. Names only: values are in the structured block.
    public var differingVariablesSentence: String {
        var parts: [String] = []
        if !onlyOnSite.isEmpty {
            parts.append(
                "set on the site, not declared by the profile: "
                    + onlyOnSite.map(\.name).joined(separator: ", "))
        }
        if !onlyInProfile.isEmpty {
            parts.append(
                "set by the profile's render, not on the site: "
                    + onlyInProfile.map(\.name).joined(separator: ", "))
        }
        if !changed.isEmpty {
            parts.append(
                "set by both, with different values: "
                    + changed.map(\.name).joined(separator: ", "))
        }
        if parts.isEmpty { return differenceCounts }
        var sentence = parts.joined(separator: "; ")
        if uncomparedLineCount > 0 {
            sentence += "; \(uncomparedLineCount) line(s) were not compared"
        }
        return sentence
    }

    /// What a bootstrap PLAN will do to the file, as one sentence. The plan's
    /// message and its text both carry it: a plan never says "install" for a
    /// file it will keep.
    public var planSentence: String {
        switch state {
        case .absent:
            return "no environment file is installed at \(path) yet, so the profile's "
                + "render will be installed"
        case .identical:
            return "the environment file \(pathWords) is identical to the profile's render, "
                + "so nothing will be installed"
        case .differs:
            if disposition == .replace {
                return "the environment file \(path) differs from the profile's render "
                    + "(\(differenceCounts)) and will be REPLACED with it"
                    + (previousFile.map { "; the old file will be kept as \($0)" } ?? "")
            }
            return "the environment file \(pathWords) differs from the profile's render "
                + "(\(differenceCounts)) and will be KEPT, so the profile's values will "
                + "not be installed; "
                + (linkTarget == nil
                    ? "plan with --replace-env-file to replace it"
                    : "a symbolic link is never replaced, because the file is kept by "
                        + "something else")
        case .unknown:
            return "the environment file \(path) could not be compared with the "
                + "profile's render (\(detail ?? "not read")); if one is installed it "
                + "will be kept"
        case .notCompared:
            // Not read from here; the disposition, when there is one, is the
            // bootstrap script's own dry-run report.
            switch disposition {
            case .keep:
                return "an environment file is already installed at \(path) and will "
                    + "be KEPT as it is; it is not compared with the profile "
                    + "(\(detail ?? "no render"))"
            case .install:
                return "no environment file is installed at \(path) yet, so the "
                    + "bootstrap script will write one from its built-in fallback "
                    + "values, not from the profile (\(detail ?? "no render"))"
            default:
                return "the environment file \(path) is not compared with the profile "
                    + "(\(detail ?? "no render")); if one is installed it will be kept"
            }
        case .notApplicable:
            return "direct transport — the environment file is on the box"
        }
    }

    /// What the file IS, as one sentence, where what was done to it is not
    /// known (an apply whose own report could not be read back).
    public var observedSentence: String {
        switch state {
        case .absent:
            return "no environment file is installed at \(path)"
        case .identical:
            return "the environment file \(path) is identical to the profile's render"
        case .differs:
            return "the environment file \(path) differs from the profile's render "
                + "(\(differingVariablesSentence))"
        case .unknown:
            return "the environment file \(path) could not be compared with the "
                + "profile's render (\(detail ?? "not read"))"
        case .notCompared:
            return "the environment file \(path) is not compared with the profile "
                + "(\(detail ?? "no render"))"
        case .notApplicable:
            return "direct transport — the environment file is on the box"
        }
    }

    /// What a bootstrap APPLY did to the file, as one sentence. An apply's
    /// message always ends in it: it is never just "bootstrap ok".
    public var applySentence: String {
        // A run that wrote the file from a render other than this profile's
        // current one (a job adopted from the site): what it did is said, and
        // so is that the file is NOT known to be this render.
        if state == .unknown, let detail,
            disposition == .installed || disposition == .replaced || disposition == .unchanged
        {
            let did: String
            switch disposition {
            case .replaced: did = "was replaced"
            case .unchanged: did = "was left as it is"
            default: did = "was installed"
            }
            return "the environment file \(path) \(did) by that run"
                + (previousFile.map { "; the old file is kept as \($0)" } ?? "")
                + " — but \(detail)"
        }
        return writtenSentence
    }

    private var writtenSentence: String {
        switch disposition {
        case .installed:
            return state == .notCompared
                ? "the environment file \(path) was written from the bootstrap "
                    + "script's built-in fallback values, not from the profile"
                : "the environment file \(path) was installed from the profile's render"
        case .unchanged:
            return "the environment file \(path) is identical to the profile's render "
                + "and was left as it is"
        case .replaced:
            // True of any change to the file, and the one thing a reader of
            // "replaced" would otherwise get wrong: the file is new, and a
            // controller that was already running has not read it.
            return "the environment file \(path) was replaced with the profile's render"
                + (previousFile.map { "; the old file is kept as \($0)" } ?? "")
                + "; a controller that is already running keeps the environment it "
                + "started with, and the new file takes effect when one next starts"
        case .kept:
            switch state {
            case .differs:
                return "the environment file \(path) differs from the profile's render "
                    + "and was KEPT, so the profile's values are not in it "
                    + "(\(differingVariablesSentence))"
            case .identical:
                return "the environment file \(path) is identical to the profile's "
                    + "render and was left as it is"
            default:
                return "the environment file \(path) already existed and was KEPT; it "
                    + "could not be compared with the profile's render "
                    + "(\(detail ?? "not read")), so the profile's values may not be "
                    + "in it"
            }
        case .install, .keep, .replace, nil:
            return "what became of the environment file \(path) was not reported"
        }
    }

    /// The two repairs for a file that differs, as sentences that can be
    /// carried out: make the profile say what the site says, or replace the
    /// file with the render through a reviewed plan.
    public func repairs(siteID: String) -> String {
        let replace = "`steerlab-cli cluster bootstrap plan --site \(siteID) "
            + "--replace-env-file`"
        // A link is never replaced, so the second repair is not offered: it
        // would be refused.
        if let linkTarget {
            return "The path is a symbolic link to \(linkTarget), so the file is kept by "
                + "something else and is never replaced from here. To make them agree, "
                + "declare the site's variables in the profile (the `environmentFile` "
                + "block names the field for each), or change the file the link points "
                + "to. If this account should have its own file, remove the link "
                + "yourself, then run \(replace.replacingOccurrences(of: " --replace-env-file", with: ""))."
        }
        // Every variable already agrees (the profile has been brought up to
        // the site): what is left differs in comments or spacing only, so the
        // one remaining step is the replacement, and it changes no value.
        if differingVariableNames.isEmpty, uncomparedLineCount == 0 {
            return "Every variable agrees, so replacing the file with the profile's "
                + "render changes no value: run \(replace), review it, and apply that "
                + "plan (the old file is kept beside it)."
        }
        let dropped = droppedByReplacement
        return "To make them agree, either declare the site's variables in the profile "
            + "(the `environmentFile` block names the field for each, and "
            + "\(ClusterEnvironmentRenderer.extraExportsField) takes the rest), or run "
            + "\(replace), review the difference, and apply that plan to replace the "
            + "file with the profile's render (the old file is kept beside it)."
            + (dropped.isEmpty
                ? ""
                : " The profile does not carry \(dropped.joined(separator: ", ")): "
                    + (dropped.count == 1 ? "its name is a secret's" : "their names are secrets'")
                    + ", so declaring \(dropped.count == 1 ? "it" : "them") is refused, and a "
                    + "replacement drops \(dropped.count == 1 ? "it" : "them") from the file.")
    }

    /// A transcript as it may be WRITTEN TO DISK: every line of the
    /// difference (they are the lines that begin `bootstrap:` and two
    /// spaces) is replaced by the same difference without values, under a
    /// prefix of its own. `ClusterOperationStore.save` drops any difference
    /// line that reaches it in the live form, so a caller that forgets this
    /// loses the names, never keeps a value.
    public static func recordable(
        _ transcript: [String], environmentFile: ClusterEnvironmentFileReport?
    ) -> [String] {
        var recorded: [String] = []
        var replaced = false
        for line in transcript {
            guard line.hasPrefix(differenceLinePrefix) else {
                recorded.append(line)
                continue
            }
            if !replaced, let environmentFile {
                recorded += environmentFile.recordedDifferenceLines.map {
                    recordedLinePrefix + $0
                }
            }
            replaced = true
        }
        return recorded
    }

    /// How a line of the difference begins in a LIVE transcript: `bootstrap:`
    /// and the two spaces every difference line starts with. No other
    /// transcript line begins so. Lines that begin so hold values of the
    /// installed file and are never written to disk.
    public static let differenceLinePrefix = "bootstrap:  "

    /// How a line of the difference begins in a RECORDED transcript, which
    /// names each variable and its profile field and holds no value.
    public static let recordedLinePrefix = "bootstrap (names only):"

    /// The path, and where it points when it is a symbolic link.
    var pathWords: String {
        linkTarget.map { "\(path) (a symbolic link to \($0))" } ?? path
    }

    /// The advisory a kept or drifted file raises: `<code>: <what was found>.
    /// <the repairs>`. Nil unless the file differs.
    public func advisory(code: ClusterEnvironmentFileAdvisory, siteID: String) -> String? {
        advisoryParts(code: code, siteID: siteID).map {
            "\(code.rawValue): \($0.message). \($0.repairAction)"
        }
    }

    /// The same advisory as its two parts: what was found, and the repairs.
    /// The envelope's `advisoryDetails` carries them as fields, beside the
    /// sentence in `advisories`. Nil unless the file differs.
    public func advisoryParts(
        code: ClusterEnvironmentFileAdvisory, siteID: String
    ) -> (message: String, repairAction: String)? {
        guard state == .differs else { return nil }
        let found: String
        switch code {
        case .environmentFileKept:
            found = "the environment file \(path) on the site differs from the profile's "
                + "render and was kept, so the profile's values are not in it"
        case .environmentFileDrift:
            found = "the environment file \(path) on the site differs from the profile's "
                + "render, so a server started from it does not have the profile's "
                + "values"
        }
        return ("\(found) (\(differingVariablesSentence))", repairs(siteID: siteID))
    }

    private static func joined(_ parts: [String]) -> String {
        switch parts.count {
        case 0: return ""
        case 1: return parts[0]
        case 2: return "\(parts[0]) and \(parts[1])"
        default:
            return parts.dropLast().joined(separator: ", ") + ", and " + (parts.last ?? "")
        }
    }
}

/// The advisory codes this comparison raises. An advisory is a string in the
/// envelope's `advisories` that begins `<code>: `, so a caller can match the
/// code without parsing the sentence.
public enum ClusterEnvironmentFileAdvisory: String, Sendable, CaseIterable {
    /// `cluster bootstrap apply` kept a file that differs from the render.
    case environmentFileKept
    /// A read-only verb found the installed file differs from the render.
    case environmentFileDrift
}

// MARK: - The comparison

public enum ClusterEnvironmentFileComparison {

    /// One `export NAME=value` line, as far as it can be read without a shell.
    struct Assignment: Equatable {
        enum Quoting: Equatable { case bare, double, single }
        var name: String
        /// Everything after `=`, as written.
        var raw: String
        /// The value with one pair of enclosing quotes removed.
        var text: String
        var quoting: Quoting
        /// The line ended in a carriage return (a file saved with Windows
        /// line ends). A shell does not treat it as the end of the line, so
        /// the variable does not get the value written here.
        var endsInCarriageReturn = false
    }

    /// The parsed form of an environment file: the last assignment of each
    /// name (the one that holds once the file is sourced), names in first-seen
    /// order, and the count of lines that were neither read nor ignorable.
    struct Parsed: Equatable {
        var order: [String] = []
        var assignments: [String: Assignment] = [:]
        var uncomparedLineCount = 0
    }

    /// Read an environment file's `export NAME=value` lines.
    ///
    /// Blank lines and comments are ignored. A line is a PLAIN export when it
    /// is `export`, one name, `=`, and a value that is empty, one bare word, or
    /// one quoted string running to the end of the line. Anything else — a
    /// `module load`, a `source`, an assignment without `export`, two
    /// assignments on one line, a trailing comment, a value continued onto the
    /// next line — is counted and not compared: it may change what sourcing
    /// the file does, and reading it properly would take a shell.
    static func parse(_ text: String) -> Parsed {
        var parsed = Parsed()
        // Split on LINE FEED alone, at the scalar level: that is what ends a
        // line to a shell. (A CRLF pair is ONE Character in Swift, so
        // splitting Characters on "\n" would not split it at all.)
        let lineFeed: Unicode.Scalar = "\n"
        let carriageReturn: Unicode.Scalar = "\r"
        for scalars in text.unicodeScalars.split(
            separator: lineFeed, omittingEmptySubsequences: false)
        {
            var scalars = scalars
            // A file saved with Windows line ends: the line is still read,
            // and marked, because the shell sees the carriage return.
            let endsInCarriageReturn = scalars.last == carriageReturn
            if endsInCarriageReturn { scalars = scalars.dropLast() }
            let line = String(String.UnicodeScalarView(scalars))
                .trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") { continue }
            // Any other control character inside a line (a bare carriage
            // return, an escape) is not something this reads as a shell would.
            guard !line.unicodeScalars.contains(where: { isControl($0) && $0 != "\t" }),
                var assignment = assignment(fromLine: line)
            else {
                parsed.uncomparedLineCount += 1
                continue
            }
            assignment.endsInCarriageReturn = endsInCarriageReturn
            if parsed.assignments[assignment.name] == nil { parsed.order.append(assignment.name) }
            parsed.assignments[assignment.name] = assignment
        }
        return parsed
    }

    /// A line is read as UNICODE SCALARS, never as Characters. A shell reads
    /// bytes, and a quote is a quote to it whatever follows; to Swift, a
    /// quote followed by a combining mark (U+0301) or a joiner (U+200D) is
    /// one Character that is not a quote, so the closing quote was not seen,
    /// and the comment after it was shown as part of the value.
    static func assignment(fromLine line: String) -> Assignment? {
        func string(_ scalars: ArraySlice<Unicode.Scalar>) -> String {
            String(String.UnicodeScalarView(scalars))
        }
        func isBlank(_ scalar: Unicode.Scalar) -> Bool { scalar == " " || scalar == "\t" }
        let scalars = Array(line.unicodeScalars)
        let keyword = Array("export".unicodeScalars)
        guard scalars.count > keyword.count, Array(scalars[..<keyword.count]) == keyword,
            isBlank(scalars[keyword.count])
        else { return nil }
        var nameStart = keyword.count
        while nameStart < scalars.count, isBlank(scalars[nameStart]) { nameStart += 1 }
        guard let equals = scalars[nameStart...].firstIndex(of: "=") else { return nil }
        let name = string(scalars[nameStart..<equals])
        guard ClusterEnvironmentRenderer.isShellVariableName(name) else { return nil }
        let characters = Array(scalars[(equals + 1)...])
        let raw = string(characters[...])
        if characters.isEmpty {
            return Assignment(name: name, raw: raw, text: "", quoting: .bare)
        }
        // The value is read to its REAL end, and the line is a plain export
        // only when nothing follows it. "Begins and ends with a quote" is not
        // that test: `export A="x" B_TOKEN="…"` begins and ends with one, and
        // would be shown as A's value, secret included.
        switch characters[0] {
        case "'":
            // Nothing is special inside single quotes: a piece ends at the
            // next one. The only continuation read is `'\''`, the way a single
            // quote is written inside such a value (the renderer writes it so).
            var text = ""
            var start = 1
            while true {
                guard let close = characters[start...].firstIndex(of: "'") else { return nil }
                text += string(characters[start..<close])
                if close == characters.count - 1 {
                    return Assignment(name: name, raw: raw, text: text, quoting: .single)
                }
                guard close + 3 < characters.count, characters[close + 1] == "\\",
                    characters[close + 2] == "'", characters[close + 3] == "'"
                else { return nil }
                text += "'"
                start = close + 4
            }
        case "\"":
            guard let close = endOfDoubleQuoted(characters, from: 1),
                close == characters.count - 1
            else { return nil }
            return Assignment(
                name: name, raw: raw, text: string(characters[1..<close]), quoting: .double)
        default:
            // A bare word: no whitespace (so no second word and no trailing
            // comment), nothing that ends or joins a command, and no quote
            // (a word glued from quoted and unquoted pieces is not read here).
            guard
                !characters.contains(where: {
                    $0.properties.isWhitespace || notInABareWord.contains($0)
                })
            else { return nil }
            return Assignment(name: name, raw: raw, text: raw, quoting: .bare)
        }
    }

    /// What a bare (unquoted) value cannot hold and still be one plain value.
    static let notInABareWord: Set<Unicode.Scalar> = [
        ";", "&", "|", "<", ">", "(", ")", "#", "\"", "'", "`",
    ]

    /// The index of the quote that closes a double-quoted string whose first
    /// character is at `start`; nil when it does not close on this line.
    ///
    /// Inside double quotes a backslash escapes the next character, and
    /// `$(…)`, `${…}`, and backquotes open a region with quoting of its own —
    /// the render's own `"$(cat "$HOME/.steerlab-token")"` has two quotes
    /// inside it that close nothing.
    static func endOfDoubleQuoted(_ characters: [Unicode.Scalar], from start: Int) -> Int? {
        var index = start
        while index < characters.count {
            switch characters[index] {
            case "\\":
                index += 2
            case "\"":
                return index
            case "`":
                guard let close = endOfBackquoted(characters, from: index + 1) else { return nil }
                index = close + 1
            case "$" where index + 1 < characters.count && characters[index + 1] == "(":
                guard
                    let close = endOfSubstitution(
                        characters, from: index + 2, open: "(", close: ")")
                else { return nil }
                index = close + 1
            case "$" where index + 1 < characters.count && characters[index + 1] == "{":
                guard
                    let close = endOfSubstitution(
                        characters, from: index + 2, open: "{", close: "}")
                else { return nil }
                index = close + 1
            default:
                index += 1
            }
        }
        return nil
    }

    /// The index of the `)` that closes a `$(`, or the `}` that closes a `${`,
    /// whose body begins at `start`; nil when it does not close on this line.
    ///
    /// Parentheses nest inside `$(…)`: `$( (a) )` closes at the second `)`.
    /// A plain `{` inside `${…}` does not: the first `}` that is not inside
    /// a quote or a nested `${`, `$(`, or backquote closes it, so
    /// `"${B:-{}"` is the value `{` and whatever follows it on the line is
    /// not part of the value.
    static func endOfSubstitution(
        _ characters: [Unicode.Scalar], from start: Int, open: Unicode.Scalar,
        close: Unicode.Scalar
    ) -> Int? {
        var index = start
        var depth = 0
        while index < characters.count {
            let character = characters[index]
            switch character {
            case "\\":
                index += 2
                continue
            case "'" where close == ")":
                // Single quotes quote inside `$(…)`; inside `${…}` within
                // double quotes they are ordinary characters.
                guard let end = characters[(index + 1)...].firstIndex(of: "'") else { return nil }
                index = end + 1
                continue
            case "\"":
                guard let end = endOfDoubleQuoted(characters, from: index + 1) else { return nil }
                index = end + 1
                continue
            case "`":
                guard let end = endOfBackquoted(characters, from: index + 1) else { return nil }
                index = end + 1
                continue
            case "$" where index + 1 < characters.count && characters[index + 1] == "(":
                guard
                    let end = endOfSubstitution(
                        characters, from: index + 2, open: "(", close: ")")
                else { return nil }
                index = end + 1
                continue
            case "$" where index + 1 < characters.count && characters[index + 1] == "{":
                guard
                    let end = endOfSubstitution(
                        characters, from: index + 2, open: "{", close: "}")
                else { return nil }
                index = end + 1
                continue
            default:
                if character == open, open == "(" {
                    depth += 1
                } else if character == close {
                    if depth == 0 { return index }
                    depth -= 1
                }
                index += 1
            }
        }
        return nil
    }

    /// The index of the backquote that closes a backquoted command whose body
    /// begins at `start`; nil when it does not close on this line.
    static func endOfBackquoted(_ characters: [Unicode.Scalar], from start: Int) -> Int? {
        var index = start
        while index < characters.count {
            switch characters[index] {
            case "\\": index += 2
            case "`": return index
            default: index += 1
            }
        }
        return nil
    }

    /// A control character: C0, DEL, or C1.
    static func isControl(_ scalar: Unicode.Scalar) -> Bool {
        scalar.value < 0x20 || (0x7F...0x9F).contains(scalar.value)
    }

    /// A value as it may be SHOWN: with every control character removed, so
    /// that nothing in an installed file can move the cursor or recolour a
    /// terminal or a transcript.
    static func displayable(_ value: String) -> String {
        String(String.UnicodeScalarView(value.unicodeScalars.filter { !isControl($0) }))
    }

    /// Whether two assignments give the variable the same value — said only
    /// when a shell would give it the same value.
    ///
    /// Written the same way, on lines that end the same way, they do.
    /// Otherwise the text inside the quotes must match and the quoting must
    /// mean the same thing for that text:
    ///
    /// * a backslash means something different bare, in double quotes, and in
    ///   single quotes, so text that holds one agrees only under the same
    ///   quoting;
    /// * a `~` expands only in a bare value;
    /// * braces expand only in a bare value: `export A={a,b}` is
    ///   `export A=a A=b`, which leaves `b`, and `"{a,b}"` is the text;
    /// * `$`, a backquote, and a quote are literal only in single quotes.
    static func sameValue(_ lhs: Assignment, _ rhs: Assignment) -> Bool {
        guard lhs.endsInCarriageReturn == rhs.endsInCarriageReturn else { return false }
        if lhs.raw == rhs.raw { return true }
        guard lhs.text == rhs.text else { return false }
        if lhs.quoting == rhs.quoting { return true }
        // Scalars, as in the parser: a mark after a backslash or a quote
        // must not hide it.
        let text = lhs.text.unicodeScalars
        let oneIsBare = lhs.quoting == .bare || rhs.quoting == .bare
        if text.contains("\\") { return false }
        if text.contains("~"), oneIsBare { return false }
        if oneIsBare, holdsBraceExpansion(lhs.text) { return false }
        let expands = text.contains { "$`\"'".unicodeScalars.contains($0) }
        if !expands { return true }
        return (lhs.quoting == .single) == (rhs.quoting == .single)
    }

    /// Whether a bare word with this text could be brace-expanded by a
    /// shell: it holds a `{` that does not begin a `${…}`, and a `,` or a
    /// `..` (`{a,b}`, `{1..3}`). Wider than a shell's own test on purpose:
    /// a wrong "yes" can only report a difference.
    static func holdsBraceExpansion(_ text: String) -> Bool {
        let scalars = Array(text.unicodeScalars)
        let opens = scalars.indices.contains { index in
            scalars[index] == "{" && (index == 0 || scalars[index - 1] != "$")
        }
        let separates = scalars.indices.contains { index in
            scalars[index] == ","
                || (scalars[index] == "." && index + 1 < scalars.count
                    && scalars[index + 1] == ".")
        }
        return opens && separates
    }

    /// Compare an installed environment file with the profile's render.
    ///
    /// `identical` is decided by the digests alone — the same test
    /// `bootstrap.sh` applies on the site. Everything else is `differs`, with
    /// the variables that account for it; a file that differs only in comments
    /// has three empty lists and says so.
    public static func compare(
        installedText: String, installedSHA256: String,
        renderedText: String, renderSHA256: String, path: String
    ) -> ClusterEnvironmentFileReport {
        let installedDigest = installedSHA256.lowercased()
        let renderDigest = renderSHA256.lowercased()
        guard installedDigest != renderDigest else {
            return ClusterEnvironmentFileReport(
                state: .identical, path: path, installedSHA256: installedDigest,
                renderSHA256: renderDigest)
        }
        let installed = parse(installedText)
        let rendered = parse(renderedText)

        // Where the profile declares a variable. For one only the site sets
        // and no field declares, that is `environment.extraExports` — unless
        // that field would REFUSE the name, in which case the profile does
        // not carry it, and nothing here says to declare it.
        func field(_ name: String) -> String? {
            if let declaring = ClusterEnvironmentRenderer.declaringField(forVariable: name) {
                return declaring
            }
            return ClusterEnvironmentRenderer.secretWord(inDeclaredName: name) == nil
                ? ClusterEnvironmentRenderer.extraExportsField : nil
        }
        func shown(_ assignment: Assignment, masked: Bool) -> String {
            if masked { return ClusterEnvironmentFileReport.maskedValue }
            return displayable(assignment.raw)
                + (assignment.endsInCarriageReturn ? " followed by a carriage return" : "")
        }
        // Masked by the variable's NAME — the rule — or, behind it, because a
        // value on either side has the shape of a credential, or holds a
        // secret-like `NAME=` of its own (the guard behind the parser: a
        // second assignment that reached a value must still not be shown).
        // One decision per variable: if either side must not be shown,
        // neither is.
        func mustMask(_ name: String, _ assignments: Assignment?...) -> Bool {
            ClusterEnvironmentRenderer.isSecretLikeName(name)
                || assignments.contains {
                    $0.map {
                        ClusterEnvironmentRenderer.looksLikeCredential($0.raw)
                            || ClusterEnvironmentRenderer.holdsSecretLikeAssignment($0.raw)
                    } ?? false
                }
        }

        var onlyOnSite: [ClusterEnvironmentFileReport.Variable] = []
        for name in installed.order where rendered.assignments[name] == nil {
            guard let assignment = installed.assignments[name] else { continue }
            let masked = mustMask(name, assignment)
            onlyOnSite.append(
                .init(
                    name: name, value: shown(assignment, masked: masked), masked: masked,
                    profileField: field(name)))
        }
        var onlyInProfile: [ClusterEnvironmentFileReport.Variable] = []
        var changed: [ClusterEnvironmentFileReport.ChangedVariable] = []
        for name in rendered.order {
            guard let ours = rendered.assignments[name] else { continue }
            let masked = mustMask(name, ours, installed.assignments[name])
            guard let theirs = installed.assignments[name] else {
                onlyInProfile.append(
                    .init(
                        name: name, value: shown(ours, masked: masked), masked: masked,
                        profileField: field(name)))
                continue
            }
            if !sameValue(theirs, ours) {
                changed.append(
                    .init(
                        name: name, siteValue: shown(theirs, masked: masked),
                        profileValue: shown(ours, masked: masked), masked: masked,
                        profileField: field(name)
                            ?? ClusterEnvironmentRenderer.extraExportsField))
            }
        }
        return ClusterEnvironmentFileReport(
            state: .differs, path: path, installedSHA256: installedDigest,
            renderSHA256: renderDigest, onlyOnSite: onlyOnSite,
            onlyInProfile: onlyInProfile, changed: changed,
            uncomparedLineCount: installed.uncomparedLineCount)
    }
}

// MARK: - Reading the installed file

/// What one read of the installed environment file returned. The text is held
/// here, in memory, only long enough to be compared.
public enum ClusterInstalledEnvironmentFile: Sendable, Equatable {
    /// No file. `linkTarget` is set when the path is a symbolic link whose
    /// target does not exist.
    case absent(linkTarget: String? = nil)
    case present(text: String, sha256: String, linkTarget: String? = nil)
    /// The file, or its digest, could not be read; nothing is concluded.
    case unknown(reason: String, cause: ClusterEnvironmentFileReport.Cause)
    case notApplicable
}

extension ClusterEnvironmentFileComparison {

    static let stateMarker = "STEERLAB_ENV_FILE_STATE="
    static let digestMarker = "STEERLAB_ENV_FILE_SHA256="
    static let beginMarker = "STEERLAB_ENV_FILE_BEGIN"
    static let endMarker = "STEERLAB_ENV_FILE_END"
    static let bytesMarker = "STEERLAB_ENV_FILE_BYTES="
    static let linkMarker = "STEERLAB_ENV_FILE_LINK="

    /// The environment file's path as ONE shell word the remote shell
    /// expands the way the person meant it: a leading `~/` becomes
    /// `"$HOME"/`, and the rest is quoted, so `~/my dir/x.env` is found.
    /// (`shellQuoted` alone single-quotes a path that holds a space, tilde
    /// included, and the file is then reported absent.)
    ///
    /// The ONE helper for this: every remote command that names the
    /// environment file takes its word from here. That is the read of the
    /// file, the source test, the validation, and the controller command
    /// where the site declares no workspace root. The controller log's path
    /// is written the same way (`cluster controller logs`), for a workspace
    /// root that begins `~/` and holds a space.
    static func remotePathWord(_ envFile: String) -> String {
        let quoted = ClusterProvisioner.shellQuoted(envFile)
        // A word `shellQuoted` leaves bare keeps its tilde live already (the
        // default path is one), and is passed as it always was.
        guard envFile.hasPrefix("~/"), quoted != envFile else { return quoted }
        let rest = String(envFile.dropFirst(2))
        return "\"$HOME\"/'" + rest.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    /// The remote command that reads the installed file: whether the path is
    /// a symbolic link, its state, its SHA-256 (by the same tools, in the
    /// same order, as `bootstrap.sh`'s `env_file_digest`, so the digest a
    /// plan records is the digest the script will check), its size in bytes,
    /// then its bytes between two markers.
    ///
    /// The bytes travel as BASE64. A file's own lines can hold anything — a
    /// carriage return, an escape sequence, a line that reads like one of the
    /// markers — and other output can land between the markers; base64 lines
    /// hold none of that, and what is decoded is checked against the size and
    /// the digest the site reported, so a read is either the file or
    /// `unknown`.
    ///
    /// Read-only. ONE LINE, on purpose: it travels as a single quoted
    /// argument to `bash -lc` through whatever the account's login shell is,
    /// and a login shell of the csh family refuses a quoted string that spans
    /// lines.
    static func readCommand(envFile: String) -> String {
        let file = remotePathWord(envFile)
        let digest = [
            "if command -v sha256sum >/dev/null 2>&1; "
                + "then d=$(sha256sum \"$f\" 2>/dev/null | awk '{print $1}')",
            "elif command -v shasum >/dev/null 2>&1; "
                + "then d=$(shasum -a 256 \"$f\" 2>/dev/null | awk '{print $1}')",
            "elif command -v openssl >/dev/null 2>&1; "
                + "then d=$(openssl dgst -sha256 \"$f\" 2>/dev/null | awk '{print $NF}')",
            "fi",
        ].joined(separator: "; ")
        let encode = "if command -v base64 >/dev/null 2>&1; then base64 < \"$f\"; "
            + "elif command -v openssl >/dev/null 2>&1; then openssl base64 < \"$f\"; fi"
        let present = [
            "printf '\\n\(stateMarker)present\\n'",
            "d=''",
            digest,
            "printf '\(digestMarker)%s\\n' \"$d\"",
            "printf '\(bytesMarker)%s\\n' \"$(wc -c < \"$f\" | tr -d '[:space:]')\"",
            "printf '\(beginMarker)\\n'",
            encode,
            "printf '\\n\(endMarker)\\n'",
        ].joined(separator: "; ")
        // Every marker line begins on a line of its own, whatever a login
        // profile printed before it without a newline.
        return "f=\(file); if [ -L \"$f\" ]; then "
            + "printf '\\n\(linkMarker)%s\\n' \"$(readlink \"$f\" 2>/dev/null)\"; fi; "
            + "if [ -d \"$f\" ]; then printf '\\n\(stateMarker)directory\\n'; "
            + "elif [ -f \"$f\" ] && [ -r \"$f\" ]; then \(present); "
            + "elif [ -e \"$f\" ]; then printf '\\n\(stateMarker)unreadable\\n'; "
            + "else printf '\\n\(stateMarker)absent\\n'; fi"
    }

    /// Read the answer to `readCommand`.
    ///
    /// Total, and never a guess: what is returned as `present` decoded
    /// cleanly, is exactly as many bytes as the site said the file has, and
    /// has the SHA-256 the site computed. Anything else is `unknown`.
    static func installedFile(
        from result: ClusterShellResult, envFile: String
    ) -> ClusterInstalledEnvironmentFile {
        func value(_ marker: String) -> String? {
            result.lines.first { $0.hasPrefix(marker) }
                .map { String($0.dropFirst(marker.count)) }
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        }
        guard let state = value(stateMarker) else {
            return .unknown(
                reason: result.exitCode == 255
                    ? "the SSH connection failed, so \(envFile) was not read"
                    : "the site did not answer the read of \(envFile) "
                        + "(exit \(result.exitCode))",
                cause: .connection)
        }
        // A link's target is a path on the site, shown as such; an empty
        // answer (no `readlink`) still says that it IS a link.
        let linkTarget = value(linkMarker).map {
            let target = displayable($0)
            return target.isEmpty ? "an unreadable target" : target
        }
        let notIntact = "what arrived is not the file the site identified — it was cut "
            + "short, mixed with other output, or changed while it was being read"
        switch state {
        case "absent":
            return .absent(linkTarget: linkTarget)
        case "present":
            guard let digest = value(digestMarker)?.lowercased(),
                digest.count == 64, digest.allSatisfy(\.isHexDigit)
            else {
                return .unknown(
                    reason: "\(envFile) exists, but the site has no sha256 tool "
                        + "(sha256sum, shasum, or openssl) to identify it with",
                    cause: .noDigestTool)
            }
            guard let byteCount = value(bytesMarker).flatMap({ Int($0) }), byteCount >= 0,
                let begin = result.lines.firstIndex(of: beginMarker),
                let end = result.lines.lastIndex(of: endMarker), end > begin
            else {
                return .unknown(
                    reason: "the read of \(envFile) was cut short", cause: .notIntact)
            }
            let encoded = result.lines[(begin + 1)..<end].joined()
                .filter { !$0.isWhitespace }
            if encoded.isEmpty, byteCount > 0 {
                return .unknown(
                    reason: "\(envFile) could not be read back: the site has no base64 "
                        + "tool (base64 or openssl), or the read was cut short",
                    cause: .notIntact)
            }
            guard let data = Data(base64Encoded: encoded) else {
                return .unknown(
                    reason: "the read of \(envFile) could not be decoded: \(notIntact)",
                    cause: .notIntact)
            }
            guard data.count == byteCount else {
                return .unknown(
                    reason: "the read of \(envFile) returned \(data.count) byte(s) of a "
                        + "file of \(byteCount): \(notIntact)",
                    cause: .notIntact)
            }
            guard ClusterSupportPaths.sha256Hex(data) == digest else {
                return .unknown(
                    reason: "the read of \(envFile) does not have the digest the site "
                        + "reported: \(notIntact)",
                    cause: .notIntact)
            }
            return .present(
                text: String(decoding: data, as: UTF8.self), sha256: digest,
                linkTarget: linkTarget)
        case "directory":
            return .unknown(
                reason: "\(envFile) is a directory, not a file", cause: .directory)
        default:
            return .unknown(
                reason: "\(envFile) exists and this account cannot read it",
                cause: .unreadable)
        }
    }
}
