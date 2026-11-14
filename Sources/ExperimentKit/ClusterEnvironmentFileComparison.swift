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
        /// when only the site sets it.
        public var profileField: String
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
    /// Where the replaced file's old bytes are kept (`replace` / `replaced`).
    public var previousFile: String?

    public init(
        state: State, disposition: Disposition? = nil, path: String,
        installedSHA256: String? = nil, renderSHA256: String? = nil,
        onlyOnSite: [Variable] = [], onlyInProfile: [Variable] = [],
        changed: [ChangedVariable] = [], uncomparedLineCount: Int = 0,
        detail: String? = nil, previousFile: String? = nil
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
        self.previousFile = previousFile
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
    public var differenceLines: [String] {
        guard state == .differs else { return [] }
        var lines: [String] = []
        if let installedSHA256 { lines.append("  installed sha256 \(installedSHA256)") }
        if let renderSHA256 { lines.append("  render    sha256 \(renderSHA256)") }
        if !onlyOnSite.isEmpty {
            lines.append("  set on the site, not declared by the profile (\(onlyOnSite.count)):")
            for variable in onlyOnSite {
                let how = variable.profileField == ClusterEnvironmentRenderer.extraExportsField
                    ? "declare it in \(variable.profileField)"
                    : "declare it as \(variable.profileField)"
                lines.append("    \(variable.name)=\(variable.value) — \(how)")
            }
        }
        if !onlyInProfile.isEmpty {
            lines.append(
                "  set by the profile's render, not on the site (\(onlyInProfile.count)):")
            for variable in onlyInProfile {
                lines.append(
                    "    \(variable.name)=\(variable.value) (\(variable.profileField))")
            }
        }
        if !changed.isEmpty {
            lines.append("  set by both, with different values (\(changed.count)):")
            for variable in changed {
                lines.append(
                    "    \(variable.name): site \(variable.siteValue), profile "
                        + "\(variable.profileValue) (\(variable.profileField))")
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
            return "the environment file \(path) is identical to the profile's render, "
                + "so nothing will be installed"
        case .differs:
            if disposition == .replace {
                return "the environment file \(path) differs from the profile's render "
                    + "(\(differenceCounts)) and will be REPLACED with it"
                    + (previousFile.map { "; the old file will be kept as \($0)" } ?? "")
            }
            return "the environment file \(path) differs from the profile's render "
                + "(\(differenceCounts)) and will be KEPT, so the profile's values will "
                + "not be installed; plan with --replace-env-file to replace it"
        case .unknown:
            return "the environment file \(path) could not be compared with the "
                + "profile's render (\(detail ?? "not read")); if one is installed it "
                + "will be kept"
        case .notCompared:
            return "the environment file \(path) is not compared with the profile "
                + "(\(detail ?? "no render")); if one is installed it will be kept"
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
        // Every variable already agrees (the profile has been brought up to
        // the site): what is left differs in comments or spacing only, so the
        // one remaining step is the replacement, and it changes no value.
        if differingVariableNames.isEmpty, uncomparedLineCount == 0 {
            return "Every variable agrees, so replacing the file with the profile's "
                + "render changes no value: run \(replace), review it, and apply that "
                + "plan (the old file is kept beside it)."
        }
        return "To make them agree, either declare the site's variables in the profile "
            + "(the `environmentFile` block names the field for each, and "
            + "\(ClusterEnvironmentRenderer.extraExportsField) takes the rest), or run "
            + "\(replace), review the difference, and apply that plan to replace the "
            + "file with the profile's render (the old file is kept beside it)."
    }

    /// The advisory a kept or drifted file raises: `<code>: <what was found>.
    /// <the repairs>`. Nil unless the file differs.
    public func advisory(code: ClusterEnvironmentFileAdvisory, siteID: String) -> String? {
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
        return "\(code.rawValue): \(found) (\(differingVariablesSentence)). "
            + repairs(siteID: siteID)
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
        // `isNewline`, not "\n": a CRLF pair is ONE Character in Swift, and a
        // file saved with Windows line ends must still be read line by line.
        for rawLine in text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") { continue }
            guard let assignment = assignment(fromLine: line) else {
                parsed.uncomparedLineCount += 1
                continue
            }
            if parsed.assignments[assignment.name] == nil { parsed.order.append(assignment.name) }
            parsed.assignments[assignment.name] = assignment
        }
        return parsed
    }

    static func assignment(fromLine line: String) -> Assignment? {
        guard line.hasPrefix("export"),
            let afterKeyword = line.dropFirst("export".count).first,
            afterKeyword == " " || afterKeyword == "\t"
        else { return nil }
        let rest = line.dropFirst("export".count).drop { $0 == " " || $0 == "\t" }
        guard let equals = rest.firstIndex(of: "=") else { return nil }
        let name = String(rest[rest.startIndex..<equals])
        guard ClusterEnvironmentRenderer.isShellVariableName(name) else { return nil }
        let raw = String(rest[rest.index(after: equals)...])
        if raw.isEmpty {
            return Assignment(name: name, raw: raw, text: "", quoting: .bare)
        }
        // The value is read to its REAL end, and the line is a plain export
        // only when nothing follows it. "Begins and ends with a quote" is not
        // that test: `export A="x" B_TOKEN="…"` begins and ends with one, and
        // would be shown as A's value, secret included.
        let characters = Array(raw)
        switch characters[0] {
        case "'":
            // Nothing is special inside single quotes: a piece ends at the
            // next one. The only continuation read is `'\''`, the way a single
            // quote is written inside such a value (the renderer writes it so).
            var text = ""
            var start = 1
            while true {
                guard let close = characters[start...].firstIndex(of: "'") else { return nil }
                text += String(characters[start..<close])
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
                name: name, raw: raw, text: String(characters[1..<close]), quoting: .double)
        default:
            // A bare word: no whitespace (so no second word and no trailing
            // comment), nothing that ends or joins a command, and no quote
            // (a word glued from quoted and unquoted pieces is not read here).
            guard !characters.contains(where: { $0.isWhitespace || notInABareWord.contains($0) })
            else { return nil }
            return Assignment(name: name, raw: raw, text: raw, quoting: .bare)
        }
    }

    /// What a bare (unquoted) value cannot hold and still be one plain value.
    static let notInABareWord: Set<Character> = [
        ";", "&", "|", "<", ">", "(", ")", "#", "\"", "'", "`",
    ]

    /// The index of the quote that closes a double-quoted string whose first
    /// character is at `start`; nil when it does not close on this line.
    ///
    /// Inside double quotes a backslash escapes the next character, and
    /// `$(…)`, `${…}`, and backquotes open a region with quoting of its own —
    /// the render's own `"$(cat "$HOME/.steerlab-token")"` has two quotes
    /// inside it that close nothing.
    static func endOfDoubleQuoted(_ characters: [Character], from start: Int) -> Int? {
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
    static func endOfSubstitution(
        _ characters: [Character], from start: Int, open: Character, close: Character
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
                if character == open {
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
    static func endOfBackquoted(_ characters: [Character], from start: Int) -> Int? {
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

    /// Whether two assignments give the variable the same value.
    ///
    /// Written the same way, they do. Otherwise the text inside the quotes
    /// must match, and the quoting must mean the same thing: single quotes
    /// against double (or none) only matters when the text holds something a
    /// shell would expand or unescape.
    static func sameValue(_ lhs: Assignment, _ rhs: Assignment) -> Bool {
        if lhs.raw == rhs.raw { return true }
        guard lhs.text == rhs.text else { return false }
        let special = lhs.text.contains { "$`\\\"'".contains($0) }
        if !special { return true }
        return (lhs.quoting == .single) == (rhs.quoting == .single)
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

        func field(_ name: String) -> String {
            ClusterEnvironmentRenderer.declaringField(forVariable: name)
                ?? ClusterEnvironmentRenderer.extraExportsField
        }
        func shown(_ assignment: Assignment, masked: Bool) -> String {
            masked ? ClusterEnvironmentFileReport.maskedValue : assignment.raw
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
                        profileField: field(name)))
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
    case absent
    case present(text: String, sha256: String)
    /// The file, or its digest, could not be read; nothing is concluded.
    case unknown(reason: String)
    case notApplicable
}

extension ClusterEnvironmentFileComparison {

    static let stateMarker = "STEERLAB_ENV_FILE_STATE="
    static let digestMarker = "STEERLAB_ENV_FILE_SHA256="
    static let beginMarker = "STEERLAB_ENV_FILE_BEGIN"
    static let endMarker = "STEERLAB_ENV_FILE_END"

    /// The remote command that reads the installed file: its state, its
    /// SHA-256 (by the same tools, in the same order, as `bootstrap.sh`'s
    /// `env_file_digest`, so the digest a plan records is the digest the
    /// script will check), then its text between two markers.
    ///
    /// Read-only. `envFile` is passed through `shellQuoted`, which leaves a
    /// leading `~` and a `$HOME` live for the remote shell to expand.
    ///
    /// ONE LINE, on purpose. It travels as a single quoted argument to
    /// `bash -lc` through whatever the account's login shell is, and a login
    /// shell of the csh family refuses a quoted string that spans lines.
    static func readCommand(envFile: String) -> String {
        let file = ClusterProvisioner.shellQuoted(envFile)
        let digest = [
            "if command -v sha256sum >/dev/null 2>&1; "
                + "then d=$(sha256sum \"$f\" 2>/dev/null | awk '{print $1}')",
            "elif command -v shasum >/dev/null 2>&1; "
                + "then d=$(shasum -a 256 \"$f\" 2>/dev/null | awk '{print $1}')",
            "elif command -v openssl >/dev/null 2>&1; "
                + "then d=$(openssl dgst -sha256 \"$f\" 2>/dev/null | awk '{print $NF}')",
            "fi",
        ].joined(separator: "; ")
        let present = [
            "printf '\(stateMarker)present\\n'",
            "d=''",
            digest,
            "printf '\(digestMarker)%s\\n' \"$d\"",
            "printf '\(beginMarker)\\n'",
            "cat \"$f\"",
            "printf '\\n\(endMarker)\\n'",
        ].joined(separator: "; ")
        return "f=\(file); if [ -f \"$f\" ] && [ -r \"$f\" ]; then \(present); "
            + "elif [ -e \"$f\" ]; then printf '\(stateMarker)unreadable\\n'; "
            + "else printf '\(stateMarker)absent\\n'; fi"
    }

    /// Read the answer to `readCommand`.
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
                        + "(exit \(result.exitCode))")
        }
        switch state {
        case "absent":
            return .absent
        case "present":
            guard let digest = value(digestMarker)?.lowercased(),
                digest.count == 64, digest.allSatisfy(\.isHexDigit)
            else {
                return .unknown(
                    reason: "\(envFile) exists, but the site has no sha256 tool "
                        + "(sha256sum, shasum, or openssl) to identify it with")
            }
            guard let begin = result.lines.firstIndex(of: beginMarker),
                let end = result.lines.lastIndex(of: endMarker), end > begin
            else {
                return .unknown(reason: "the read of \(envFile) was cut short")
            }
            var body = Array(result.lines[(begin + 1)..<end])
            // The command prints one newline before the end marker, so a file
            // that ends in a newline arrives with one empty line too many.
            if body.last == "" { body.removeLast() }
            return .present(text: body.joined(separator: "\n") + "\n", sha256: digest)
        default:
            return .unknown(reason: "\(envFile) exists but is not a readable regular file")
        }
    }
}
