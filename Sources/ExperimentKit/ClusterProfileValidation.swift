import Foundation

// =============================================================================
// What the engine's profile validation found, carried whole (public issue #19).
//
// `cluster validate` used to answer "passed with 5 warning(s)", the layer
// `profileValidation: warn (5)`, and nothing else. The engine had named each
// warning; this client classified the lines and kept the count. An agent
// following the machine contract could not learn what the warnings were, and
// nothing anywhere said what to do about them.
//
// The engine now sends a repair with every check that does not pass
// (`steerlab-server profile validate --json`), and this file carries each
// finding from that report to every envelope that reports the layer: the
// check's name as the code, what it found, and the repair.
//
// Two rules hold throughout:
//
//   * A repair is the engine's or it is absent. The engine words each repair
//     beside the test it answers; this client never guesses one for a check
//     it did not make. An engine that sends none (one older than repairs, or
//     one whose report had to be read from its text lines) yields findings
//     with no `repairAction`, and the message says so.
//   * The one finding this client makes itself is that the validation could
//     not be read at all. That one has a repair written here, because the
//     client is the one that knows what it tried.
// =============================================================================

// MARK: - Finding

/// One check of `steerlab-server profile validate` that did not pass.
public struct ClusterProfileValidationFinding: Sendable, Equatable {

    public enum Severity: String, Sendable, Equatable {
        /// The validation passed, and this is something to know.
        case warning
        /// The validation did not pass because of this.
        case failure

        /// The status word the engine prints for it.
        var engineStatus: String {
            switch self {
            case .warning: "WARN"
            case .failure: "FAIL"
            }
        }
    }

    /// The engine's check name, for example `slurm:gres`. It is the code an
    /// agent matches on.
    public var code: String
    public var severity: Severity
    /// What the check found, in the engine's words.
    public var message: String
    /// The repair, whole: a sentence that can be carried out as it is
    /// written. Nil when the engine sent none.
    public var repairAction: String?
    /// The ending `repairAction` shares with every other repair that changes a
    /// site-profile field: how the change reaches the site. The engine marks
    /// it so that a reader printing several repairs can print it once.
    public var repairRoute: String?
    /// The path the check is about, where it is about one.
    public var path: String?

    public init(
        code: String, severity: Severity, message: String,
        repairAction: String? = nil, repairRoute: String? = nil, path: String? = nil
    ) {
        self.code = code
        self.severity = severity
        self.message = message
        self.repairAction = repairAction
        self.repairRoute = repairRoute
        self.path = path
    }

    /// The engine's own text line for this check: `FAIL name: message`.
    public var engineLine: String {
        "\(severity.engineStatus) \(code): \(message)"
    }

    /// The repair without the shared ending, for a reader that prints the
    /// ending once after the findings. The whole repair when it has no such
    /// ending.
    public var repairBeforeRoute: String? {
        guard let repairAction else { return nil }
        guard let repairRoute, !repairRoute.isEmpty, repairAction.hasSuffix(repairRoute)
        else { return repairAction }
        return String(repairAction.dropLast(repairRoute.count))
            .trimmingCharacters(in: .whitespaces)
    }

    /// The route, when the repair really ends with it.
    var routeToPrintOnce: String? {
        guard let repairAction, let repairRoute, !repairRoute.isEmpty,
            repairAction.hasSuffix(repairRoute)
        else { return nil }
        return repairRoute
    }

    /// The same finding with the engine's `--site <id>` placeholder filled in.
    /// The engine does not know which saved site it is; this client does, and
    /// a command that names the site can be run as it is printed.
    public func addressed(toSite siteID: String?) -> ClusterProfileValidationFinding {
        guard let siteID, !siteID.isEmpty else { return self }
        var copy = self
        let fill: (String) -> String = { Self.fillSite($0, siteID: siteID) }
        copy.repairAction = repairAction.map(fill)
        copy.repairRoute = repairRoute.map(fill)
        return copy
    }

    /// One string with the placeholder filled in.
    static func fillSite(_ text: String, siteID: String) -> String {
        text.replacingOccurrences(of: "--site <id>", with: "--site \(siteID)")
    }

    /// One sentence for a person: which check, what it found, and the repair
    /// (without the shared ending, which `advisorySentences` adds once).
    var advisorySentence: String {
        var sentence = "profile validation \(severity.rawValue), \(code): \(message)"
        if let repair = repairBeforeRoute, !repair.isEmpty {
            sentence += " — repair: \(repair)"
        }
        return sentence
    }

    /// Said once after findings that carry no repair, wherever they are
    /// reported. A repair is the engine's or it is absent, and an engine
    /// older than repairs sends none; this client does not make one up.
    static let noRepairsNote =
        "These profile-validation findings carry no repair: the engine on this "
        + "site names none, and a current engine names one for each."

    /// The sentences to print for a set of findings: one for each, then each
    /// shared route once.
    static func advisorySentences(_ findings: [ClusterProfileValidationFinding]) -> [String] {
        var sentences = findings.map(\.advisorySentence)
        var routes: [String] = []
        for route in findings.compactMap(\.routeToPrintOnce) where !routes.contains(route) {
            routes.append(route)
        }
        sentences += routes
        return sentences
    }
}

// MARK: - The engine's report

/// `steerlab-server profile validate --json`: the engine's validation in its
/// machine form. Only the checks are kept. The report's other top-level
/// keys (the profile, the two counts, and the `ok` flag) must be present for
/// a decoded object to be taken for the report, and are not otherwise read.
public struct ProfileValidateReport: Decodable, Sendable, Equatable {

    public struct Check: Decodable, Sendable, Equatable {
        public var name: String
        /// `ok`, `warn`, or `fail`.
        public var status: String
        public var message: String
        public var path: String?
        /// Present on a check that did not pass, from an engine that words
        /// repairs. Absent from an older one.
        public var repair: String?
        public var repairRoute: String?

        /// The finding this check is, or nil when it passed. A status this
        /// client does not know is reported as a warning rather than dropped:
        /// it is something the engine said that was not "ok".
        var finding: ClusterProfileValidationFinding? {
            let severity: ClusterProfileValidationFinding.Severity
            switch status.lowercased() {
            case "ok": return nil
            case "fail": severity = .failure
            default: severity = .warning
            }
            let repairText = repair?.trimmingCharacters(in: .whitespacesAndNewlines)
            return ClusterProfileValidationFinding(
                code: name, severity: severity, message: message,
                repairAction: (repairText?.isEmpty ?? true) ? nil : repairText,
                repairRoute: repairRoute, path: path)
        }
    }

    public var checks: [Check]

    public var findings: [ClusterProfileValidationFinding] { checks.compactMap(\.finding) }

    /// Where the report was found among a shell's lines.
    public struct Located: Sendable, Equatable {
        public var report: ProfileValidateReport
        /// The run of lines that held the document, first to last.
        public var lines: Range<Int>
        /// Lines inside that run that are not the document's: something else
        /// printed while the engine was printing. They are kept, so that a
        /// transcript still shows everything the shell said.
        public var interleaved: [String]
    }

    /// Find and decode the report among the lines a login shell printed.
    ///
    /// The command runs under `bash -lc`, so a site's login banner or a module
    /// message can come before the document, a shell's parting line after it,
    /// and a line from another stream among its lines. The engine prints the
    /// document indented, on lines of its own, between a line that is `{` and
    /// a line that is `}`.
    ///
    /// The first `{` line and the last `}` line are not assumed to be the
    /// document's: a banner can be either. A line that is `{` is tried as the
    /// start against a later line that is `}`, and a run that decodes as a
    /// report is one. Only a report's own two braces can: a run that starts
    /// or ends anywhere else is not JSON, or is an object without the
    /// report's own top-level keys (see `init(from:)`), which is what keeps a
    /// banner that prints some other object with a `checks` key from being
    /// taken for the report.
    ///
    /// The LAST run that decodes is the report: the engine prints after the
    /// login shell's banner, so the latest start is tried first, against the
    /// nearest end first, and against the ends at its own indentation before
    /// the others (a document's two braces are printed at one indentation).
    ///
    /// A document on one line is read too, and when both forms are found the
    /// later one is the report.
    ///
    /// When no run decodes as it stands, each is tried once more without the
    /// lines in it that begin in the first column. Every line of the document
    /// between its two braces is indented, and a line from the shell that
    /// landed among them usually is not; such lines are returned as
    /// `interleaved`.
    ///
    /// The work is bounded. A pair is tried only when a line between its two
    /// braces names the report's `checks` key (and, in the second pass, when
    /// there is a foreign line to set aside), which costs nothing to test.
    /// The pairs that are tried, and the text handed to the decoder, are
    /// capped (`triedPairLimit`, `decodedByteLimit`), so that a banner of
    /// thousands of brace lines costs a fraction of a second where it used
    /// to cost a minute. Past either cap the search stops and nothing is
    /// found. The caller then treats the output as unreadable, which is
    /// never a pass.
    ///
    /// Returns nil when nothing decodes: a document cut short, or one that
    /// something was written into.
    public static func find(inLines lines: [String]) -> Located? {
        let trimmed = lines.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        let starts = trimmed.indices.filter { trimmed[$0] == "{" }
        let ends = trimmed.indices.filter { trimmed[$0] == "}" }

        // For each line, the first line at or after it that names the
        // report's `checks` key, and the first that begins in the first
        // column; `lines.count` when there is none. And the size of every
        // run of lines, from a running total.
        var nextChecksLine = [Int](repeating: lines.count, count: lines.count + 1)
        var nextForeignLine = [Int](repeating: lines.count, count: lines.count + 1)
        for index in lines.indices.reversed() {
            nextChecksLine[index] =
                lines[index].contains("\"checks\"") ? index : nextChecksLine[index + 1]
            nextForeignLine[index] =
                isIndented(lines[index]) ? nextForeignLine[index + 1] : index
        }
        var bytesBefore = [0]
        bytesBefore.reserveCapacity(lines.count + 1)
        for line in lines { bytesBefore.append((bytesBefore.last ?? 0) + line.utf8.count + 1) }

        var triedPairs = 0
        var decodedBytes = 0
        /// Whether one more run of this size may be handed to the decoder.
        func mayTry(bytes: Int) -> Bool {
            guard triedPairs < triedPairLimit, decodedBytes + bytes <= decodedByteLimit
            else { return false }
            triedPairs += 1
            decodedBytes += bytes
            return true
        }
        /// The position in `ends` of the first end after `line`.
        func firstEnd(after line: Int) -> Int {
            var low = 0
            var high = ends.count
            while low < high {
                let middle = (low + high) / 2
                if ends[middle] > line { high = middle } else { low = middle + 1 }
            }
            return low
        }

        /// The white space a line begins with. A document's closing brace is
        /// printed at its opening brace's indentation, and the braces inside
        /// it are printed deeper.
        func indentation(_ index: Int) -> Substring {
            lines[index].prefix { $0 == " " || $0 == "\t" }
        }
        let endIndentations = ends.map(indentation)
        // The ends are tried in two rounds for each start: the ones at the
        // start's own indentation first, then the others, each nearest
        // first. For a real report the first one tried is its own closing
        // brace, so its bytes are counted against the cap once and a report
        // up to the cap is read. Tried nearest first alone, the one inner
        // `}` line a report holds came first, and the report was counted
        // twice.
        let rounds = [true, false]

        // 1. The document as it stands: latest start first, nearest end first.
        var whole: Located?
        search: for start in starts.reversed() {
            let checksLine = nextChecksLine[start + 1]
            guard checksLine < lines.count else { continue }
            let own = indentation(start)
            for atOwnIndentation in rounds {
                for position in firstEnd(after: checksLine)..<ends.count
                where (endIndentations[position] == own) == atOwnIndentation {
                    let end = ends[position]
                    guard mayTry(bytes: bytesBefore[end + 1] - bytesBefore[start]) else {
                        break search
                    }
                    if let report = decode(lines[start...end].joined(separator: "\n")) {
                        whole = Located(
                            report: report, lines: start..<(end + 1), interleaved: [])
                        break search
                    }
                }
            }
        }

        // 2. A document on one line, latest first. One that begins before
        //    the run already found is not the last, and is not looked for.
        var oneLine: Located?
        for index in trimmed.indices.reversed() {
            if let whole, index < whole.lines.lowerBound { break }
            let line = trimmed[index]
            guard line.count > 1, line.hasPrefix("{"), line.hasSuffix("}"),
                line.contains("\"checks\"")
            else { continue }
            guard mayTry(bytes: line.utf8.count) else { break }
            if let report = decode(line) {
                oneLine = Located(report: report, lines: index..<(index + 1), interleaved: [])
                break
            }
        }
        if let oneLine, oneLine.lines.lowerBound > (whole?.lines.lowerBound ?? -1) {
            return oneLine
        }
        if let whole { return whole }

        // 3. The document with the shell's lines set aside: a run that holds
        //    a line in the first column, tried without such lines.
        for start in starts.reversed() {
            let checksLine = nextChecksLine[start + 1]
            let foreignLine = nextForeignLine[start + 1]
            guard checksLine < lines.count, foreignLine < lines.count else { continue }
            let own = indentation(start)
            for atOwnIndentation in rounds {
                for position in firstEnd(after: max(checksLine, foreignLine))..<ends.count
                where (endIndentations[position] == own) == atOwnIndentation {
                    let end = ends[position]
                    guard mayTry(bytes: bytesBefore[end + 1] - bytesBefore[start]) else {
                        return nil
                    }
                    let inside = lines[(start + 1)..<end]
                    let foreign = inside.filter { !Self.isIndented($0) }
                    let kept =
                        [lines[start]] + inside.filter(Self.isIndented) + [lines[end]]
                    if let report = decode(kept.joined(separator: "\n")) {
                        return Located(
                            report: report, lines: start..<(end + 1), interleaved: foreign)
                    }
                }
            }
        }
        return nil
    }

    /// The most start-and-end pairs `find` hands to the decoder. A report
    /// among a login shell's lines is found within a few dozen.
    static let triedPairLimit = 2_000

    /// The most text, in bytes, `find` hands to the decoder in all. A report
    /// is a few tens of kilobytes, and it is counted once, so a report alone
    /// in the output is read up to this size.
    static let decodedByteLimit = 8_000_000

    private static func isIndented(_ line: String) -> Bool {
        line.first == " " || line.first == "\t"
    }

    private static func decode(_ text: String) -> ProfileValidateReport? {
        try? JSONDecoder().decode(ProfileValidateReport.self, from: Data(text.utf8))
    }

    /// The keys the engine's report has at its top level
    /// (`validate_profile` in `Server/steerlab_server/api/profile.py`).
    private enum ReportKey: String, CodingKey {
        case checks, failures, warnings, ok, profile
    }

    /// Any key: `profile` must be an object, and what it holds is not read.
    private struct AnyKey: CodingKey {
        var stringValue: String
        var intValue: Int? { nil }
        init?(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { nil }
    }

    /// A decoded object is the report only when it has the report's OWN
    /// top-level keys, each of its own kind: the list of `checks`, the two
    /// counts, the `ok` flag, and the `profile` object. Every engine that
    /// answers `--json` prints all five. An object that merely has a
    /// `checks` key (a banner's `{"checks": [], "status": "ok"}`) is not
    /// one, and used to be read as a report with no findings: a pass.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: ReportKey.self)
        checks = try container.decode([Check].self, forKey: .checks)
        _ = try container.decode(Int.self, forKey: .failures)
        _ = try container.decode(Int.self, forKey: .warnings)
        _ = try container.decode(Bool.self, forKey: .ok)
        _ = try container.nestedContainer(keyedBy: AnyKey.self, forKey: .profile)
    }

    /// The report as the engine's own text form prints it (`cli.py`,
    /// `profile_validation_lines`): one `STATUS name: message` line for each
    /// check, the repair under a check that has one, each shared route once
    /// after the checks, and the two counts last. This is what a person reads
    /// in a transcript, where the indented document would bury the findings.
    public var textLines: [String] {
        var lines: [String] = []
        var routes: [String] = []
        for check in checks {
            let status = check.status.uppercased()
            let padded = status + String(repeating: " ", count: max(0, 4 - status.count))
            lines.append("\(padded) \(check.name): \(check.message)")
            guard let finding = check.finding, let repair = finding.repairBeforeRoute,
                !repair.isEmpty
            else { continue }
            lines.append("     repair: \(repair)")
            if let route = finding.routeToPrintOnce, !routes.contains(route) {
                routes.append(route)
            }
        }
        lines += routes
        let found = findings
        let failures = found.filter { $0.severity == .failure }.count
        lines.append("\(failures) failure(s), \(found.count - failures) warning(s)")
        return lines
    }
}

// MARK: - Reading one run

/// What one run of the remote validation said, however it had to be read.
struct ProfileValidationReading: Sendable, Equatable {

    enum Source: Sendable, Equatable {
        /// The engine's machine report was found and decoded.
        case report
        /// It was not, and the output was read as the engine's text lines:
        /// an engine that does not answer `--json`, or output that carried
        /// no readable document.
        case textLines
    }

    var source: Source
    var findings: [ClusterProfileValidationFinding]
    /// The lines to show a person and keep in the transcript.
    var displayLines: [String]

    init(outputLines: [String]) {
        if let found = ProfileValidateReport.find(inLines: outputLines) {
            source = .report
            findings = found.report.findings
            // Whatever the shell printed around the document stays where it
            // was, and what it printed among the document's lines is put
            // before it; only the document itself is put into words.
            displayLines =
                Array(outputLines[..<found.lines.lowerBound])
                + found.interleaved
                + found.report.textLines
                + Array(outputLines[found.lines.upperBound...])
        } else {
            source = .textLines
            findings = outputLines.compactMap(Self.finding(fromTextLine:))
            displayLines = outputLines
        }
    }

    /// Whether what the engine said about its checks was read WHOLE: its
    /// report decoded, or its text form was read to the count line that ends
    /// it (`N failure(s), M warning(s)`). When neither, what the validation
    /// found is not known, whatever the command's exit code was, and the
    /// caller must not call it a pass.
    ///
    /// A check line alone is not enough. Any output line whose first word is
    /// `OK` reads as one, so a banner's `OK ready` above a report that was
    /// cut short used to be a pass. An engine's text form always ends with
    /// the count line, so an engine older than the machine report is still
    /// read. (A `FAIL` line fails the validation with or without the count
    /// line: see `validate`.)
    var wasRead: Bool {
        switch source {
        case .report: return true
        case .textLines:
            return displayLines.contains(where: Self.isCountLine)
                && displayLines.contains { ProfileValidateLine.classify($0).kind != .other }
        }
    }

    /// The line that ends the engine's text form: `2 failure(s), 5 warning(s)`.
    /// With a carriage return after it too: a shell that was given a
    /// terminal ends every line with one.
    static func isCountLine(_ line: String) -> Bool {
        line.trimmingCharacters(in: .whitespacesAndNewlines).range(
            of: #"^[0-9]+ failure\(s\), [0-9]+ warning\(s\)$"#, options: .regularExpression)
            != nil
    }

    /// The same reading with the engine's `--site <id>` placeholder filled in,
    /// in the findings and in the lines a person reads. The wizard's list of
    /// checks and an operation's transcript are made from those lines, so a
    /// command printed there can be run as it is printed, as it can in an
    /// envelope.
    func addressed(toSite siteID: String?) -> ProfileValidationReading {
        guard let siteID, !siteID.isEmpty else { return self }
        var copy = self
        copy.findings = findings.map { $0.addressed(toSite: siteID) }
        copy.displayLines = displayLines.map {
            ClusterProfileValidationFinding.fillSite($0, siteID: siteID)
        }
        return copy
    }

    /// A finding from one of the engine's text lines, `WARN name: message`.
    /// The check's name is the code and the rest of its line is the message.
    /// No repair: a text line carries none, and none is made up here.
    static func finding(fromTextLine line: String) -> ClusterProfileValidationFinding? {
        let severity: ClusterProfileValidationFinding.Severity
        switch ProfileValidateLine.classify(line).kind {
        case .warn: severity = .warning
        case .fail: severity = .failure
        case .ok, .other: return nil
        }
        // Past the status word and the spaces after it. A carriage return at
        // the end of the line is not part of the message.
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        let afterStatus: Substring = trimmed.drop(while: { !$0.isWhitespace })
        let body: Substring = afterStatus.drop(while: { $0.isWhitespace })
        guard let separator = body.range(of: ": ") else {
            return ClusterProfileValidationFinding(
                code: "profileValidation", severity: severity, message: String(body))
        }
        return ClusterProfileValidationFinding(
            code: String(body[..<separator.lowerBound]), severity: severity,
            message: String(body[separator.upperBound...]))
    }

    /// Said after the count when findings came with no repair, so that a
    /// reader is not left wondering where the repairs went.
    var missingRepairNote: String? {
        guard !findings.isEmpty, findings.allSatisfy({ $0.repairAction == nil }) else {
            return nil
        }
        switch source {
        case .report:
            return "the engine on this site names no repairs; a current engine does"
        case .textLines:
            return "read from the engine's text lines, which carry no repairs"
        }
    }

    // MARK: The client's own findings
    //
    // Three things can be true of a run that the engine's checks do not say,
    // and each is this client's finding, with a repair written here because
    // the client is the one that knows what it ran. `--site <id>` is filled
    // in where a finding is reported (`addressed(toSite:)`). `readOnSite` is
    // the command that prints the engine's text form in a shell on the site:
    // one check to a line, with nothing for a banner to break.

    /// The command ended with an error and nothing it printed could be read:
    /// most often it never ran to a report (no session, no environment file,
    /// no engine), and sometimes the report was there and something was
    /// written into it. The message says only what is known, which is that it
    /// could not be read.
    static func didNotReport(
        exitCode: Int32, outputLines: [String], readOnSite: String
    ) -> ClusterProfileValidationFinding {
        ClusterProfileValidationFinding(
            code: didNotReportCode, severity: .failure,
            message: "profile validate exited \(exitCode), and "
                + unreadable(outputLines),
            repairAction: "Run `steerlab-cli cluster status --site <id>` and repair the "
                + "first layer it reports as not ready (authentication, deployed "
                + "code, or bootstrap), then run `steerlab-cli cluster validate "
                + "--site <id>` again. If every layer is ready and the answer is "
                + "the same, read the validation on the site itself: in a shell "
                + "there, run `\(readOnSite)`, which prints each check on a line "
                + "of its own (and, from a current engine, its repair under it).")
    }

    /// The command ended without an error, so the engine found no failed
    /// check, and nothing it printed could be read. That is not a pass: the
    /// engine may have named warnings, and which ones is not known. It is a
    /// warning, because the one thing that is known is that nothing failed.
    static func unreadableReport(
        outputLines: [String], readOnSite: String
    ) -> ClusterProfileValidationFinding {
        ClusterProfileValidationFinding(
            code: unreadableCode, severity: .warning,
            message: "profile validate exited 0, so no check failed, but "
                + unreadable(outputLines)
                + ", so its warnings, if it had any, are not known",
            repairAction: "Run `steerlab-cli cluster validate --site <id>` again. If "
                + "the answer is the same, something the site's login shell "
                + "prints is landing among the report's lines: read the "
                + "validation on the site itself, where each check is printed "
                + "on a line of its own (and, from a current engine, its repair "
                + "under it). In a shell there, run `\(readOnSite)`.")
    }

    /// The report was read and lists no failed check, and the command still
    /// ended with an error. The report is the engine's word on its checks, so
    /// no check is blamed; what ended the command is something else in that
    /// shell, and it is not a pass.
    static func exitedNonzero(
        exitCode: Int32, outputLines: [String], readOnSite: String
    ) -> ClusterProfileValidationFinding {
        var message = "profile validate exited \(exitCode), although the report it "
            + "printed lists no failed check"
        let tail = lastLines(outputLines)
        if !tail.isEmpty { message += "; its output ended: " + tail }
        return ClusterProfileValidationFinding(
            code: exitedNonzeroCode, severity: .failure, message: message,
            repairAction: "Run `steerlab-cli cluster validate --site <id>` again. If "
                + "the answer is the same, the error comes from something other "
                + "than the engine's checks in the shell the command runs in. In "
                + "a shell on the site, run `\(readOnSite); echo $?`: the number "
                + "on the last line is the command's exit code, and what is "
                + "printed between the last check and it is what to read.")
    }

    /// "its output could not be read as a report", with how the output ended,
    /// or that there was none.
    private static func unreadable(_ outputLines: [String]) -> String {
        let tail = lastLines(outputLines)
        return tail.isEmpty
            ? "it printed nothing"
            : "its output could not be read as a report (its output ended: \(tail))"
    }

    /// The last three lines that say anything, each cut to a length a person
    /// can read. A line of an error is short. A line of a report cut short is
    /// a whole repair, well over a thousand characters, and three of them in
    /// a message that is itself repeated in `advisories` buried the finding.
    private static func lastLines(_ outputLines: [String]) -> String {
        outputLines
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .suffix(3)
            .map { line in
                line.count > quotedLineLimit
                    ? String(line.prefix(quotedLineLimit)) + "…" : line
            }
            .joined(separator: " | ")
    }

    /// The most of one output line that a finding's message quotes.
    static let quotedLineLimit = 120

    static let didNotReportCode = "profileValidateDidNotReport"
    static let unreadableCode = "profileValidateUnreadable"
    static let exitedNonzeroCode = "profileValidateExitedNonzero"
}

// MARK: - Envelope projection

extension ClusterCLIEnvelope {

    /// One advisory with its parts as fields: which layer reported it, a code
    /// to match on, what was found, and the repair. `advisories` carries the
    /// same findings as sentences, which is what the text output prints.
    public struct Advisory: Encodable, Sendable, Equatable {
        /// The layer that reported it, as `layers` names it.
        public var layer: String
        /// Stable id. For a profile-validation finding it is the engine's
        /// check name; for an environment-file finding it is the advisory's
        /// own code, `environmentFileDrift` or `environmentFileKept`; for a
        /// forward behind which what answers is not this site's server it
        /// is `identityMismatch`.
        public var code: String
        /// `warning` or `failure`.
        public var severity: String
        /// What was found.
        public var message: String
        /// How to repair it, whole. Omitted when the engine sent none.
        public var repairAction: String?
        /// The path the finding is about, where it is about one.
        public var path: String?
    }

    /// The layer name a profile-validation finding is reported under.
    static let profileValidationLayer = "profileValidation"

    /// Name what the remote profile validation found (public issue #19).
    ///
    /// Every warning and every failure goes into `advisories` as a sentence
    /// and into `advisoryDetails` as fields. It is called wherever the
    /// `profileValidation` layer is reported, so the layer never again says
    /// `warn (5)` beside an empty list.
    public mutating func attach(
        validation: ClusterProfileValidationObservation, siteID: String?
    ) {
        let findings = validation.findings.map { $0.addressed(toSite: siteID) }
        guard !findings.isEmpty else { return }
        var sentences = ClusterProfileValidationFinding.advisorySentences(findings)
        // Findings with no repair at all came from an engine that names
        // none. Said here, on every verb that reports the layer, so that a
        // reader of any of them knows where the repairs went.
        if findings.allSatisfy({ $0.repairAction == nil }) {
            sentences.append(ClusterProfileValidationFinding.noRepairsNote)
        }
        advisories = (advisories ?? []) + sentences
        advisoryDetails =
            (advisoryDetails ?? [])
            + findings.map { finding in
                Advisory(
                    layer: Self.profileValidationLayer, code: finding.code,
                    severity: finding.severity.rawValue, message: finding.message,
                    repairAction: finding.repairAction, path: finding.path)
            }
    }
}
