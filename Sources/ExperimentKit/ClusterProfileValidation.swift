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
        let fill: (String) -> String = {
            $0.replacingOccurrences(of: "--site <id>", with: "--site \(siteID)")
        }
        copy.repairAction = repairAction.map(fill)
        copy.repairRoute = repairRoute.map(fill)
        return copy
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
/// machine form. Only what this client reads is declared; the report also
/// carries the profile and the counts.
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

    /// Find and decode the report among the lines a login shell printed.
    ///
    /// The command runs under `bash -lc`, so a site's login banner or a module
    /// message can come before the document, and a shell's parting line after
    /// it. The engine prints the document indented, on lines of its own: it
    /// begins at the first line that is `{` and ends at the last that is `}`.
    /// A document on one line is read too. Returns the report and which lines
    /// held it, or nil when no line run decodes as one.
    public static func find(
        inLines lines: [String]
    ) -> (report: ProfileValidateReport, lines: Range<Int>)? {
        let trimmed = lines.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        if let start = trimmed.firstIndex(of: "{"), let end = trimmed.lastIndex(of: "}"),
            start < end,
            let report = decode(lines[start...end].joined(separator: "\n"))
        {
            return (report, start..<(end + 1))
        }
        for index in trimmed.indices.reversed()
        where trimmed[index].hasPrefix("{") && trimmed[index].hasSuffix("}") {
            if let report = decode(trimmed[index]) { return (report, index..<(index + 1)) }
        }
        return nil
    }

    private static func decode(_ text: String) -> ProfileValidateReport? {
        try? JSONDecoder().decode(ProfileValidateReport.self, from: Data(text.utf8))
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
            // was; only the document itself is put into words.
            displayLines =
                Array(outputLines[..<found.lines.lowerBound])
                + found.report.textLines
                + Array(outputLines[found.lines.upperBound...])
        } else {
            source = .textLines
            findings = outputLines.compactMap(Self.finding(fromTextLine:))
            displayLines = outputLines
        }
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
        // Past the status word and the spaces after it.
        let trimmed = line.trimmingCharacters(in: .whitespaces)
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

    /// The finding for a validation that ended without a failure of its own
    /// to point at: the command did not run to a report. This is the client's
    /// own finding, so its repair is written here. `--site <id>` is filled in
    /// where the finding is reported (`addressed(toSite:)`).
    static func didNotReport(
        exitCode: Int32, outputLines: [String]
    ) -> ClusterProfileValidationFinding {
        let tail = outputLines
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .suffix(3)
        var message = "profile validate exited \(exitCode) and reported no failed check"
        if !tail.isEmpty {
            message += "; its output ended: " + tail.joined(separator: " | ")
        }
        return ClusterProfileValidationFinding(
            code: didNotReportCode, severity: .failure, message: message,
            repairAction: "Run `steerlab-cli cluster status --site <id>` and repair the "
                + "first layer it reports as not ready (authentication, deployed "
                + "code, or bootstrap), then run `steerlab-cli cluster validate "
                + "--site <id>` again.")
    }

    static let didNotReportCode = "profileValidateDidNotReport"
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
        /// check name.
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
        advisories =
            (advisories ?? [])
            + ClusterProfileValidationFinding.advisorySentences(findings)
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
