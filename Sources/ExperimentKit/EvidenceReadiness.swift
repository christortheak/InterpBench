import Foundation

/// Whether a run's verified evidence archive is ready, as the engine's
/// record of the run says it (`evidenceReadiness`, beside `evidenceBundle`).
///
/// The engine's rule is one sentence: `evidenceBundle` is on a job's record
/// if, and only if, a verified archive of the run is ready. A repair that
/// could not make a corrected archive, or a run its own parts contradict,
/// leaves no `evidenceBundle`, and says why here, with the files concerned
/// and the repair. The archive the record named before is kept on the
/// server, apart (`withheld`), for a deliberate look; it is never imported
/// as the run's evidence.
///
/// A record with no `evidenceReadiness` was never examined, and reads as it
/// always did. A state this app does not know is not ready: nothing is
/// imported on a word it cannot read.
public struct EvidenceReadiness: Codable, Sendable, Equatable {
    public struct Repair: Codable, Sendable, Equatable {
        /// `wait`, `packageOnServer`, or `inspectFiles`.
        public var action: String?
        public var message: String?
        public var command: String?

        public init(action: String? = nil, message: String? = nil, command: String? = nil) {
            self.action = action
            self.message = message
            self.command = command
        }
    }

    /// `ready`, `retrying`, `incomplete`, or `unconfirmed`.
    public var state: String
    public var reason: String?
    public var repair: Repair?
    /// Relative to the run directory.
    public var affectedFiles: [String]?
    /// The archive a `ready` account speaks for, and its digest. They are
    /// one fact: `offer(jobResult:)` reads them together.
    public var bundlePath: String?
    public var bundleSha256: String?

    /// An archive, by its path and its digest, as a note names one.
    public struct Pair: Codable, Sendable, Equatable {
        public var bundlePath: String?
        public var bundleSha256: String?

        public init(bundlePath: String? = nil, bundleSha256: String? = nil) {
            self.bundlePath = bundlePath
            self.bundleSha256 = bundleSha256
        }
    }

    /// `discrepancy`: the server's run directory no longer holds what the
    /// verified archive holds. The archive stays the run's evidence.
    public struct Discrepancy: Codable, Sendable, Equatable {
        public var affectedFiles: [String]
        public var affectedFilesTruncated: Bool
        public var reason: String?
    }

    /// `departsFromVerified`: the archive is a later one of the run that
    /// lacks, or holds with other bytes, files an earlier verified archive
    /// held. The lists are capped as the record caps them; the counts are
    /// whole.
    public struct Departure: Codable, Sendable, Equatable {
        public var earlier: Pair?
        public var missing: [String]
        public var changed: [String]
        public var missingCount: Int
        public var changedCount: Int
        public var truncated: Bool
    }

    /// `replacementNotCompared`: the archive at the recorded path was put
    /// in place of the one the record named, and could not be compared
    /// with it.
    public struct Uncompared: Codable, Sendable, Equatable {
        public var recorded: Pair?
        public var reason: String?
    }

    /// The notes below are read from a job's record
    /// (`of(jobResult:)`), and are not part of this type's own coding: a
    /// listing's account carries none, and a note this reader cannot read
    /// is not a reason to lose the account.
    private enum CodingKeys: String, CodingKey {
        case state, reason, repair, affectedFiles, bundlePath, bundleSha256
    }

    public var discrepancy: Discrepancy?
    public var departsFromVerified: Departure?
    /// `acceptedAsItStands`: a person took the run as it stands in this
    /// archive.
    public var acceptedAsItStands: Pair?
    public var replacementNotCompared: Uncompared?

    public init(
        state: String, reason: String? = nil, repair: Repair? = nil,
        affectedFiles: [String]? = nil, bundlePath: String? = nil,
        bundleSha256: String? = nil
    ) {
        self.state = state
        self.reason = reason
        self.repair = repair
        self.affectedFiles = affectedFiles
        self.bundlePath = bundlePath
        self.bundleSha256 = bundleSha256
    }

    public var isReady: Bool { state == "ready" }

    /// What to tell the researcher in place of an import: that the evidence
    /// is not ready, why, and the repair. Never a suggestion to submit the
    /// study again.
    public func notReadySentence(run: String) -> String {
        let lead: String
        switch state {
        case "retrying":
            lead = "The evidence of \(run) is not ready yet"
        case "unconfirmed":
            lead = "The evidence of \(run) is not confirmed"
        default:
            lead = "The evidence of \(run) is not ready"
        }
        var sentence = lead
        if let reason, !reason.isEmpty { sentence += ": \(reason)" }
        if !sentence.hasSuffix(".") { sentence += "." }
        if let message = repair?.message, !message.isEmpty {
            sentence += " \(message)"
        }
        return sentence
    }

    /// The readiness in a job's result payload, wherever the run's result
    /// sits in it (`result`, `result.runResult`, or `result.result`,
    /// outermost first, as the engine reads it); nil when the record
    /// carries none.
    public static func of(jobResult result: [String: JSONValue]?) -> EvidenceReadiness? {
        guard let result else { return nil }
        for path in [[], ["runResult"], ["result"]] as [[String]] {
            var place: [String: JSONValue] = result
            var found = true
            for key in path {
                guard case .object(let inner)? = place[key] else {
                    found = false
                    break
                }
                place = inner
            }
            guard found, case .object(let said)? = place["evidenceReadiness"] else { continue }
            return EvidenceReadiness(said)
        }
        return nil
    }

    init(_ said: [String: JSONValue]) {
        func string(_ value: JSONValue?) -> String? {
            if case .string(let string)? = value { return string }
            return nil
        }
        // A readiness with no state it can be read by is not ready.
        state = string(said["state"]) ?? "unreadable"
        reason = string(said["reason"])
        if case .object(let repair)? = said["repair"] {
            self.repair = Repair(
                action: string(repair["action"]), message: string(repair["message"]),
                command: string(repair["command"]))
        }
        if case .array(let files)? = said["affectedFiles"] {
            affectedFiles = files.compactMap { string($0) }
        }
        bundlePath = string(said["bundlePath"])
        bundleSha256 = string(said["bundleSha256"])
        func strings(_ value: JSONValue?) -> [String] {
            guard case .array(let items)? = value else { return [] }
            return items.compactMap { item in
                if case .string(let one) = item, !one.isEmpty { return one }
                return nil
            }
        }
        func count(_ value: JSONValue?, _ fallback: Int) -> Int {
            if case .number(let number)? = value, number >= 0, number < 1e15,
                number == number.rounded() {
                return Int(number)
            }
            return fallback
        }
        func flag(_ value: JSONValue?) -> Bool {
            if case .bool(let flag)? = value { return flag }
            return false
        }
        func pair(_ value: JSONValue?) -> Pair? {
            guard case .object(let pair)? = value else { return nil }
            return Pair(bundlePath: string(pair["bundlePath"]),
                        bundleSha256: string(pair["bundleSha256"]))
        }
        if case .object(let note)? = said["discrepancy"] {
            discrepancy = Discrepancy(
                affectedFiles: strings(note["affectedFiles"]),
                affectedFilesTruncated: flag(note["affectedFilesTruncated"]),
                reason: string(note["reason"]))
        }
        if case .object(let note)? = said["departsFromVerified"] {
            let missing = strings(note["missing"])
            let changed = strings(note["changed"])
            departsFromVerified = Departure(
                earlier: pair(note["earlier"]), missing: missing, changed: changed,
                missingCount: count(note["missingCount"], missing.count),
                changedCount: count(note["changedCount"], changed.count),
                truncated: flag(note["truncated"]))
        }
        acceptedAsItStands = pair(said["acceptedAsItStands"])
        if case .object(let note)? = said["replacementNotCompared"] {
            replacementNotCompared = Uncompared(
                recorded: pair(note["recorded"]), reason: string(note["reason"]))
        }
    }

    // MARK: Which archive a record offers

    /// What a job's record offers a reader to import.
    public enum Offer: Sendable, Equatable {
        /// The record names no archive.
        case nothing
        /// The record says its evidence is not ready.
        case notReady(EvidenceReadiness)
        /// This archive, and the digest its bytes are held to (nil where the
        /// record carries none).
        case archive(bundlePath: String, bundleSha256: String?)
        /// The record names one path under more than one digest, with
        /// nothing to say which bytes are the run's evidence.
        case conflict(bundlePath: String, digests: [String])
    }

    /// The archive a job's record offers, its path and its digest read
    /// TOGETHER, from every place a record keeps a reference (`result`,
    /// `result.runResult`, `result.result`, outermost first).
    ///
    /// The automatic import and the Import button each read the path and
    /// then the digest on their own, from `runResult` or the outer level:
    /// they could pair one reference's path with another's digest, prefer
    /// an older reference to the one a `ready` account names, and miss a
    /// bundle job's nested result (external review 2026-12-19, D5). The
    /// rule is the Python client's (`client/runner.py`, `_evidence_choice`),
    /// and both are held to the shared cases:
    ///
    /// - a record that says its evidence is not ready offers nothing;
    /// - an account that says ready names the archive, and where it carries
    ///   a digest that pair is the answer, whatever a reference left
    ///   elsewhere on the record says of the same path;
    /// - otherwise the path is the account's, or with no account the
    ///   outermost reference's, and the digest is the one the references to
    ///   that path carry;
    /// - one path under two digests, with nothing to say which, is a
    ///   conflict: nothing is offered, and the reader says so.
    public static func offer(jobResult result: [String: JSONValue]?) -> Offer {
        let said = of(jobResult: result)
        if let said, !said.isReady { return .notReady(said) }
        guard let result else { return .nothing }
        func string(_ value: JSONValue?) -> String? {
            if case .string(let string)? = value, !string.isEmpty { return string }
            return nil
        }
        var named: [(path: String, digest: String?)] = []
        for key in [nil, "runResult", "result"] as [String?] {
            var place = result
            if let key {
                guard case .object(let inner)? = result[key] else { continue }
                place = inner
            }
            guard case .object(let reference)? = place["evidenceBundle"],
                let path = string(reference["bundlePath"])
            else { continue }
            named.append((path, string(reference["bundleSha256"])))
        }
        let accountPath = said?.bundlePath.flatMap { $0.isEmpty ? nil : $0 }
        guard let path = accountPath ?? named.first?.path else { return .nothing }
        if accountPath != nil, let stated = said?.bundleSha256, !stated.isEmpty {
            return .archive(bundlePath: path, bundleSha256: stated)
        }
        var digests: [String] = []
        for reference in named where reference.path == path {
            guard let digest = reference.digest else { continue }
            if !digests.contains(where: { $0.lowercased() == digest.lowercased() }) {
                digests.append(digest)
            }
        }
        if digests.count > 1 { return .conflict(bundlePath: path, digests: digests) }
        return .archive(bundlePath: path, bundleSha256: digests.first)
    }

    /// Why a job's record offers nothing to import though it speaks of an
    /// archive: its evidence is not ready, or it names one path under two
    /// digests. Nil for a record that offers an archive, and for one that
    /// names none. Every Import button says this in place of "no evidence".
    public static func whyNothingIsOffered(
        jobResult result: [String: JSONValue]?, run: String
    ) -> String? {
        switch offer(jobResult: result) {
        case .archive, .nothing:
            return nil
        case .notReady(let readiness):
            return readiness.notReadySentence(run: run)
        case .conflict(let path, let digests):
            var directory: String?
            for key in [nil, "runResult", "result"] as [String?] where directory == nil {
                var place = result ?? [:]
                if let key {
                    guard case .object(let inner)? = place[key] else { continue }
                    place = inner
                }
                if case .string(let found)? = place["runDirectory"], !found.isEmpty {
                    directory = found
                }
            }
            return conflictSentence(
                run: run, bundlePath: path, digests: digests, runDirectory: directory)
        }
    }

    // MARK: What a record says with an import that goes ahead

    /// What a job's record says about the archive it offers that a
    /// researcher should know when it is imported; nil when it says
    /// nothing, or offers no archive. Never a reason not to import: it is
    /// shown with the import and kept with it (an independent review,
    /// 2026-12-19, E5: the import succeeded and said none of it).
    ///
    /// The kinds, the files, and the counts are the Python client's
    /// (`client/runner.py`, `evidence_advisory`), and both are held to the
    /// shared cases.
    public static func advisory(jobResult result: [String: JSONValue]?) -> EvidenceAdvisory? {
        guard case .archive = offer(jobResult: result), let result else { return nil }
        let said = of(jobResult: result)
        var kinds: [String] = []
        var files = Set<String>()
        var messages: [String] = []
        var missingCount: Int?
        var changedCount: Int?
        if let note = said?.discrepancy {
            kinds.append("discrepancy")
            files.formUnion(note.affectedFiles)
            let named = note.affectedFiles.isEmpty ? "" : ": "
                + EvidenceAdvisory.named(note.affectedFiles, count: note.affectedFiles.count)
                + (note.affectedFiles.count == 1 ? " differs" : " differ")
            messages.append(
                "On the server, the run's directory no longer matches the verified archive "
                + "that was imported\(named)"
                + (note.affectedFilesTruncated ? " (the list is cut short)" : "")
                + ". The imported copy is the verified one, and nothing needs doing to use "
                + "it; the server's copy changed after it was verified.")
        }
        if let note = said?.departsFromVerified {
            kinds.append("departsFromVerified")
            files.formUnion(note.missing)
            files.formUnion(note.changed)
            missingCount = note.missingCount
            changedCount = note.changedCount
            var parts: [String] = []
            if note.missingCount > 0 {
                parts.append("it lacks " + EvidenceAdvisory.named(note.missing, count: note.missingCount))
            }
            if note.changedCount > 0 {
                parts.append("it holds " + EvidenceAdvisory.named(note.changed, count: note.changedCount)
                    + " with other bytes")
            }
            if parts.isEmpty { parts.append("it does not hold all that one held") }
            messages.append(
                "This imported archive differs from an earlier verified archive of the same "
                + "run (\(EvidenceAdvisory.archiveWords(note.earlier))): "
                + parts.joined(separator: "; ")
                + " (\(note.missingCount) missing, \(note.changedCount) changed). It is the "
                + "later version and was imported as the run's evidence. If these files were "
                + "not meant to change, compare the two archives.")
        }
        if said?.acceptedAsItStands != nil {
            kinds.append("acceptedAsItStands")
            messages.append(
                "A person accepted this run as it stands on the server: the imported archive "
                + "is that accepted version, taken on their word and not held to the evidence "
                + "verified before it.")
        }
        if let note = said?.replacementNotCompared {
            kinds.append("replacementNotCompared")
            messages.append(
                "The archive the run's record first named "
                + "(\(EvidenceAdvisory.archiveWords(note.recorded))) is no longer on the "
                + "server, and the archive now at its path could not be compared with it, "
                + "because the record lists no files for the original. Nothing contradicts "
                + "the imported copy, but it was not checked against the original.")
        }
        var gone: [Pair] = []
        for key in [nil, "runResult", "result"] as [String?] {
            var place = result
            if let key {
                guard case .object(let inner)? = result[key] else { continue }
                place = inner
            }
            guard case .array(let listed)? = place["unavailableEvidenceBundles"] else { continue }
            for item in listed {
                guard case .object(let one) = item, case .string(let path)? = one["bundlePath"]
                else { continue }
                var digest: String?
                if case .string(let value)? = one["bundleSha256"] { digest = value }
                let pair = Pair(bundlePath: path, bundleSha256: digest)
                if !gone.contains(pair) { gone.append(pair) }
            }
        }
        if !gone.isEmpty {
            kinds.append("unavailableEvidenceBundles")
            let recorded = said?.replacementNotCompared?.recorded
            let others = gone.filter { $0 != recorded }
            if !others.isEmpty {
                messages.append(
                    (others.count == 1 ? "An archive" : "\(others.count) archives")
                    + " the run's record named before " + (others.count == 1 ? "is" : "are")
                    + " no longer on the server ("
                    + others.map { EvidenceAdvisory.archiveWords($0) }.joined(separator: "; ")
                    + "); the record keeps " + (others.count == 1 ? "it" : "them")
                    + " as history, and the imported archive is the one the record names now.")
            }
        }
        guard !kinds.isEmpty else { return nil }
        return EvidenceAdvisory(
            kinds: kinds, files: files.sorted(), messages: messages,
            missingCount: missingCount, changedCount: changedCount)
    }

    /// What to tell the researcher about a record that names one archive
    /// under more than one digest. Never a suggestion to submit the study
    /// again: the run is on the server, and its record is what disagrees.
    public static func conflictSentence(
        run: String, bundlePath: String, digests: [String], runDirectory: String?
    ) -> String {
        let shown = digests.map { "\($0.prefix(12))…" }.joined(separator: ", ")
        let command = "steerlab-server bundle evidence \(runDirectory ?? "<the run's directory>")"
        return "The record of \(run) names one archive (\(bundlePath)) under "
            + "\(digests.count) digests (\(shown)), and nothing on it says which bytes are "
            + "the run's evidence. Have the archive checked against the run on the server, "
            + "which brings the record into line with what is on disk (\(command)), then "
            + "import it again."
    }
}

/// What a job's record said about an archive that was imported all the same
/// (`EvidenceReadiness.advisory(jobResult:)`): kept with the import, in the
/// automatic import's ledger, so it is still said when the workspace is
/// opened again.
public struct EvidenceAdvisory: Codable, Sendable, Equatable {
    /// In the order `discrepancy`, `departsFromVerified`,
    /// `acceptedAsItStands`, `replacementNotCompared`,
    /// `unavailableEvidenceBundles`.
    public var kinds: [String]
    /// Every file the record names, relative to the run directory, sorted.
    public var files: [String]
    /// One sentence for each kind, for the researcher.
    public var messages: [String]
    /// For a departure, the whole counts (the file lists are capped).
    public var missingCount: Int?
    public var changedCount: Int?

    public init(
        kinds: [String], files: [String], messages: [String],
        missingCount: Int? = nil, changedCount: Int? = nil
    ) {
        self.kinds = kinds
        self.files = files
        self.messages = messages
        self.missingCount = missingCount
        self.changedCount = changedCount
    }

    /// The sentences, as one paragraph a status line can carry.
    public var summary: String { messages.joined(separator: " ") }

    /// At most ten files by name, then how many more; the Oxford comma.
    static func named(_ files: [String], count: Int) -> String {
        var shown = files.prefix(10).map { "'\($0)'" }
        if count > shown.count { shown.append("\(count - shown.count) more") }
        switch shown.count {
        case 0: return ""
        case 1: return shown[0]
        case 2: return "\(shown[0]) and \(shown[1])"
        default: return shown.dropLast().joined(separator: ", ") + ", and \(shown.last!)"
        }
    }

    static func archiveWords(_ pair: EvidenceReadiness.Pair?) -> String {
        let name = pair?.bundlePath.map { URL(filePath: $0).lastPathComponent } ?? "an archive"
        guard let digest = pair?.bundleSha256, !digest.isEmpty else { return name }
        return "\(name), sha256 \(digest.prefix(12))…"
    }
}
