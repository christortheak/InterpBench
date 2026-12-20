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
    /// The kinds, the files, the counts, and every sentence are the Python
    /// client's (`client/runner.py`, `evidence_advisory`), character for
    /// character, and both are held to the shared cases
    /// (`what-a-record-says.json`, `advisory-sentences.json`). The record
    /// is read raw, for what it does say: a note of a shape the engine
    /// never writes is passed over, every list is capped at
    /// `EvidenceAdvisory.listCap` with its true count beside it, and every
    /// string taken from the record is made safe to print on one line
    /// (`EvidenceAdvisory.safeText`). The reader is total: it has no
    /// failing path, so no record can stop an import through it.
    public static func advisory(jobResult result: [String: JSONValue]?) -> EvidenceAdvisory? {
        guard case .archive = offer(jobResult: result), let result else { return nil }
        typealias Words = EvidenceAdvisory
        var said: [String: JSONValue] = [:]
        for path in [[], ["runResult"], ["result"]] as [[String]] {
            var place: [String: JSONValue]? = result
            for key in path {
                if case .object(let inner)? = place?[key] { place = inner } else { place = nil }
            }
            if case .object(let found)? = place?["evidenceReadiness"] {
                said = found
                break
            }
        }
        func note(_ key: String) -> [String: JSONValue]? {
            if case .object(let note)? = said[key] { return note }
            return nil
        }
        var kinds: [String] = []
        var messages: [String] = []
        var files: [String] = []
        var advisory = EvidenceAdvisory(kinds: [], files: [], messages: [])

        if let discrepancy = note("discrepancy") {
            kinds.append("discrepancy")
            let all = Words.names(discrepancy["affectedFiles"])
            let affected = Array(all.prefix(Words.listCap))
            let count = all.count
            let cut = Words.flag(discrepancy["affectedFilesTruncated"]) || count > affected.count
            files += all
            advisory.affectedFilesCount = count
            messages.append(
                "On the server, the run's directory no longer matches the archive that was "
                + "imported"
                + (affected.isEmpty ? "" : ": \(Words.named(affected, count: count)) "
                    + (count == 1 ? "differs" : "differ"))
                + (cut ? " (the list is cut short)" : "")
                + ". The imported copy is the archive the record names as the run's "
                + "evidence, and nothing needs doing to use it.")
        }

        if let departs = note("departsFromVerified") {
            kinds.append("departsFromVerified")
            let allMissing = Words.names(departs["missing"])
            let allChanged = Words.names(departs["changed"])
            let missing = Array(allMissing.prefix(Words.listCap))
            let changed = Array(allChanged.prefix(Words.listCap))
            let missingCount = Words.count(departs["missingCount"], fallback: allMissing.count)
            let changedCount = Words.count(departs["changedCount"], fallback: allChanged.count)
            files += allMissing + allChanged
            advisory.missingCount = missingCount
            advisory.changedCount = changedCount
            var parts: [String] = []
            if missingCount != 0, !missing.isEmpty {
                parts.append("it lacks \(Words.named(missing, count: missingCount))")
            }
            if changedCount != 0, !changed.isEmpty {
                parts.append("it holds \(Words.named(changed, count: changedCount)) with other bytes")
            }
            messages.append(
                "This imported archive differs from an earlier verified archive of the same "
                + "run (\(Words.archiveWords(departs["earlier"]))): "
                + (parts.isEmpty ? ["it does not hold all that one held"] : parts)
                    .joined(separator: "; ")
                + " (\(missingCount) missing, \(changedCount) changed). It is the later "
                + "archive of the run, and the one the record names as its evidence. If "
                + "these files were not meant to change, compare the two archives.")
        }

        if note("acceptedAsItStands") != nil {
            kinds.append("acceptedAsItStands")
            messages.append(
                "A person accepted this run as it stands on the server: the imported archive "
                + "is the version they accepted, taken on their word and not held to the "
                + "evidence verified before it.")
        }

        // The two notes of the run's history each name the archive they are
        // about (`recorded`) and say what happened then: each stays on the
        // record whatever archive it names since. The engine can write both
        // on one record (an archive taken without comparison, and a later
        // one that held more than ITS list), and each is said of its own
        // archive in its own sentence.
        if let uncompared = note("replacementNotCompared") {
            kinds.append("replacementNotCompared")
            let unusable = Words.safeText(uncompared["listUnusable"])
            messages.append(
                "An archive the run's record named "
                + "(\(Words.archiveWords(uncompared["recorded"]))) is no longer on the server. "
                + "The archive put at its path in its place was taken as the run's evidence "
                + "without being compared with it, because "
                + (unusable.map { "the record's list of its files could not be used (\($0))." }
                    ?? "the record listed no files for it."))
        }

        if let gained = note("gainedSinceRecorded") {
            kinds.append("gainedSinceRecorded")
            let all = Words.names(gained["gained"])
            let names = Array(all.prefix(Words.listCap))
            let count = Words.count(gained["gainedCount"], fallback: all.count)
            files += all
            advisory.gainedCount = count
            // Only what is known: the replacement held every listed file as
            // listed, and these besides. Whether the archive the record
            // named held them too is not known.
            messages.append(
                "An archive the run's record named "
                + "(\(Words.archiveWords(gained["recorded"]))) is no longer on the server. "
                + "The archive put at its path in its place held every file the record listed "
                + "for it, with the bytes listed"
                + (names.isEmpty
                    ? ", and files that list did not name"
                    : ", and also \(Words.named(names, count: count)), which that list did not "
                        + "name")
                + ". Whether the archive the record named held "
                + (!names.isEmpty && count == 1 ? "that file" : "those files")
                + ", and with which bytes, is not known. It was taken as the run's evidence.")
        }

        // The archives a record keeps as history, each once by its path and
        // digest as the record spells them (compared raw, code point for
        // code point, before anything is made safe), in one pass; only the
        // ones a sentence names are made safe, and the true count is kept.
        var seen = Set<Words.RawArchive>()
        var gone: [(key: Words.RawArchive, item: [String: JSONValue])] = []
        for key in [nil, "runResult", "result"] as [String?] {
            var place = result
            if let key {
                guard case .object(let inner)? = result[key] else { continue }
                place = inner
            }
            guard case .array(let listed)? = place["unavailableEvidenceBundles"] else { continue }
            for item in listed {
                guard case .object(let one) = item, let raw = Words.RawArchive(one),
                    seen.insert(raw).inserted
                else { continue }
                gone.append((raw, one))
            }
        }
        if !gone.isEmpty {
            kinds.append("unavailableEvidenceBundles")
            advisory.unavailableEvidenceBundlesCount = gone.count
            // An archive a note already names is said by that note.
            var saidAlready = Set<Words.RawArchive>()
            for kind in ["replacementNotCompared", "gainedSinceRecorded"] {
                if case .object(let recorded)? = note(kind)?["recorded"],
                    let raw = Words.RawArchive(recorded, allowEmptyPath: true)
                {
                    saidAlready.insert(raw)
                }
            }
            let others = saidAlready.isEmpty ? gone : gone.filter { !saidAlready.contains($0.key) }
            if !others.isEmpty {
                var shown = others.prefix(Words.shownFiles)
                    .map { Words.archiveWords(.object($0.item)) }
                    .joined(separator: "; ")
                if others.count > Words.shownFiles {
                    shown += "; and \(others.count - Words.shownFiles) more"
                }
                messages.append(
                    (others.count == 1 ? "An archive" : "\(others.count) archives")
                    + " the run's record named before " + (others.count == 1 ? "is" : "are")
                    + " no longer on the server (\(shown)); the record keeps "
                    + (others.count == 1 ? "it" : "them")
                    + " as history, and the imported archive is the one the record names now.")
            }
        }
        guard !kinds.isEmpty else { return nil }
        // Sorted by code point, and one name once, as the Python client's
        // `sorted(set(...))` does (Swift's own String order and equality
        // read canonically equivalent spellings as one).
        var unique = Set<[UInt32]>()
        let named = files.filter { unique.insert($0.unicodeScalars.map(\.value)).inserted }
            .sorted { $0.unicodeScalars.lexicographicallyPrecedes($1.unicodeScalars) }
        advisory.kinds = kinds
        advisory.files = Array(named.prefix(Words.listCap))
        advisory.filesCount = named.count
        advisory.messages = messages
        return advisory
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
    /// `gainedSinceRecorded`, `unavailableEvidenceBundles`.
    public var kinds: [String]
    /// Every file the record names, relative to the run directory, sorted.
    public var files: [String]
    /// One sentence for each kind, for the researcher.
    public var messages: [String]
    /// For a departure, the whole counts (the file lists are capped).
    public var missingCount: Int?
    public var changedCount: Int?
    public var filesCount: Int?
    public var affectedFilesCount: Int?
    public var gainedCount: Int?
    public var unavailableEvidenceBundlesCount: Int?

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
        var shown = files.prefix(shownFiles).map { "'\($0)'" }
        if count > shown.count { shown.append("\(count - shown.count) more") }
        switch shown.count {
        case 0: return ""
        case 1: return shown[0]
        case 2: return "\(shown[0]) and \(shown[1])"
        default: return shown.dropLast().joined(separator: ", ") + ", and \(shown.last!)"
        }
    }

    // MARK: Reading a record's own words (`client/runner.py`'s helpers)

    /// How many files a sentence names before it says how many more.
    static let shownFiles = 10
    /// The most of any list an advisory carries; the true count is beside it.
    static let listCap = 200
    /// A count is a JSON number with no fractional part from 0 to this.
    static let maxCount: Double = 9_007_199_254_740_991
    /// The longest string from a record that an advisory repeats.
    static let maxText = 1000

    /// Shown as `?`: every control, line-breaking, or direction-changing
    /// character, the byte order mark, every surrogate code point, and the
    /// replacement character U+FFFD, which is what a lone surrogate escape
    /// in a record becomes here (`JSONSurrogates.repairing`), so both
    /// readers show the same `?` for it (`client/runner.py`, `_UNSAFE`). A
    /// Swift string holds no surrogate code point; the range is kept so the
    /// set reads as the Python one does.
    static func isUnsafe(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0..<32, 127, 0x80..<0xA0, 0x061C, 0x2028, 0x2029, 0x202A...0x202E,
            0x2066...0x2069, 0x200E, 0x200F, 0xFEFF, 0xD800...0xDFFF, 0xFFFD:
            return true
        default:
            return false
        }
    }

    /// A string from a record, safe to print on one line and cut at
    /// `limit` characters (code points, as Python counts them) with "…",
    /// cut first, so a long one costs no more than a short one; nil for
    /// anything that is not a non-empty string (`_text`).
    static func safeText(_ value: JSONValue?, limit: Int = maxText) -> String? {
        guard case .string(let string)? = value, !string.isEmpty else { return nil }
        var scalars = String.UnicodeScalarView()
        var length = 0
        for scalar in string.unicodeScalars {
            if length == limit {
                scalars.append("…")
                return String(scalars)
            }
            scalars.append(isUnsafe(scalar) ? "?" : scalar)
            length += 1
        }
        return String(scalars)
    }

    /// Every safe name in a list from a record, uncapped (`_all_names`).
    static func names(_ value: JSONValue?) -> [String] {
        guard case .array(let items)? = value else { return [] }
        return items.compactMap { safeText($0) }
    }

    /// A count as a record gives it, or `fallback` (`_count`).
    static func count(_ value: JSONValue?, fallback: Int) -> Int {
        guard case .number(let number)? = value, number.isFinite,
            number == number.rounded(.towardZero), number >= 0, number <= maxCount
        else { return fallback }
        return Int(number)
    }

    static func flag(_ value: JSONValue?) -> Bool {
        if case .bool(true)? = value { return true }
        return false
    }

    /// An archive as a note names it, its path and digest made safe; nil
    /// for anything that is not an object (`_pair`).
    struct SafePair {
        var bundlePath: String?
        var bundleSha256: String?
    }

    /// An archive of a record's history as the record spells it: its path
    /// (a non-empty string) and its digest (a string, else none), compared
    /// code point for code point as Python compares them, before anything
    /// is made safe. Python twin: the `(path, digest)` key in
    /// `evidence_advisory`.
    struct RawArchive: Hashable {
        let path: [UInt32]
        let digest: [UInt32]?

        init?(_ object: [String: JSONValue], allowEmptyPath: Bool = false) {
            guard case .string(let path)? = object["bundlePath"],
                allowEmptyPath || !path.isEmpty
            else { return nil }
            self.path = path.unicodeScalars.map(\.value)
            if case .string(let digest)? = object["bundleSha256"] {
                self.digest = digest.unicodeScalars.map(\.value)
            } else {
                self.digest = nil
            }
        }
    }

    static func pair(_ value: JSONValue?) -> SafePair? {
        guard case .object(let pair)? = value else { return nil }
        return SafePair(bundlePath: safeText(pair["bundlePath"]),
                        bundleSha256: safeText(pair["bundleSha256"], limit: 128))
    }

    static func archiveWords(_ value: JSONValue?) -> String {
        archiveWords(pair(value) ?? SafePair())
    }

    static func archiveWords(_ pair: SafePair) -> String {
        let name = pair.bundlePath.map { path in
            String(path.unicodeScalars.split(separator: "/", omittingEmptySubsequences: false)
                .last.map { String.UnicodeScalarView($0) } ?? String.UnicodeScalarView())
        } ?? ""
        let digest = pair.bundleSha256.map {
            ", sha256 " + String(String.UnicodeScalarView($0.unicodeScalars.prefix(12))) + "…"
        } ?? ""
        return (name.isEmpty ? "an archive" : name) + digest
    }
}
