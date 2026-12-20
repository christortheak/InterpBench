import CryptoKit
import Foundation

/// Re-reading a run's stored choices with the current choice parser.
///
/// A choice is read once, when a run writes its records (`parsedChoice` in
/// `generations.jsonl`, through `ExperimentTasks.judicialParses`). Runs are
/// immutable, so a run read by an older parser keeps that parser's mistakes,
/// and every analysis of it repeats them. `analyze --reread-choices` reads
/// every record that carries `parsedChoice` again from the reply the record
/// stored, in memory, with `Judicial.parseChoice` as this build has it
/// (`Judicial.choiceParserVersion`), and the analysis uses those readings and
/// writes `choice-reread.json` saying so. Nothing is written into a run
/// directory.
///
/// **Where each item's options come from.** Sampled records carry
/// `promptID`, not the options the item offered, so the options are read
/// from the task prompts file the run's own `experiment.json` names
/// (`taskPromptsFile` + `taskPromptsHash`): the workspace file when its
/// SHA-256 matches, otherwise a matching copy under
/// `experiments/<study>/pinned/`. A file that does not match is never used.
///
/// **Cut-off replies.** `truncated` is the record's own `finishReason`.
/// Records without one come from engines older than that field. Those with a
/// stored answer are read as complete replies; those with none are read as
/// possibly cut off, because the builds just before `finishReason` already
/// stored null for a reply cut off at the length limit. Both are counted
/// separately.
///
/// **Reasoning replies (2026-12-19).** A reply that reasoned is read from
/// its ANSWER, never from its reasoning (`AnswerReading`): the answer the
/// record carries when an engine that reads answers wrote one, otherwise the
/// answer read from its text by the run's declared reasoning effort, its own
/// `finishReason`, and its leading reasoning block. A reply with no answer is
/// no choice. The stamp then carries an additive `answerReading` block,
/// present only when some record was read that way. A study whose reasoning
/// is off is read whole, exactly as before.
///
/// Server twin: `steerlab_server/experiment/choice_reread.py`, which also
/// answers `results check-choices` for both clients. The hand-written fixture
/// `Tests/Fixtures/cross-engine/choice-reread.json` holds the two to the same
/// counts and the same effect rows.
public enum ChoiceReread {

    /// The analysis stamp's file name. Python twin: `STAMP_FILE`.
    public static let stampFile = "choice-reread.json"

    /// Records shown per kind of change. Python twin: `EXAMPLES_PER_KIND`.
    static let examplesPerKind = 5

    /// The three ways a re-read can differ from the stored reading, in the
    /// order every count and sentence lists them.
    public enum Kind: String, CaseIterable, Sendable {
        case changedToOtherOption
        case changedToNoAnswer
        case gainedAnswer
    }

    /// The analysis stamp's note. Python twin: `NOTE` (byte-identical).
    static let note =
        "Every record that carries parsedChoice was read again from its "
        + "stored reply with the choice parser this engine has now. The "
        + "re-read choices replace the stored ones in this analysis only: "
        + "every choice outcome, exclusion, and table here uses them. The run "
        + "directory, including generations.jsonl, was not changed. Records "
        + "without finishReason come from engines that did not record whether "
        + "a reply was cut off by the length limit: those with a stored choice "
        + "were read as complete replies, and those with none as possibly cut "
        + "off, so only a JSON answer, the answer key, or a reply that is "
        + "exactly an option can give them one."

    /// The `answerReading` block's note. Python twin: `ANSWER_NOTE`
    /// (byte-identical).
    static let answerNote =
        "These replies reasoned before answering. Each was read from its "
        + "answer alone, never from its reasoning; a reply with no answer "
        + "is no choice. wholeReply is what reading the whole reply, "
        + "reasoning included, gives; answerOnly is the reading used. "
        + "promptFormUnknown counts replies with no reasoning tag at all "
        + "whose study reasons but whose prompt form is unknown (no "
        + "probed capability record says whether the template opens the "
        + "reasoning block in the prompt), so the reply may be all "
        + "reasoning or a direct answer; agentReasoningUnknown counts "
        + "agent-arm replies written before agents recorded the level "
        + "they ran at. Neither is counted in readFromAnswer: both keep "
        + "the whole-reply reading, which is not settled. Probing the "
        + "model's capabilities settles the first. The stored values in "
        + "the run are unchanged."

    // MARK: - The stamp (cross-engine shape)

    /// Per-condition (and total) counts. `storedChoices` is every record that
    /// carries `parsedChoice`, a stored parse failure included; `changed` is
    /// the sum of the three kinds.
    public struct Counts: Codable, Equatable, Sendable {
        public var storedChoices = 0
        public var unchanged = 0
        public var changedToOtherOption = 0
        public var changedToNoAnswer = 0
        public var gainedAnswer = 0
        public var changed = 0
        public var noFinishReason = 0
        public var noFinishReasonChanged = 0

        public init() {}

        mutating func observe(_ kind: Kind?, finishReasonRecorded: Bool) {
            storedChoices += 1
            switch kind {
            case nil: unchanged += 1
            case .changedToOtherOption?: changedToOtherOption += 1
            case .changedToNoAnswer?: changedToNoAnswer += 1
            case .gainedAnswer?: gainedAnswer += 1
            }
            if kind != nil { changed += 1 }
            if !finishReasonRecorded {
                noFinishReason += 1
                if kind != nil { noFinishReasonChanged += 1 }
            }
        }
    }

    /// One record to look at. `sampleIndex` is omitted when the record has
    /// none; `stored` and `reread` are written as null for no answer.
    public struct Example: Codable, Equatable, Sendable {
        public let line: Int
        public let condition: String
        public let promptID: String
        public let sampleIndex: Int?
        public let stored: String?
        public let reread: String?

        enum CodingKeys: String, CodingKey {
            case line, condition, promptID, sampleIndex, stored, reread
        }

        public init(
            line: Int, condition: String, promptID: String, sampleIndex: Int?,
            stored: String?, reread: String?
        ) {
            self.line = line
            self.condition = condition
            self.promptID = promptID
            self.sampleIndex = sampleIndex
            self.stored = stored
            self.reread = reread
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(line, forKey: .line)
            try container.encode(condition, forKey: .condition)
            try container.encode(promptID, forKey: .promptID)
            try container.encodeIfPresent(sampleIndex, forKey: .sampleIndex)
            try container.encode(stored, forKey: .stored)
            try container.encode(reread, forKey: .reread)
        }
    }

    /// The additive `answerReading` block's counts: `readFromAnswer` counts
    /// reasoning replies read from their answer, `noAnswer` those of them
    /// with no answer (no choice), and `answerDiffersFromWholeReply` those
    /// whose answer-only reading differs from the reading of the whole
    /// reply. `promptFormUnknown` and `agentReasoningUnknown`
    /// (`AnswerReading.Unsettled`) count replies whose reading their text
    /// cannot settle; they keep the whole-reply reading and are not in
    /// `readFromAnswer`. Python twin: `ANSWER_COUNT_KEYS`.
    public struct AnswerCounts: Codable, Equatable, Sendable {
        public var readFromAnswer = 0
        public var noAnswer = 0
        public var answerDiffersFromWholeReply = 0
        public var promptFormUnknown = 0
        public var agentReasoningUnknown = 0

        public init() {}

        enum CodingKeys: String, CodingKey {
            case readFromAnswer, noAnswer, answerDiffersFromWholeReply, promptFormUnknown,
                agentReasoningUnknown
        }

        /// A stamp written before the unsettled counts existed reads them
        /// as zero.
        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            func read(_ key: CodingKeys) throws -> Int {
                try container.decodeIfPresent(Int.self, forKey: key) ?? 0
            }
            readFromAnswer = try read(.readFromAnswer)
            noAnswer = try read(.noAnswer)
            answerDiffersFromWholeReply = try read(.answerDiffersFromWholeReply)
            promptFormUnknown = try read(.promptFormUnknown)
            agentReasoningUnknown = try read(.agentReasoningUnknown)
        }

        mutating func count(_ unsettled: AnswerReading.Unsettled) {
            switch unsettled {
            case .promptFormUnknown: promptFormUnknown += 1
            case .agentReasoningUnknown: agentReasoningUnknown += 1
            }
        }
    }

    /// One reasoning reply to look at: what was stored, what reading the
    /// whole reply gives, what its answer alone gives (the reading used),
    /// and its answer status. An unsettled example (listed under
    /// `unsettled`) carries why instead of `answerOnly` and `answerStatus`:
    /// it keeps the whole-reply reading.
    public struct AnswerExample: Codable, Equatable, Sendable {
        public let line: Int
        public let condition: String
        public let promptID: String
        public let sampleIndex: Int?
        public let stored: String?
        public let wholeReply: String?
        public var answerOnly: String? = nil
        public var answerStatus: String? = nil
        public var unsettled: String? = nil

        enum CodingKeys: String, CodingKey {
            case line, condition, promptID, sampleIndex, stored, wholeReply, answerOnly,
                answerStatus, unsettled
        }

        public func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(line, forKey: .line)
            try container.encode(condition, forKey: .condition)
            try container.encode(promptID, forKey: .promptID)
            try container.encodeIfPresent(sampleIndex, forKey: .sampleIndex)
            try container.encode(stored, forKey: .stored)
            try container.encode(wholeReply, forKey: .wholeReply)
            if let unsettled {
                try container.encode(unsettled, forKey: .unsettled)
            } else {
                try container.encode(answerOnly, forKey: .answerOnly)
                try container.encode(answerStatus, forKey: .answerStatus)
            }
        }
    }

    /// The additive `answerReading` block: present only when some record
    /// was read from its answer, or some record's reading is unsettled.
    /// Python twin: the block `reread` adds.
    public struct AnswerReadingBlock: Codable, Equatable, Sendable {
        public var total = AnswerCounts()
        public var conditions: [String: AnswerCounts] = [:]
        /// `noAnswer`, `answerDiffersFromWholeReply`, and `unsettled`, the
        /// first few of each in file order.
        public var examples: [String: [AnswerExample]] = [
            "noAnswer": [], "answerDiffersFromWholeReply": [], "unsettled": [],
        ]
        public var note = ChoiceReread.answerNote

        public init() {}
    }

    /// Where the options were read from.
    public struct TaskPrompts: Codable, Equatable, Sendable {
        public let file: String
        public let sha256: String
        public let readFrom: String
        /// `workspace` or `pinned`.
        public let location: String
    }

    /// `choice-reread.json`. Python twin: `choice_reread.stamp`.
    public struct Stamp: Codable, Equatable, Sendable {
        public let parserVersion: String
        public let sourceRun: String
        public let runUnchanged: Bool
        public let taskPrompts: TaskPrompts
        public let total: Counts
        public let conditions: [String: Counts]
        public let examples: [String: [Example]]
        public let note: String
        /// Additive: only a run with reasoning replies carries it.
        public var answerReading: AnswerReadingBlock? = nil
    }

    // MARK: - Lines

    /// The non-blank lines of `generations.jsonl`, numbered from 1 — the
    /// numbering both engines use, and the one `StudyAnalysisCalculator`
    /// walks so a re-read reaches the record it was read from.
    static func lines(of text: String) -> [Substring] {
        text.split(separator: "\n").filter {
            !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
    }

    // MARK: - Finding the options

    private static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private static func relative(_ url: URL, to root: URL) -> String {
        let path = url.standardizedFileURL.path
        let base = root.standardizedFileURL.path
        if path.hasPrefix(base + "/") { return String(path.dropFirst(base.count + 1)) }
        return path
    }

    /// Likely copies first (the Python engine's mirror of the workspace path,
    /// and this engine's `task-prompts-<name>`), then every other JSONL file
    /// in the studies' `pinned/` folders.
    static func pinnedCandidates(
        workspaceRoot: URL, studies: [String], relative file: String
    ) -> [URL] {
        var ordered: [URL] = []
        let fm = FileManager.default
        for study in studies {
            let pinned = workspaceRoot.appending(components: "experiments", study, "pinned")
            guard fm.fileExists(atPath: pinned.path) else { continue }
            ordered.append(pinned.appending(path: file))
            ordered.append(
                pinned.appending(component: "task-prompts-" + (file as NSString).lastPathComponent))
            if let walker = fm.enumerator(at: pinned, includingPropertiesForKeys: nil) {
                // Folder by folder, then by name within a folder: the Python
                // twin's `sorted(os.walk(...))` order, so both engines pick
                // the same copy when several match.
                let found = walker.compactMap { $0 as? URL }
                    .filter { $0.pathExtension == "jsonl" }
                    .sorted {
                        let (a, b) = (
                            $0.deletingLastPathComponent().path, $1.deletingLastPathComponent().path
                        )
                        return a == b ? $0.lastPathComponent < $1.lastPathComponent : a < b
                    }
                ordered += found
            }
        }
        var seen = Set<String>()
        return ordered.filter { seen.insert($0.resolvingSymlinksInPath().path).inserted }
    }

    /// `(options by item id, where they were read from)` for one run, or a
    /// typed refusal with a repair when no file with the run's pinned hash
    /// can be found. Python twin: `task_prompt_options`.
    static func taskPromptOptions(
        runDirectory: URL, workspaceRoot: URL, study: String?
    ) throws -> (options: [String: [String]], source: TaskPrompts) {
        let runName = runDirectory.lastPathComponent
        guard
            let data = try? Data(contentsOf: runDirectory.appending(component: "experiment.json")),
            let settings = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else {
            throw ExperimentError.refusing(
                .missingPrerequisite,
                "Run '\(runName)' has no readable experiment.json, so the task "
                    + "prompts it was made from, and the answer options each item "
                    + "offered, cannot be established. Its stored choices cannot be "
                    + "re-read.",
                repair: "Choose a run that holds its own experiment.json (every "
                    + "complete run does); a run copied in without it cannot be "
                    + "re-read.")
        }
        guard let file = settings["taskPromptsFile"] as? String, !file.isEmpty,
            let digest = settings["taskPromptsHash"] as? String, !digest.isEmpty
        else {
            throw ExperimentError.refusing(
                .missingPrerequisite,
                "Run '\(runName)' names no pinned task prompts file (taskPromptsFile "
                    + "and taskPromptsHash in its experiment.json), so the answer "
                    + "options each item offered cannot be verified. Its stored "
                    + "choices cannot be re-read.",
                repair: "Only a run made from pinned task prompts can be re-read. "
                    + "Pin the study's task prompts before its next run.")
        }
        var studies: [String] = []
        for name in [settings["name"] as? String, study] {
            if let name, !name.isEmpty, !studies.contains(name), !name.contains("/") {
                studies.append(name)
            }
        }
        let workspaceFile =
            file.hasPrefix("/") ? URL(filePath: file) : workspaceRoot.appending(path: file)
        let candidates =
            [(workspaceFile, "workspace")]
            + pinnedCandidates(workspaceRoot: workspaceRoot, studies: studies, relative: file)
            .map { ($0, "pinned") }
        for (url, location) in candidates {
            guard let bytes = try? Data(contentsOf: url), sha256(bytes) == digest else {
                continue
            }
            let prompts: [ExperimentTasks.StudyPrompt]
            do {
                prompts = try StudyPromptParsing.parseTaskPrompts(bytes)
            } catch {
                throw ExperimentError.refusing(
                    .missingPrerequisite,
                    "The task prompts file run '\(runName)' was made from was found "
                        + "(\(relative(url, to: workspaceRoot)), with the run's hash), but "
                        + "this version cannot read it: \((error as? ExperimentError)?.reason ?? "\(error)"). "
                        + "The stored choices were not re-read.",
                    repair: "Re-read this run with the SteerLab version that made it, "
                        + "or report the file; the run itself is unchanged.")
            }
            var options: [String: [String]] = [:]
            for prompt in prompts {
                if let itemOptions = prompt.options, !itemOptions.isEmpty {
                    options[prompt.id] = itemOptions
                }
            }
            return (
                options,
                TaskPrompts(
                    file: file, sha256: digest,
                    readFrom: relative(url, to: workspaceRoot), location: location)
            )
        }
        let hint = "experiments/\(studies.first ?? "<study>")/pinned/\(file)"
        throw ExperimentError.refusing(
            .pinDrift,
            "No copy of the task prompts file run '\(runName)' was made from could "
                + "be found: \(file) with SHA-256 \(digest.prefix(12))…. The file in the "
                + "workspace is missing or has changed since the run, and no matching "
                + "copy is in the study's pinned folder. A file with other bytes might "
                + "offer other options, so the stored choices are not re-read with it.",
            repair: "Restore \(file) to the bytes the run used (for example from "
                + "version control), or put a copy with those bytes at \(hint); then "
                + "run this command again.")
    }

    // MARK: - Re-reading

    /// Which kind of change `stored` → `fresh` is, or nil when the readings
    /// agree. Python twin: `kind_of`.
    static func kind(stored: String?, fresh: String?) -> Kind? {
        if stored == fresh { return nil }
        if stored == nil { return .gainedAnswer }
        if fresh == nil { return .changedToNoAnswer }
        return .changedToOtherOption
    }

    /// The outcome of a re-read: each re-read line's new reading, and the
    /// counts and examples.
    struct Result {
        var fresh: [Int: String?] = [:]
        var total = Counts()
        var conditions: [String: Counts] = [:]
        var examples: [String: [Example]] = [:]
        /// nil when no record was read from its answer.
        var answerReading: AnswerReadingBlock?
    }

    /// Re-read every line of `text` that carries `parsedChoice`. Refuses when
    /// a record names an item the verified file offers no options for, or
    /// carries its own `taskPromptsHash` naming another file. Python twin:
    /// `reread`.
    ///
    /// `facts` says how the run reasoned, for a record that does not carry
    /// its own answer. A reasoning reply is read from its answer, and the
    /// result then holds `answerReading`.
    static func reread(
        generations text: String, options: [String: [String]], promptsHash: String?,
        facts: AnswerReading.RunFacts? = nil
    ) throws -> Result {
        var result = Result()
        var answerBlock = AnswerReadingBlock()
        var candidates: [Kind: [String: [Example]]] = [:]
        var unmatched: [String] = []
        for (offset, raw) in lines(of: text).enumerated() {
            let line = offset + 1
            guard
                let object = try? JSONSerialization.jsonObject(with: Data(raw.utf8)),
                let record = object as? [String: Any],
                let storedValue = record["parsedChoice"]
            else { continue }
            let promptID = (record["promptID"] as? String) ?? ""
            let ownHash = record["taskPromptsHash"] as? String
            guard let itemOptions = options[promptID],
                !(promptsHash != nil && ownHash != nil && ownHash != "" && ownHash != promptsHash)
            else {
                if !unmatched.contains(promptID) { unmatched.append(promptID) }
                continue
            }
            let reason = record["finishReason"] as? String
            let output = (record["output"] as? String) ?? ""
            let stored = storedValue as? String
            let recorded = record["finishReason"] != nil && !(record["finishReason"] is NSNull)
            // A record with NO finishReason and no stored answer may be a
            // reply an older engine nulled because it was cut off at the
            // length limit, so it is read as possibly cut off: only a JSON
            // answer, the answer key, or a whole-reply match can give it one
            // (Python twin: the same rule in `reread`).
            let truncated =
                (reason.map(ExperimentTasks.FinishReason.isCutOff) ?? false)
                || (!recorded && stored == nil)
            let whole = Judicial.parseChoice(
                output, options: itemOptions, truncated: truncated)
            // A reasoning reply is read from its ANSWER; one without an
            // answer is no choice (`AnswerReading`). Every other reply is
            // read whole.
            let reading = AnswerReading.ofRecord(record, facts: facts)
            let fresh: String? =
                if reading.structured {
                    reading.hasAnswer
                        ? Judicial.parseChoice(
                            reading.text, options: itemOptions, truncated: truncated)
                        : nil
                } else {
                    whole
                }
            result.fresh[line] = .some(fresh)
            let condition = (record["condition"] as? String) ?? ""
            var sampleIndex: Int?
            if let number = record["sampleIndex"] as? NSNumber,
                CFGetTypeID(number) != CFBooleanGetTypeID(),
                !CFNumberIsFloatType(number)
            {
                sampleIndex = number.intValue
            }
            if let unsettled = reading.unsettled {
                answerBlock.total.count(unsettled)
                answerBlock.conditions[condition, default: AnswerCounts()].count(unsettled)
                if answerBlock.examples["unsettled", default: []].count < examplesPerKind {
                    answerBlock.examples["unsettled", default: []].append(
                        AnswerExample(
                            line: line, condition: condition, promptID: promptID,
                            sampleIndex: sampleIndex, stored: stored, wholeReply: whole,
                            unsettled: unsettled.rawValue))
                }
            }
            if let status = reading.status {
                let differs = fresh != whole
                func tally(_ counts: inout AnswerCounts) {
                    counts.readFromAnswer += 1
                    if !reading.hasAnswer { counts.noAnswer += 1 }
                    if differs { counts.answerDiffersFromWholeReply += 1 }
                }
                tally(&answerBlock.total)
                tally(&answerBlock.conditions[condition, default: AnswerCounts()])
                let shown = AnswerExample(
                    line: line, condition: condition, promptID: promptID,
                    sampleIndex: sampleIndex, stored: stored, wholeReply: whole,
                    answerOnly: fresh, answerStatus: status.rawValue)
                if !reading.hasAnswer,
                    answerBlock.examples["noAnswer", default: []].count < examplesPerKind
                {
                    answerBlock.examples["noAnswer", default: []].append(shown)
                }
                if differs,
                    answerBlock.examples["answerDiffersFromWholeReply", default: []].count
                        < examplesPerKind
                {
                    answerBlock.examples["answerDiffersFromWholeReply", default: []]
                        .append(shown)
                }
            }
            let change = kind(stored: stored, fresh: fresh)
            result.total.observe(change, finishReasonRecorded: recorded)
            result.conditions[condition, default: Counts()]
                .observe(change, finishReasonRecorded: recorded)
            if let change {
                var shown = candidates[change, default: [:]][condition, default: []]
                if shown.count < examplesPerKind {
                    shown.append(
                        Example(
                            line: line, condition: condition, promptID: promptID,
                            sampleIndex: sampleIndex, stored: stored, reread: fresh))
                    candidates[change, default: [:]][condition] = shown
                }
            }
        }
        if !unmatched.isEmpty {
            let listed = unmatched.prefix(3).map { "'\($0)'" }.joined(separator: ", ")
            let more = unmatched.count - 3
            throw ExperimentError.refusing(
                .pinDrift,
                "\(unmatched.count) item(s) with stored choices in this run (\(listed)"
                    + (more > 0 ? ", and \(more) more" : "")
                    + ") are not items with answer options in the task prompts file "
                    + "the run's settings name, or their records name a different "
                    + "prompts file. The run was probably made from a different "
                    + "prompts file, so the options those items offered cannot be "
                    + "known and nothing was re-read.",
                repair: "Re-read only runs made from the study's own pinned task "
                    + "prompts. A run made with a different prompts file has to be "
                    + "made again to be read with the current parser.")
        }
        for kind in Kind.allCases {
            let byCondition = candidates[kind] ?? [:]
            var picked: [Example] = []
            var round = 0
            while picked.count < examplesPerKind {
                var added = false
                for condition in byCondition.keys.sorted() {
                    let shown = byCondition[condition] ?? []
                    if round < shown.count, picked.count < examplesPerKind {
                        picked.append(shown[round])
                        added = true
                    }
                }
                if !added { break }
                round += 1
            }
            result.examples[kind.rawValue] = picked
        }
        let total = answerBlock.total
        if total.readFromAnswer > 0 || total.promptFormUnknown > 0
            || total.agentReasoningUnknown > 0
        {
            result.answerReading = answerBlock
        }
        return result
    }

    /// `analyze --reread-choices`: the line → new reading map the calculator
    /// substitutes, and the stamp. Python twin: `for_analysis`.
    static func forAnalysis(
        runDirectory: URL, generations: String, workspaceRoot: URL, study: String?
    ) throws -> (fresh: [Int: String?], stamp: Stamp) {
        let (options, source) = try taskPromptOptions(
            runDirectory: runDirectory, workspaceRoot: workspaceRoot, study: study)
        let result = try reread(
            generations: generations, options: options, promptsHash: source.sha256,
            facts: AnswerReading.RunFacts.forRun(
                directory: runDirectory, workspaceRoot: workspaceRoot))
        return (
            result.fresh,
            Stamp(
                parserVersion: Judicial.choiceParserVersion,
                sourceRun: runDirectory.lastPathComponent, runUnchanged: true,
                taskPrompts: source, total: result.total, conditions: result.conditions,
                examples: result.examples, note: note,
                answerReading: result.answerReading)
        )
    }

    // MARK: - Words

    private static func plural(_ count: Int, _ noun: String) -> String {
        "\(count) \(noun)\(count == 1 ? "" : "s")"
    }

    /// One plain sentence from a stamp's own numbers, and a second when some
    /// readings rest on records that never said whether a reply was cut off.
    /// Python twin: `choice_reread.sentence` (identical words).
    public static func sentence(_ stamp: Stamp) -> String {
        sentence(parserVersion: stamp.parserVersion, total: stamp.total)
    }

    public static func sentence(parserVersion: String, total: Counts) -> String {
        var text =
            "Choices were re-read from the stored replies with choice parser "
            + "version \(parserVersion); \(total.changed) of "
            + "\(plural(total.storedChoices, "stored choice")) changed, and the run "
            + "itself is unchanged."
        if total.noFinishReason > 0 {
            text +=
                " \(total.noFinishReason) of those replies come from an older engine "
                + "that did not record whether a reply was cut off by the length "
                + "limit: those with a stored answer were read as complete replies, "
                + "and those without one as possibly cut off "
                + "(\(total.noFinishReasonChanged) of them changed)."
        }
        return text
    }

    /// The analyze envelope's `choiceReread` block, from a stored stamp.
    /// Python twin: `choice_reread.payload` (identical keys and values).
    public static func payload(_ stamp: Stamp) -> [String: JSONValue] {
        [
            "parserVersion": .string(stamp.parserVersion),
            "storedChoices": .number(Double(stamp.total.storedChoices)),
            "changed": .number(Double(stamp.total.changed)),
            "sentence": .string(sentence(stamp)),
            "stamp": .string(stampFile),
        ]
    }

    /// The discoverability count for an ordinary analysis: how many stored
    /// choices in the run the current parser would read differently. Never
    /// throws; nil when the options cannot be verified or nothing differs.
    public static func advisoryCount(
        runDirectory: URL, workspaceRoot: URL, study: String?
    ) -> (changed: Int, storedChoices: Int)? {
        guard
            let text = try? String(
                contentsOf: runDirectory.appending(component: "generations.jsonl"),
                encoding: .utf8),
            let (options, source) = try? taskPromptOptions(
                runDirectory: runDirectory, workspaceRoot: workspaceRoot, study: study),
            let result = try? reread(
                generations: text, options: options, promptsHash: source.sha256,
                facts: AnswerReading.RunFacts.forRun(
                    directory: runDirectory, workspaceRoot: workspaceRoot)),
            result.total.changed > 0
        else { return nil }
        return (result.total.changed, result.total.storedChoices)
    }

    /// The advisory's sentence. Python twin: `advisory_detail` (identical
    /// words around the asking command line's spellings).
    public static func advisoryDetail(
        changed: Int, storedChoices: Int, run: String,
        checkCommand: String, analyzeCommand: String
    ) -> String {
        "\(changed) of \(plural(storedChoices, "stored choice")) in run '\(run)' would "
            + "be read differently by the current choice parser (version "
            + "\(Judicial.choiceParserVersion)). This analysis used the choices as "
            + "the run stored them. To see which changed: \(checkCommand). To "
            + "analyze with the current reading: \(analyzeCommand). The run itself "
            + "is never changed."
    }

    // MARK: - Asking a remote engine

    /// How an engine says it can re-read: `analysisOptions` in its capability
    /// snapshot lists `rereadChoices`. An older engine ignores the request,
    /// so every remote request is checked before and after. Python twins:
    /// `choice_reread.CAPABILITY_KEY` / `REMOTE_OPTION` / `COMMAND_FLAG`.
    public static let capabilityKey = "analysisOptions"
    public static let remoteOption = "rereadChoices"
    /// The second analysis option: the direct experiment route's analyze
    /// reads the run named in `sourcePath` (the app's Analyze on a run's
    /// page). An engine without it analyzes its newest run. Server twin:
    /// `choice_reread.SOURCE_RUN_OPTION`.
    public static let sourceRunOption = "sourceRun"

    /// Whether an engine analyzes the run a request names.
    public static func supportsSourceRun(_ capabilities: ClusterCapabilities) -> Bool {
        capabilities.analysisOptions?.contains(sourceRunOption) == true
    }
    public static let commandFlag = "--reread-choices"

    /// The repair when a remote engine cannot (or did not) re-read. Python
    /// twin: `choice_reread.remote_repair` (identical words).
    public static let remoteRepair =
        "Bring that engine up to date (on this Mac, Refresh Engine in the local "
        + "engine's setup; for a cluster site, steerlab-cli cluster push --site <id>), "
        + "then analyze again with the choices re-read."

    /// Refuses, before anything is submitted, when the engine's capabilities
    /// do not list the re-read.
    static func requireRemoteSupport(_ capabilities: ClusterCapabilities, where server: String)
        throws
    {
        guard capabilities.analysisOptions?.contains(remoteOption) == true else {
            throw ExperimentError.refusing(
                .missingPrerequisite,
                "The engine at \(server) cannot re-read stored choices: its "
                    + "capabilities do not list \(remoteOption), so it is older than "
                    + "this client. Nothing was submitted, because that engine would "
                    + "have analyzed the stored choices instead.",
                repair: remoteRepair)
        }
    }

    /// The refusal after a submission whose answer does not confirm the
    /// re-read: that job analyzes the stored choices.
    static func remoteNotConfirmed(where server: String, jobID: String) -> ExperimentError {
        ExperimentError.refusing(
            .missingPrerequisite,
            "The engine at \(server) accepted job \(jobID) but did not confirm the "
                + "re-read, so that job analyzes the stored choices and writes no "
                + "choice-reread.json. Do not report it as an analysis with re-read "
                + "choices.",
            repair: remoteRepair)
    }

    /// The refusal before asking an engine that cannot choose the run: it
    /// would analyze its newest run instead.
    static func sourceRunUnsupported(where server: String) -> ExperimentError {
        ExperimentError.refusing(
            .missingPrerequisite,
            "The engine at \(server) cannot analyze a chosen run: its capabilities do "
                + "not list \(sourceRunOption), so it is older than this client. Nothing "
                + "was submitted, because that engine would have analyzed its newest run.",
            repair: remoteRepair)
    }

    /// The refusal after a submission whose answer does not confirm the run.
    static func sourceRunNotConfirmed(where server: String, jobID: String) -> ExperimentError {
        ExperimentError.refusing(
            .missingPrerequisite,
            "The engine at \(server) accepted job \(jobID) but did not confirm which run "
                + "it analyzes, so that job may analyze its newest run instead. Do not "
                + "report it as an analysis of the run you chose.",
            repair: remoteRepair)
    }

    /// What the app shows for an error from a remote analysis: a typed
    /// refusal's reason and its repair, so the repair is never lost.
    public static func appMessage(for error: Error) -> String {
        if let refusal = (error as? ExperimentError)?.lifecycleRefusal {
            return refusal.reason + " " + refusal.repairAction
        }
        return error.localizedDescription
    }

    // MARK: - The app's words

    /// The control beside every Analyze button.
    public static let appToggleTitle = "Re-read choices with the current parser"

    /// Its one-line explanation.
    public static let appToggleHelp =
        "Reads every stored choice again from the saved replies, for this analysis "
        + "only, and says how many changed. The run itself is never changed."

    /// Under the sentence in a re-read analysis's results.
    public static let appSectionNote =
        "The effects below use the re-read choices. choice-reread.json in this "
        + "analysis counts the changes for each condition and lists a few of the "
        + "records that changed."

    /// Appended to the finished message of an ordinary analysis when the
    /// current parser would read some stored choices differently.
    public static func appAdvice(changed: Int, storedChoices: Int) -> String {
        "\(changed) of \(plural(storedChoices, "stored choice")) would be read "
            + "differently by the current choice parser; this analysis used the "
            + "choices as the run stored them. To use the current reading, turn on "
            + "\"\(appToggleTitle)\" and analyze again."
    }

    /// The stamp an analysis directory holds, or nil when it re-read nothing.
    /// For readers that show it (the app's results): they read the stored
    /// stamp and recompute nothing.
    public static func stamp(inRunAt directory: URL) -> Stamp? {
        guard let data = try? Data(contentsOf: directory.appending(component: stampFile))
        else { return nil }
        return try? JSONDecoder().decode(Stamp.self, from: data)
    }
}
