import Foundation
import SteeringKit

/// The ANSWER of one generation, told apart from its reasoning once.
///
/// A generation's recorded `output` is everything the model wrote: under a
/// reasoning study that is a reasoning block and then the answer, in one
/// string. Every reader that scores what the model ANSWERED — the categorical
/// choice and the numeric parsers (`ExperimentTasks.judicialParses`),
/// generated-text battery grading (`CapabilityBattery.scoreItem`), the
/// failed-attention-check exclusion, the paired judge's two sides, the
/// per-response coder, and the re-read of stored choices (`ChoiceReread`) —
/// reads the answer this type derives, never the whole string. A reader that
/// took the whole string read the reasoning as the answer: `NO because …`
/// followed by the answer `YES` parsed as NO, and a reply with no answer at
/// all earned whatever its reasoning mentioned first.
///
/// What this type never does:
///
/// - change `output`, the sampled ids, or `finishReason`. The reading is
///   ADDED beside them (`answer`, `answerStatus` on a record);
/// - touch a generation that did not reason. A study whose reasoning is off
///   reads its whole reply as the answer exactly as it always did, even when
///   the text happens to contain a `<think>` tag, and its records gain no key;
/// - change what the text metrics (`wordCount`, `distinct2`,
///   `markerDensity`) or the reader scores (`readerScores`) measure: the
///   whole output, as for every completed study.
///
/// THE RULE: only a LEADING reasoning block is reasoning (`ReasoningSplit`,
/// the splitter the panel runner already uses). A `<think>` aside after the
/// answer, or a literal tag inside the visible answer, is content.
///
/// - With the sampled ids in hand (a generation under a declared reasoning
///   budget, which this engine decodes token by token), the boundary is the
///   first `</think>` id. A generation whose ids never cross it wrote no
///   answer.
/// - With text alone (every other generation, and every stored record), the
///   splitter finds the block, and the record's own facts settle what text
///   cannot: its `finishReason` (a reply cut off inside its reasoning has no
///   answer) and, when known, whether the prompt opened the block (then a
///   reply with no tag at all is all reasoning).
///
/// The status (`answerStatus`) is `answered`, `noAnswer` (the model stopped
/// without writing an answer), `cutOffInReasoning` (a token cap ended the
/// generation before its reasoning closed), or `unclear` (a message-channel
/// generation the Python engine could not read; this engine never writes
/// it, and reads it wherever a record carries it). Only `answered` carries
/// an answer. A reply without one is never a parsed choice and never earns
/// credit, whatever its finish reason was.
///
/// Python twin: `steerlab_server/experiment/answer_reading.py`. The two are
/// pinned to the same readings by
/// `Tests/Fixtures/cross-engine/answer-reading.json`. This engine has no
/// message-channel model, so the twin's channel boundary has no counterpart
/// here.
public struct AnswerReading: Sendable, Equatable {

    /// The record keys a reasoning generation's record gains.
    public static let answerKey = "answer"
    public static let statusKey = "answerStatus"

    public enum Status: String, Sendable, CaseIterable, Codable {
        case answered
        case noAnswer
        case cutOffInReasoning
        /// Written only by the Python engine, for a message-channel reply it
        /// could not read: no answer, for every reader.
        case unclear
    }

    /// nil when there is no answer, or — for a generation that did not
    /// reason — never: then it is the whole output.
    public let answer: String?
    public let reasoning: String?
    /// nil for a generation that did not reason: nothing was split.
    public let status: Status?

    /// Why a stored record's reading is not settled by its text: an older
    /// record of a study that reasons, written without its own reading.
    /// Python twin: `answer_reading.UNSETTLED_KINDS`.
    public enum Unsettled: String, Sendable, CaseIterable, Codable {
        /// A reply with no reasoning tag at all, when no probed capability
        /// record says whether the template opens the block in the prompt:
        /// all reasoning, or a direct answer.
        case promptFormUnknown
        /// An agent arm's reply written before agents recorded the level
        /// they ran at (`agentReasoningEffort`): it may not have reasoned.
        case agentReasoningUnknown
    }
    /// For a stored record read from text: why its reading is not settled,
    /// else nil. An unsettled reading carries the whole output, as every
    /// earlier release read it, and no status.
    public let unsettled: Unsettled?
    /// Whether the generation got past its reasoning: true when it answered
    /// (an empty answer included, then `noAnswer`) or reasoned in no block
    /// at all, false when it ended inside its reasoning, nil for a reading
    /// this rule did not make (a generation that did not reason, a stored
    /// record). What a panel tells a turn whose reasoning closed on nothing
    /// apart from one whose reasoning never closed by. Python twin:
    /// `AnswerReading.reached_answer`.
    public let reachedAnswer: Bool?

    public init(
        answer: String?, reasoning: String?, status: Status?, unsettled: Unsettled? = nil,
        reachedAnswer: Bool? = nil
    ) {
        self.answer = answer
        self.reasoning = reasoning
        self.status = status
        self.unsettled = unsettled
        self.reachedAnswer = reachedAnswer
    }

    /// Whether the generation reasoned and was read as such.
    public var structured: Bool { status != nil }
    public var hasAnswer: Bool { answer != nil }

    /// What a reader that scores the answer reads: the answer, or the empty
    /// string when there is none.
    public var text: String { answer ?? "" }

    /// A generation that did not reason: the whole output is the answer.
    public static func unstructured(_ output: String) -> AnswerReading {
        AnswerReading(answer: output, reasoning: nil, status: nil)
    }

    private static func answered(_ answer: String, reasoning: String?) -> AnswerReading {
        if ReasoningSplit.trimmingWhitespace(answer).isEmpty {
            return AnswerReading(
                answer: nil, reasoning: reasoning, status: .noAnswer, reachedAnswer: true)
        }
        return AnswerReading(
            answer: answer, reasoning: reasoning, status: .answered, reachedAnswer: true)
    }

    private static func unanswered(reasoning: String?, finishReason: String?) -> AnswerReading {
        let cut = finishReason.map(ExperimentTasks.FinishReason.isCutOff) ?? false
        return AnswerReading(
            answer: nil, reasoning: reasoning, status: cut ? .cutOffInReasoning : .noAnswer,
            reachedAnswer: false)
    }

    /// The answer, the reasoning, and the answer status of one generation.
    ///
    /// `reasoning` says whether the generation was asked to reason (or ran on
    /// a template that always does); false reads the whole output as the
    /// answer, unchanged. `tokenIDs` with `thinkCloseID` gives the true
    /// boundary; `decode` decodes the answer ids when the text carries no
    /// closing tag where the ids do. `decodeReasoning` decodes the ids before
    /// the true close (all of them when the ids never crossed it), so the
    /// reasoning a panel keeps ends at the true boundary too, without a
    /// leading opening tag the model wrote; without it the reasoning is the
    /// text's, which a literal `</think>` can cut short (nothing scored reads
    /// it). Python twin: `answer_reading.read` with
    /// `answer_reading.reasoning_of_decoded` (without its message-channel
    /// boundary).
    public static func read(
        _ output: String, reasoning: Bool, finishReason: String? = nil,
        opensInPrompt: Bool? = nil, tokenIDs: [Int]? = nil, thinkCloseID: Int? = nil,
        decode: (([Int]) -> String)? = nil,
        decodeReasoning: (([Int]) -> String)? = nil
    ) -> AnswerReading {
        func reasoningOfIDs(_ ids: [Int], before end: Int?) -> String? {
            guard let decodeReasoning else { return nil }
            let text = decodeReasoning(end.map { Array(ids[..<$0]) } ?? ids)
            guard let opened = ReasoningSplit.leadingOpenEnd(text) else { return text }
            return ReasoningSplit.slice(text, opened)
        }
        guard reasoning else { return unstructured(output) }
        let found = ReasoningSplit.split(output)
        if let ids = tokenIDs, !ids.isEmpty, let close = thinkCloseID {
            guard let at = ids.firstIndex(of: close) else {
                // The ids never left the reasoning. One exception: a model
                // whose prompt did NOT open the block, and which wrote no
                // block of its own, answered directly.
                if opensInPrompt == false, found.state == .none {
                    return answered(output, reasoning: nil)
                }
                return unanswered(
                    reasoning: reasoningOfIDs(ids, before: nil) ?? found.reasoning ?? output,
                    finishReason: finishReason)
            }
            // The ids crossed the boundary, so they decide where the answer
            // starts. The text's own split is used only when the ids cannot
            // be decoded here; a literal `</think>` the reasoning wrote as
            // text never moves the boundary.
            if let decode {
                return answered(
                    decode(Array(ids[(at + 1)...])),
                    reasoning: reasoningOfIDs(ids, before: at)
                        ?? (found.state == .closed ? found.reasoning : nil))
            }
            if found.state == .closed {
                return answered(found.answer, reasoning: found.reasoning)
            }
            return answered(output, reasoning: nil)
        }
        // Text alone.
        switch found.state {
        case .closed:
            return answered(found.answer, reasoning: found.reasoning)
        case .unclosed:
            return unanswered(reasoning: found.reasoning, finishReason: finishReason)
        case .none:
            if opensInPrompt == true
                || finishReason == ExperimentTasks.FinishReason.lengthInReasoning
            {
                return unanswered(reasoning: output, finishReason: finishReason)
            }
            return answered(output, reasoning: nil)
        }
    }

    // MARK: - Live generations

    /// Whether a generation reasons: its effort is on, or its template
    /// reasons whatever is declared (a raw completion never reaches the
    /// template). Python twin: the test in `answer_reading.live_reader`.
    static func reasons(
        effort: ReasoningEffort, modelID: String,
        promptMode: ExperimentManifest.PromptMode
    ) -> Bool {
        effort.isOn
            || MultiAgentRunner.templateAlwaysReasons(modelID: modelID, promptMode: promptMode)
    }

    // MARK: - Stored records

    /// What a completed run says about how its generations reasoned: the
    /// study's declared effort (`reasoningEffort`, or the legacy
    /// `qwenThinkingEnabled`), and, when a probed capability record says so,
    /// whether its template opens the reasoning block in the prompt. Python
    /// twin: `answer_reading.RunFacts`.
    public struct RunFacts: Sendable, Equatable {
        /// As declared, verbatim (a malformed value is kept, and reads as
        /// reasoning, as the Python twin's does).
        public var effort: String
        public var opensInPrompt: Bool?

        public init(effort: String = ReasoningEffort.off.rawValue, opensInPrompt: Bool? = nil) {
            self.effort = effort
            self.opensInPrompt = opensInPrompt
        }

        /// The effort a manifest's settings declare: a non-off
        /// `reasoningEffort` wins, else a legacy `qwenThinkingEnabled: true`
        /// means xhigh, else the value as spelled, else off. Python twin:
        /// `prompt_render.read_reasoning_effort`.
        static func effort(declared: String?, legacyThinking: Bool) -> String {
            let off = ReasoningEffort.off.rawValue
            if let declared, declared != off { return declared }
            if legacyThinking { return ReasoningEffort.legacyThinking.rawValue }
            return declared ?? off
        }

        public static func fromSettings(
            _ settings: [String: Any]?, opensInPrompt: Bool? = nil
        ) -> RunFacts {
            guard let settings else { return RunFacts() }
            let declared: String? =
                switch settings["reasoningEffort"] {
                case nil, is NSNull: nil
                case let text as String: text
                case let other?: "\(other)"
                }
            let legacy = (settings["qwenThinkingEnabled"] as? Bool) ?? false
            return RunFacts(
                effort: effort(declared: declared, legacyThinking: legacy),
                opensInPrompt: opensInPrompt)
        }

        /// The facts of a run from its own settings (the manifest snapshot in
        /// its `experiment.json`), with whether its template opens the block
        /// in the prompt read from the capability view a gate reads
        /// (`ModelCapabilitiesStore.resolve`): the workspace's record when
        /// there is one, else the id heuristic, which reads no template and
        /// so says nothing here. Never throws: what cannot be read stays
        /// unknown, and a record whose reading depends on it is flagged
        /// unsettled (`ofRecord`). Python twin: `RunFacts.for_run`.
        public static func forRun(_ settings: [String: Any]?, workspaceRoot: URL?) -> RunFacts {
            guard let settings else { return RunFacts() }
            var opens: Bool?
            if let modelID = settings["modelID"] as? String, !modelID.isEmpty,
                settings["promptMode"] as? String
                    != ExperimentManifest.PromptMode.rawCompletion.rawValue
            {
                let revision = settings["modelRevision"] as? String
                opens =
                    (workspaceRoot.map {
                        ModelCapabilitiesStore.resolve(
                            modelID: modelID, revision: revision, root: $0)
                    } ?? ModelCapabilities.heuristicView(modelID: modelID, revision: revision))
                    .thinkOpenInPrompt
            }
            return fromSettings(settings, opensInPrompt: opens)
        }

        /// `forRun` from a run directory's `experiment.json`.
        public static func forRun(directory: URL, workspaceRoot: URL?) -> RunFacts {
            let settings =
                (try? Data(contentsOf: directory.appending(component: "experiment.json")))
                .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            return forRun(settings, workspaceRoot: workspaceRoot)
        }

        /// `forRun` from a decoded manifest.
        public static func forManifest(
            _ manifest: ExperimentManifest, workspaceRoot: URL?
        ) -> RunFacts {
            var settings: [String: Any] = [
                "modelID": manifest.modelID,
                "qwenThinkingEnabled": manifest.qwenThinkingEnabled ?? false,
            ]
            if let effort = manifest.reasoningEffort { settings["reasoningEffort"] = effort }
            if let revision = manifest.modelRevision { settings["modelRevision"] = revision }
            if let mode = manifest.promptMode { settings["promptMode"] = mode.rawValue }
            return forRun(settings, workspaceRoot: workspaceRoot)
        }

        static func effortReasons(_ effort: String) -> Bool {
            !effort.isEmpty && effort != ReasoningEffort.off.rawValue
        }

        /// Whether this record's generation reasoned: an agent arm by the
        /// level it ran at (`agentReasoningEffort`), every other arm by the
        /// study's effort. A panel turn is never read as reasoning here.
        public func reasons(_ record: [String: Any]) -> Bool {
            if AnswerReading.isPanelTurn(record) { return false }
            if let agent = record["agentReasoningEffort"] as? String {
                return Self.effortReasons(agent)
            }
            return Self.effortReasons(effort)
        }
    }

    /// A panel turn flattened into a run's records. Its `output` is already
    /// the answer the panel routed; it is never split again. Python twin:
    /// `answer_reading.is_panel_turn`.
    public static func isPanelTurn(_ record: [String: Any]) -> Bool {
        record["reasoningStatus"] != nil || record["turnID"] != nil
    }

    /// A stored record's reading. A record that carries its own
    /// (`answerStatus`), written when it was generated, wins. An older record
    /// is read by text, with its own `finishReason`, under `facts`; without
    /// facts, or for a study that did not reason, the whole output is the
    /// answer. An older record whose text cannot settle its reading
    /// (`Unsettled`) keeps the whole output and says why. Python twin:
    /// `answer_reading.of_record`.
    public static func ofRecord(_ record: [String: Any], facts: RunFacts?) -> AnswerReading {
        let output = (record["output"] as? String) ?? ""
        if let raw = record[statusKey] as? String, let status = Status(rawValue: raw) {
            guard status == .answered, let answer = record[answerKey] as? String else {
                return AnswerReading(
                    answer: nil, reasoning: nil,
                    status: status == .answered ? .noAnswer : status)
            }
            return AnswerReading(answer: answer, reasoning: nil, status: .answered)
        }
        guard let facts, facts.reasons(record) else { return unstructured(output) }
        if let unsettled = unsettled(record, facts: facts) {
            return AnswerReading(answer: output, reasoning: nil, status: nil, unsettled: unsettled)
        }
        return read(
            output, reasoning: true, finishReason: record["finishReason"] as? String,
            opensInPrompt: facts.opensInPrompt)
    }

    /// An agent arm's record names the artifact it was cast from; one
    /// written before 2026-11-08 carries no `agentReasoningEffort` beside it.
    static let agentArmKey = "variantArtifactPath"

    /// Why a stored record of a reasoning study cannot be read from its text
    /// alone, or nil: an agent arm's record without `agentReasoningEffort`
    /// (it may have run with reasoning off), or a reply with no tag at all
    /// when the prompt form is unknown (unless the record says it was cut
    /// off inside its reasoning). Python twin: `answer_reading._unsettled`.
    static func unsettled(_ record: [String: Any], facts: RunFacts) -> Unsettled? {
        if record[agentArmKey] != nil, record["agentReasoningEffort"] == nil {
            return .agentReasoningUnknown
        }
        if facts.opensInPrompt != nil { return nil }
        if record["finishReason"] as? String == ExperimentTasks.FinishReason.lengthInReasoning {
            return nil
        }
        let output = (record["output"] as? String) ?? ""
        guard ReasoningSplit.split(output).state == .none else { return nil }
        return .promptFormUnknown
    }

    /// What a reader that scores the answer reads from a stored record.
    /// Python twin: `answer_reading.answer_text`.
    public static func answerText(_ record: [String: Any], facts: RunFacts?) -> String {
        ofRecord(record, facts: facts).text
    }

    // MARK: - What a run's records say about how they were read

    private static func storedChoiceReadWhole(_ record: [String: Any], facts: RunFacts) -> Bool {
        record["parsedChoice"] != nil && record["output"] != nil && record["error"] == nil
            && record["instrument"] == nil && record[statusKey] == nil && facts.reasons(record)
    }

    /// How many sampled records hold a stored `parsedChoice` read from the
    /// whole reply although the generation reasoned: records of a reasoning
    /// study written without `answerStatus`. Panel turns and records that
    /// did not reason never count. Both kinds `storedChoicesCounts` tells
    /// apart are counted. Python twin: `stored_choices_read_whole`.
    public static func storedChoicesReadWhole(
        _ records: [[String: Any]], facts: RunFacts?
    ) -> Int {
        guard let facts else { return 0 }
        return records.count { storedChoiceReadWhole($0, facts: facts) }
    }

    /// The stored choices `storedChoicesReadWhole` counts, told apart: the
    /// ones `--reread-choices` reads from their answer, and, per
    /// `Unsettled` kind, the ones whose text cannot settle the reading,
    /// which the re-read keeps as stored. Python twin:
    /// `stored_choices_counts`.
    public struct StoredChoiceCounts: Equatable, Sendable {
        public var rereadable = 0
        public var promptFormUnknown = 0
        public var agentReasoningUnknown = 0
    }

    public static func storedChoicesCounts(
        _ records: [[String: Any]], facts: RunFacts?
    ) -> StoredChoiceCounts {
        var counts = StoredChoiceCounts()
        guard let facts else { return counts }
        for record in records where storedChoiceReadWhole(record, facts: facts) {
            switch unsettled(record, facts: facts) {
            case nil: counts.rereadable += 1
            case .promptFormUnknown: counts.promptFormUnknown += 1
            case .agentReasoningUnknown: counts.agentReasoningUnknown += 1
            }
        }
        return counts
    }

    /// The advisory `analyze` gives when it reads such stored choices as
    /// they are, one part per kind with a nonzero count: the ones the
    /// re-read reads from their answer, naming `--reread-choices`; the ones
    /// whose prompt form is unknown, naming the capability probe that
    /// settles them; and an agent arm's from before agents recorded their
    /// level, which nothing settles. nil when there are none. Advisory
    /// only. Python twin: `stored_choices_advisory` (the same words, pinned
    /// by the shared contract's `sentences.storedChoicesAdvisoryCases`).
    public static func storedChoicesAdvisory(
        _ records: [[String: Any]], facts: RunFacts?
    ) -> String? {
        let counts = storedChoicesCounts(records, facts: facts)
        var parts: [String] = []
        if counts.rereadable > 0 {
            parts.append(
                "\(counts.rereadable) stored choice(s) in this reasoning run were read from "
                    + "the whole reply, reasoning included, by an engine that predates reading "
                    + "the answer alone (their records carry no answerStatus). This analysis "
                    + "uses them as stored. Re-run analyze with --reread-choices to read each "
                    + "one from its answer; the run itself is never changed.")
        }
        if counts.promptFormUnknown > 0 {
            parts.append(
                "\(counts.promptFormUnknown) stored choice(s) in this reasoning run were read "
                    + "from the whole reply, and their text cannot settle the reading: each "
                    + "reply has no reasoning tag at all, and no capability record says whether "
                    + "the model's template opens the reasoning block in the prompt, so the "
                    + "reply may be all reasoning or a direct answer. This analysis uses them "
                    + "as stored, and --reread-choices keeps them as they are. Probe the model "
                    + "(model capabilities --probe) so a capability record says whether its "
                    + "template opens the reasoning block in the prompt, then analyze again.")
        }
        if counts.agentReasoningUnknown > 0 {
            parts.append(
                "\(counts.agentReasoningUnknown) stored choice(s) of agent arms in this "
                    + "reasoning run were read from the whole reply, and their text cannot "
                    + "settle the reading: they were written before agents recorded the level "
                    + "they ran at (agentReasoningEffort), so they may not have reasoned. This "
                    + "analysis uses them as stored, and --reread-choices keeps them as they "
                    + "are; nothing settles them, so read their results knowing it.")
        }
        return parts.isEmpty ? nil : parts.joined(separator: " ")
    }

    /// Which reading a judged evaluation's sides used, on a study that
    /// reasons (`sideReading` on the judge and coding reports; absent on a
    /// study that does not reason): `answer` when every pair (or coded
    /// record) was read on answers, `wholeOutput` when every one was read
    /// whole because a record's reading is not settled, `mixed` when both.
    /// This engine has no resumed evaluation to continue under whole
    /// outputs. Python twins: `SIDE_READING_KEY`, `SIDES_ANSWER`,
    /// `SIDES_WHOLE_OUTPUT`, `SIDES_MIXED`.
    public static let sideReadingKey = "sideReading"
    public static let sidesAnswer = "answer"
    public static let sidesWholeOutput = "wholeOutput"
    public static let sidesMixed = "mixed"
    /// What an evaluation read, counted (`sideReadings`). Python twin:
    /// `SIDE_READINGS_KEY`.
    public static let sideReadingsKey = "sideReadings"

    /// The line a judged evaluation of a reasoning study logs. Python twin:
    /// `side_reading_note`.
    public static let sideReadingNote =
        "the judged sides are each record's answer alone, never its reasoning "
        + "(sideReading: answer)"

    /// Whether any sampled record of a run reasoned: one that carries its
    /// own reading, or one the run's facts say reasoned. Python twin:
    /// `run_reasons`.
    public static func runReasons(_ records: [[String: Any]], facts: RunFacts?) -> Bool {
        records.contains {
            $0["output"] != nil && $0["instrument"] == nil && $0["error"] == nil
                && ($0[statusKey] != nil || facts?.reasons($0) == true)
        }
    }

    /// `ofRecord` for one JSONL line; a line that is not a JSON object reads
    /// as an empty, unstructured reply.
    public static func ofRecord(jsonLine: Data, facts: RunFacts?) -> AnswerReading {
        let record =
            (try? JSONSerialization.jsonObject(with: jsonLine)) as? [String: Any] ?? [:]
        return ofRecord(record, facts: facts)
    }
}

// MARK: - Both sides of a judged pair, read one way

extension AnswerReading {
    /// What a paired judge is shown for one pair, and why. Python twin:
    /// `answer_reading.PairSides`.
    public struct PairSides: Sendable, Equatable {
        public let baseline: String
        public let variant: String
        /// `sidesAnswer` or `sidesWholeOutput`, for both sides.
        public let reading: String
        public let baselineUnsettled: Unsettled?
        public let variantUnsettled: Unsettled?

        /// The kinds a judgment row carries (`unsettled`) for a pair read
        /// whole because a side is not settled; nil for every other pair, so
        /// its row keeps its bytes.
        public var rowUnsettled: [String]? {
            let kinds = Set([baselineUnsettled, variantUnsettled].compactMap { $0?.rawValue })
            return kinds.isEmpty ? nil : kinds.sorted()
        }
    }

    private static func wholeOutput(_ record: [String: Any]) -> String {
        (record["output"] as? String) ?? ""
    }

    /// Both sides of one judged pair, read ONE way: each record's answer
    /// when both readings are settled, else both whole outputs, reasoning
    /// included. A judge never compares one side's answer with the other's
    /// whole reply. Python twin: `answer_reading.pair_sides`.
    public static func pairSides(
        _ baseline: [String: Any], _ variant: [String: Any], facts: RunFacts?
    ) -> PairSides {
        let b = ofRecord(baseline, facts: facts)
        let v = ofRecord(variant, facts: facts)
        if b.unsettled != nil || v.unsettled != nil {
            return PairSides(
                baseline: wholeOutput(baseline), variant: wholeOutput(variant),
                reading: sidesWholeOutput,
                baselineUnsettled: b.unsettled, variantUnsettled: v.unsettled)
        }
        return PairSides(
            baseline: b.text, variant: v.text, reading: sidesAnswer,
            baselineUnsettled: nil, variantUnsettled: nil)
    }

    /// What an evaluation actually read (`sideReadings`): units (`pairs` or
    /// `records`) by reading, and the unresolved records by kind, each
    /// record once. Python twin: `answer_reading.readings_summary`.
    public struct ReadingsSummary: Codable, Sendable, Equatable {
        public var unit: String
        public var answer: Int
        public var wholeOutput: Int
        public var unsettled: [String: Int]
    }

    public static func readingsSummary(
        unit: String, readings: [String], unsettled: [Unsettled]
    ) -> ReadingsSummary {
        var counts = Dictionary(uniqueKeysWithValues: Unsettled.allCases.map { ($0.rawValue, 0) })
        for kind in unsettled { counts[kind.rawValue, default: 0] += 1 }
        return ReadingsSummary(
            unit: unit,
            answer: readings.filter { $0 == sidesAnswer }.count,
            wholeOutput: readings.filter { $0 == sidesWholeOutput }.count,
            unsettled: counts)
    }

    /// The one `sideReading` a summary earns. Python twin:
    /// `answer_reading.summary_side_reading`.
    public static func summarySideReading(_ summary: ReadingsSummary) -> String {
        if summary.wholeOutput == 0 { return sidesAnswer }
        if summary.answer == 0 { return sidesWholeOutput }
        return sidesMixed
    }

    /// The loud line an evaluation prints BEFORE any input reaches a judge
    /// or a coder, when some units are read whole because a record's reading
    /// is not settled; nil otherwise. The same words as the Python twin,
    /// `answer_reading.whole_output_warning` (pinned by the shared contract).
    public static func wholeOutputWarning(_ summary: ReadingsSummary) -> String? {
        let whole = summary.wholeOutput
        let form = summary.unsettled[Unsettled.promptFormUnknown.rawValue] ?? 0
        let arm = summary.unsettled[Unsettled.agentReasoningUnknown.rawValue] ?? 0
        guard whole > 0, form > 0 || arm > 0 else { return nil }
        let answered = summary.answer
        let total = whole + answered
        var reasons: [String] = []
        if form > 0 {
            reasons.append(
                "\(form) record(s) have no reasoning tag and no capability record "
                    + "says whether the model's template opens the reasoning block in "
                    + "the prompt (promptFormUnknown)")
        }
        if arm > 0 {
            reasons.append(
                "\(arm) agent-arm record(s) were written before agents recorded "
                    + "the level they ran at (agentReasoningUnknown)")
        }
        let head: String
        let rest: String
        if summary.unit == "records" {
            head =
                "WARNING: \(whole) of \(total) coded record(s) are read whole, "
                + "reasoning included, because their reading is not settled: "
                + reasons.joined(separator: "; ") + ". The coder reads them as releases "
                + "before 2026-12-19 did"
            rest =
                answered > 0
                ? "; the other \(answered) record(s) are read as each record's answer alone"
                : ""
        } else {
            head =
                "WARNING: \(whole) of \(total) judged pair(s) are shown whole "
                + "on both sides, reasoning included, because a side's reading "
                + "is not settled: " + reasons.joined(separator: "; ") + ". A judge never "
                + "compares one side's answer with the other's whole reply, so "
                + "each such pair is read whole on both sides, as releases "
                + "before 2026-12-19 judged it"
            rest =
                answered > 0
                ? "; the other \(answered) pair(s) are judged on each record's answer alone"
                : ""
        }
        var repairs: [String] = []
        if form > 0 {
            repairs.append(
                "Probing the model (model capabilities --probe) settles "
                    + "promptFormUnknown; run a fresh evaluate after it.")
        }
        if arm > 0 {
            repairs.append(
                "Nothing settles agentReasoningUnknown, so read these results knowing it.")
        }
        return head + rest + " (sideReading: \(summarySideReading(summary))). "
            + repairs.joined(separator: " ")
    }
}
