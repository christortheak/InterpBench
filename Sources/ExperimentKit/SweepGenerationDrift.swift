import Foundation
import SteeringKit

/// What a sweep run records when it was continued from a checkpoint under
/// settings other than its study's (`generationDriftAtContinuation` in its
/// `config.json` notes, and in each recommendation), read for the app and
/// for promotion.
///
/// Only the Python engine continues a sweep from a checkpoint, so only it
/// writes the record; this engine reads it from a sweep run fetched into the
/// workspace, shows its note beside the recommendation, and carries it onto
/// a promoted agent's certificate (`AgentPromotion`). Python twins:
/// `sweep_workflow.GENERATION_DRIFT_KEY`, `generation_drift_note`, and
/// `_settings_phrase`; the shared cases are
/// `Tests/Fixtures/cross-engine/sweep-generation-drift.json`.
///
/// The reader is tolerant where the Python one need not be: an entry it
/// cannot phrase is passed over, never a reason to refuse a promotion.
public enum SweepGenerationDrift {
    public static let entriesKey = "generationDriftAtContinuation"
    public static let noteKey = "generationDriftNote"

    /// Every cell ran under the settings its checkpoint's cells ran under.
    static let predatesRecord = "checkpointPredatesRecord"
    static let recordedKept = "recordedSettingsKept"
    /// Some cells ran under one setting and the rest under another.
    static let mixed = "mixedGrid"
    /// Never written into a run: what promotion reads for a sweep of a
    /// reasoning study that COMPLETED with no record of its generation
    /// settings (`AgentPromotion.completedBeforeRecordEntry`). Its
    /// `ranUnder` is the thinking switch alone where the run's engine
    /// establishes it, else empty with `ranUnderUnknown` true. Python twin:
    /// `sweep_workflow.DRIFT_COMPLETED_BEFORE_RECORD`.
    static let completedBeforeRecord = "completedBeforeRecord"
    static let ranUnderUnknownKey = "ranUnderUnknown"
    /// Where a `completedBeforeRecord` entry's rendered level was read
    /// from: the run's own capability stamp, or the model's name alone (an
    /// inference, said to be one). Python twin:
    /// `sweep_workflow.RENDERING_READ_FROM_KEY`.
    static let renderingReadFromKey = "renderingReadFrom"
    static let renderingFromStamp = "runCapabilityStamp"
    static let renderingFromModelName = "modelName"
    /// On a mixed entry: the earlier settings' record could not be read
    /// (`previousRecord` keeps it verbatim, when there was one). Python twin:
    /// `sweep_workflow.PREVIOUS_UNREADABLE_KEY`.
    static let previousUnreadableKey = "previousUnreadable"

    /// The entries as sentences a reader of a recommendation sees, or nil
    /// when there are none. Only readable entries (`readable`) are phrased.
    /// Python twin: `sweep_workflow.generation_drift_note`.
    public static func note(_ entries: JSONValue?) -> String? {
        var sentences: [String] = []
        for e in readableEntries(entries) {
            guard case .string(let kind)? = e["kind"] else { continue }
            if kind == completedBeforeRecord, let ran = devPrompts(e["ranUnder"]),
                let study = devPrompts(e["studySettings"])
            {
                sentences.append(
                    e[ranUnderUnknownKey] == .bool(true)
                        ? "The settings this sweep's cells ran under are not recorded: it "
                            + "completed without a record of its generation settings, and "
                            + "nothing in the run establishes them; the study declares "
                            + settingsPhrase(study) + "."
                        : "This sweep's cells ran under " + settingsPhrase(ran)
                            + ", not the study's declared " + settingsPhrase(study)
                            + ": it completed under an engine that did not record its "
                            + "generation settings, and an engine of that version gave "
                            + "every generation the thinking switch alone."
                            + (e[renderingReadFromKey] == .string(renderingFromModelName)
                                ? " How the model's template rendered that switch is "
                                    + "inferred from the model's name alone: the run records "
                                    + "no reading of its template."
                                : ""))
            } else if kind == predatesRecord || kind == recordedKept,
                let ran = devPrompts(e["ranUnder"]), let study = devPrompts(e["studySettings"])
            {
                sentences.append(
                    "This sweep's cells ran under " + settingsPhrase(ran)
                        + ", not the study's declared " + settingsPhrase(study)
                        + (kind == predatesRecord
                            ? ": it was checkpointed before the engine recorded its "
                                + "generation settings, and continued under the settings its "
                                + "completed cells ran under."
                            : ": it continued under the settings recorded at its "
                                + "checkpoint."))
            } else if kind == mixed, let previous = devPrompts(e["previous"]),
                let continued = devPrompts(e["continuedUnder"])
            {
                // A `cellsUnderPrevious` that is not a list names no rows.
                var cells = 0
                if case .array(let named)? = e["cellsUnderPrevious"] { cells = named.count }
                // A record the engine could not read is kept verbatim under
                // `previousRecord`, and its `previous` is an empty shape:
                // said as what it is, never as "reasoning effort None".
                let earlier =
                    e[previousUnreadableKey] == .bool(true)
                    ? "settings whose record could not be read" : settingsPhrase(previous)
                sentences.append(
                    "This grid is mixed: \(cells) row(s) completed before a checkpoint ran "
                        + "under " + earlier + ", and the rest under "
                        + settingsPhrase(continued)
                        + " (the earlier settings could not be reproduced; "
                        + "\(entriesKey) names the cells).")
            }
        }
        return sentences.isEmpty ? nil : sentences.joined(separator: " ")
    }

    /// Whether a drift entry has the settings its kind's sentence reads: an
    /// object of a known kind whose settings objects (`ranUnder` and
    /// `studySettings` for a whole-grid kind, `previous` and
    /// `continuedUnder` for a mixed grid) each carry a `devPrompts` object.
    /// Every reader here (the note, the continued level, the certificate's
    /// tail, and the entries the certificate copies) sees only these.
    /// Python twin: `sweep_workflow.readable_drift_entry`.
    static func readable(_ entry: JSONValue) -> Bool {
        guard case .object(let e) = entry, case .string(let kind)? = e["kind"] else {
            return false
        }
        let needed: [String]
        switch kind {
        case predatesRecord, recordedKept, completedBeforeRecord:
            needed = ["ranUnder", "studySettings"]
        case mixed: needed = ["previous", "continuedUnder"]
        default: return false
        }
        return needed.allSatisfy { devPrompts(e[$0]) != nil }
    }

    /// The readable entries of a drift record, in order; none when the
    /// record is not a list. Python twin: `promote._sweep_run_generation_drift`.
    static func readableEntries(_ entries: JSONValue?) -> [[String: JSONValue]] {
        guard case .array(let list)? = entries else { return [] }
        return list.filter(readable).compactMap {
            if case .object(let e) = $0 { return e }
            return nil
        }
    }

    /// The readable entries as the record a certificate copies.
    static func readableRecord(_ entries: JSONValue?) -> JSONValue {
        .array(readableEntries(entries).map(JSONValue.object))
    }

    /// The level every cell of a sweep continued under its checkpoint's
    /// settings ran at, as a promoted agent spells it (effort, thinking),
    /// when the last readable whole-grid entry says so; nil otherwise, a
    /// mixed grid included (its effort is the study's; only its rendering
    /// differs). The level is what the cells' input actually carried:
    /// `ranUnder.devPrompts.renderedReasoningEffort` (a template with a
    /// thinking switch and no levels renders the legacy `xhigh` as `on`),
    /// else its `reasoningEffort` when the rendered value is not a level.
    /// `off` gives an agent that does not think. With neither readable, nil,
    /// and the certificate says the level could not be read. Python twin:
    /// `promote._sweep_run_continued_level`.
    static func continuedLevel(
        _ entries: JSONValue?
    ) -> (effort: ReasoningEffort?, thinking: Bool)? {
        guard let last = wholeEntries(entries).last,
            let dev = devPrompts(last["ranUnder"])
        else { return nil }
        for key in ["renderedReasoningEffort", "reasoningEffort"] {
            guard case .string(let spelled)? = dev[key],
                let effort = ReasoningEffort(rawValue: spelled)
            else { continue }
            return effort == .off ? (nil, false) : (effort, true)
        }
        return nil
    }

    /// The tail a promoted agent's certificate adds to the note: that the
    /// level could not be read, or the level the agent took and, when its
    /// cells shared one budget between reasoning and answer, that a run of
    /// the study reasons under the study's own budget. Read from the
    /// readable entries only. Python twin: the tail in
    /// `promote._stamp_promotion_drift`.
    static func certificateTail(_ entries: JSONValue?, sweptEffort: ReasoningEffort?) -> String {
        let whole = wholeEntries(entries)
        if !whole.isEmpty, continuedLevel(entries) == nil {
            return " The level its cells ran at could not be read from the record; the "
                + "agent takes the level the sweep's snapshot declares."
        }
        // The cells' input carried no thinking (a rendered `off`): the agent
        // does not think, and the certificate says so.
        if !whole.isEmpty, let level = continuedLevel(entries), level.effort == nil,
            !level.thinking
        {
            return " The agent does not think: its cells' input carried no thinking."
        }
        guard let last = whole.last, let sweptEffort else {
            return " The agent thinks at the study's level; the winning cell may have run "
                + "under either setting."
        }
        let shared = !truthy(devPrompts(last["ranUnder"])?["reasoningMaxTokens"])
        return " The agent thinks at reasoning effort \(sweptEffort.rawValue), the level its "
            + "cells ran at"
            + (shared
                ? "; in a run of this study it reasons under the study's own reasoning "
                    + "budget, where its cells shared one budget between reasoning and answer."
                : ".")
    }

    /// The readable whole-grid entries (every readable entry that is not a
    /// mixed grid), in order.
    static func wholeEntries(_ entries: JSONValue?) -> [[String: JSONValue]] {
        readableEntries(entries).filter {
            if case .string(let kind)? = $0["kind"] { return kind != mixed }
            return false
        }
    }

    private static func devPrompts(_ settings: JSONValue?) -> [String: JSONValue]? {
        guard case .object(let object)? = settings,
            case .object(let dev)? = object["devPrompts"]
        else { return nil }
        return dev
    }

    /// One generation-settings record in words. Python twin:
    /// `sweep_workflow._settings_phrase` (values spelled as Python prints
    /// them).
    static func settingsPhrase(_ dev: [String: JSONValue]) -> String {
        let effort = dev["reasoningEffort"]
        let rendered = dev["renderedReasoningEffort"]
        var words = "reasoning effort \(spelled(effort))"
        if let rendered, rendered != .null, rendered != effort ?? .null {
            words += " (rendered as \(spelled(rendered)))"
        }
        if truthy(dev["reasoningMaxTokens"]) {
            words += " with a reasoning budget of \(spelled(dev["reasoningMaxTokens"])) "
                + "tokens beside an answer budget of \(spelled(dev["maxTokens"]))"
        } else {
            words += " under one budget of \(spelled(dev["maxTokens"])) tokens shared "
                + "by reasoning and answer"
        }
        return words
    }

    private static func spelled(_ value: JSONValue?) -> String {
        switch value {
        case nil, .null?: return "None"
        case .string(let text)?: return text
        case .bool(let flag)?: return flag ? "True" : "False"
        case .number(let number)?:
            if number.isFinite, number == number.rounded(), abs(number) < 1e15 {
                return String(Int(number))
            }
            return "\(number)"
        case let other?: return other.displayString
        }
    }

    private static func truthy(_ value: JSONValue?) -> Bool {
        switch value {
        case nil, .null?: return false
        case .bool(let flag)?: return flag
        case .number(let number)?: return number != 0
        case .string(let text)?: return !text.isEmpty
        case .array(let list)?: return !list.isEmpty
        case .object(let object)?: return !object.isEmpty
        }
    }
}
