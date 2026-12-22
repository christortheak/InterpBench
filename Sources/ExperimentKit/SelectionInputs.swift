import Foundation
import SteeringKit

/// Are the files a sweep's selection was scored on still the study's?
///
/// A draft pins its development prompts and its capability battery only when
/// it is frozen, and pins whatever the files hold then. A file edited after
/// the sweep finished would leave the frozen study naming one battery and the
/// winner of another. One comparison (`compare`) holds what the selection was
/// scored on to what the draft would be frozen with: promotion by the
/// criterion refuses, promotion by hand goes ahead without the sweep's scores
/// and the certificate says why (`inputsChangedSinceSweep`), and freeze's
/// `selectionEvidence` gate refuses a draft condition that rests on such a
/// selection, as `verify` says it will.
///
/// The sweep's result stays true of the files it ran on: nothing here is
/// asked when a sweep ends or is adopted, and no recorded evidence changes.
/// What was not recorded is refused by nothing. A frozen study is never
/// decided again.
///
/// Server twin: `selection_inputs`; shared cases:
/// `Tests/Fixtures/cross-engine/selection-inputs.json`.
enum SelectionInputs {
    /// One input that is another file now. `then` or `now` is nil where a
    /// scoring file did not exist; `fileThen` is nil where the sweep's record
    /// of the path is not here.
    struct Change: Equatable, Sendable {
        let words: String
        let file: String?
        let now: String?
        let fileThen: String?
        let then: String?
        /// The `set-sweep-grid` flag that names the study's file again, where
        /// putting the original bytes back is not enough (another path, or a
        /// hash the draft pins).
        var flag: String?
        /// The same for choice prompts, which the sweep's selection names: the
        /// step that names the original again.
        var selectionStep: String?
    }

    enum Comparison: Equatable, Sendable {
        case same
        case different([Change])
        /// The names of the inputs the sweep does not record.
        case notRecorded([String])

        var changes: [Change] {
            if case .different(let changes) = self { return changes }
            return []
        }
    }

    /// The kinds of input, which are the ones freeze pins. Server twin:
    /// `manifest.sweep_input_pin_surface`.
    private struct Input {
        let hashKey, fileKey, words, flag: String
        let file: KeyPath<ExperimentManifest.SweepSpec, String>
        let pin: KeyPath<ExperimentManifest.SweepSpec, String?>
    }
    private static let devPromptsKey = "devPromptsHash"
    private static var inputs: [Input] {
        [
            Input(
                hashKey: devPromptsKey, fileKey: "devPromptsFile", words: "development prompts",
                flag: "--dev-prompts", file: \.devPromptsFile, pin: \.devPromptsHash),
            Input(
                hashKey: "batteryHash", fileKey: "batteryFile", words: "capability battery",
                flag: "--battery", file: \.batteryFile, pin: \.batteryHash),
        ]
    }

    static let scoringWords = "scoring file"
    /// The key of a run's record, in `config.json`'s notes and as a journal
    /// line's `kind`. Server twin: `sweep_inputs.RECORD_KEY`.
    static let recordKey = "sweepInputs"
    /// Server twin: `selection_inputs.REASON_PLACEHOLDER`.
    static let reasonPlaceholder = "<why this strength, given the files changed>"

    /// What this engine's sweep records when it starts: the two files every
    /// cell is scored on and, by concept, the file that decides the objective.
    /// `markers` (the bytes of each concept's marker file, absent where it has
    /// none) and `choices` are what the sweep scores with, so nothing is read
    /// again here. Server twin: `sweep_inputs.record`, whose model commit this
    /// engine's load cannot say.
    static func record(
        _ manifest: ExperimentManifest, _ spec: ExperimentManifest.SweepSpec,
        devPromptsHash: String, batteryHash: String, markers: [String: Data],
        choices: [String: SweepSelectionRule.ChoiceSet] = [:]
    ) -> [String: Any] {
        var scoring: [String: Any] = [:]
        for concept in manifest.concepts.map(\.name) {
            let found: [String: JSONValue]
            switch metric(manifest) {
            case "markerDensity":
                found = entry(
                    "markers", ExperimentStore.markersRelativePath(concept: concept),
                    markers[concept].map(ExperimentStore.sha256Hex))
            case "logprobShift":
                guard let chosen = choices[concept] else { continue }
                found = entry("choicePrompts", chosen.file, chosen.hash)
            default: continue
            }
            scoring[concept] = found.mapValues { value -> Any in
                if case .string(let text) = value { return text }
                return NSNull()
            }
        }
        var record: [String: Any] = [
            "devPromptsFile": spec.devPromptsFile, "devPromptsHash": devPromptsHash,
            "batteryFile": spec.batteryFile, "batteryHash": batteryHash,
        ]
        if !scoring.isEmpty { record["scoring"] = scoring }
        return record
    }

    private static func metric(_ manifest: ExperimentManifest) -> String {
        manifest.sweep?.selection?.objective?.metric ?? "markerDensity"
    }

    /// One scoring file, in the shape a record holds; a null hash means no
    /// such file.
    private static func entry(_ key: String, _ file: String, _ hash: String?)
        -> [String: JSONValue]
    {
        ["\(key)File": .string(file), "\(key)Hash": hash.map(JSONValue.string) ?? .null]
    }

    private static func object(_ data: Data?) -> [String: JSONValue]? {
        guard let data,
            case .object(let found)? = try? JSONDecoder().decode(JSONValue.self, from: data)
        else { return nil }
        return found
    }

    private static func text(_ value: JSONValue?) -> String? {
        if case .string(let found)? = value, !found.isEmpty { return found }
        return nil
    }

    /// What `concept` would be scored with today, in the shape a sweep records
    /// under `sweepInputs.scoring[concept]`: a flat object whose `…Hash` keys
    /// pair with `…File` keys, a null hash meaning no such file. Only the
    /// files that decide the study's objective are here: every sweep reports
    /// marker densities, and an edit to a marker file cannot change the winner
    /// of a sweep that selects by a judge. A recorded key that is not in this
    /// answer is not compared. Server twin: `selection_inputs.live_scoring`.
    static func liveScoring(
        _ manifest: ExperimentManifest, _ concept: String
    ) -> [String: JSONValue] {
        func present(_ key: String, _ file: String) -> [String: JSONValue] {
            entry(
                key, file,
                (try? Data(contentsOf: ExperimentStore.resolveProjectPath(file)))
                    .map(ExperimentStore.sha256Hex))
        }
        switch metric(manifest) {
        case "markerDensity":
            return present("markers", ExperimentStore.markersRelativePath(concept: concept))
        case "logprobShift":
            guard let sweep = manifest.sweep,
                let chosen = ExperimentStore.sweepChoicePinEntries(sweep).last(where: {
                    $0.concept == nil || $0.concept == concept
                })
            else { return [:] }
            return present("choicePrompts", chosen.file)
        default:
            return [:]
        }
    }

    /// What the selection was scored on: the record written when the sweep
    /// started, replaced by any a resume journaled before the first row. Every
    /// cell shares the baseline of the development prompts and the battery, so
    /// for those it is the first row of any concept; for the concept's own
    /// scoring files it is the concept's own first row, its baseline included,
    /// as the server's `sweep_inputs.history` counts them. A hash the sweep's
    /// own study pinned was enforced, and so is a record too.
    /// The development prompts are on the selection block itself, wherever
    /// the run is.
    private static func scoredOn(
        _ selection: ExperimentManifest.SelectionProvenance, _ concept: String
    ) -> [String: JSONValue] {
        var record: [String: JSONValue] = [:]
        func add(_ found: [String: JSONValue]) {
            record.merge(found.filter { $0.value != .null }) { $1 }
        }
        if AgentPromotion.isPlainRunName(selection.sweepRun) {
            let directory = ExperimentStore.runsDirectory.appending(component: selection.sweepRun)
            func read(_ file: String) -> Data? {
                try? Data(contentsOf: directory.appending(component: file))
            }
            if case .object(let spec)? = object(read("experiment.json"))?["sweep"] { add(spec) }
            if case .object(let notes)? = object(read("config.json"))?["notes"],
                case .object(let found)? = notes[recordKey]
            {
                add(found)
            }
            var scored = false
            for line in (read("sweep-progress.jsonl") ?? Data()).split(separator: UInt8(ascii: "\n")) {
                guard let entry = object(Data(line)) else { continue }
                if entry["kind"] == .string("row") {
                    scored = true
                    if case .object(let row)? = entry["row"], row["concept"] == .string(concept) {
                        break
                    }
                } else if entry["kind"] == .string(recordKey) {
                    if !scored { add(entry) }
                    record["scoring"] = entry["scoring"]
                }
            }
        }
        if !selection.devPromptsHash.isEmpty {
            record[devPromptsKey] = .string(selection.devPromptsHash)
        }
        return record
    }

    /// `manifest` with the sweep block its saved draft has. Freeze pins the
    /// files before its gates run, and that pin is not the researcher's: it is
    /// gone when the freeze refuses, so no repair has to undo it.
    static func asSaved(_ manifest: ExperimentManifest, name: String) -> ExperimentManifest {
        guard let sweep = (try? ExperimentStore.load(name: name))?.sweep else { return manifest }
        var saved = manifest
        saved.sweep = sweep
        return saved
    }

    /// The files `selection` (a sweep's block for `concept`) was scored on
    /// against those the draft would be frozen with: the hash it pins, else
    /// the file it names. `scoring` is `liveScoring`'s answer unless given.
    /// `.same` for a study that is not a draft, and for one whose freeze pins
    /// no sweep file.
    static func compare(
        manifest: ExperimentManifest, concept: String,
        selection: ExperimentManifest.SelectionProvenance?,
        scoring: [String: JSONValue]? = nil
    ) -> Comparison {
        guard manifest.status == .draft, let spec = manifest.sweep, let selection,
            ExperimentStore.conceptMachineryOperative(manifest)
        else { return .same }
        let recorded = scoredOn(selection, concept)
        var changes: [Change] = []
        var unrecorded: [String] = []
        for input in inputs {
            let file = spec[keyPath: input.file]
            let pin = spec[keyPath: input.pin].flatMap { $0.isEmpty ? nil : $0 }
            let fileThen = text(recorded[input.fileKey])
            guard let then = text(recorded[input.hashKey]) else {
                unrecorded.append(input.words)
                continue
            }
            // A file that is not there is freeze's own refusal.
            let now = pin ?? (try? Data(contentsOf: ExperimentStore.resolveProjectPath(file)))
                .map(ExperimentStore.sha256Hex)
            guard let now, now != then else { continue }
            changes.append(
                Change(
                    words: input.words, file: file, now: now, fileThen: fileThen, then: then,
                    flag: pin != nil || (fileThen != nil && file != fileThen) ? input.flag : nil))
        }
        if case .object(let concepts)? = recorded["scoring"],
            case .object(let scored)? = concepts[concept]
        {
            let live = scoring ?? liveScoring(manifest, concept)
            for key in scored.keys.sorted() where key.hasSuffix("Hash") {
                guard let present = live[key] else { continue }
                let fileKey = key.dropLast("Hash".count) + "File"
                let (then, now) = (text(scored[key]), text(present))
                guard then != now else { continue }
                let file = text(live[String(fileKey)])
                var change = Change(
                    words: scoringWords, file: file, now: now,
                    fileThen: text(scored[String(fileKey)]), then: then)
                if fileKey == "choicePromptsFile", then != nil, let original = change.fileThen,
                    file != original
                {
                    change.selectionStep = nameChoicesAgain(
                        manifest.name, concept, recorded, original)
                }
                changes.append(change)
            }
        }
        if !changes.isEmpty { return .different(changes) }
        return unrecorded.isEmpty ? .same : .notRecorded(unrecorded)
    }

    /// How the draft comes to name choice prompts `file` again, as the swept
    /// study did: one file for the whole study, or one for each concept, which
    /// no flag writes. Server twin: `selection_inputs._name_choices_again`.
    private static func nameChoicesAgain(
        _ name: String, _ concept: String, _ recorded: [String: JSONValue], _ file: String
    ) -> String {
        if case .object(let selection)? = recorded["selection"],
            case .object(let objective)? = selection["objective"],
            case .object(let files)? = objective["choicePromptsFiles"],
            text(files[concept]) != nil
        {
            return "name \(file) for '\(concept)' again under choicePromptsFiles in the "
                + "study's sweep selection"
        }
        return "name it in the sweep's selection again: steerlab-cli experiment "
            + "set-sweep-selection \(name) --objective logprobShift --choice-prompts "
            + ModelVariantArtifact.shellQuoted(file)
    }

    // MARK: - What is said (server twin: the same sentences, with this
    // command line's verbs)

    private static func version(_ digest: String?) -> String {
        digest.map { "sha256 \($0.prefix(12))…" } ?? "no file"
    }

    static func changeWords(_ change: Change) -> String {
        if let file = change.file, let then = change.fileThen, file != then {
            return "\(change.words) (now \(file), \(version(change.now)); in the sweep "
                + "\(then), \(version(change.then)))"
        }
        return change.words + ((change.file ?? change.fileThen).map { " \($0)" } ?? "")
            + " (now \(version(change.now)), in the sweep \(version(change.then)))"
    }

    /// The certificate's sentence, and the core of every refusal.
    static func changedSentence(_ concept: String, _ sweepRun: String, _ changes: [Change]) -> String {
        "what sweep run '\(sweepRun)' was scored on for '\(concept)' has changed since: "
            + changes.map(changeWords).joined(separator: ", ")
    }

    /// How to put the originals back: in words, for no command does it, and
    /// with the command that names them again where the draft names another.
    static func restoreStep(_ name: String, _ changes: [Change]) -> String {
        var (back, gone, flags): ([String], [String], [String]) = ([], [], [])
        for change in changes {
            if let then = change.then {
                if change.fileThen == nil, change.words != scoringWords {
                    back.append("the \(change.words) the sweep read (sha256 \(then))")
                } else {
                    back.append(
                        "the original \(change.fileThen ?? change.file ?? "") (sha256 \(then))")
                }
            } else {
                gone.append(change.file ?? "")
            }
            if let flag = change.flag, let file = change.fileThen ?? change.file {
                flags.append("\(flag) \(ModelVariantArtifact.shellQuoted(file))")
            }
        }
        var steps: [String] = []
        if !back.isEmpty { steps.append("restore " + back.joined(separator: " and ")) }
        if !gone.isEmpty {
            steps.append(
                "remove " + gone.joined(separator: " and ") + ", which the sweep did not have")
        }
        if !flags.isEmpty {
            steps.append(
                "name it in the study again: steerlab-cli experiment set-sweep-grid \(name) "
                    + flags.joined(separator: " "))
        }
        steps += changes.compactMap(\.selectionStep)
        return steps.joined(separator: ", and ")
    }

    static func promotionRefusal(
        _ concept: String, _ sweepRun: String, _ changes: [Change]
    ) -> String {
        "promote: \(changedSentence(concept, sweepRun, changes)). An agent promoted by the "
            + "criterion would carry that sweep's scores in a study that no longer holds the "
            + "files they were earned on"
    }

    private static func choose(_ ways: [String]) -> String {
        let lettered = zip(["a", "b", "c"], ways).map { "(\($0)) \($1)" }
        return "choose one: " + lettered.dropLast().joined(separator: "; ") + "; or "
            + (lettered.last ?? "")
    }

    private static func again(_ manifest: ExperimentManifest, _ what: String) -> String {
        "sweep again, so \(what) is made on the present files: "
            + RecipeSinceSweep.sweepAgain(manifest)
    }

    /// The ways forward. `pinnedRun` where the promotion named its sweep run,
    /// which only the Python engine's command takes.
    static func promotionRepair(
        _ manifest: ExperimentManifest, _ concept: String, layer: Int, alpha: Double,
        _ changes: [Change], pinnedRun: String? = nil
    ) -> String {
        let byHand = (pinnedRun == nil ? "" : "on the engine that holds the sweep's run: ")
            + HeldSweepConditions.promoteByHand(
                manifest.name, concept, .init(layer: layer, alpha: alpha), sweepRun: pinnedRun)
        let criterion = byHand[..<(byHand.range(of: " --cell ")?.lowerBound ?? byHand.endIndex)]
        return choose([
            "\(restoreStep(manifest.name, changes)), then promote again: \(criterion)",
            again(manifest, "the selection"),
            "promote the cell by hand, with your reason, and the agent carries none of the old "
                + "scores: "
                + byHand.replacingOccurrences(
                    of: HeldSweepConditions.reasonPlaceholder, with: reasonPlaceholder),
        ])
    }

    /// Joined to another check's repair, one of whose ways keeps the sweep's
    /// scores: that way needs the original files too. Empty where they are
    /// the study's.
    static func alsoChanged(_ name: String, _ comparison: Comparison) -> String {
        guard case .different(let changes) = comparison else { return "" }
        return " (to keep the sweep's scores, also put back what they were earned on: "
            + restoreStep(name, changes) + ")"
    }

    struct Finding: Equatable, Sendable {
        let condition, concept: String
        let layer: Int?
        let alpha: Double?
        let sweepRun: String
        let comparison: Comparison
    }

    /// Every condition of the DRAFT `manifest` that the study runs, carries a
    /// sweep's `selection`, and is not known to rest on the study's own
    /// files, in manifest order.
    static func draftFindings(for manifest: ExperimentManifest) -> [Finding] {
        guard manifest.status == .draft else { return [] }
        let executed = Set(ExperimentTasks.effectiveConditionNames(for: manifest))
        return manifest.conditions.compactMap { condition in
            guard executed.contains(condition.name), let selection = condition.selection,
                !selection.sweepRun.isEmpty
            else { return nil }
            var concept = condition.slots.first?.concept ?? ""
            if concept.isEmpty {
                concept =
                    condition.name.hasSuffix("-recommended")
                    ? String(condition.name.dropLast("-recommended".count)) : condition.name
            }
            let found = compare(manifest: manifest, concept: concept, selection: selection)
            guard found != .same else { return nil }
            return Finding(
                condition: condition.name, concept: concept,
                layer: selection.winningCell.layer, alpha: selection.winningCell.alpha,
                sweepRun: selection.sweepRun, comparison: found)
        }
    }

    static func draftSentence(_ finding: Finding) -> String {
        "condition '\(finding.condition)' is a sweep's recommendation for "
            + "'\(finding.concept)' (\(HeldSweepConditions.cellText(finding.layer, finding.alpha))), "
            + "and "
            + changedSentence(finding.concept, finding.sweepRun, finding.comparison.changes)
    }

    /// The ways forward for one condition.
    static func draftChoices(_ manifest: ExperimentManifest, _ finding: Finding) -> String {
        "for condition '\(finding.condition)', "
            + choose([
                restoreStep(manifest.name, finding.comparison.changes),
                again(manifest, "the recommendation"),
                "declare the strength as your own condition under the same name, which replaces "
                    + "the sweep's condition and its selection: "
                    + HeldSweepConditions.declareOwn(
                        manifest.name, finding.concept,
                        .init(layer: finding.layer, alpha: finding.alpha)),
            ])
    }

    /// `verify`'s notes with what this type found: one refused note and one
    /// unchecked note at most for a condition, so what was found joins the
    /// note of its kind the condition already has. Each note opens with its
    /// condition's name.
    ///
    /// A file the sweep did not record adds no note of its own. Every sweep of
    /// an earlier build is such a sweep, there is nothing its researcher did or
    /// can put right short of sweeping again, and nothing is refused for it: it
    /// is said only where the condition already has a note that something about
    /// its sweep could not be checked. Server twin: `selection_inputs.joined`.
    static func joined(
        _ manifest: ExperimentManifest, _ notes: [(CLIAdvisory, String)]
    ) -> [(CLIAdvisory, String)] {
        let refuses = ". Freeze refuses it (gate 'selectionEvidence'): "
        let passes = ". Freeze does not refuse it for this. "
        var out = notes
        func insert(_ text: String, before marker: String, at index: Int) {
            guard let found = out[index].1.range(of: marker) else { return }
            out[index].1.insert(contentsOf: text, at: found.lowerBound)
        }
        for finding in draftFindings(for: manifest) {
            func index(_ code: CLIAdvisory) -> Int? {
                out.firstIndex {
                    $0.0 == code && $0.1.hasPrefix("condition '\(finding.condition)' is ")
                }
            }
            let refused = index(.sweepRecommendationHeld)
            switch finding.comparison {
            case .same: break
            case .different:
                if let refused {
                    insert("; " + draftSentence(finding), before: refuses, at: refused)
                } else {
                    out.append((
                        .sweepRecommendationHeld,
                        draftSentence(finding) + refuses + draftChoices(manifest, finding)))
                }
            case .notRecorded(let names):
                if let unchecked = index(.sweepScoringUnchecked) {
                    insert(
                        ". Nor is it known whether the study still holds the "
                            + names.joined(separator: " and the ") + " that sweep was scored on",
                        before: passes, at: unchecked)
                }
            }
        }
        return out
    }
}
