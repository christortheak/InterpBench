import Foundation

/// A sweep the Python engine parked and resumed after its development prompts,
/// its capability battery, the commit its model revision names or its
/// tokenizer came from, the precision it ran in, or a concept's direction,
/// marker file, or choice prompts had changed.
///
/// Its cells were not all scored on one version of it, so the sweep
/// finished, kept every row, and chose no winner. The run's `config.json`
/// notes carry the mark (`inputsChangedAtResume`, by concept: which input
/// changed, its digest then and now, and the cells scored before and after)
/// with the sentence its `recommendations.json` holds in place of a
/// recommendation. The criterion promotes nothing from it, and an agent a
/// person promotes by hand carries the mark.
///
/// This engine never writes the mark: its own sweep always starts in a new
/// run directory. Server twin: `sweep_inputs`; shared cases:
/// `Tests/Fixtures/cross-engine/sweep-inputs-changed.json`.
enum SweepInputsChanged {
    static let notesKey = "inputsChangedAtResume"
    /// The sentence a recommendation carries when the files its earlier rows
    /// were scored on were not recorded.
    static let notRecordedKey = "inputsNotRecordedBeforeResume"

    struct Found: Equatable {
        /// The mark without its sentence, as the certificate carries it.
        let mark: ExactJSONValue
        let note: String
        /// Each changed file with the digest the sweep began with. A changed
        /// direction is not among them: a new sweep extracts one of its own.
        let originals: [String]
        /// Each file that appeared: the sweep began without it.
        let added: [String]
        /// The model and the commit the sweep began with, when that or the
        /// tokenizer's changed.
        let model: Model?
        /// The precision the sweep began in, when that changed.
        let precision: String?
    }

    /// The inputs whose entry names the model in place of a file.
    private static let ofTheModel: Set<String> = ["model", "precision", "tokenizer"]

    struct Model: Equatable {
        let id, commit: String
    }

    private static func text(_ value: ExactJSONValue?) -> String? {
        if case .string(let found)? = value, !found.isEmpty { return found }
        return nil
    }

    /// What the finished sweep run `sweepRun` records for `concept`; nil when
    /// it records nothing, or something not of the shape the engine writes.
    static func read(sweepRun: String?, concept: String) -> Found? {
        guard let sweepRun, AgentPromotion.isPlainRunName(sweepRun),
            let data = try? Data(
                contentsOf: ExperimentStore.runsDirectory.appending(
                    components: sweepRun, "config.json")),
            case .object(let config)? = try? JSONDecoder().decode(ExactJSONValue.self, from: data),
            case .object(let notes)? = config["notes"],
            case .object(let marks)? = notes[notesKey],
            case .object(var mark)? = marks[concept],
            let note = text(mark.removeValue(forKey: "note")),
            case .array(let changed)? = mark["changed"], !changed.isEmpty
        else { return nil }
        var originals: [String] = []
        var added: [String] = []
        var model: Model?
        var tokenizersModel: Model?
        var precision: String?
        for change in changed {
            guard case .object(let entry) = change, let input = text(entry["input"]),
                let named = text(entry[ofTheModel.contains(input) ? "model" : "file"]),
                let then = text(entry["then"]), text(entry["now"]) != nil
            else { return nil }
            if input == "model" {
                model = Model(id: named, commit: then)
                continue
            }
            if input == "precision" {
                precision = then
                continue
            }
            if input == "tokenizer" {
                if let commit = text(entry["modelCommit"]), tokenizersModel == nil {
                    tokenizersModel = Model(id: named, commit: commit)
                }
                continue
            }
            if input == "direction" { continue }
            if then == "absent" {
                if !added.contains(named) { added.append(named) }
                continue
            }
            let said = "\(named) (sha256 \(then))"
            if !originals.contains(said) { originals.append(said) }
        }
        return Found(
            mark: .object(mark), note: note, originals: originals, added: added,
            model: model ?? tokenizersModel,
            precision: precision)
    }

    /// Server twin: `sweep_inputs.promotion_refusal`.
    static func refusal(_ concept: String, _ sweepRun: String, _ found: Found) -> String {
        "sweep run '\(sweepRun)' has no winner for '\(concept)' that the criterion could "
            + "promote: \(found.note)"
    }

    /// Server twin: `sweep_inputs.restore_step`. Empty where there is nothing
    /// to put back.
    static func restoreStep(_ found: Found) -> String {
        var steps: [String] = []
        if !found.originals.isEmpty {
            steps.append("restore " + found.originals.joined(separator: " and "))
        }
        if !found.added.isEmpty {
            steps.append(
                "move away " + found.added.joined(separator: " and ")
                    + ", which did not exist when the sweep began")
        }
        if let precision = found.precision {
            steps.append(
                "run the sweep at \(precision), with --dtype \(precision) on the Python "
                    + "engine's sweep command")
        }
        if let model = found.model {
            steps.append("pin the study to commit \(model.commit) of \(model.id)")
        }
        return steps.isEmpty
            ? "" : "to score every cell on the original, first " + steps.joined(separator: " and ")
    }

    /// Server twin: `sweep_inputs.promotion_repair`, in this command line's
    /// words. It cannot name a sweep run, so where the promotion was pinned to
    /// one (`pinned`) the command by hand is the Python engine's.
    static func repair(
        _ experiment: String, _ concept: String, sweepRun: String, _ found: Found, pinned: Bool
    ) -> String {
        let choice = "--cell <layer>:<alpha> --reason \"<why this cell>\""
        let byHand =
            pinned
            ? "in this workspace, with the Python engine's command line: steerlab-server "
                + "experiment promote \(experiment) \(concept) --sweep-run \(sweepRun) \(choice)"
            : "steerlab-cli experiment promote \(experiment) \(concept) \(choice)"
        let pin = found.model.map {
            ", with steerlab-cli experiment pin-revision \(experiment) \($0.commit)"
        }
        let restore = restoreStep(found)
        let first = restore.isEmpty ? "" : " (\(restore)\(pin ?? ""))"
        return "sweep again, so every cell is scored on one version\(first): "
            + AgentPromotion.sweepThenPromoteRepair(experiment, concept)
            + "; or promote a cell of this sweep by hand, with your reason: \(byHand)"
    }
}
