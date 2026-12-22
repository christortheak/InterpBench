import Foundation

/// Projected-condition adoption from a completed sweep run (2026-08-04 —
/// the systematic close of the server-manifest-mutation family).
///
/// THE INVENTORY this family covers. A server-executed verb may write into
/// its OWN copy of a draft manifest; the results bring the run home but not
/// the mutation, and each gap surfaces as a confusing refusal downstream:
///
/// 1. `_pin_model_revision` (every model-loading verb) — revision auto-pin.
///    Comes home via `EvidenceRevisionAdoption`: evidence import (manual +
///    auto) and sweep-run discovery all reconcile it.
/// 2. Sweep completion projects `<concept>-recommended` conditions
///    (`add_conditions`). Comes home HERE: discovery adopts the run's own
///    recommendations into a still-draft local manifest, so a subsequent
///    local `run` submission carries the arms the sweep selected.
/// 3. `complete_sweep_judgment` projects the same condition shape (deferred
///    judging) — same adoption applies (the recommendations.json is the
///    carrier either way).
/// 4. Variant studies may auto-pin the default capability battery
///    (`set_protocol`) — freeze-relevant only; the local freeze path
///    re-derives its own pin, so nothing to adopt.
///
/// Rules mirror `EvidenceRevisionAdoption`: adopting completes the
/// researcher's own declared intent; a CONFLICTING local condition is
/// flagged loudly and never overwritten; frozen manifests are immutable.
///
/// A recommendation the answer rules hold back (its grid was scored, in whole
/// or in part, before them: `AgentPromotion.answerRulesDecision`, from the
/// run's own entry, snapshot, and engine) is never adopted, as the engine
/// never projects it (eighth review, B1): the outcome counts it. A held
/// winner adopts nothing and removes nothing, and neither does a concept the
/// sweep selected no cell for: an earlier sweep's recommended condition stays
/// in the draft, and the outcome names the run it came from, so the
/// researcher sees that an older winner is still selected.
public enum SweepConditionAdoption {

    /// An earlier sweep's recommended condition that this run left in the
    /// draft, because it gave no winner to use for the concept.
    public struct Kept: Equatable, Sendable {
        public let condition: String
        /// The condition's own sweep run, not the one being adopted from.
        public let sweepRun: String
    }

    public enum Outcome: Equatable, Sendable {
        /// Conditions newly adopted (count) — plus how many were already
        /// present and identical, how many recommendations were held back by
        /// the answer rules and not adopted, and the earlier sweeps'
        /// conditions that stay in the draft.
        case adopted(
            experiment: String, added: Int, alreadyPresent: Int, held: Int = 0,
            kept: [Kept] = [])
        /// Nothing adopted, and the draft unchanged: every recommendation that
        /// could be was held back by the answer rules (`held` of them).
        case heldBack(experiment: String, held: Int, kept: [Kept] = [])
        /// Nothing adopted or held back, and the draft unchanged: the run
        /// selected no cell for a concept whose earlier recommended condition
        /// stays in the draft.
        case earlierKept(experiment: String, kept: [Kept])
        /// Every projected condition is already in the local draft.
        case alreadyProjected(experiment: String)
        /// A same-named condition exists locally with a DIFFERENT cell —
        /// left untouched, named loudly.
        case conflict(experiment: String, condition: String)
        /// Nothing adopted yet, and the draft unchanged: the sweep chose for
        /// `chosen` concept(s) and its other packets are still to be judged.
        /// Completing the judgment checks the draft it was swept from, so the
        /// draft is left as it was until then.
        case awaitingJudgment(experiment: String, chosen: Int)
        /// Nothing to adopt: the run has no successful recommendations.
        case noRecommendations
        /// No same-named local experiment.
        case noLocalExperiment
        /// The local manifest is not a draft — immutable.
        case notADraft(experiment: String)
        case saveFailed(experiment: String, message: String)
    }

    /// Adopt the run's successful recommendations as `<concept>-recommended`
    /// conditions on the same-named LOCAL draft.
    @discardableResult
    public static func adoptProjectedConditions(
        fromSweepRun runDirectory: URL
    ) -> Outcome {
        guard
            let snapshotData = try? Data(
                contentsOf: runDirectory.appending(component: "experiment.json")),
            let snapshot = try? JSONDecoder().decode(
                NameOnly.self, from: snapshotData)
        else { return .noLocalExperiment }
        guard
            let run = try? SweepRunCatalog.load(directory: runDirectory)
        else { return .noRecommendations }
        let selected = run.recommendations.compactMap {
            concept, recommendation
                -> (String, ExperimentManifest.SelectionProvenance)? in
            if case .selected(let provenance) = recommendation {
                return (concept, provenance)
            }
            return nil
        }
        guard !run.recommendations.isEmpty else { return .noRecommendations }
        // A sweep that lost its judge credential at a resume can hold a
        // winner chosen before the pause beside packets still to be judged.
        // Completing those packets requires the draft the sweep ran on, so
        // nothing is written until a judgment of the sweep is accepted; the
        // completion writes the earlier winner with its own. Server twin:
        // `sweep_workflow`'s held projection.
        if !selected.isEmpty,
            run.recommendations.values.contains(where: { AgentPromotion.isAwaitingJudgment($0) }),
            Self.noAcceptedJudgment(experiment: snapshot.name, sweepRun: run.runName)
        {
            return .awaitingJudgment(experiment: snapshot.name, chosen: selected.count)
        }
        guard var manifest = try? ExperimentStore.load(name: snapshot.name)
        else { return selected.isEmpty ? .noRecommendations : .noLocalExperiment }
        guard manifest.status == .draft else {
            return selected.isEmpty
                ? .noRecommendations : .notADraft(experiment: snapshot.name)
        }
        let heldConcepts = heldConcepts(runDirectory, concepts: selected.map(\.0))
        let usable = Set(selected.map(\.0)).subtracting(heldConcepts)
        let kept = run.recommendations.keys.filter { !usable.contains($0) }.sorted()
            .compactMap { concept -> Kept? in
                let name = "\(concept)-recommended"
                guard
                    let selection = manifest.conditions.first(where: { $0.name == name })?
                        .selection,
                    selection.sweepRun != run.runName
                else { return nil }
                return Kept(condition: name, sweepRun: selection.sweepRun)
            }
        let mark = ManifestFileDocument.newMark()
        var blocks: [String: ExactJSONValue] = [:]
        if let data = try? Data(
            contentsOf: runDirectory.appending(component: "recommendations.json")),
            case .object(let read)? = ManifestFileDocument.marked(data, mark: mark)
        {
            blocks = read
        }
        var added = 0
        var present = 0
        for (concept, read) in selected.sorted(by: { $0.0 < $1.0 })
        where !heldConcepts.contains(concept) {
            // The run's whole block, as its file spells it.
            var provenance = read
            if let block = blocks[concept] {
                provenance.carried.readSpellings(block, mark: mark)
            }
            let name = "\(concept)-recommended"
            let condition = ExperimentManifest.Condition(
                name: name,
                slots: [
                    .init(
                        concept: concept,
                        layer: provenance.winningCell.layer,
                        alpha: provenance.winningCell.alpha)
                ],
                bandWidth: 1, alphaInNormUnits: true, selection: provenance)
            if let existing = manifest.conditions.first(where: { $0.name == name }) {
                let sameCell =
                    existing.slots.first?.layer == provenance.winningCell.layer
                    && existing.slots.first?.alpha == provenance.winningCell.alpha
                if sameCell {
                    present += 1
                    continue
                }
                // Loud, never overwritten: the local manifest is the source
                // of truth and a differing condition is a deliberate state.
                return .conflict(experiment: snapshot.name, condition: name)
            }
            manifest.conditions.append(condition)
            added += 1
        }
        guard added > 0 else {
            if !heldConcepts.isEmpty {
                return .heldBack(
                    experiment: snapshot.name, held: heldConcepts.count, kept: kept)
            }
            if !kept.isEmpty { return .earlierKept(experiment: snapshot.name, kept: kept) }
            return selected.isEmpty
                ? .noRecommendations : .alreadyProjected(experiment: snapshot.name)
        }
        do {
            try ExperimentStore.save(manifest)
        } catch {
            return .saveFailed(
                experiment: snapshot.name, message: "\(error)")
        }
        return .adopted(
            experiment: snapshot.name, added: added, alreadyPresent: present,
            held: heldConcepts.count, kept: kept)
    }

    /// The concepts whose recommendation in this run the answer rules hold
    /// back: the decision promotion makes, from the run's own entry (read
    /// raw, as every reader of the decision takes it), its snapshot, and its
    /// engine. Server twin: `held_sweep_conditions.projection_held`.
    static func heldConcepts(_ runDirectory: URL, concepts: [String]) -> Set<String> {
        func decode(_ name: String) -> JSONValue? {
            (try? Data(contentsOf: runDirectory.appending(component: name)))
                .flatMap { try? JSONDecoder().decode(JSONValue.self, from: $0) }
        }
        guard case .object(let entries)? = decode("recommendations.json") else { return [] }
        var snapshot = decode("experiment.json")
        if case .object? = snapshot {} else { snapshot = nil }
        var substrate: JSONValue?
        if case .object(let config)? = decode("config.json") { substrate = config["substrate"] }
        return Set(
            concepts.filter {
                AgentPromotion.answerRulesDecision(
                    block: entries[$0], snapshot: snapshot, substrate: substrate
                ).scoredBefore
            })
    }

    /// The panel's reason for a held recommendation, in plain words.
    static func heldSentence(held: Int) -> String {
        "\(held) sweep recommendation\(held == 1 ? " was" : "s were") not adopted: "
            + "\(held == 1 ? "its" : "their") grid was scored, in whole or in part, before "
            + "the answer rules, so the winner is not used automatically (it stays in the "
            + "run's recommendations.json; promote the cell by hand with your reason, declare "
            + "it as your own condition, or sweep again)"
    }

    /// Which earlier winners are still selected, and the run each came from.
    static func keptSentence(_ kept: [Kept]) -> String {
        kept.map {
            "condition '\($0.condition)' stays in the draft as an earlier sweep left it "
                + "(sweep run '\($0.sweepRun)'), so that sweep's winner is still the one selected"
        }.joined(separator: "; ")
    }

    /// Notice text for the panel — nil for the silent outcomes.
    public static func notice(
        for outcome: Outcome
    ) -> (message: String, isWarning: Bool)? {
        switch outcome {
        case .adopted(let experiment, let added, _, let held, let kept):
            let adopted =
                "adopted \(added) sweep-recommended condition\(added == 1 ? "" : "s") "
                + "into draft '\(experiment)' (the sweep projected them "
                + "on the server; the workspace is the source of truth)"
            let parts =
                [adopted] + (held > 0 ? [heldSentence(held: held)] : [])
                + (kept.isEmpty ? [] : [keptSentence(kept)])
            return (parts.joined(separator: "; "), parts.count > 1)
        case .heldBack(let experiment, let held, let kept):
            let parts = [heldSentence(held: held)] + (kept.isEmpty ? [] : [keptSentence(kept)])
            return ("draft '\(experiment)': " + parts.joined(separator: "; "), true)
        case .earlierKept(let experiment, let kept):
            return (
                "draft '\(experiment)': the newest sweep gave no winner to use here; "
                    + keptSentence(kept),
                true)
        case .awaitingJudgment(let experiment, let chosen):
            return (
                "draft '\(experiment)' is unchanged: this sweep chose for \(chosen) "
                    + "concept\(chosen == 1 ? "" : "s") and is awaiting judgment for the rest. "
                    + "Its recommended conditions are written when the judging is completed",
                false)
        case .conflict(let experiment, let condition):
            return (
                "draft '\(experiment)' already carries '\(condition)' with a "
                    + "DIFFERENT cell than the sweep recommends — left "
                    + "untouched; reconcile by hand",
                true)
        case .saveFailed(let experiment, let message):
            return ("could not save draft '\(experiment)': \(message)", true)
        case .alreadyProjected, .noRecommendations, .noLocalExperiment,
            .notADraft:
            return nil
        }
    }

    /// Whether no judgment of the sweep has been accepted yet. One that
    /// cannot be verified is not an accepted one.
    private static func noAcceptedJudgment(experiment: String, sweepRun: String) -> Bool {
        guard
            case .found(let found) = AgentPromotion.acceptedJudgments(
                experiment: experiment, sweepRun: sweepRun)
        else { return true }
        return found.isEmpty
    }

    private struct NameOnly: Decodable { let name: String }
}
