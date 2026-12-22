import Foundation

/// What a finished sweep does to its draft, and what it leaves standing there.
///
/// A sweep removes nothing it did not write. Its winner is written as
/// `<concept>-recommended` where nothing stands under that name, or over an
/// earlier sweep's own projection, which the run records. A condition with no
/// `selection` was declared by a person and stays; so does an earlier sweep's
/// when this one selected no cell. The sweep's log and its result say which,
/// and the freeze review says when an earlier choice is still the one a
/// freeze would use. Server twin: `held_sweep_conditions` (`draft_notes`,
/// `earlier_choice_advisories`), the same sentences with that client's verbs.
enum SweepDraftNotes {
    /// Write a sweep's winner into its draft, unless a person declared a
    /// condition under its name. The earlier projection it replaces is
    /// recorded in the run's folder first (the run is still being written):
    /// the epoch guard reads it, so promoting from this run is not refused
    /// for the replacement the run makes here.
    static func project(
        _ condition: ExperimentManifest.Condition, into manifest: inout ExperimentManifest,
        runDirectory: URL
    ) throws {
        let standing = manifest.conditions.filter { $0.name == condition.name }
        guard standing.allSatisfy({ $0.selection != nil }) else { return }
        try RunEpoch.recordReplaced(standing, in: runDirectory)
        manifest.conditions.removeAll { $0.name == condition.name }
        manifest.conditions.append(condition)
    }

    /// A finished sweep's change to its draft: each winner `project` takes,
    /// written in the one draft edit every setter goes through
    /// (`ExperimentStore.updateDraft`), so nothing a person saved while the
    /// grid ran is lost. Returns the study as it then stands. A draft that
    /// takes no winner, and a study that is no longer a draft, is not written.
    static func write(
        _ winners: [ExperimentManifest.Condition], experiment: String, runDirectory: URL
    ) throws -> ExperimentManifest {
        let current = try ExperimentStore.load(name: experiment)
        let taken = winners.contains { winner in
            current.conditions.filter { $0.name == winner.name }
                .allSatisfy { $0.selection != nil }
        }
        guard current.status == .draft, taken else { return current }
        return try ExperimentStore.updateDraft(name: experiment) { draft in
            for winner in winners {
                try project(winner, into: &draft, runDirectory: runDirectory)
            }
        }
    }

    /// One sentence for each concept whose result is not in the draft.
    static func notes(
        for manifest: ExperimentManifest,
        recommendations: [String: SweepRunCatalog.Recommendation], sweepRun: String
    ) -> [String] {
        guard manifest.status == .draft else { return [] }
        let executed = Set(ExperimentTasks.effectiveConditionNames(for: manifest))
        // Promoting is offered only where the epoch guard would let it pass
        // with the draft as it is now.
        let promotable =
            RunEpoch.refusal(
                verb: "promote", experiment: manifest.name,
                liveHash: ExperimentStore.manifestHash(manifest),
                runDirectory: ExperimentStore.runsDirectory.appending(component: sweepRun),
                liveManifest: manifest) == nil
        return recommendations.sorted { $0.key < $1.key }.compactMap { concept, result in
            guard
                let standing = manifest.conditions.first(where: {
                    $0.name == "\(concept)-recommended"
                })
            else { return nil }
            switch result {
            case .selected(let provenance):
                guard standing.selection == nil else { return nil }
                return ownConditionKept(
                    manifest.name, concept: concept, layer: provenance.winningCell.layer,
                    alpha: provenance.winningCell.alpha, standing: standing,
                    promotable: promotable)
            case .failure(let message):
                guard !message.hasPrefix(awaiting), let run = standing.selection?.sweepRun,
                    run != sweepRun, executed.contains(standing.name)
                else { return nil }
                return earlierChoiceStands(
                    concept: concept, standing: standing, sweepRun: sweepRun, held: false)
            }
        }
    }

    /// How the string a deferred sweep leaves in place of a recommendation
    /// begins: nothing is decided yet.
    static let awaiting = "awaiting judgment"

    private static func standingCell(
        _ condition: ExperimentManifest.Condition, _ concept: String
    ) -> String {
        let slot = condition.slots.first { $0.concept == concept }
        return HeldSweepConditions.cellText(slot?.layer, slot?.alpha)
    }

    /// A winner the draft did not take, because a person declared a condition
    /// under its name.
    static func ownConditionKept(
        _ name: String, concept: String, layer: Int, alpha: Double,
        standing: ExperimentManifest.Condition, promotable: Bool
    ) -> String {
        let cell = HeldSweepConditions.commandCell(layer, alpha)
        return "⚠︎ the draft kept your own condition '\(concept)-recommended' "
            + "(\(standingCell(standing, concept))), which a person declared. This "
            + "sweep's winner for '\(concept)' is \(HeldSweepConditions.cellText(layer, alpha)); "
            + "it is recorded in recommendations.json and was not written into the draft. "
            + "To take the winner instead, declare its cell under the same name "
            + "(steerlab-cli experiment declare-condition \(name) \(concept)-recommended "
            + "--slots \(concept):\(cell) --alpha-units norm)"
            + (promotable
                ? " or promote it to an agent (steerlab-cli experiment promote "
                    + "\(name) \(concept))" : "")
    }

    /// A sweep gave the draft nothing for `concept`, and another sweep's
    /// recommendation is still there.
    static func earlierChoiceStands(
        concept: String, standing: ExperimentManifest.Condition, sweepRun: String, held: Bool,
        conflicting: Bool = false
    ) -> String {
        let other = standing.selection?.sweepRun ?? "?"
        let which = other < sweepRun ? "an earlier" : "a later"
        let why =
            conflicting ? "its accepted judgments disagree"
            : held
            ? "its recommendation is held back by the answer rules" : "it selected no cell"
        return "⚠︎ sweep run '\(sweepRun)' gave the draft nothing for '\(concept)' (\(why)), "
            + "so condition '\(concept)-recommended' (\(standingCell(standing, concept))) from "
            + "\(which) sweep, run '\(other)', is still in the draft, and is still the choice "
            + "a freeze would use"
    }

    // MARK: - The freeze review

    private static func decode(_ url: URL) -> JSONValue? {
        (try? Data(contentsOf: url)).flatMap { try? JSONDecoder().decode(JSONValue.self, from: $0) }
    }

    private static func object(_ url: URL) -> [String: JSONValue]? {
        guard case .object(let fields)? = decode(url) else { return nil }
        return fields
    }

    /// The newest sweep of `experiment` after `sweepRun` that decided
    /// `concept`, when it gave the draft nothing. Server twin:
    /// `held_sweep_conditions._later_decision`.
    private static func laterDecision(
        _ experiment: String, concept: String, after sweepRun: String
    ) -> (run: String, held: Bool, conflicting: Bool)? {
        let runs = ExperimentStore.runsDirectory
        let names =
            ((try? FileManager.default.contentsOfDirectory(
                atPath: runs.path(percentEncoded: false))) ?? [])
            .filter { $0 > sweepRun && $0.contains("-sweep") }.sorted().reversed()
        for run in names {
            let directory = runs.appending(component: run)
            guard RunEpoch.isSweepRun(directory),
                let snapshot = object(directory.appending(component: "experiment.json")),
                snapshot["name"] == .string(experiment)
            else { continue }
            var entry = object(directory.appending(component: "recommendations.json"))?[concept]
            if case .string(let message)? = entry, message.hasPrefix(awaiting) {
                switch AgentPromotion.completedJudgment(
                    experiment: experiment, concept: concept, sweepRun: run)
                {
                case .completed(let judged): entry = judged.raw
                case .conflicting: return (run, false, true)
                case .none, .unusable: continue
                }
            }
            switch entry {
            case .string?: return (run, false, false)
            case .object?:
                let held = AgentPromotion.answerRulesDecision(
                    block: entry, snapshot: .object(snapshot),
                    substrate: object(directory.appending(component: "config.json"))?["substrate"]
                ).scoredBefore
                return held ? (run, true, false) : nil
            default: continue
            }
        }
        return nil
    }

    /// What the freeze review says of a draft that still runs an earlier
    /// sweep's recommendation after a later sweep of the same concept gave
    /// the draft nothing. Never a refusal. Server twin:
    /// `held_sweep_conditions.earlier_choice_advisories`.
    static func earlierChoiceAdvisories(for manifest: ExperimentManifest) -> [String] {
        guard manifest.status == .draft else { return [] }
        let executed = Set(ExperimentTasks.effectiveConditionNames(for: manifest))
        return manifest.conditions.compactMap { condition in
            guard executed.contains(condition.name), let run = condition.selection?.sweepRun,
                let concept = condition.slots.first?.concept,
                condition.name == "\(concept)-recommended",
                let later = laterDecision(manifest.name, concept: concept, after: run)
            else { return nil }
            return earlierChoiceStands(
                concept: concept, standing: condition, sweepRun: later.run, held: later.held,
                conflicting: later.conflicting)
        }
    }

    /// What the freeze review says of a study its run would
    /// refuse for declaring no arm (`noMeasuredConditionsProblem`, the same
    /// explanation, which names the command), or nil. Freezing it stays
    /// allowed. Server twin: `study_admission.nothing_to_run_advisory`.
    static func nothingToRunAdvisory(_ manifest: ExperimentManifest) -> String? {
        guard let problem = ExperimentStore.noMeasuredConditionsProblem(manifest) else {
            return nil
        }
        let name = manifest.name
        guard manifest.status == .draft else {
            return "this frozen study's run is refused: \(problem). A frozen study takes no "
                + "new arm; to run one, copy the study and add an arm to the copy: "
                + "steerlab-cli experiment duplicate \(name) \(name)-v2"
        }
        return "this draft can be frozen, but its run is refused as it stands: \(problem). A "
            + "frozen study takes no new arm, so if you plan to run it, add one before freezing"
    }
}
