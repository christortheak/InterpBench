import Foundation

/// Is a concept's recipe still the one a sweep measured?
///
/// A sweep scores one direction, built by one recipe. Attaching the concept
/// again with another method, stimulus set, reading position, or pinned
/// artifact builds another direction, and the sweep's scores say nothing
/// about it. One comparison (`compare`) answers for every consumer:
/// promotion by the criterion refuses, promotion by hand goes ahead without
/// the old scores and the certificate says so (`recipeChangedSinceSweep`),
/// and freeze's `selectionEvidence` gate refuses a draft condition that rests
/// on such a sweep, as `verify` says it will.
///
/// The sweep-time recipe is read from the sweep run's own `experiment.json`,
/// which every sweep of either engine has written. Only the fields of the
/// concept's recipe (`RecipeIdentity`) and, for a concept pinned to an
/// artifact, the two hashes of the pin are compared. Where the record is
/// missing or does not say, the answer is `.cannotTell`, which is said and
/// never refused.
///
/// Server twin: `recipe_since_sweep`; shared cases:
/// `Tests/Fixtures/cross-engine/recipe-since-sweep.json`.
enum RecipeSinceSweep {
    enum Comparison: Equatable, Sendable {
        case same
        /// The changed fields, with both values.
        case different([String])
        case cannotTell(String)
    }

    /// Server twin: `recipe_since_sweep.REASON_PLACEHOLDER`.
    static let reasonPlaceholder = "<why this strength, given the recipe changed>"

    private static func object(_ url: URL) -> [String: JSONValue]? {
        guard let data = try? Data(contentsOf: url),
            case .object(let found)? = try? JSONDecoder().decode(JSONValue.self, from: data)
        else { return nil }
        return found
    }

    private static func string(_ value: JSONValue?) -> String? {
        if case .string(let text)? = value { return text }
        return nil
    }

    static func compare(
        manifest: ExperimentManifest, concept: String, sweepRun: String?
    ) -> Comparison {
        guard let sweepRun, AgentPromotion.isPlainRunName(sweepRun) else {
            return .cannotTell("the recommendation names no sweep run")
        }
        let directory = ExperimentStore.runsDirectory.appending(component: sweepRun)
        guard object(directory.appending(component: "experiment.json")) != nil else {
            return .cannotTell(
                "sweep run '\(sweepRun)' has no readable experiment.json in this "
                    + "workspace's runs/ folder")
        }
        guard let now = manifest.concepts.first(where: { $0.name == concept }) else {
            return .cannotTell("concept '\(concept)' is not attached to the study")
        }
        let unreadable = Comparison.cannotTell(
            "the recipe of '\(concept)' cannot be read from the study and the "
                + "experiment.json of sweep run '\(sweepRun)'")
        guard let sweptManifest = RunEpoch.snapshot(directory) else { return unreadable }
        guard let then = sweptManifest.concepts.first(where: { $0.name == concept }) else {
            return .cannotTell(
                "the experiment.json of sweep run '\(sweepRun)' does not describe "
                    + "concept '\(concept)'")
        }
        guard let required = try? RecipeIdentity.required(manifest: manifest, ref: now),
            var swept = try? RecipeIdentity.required(manifest: sweptManifest, ref: then)
        else { return unreadable }

        // A revision only one side pins: a study may pin its revision after a
        // sweep that ran on that same revision, so a null proves no change.
        // The vector the sweep kept says which revision it was built on.
        var unpinned: String?
        if required.revision != swept.revision,
            required.revision == nil || swept.revision == nil,
            let pinned = required.revision ?? swept.revision
        {
            let kept = object(directory.appending(component: "\(concept).json")) ?? [:]
            if string(kept["revision"]) != pinned {
                unpinned =
                    "the model revision is pinned in only one of the study and sweep run "
                    + "'\(sweepRun)', and the run holds no vector of '\(concept)' that "
                    + "records revision \(pinned.prefix(12))…"
            }
            swept.revision = required.revision
        }

        var differences = RecipeIdentity.diffFields(manifest: required, artifact: swept)
            .map(reworded)
        var unhashed = false
        if now.options.method == .pinnedArtifact, then.options.method == .pinnedArtifact {
            for (key, a, b) in [
                ("sha256SidecarHash", now.vectorArtifact?.sha256SidecarHash,
                 then.vectorArtifact?.sha256SidecarHash),
                ("sha256TensorHash", now.vectorArtifact?.sha256TensorHash,
                 then.vectorArtifact?.sha256TensorHash),
            ] {
                guard let a, let b, !a.isEmpty, !b.isEmpty else {
                    unhashed = true
                    continue
                }
                if a != b {
                    differences.append(
                        "vectorArtifact.\(key) (now: \(RecipeIdentity.display(a)), "
                            + "in the sweep: \(RecipeIdentity.display(b)))")
                }
            }
        }
        if !differences.isEmpty { return .different(differences) }
        if unhashed {
            return .cannotTell(
                "the study or sweep run '\(sweepRun)' does not record which artifact "
                    + "'\(concept)' was pinned to")
        }
        if let unpinned { return .cannotTell(unpinned) }
        return .same
    }

    /// `diffFields`' wording, with the two sides this type compares.
    private static func reworded(_ difference: String) -> String {
        var text = difference
        for (old, new) in [("(manifest: ", "(now: "), (", artifact: ", ", in the sweep: ")] {
            if let found = text.range(of: old) { text.replaceSubrange(found, with: new) }
        }
        return text
    }

    // MARK: - What is said (server twin: the same sentences, with this
    // command line's verbs)

    /// The certificate's sentence, and the core of every refusal.
    static func changedSentence(
        _ concept: String, _ sweepRun: String, _ differences: [String]
    ) -> String {
        "the recipe of '\(concept)' changed after sweep run '\(sweepRun)', whose scores "
            + "were earned by a different vector: " + differences.joined(separator: ", ")
    }

    static func cannotTellNote(_ concept: String, _ reason: String) -> String {
        "whether the recipe of '\(concept)' is still the one the sweep measured is not "
            + "known: \(reason)"
    }

    static func promotionRefusal(
        _ concept: String, _ sweepRun: String, _ differences: [String]
    ) -> String {
        "promote: \(changedSentence(concept, sweepRun, differences)). An agent promoted by "
            + "the criterion would carry that sweep's scores with a vector the sweep never "
            + "measured"
    }

    /// Sweeping the study again: on this Mac, or, for a study with a concept
    /// pinned to an artifact, on the server engine, which alone runs one.
    static func sweepAgain(_ manifest: ExperimentManifest) -> String {
        ExperimentTasks.localPinnedArtifactRefusal(manifest) == nil
            ? HeldSweepConditions.sweepAgain(manifest.name)
            : "on the server engine: steerlab-server experiment sweep \(manifest.name)"
    }

    static func promotionRepair(
        _ manifest: ExperimentManifest, _ concept: String, layer: Int, alpha: Double
    ) -> String {
        "choose one: (a) sweep again, so the scores are the new vector's: "
            + sweepAgain(manifest)
            + "; or (b) promote the cell by hand, with your reason, and the agent carries "
            + "none of the old scores: steerlab-cli experiment promote \(manifest.name) \(concept) "
            + "--cell \(HeldSweepConditions.commandCell(layer, alpha)) --reason "
            + "\"\(reasonPlaceholder)\""
    }

    struct Finding: Equatable, Sendable {
        let condition: String
        let concept: String
        let layer: Int?
        let alpha: Double?
        let sweepRun: String
        let comparison: Comparison
    }

    /// Every condition of the DRAFT `manifest` that the study runs, carries a
    /// sweep's `selection`, and is not known to rest on today's recipe, in
    /// manifest order. Empty for a study that is not a draft.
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
            // One that is not attached is verify's own violation.
            guard manifest.concepts.contains(where: { $0.name == concept }) else { return nil }
            let found = compare(manifest: manifest, concept: concept, sweepRun: selection.sweepRun)
            guard found != .same else { return nil }
            return Finding(
                condition: condition.name, concept: concept,
                layer: selection.winningCell.layer, alpha: selection.winningCell.alpha,
                sweepRun: selection.sweepRun, comparison: found)
        }
    }

    static func draftSentence(_ finding: Finding, _ differences: [String]) -> String {
        "condition '\(finding.condition)' is a sweep's recommendation for "
            + "'\(finding.concept)' (\(HeldSweepConditions.cellText(finding.layer, finding.alpha))), "
            + "and it was earned by a different recipe: "
            + changedSentence(finding.concept, finding.sweepRun, differences)
    }

    /// The two ways forward for one condition.
    static func draftChoices(_ manifest: ExperimentManifest, _ finding: Finding) -> String {
        let cell = HeldSweepConditions.Finding(
            condition: finding.condition, concept: finding.concept, layer: finding.layer,
            alpha: finding.alpha, sweepRun: finding.sweepRun, outcome: .held)
        return "for condition '\(finding.condition)', choose one: (a) sweep again, so the "
            + "recommendation is the new vector's: \(sweepAgain(manifest)); or "
            + "(b) declare the strength as your own condition under the same name, which "
            + "replaces the sweep's condition and its selection: "
            + HeldSweepConditions.declareOwn(manifest.name, cell)
    }

    /// Freeze's `selectionEvidence` outcome: the conditions the answer rules
    /// hold back, and those whose recipe changed since their sweep. A
    /// condition that is both gets the held one's ways forward, which answer
    /// both. Server twin: `recipe_since_sweep.freeze_selection`.
    static func freezeOutcome(
        _ manifest: ExperimentManifest, name: String
    ) -> ExperimentStore.FreezeGateOutcome? {
        let held = HeldSweepConditions.draftFindings(for: manifest).filter { $0.outcome == .held }
        var said = held.map(HeldSweepConditions.heldSentence)
        var ways = held.map { HeldSweepConditions.choices(name, $0) }
        var changed = false
        for finding in draftFindings(for: manifest) {
            guard case .different(let differences) = finding.comparison else { continue }
            changed = true
            said.append(draftSentence(finding, differences))
            if !held.contains(where: { $0.condition == finding.condition }) {
                ways.append(draftChoices(manifest, finding))
            }
        }
        guard changed else { return HeldSweepConditions.freezeOutcome(manifest, name: name) }
        return ExperimentStore.FreezeGateOutcome(
            gate: .selectionEvidence,
            refusal: "cannot freeze '\(name)': " + said.joined(separator: "; "),
            forced: said.joined(separator: "; "),
            repairAction: ways.joined(separator: "; and ")
                + ". Then steerlab-cli experiment freeze \(name). Freezing with --force "
                + "instead records in the frozen study, permanently, that this check was "
                + "skipped")
    }

    static func uncheckedAdvisory(_ finding: Finding, _ reason: String) -> String {
        "condition '\(finding.condition)' is a sweep's recommendation, and "
            + cannotTellNote(finding.concept, reason)
            + ". Freeze does not refuse it for this. To check, bring the sweep's results into "
            + "runs/ and verify again"
    }

    static func freezeAdvisories(for manifest: ExperimentManifest) -> [String] {
        draftFindings(for: manifest).compactMap { finding in
            guard case .cannotTell(let reason) = finding.comparison else { return nil }
            return uncheckedAdvisory(finding, reason)
        }
    }

    /// `(advisory, note)` for each finding in a draft, as `verify` says them,
    /// under the two codes a held or unchecked recommendation has.
    static func verifyAdvisories(_ manifest: ExperimentManifest) -> [(CLIAdvisory, String)] {
        draftFindings(for: manifest).compactMap { finding in
            switch finding.comparison {
            case .same: return nil
            case .different(let differences):
                return (
                    .sweepRecommendationHeld,
                    draftSentence(finding, differences)
                        + ". Freeze refuses it (gate 'selectionEvidence'): "
                        + draftChoices(manifest, finding))
            case .cannotTell(let reason):
                return (.sweepScoringUnchecked, uncheckedAdvisory(finding, reason))
            }
        }
    }
}
