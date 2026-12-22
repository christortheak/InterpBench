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

        // A revision is a name for the weights, not the weights: a study may
        // pin the commit its `main` was after the sweep, or pin one it never
        // named. The vector the sweep kept says which revision it was built on.
        var unsettled: String?
        let (nowRevision, thenRevision) = (required.revision, swept.revision)
        let kept = nowRevision == thenRevision
            ? nil : string(object(directory.appending(component: "\(concept).json"))?["revision"])
        let settled = settleRevision(now: nowRevision, then: thenRevision, kept: kept)
        if settled == .cannotTell {
            if let nowRevision, let thenRevision {
                unsettled =
                    "the study names model revision '\(RecipeIdentity.display(nowRevision))' and "
                    + "sweep run '\(sweepRun)' names '\(RecipeIdentity.display(thenRevision))', and "
                    + "no vector of '\(concept)' in the run shows whether they are the same commit"
            } else {
                unsettled =
                    "the model revision is pinned in only one of the study and sweep run "
                    + "'\(sweepRun)', and the run holds no vector of '\(concept)' that "
                    + "records revision \((nowRevision ?? thenRevision ?? "").prefix(12))…"
            }
        }
        swept.revision = nowRevision
        var revisions: String?
        if case .different(let measured) = settled {
            swept.revision = measured
            let (a, b) = toldApart(nowRevision ?? "", measured)
            revisions = "revision (now: \(a), in the sweep: \(b))"
        }

        var differences = RecipeIdentity.diffFields(manifest: required, artifact: swept)
            .map { difference in
                difference.hasPrefix("revision (") ? revisions ?? reworded(difference)
                    : reworded(difference)
            }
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
        if let unsettled { return .cannotTell(unsettled) }
        return .same
    }

    /// Whether `value` is spelled as a commit: `shortest` to 40 lowercase
    /// hexadecimal characters. A branch or a tag is not.
    private static func isCommit(_ value: String, shortest: Int = 7) -> Bool {
        let bytes = value.utf8
        return (shortest...40).contains(bytes.count)
            && bytes.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
    }

    private enum Revision: Equatable {
        case same
        /// The revision the sweep ran on.
        case different(String)
        case cannotTell
    }

    /// Whether the model revision `now` is the one the sweep ran on, where the
    /// study at the sweep said `then` and the vector the sweep kept records
    /// `kept`. Equal spellings are the same. Otherwise the vector decides: the
    /// same when it records `now` (a commit may be shortened), different when
    /// it records another full commit. A branch name now, a vector that
    /// records no commit, or no vector settles nothing, unless both spellings
    /// are full commits. Server twin: `recipe_since_sweep._settle_revision`.
    private static func settleRevision(now: String?, then: String?, kept: String?) -> Revision {
        if now == then { return .same }
        if let kept, !kept.isEmpty {
            // No longer pinned: the sweep ran on what it pinned.
            guard let now else { return kept == then ? .same : .cannotTell }
            if kept == now
                || (isCommit(kept) && isCommit(now)
                    && (kept.hasPrefix(now) || now.hasPrefix(kept)))
            {
                return .same
            }
            if isCommit(now), isCommit(kept, shortest: 40) { return .different(kept) }
        }
        if let now, let then, isCommit(now, shortest: 40), isCommit(then, shortest: 40) {
            return .different(then)
        }
        return .cannotTell
    }

    /// Two different revisions, shortened as every hash is, and further only
    /// as far as they still read differently.
    private static func toldApart(_ a: String, _ b: String) -> (String, String) {
        let shown = (RecipeIdentity.display(a), RecipeIdentity.display(b))
        if shown.0 != shown.1 { return shown }
        let keep = a.commonPrefix(with: b, options: .literal).count + 4
        func cut(_ value: String) -> String {
            value.count <= keep ? value : String(value.prefix(keep)) + "…"
        }
        return (cut(a), cut(b))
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

    /// Whether a promotion by hand of `concept` would find no vector of
    /// today's recipe: asked of the matcher that promotion itself uses.
    static func needsExtraction(
        _ manifest: ExperimentManifest, _ concept: String, sweepRun: String?
    ) -> Bool {
        guard let ref = manifest.concepts.first(where: { $0.name == concept }) else { return true }
        return (try? AgentPromotion.matchingVectorArtifact(
            manifest: manifest, ref: ref, experimentName: manifest.name, sweepRun: sweepRun)) == nil
    }

    private static func extractFirst(_ manifest: ExperimentManifest) -> String {
        let command = ExperimentTasks.localPinnedArtifactRefusal(manifest) == nil
            ? "steerlab-cli experiment extract \(manifest.name)"
            : "on the server engine: steerlab-server experiment extract \(manifest.name)"
        return "extract the new vector, which is not in this workspace yet (\(command)), then "
    }

    /// The two ways forward, `extractFirst` as `needsExtraction` answers.
    static func promotionRepair(
        _ manifest: ExperimentManifest, _ concept: String, layer: Int, alpha: Double,
        extractFirst: Bool = false
    ) -> String {
        "choose one: (a) sweep again, so the scores are the new vector's: "
            + sweepAgain(manifest)
            + "; or (b) " + (extractFirst ? Self.extractFirst(manifest) : "")
            + "promote the cell by hand, with your reason, and the agent carries "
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

    /// The ways forward for a condition the answer rules hold back whose
    /// recipe also changed: the held one's, which answer both. Promoting by
    /// hand needs the new vector, so where there is none yet, extracting
    /// comes first.
    private static func heldAndChangedChoices(
        _ manifest: ExperimentManifest, _ kept: HeldSweepConditions.Finding, _ finding: Finding
    ) -> String {
        let ways = HeldSweepConditions.choices(manifest.name, kept)
        guard needsExtraction(manifest, finding.concept, sweepRun: finding.sweepRun) else {
            return ways
        }
        // The command up to its cell: a conflict's choices name several cells.
        let command = HeldSweepConditions.promoteByHand(manifest.name, kept)
        let byHand = String(command[..<(command.range(of: "--cell ")?.lowerBound ?? command.endIndex)])
        return ways.replacingOccurrences(of: byHand, with: extractFirst(manifest) + byHand)
    }

    /// Freeze's `selectionEvidence` outcome: the conditions the answer rules
    /// hold back, and those whose recipe changed since their sweep. A
    /// condition that is both gets one list of choices. Server twin:
    /// `recipe_since_sweep.freeze_selection`.
    static func freezeOutcome(
        _ manifest: ExperimentManifest, name: String
    ) -> ExperimentStore.FreezeGateOutcome? {
        let held = HeldSweepConditions.draftFindings(for: manifest).filter(\.outcome.refused)
        let changed = draftFindings(for: manifest).compactMap { finding -> (Finding, [String])? in
            guard case .different(let differences) = finding.comparison else { return nil }
            return (finding, differences)
        }
        guard !changed.isEmpty else {
            return HeldSweepConditions.freezeOutcome(manifest, name: name)
        }
        let said = held.map(HeldSweepConditions.heldSentence)
            + changed.map { draftSentence($0.0, $0.1) }
        let ways = held.map { kept in
            changed.first { $0.0.condition == kept.condition }
                .map { heldAndChangedChoices(manifest, kept, $0.0) }
                ?? HeldSweepConditions.choices(name, kept)
        } + changed.filter { found in !held.contains { $0.condition == found.0.condition } }
            .map { draftChoices(manifest, $0.0) }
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

    /// `(advisory, note)` for each condition of a draft that rests on a sweep
    /// the answer rules hold back or could not check
    /// (`HeldSweepConditions.verifyAdvisories`), or whose recipe changed since
    /// or is not known not to have, as `verify` says them. A condition that is
    /// both held and changed is one note, with one list of choices; and where
    /// the answer rules' check already says that the sweep's folder is not
    /// here, that is said once. Server twin:
    /// `recipe_since_sweep.verify_advisories`.
    static func verifyAdvisories(_ manifest: ExperimentManifest) -> [(CLIAdvisory, String)] {
        var recipe = draftFindings(for: manifest)
        let refuses = ". Freeze refuses it (gate 'selectionEvidence'): "
        var out: [(CLIAdvisory, String)] = []
        for kept in HeldSweepConditions.draftFindings(for: manifest) {
            let index = recipe.firstIndex { $0.condition == kept.condition }
            switch (kept.outcome, index.map { recipe[$0].comparison }) {
            case (.unchecked, let found):
                out.append((
                    .sweepScoringUnchecked,
                    HeldSweepConditions.uncheckedAdvisory(manifest.name, kept)))
                if let index, case .cannotTell? = found { recipe.remove(at: index) }
            case (.held, .different(let differences)?), (.conflicting, .different(let differences)?):
                let finding = recipe.remove(at: index!)
                out.append((
                    .sweepRecommendationHeld,
                    HeldSweepConditions.heldSentence(kept) + "; "
                        + draftSentence(finding, differences) + refuses
                        + heldAndChangedChoices(manifest, kept, finding)))
            case (.held, _), (.conflicting, _):
                out.append((
                    .sweepRecommendationHeld,
                    HeldSweepConditions.verifyAdvisory(manifest.name, kept)))
            }
        }
        for finding in recipe {
            switch finding.comparison {
            case .same: break
            case .different(let differences):
                out.append((
                    .sweepRecommendationHeld,
                    draftSentence(finding, differences) + refuses
                        + draftChoices(manifest, finding)))
            case .cannotTell(let reason):
                out.append((.sweepScoringUnchecked, uncheckedAdvisory(finding, reason)))
            }
        }
        return out
    }

    /// What freeze says of a condition it could not check: `verify`'s notes,
    /// without those the gate refuses.
    static func freezeAdvisories(for manifest: ExperimentManifest) -> [String] {
        verifyAdvisories(manifest).filter { $0.0 == .sweepScoringUnchecked }.map(\.1)
    }
}
