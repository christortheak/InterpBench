import Foundation

/// A sweep recommendation the answer rules hold back is never used
/// automatically.
///
/// One decision answers "may this sweep result be used automatically?":
/// `AgentPromotion.answerRulesDecision`, the rule that already keeps the
/// criterion from promoting a reasoning sweep whose grid was scored, in whole
/// or in part, before the answer rules. The Mac's own sweeps do not read
/// answers and are exempt by that rule, so this app's own projection of a
/// sweep's winner is unchanged. What this type adds is the draft's side: a
/// draft that runs a condition the server engine projected from such a grid
/// (an engine from before the rule wrote it, or a client carried it in) is
/// refused at freeze by the `selectionEvidence` gate, which `--force` skips
/// and records, and `verify` says so. Where the sweep's run is not in this
/// workspace, a block with a marker is still refused and any other is said
/// to be unchecked: nothing is guessed. Only a condition the study runs is
/// asked about, and nothing frozen or run is touched. Server twin:
/// `held_sweep_conditions`.
enum HeldSweepConditions {
    enum Outcome: String, Sendable {
        /// The condition rests on a grid the answer rules hold back.
        case held
        /// The sweep run's own files are not in this workspace, and the
        /// condition's block carries neither a marker nor answer counts.
        case unchecked
    }

    struct Finding: Equatable, Sendable {
        let condition: String
        let concept: String
        let layer: Int?
        let alpha: Double?
        let sweepRun: String?
        let outcome: Outcome
    }

    /// What a person writes in place of the reason a promotion by hand asks
    /// for. Server twin: `held_sweep_conditions.REASON_PLACEHOLDER`.
    static let reasonPlaceholder = "<why accept this cell, given how it was scored>"

    private static func decode(_ url: URL) -> JSONValue? {
        (try? Data(contentsOf: url)).flatMap { try? JSONDecoder().decode(JSONValue.self, from: $0) }
    }

    /// `.held`, `.unchecked`, or nil (nothing to say) for one condition's
    /// `selection` block, as raw JSON. The decision promotion makes: a marker
    /// on the block itself, or on the sweep run's own entry, holds it
    /// wherever the run is; otherwise the run's own entry, snapshot, and
    /// engine decide; where the run's snapshot cannot be read here, a block
    /// that counted its answers needs none and any other is unchecked,
    /// unless `draftReasons` is false: a study that does not reason was never
    /// scored on answers, so there is nothing to check. Server twin:
    /// `held_sweep_conditions.condition_outcome`.
    static func conditionOutcome(
        selection: JSONValue, concept: String, draftReasons: Bool? = nil
    ) -> Outcome? {
        guard case .object(let fields) = selection else { return nil }
        var runBlock: JSONValue?
        var snapshot: JSONValue?
        var substrate: JSONValue?
        var sweepRun: String?
        if case .string(let run)? = fields["sweepRun"], !run.isEmpty, !run.contains("/"),
            run != ".", run != ".."
        {
            sweepRun = run
            let directory = ExperimentStore.runsDirectory.appending(component: run)
            if case .object(let all)? = decode(directory.appending(component: "recommendations.json")) {
                runBlock = all[concept]
            }
            if case .object? = decode(directory.appending(component: "experiment.json")) {
                snapshot = decode(directory.appending(component: "experiment.json"))
            }
            if case .object(let config)? = decode(directory.appending(component: "config.json")) {
                substrate = config["substrate"]
            }
        }
        var runFields: [String: JSONValue]?
        if case .object(let found)? = runBlock { runFields = found }
        let marked =
            AgentPromotion.answerRulesDecision(block: selection, snapshot: nil, substrate: nil)
            .scoredBefore
            || (runFields != nil
                && AgentPromotion.answerRulesDecision(
                    block: runBlock, snapshot: nil, substrate: nil
                ).scoredBefore)
        if marked { return .held }
        guard snapshot != nil else {
            let counted = fields["devAnswers"] != nil || runFields?["devAnswers"] != nil
            return counted || draftReasons == false ? nil : .unchecked
        }
        // A deferred sweep's run says "awaiting judgment": the block of the
        // judgment run that completed it is read in its place, chosen and
        // verified as promotion chooses it, for the study the sweep run's
        // snapshot names; else the condition's own block. The snapshot and
        // engine are still the sweep run's own. Server twin:
        // `held_sweep_conditions._completed_block`.
        var block = selection
        if runFields != nil {
            block = runBlock!
        } else if let sweepRun, case .object(let study)? = snapshot,
            case .string(let name)? = study["name"],
            case .completed(let judged) = AgentPromotion.completedJudgment(
                experiment: name, concept: concept, sweepRun: sweepRun),
            case .object = judged.raw
        {
            block = judged.raw
        }
        let held = AgentPromotion.answerRulesDecision(
            block: block, snapshot: snapshot, substrate: substrate
        ).scoredBefore
        return held ? .held : nil
    }

    /// Every condition of the DRAFT `manifest` that the study runs, carries
    /// a sweep's `selection` block, and is held back or cannot be checked,
    /// in manifest order. Each block is read raw from the manifest file where
    /// it is there, else from the typed condition. Empty for a study that is
    /// not a draft: a frozen study is never re-decided. Server twin:
    /// `held_sweep_conditions.draft_findings`.
    static func draftFindings(for manifest: ExperimentManifest) -> [Finding] {
        guard manifest.status == .draft else { return [] }
        let executed = Set(ExperimentTasks.effectiveConditionNames(for: manifest))
        var raw: [String: JSONValue] = [:]
        let stored = decode(ExperimentStore.manifestURL(manifest.name))
        // Whether the draft declares reasoning, by the reading the decision
        // gives a run's snapshot (`AgentPromotion.snapshotReasons`).
        var draftReasons = false
        if case .object(let document)? = stored {
            draftReasons = AgentPromotion.snapshotReasons(document)
        } else if case .object(let document)? = (try? JSONEncoder().encode(manifest))
            .flatMap({ try? JSONDecoder().decode(JSONValue.self, from: $0) })
        {
            draftReasons = AgentPromotion.snapshotReasons(document)
        }
        if case .object(let document)? = stored,
            case .array(let conditions)? = document["conditions"]
        {
            for case .object(let condition) in conditions {
                if case .string(let name)? = condition["name"], let selection = condition["selection"] {
                    raw[name] = selection
                }
            }
        }
        var findings: [Finding] = []
        for condition in manifest.conditions where executed.contains(condition.name) {
            guard let typed = condition.selection else { continue }
            var selection = raw[condition.name]
            if case .object? = selection {
            } else {
                selection = (try? JSONEncoder().encode(typed))
                    .flatMap { try? JSONDecoder().decode(JSONValue.self, from: $0) }
            }
            guard let selection, case .object(let fields) = selection else { continue }
            let slot = condition.slots.first
            var concept = slot?.concept ?? ""
            if concept.isEmpty {
                concept =
                    condition.name.hasSuffix("-recommended")
                    ? String(condition.name.dropLast("-recommended".count)) : condition.name
            }
            guard
                let outcome = conditionOutcome(
                    selection: selection, concept: concept, draftReasons: draftReasons)
            else {
                continue
            }
            var layer = slot?.layer
            var alpha = slot?.alpha
            if case .object(let cell)? = fields["winningCell"] {
                if case .number(let value)? = cell["layer"], value == value.rounded(),
                    abs(value) < 1e9
                {
                    layer = Int(value)
                }
                if case .number(let value)? = cell["alpha"] { alpha = value }
            }
            var run: String?
            if case .string(let value)? = fields["sweepRun"], !value.isEmpty { run = value }
            findings.append(
                Finding(
                    condition: condition.name, concept: concept, layer: layer, alpha: alpha,
                    sweepRun: run, outcome: outcome))
        }
        return findings
    }

    // MARK: - What is said (server twin: the same sentences, with this
    // command line's verbs)

    /// Python's `format(alpha, "g")`.
    static func alphaText(_ alpha: Double?) -> String {
        alpha.map { String(format: "%g", $0) } ?? "?"
    }

    /// Alpha as a command carries it: the shortest text that reads back as
    /// the same number (Swift's `description`, as Python's `repr`), so a
    /// re-declared or promoted cell is the sweep's cell.
    static func commandAlpha(_ alpha: Double?) -> String {
        alpha.map { "\($0)" } ?? "<alpha>"
    }

    static func commandCell(_ layer: Int?, _ alpha: Double?) -> String {
        "\(layer.map(String.init) ?? "<layer>"):\(commandAlpha(alpha))"
    }

    static func cellText(_ layer: Int?, _ alpha: Double?) -> String {
        "L\(layer.map(String.init) ?? "?") α\(alphaText(alpha))"
    }

    static func declareOwn(_ name: String, _ finding: Finding) -> String {
        "steerlab-cli experiment declare-condition \(name) \(finding.concept)-recommended "
            + "--slots \(finding.concept):\(commandCell(finding.layer, finding.alpha)) "
            + "--alpha-units norm"
    }

    static func promoteByHand(_ name: String, _ finding: Finding) -> String {
        "steerlab-cli experiment promote \(name) \(finding.concept) --cell "
            + "\(commandCell(finding.layer, finding.alpha)) --reason \"\(reasonPlaceholder)\""
    }

    static func heldSentence(_ finding: Finding) -> String {
        let run = finding.sweepRun.map { ", sweep run '\($0)'" } ?? ""
        return "condition '\(finding.condition)' is a sweep's recommendation for "
            + "'\(finding.concept)' (\(cellText(finding.layer, finding.alpha))\(run)), and "
            + "that sweep's grid was scored, in whole or in part, before the answer "
            + "rules: its judge scores and battery accuracies were earned on whole "
            + "replies, so its winner is not used automatically"
    }

    /// The three ways forward for one held condition.
    static func choices(_ name: String, _ finding: Finding) -> String {
        "for condition '\(finding.condition)', choose one: (a) declare the cell as your "
            + "own condition under the same name, which replaces the sweep's condition and "
            + "its selection: \(declareOwn(name, finding)); (b) promote the cell to an "
            + "agent by hand, with your reason, and run the agent: "
            + "\(promoteByHand(name, finding)); or (c) sweep again, so the recommendation "
            + "is scored wholly on answers: \(sweepAgain(name))"
    }

    /// Sweeping the draft again on the Mac.
    static func sweepAgain(_ name: String) -> String {
        "steerlab-cli experiment sweep \(name)"
    }

    static func refusal(_ name: String, _ held: [Finding]) -> String {
        "cannot freeze '\(name)': " + held.map(heldSentence).joined(separator: "; ")
    }

    static func repair(_ name: String, _ held: [Finding]) -> String {
        held.map { choices(name, $0) }.joined(separator: "; and ")
            + ". Then steerlab-cli experiment freeze \(name). Freezing with --force "
            + "instead records in the frozen study, permanently, that this check was "
            + "skipped"
    }

    /// The freeze gate's outcome for a draft, or nil when nothing it runs
    /// is held back.
    static func freezeOutcome(
        _ manifest: ExperimentManifest, name: String
    ) -> ExperimentStore.FreezeGateOutcome? {
        let held = draftFindings(for: manifest).filter { $0.outcome == .held }
        guard !held.isEmpty else { return nil }
        return ExperimentStore.FreezeGateOutcome(
            gate: .selectionEvidence, refusal: refusal(name, held),
            forced: held.map(heldSentence).joined(separator: "; "),
            repairAction: repair(name, held))
    }

    /// What `verify` says of a held condition in a draft.
    static func verifyAdvisory(_ name: String, _ finding: Finding) -> String {
        heldSentence(finding) + ". Freeze refuses it (gate 'selectionEvidence'): "
            + choices(name, finding)
    }

    /// What `verify` and freeze say of a condition whose sweep run is not in
    /// this workspace.
    static func uncheckedAdvisory(_ name: String, _ finding: Finding) -> String {
        let run = finding.sweepRun.map { "sweep run '\($0)'" } ?? "a sweep run it does not name"
        return "condition '\(finding.condition)' is a sweep's recommendation for "
            + "'\(finding.concept)' (\(cellText(finding.layer, finding.alpha))) from \(run), "
            + "whose recorded settings (its experiment.json) are not in this workspace's "
            + "runs/ folder, so whether that sweep's grid was scored before the answer rules "
            + "could not be checked. Freeze does not refuse it for this. To check, bring the "
            + "sweep's results into runs/ and verify again; to make the choice your own, "
            + "declare the cell as your own condition under the same name: "
            + declareOwn(name, finding)
    }

    /// `(advisory, note)` for each finding in a draft, as `verify` says them.
    static func verifyAdvisories(
        _ manifest: ExperimentManifest
    ) -> [(CLIAdvisory, String)] {
        draftFindings(for: manifest).map { finding in
            switch finding.outcome {
            case .held:
                return (.sweepRecommendationHeld, verifyAdvisory(manifest.name, finding))
            case .unchecked:
                return (.sweepScoringUnchecked, uncheckedAdvisory(manifest.name, finding))
            }
        }
    }
}
