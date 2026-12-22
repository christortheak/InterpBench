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
        /// The sweep has more than one accepted judgment and they disagree
        /// (`AgentPromotion.JudgmentConflict`).
        case conflicting

        /// Whether freeze refuses it. Server twin:
        /// `held_sweep_conditions.REFUSED`.
        var refused: Bool { self != .unchecked }
    }

    struct Cell: Equatable, Sendable {
        let layer: Int?
        let alpha: Double?
    }

    struct Finding: Equatable, Sendable {
        let condition: String
        let concept: String
        let layer: Int?
        let alpha: Double?
        let sweepRun: String?
        let outcome: Outcome
        var conflict: AgentPromotion.JudgmentConflict? = nil
    }

    /// What a person writes in place of the reason a promotion by hand asks
    /// for. Server twin: `held_sweep_conditions.REASON_PLACEHOLDER`.
    static let reasonPlaceholder = "<why accept this cell, given how it was scored>"

    private static func decode(_ url: URL) -> JSONValue? {
        (try? Data(contentsOf: url)).flatMap { try? JSONDecoder().decode(JSONValue.self, from: $0) }
    }

    /// The disagreement among the accepted judgments of the deferred sweep a
    /// condition's `selection` rests on, for the study the sweep run's
    /// snapshot names, or nil. Server twin:
    /// `held_sweep_conditions.judgment_conflict`.
    static func judgmentConflict(
        selection: JSONValue, concept: String
    ) -> AgentPromotion.JudgmentConflict? {
        guard case .object(let fields) = selection, case .string(let run)? = fields["sweepRun"],
            !run.isEmpty, !run.contains("/"), run != ".", run != ".."
        else { return nil }
        let directory = ExperimentStore.runsDirectory.appending(component: run)
        if case .object(let all)? = decode(directory.appending(component: "recommendations.json")),
            case .object? = all[concept]
        {
            return nil
        }
        guard
            case .object(let study)? = decode(directory.appending(component: "experiment.json")),
            case .string(let name)? = study["name"]
        else { return nil }
        return AgentPromotion.judgmentConflict(experiment: name, sweepRun: run)
    }

    /// `.conflicting`, `.held`, `.unchecked`, or nil (nothing to say) for one
    /// condition's `selection` block, as raw JSON. A sweep whose accepted
    /// judgments disagree has no recommendation, whatever the draft's own
    /// block says: that is asked first. The decision promotion makes: a marker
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
        if judgmentConflict(selection: selection, concept: concept) != nil { return .conflicting }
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
                    sweepRun: run, outcome: outcome,
                    conflict: outcome == .conflicting
                        ? judgmentConflict(selection: selection, concept: concept) : nil))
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
        declareOwn(name, finding.concept, Cell(layer: finding.layer, alpha: finding.alpha))
    }

    static func declareOwn(_ name: String, _ concept: String, _ cell: Cell) -> String {
        "steerlab-cli experiment declare-condition \(name) \(concept)-recommended "
            + "--slots \(concept):\(commandCell(cell.layer, cell.alpha)) "
            + "--alpha-units norm"
    }

    static func promoteByHand(_ name: String, _ finding: Finding) -> String {
        promoteByHand(name, finding.concept, Cell(layer: finding.layer, alpha: finding.alpha))
    }

    /// `sweepRun` names the run, which only the engine's command takes.
    static func promoteByHand(
        _ name: String, _ concept: String, _ cell: Cell, sweepRun: String? = nil
    ) -> String {
        "\(sweepRun == nil ? "steerlab-cli" : "steerlab-server") experiment promote \(name) "
            + "\(concept) \(sweepRun.map { "--sweep-run \($0) " } ?? "")--cell "
            + "\(commandCell(cell.layer, cell.alpha)) --reason \"\(reasonPlaceholder)\""
    }

    /// `command` for each cell, saying which where there are several.
    private static func forEach(_ cells: [Cell], _ command: (Cell) -> String) -> String {
        guard cells.count != 1 else { return command(cells[0]) }
        return cells.map { "for \(cellText($0.layer, $0.alpha)): \(command($0))" }
            .joined(separator: ", or ")
    }

    /// The ways to settle by hand what disagreeing judgments do not. A study
    /// that is no longer a draft takes no condition. Server twin:
    /// `held_sweep_conditions.conflict_choices`.
    static func conflictChoices(
        _ name: String, _ concept: String, _ conflict: AgentPromotion.JudgmentConflict,
        pinned: Bool
    ) -> String {
        var cells = conflict.cells(concept)
        if cells.isEmpty { cells = [Cell(layer: nil, alpha: nil)] }
        var ways = [
            "promote it to an agent by hand, with your reason: "
                + forEach(cells) {
                    promoteByHand(name, concept, $0, sweepRun: pinned ? conflict.sweepRun : nil)
                }
        ]
        if ((try? ExperimentStore.load(name: name))?.status ?? .draft) == .draft {
            ways.append(
                "declare it as your own condition: "
                    + forEach(cells) { declareOwn(name, concept, $0) })
        }
        ways.append("sweep again, and judge the new run: \(sweepAgain(name))")
        return "choose the cell for '\(concept)' yourself: "
            + zip(["a", "b", "c"], ways).map { "(\($0)) \($1)" }.joined(separator: "; or ")
    }

    static func heldSentence(_ finding: Finding) -> String {
        let run = finding.sweepRun.map { ", sweep run '\($0)'" } ?? ""
        if let conflict = finding.conflict {
            return "condition '\(finding.condition)' is a sweep's recommendation for "
                + "'\(finding.concept)' (\(cellText(finding.layer, finding.alpha))\(run)), and "
                + conflict.sentence("that sweep") + ", so its winner is not used automatically"
        }
        return "condition '\(finding.condition)' is a sweep's recommendation for "
            + "'\(finding.concept)' (\(cellText(finding.layer, finding.alpha))\(run)), and "
            + "that sweep's grid was scored, in whole or in part, before the answer "
            + "rules: its judge scores and battery accuracies were earned on whole "
            + "replies, so its winner is not used automatically"
    }

    /// The three ways forward for one held condition.
    static func choices(_ name: String, _ finding: Finding) -> String {
        if let conflict = finding.conflict {
            let own = Cell(layer: finding.layer, alpha: finding.alpha)
            let cells = [own] + conflict.cells(finding.concept).filter { $0 != own }
            return "for condition '\(finding.condition)', choose one: (a) declare the cell "
                + "you choose as your own condition under the same name, which replaces the "
                + "sweep's condition and its selection: "
                + forEach(cells) { declareOwn(name, finding.concept, $0) }
                + "; (b) promote the cell you choose to an agent by hand, with your "
                + "reason, and run the agent: "
                + forEach(cells) { promoteByHand(name, finding.concept, $0) }
                + "; or (c) sweep again, and judge the new run: \(sweepAgain(name))"
        }
        return "for condition '\(finding.condition)', choose one: (a) declare the cell as your "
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
        let held = draftFindings(for: manifest).filter(\.outcome.refused)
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

    /// What a run of the DRAFT `manifest` says of a condition whose sweep has
    /// judgments that disagree. The run goes ahead: a draft's is exploratory.
    /// Server twin: `held_sweep_conditions.run_advisories`.
    static func runAdvisories(_ manifest: ExperimentManifest) -> [String] {
        draftFindings(for: manifest).filter { $0.outcome == .conflicting }.map {
            heldSentence($0) + ". This draft's run goes ahead with it, as exploration; freeze "
                + "refuses it (gate 'selectionEvidence'): " + choices(manifest.name, $0)
        }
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
            case .held, .conflicting:
                return (.sweepRecommendationHeld, verifyAdvisory(manifest.name, finding))
            case .unchecked:
                return (.sweepScoringUnchecked, uncheckedAdvisory(manifest.name, finding))
            }
        }
    }
}
