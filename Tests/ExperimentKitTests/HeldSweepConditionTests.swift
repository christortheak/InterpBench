import Foundation
import Testing

@testable import ExperimentKit
@testable import SteeringKit

/// A sweep recommendation the answer rules hold back is never used
/// automatically (eighth review, B1). The decision is promotion's
/// (`AgentPromotion.answerRulesDecision`); this suite checks the draft's
/// side on the Mac: freeze's `selectionEvidence` gate and `verify`'s
/// advisories for a draft that runs a condition the server engine projected
/// from such a grid, and that the Mac's own sweeps, which do not read
/// answers, are never held. The shared cases are
/// `Tests/Fixtures/cross-engine/sweep-answer-rules-promotion.json`; the
/// server twin is `test_sweep_answer_rules_promotion_cross_engine.py` and
/// `test_a_held_sweep_recommendation_is_not_used_automatically.py`.
@Suite(.serialized) struct HeldSweepConditionTests {

    static let run = "20261220T000000000-exp-held-sweep"
    static let revision = String(repeating: "a", count: 40)

    func withTempRoot<T>(_ body: (URL) throws -> T) rethrows -> T {
        // The store's override only: the `french` stimuli are read from the
        // checkout, as the store's own tests read them.
        try ExperimentRootOverrideLock.withTempRoot(prefix: "held-sweep") { root in
            try body(root)
        }
    }

    private func contract() throws -> [String: JSONValue] {
        let url = CodeResources.compiledCheckoutPath.appending(
            components: "Tests", "Fixtures", "cross-engine", "sweep-answer-rules-promotion.json")
        guard case .object(let contract) = try JSONDecoder().decode(
            JSONValue.self, from: Data(contentsOf: url))
        else { throw ExperimentError(reason: "the answer-rules contract cannot be read") }
        return contract
    }

    private static let freezeWords: [HeldSweepConditions.Outcome?: String] = [
        nil: "frozen", .held: "refused", .unchecked: "unchecked",
    ]

    private func write(_ value: JSONValue, to url: URL) throws {
        try JSONEncoder().encode(value).write(to: url)
    }

    /// The sweep run's own files, as a case of the contract gives them.
    private func sweepRun(_ fields: [String: JSONValue], name: String) throws {
        let directory = ExperimentStore.runsDirectory.appending(component: name)
        try? FileManager.default.removeItem(at: directory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try write(
            .object(["fear": fields["block"] ?? .null]),
            to: directory.appending(component: "recommendations.json"))
        if let snapshot = fields["snapshot"], snapshot != .null {
            try write(snapshot, to: directory.appending(component: "experiment.json"))
        }
        if case .string(let config)? = fields["config"] {
            try Data(config.utf8).write(to: directory.appending(component: "config.json"))
        }
    }

    @Test func aDraftConditionIsDecidedAsTheContractSays() throws {
        let contract = try contract()
        guard case .string(let runName)? = contract["sweepRun"],
            case .array(let cases)? = contract["cases"],
            case .array(let elsewhere)? = contract["runNotInWorkspace"]
        else {
            Issue.record("the contract has no projection and freeze cases")
            return
        }
        #expect(cases.count >= 14 && elsewhere.count >= 5)
        try withTempRoot { _ in
            for entry in cases {
                guard case .object(let fields) = entry, case .string(let label)? = fields["label"],
                    case .object(let expect)? = fields["expect"]
                else {
                    Issue.record("a case cannot be read")
                    continue
                }
                try sweepRun(fields, name: runName)
                var selection = fields["selection"] ?? .null
                if case .object = selection {
                } else {
                    selection = fields["block"] ?? .null
                }
                let outcome = HeldSweepConditions.conditionOutcome(
                    selection: selection, concept: "fear")
                #expect(
                    expect["freeze"] == .string(Self.freezeWords[outcome] ?? "?"), "\(label)")
                // The sweep's projection asks the same decision, from the
                // block, the run's snapshot, and its engine.
                var substrate: JSONValue?
                if case .string(let config)? = fields["config"],
                    case .object(let parsed)? = try? JSONDecoder().decode(
                        JSONValue.self, from: Data(config.utf8))
                {
                    substrate = parsed["substrate"]
                }
                let snapshot: JSONValue? = fields["snapshot"] == .null ? nil : fields["snapshot"]
                let rules = AgentPromotion.answerRulesDecision(
                    block: selection, snapshot: snapshot, substrate: substrate)
                #expect(expect["projected"] == .bool(!rules.scoredBefore), "\(label)")
                // The Mac's own grids are never held unless marked: its
                // projection is unchanged.
                var marked = false
                if case .object(let block)? = fields["block"] {
                    marked = block["scoredBeforeAnswerRules"] != nil
                        || block["answersUnknown"] != nil
                }
                if substrate == .string("swift-mlx"), !marked {
                    #expect(expect["projected"] == .bool(true), "\(label)")
                }
            }
            try? FileManager.default.removeItem(
                at: ExperimentStore.runsDirectory.appending(component: runName))
            for entry in elsewhere {
                guard case .object(let fields) = entry, case .string(let label)? = fields["label"],
                    case .object(let expect)? = fields["expect"], let selection = fields["selection"]
                else {
                    Issue.record("a case cannot be read")
                    continue
                }
                let outcome = HeldSweepConditions.conditionOutcome(
                    selection: selection, concept: "fear",
                    draftReasons: fields["draftReasons"] == .bool(true))
                #expect(
                    expect["freeze"] == .string(Self.freezeWords[outcome] ?? "?"), "\(label)")
            }
        }
        // The alpha a repair command prints is the engine's text for it.
        guard case .array(let alphas)? = contract["commandAlphas"] else {
            Issue.record("the contract has no command alphas")
            return
        }
        #expect(alphas.count >= 5)
        for case .object(let entry) in alphas {
            guard case .number(let alpha)? = entry["alpha"], case .string(let text)? = entry["text"]
            else { continue }
            #expect(HeldSweepConditions.commandAlpha(alpha) == text)
            #expect(Double(text) == alpha)
        }
    }

    // MARK: - A draft that holds a condition the server engine projected

    /// A draft with `french` attached, its revision pinned, and one
    /// condition `french-recommended` whose selection block is `selection`
    /// as the server engine writes it (raw keys the typed selection does not
    /// keep).
    private func draft(
        selection: [String: JSONValue], name: String = "held", reasons: Bool = false
    ) throws -> ExperimentManifest {
        var manifest = try ExperimentStore.create(
            name: name, description: "", modelID: "test/model")
        manifest.modelRevision = Self.revision
        manifest.concepts.append(
            .init(
                name: "french",
                stimulusSetHash: try StimulusSet(
                    directory: VectorCatalog.conceptsDirectory.appending(component: "french")
                ).hash,
                options: .init()))
        manifest.conditions.append(
            .init(name: "french-recommended", slots: [.init(concept: "french", layer: 2, alpha: 0.4)]))
        try ExperimentStore.save(manifest)
        let url = ExperimentStore.manifestURL(name)
        guard case .object(var document) = try JSONDecoder().decode(
            JSONValue.self, from: Data(contentsOf: url)),
            case .array(var conditions)? = document["conditions"],
            case .object(var condition)? = conditions.last
        else { throw ExperimentError(reason: "the draft cannot be read") }
        var block: [String: JSONValue] = [
            "sweepRun": .string(Self.run),
            "criterion": .object([:]),
            "devPromptsHash": .string(String(repeating: "0", count: 64)),
            "winningCell": .object(["layer": .number(2), "alpha": .number(0.4)]),
            "metrics": .object(["markerDensity": .number(0.3)]),
        ]
        block.merge(selection) { _, new in new }
        condition["selection"] = .object(block)
        conditions[conditions.count - 1] = .object(condition)
        document["conditions"] = .array(conditions)
        if reasons { document["reasoningEffort"] = .string("low") }
        try write(.object(document), to: url)
        return try ExperimentStore.load(name: name)
    }

    /// A completed grid of a reasoning study, from before the answer rules,
    /// on the engine `substrate`.
    private func completedGrid(substrate: String) throws {
        let directory = ExperimentStore.runsDirectory.appending(component: Self.run)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(#"{"modelID": "test/model", "reasoningEffort": "low"}"#.utf8)
            .write(to: directory.appending(component: "experiment.json"))
        try Data(#"{"substrate": "\#(substrate)", "notes": {}}"#.utf8)
            .write(to: directory.appending(component: "config.json"))
    }

    @Test func freezeRefusesAHeldConditionAndForceRecordsTheGate() throws {
        try withTempRoot { _ in
            try completedGrid(substrate: "python-hf-transformers")
            let manifest = try draft(selection: [:])
            #expect(ExperimentStore.verify(manifest).isEmpty)
            do {
                _ = try ExperimentStore.freeze(name: "held")
                Issue.record("expected the selection gate to refuse")
            } catch let error as ExperimentError {
                let refusal = try #require(error.freezeRefusal)
                #expect(refusal.gate == .selectionEvidence)
                #expect(refusal.gateIDs.contains("selectionEvidence"))
                let reason: String =
                    "cannot freeze 'held': condition 'french-recommended' is a sweep's "
                        + "recommendation for 'french' (L2 α0.4, sweep run '\(Self.run)'), and "
                        + "that sweep's grid was scored, in whole or in part, before the answer "
                        + "rules: its judge scores and battery accuracies were earned on whole "
                        + "replies, so its winner is not used automatically"
                #expect(refusal.reason == reason)
                let repair: String =
                    "for condition 'french-recommended', choose one: (a) declare the "
                        + "cell as your own condition under the same name, which replaces the "
                        + "sweep's condition and its selection: steerlab-cli experiment "
                        + "declare-condition held french-recommended --slots french:2:0.4 "
                        + "--alpha-units norm; (b) promote the cell to an agent by hand, with "
                        + "your reason, and run the agent: steerlab-cli experiment promote held "
                        + "french --cell 2:0.4 --reason \"<why accept this cell, given how it "
                        + "was scored>\"; or (c) sweep again, so the recommendation "
                        + "is scored wholly on answers: steerlab-cli experiment "
                        + "sweep held. Then steerlab-cli experiment freeze held. Freezing with "
                        + "--force instead records in the frozen study, permanently, that this "
                        + "check was skipped"
                #expect(refusal.repairAction == repair)
            }
            // The app's readiness checklist names the same gate.
            let readiness = ExperimentStore.freezeReadiness(for: manifest)
            #expect(readiness.unmetGates.contains { $0.hasPrefix("condition 'french-recommended'") })
            // verify says it, never refusing.
            let advisories = HeldSweepConditions.verifyAdvisories(manifest)
            #expect(advisories.map(\.0) == [.sweepRecommendationHeld])
            #expect(advisories.first?.1.contains("Freeze refuses it (gate 'selectionEvidence')") == true)
            let forced = try ExperimentStore.freeze(name: "held", force: true)
            #expect(forced.freezeForced == true)
            #expect(forced.forcedGatesSkipped?.contains("selectionEvidence") == true)
            // Frozen is never re-decided.
            #expect(HeldSweepConditions.draftFindings(for: forced).isEmpty)
        }
    }

    @Test func theMacsOwnGridIsNeverHeld() throws {
        try withTempRoot { _ in
            try completedGrid(substrate: "swift-mlx")
            let manifest = try draft(selection: [:])
            #expect(HeldSweepConditions.draftFindings(for: manifest).isEmpty)
            #expect(HeldSweepConditions.freezeOutcome(manifest, name: "held") == nil)
        }
    }

    @Test func aMarkedBlockWhoseRunIsElsewhereIsStillRefused() throws {
        try withTempRoot { _ in
            let manifest = try draft(selection: [
                "scoredBeforeAnswerRules": .object(["rows": .number(2)])
            ])
            let outcome = try #require(HeldSweepConditions.freezeOutcome(manifest, name: "held"))
            #expect(outcome.gate == .selectionEvidence)
        }
    }

    @Test func anUnmarkedBlockWhoseRunIsElsewhereIsUnchecked() throws {
        try withTempRoot { _ in
            let manifest = try draft(selection: [:], reasons: true)
            #expect(HeldSweepConditions.freezeOutcome(manifest, name: "held") == nil)
            let findings = HeldSweepConditions.draftFindings(for: manifest)
            #expect(findings.map(\.outcome) == [.unchecked])
            let unchecked: String =
                    "condition 'french-recommended' is a sweep's recommendation for 'french' "
                        + "(L2 α0.4) from sweep run '\(Self.run)', whose recorded settings (its "
                        + "experiment.json) are not in this workspace's runs/ folder, so whether "
                        + "that sweep's grid was scored before the answer rules could not be "
                        + "checked. Freeze does not refuse it for this. To check, bring the "
                        + "sweep's results into runs/ and verify again; to make the choice your "
                        + "own, declare the cell as your own condition under the same name: "
                        + "steerlab-cli experiment declare-condition held french-recommended "
                        + "--slots french:2:0.4 --alpha-units norm"
            #expect(ExperimentStore.freezeAdvisories(for: manifest).contains(unchecked))
            let devAnswered = try draft(
                selection: [
                    "devAnswers": .object(["answered": .number(1), "generations": .number(1)])
                ], name: "counted", reasons: true)
            #expect(HeldSweepConditions.draftFindings(for: devAnswered).isEmpty)
            // A study that does not reason was never scored on answers:
            // nothing to check, and nothing said.
            let plain = try draft(selection: [:], name: "plain")
            #expect(HeldSweepConditions.draftFindings(for: plain).isEmpty)
            #expect(
                !ExperimentStore.freezeAdvisories(for: plain).contains {
                    $0.contains("could not be checked")
                })
        }
    }

    @Test func aConditionDeclaredByHandIsNotAsked() throws {
        try withTempRoot { _ in
            try completedGrid(substrate: "python-hf-transformers")
            _ = try draft(selection: [:])
            let own = try ExperimentStore.upsertCondition(
                .init(
                    name: "french-recommended",
                    slots: [.init(concept: "french", layer: 2, alpha: 0.4)]),
                experimentName: "held")
            #expect(HeldSweepConditions.draftFindings(for: own).isEmpty)
        }
    }
}
