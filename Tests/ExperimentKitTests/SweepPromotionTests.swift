import CryptoKit
import Foundation
import Testing
@testable import ExperimentKit
@testable import SteeringKit

/// Sweep selection criterion as manifest data + headless Promote — the
/// screening→confirmation lifecycle edge. Pure-CPU: the decision rule is a
/// pure function, promote never loads a model, and schema tests assert the
/// one regression that must never happen (legacy manifests changing content
/// hash because new optional fields leaked into their encoding).
struct SweepSelectionRuleTests {

    // MARK: criterion resolution

    @Test func absentSelectionResolvesToLegacyHardcodedRule() throws {
        let resolved = try SweepSelectionRule.resolve(nil)
        #expect(resolved.metric == "markerDensity")
        #expect(resolved.capabilityTolerance == 0.15)
        #expect(resolved.coherenceFloor == 0.45)
        #expect(resolved.matchedNormRandomMargin == nil)
    }

    @Test func explicitSelectionResolvesAndEmbedsVerbatim() throws {
        let resolved = try SweepSelectionRule.resolve(
            .init(
                objective: .init(metric: "markerDensity"),
                constraints: .init(capabilityTolerance: 0.2, coherenceFloor: 0.5),
                controls: .init(matchedNormRandomMargin: 0.05)))
        #expect(resolved.capabilityTolerance == 0.2)
        #expect(resolved.coherenceFloor == 0.5)
        #expect(resolved.matchedNormRandomMargin == 0.05)
        let criterion = resolved.asCriterion
        #expect(criterion.objective?.metric == "markerDensity")
        #expect(criterion.controls?.matchedNormRandomMargin == 0.05)
    }

    @Test func allDeclaredMetricsNowResolve() throws {
        // These were declared-ahead refusals until the instruments landed
        // (2026-07-08); resolve now accepts all three.
        for metric in ["markerDensity", "judgeScore", "logprobShift"] {
            let resolved = try SweepSelectionRule.resolve(
                .init(objective: .init(metric: metric)))
            #expect(resolved.metric == metric)
        }
    }

    @Test func unknownMetricIsAnError() {
        #expect(throws: ExperimentError.self) {
            try SweepSelectionRule.resolve(.init(objective: .init(metric: "vibes")))
        }
    }

    @Test func criterionRangeValidationFailsAtResolveTime() throws {
        let invalid: [ExperimentManifest.SweepSelection] = [
            // capabilityTolerance must be finite and in [0, 1].
            .init(constraints: .init(capabilityTolerance: 1.5)),
            .init(constraints: .init(capabilityTolerance: -0.01)),
            .init(constraints: .init(capabilityTolerance: .nan)),
            // coherenceFloor must be finite and in [0, 1].
            .init(constraints: .init(coherenceFloor: 1.5)),
            .init(constraints: .init(coherenceFloor: .infinity)),
            .init(constraints: .init(coherenceFloor: .nan)),
            // matchedNormRandomMargin must be finite and ≥ 0.
            .init(controls: .init(matchedNormRandomMargin: -0.1)),
            .init(controls: .init(matchedNormRandomMargin: .nan)),
        ]
        for spec in invalid {
            do {
                _ = try SweepSelectionRule.resolve(spec)
                Issue.record("resolve must refuse out-of-range spec \(spec)")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("must be a finite number"))
            }
        }
        // Boundary values are legal.
        let boundary = try SweepSelectionRule.resolve(
            .init(
                constraints: .init(capabilityTolerance: 0, coherenceFloor: 1),
                controls: .init(matchedNormRandomMargin: 0)))
        #expect(boundary.capabilityTolerance == 0)
        #expect(boundary.coherenceFloor == 1)
        #expect(boundary.matchedNormRandomMargin == 0)
    }

    // MARK: the pure decision rule

    private let baseline = SweepSelectionRule.Baseline(
        metric: 0.02, distinct2: 0.8, batteryAccuracy: 0.9)

    private func cell(
        _ layer: Int, _ alpha: Double, _ metric: Double,
        distinct2: Double = 0.8, accuracy: Double = 0.9
    ) -> SweepSelectionRule.Cell {
        .init(
            layer: layer, alpha: alpha, metric: metric,
            distinct2: distinct2, batteryAccuracy: accuracy)
    }

    @Test func selectsBestEligibleCellByObjective() throws {
        let best = SweepSelectionRule.select(
            cells: [cell(3, 0.1, 0.1), cell(3, 0.2, 0.4), cell(5, 0.1, 0.3)],
            baseline: baseline, criterion: try SweepSelectionRule.resolve(nil))
        #expect(best?.layer == 3)
        #expect(best?.alpha == 0.2)
    }

    @Test func constraintsFilterCells() throws {
        let best = SweepSelectionRule.select(
            cells: [
                cell(3, 0.2, 0.9, accuracy: 0.7),      // capability drop too big
                cell(3, 0.4, 0.8, distinct2: 0.3),     // below coherence floor
                cell(5, 0.1, 0.2),                     // only eligible cell
            ],
            baseline: baseline, criterion: try SweepSelectionRule.resolve(nil))
        #expect(best?.layer == 5)
        #expect(best?.alpha == 0.1)
    }

    @Test func winnerMustExceedBaselineMetric() throws {
        let best = SweepSelectionRule.select(
            cells: [cell(3, 0.1, 0.02)],
            baseline: baseline, criterion: try SweepSelectionRule.resolve(nil))
        #expect(best == nil)
    }

    @Test func controlMarginPassAndFail() {
        #expect(SweepSelectionRule.controlPasses(
            bestMetric: 0.4, controlMetric: 0.1, margin: 0.2))
        #expect(!SweepSelectionRule.controlPasses(
            bestMetric: 0.4, controlMetric: 0.35, margin: 0.2))
        #expect(
            SweepSelectionRule.controlFailureMessage(
                bestMetric: 0.4, controlMetric: 0.35, margin: 0.2)
                .contains("matched-norm control"))
    }

    @Test func controlVectorIsDeterministicAndNormMatched() throws {
        let a = try SweepSelectionRule.controlVector(
            seedText: "c-recommended|c|3", dimension: 16, norm: 2.5)
        let b = try SweepSelectionRule.controlVector(
            seedText: "c-recommended|c|3", dimension: 16, norm: 2.5)
        let other = try SweepSelectionRule.controlVector(
            seedText: "c-recommended|c|4", dimension: 16, norm: 2.5)
        #expect(a == b)
        #expect(a != other)
        #expect(abs(SteeringVectorMath.l2Norm(a) - 2.5) < 1e-4)
    }

    @Test func selectionControlRoundTripsRandomVectorAlgorithmStamp() throws {
        // The sweep stamps the random-control recipe on selection provenance
        // ("gaussian-isotropic-v1", same string on the server); the field
        // must survive a manifest JSON round trip, and a legacy control block
        // WITHOUT the key must decode as unstamped (= cube-uniform on Swift).
        let stamped = ExperimentManifest.SelectionProvenance.Control(
            type: "randomMatchedNorm", metricValue: 0.1, margin: 0.05,
            randomVectorAlgorithm: SteeringVectorMath.randomVectorAlgorithm)
        let decoded = try JSONDecoder().decode(
            ExperimentManifest.SelectionProvenance.Control.self,
            from: JSONEncoder().encode(stamped))
        #expect(decoded.randomVectorAlgorithm == "gaussian-isotropic-v1")

        let legacyJSON = Data(
            #"{"type":"randomMatchedNorm","metricValue":0.1,"margin":0.05}"#.utf8)
        let legacy = try JSONDecoder().decode(
            ExperimentManifest.SelectionProvenance.Control.self, from: legacyJSON)
        #expect(legacy.randomVectorAlgorithm == nil)
    }

    // MARK: objective resolution (judgeScore / logprobShift)

    @Test func baselineMetricPins() {
        // judgeScore's baseline is the 0.5 tie; logprobShift's is 0 — both
        // by construction, so `select` requires the winner to beat them.
        #expect(SweepSelectionRule.baselineMetric("judgeScore", baselineDensity: 0.123) == 0.5)
        #expect(SweepSelectionRule.baselineMetric("logprobShift", baselineDensity: 0.123) == 0)
        #expect(SweepSelectionRule.baselineMetric("markerDensity", baselineDensity: 0.123) == 0.123)
    }

    @Test func meanLogprobShiftIsThePairedMeanOverRows() {
        let base = ["c1": -1.0, "c2": -2.0]
        let cell = ["c1": -0.5, "c2": -1.0]
        #expect(abs(ExperimentTasks.meanLogprobShift(cell: cell, baseline: base) - 0.75) < 1e-12)
        #expect(ExperimentTasks.meanLogprobShift(cell: base, baseline: base) == 0)
        #expect(ExperimentTasks.meanLogprobShift(cell: [:], baseline: [:]) == 0)
    }

    private func tempChoiceRoot(_ jsonl: String?) throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appending(component: "choices-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: root.appending(components: "prompts", "dev"),
            withIntermediateDirectories: true)
        if let jsonl {
            try jsonl.write(
                to: root.appending(components: "prompts", "dev", "choices.jsonl"),
                atomically: true, encoding: .utf8)
        }
        return root
    }

    @Test func logprobShiftChoiceFileRefusalsFireAtResolve() throws {
        // No declared file.
        #expect(throws: ExperimentError.self) {
            try SweepSelectionRule.loadChoiceRows(
                file: nil, root: FileManager.default.temporaryDirectory)
        }
        // Missing file.
        let empty = try tempChoiceRoot(nil)
        #expect(throws: ExperimentError.self) {
            try SweepSelectionRule.loadChoiceRows(
                file: "prompts/dev/choices.jsonl", root: empty)
        }
        // No rows.
        let blank = try tempChoiceRoot("\n")
        #expect(throws: ExperimentError.self) {
            try SweepSelectionRule.loadChoiceRows(
                file: "prompts/dev/choices.jsonl", root: blank)
        }
        // A row without >= 2 options.
        let single = try tempChoiceRoot(
            #"{"id": "c1", "prompt": "p", "options": ["A"]}"# + "\n")
        #expect(throws: ExperimentError.self) {
            try SweepSelectionRule.loadChoiceRows(
                file: "prompts/dev/choices.jsonl", root: single)
        }
        // A target outside its own options.
        let foreign = try tempChoiceRoot(
            #"{"id": "c1", "prompt": "p", "options": ["A", "B"], "target": "C"}"# + "\n")
        #expect(throws: ExperimentError.self) {
            try SweepSelectionRule.loadChoiceRows(
                file: "prompts/dev/choices.jsonl", root: foreign)
        }
    }

    @Test func logprobShiftResolutionPinsFileHashAndTargets() throws {
        let jsonl =
            #"{"id": "c1", "prompt": "Rule?", "options": ["A", "B"], "target": "B"}"# + "\n"
            + #"{"id": "c2", "prompt": "Affirm?", "options": ["A", "B"]}"# + "\n"
        let root = try tempChoiceRoot(jsonl)
        let criterion = try SweepSelectionRule.resolve(
            .init(objective: .init(metric: "logprobShift")))
        let manifest = ExperimentManifest(
            name: "lp", description: "", modelID: "test/model")
        let spec = ExperimentManifest.SweepSelection(
            objective: .init(
                metric: "logprobShift",
                choicePromptsFile: "prompts/dev/choices.jsonl"))
        let objective = try SweepSelectionRule.resolveObjective(
            criterion: criterion, spec: spec, manifest: manifest, root: root)
        // Target designation is the study path's rule: explicit target,
        // else the first option.
        #expect(objective.choiceRows.map(\.target) == ["B", "A"])
        let expectedHash = SHA256.hash(data: Data(jsonl.utf8))
            .map { String(format: "%02x", $0) }.joined()
        #expect(objective.choicePromptsHash == expectedHash)
        let embedded = criterion.asCriterion(objective: objective)
        #expect(embedded.objective?.metric == "logprobShift")
        #expect(embedded.objective?.choicePromptsFile == "prompts/dev/choices.jsonl")
        #expect(embedded.objective?.choicePromptsHash == expectedHash)
        #expect(embedded.objective?.judges == nil)
    }

    @Test func judgeScoreObjectiveRequiresManifestPins() throws {
        let criterion = try SweepSelectionRule.resolve(
            .init(objective: .init(metric: "judgeScore")))
        var manifest = ExperimentManifest(
            name: "js", description: "", modelID: "test/model")
        // No rubric pins.
        do {
            _ = try SweepSelectionRule.resolveObjective(
                criterion: criterion, spec: nil, manifest: manifest)
            Issue.record("judgeScore without rubric pins must refuse")
        } catch let error as ExperimentError {
            #expect(error.reason.contains("pinned judge rubric"))
        }
        // Rubric pinned, no judges.
        manifest.judgeRubricFile = "prompts/rubrics/r.md"
        manifest.judgeRubricHash = String(repeating: "a", count: 64)
        do {
            _ = try SweepSelectionRule.resolveObjective(
                criterion: criterion, spec: nil, manifest: manifest)
            Issue.record("judgeScore without judges must refuse")
        } catch let error as ExperimentError {
            #expect(error.reason.contains("at least one judge"))
        }
    }

    @Test func claudeJudgeWithoutCredentialRefusesAtResolveNamingTheJudge() throws {
        let criterion = try SweepSelectionRule.resolve(
            .init(objective: .init(metric: "judgeScore")))
        var manifest = ExperimentManifest(
            name: "jc", description: "", modelID: "test/model")
        manifest.judgeRubricFile = "prompts/rubrics/r.md"
        manifest.judgeRubricHash = String(repeating: "a", count: 64)
        manifest.judges = [.init(name: "opus-judge", kind: "claude")]
        do {
            _ = try SweepSelectionRule.resolveObjective(
                criterion: criterion, spec: nil, manifest: manifest,
                hasClaudeCredential: false)
            Issue.record("claude judge without credential must refuse at resolve")
        } catch let error as ExperimentError {
            #expect(error.reason.contains("judge 'opus-judge' (claude)"))
            #expect(error.reason.contains("ANTHROPIC_API_KEY"))
        }
    }

    // MARK: the judge-preference objective (fake judges, no network)

    private func fakeJudge(
        name: String, preferring marker: String?
    ) -> ExperimentTasks.SweepJudge {
        .init(name: name) { _, responseA, responseB in
            let winner: String
            if let marker, responseA.contains(marker), !responseB.contains(marker) {
                winner = "A"
            } else if let marker, responseB.contains(marker), !responseA.contains(marker) {
                winner = "B"
            } else {
                winner = "tie"
            }
            let json = #"{"winner": "\#(winner)", "confidence": 1.0, "brief_reason": "t"}"#
            return try JSONDecoder().decode(
                PairedJudgeResponse.self, from: Data(json.utf8))
        }
    }

    @Test func judgePreferenceMapsToUnitIntervalThroughTheBlind() async throws {
        let prompts = ["p1", "p2", "p3"]
        let cell = ["dread one", "dread two", "dread three"]
        let base = ["calm one", "calm two", "calm three"]
        // A judge that recognizes the steered content scores 1.0 whatever
        // the blinded A/B assignment was; a baseline-preferring judge 0.0;
        // an undecided judge pins the 0.5 tie.
        let cellWins = try await ExperimentTasks.sweepJudgePreference(
            experiment: "e", conditionTag: "sweep:fear:L2:a0.4",
            prompts: prompts, cellTexts: cell, baselineTexts: base,
            judges: [fakeJudge(name: "j1", preferring: "dread")])
        #expect(cellWins == 1.0)
        let baseWins = try await ExperimentTasks.sweepJudgePreference(
            experiment: "e", conditionTag: "sweep:fear:L2:a0.4",
            prompts: prompts, cellTexts: cell, baselineTexts: base,
            judges: [fakeJudge(name: "j1", preferring: "calm")])
        #expect(baseWins == 0.0)
        let ties = try await ExperimentTasks.sweepJudgePreference(
            experiment: "e", conditionTag: "sweep:fear:L2:a0.4",
            prompts: prompts, cellTexts: cell, baselineTexts: base,
            judges: [fakeJudge(name: "j1", preferring: nil)])
        #expect(ties == 0.5)
        // No judges / no prompts degenerate to the tie, never a crash.
        let empty = try await ExperimentTasks.sweepJudgePreference(
            experiment: "e", conditionTag: "sweep:fear:L2:a0.4",
            prompts: [], cellTexts: [], baselineTexts: [], judges: [])
        #expect(empty == 0.5)
    }

    @Test func judgePreferenceUnblindsPositionally() async throws {
        // A judge that always answers "A" must score exactly the fraction of
        // items whose blinded assignment put the CELL in slot A — proving
        // the score is unblinded through the same deterministic flip the
        // judge saw.
        let count = 8
        let prompts = (0..<count).map { "p\($0)" }
        let cell = (0..<count).map { "cell \($0)" }
        let base = (0..<count).map { "base \($0)" }
        let alwaysA = ExperimentTasks.SweepJudge(name: "a") { _, _, _ in
            try JSONDecoder().decode(
                PairedJudgeResponse.self,
                from: Data(#"{"winner": "A", "confidence": 1, "brief_reason": "t"}"#.utf8))
        }
        let tag = "sweep:fear:L2:a0.4"
        let score = try await ExperimentTasks.sweepJudgePreference(
            experiment: "e", conditionTag: tag, prompts: prompts,
            cellTexts: cell, baselineTexts: base, judges: [alwaysA])
        let expected = (0..<count).reduce(0.0) { partial, index in
            let flip = ExperimentTasks.shouldFlip(
                experiment: "e", condition: tag, seed: 0,
                promptID: "dev-\(index + 1)")
            return partial + (flip ? 1 : 0)
        } / Double(count)
        #expect(abs(score - expected) < 1e-12)
        // Two judges average over judge × item.
        let two = try await ExperimentTasks.sweepJudgePreference(
            experiment: "e", conditionTag: tag, prompts: prompts,
            cellTexts: cell, baselineTexts: base,
            judges: [
                fakeJudge(name: "j1", preferring: "cell"),
                fakeJudge(name: "j2", preferring: nil),
            ])
        #expect(abs(two - 0.75) < 1e-12)
    }

    @Test func sweepMetricsBlockIsKeyedByObjective() {
        let best = SweepSelectionRule.Cell(
            layer: 3, alpha: 0.4, metric: 0.9, distinct2: 0.8, batteryAccuracy: 1.0)
        let judge = ExperimentTasks.sweepMetricsBlock(
            metric: "judgeScore", best: best, baselineMetric: 0.5,
            baselineDensity: 0.02, baselineDistinct2: 1.0, baselineWords: 25,
            baselineAccuracy: 0.95)
        #expect(judge["judgeScore"] == 0.9)
        #expect(judge["baselineJudgeScore"] == 0.5)
        #expect(judge["markerDensity"] == nil)
        let shift = ExperimentTasks.sweepMetricsBlock(
            metric: "logprobShift", best: best, baselineMetric: 0,
            baselineDensity: 0.02, baselineDistinct2: 1.0, baselineWords: 25,
            baselineAccuracy: 0.95)
        #expect(shift["logprobShift"] == 0.9)
        #expect(shift["baselineLogprobShift"] == 0)
        // markerDensity keeps its historical keys byte-for-byte.
        let marker = ExperimentTasks.sweepMetricsBlock(
            metric: "markerDensity", best: best, baselineMetric: 0.02,
            baselineDensity: 0.02, baselineDistinct2: 1.0, baselineWords: 25,
            baselineAccuracy: 0.95)
        #expect(marker["markerDensity"] == 0.9)
        #expect(marker["baselineDensity"] == 0.02)
        #expect(marker["distinct2"] == 0.8)
        #expect(marker["batteryAccuracy"] == 1.0)
        #expect(marker["baselineBatteryAccuracy"] == 0.95)
    }

    @Test func metricsBlockCarriesTheCoherenceGatesOwnEvidence() {
        // The report pair sweep.csv has always carried now rides IN the
        // recommendation's metrics — the block every promotion certificate
        // copies — so the coherence claim no longer has to be recovered by
        // joining the CSV on (layer, alpha). The block is a Double map on
        // both engines, so the flag is stamped 1/0, never a JSON bool.
        let inflated = SweepSelectionRule.Cell(
            layer: 20, alpha: 0.4, metric: 0.9, distinct2: 0.535,
            batteryAccuracy: 1.0, words: 41)
        let block = ExperimentTasks.sweepMetricsBlock(
            metric: "logprobShift", best: inflated, baselineMetric: 0,
            baselineDensity: 0.02, baselineDistinct2: 0.989, baselineWords: 25,
            baselineAccuracy: 0.95)
        #expect(block["distinct2Ratio"] == 0.535 / 0.989)
        #expect(block["lengthInflated"] == 1)
        let calm = SweepSelectionRule.Cell(
            layer: 3, alpha: 0.2, metric: 0.5, distinct2: 0.95,
            batteryAccuracy: 1.0, words: 26)
        let calmBlock = ExperimentTasks.sweepMetricsBlock(
            metric: "markerDensity", best: calm, baselineMetric: 0.02,
            baselineDensity: 0.02, baselineDistinct2: 1.0, baselineWords: 25,
            baselineAccuracy: 0.95)
        #expect(calmBlock["distinct2Ratio"] == 0.95)
        #expect(calmBlock["lengthInflated"] == 0)
        // Undefined inputs leave the key ABSENT, never invented: a zero
        // baseline distinct-2 has no ratio, and a cell rebuilt from a
        // record that predates the words column has no flag — which is
        // also how every legacy record decodes.
        let legacy = SweepSelectionRule.Cell(
            layer: 3, alpha: 0.2, metric: 0.5, distinct2: 0.95,
            batteryAccuracy: 1.0)
        let legacyBlock = ExperimentTasks.sweepMetricsBlock(
            metric: "markerDensity", best: legacy, baselineMetric: 0.02,
            baselineDensity: 0.02, baselineDistinct2: 0, baselineWords: 25,
            baselineAccuracy: 0.95)
        #expect(legacyBlock["distinct2Ratio"] == nil)
        #expect(legacyBlock["lengthInflated"] == nil)
    }

    // MARK: schema round-trips and the hash-stability regression

    @Test func legacyEncodingGainsNoNewKeys() throws {
        // The one regression that must never happen: a manifest without the
        // new optional fields must encode WITHOUT them, byte-identically to
        // the pre-change encoder — that is what keeps every existing content
        // hash (and freeze hash) stable.
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let condition = ExperimentManifest.Condition(
            name: "c", slots: [.init(concept: "x", layer: 3, alpha: 0.4)])
        let conditionJSON = String(decoding: try encoder.encode(condition), as: UTF8.self)
        #expect(!conditionJSON.contains("\"selection\""))
        let spec = ExperimentManifest.SweepSpec()
        let specJSON = String(decoding: try encoder.encode(spec), as: UTF8.self)
        #expect(!specJSON.contains("\"selection\""))
        // A metric-only objective (every pre-existing declared selection)
        // must not sprout the new per-metric keys.
        let selection = ExperimentManifest.SweepSelection(
            objective: .init(metric: "markerDensity"))
        let selectionJSON = String(
            decoding: try encoder.encode(selection), as: UTF8.self)
        #expect(!selectionJSON.contains("choicePromptsFile"))
        #expect(!selectionJSON.contains("choicePromptsHash"))
        #expect(!selectionJSON.contains("judgeRubricHash"))
        #expect(!selectionJSON.contains("judges"))
        let variant = ModelVariantArtifact(
            name: "v", baseModelID: "m", promptMode: "chatAssistant",
            qwenThinkingEnabled: false, temperature: 0, systemPrompt: "")
        let variantJSON = String(decoding: try encoder.encode(variant), as: UTF8.self)
        #expect(!variantJSON.contains("\"promotion\""))
    }

    @Test func selectionProvenanceRoundTrips() throws {
        let provenance = ExperimentManifest.SelectionProvenance(
            sweepRun: "20260707T000000000-exp-x-sweep",
            criterion: try SweepSelectionRule.resolve(nil).asCriterion,
            devPromptsHash: String(repeating: "d", count: 64),
            winningCell: .init(layer: 3, alpha: 0.4),
            metrics: ["markerDensity": 0.31, "baselineDensity": 0.02],
            control: .init(type: "randomMatchedNorm", metricValue: 0.05, margin: 0.0))
        let condition = ExperimentManifest.Condition(
            name: "x-recommended", slots: [.init(concept: "x", layer: 3, alpha: 0.4)],
            selection: provenance)
        let data = try JSONEncoder().encode(condition)
        let decoded = try JSONDecoder().decode(
            ExperimentManifest.Condition.self, from: data)
        #expect(decoded.selection == provenance)
    }

    @Test func promotionBlockRoundTripsAndLegacyArtifactsDecode() throws {
        let promotion = ModelVariantArtifact.Promotion(
            experiment: "e", experimentHash: "h", promotedAt: "2026-07-07T00:00:00Z",
            promotedBy: "criterion", sweepRun: "run",
            criterion: try SweepSelectionRule.resolve(nil).asCriterion,
            devPromptsHash: "d", winningCell: .init(layer: 3, alpha: 0.4),
            metrics: ["markerDensity": 0.3], control: nil,
            substrate: "swift-mlx", appVersion: "test")
        let variant = ModelVariantArtifact(
            name: "agent", baseModelID: "m", promptMode: "chatAssistant",
            qwenThinkingEnabled: false, temperature: 0, systemPrompt: "",
            promotion: promotion)
        let decoded = try JSONDecoder().decode(
            ModelVariantArtifact.self, from: JSONEncoder().encode(variant))
        #expect(decoded.promotion == promotion)

        // Legacy artifact JSON (no promotion key) decodes with nil.
        let legacy = """
            {"name": "old", "baseModelID": "m", "injections": [], \
            "promptMode": "chatAssistant"}
            """
        let old = try JSONDecoder().decode(
            ModelVariantArtifact.self, from: Data(legacy.utf8))
        #expect(old.promotion == nil)
    }

    @Test func poleProvenanceRoundTripsAndStaysAbsentOtherwise() throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        // A certificate without the record encodes WITHOUT the key — legacy
        // and non-mirrored certificate bytes (and their hashes) untouched.
        var promotion = ModelVariantArtifact.Promotion(
            experiment: "e", experimentHash: "h",
            promotedAt: "2026-08-27T00:00:00Z", promotedBy: "criterion",
            substrate: "swift-mlx", appVersion: "test")
        let plainJSON = String(
            decoding: try encoder.encode(promotion), as: UTF8.self)
        #expect(!plainJSON.contains("poleProvenance"))

        // Round trip, field for field.
        promotion.poleProvenance = .init(
            polesSwappedFromSource: true, sourceConcept: "courage",
            sourceStimulusSetHash: String(repeating: "p", count: 64),
            sourceTensorHash: String(repeating: "t", count: 64))
        let decoded = try JSONDecoder().decode(
            ModelVariantArtifact.Promotion.self,
            from: JSONEncoder().encode(promotion))
        #expect(decoded == promotion)
        #expect(decoded.poleProvenance?.sourceConcept == "courage")

        // A legacy certificate (no key) decodes with the record absent.
        let legacy = """
            {"experiment": "e", "experimentHash": "h", \
            "promotedAt": "2026-07-07T00:00:00Z", "promotedBy": "criterion", \
            "substrate": "swift-mlx", "appVersion": "old"}
            """
        let old = try JSONDecoder().decode(
            ModelVariantArtifact.Promotion.self, from: Data(legacy.utf8))
        #expect(old.poleProvenance == nil)
    }
}

/// Store-backed promote tests — extends the serialized `ExperimentStoreTests`
/// suite because they use process-global workspace overrides.
extension ExperimentStoreTests {

    private func withTempWorkspace<T>(_ body: (URL) throws -> T) rethrows -> T {
        let temp = FileManager.default.temporaryDirectory
            .appending(component: "promote-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(
            at: temp, withIntermediateDirectories: true)
        // Shared cross-suite lock: the workspace root is process-global
        // (see ExperimentRootOverrideLock).
        ExperimentRootOverrideLock.acquire()
        WorkspaceRoot.programmaticOverride = temp
        defer {
            WorkspaceRoot.programmaticOverride = nil
            ExperimentRootOverrideLock.release()
            try? FileManager.default.removeItem(at: temp)
        }
        return try body(temp)
    }

    private static let fearHash = String(repeating: "f", count: 64)

    /// Path equality modulo the /var → /private/var symlink: the catalog
    /// walks the (standardized) workspace root, the fixture builds paths from
    /// `temporaryDirectory` — same file, two spellings. The leaf is an
    /// artifact BASE path (no file exists at exactly that path), and
    /// `resolvingSymlinksInPath` bails on nonexistent leaves, so resolve the
    /// existing parent directory and re-append the leaf.
    private func samePath(_ a: String?, _ b: String) -> Bool {
        guard let a else { return false }
        // Through ArtifactIdentity: promote serializes the WORKSPACE-RELATIVE
        // reference (the portable cross-engine shape) while the test helpers
        // hand back absolute catalog ids — the resolver exists precisely to
        // make those compare equal.
        return ArtifactIdentity.canonical(a) == ArtifactIdentity.canonical(b)
    }

    /// A FULL recipe sidecar (readingPosition + neutralProjection +
    /// residualNormSource included) — what the extraction writers stamp —
    /// so the artifact can prove its recipe identity to promote. Pass nils
    /// or `extras` to simulate legacy or divergent artifacts.
    private func plantVectorArtifact(
        in root: URL, run: String = "20260707T000001000-extract",
        stimulusHash: String = fearHash, substrate: String? = "swift-mlx",
        method: String? = "meanDifference", revision: String? = "abc123",
        readingPosition: String? = "last token",
        neutralProjection: String? = "none",
        residualNormSource: String? = "extraction-stimuli",
        extras: [String: Any] = [:]
    ) throws -> String {
        let runDir = root.appending(components: "runs", run)
        try FileManager.default.createDirectory(
            at: runDir, withIntermediateDirectories: true)
        try Data("weights".utf8).write(
            to: runDir.appending(component: "fear.safetensors"))
        var sidecar: [String: Any] = [
            "modelID": "test/model", "concept": "fear",
            "stimulusSetHash": stimulusHash, "layerCount": 4, "hiddenSize": 2,
            "normsPerLayer": [1.0, 1.0, 1.0, 1.0],
            "residualNormPerLayer": [1.0, 1.0, 1.0, 1.0],
            "extractionDate": "2026-07-07T00:00:00Z",
        ]
        if let method { sidecar["extractionMethod"] = method }
        if let substrate { sidecar["substrate"] = substrate }
        if let revision { sidecar["revision"] = revision }
        if let readingPosition { sidecar["readingPosition"] = readingPosition }
        if let neutralProjection { sidecar["neutralProjection"] = neutralProjection }
        if let residualNormSource {
            sidecar["residualNormSource"] = residualNormSource
        }
        for (key, value) in extras { sidecar[key] = value }
        try JSONSerialization.data(withJSONObject: sidecar)
            .write(to: runDir.appending(component: "fear.json"))
        return runDir.appending(component: "fear").path
    }

    /// A whole commit, for a study whose promotion should have nothing to
    /// say: a shortened one is a name, and a name is told so.
    private static let wholeCommit = String(repeating: "a1b2c3d4e5", count: 4)

    /// The vector a sweep kept in its own folder, as one that loads: what a
    /// promotion checks the agent's vector against.
    private func plantTheSweepsOwnVector(in root: URL, run: String) throws {
        _ = try plantVectorArtifact(in: root, run: run, revision: Self.wholeCommit)
        let folder = root.appending(components: "runs", run)
        let sidecar = try JSONDecoder().decode(
            SteeringVectorSidecar.self,
            from: Data(contentsOf: folder.appending(component: "fear.json")))
        try SteeringVectorStore.save(
            vectors: ConceptVectors(perLayer: Array(repeating: [1, 0], count: 4)),
            sidecar: sidecar, to: folder, name: "fear")
    }

    private func promotableExperiment(
        name: String, withRecommendation: Bool = true,
        plantConditionRun: Bool = true, revision: String = "abc123"
    ) throws -> ExperimentManifest.SelectionProvenance {
        var manifest = try ExperimentStore.create(
            name: name, description: "", modelID: "test/model",
            modelRevision: revision)
        manifest.concepts.append(
            .init(name: "fear", stimulusSetHash: Self.fearHash, options: .init()))
        let provenance = ExperimentManifest.SelectionProvenance(
            sweepRun: "20260707T000000000-exp-\(name)-sweep",
            criterion: try SweepSelectionRule.resolve(nil).asCriterion,
            devPromptsHash: String(repeating: "d", count: 64),
            winningCell: .init(layer: 3, alpha: 0.4),
            metrics: ["markerDensity": 0.31, "baselineDensity": 0.02])
        if withRecommendation {
            manifest.conditions.append(
                .init(
                    name: "fear-recommended",
                    slots: [.init(concept: "fear", layer: 3, alpha: 0.4)],
                    bandWidth: 1, alphaInNormUnits: true, selection: provenance))
            if plantConditionRun {
                // Promotion verifies the condition's named run completed
                // and still matches (review 2026-08-03 round 3, P2) — a
                // promotable fixture must carry real evidence.
                try plantCompletedConditionRun(provenance: provenance)
            }
        }
        try ExperimentStore.save(manifest)
        if withRecommendation, plantConditionRun {
            // A sweep's snapshot is the whole study, recipe included.
            try Self.plantLevelSnapshot(
                in: ExperimentStore.runsDirectory.appending(component: provenance.sweepRun),
                study: manifest)
        }
        return provenance
    }

    /// The completed sweep run a `fear-recommended` condition names:
    /// directory + `recommendations.json` (the completion marker) whose
    /// entry matches — or deliberately mismatches — the condition.
    private func plantCompletedConditionRun(
        provenance: ExperimentManifest.SelectionProvenance,
        winning: ExperimentManifest.SelectionProvenance.Cell? = nil,
        entryStampedRun: String? = nil
    ) throws {
        let directory = ExperimentStore.runsDirectory
            .appending(component: provenance.sweepRun)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        var entry = provenance
        if let winning { entry.winningCell = winning }
        // entryStampedRun forges an entry claiming ANOTHER run — the
        // self-identity gate's test lever (round 5, P2).
        if let entryStampedRun { entry.sweepRun = entryStampedRun }
        let payload = try JSONEncoder().encode(["fear": entry])
        try payload.write(
            to: directory.appending(component: "recommendations.json"))
        try Self.plantLevelSnapshot(in: directory)
    }

    /// The manifest snapshot every sweep run writes at its start, as far as
    /// promotion reads it: the level the sweep's cells ran at, and, with
    /// `study`, the recipe of each concept.
    static func plantLevelSnapshot(
        in directory: URL, effort: String = "off", study: ExperimentManifest? = nil
    ) throws {
        var snapshot = try study.flatMap {
            try JSONSerialization.jsonObject(with: JSONEncoder().encode($0)) as? [String: Any]
        } ?? [:]
        snapshot["reasoningEffort"] = effort
        try JSONSerialization.data(withJSONObject: snapshot)
            .write(to: directory.appending(component: "experiment.json"))
    }

    /// What a reasoning sweep's recommendation says of its answers, added to
    /// a run's entries: one without it was scored before the answer rules,
    /// and is not promoted by the criterion.
    static func giveAnswerCounts(sweepRun: String) throws {
        let file = ExperimentStore.runsDirectory.appending(component: sweepRun)
            .appending(component: "recommendations.json")
        var all = try #require(
            try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
        for (concept, value) in all {
            guard var entry = value as? [String: Any] else { continue }
            entry["devAnswers"] = ["answered": 1, "generations": 1]
            entry["baselineDevAnswers"] = ["answered": 1, "generations": 1]
            all[concept] = entry
        }
        try JSONSerialization.data(withJSONObject: all).write(to: file)
    }

    @Test func promoteMintsAgentWithBirthCertificate() throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(name: "pr")
            let artifactID = try plantVectorArtifact(in: root)
            let record = try AgentPromotion.promote(
                experimentName: "pr", concept: "fear", log: { _ in })
            let agent = record.artifact
            #expect(agent.name == "pr-fear-agent")
            #expect(agent.baseModelID == "test/model")
            #expect(agent.alphaInNormUnits)
            #expect(agent.injections.count == 1)
            let got = agent.injections.first?.vectorArtifactID
            #expect(samePath(got, artifactID), "got \(got ?? "nil") want \(artifactID)")
            // PORTABLE, like the Python twin's `os.path.relpath`: an absolute
            // catalog id serialized into the artifact named this Mac's
            // filesystem, and every cluster run died resolving it literally
            // (2026-08-04).
            #expect(got?.hasPrefix("/") == false,
                    "vectorArtifactID must be workspace-relative, got \(got ?? "nil")")
            #expect(got?.hasPrefix("runs/") == true)
            #expect(agent.injections.first?.layer == 3)
            #expect(agent.injections.first?.alpha == 0.4)
            let promotion = try #require(agent.promotion)
            #expect(promotion.promotedBy == "criterion")
            #expect(promotion.overrideReason == nil)
            #expect(promotion.experiment == "pr")
            #expect(promotion.sweepRun == provenance.sweepRun)
            #expect(promotion.criterion == provenance.criterion)
            #expect(promotion.metrics == provenance.metrics)
            #expect(promotion.substrate == "swift-mlx")
            let manifest = try ExperimentStore.load(name: "pr")
            #expect(promotion.experimentHash == ExperimentStore.manifestHash(manifest))
            // The certificate records WHICH full recipe the matched artifact
            // satisfied.
            let ref = try #require(manifest.concepts.first)
            let required = try RecipeIdentity.required(manifest: manifest, ref: ref)
            #expect(promotion.recipeIdentityHash == RecipeIdentity.hash(required))
            // Decodable-absent: an ordinary promotion never gains the
            // mirrored-pole record.
            #expect(promotion.poleProvenance == nil)
            // The minted artifact is discoverable in the variant library.
            #expect(
                ModelVariantStore.scan().contains { $0.artifact.name == "pr-fear-agent" })
        }
    }

    /// FR6-B round 2: the agent carries the level the sweep's cells ran at,
    /// and a retry never hands back an agent minted at another level.
    @Test func promoteMintsAtTheSweepsLevelAndRefusesAStaleReuse() throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(name: "pr")
            // The sweep ran at medium (its run's snapshot says so)…
            try Self.plantLevelSnapshot(
                in: ExperimentStore.runsDirectory.appending(component: provenance.sweepRun),
                effort: "medium")
            try Self.giveAnswerCounts(sweepRun: provenance.sweepRun)
            // …and the study's level moved after it (set-sampling): the
            // default path, through the recommended condition, still mints
            // at the level the sweep's cells ran at (FR6-B round 3).
            var manifest = try ExperimentStore.load(name: "pr")
            manifest.reasoningEffort = "high"
            manifest.reasoningMaxTokens = 64
            manifest.qwenThinkingEnabled = nil
            try ExperimentStore.save(manifest)
            _ = try plantVectorArtifact(in: root)
            let record = try AgentPromotion.promote(
                experimentName: "pr", concept: "fear", log: { _ in })
            #expect(record.artifact.reasoningEffort == "medium")
            #expect(record.artifact.qwenThinkingEnabled)
            // The same promotion again returns that agent…
            let again = try AgentPromotion.promote(
                experimentName: "pr", concept: "fear", log: { _ in })
            #expect(again.url.resolvingSymlinksInPath().path
                == record.url.resolvingSymlinksInPath().path)
            #expect(again.artifact == record.artifact)
            // …but not one minted before promotion carried the level (this
            // engine used to mint such a study's agent with thinking off).
            var stale = record.artifact
            stale.reasoningEffort = nil
            stale.qwenThinkingEnabled = false
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(stale).write(to: record.url)
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "pr", concept: "fear", log: { _ in })
                Issue.record("a stale reuse must refuse")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("thinks at reasoning effort off"))
                #expect(error.lifecycleRefusal?.repairAction.hasSuffix(
                    "steerlab-cli experiment promote pr fear --agent-name pr-fear-agent-medium")
                    == true)
            }
            // A manual override's repair repeats its cell and its reason.
            let override = try AgentPromotion.promote(
                experimentName: "pr", concept: "fear", cell: (layer: 2, alpha: 0.25),
                overrideReason: "the prior study's setting", log: { _ in })
            var staleOverride = override.artifact
            staleOverride.reasoningEffort = nil
            staleOverride.qwenThinkingEnabled = false
            try encoder.encode(staleOverride).write(to: override.url)
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "pr", concept: "fear", cell: (layer: 2, alpha: 0.25),
                    overrideReason: "the prior study's setting", log: { _ in })
                Issue.record("a stale reuse must refuse")
            } catch let error as ExperimentError {
                #expect(error.lifecycleRefusal?.repairAction.hasSuffix(
                    "--agent-name pr-fear-agent-medium --cell 2:0.25 --reason "
                        + #"'the prior study'"'"'s setting'"#) == true,
                    "\(error.lifecycleRefusal?.repairAction ?? "")")
            }
        }
    }

    /// A sweep continued under the settings its checkpointed cells ran
    /// under: the agent takes their level, and its certificate carries the
    /// drift record and the note in the sweep's own words (the first case of
    /// `Tests/Fixtures/cross-engine/sweep-generation-drift.json`). Server
    /// twin: `promote._stamp_promotion_drift`.
    @Test func promoteCarriesTheSweepsContinuationNote() throws {
        let url = CodeResources.compiledCheckoutPath.appending(
            components: "Tests", "Fixtures", "cross-engine", "sweep-generation-drift.json")
        let contract = try #require(
            try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let first = try #require((contract["cases"] as? [[String: Any]])?.first)
        let expect = try #require(first["expect"] as? [String: Any])
        let entries = try JSONDecoder().decode(
            JSONValue.self,
            from: JSONSerialization.data(withJSONObject: try #require(first["entries"])))
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(name: "pr")
            let run = ExperimentStore.runsDirectory.appending(component: provenance.sweepRun)
            try Self.plantLevelSnapshot(in: run, effort: "low")
            try Self.giveAnswerCounts(sweepRun: provenance.sweepRun)
            try JSONEncoder().encode(
                ["notes": JSONValue.object(["generationDriftAtContinuation": entries])]
            ).write(to: run.appending(component: "config.json"))
            _ = try plantVectorArtifact(in: root)
            let record = try AgentPromotion.promote(
                experimentName: "pr", concept: "fear", log: { _ in })
            #expect(record.artifact.reasoningEffort == "xhigh")
            let promotion = try #require(record.artifact.promotion)
            #expect(promotion.generationDriftAtContinuation == entries)
            #expect(promotion.generationDriftNote == expect["certificateNote"] as? String)
            // Round-trips through the agent file.
            let reread = try JSONDecoder().decode(
                ModelVariantArtifact.self, from: Data(contentsOf: record.url))
            #expect(reread.promotion?.generationDriftNote == promotion.generationDriftNote)
        }
        // A sweep without the record stamps nothing.
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "pr")
            _ = try plantVectorArtifact(in: root)
            let record = try AgentPromotion.promote(
                experimentName: "pr", concept: "fear", log: { _ in })
            let object = try #require(
                try JSONSerialization.jsonObject(with: Data(contentsOf: record.url))
                    as? [String: Any])
            let promotion = try #require(object["promotion"] as? [String: Any])
            #expect(promotion["generationDriftAtContinuation"] == nil)
            #expect(promotion["generationDriftNote"] == nil)
        }
    }

    /// A recommendation whose winning cell's answers could not be established
    /// (`answersUnknown`, written by the Python engine continuing a sweep from
    /// before the answer rules) is not promoted by the criterion; promoting
    /// the cell by hand mints it, and the certificate says so. Server twin:
    /// `test_an_earlier_cell_whose_answers_are_unknown_is_held_back`.
    @Test func promoteHoldsBackARecommendationWhoseAnswersAreUnknown() throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(name: "ua")
            let run = ExperimentStore.runsDirectory.appending(component: provenance.sweepRun)
            let file = run.appending(component: "recommendations.json")
            var all = try #require(
                try JSONSerialization.jsonObject(with: Data(contentsOf: file))
                    as? [String: Any])
            var entry = try #require(all["fear"] as? [String: Any])
            entry["answersUnknown"] = [
                "winningCell": true, "baseline": false,
                "cells": [["layer": 3, "alpha": 0.4]],
            ]
            all["fear"] = entry
            try JSONSerialization.data(withJSONObject: all).write(to: file)
            _ = try plantVectorArtifact(in: root)
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "ua", concept: "fear", log: { _ in })
                Issue.record("a recommendation resting on unknown answers must be held back")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("could not be established"))
                #expect(error.lifecycleRefusal?.repairAction.contains("--cell") == true)
            }
            let record = try AgentPromotion.promote(
                experimentName: "ua", concept: "fear", cell: (layer: 3, alpha: 0.4),
                overrideReason: "read the replies by hand", log: { _ in })
            let promotion = try #require(record.artifact.promotion)
            #expect(promotion.promotedBy == "manualOverride")
            #expect(
                promotion.answersUnknown
                    == .object(["winningCell": .bool(true), "baseline": .bool(false)]))
            #expect(
                promotion.answersUnknownNote
                    == "Whether the winning cell wrote an answer in each development generation "
                    + "could not be established: the engine that generated them did not record "
                    + "it, and the retained text does not settle it. A person accepted the cell "
                    + "by promoting it explicitly.")
        }
    }

    /// A retry of a promotion that already minted its agent returns it
    /// unchanged, even when the recommendation now carries `answersUnknown`;
    /// only a NEW agent is held back. Server twin:
    /// `test_a_retried_promotion_returns_the_agent_it_minted`.
    @Test func aRetriedPromotionReturnsTheAgentItMinted() throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(name: "ur")
            _ = try plantVectorArtifact(in: root)
            let minted = try AgentPromotion.promote(
                experimentName: "ur", concept: "fear", log: { _ in })
            let certificate = try Data(contentsOf: minted.url)
            let file = ExperimentStore.runsDirectory.appending(component: provenance.sweepRun)
                .appending(component: "recommendations.json")
            var all = try #require(
                try JSONSerialization.jsonObject(with: Data(contentsOf: file))
                    as? [String: Any])
            var entry = try #require(all["fear"] as? [String: Any])
            entry["answersUnknown"] = ["winningCell": true, "baseline": false]
            all["fear"] = entry
            try JSONSerialization.data(withJSONObject: all).write(to: file)
            let again = try AgentPromotion.promote(
                experimentName: "ur", concept: "fear", log: { _ in })
            // The same file, however the temporary folder is spelled
            // (`/var` and `/private/var` are one place).
            #expect(
                again.url.resolvingSymlinksInPath() == minted.url.resolvingSymlinksInPath())
            #expect(try Data(contentsOf: minted.url) == certificate)
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "ur", concept: "fear", agentName: "another",
                    log: { _ in })
                Issue.record("a new agent from that recommendation must be held back")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("could not be established"))
            }
        }
    }

    /// A completed sweep of a reasoning study whose recommendation carries
    /// no answer counts was scored before the answer rules (by an engine
    /// that judged and graded whole replies): the Mac declines it by the
    /// criterion, as the engine does, mints it by hand with the certificate
    /// marked, and returns that agent on a retry. Server twin:
    /// `test_a_completed_grid_of_an_engine_that_scored_whole_replies`.
    @Test func aCompletedSweepScoredBeforeTheAnswerRulesIsPromotedOnlyByHand() throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(name: "sb")
            let run = ExperimentStore.runsDirectory.appending(component: provenance.sweepRun)
            try Self.plantLevelSnapshot(in: run, effort: "low")
            _ = try plantVectorArtifact(in: root)
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "sb", concept: "fear", log: { _ in })
                Issue.record("a grid scored before the answer rules must not be promoted by the criterion")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("not promoted by the criterion"))
                #expect(error.lifecycleRefusal?.repairAction.contains("--cell") == true)
            }
            let minted = try AgentPromotion.promote(
                experimentName: "sb", concept: "fear", cell: (layer: 3, alpha: 0.4),
                overrideReason: "read the grid by hand", log: { _ in })
            let promotion = try #require(minted.artifact.promotion)
            #expect(promotion.promotedBy == "manualOverride")
            #expect(promotion.scoredBeforeAnswerRules == true)
            #expect(
                promotion.scoredBeforeAnswerRulesNote
                    == AgentPromotion.scoredBeforeRulesCertificateNote)
            #expect(promotion.answersUnknown == nil)
            let again = try AgentPromotion.promote(
                experimentName: "sb", concept: "fear", cell: (layer: 3, alpha: 0.4),
                overrideReason: "read the grid by hand", log: { _ in })
            #expect(again.artifact == minted.artifact)
        }
    }

    /// The by-hand promotion `verify` and the freeze refusal print names no
    /// run and needs none: the held condition names its own sweep, and the
    /// certificate cites that one, marked, also after a later sweep that
    /// selected no cell. Server twin:
    /// `test_the_freeze_and_verify_promotions_record_the_condition_s_own_sweep`.
    @Test func thePrintedPromotionOfAHeldConditionCitesItsOwnSweep() throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(name: "fv")
            let runs = ExperimentStore.runsDirectory
            try Self.plantLevelSnapshot(
                in: runs.appending(component: provenance.sweepRun), effort: "low")
            _ = try plantVectorArtifact(in: root)
            let later = runs.appending(component: "20990101T000000000-exp-fv-sweep")
            try FileManager.default.createDirectory(at: later, withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: ["name": "fv", "reasoningEffort": "off"])
                .write(to: later.appending(component: "experiment.json"))
            try JSONSerialization.data(withJSONObject: ["fear": "no cell beats the baseline"])
                .write(to: later.appending(component: "recommendations.json"))
            let finding = try #require(
                HeldSweepConditions.draftFindings(for: try ExperimentStore.load(name: "fv")).first)
            #expect(finding.outcome == .held)
            let printed = HeldSweepConditions.promoteByHand("fv", finding)
            #expect(HeldSweepConditions.verifyAdvisory("fv", finding).contains(printed))
            #expect(HeldSweepConditions.repair("fv", [finding]).contains(printed))
            #expect(printed.hasPrefix("steerlab-cli experiment promote fv fear --cell 3:0.4 --reason "))
            let minted = try AgentPromotion.promote(
                experimentName: "fv", concept: "fear", cell: (layer: 3, alpha: 0.4),
                overrideReason: "read the grid by hand", log: { _ in })
            let promotion = try #require(minted.artifact.promotion)
            #expect(promotion.sweepRun == provenance.sweepRun)
            #expect(promotion.scoredBeforeAnswerRules == true)
            #expect(
                promotion.scoredBeforeAnswerRulesNote
                    == AgentPromotion.scoredBeforeRulesCertificateNote)
            #expect(minted.artifact.reasoningEffort == "low")
        }
    }

    /// A deferred (client-judged) sweep's own run says "awaiting judgment";
    /// its selection lives in the judgment run. A judgment of a grid scored
    /// before the answer rules (no `devAnswers`) is held back, and a cell
    /// taken by hand is marked; one judged under them is not. Server twin:
    /// `test_a_deferred_sweep_judged_before_the_rules_is_held_back`.
    @Test(arguments: [false, true])
    func aDeferredSweepIsDecidedFromItsJudgmentRun(judgedUnderTheRules: Bool) throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(name: "dj")
            let runs = ExperimentStore.runsDirectory
            let run = runs.appending(component: provenance.sweepRun)
            try Self.plantLevelSnapshot(in: run, effort: "low")
            _ = try plantVectorArtifact(in: root)
            let recommendations = run.appending(component: "recommendations.json")
            var block = try #require(
                try JSONSerialization.jsonObject(with: Data(contentsOf: recommendations))
                    as? [String: Any])["fear"] as? [String: Any] ?? [:]
            try JSONSerialization.data(withJSONObject: [
                "fear": "awaiting judgment — blinded packets emitted; judge them on "
                    + "the Mac, then complete-judgment computes the selection"
            ]).write(to: recommendations)
            let judgment = runs.appending(component: "20990101T000000000-exp-dj-sweep-judgment")
            try FileManager.default.createDirectory(at: judgment, withIntermediateDirectories: true)
            block["judgedOn"] = "client"
            if judgedUnderTheRules {
                block["devAnswers"] = ["answered": 1, "generations": 1]
                block["baselineDevAnswers"] = ["answered": 1, "generations": 1]
            }
            try JSONSerialization.data(withJSONObject: ["fear": block])
                .write(to: judgment.appending(component: "recommendations.json"))
            try Data("{}".utf8).write(to: judgment.appending(component: "judgment-source.json"))
            let cell = try #require(block["winningCell"] as? [String: Any])
            let layer = try #require(cell["layer"] as? Int)
            let alpha = try #require(cell["alpha"] as? Double)
            let rules = AgentPromotion.answerRulesDecision(
                sweepRun: provenance.sweepRun, concept: "fear", experimentName: "dj",
                heldCell: .object(["layer": .number(Double(layer)), "alpha": .number(alpha)]))
            #expect(rules.scoredBefore == !judgedUnderTheRules)
            let minted = try AgentPromotion.promote(
                experimentName: "dj", concept: "fear", cell: (layer: layer, alpha: alpha),
                overrideReason: "read the judged grid by hand", log: { _ in })
            let promotion = try #require(minted.artifact.promotion)
            #expect(promotion.scoredBeforeAnswerRules == (judgedUnderTheRules ? nil : true))
        }
    }

    /// Turn the study's inline sweep into one the Python engine ran and left
    /// "awaiting judgment", with, when `judged`, the judgment run that
    /// completed it. Returns the judgment run's name.
    private func deferSweep(
        _ provenance: ExperimentManifest.SelectionProvenance, name: String, judged: Bool
    ) throws -> String {
        let runs = ExperimentStore.runsDirectory
        let run = runs.appending(component: provenance.sweepRun)
        func object(_ url: URL) throws -> [String: Any] {
            try #require(
                try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        }
        func write(_ value: [String: Any], _ url: URL) throws -> String {
            let data = try JSONSerialization.data(withJSONObject: value)
            try data.write(to: url)
            return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        }
        let recommendations = run.appending(component: "recommendations.json")
        var block = try #require(try object(recommendations)["fear"] as? [String: Any])
        _ = try write(
            ["fear": "awaiting judgment — blinded packets emitted; judge them on the Mac, "
                + "then complete-judgment computes the selection"], recommendations)
        try Data((SweepRunCatalog.csvHeader + "\nfear,-1,0,0.01,0.8,1.0,50,false,1").utf8)
            .write(to: run.appending(component: "sweep.csv"))
        // The study as the sweep found it: without the projection.
        var snapshot = try ExperimentStore.load(name: name)
        snapshot.conditions = []
        try JSONEncoder().encode(snapshot).write(to: run.appending(component: "experiment.json"))
        _ = try write(
            ["substrate": "python-hf-transformers", "experimentHash": "of-the-other-engine"],
            run.appending(component: "config.json"))
        let pin = String(repeating: "a", count: 64)
        _ = try write(
            ["experiment": name, "sweepRun": provenance.sweepRun, "packetsSha256": pin,
             "experimentHash": "of-the-other-engine"],
            run.appending(component: "judging-manifest.json"))
        let judgment = "20260708T000000000-exp-\(name)-sweep-judgment"
        guard judged else { return judgment }
        let folder = runs.appending(component: judgment)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        block["judgedOn"] = "client"
        block["judgmentRun"] = judgment
        let selected = try write(
            ["fear": block], folder.appending(component: "recommendations.json"))
        let rows = try write(["winner": "A"], folder.appending(component: "judgments.jsonl"))
        _ = try write(
            ["schema": 1, "experiment": name, "sweepRun": provenance.sweepRun,
             "packetsSha256": pin, "experimentHashAtJudgment": "of-the-other-engine",
             "judgmentsSha256": rows, "recommendationsSha256": selected],
            folder.appending(component: "judgment-source.json"))
        return judgment
    }

    /// A deferred sweep whose judging is complete is promoted from the
    /// judgment run, with no run named and pinned, and its certificate names
    /// both runs. Server twin: `test_a_completed_deferred_winner_is_promoted`.
    @Test(arguments: ["condition", "no condition", "pinned"])
    func aCompletedDeferredSweepIsPromoted(route: String) throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(name: "dw")
            // The engine that ran the sweep extracted the vector too.
            _ = try plantVectorArtifact(in: root, substrate: "python-hf-transformers")
            let judgment = try deferSweep(provenance, name: "dw", judged: true)
            if route == "no condition" {
                var manifest = try ExperimentStore.load(name: "dw")
                manifest.conditions = []
                try ExperimentStore.save(manifest)
            }
            let record = try AgentPromotion.promote(
                experimentName: "dw", concept: "fear",
                pins: route == "pinned" ? .init(sweepRun: provenance.sweepRun) : nil,
                log: { _ in })
            let promotion = try #require(record.artifact.promotion)
            #expect(promotion.promotedBy == "criterion")
            #expect(promotion.sweepRun == provenance.sweepRun)
            #expect(promotion.judgmentRun == judgment)
            #expect(promotion.winningCell == provenance.winningCell)
            #expect(promotion.metrics == provenance.metrics)
            #expect(record.artifact.injections.first?.layer == 3)
            // The agent's file keeps it through a decode and a save.
            let read = try JSONDecoder().decode(
                ModelVariantArtifact.self, from: Data(contentsOf: record.url))
            #expect(read.promotion?.judgmentRun == judgment)
        }
    }

    /// A second sealed judgment run of the sweep: a copy of `judgment` under
    /// `stamp`, whose entry is `reason` (no cell won), or the same winner.
    private func secondJudgment(_ judgment: String, stamp: String, reason: String?) throws
        -> String
    {
        let runs = ExperimentStore.runsDirectory
        let second = stamp + judgment.dropFirst(stamp.count)
        let folder = runs.appending(component: second)
        try FileManager.default.copyItem(at: runs.appending(component: judgment), to: folder)
        func object(_ name: String) throws -> [String: Any] {
            try #require(
                try JSONSerialization.jsonObject(
                    with: Data(contentsOf: folder.appending(component: name))) as? [String: Any])
        }
        var entries = try object("recommendations.json")
        if let reason {
            entries["fear"] = reason
        } else {
            var block = try #require(entries["fear"] as? [String: Any])
            block["judgmentRun"] = second
            entries["fear"] = block
        }
        let data = try JSONSerialization.data(withJSONObject: entries)
        try data.write(to: folder.appending(component: "recommendations.json"))
        var marker = try object("judgment-source.json")
        marker["recommendationsSha256"] =
            SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        try JSONSerialization.data(withJSONObject: marker)
            .write(to: folder.appending(component: "judgment-source.json"))
        return second
    }

    /// Two accepted judgments that disagree: nothing uses either by itself
    /// (promotion by the criterion, and freeze), a draft's run says so, and
    /// the printed by-hand promotion works and records the conflict. Server
    /// twin: `test_judgments_of_one_sweep_that_disagree.py`.
    @Test(arguments: ["20260707T000000000", "20991231T000000000"])
    func judgmentsThatDisagreeAreUsedByNothingAutomatically(stamp: String) throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(name: "cf")
            _ = try plantVectorArtifact(in: root, substrate: "python-hf-transformers")
            let judgment = try deferSweep(provenance, name: "cf", judged: true)
            let second = try secondJudgment(judgment, stamp: stamp, reason: "no cell beat it")
            let cell = provenance.winningCell
            let command =
                "experiment promote cf fear --cell \(cell.layer):"
                + "\(HeldSweepConditions.commandAlpha(cell.alpha)) --reason \""
            for pinned in [false, true] {
                do {
                    _ = try AgentPromotion.promote(
                        experimentName: "cf", concept: "fear",
                        pins: pinned ? .init(sweepRun: provenance.sweepRun) : nil, log: { _ in })
                    Issue.record("it was promoted by the criterion")
                } catch let error as ExperimentError {
                    #expect(error.lifecycleRefusal?.gate == .promotionEvidence)
                    #expect(error.reason.contains("2 accepted judgments, and they disagree"))
                    #expect(error.reason.contains(judgment) && error.reason.contains(second))
                    let repair = try #require(error.lifecycleRefusal?.repairAction)
                    #expect(
                        repair.contains(
                            pinned
                                ? "steerlab-server experiment promote cf fear --sweep-run "
                                    + "\(provenance.sweepRun) --cell "
                                : "steerlab-cli \(command)"))
                }
            }
            #expect(ModelVariantStore.scan().isEmpty)

            let draft = try ExperimentStore.load(name: "cf")
            #expect(HeldSweepConditions.draftFindings(for: draft).map(\.outcome) == [.conflicting])
            let gate = try #require(RecipeSinceSweep.freezeOutcome(draft, name: "cf"))
            #expect(gate.refusal.contains(judgment) && gate.refusal.contains(second))
            let said = HeldSweepConditions.runAdvisories(draft)
            #expect(said.count == 1)
            #expect(said.first?.contains("This draft's run goes ahead with it") == true)
            #expect(said.first?.contains("steerlab-cli \(command)") == true)

            var notes: [String] = []
            let record = try AgentPromotion.promote(
                experimentName: "cf", concept: "fear", cell: (cell.layer, cell.alpha),
                overrideReason: "read the grid", note: { notes.append($0) }, log: { _ in })
            let promotion = try #require(record.artifact.promotion)
            #expect(promotion.promotedBy == "manualOverride")
            #expect(promotion.judgmentRun == nil)
            #expect(promotion.selectionOutcome?.hasPrefix("conflicting judgments: ") == true)
            #expect(promotion.selectionOutcome?.contains(second) == true)
            #expect(notes.contains { $0.contains("they disagree") })
        }
    }

    /// Two that agree count as the earliest, and a note says so.
    @Test(arguments: ["20260707T000000000", "20991231T000000000"])
    func judgmentsThatAgreeCountAsTheEarliest(stamp: String) throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(name: "ag")
            _ = try plantVectorArtifact(in: root, substrate: "python-hf-transformers")
            let judgment = try deferSweep(provenance, name: "ag", judged: true)
            let second = try secondJudgment(judgment, stamp: stamp, reason: nil)
            var notes: [String] = []
            let record = try AgentPromotion.promote(
                experimentName: "ag", concept: "fear", note: { notes.append($0) }, log: { _ in })
            #expect(record.artifact.promotion?.promotedBy == "criterion")
            #expect(record.artifact.promotion?.judgmentRun == min(judgment, second))
            #expect(notes.contains { $0.contains("they agree") })
            let draft = try ExperimentStore.load(name: "ag")
            #expect(HeldSweepConditions.draftFindings(for: draft).isEmpty)
        }
    }

    /// A sweep nobody has finished judging, and one whose judgment was
    /// altered, are refused before anything is written.
    @Test(arguments: [false, true])
    func aDeferredSweepWithoutAUsableCompletionIsRefused(pinned: Bool) throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(name: "aw")
            _ = try plantVectorArtifact(in: root)
            let judgment = try deferSweep(provenance, name: "aw", judged: false)
            func refusal() throws -> ExperimentError {
                do {
                    _ = try AgentPromotion.promote(
                        experimentName: "aw", concept: "fear",
                        pins: pinned ? .init(sweepRun: provenance.sweepRun) : nil,
                        log: { _ in })
                } catch let error as ExperimentError {
                    return error
                }
                throw ExperimentError(reason: "it was promoted")
            }
            let awaiting = try refusal()
            #expect(awaiting.reason.contains("is awaiting judgment for 'fear'"))
            let command = "steerlab-server experiment complete-sweep-judgment aw "
                + "--awaiting-run \(provenance.sweepRun) --judgments <judgments-file>"
            #expect(awaiting.reason.contains(command))
            let repair = try #require(awaiting.lifecycleRefusal?.repairAction)
            #expect(repair.contains(command))
            // The last command is spelled for the program that takes it.
            #expect(
                repair.hasSuffix(
                    pinned
                        ? "steerlab-server experiment promote aw fear --sweep-run "
                            + provenance.sweepRun
                        : "steerlab-cli experiment promote aw fear"))

            let folder = ExperimentStore.runsDirectory.appending(component: judgment)
            try? FileManager.default.removeItem(at: folder)
            try plantCompletedConditionRun(provenance: provenance)
            _ = try deferSweep(provenance, name: "aw", judged: true)
            try Data("{}".utf8).write(to: folder.appending(component: "judgments.jsonl"))
            let altered = try refusal()
            #expect(altered.reason.contains("judgments.jsonl does not hash to its stamp"))
            #expect(ModelVariantStore.scan().isEmpty)
        }
    }

    /// The draft names sweep A; a later sweep B found nothing. A is used, and
    /// the log and the caller are told. Naming the newest says nothing.
    /// Server twin: `test_the_newer_sweep_found_no_winner`.
    @Test func promotionSaysWhenANewerSweepIsNotUsed() throws {
        try withTempWorkspace { root in
            // Pinned to a whole commit, with the vector its sweep kept: a
            // promotion that has nothing of its own to say.
            let provenance = try promotableExperiment(
                name: "nn", revision: Self.wholeCommit)
            try plantTheSweepsOwnVector(in: root, run: provenance.sweepRun)
            var notes: [String] = []
            var lines: [String] = []
            _ = try AgentPromotion.promote(
                experimentName: "nn", concept: "fear", agentName: "first",
                note: { notes.append($0) }, log: { lines.append($0) })
            #expect(notes.isEmpty, "\(notes)")
            let newer = "20260709T000000000-exp-nn-sweep"
            try plantSweepRun(
                in: root, run: newer, recommendations: #"{"fear": "no eligible cell"}"#)
            let record = try AgentPromotion.promote(
                experimentName: "nn", concept: "fear", agentName: "second",
                note: { notes.append($0) }, log: { lines.append($0) })
            #expect(record.artifact.promotion?.sweepRun == provenance.sweepRun)
            let note = try #require(notes.first)
            #expect(notes.count == 1 && note.contains(provenance.sweepRun) && note.contains(newer))
            #expect(note.contains("it found no eligible winner (no eligible cell)"))
            #expect(lines.contains { $0.contains(note) })
        }
    }

    /// A damaged newer sweep folder never costs a promotion, or changes the
    /// agent it writes. Server twin:
    /// `test_a_damaged_newer_sweep_changes_nothing`.
    @Test(arguments: [
        ("experiment.json", "[]", true), ("experiment.json", "{", true),
        ("experiment.json", "{}", true), ("experiment.json", nil, true),
        ("config.json", "[]", true), ("config.json", #"{"substrate": [1]}"#, true),
        ("recommendations.json", "null", false), ("recommendations.json", "5", false),
        ("recommendations.json", #"["fear"]"#, false), ("recommendations.json", "{", false),
        ("recommendations.json", nil, false),
        ("recommendations.json", #"{"fear": 5}"#, false),
        ("recommendations.json", #"{"fear": null}"#, false),
        ("recommendations.json", #"{"fear": {}}"#, false),
        ("sweep.csv", nil, false), ("", nil, false),
    ] as [(String, String?, Bool)])
    func aDamagedNewerSweepChangesNothing(file: String, text: String?, said: Bool) throws {
        try withTempWorkspace { root in
            // Pinned to a whole commit, with the vector its sweep kept: a
            // promotion that has nothing of its own to say.
            let provenance = try promotableExperiment(
                name: "dn", revision: Self.wholeCommit)
            try plantTheSweepsOwnVector(in: root, run: provenance.sweepRun)
            var notes: [String] = []
            func promoted() throws -> ModelVariantArtifact {
                try AgentPromotion.promote(
                    experimentName: "dn", concept: "fear", agentName: "same",
                    note: { notes.append($0) }, log: { _ in }
                ).artifact
            }
            // The one field that differs between any two promotions.
            func bytes(_ artifact: ModelVariantArtifact) throws -> Data {
                let encoder = JSONEncoder()
                encoder.outputFormatting = .sortedKeys
                var object = try #require(
                    try JSONSerialization.jsonObject(with: encoder.encode(artifact))
                        as? [String: Any])
                object["createdAt"] = nil
                return try JSONSerialization.data(withJSONObject: object, options: .sortedKeys)
            }
            let clean = try bytes(promoted())
            #expect(notes.isEmpty)
            let newer = "29990101T000000000-exp-dn-sweep"
            try plantSweepRun(
                in: root, run: newer, recommendations: #"{"fear": "no eligible cell"}"#)
            let folder = root.appending(components: "runs", newer)
            let manager = FileManager.default
            let path = folder.path(percentEncoded: false)
            defer { try? manager.setAttributes([.posixPermissions: 0o755], ofItemAtPath: path) }
            if file.isEmpty {
                try manager.setAttributes([.posixPermissions: 0], ofItemAtPath: path)
            } else {
                let damaged = folder.appending(component: file)
                try? manager.removeItem(at: damaged)
                if let text { try Data(text.utf8).write(to: damaged) }
            }
            let artifact = try promoted()
            #expect(try bytes(artifact) == clean)
            #expect(artifact.promotion?.sweepRun == provenance.sweepRun)
            #expect(notes.count == (said ? 1 : 0))
            #expect(notes.allSatisfy { $0.contains(newer) })
        }
    }

    // MARK: mirrored-pole inheritance (promotion.poleProvenance)

    private static let parentStimulusHash = String(repeating: "p", count: 64)
    private static let sourceTensorHash = String(repeating: "t", count: 64)

    private static var negatedFrom: [String: Any] {
        [
            "path": "runs/20260707T000000100-extract/courage",
            "sha256TensorHash": sourceTensorHash,
            "sha256SidecarHash": String(repeating: "s", count: 64),
            "concept": "courage",
            "date": "2026-08-27T00:00:00Z",
        ]
    }

    @Test func promoteInheritsPoleProvenanceFromMirroredSidecar() throws {
        // The matched artifact's own sidecar declares the swap (a minted
        // mirror, `PoleMirror`): the certificate inherits the source pole —
        // concept and tensor hash from `negatedFrom`, the qualified parent
        // stimulus hash the sidecar carries verbatim — and the promote log
        // announces the negation.
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "mp")
            _ = try plantVectorArtifact(
                in: root,
                extras: [
                    "polesSwappedFromSource": true,
                    "negatedFrom": Self.negatedFrom,
                ])
            var messages: [String] = []
            let record = try AgentPromotion.promote(
                experimentName: "mp", concept: "fear",
                log: { messages.append($0) })
            let pole = try #require(record.artifact.promotion?.poleProvenance)
            #expect(pole.polesSwappedFromSource)
            #expect(pole.sourceConcept == "courage")
            // The mirror carries the SOURCE concept's hash verbatim,
            // qualified — so that is the source hash the certificate states.
            #expect(pole.sourceStimulusSetHash == Self.fearHash)
            #expect(pole.sourceTensorHash == Self.sourceTensorHash)
            #expect(messages.contains {
                $0.contains("MIRRORED POLE") && $0.contains("'courage'")
            })
        }
    }

    /// An artifact-pinned mirrored concept, promotable: the manifest pin
    /// carries the mirror linkage, the PINNED original sidecar (with its
    /// `negatedFrom`) sits at the pin's path, and the matched artifact is a
    /// materialized-copy-shaped sidecar satisfying the pinned recipe
    /// identity. `sidecarHashPin` overrides the pin's `sha256SidecarHash` to
    /// simulate a drifted/unverifiable pinned sidecar.
    private func mirrorPinnedExperiment(
        name: String, in root: URL, sidecarHashPin: String? = nil
    ) throws {
        _ = try promotableExperiment(name: name)
        let pinnedRun = "20260707T000000500-mirror"
        let pinnedDirectory = root.appending(components: "runs", pinnedRun)
        try FileManager.default.createDirectory(
            at: pinnedDirectory, withIntermediateDirectories: true)
        // A real minted mirror copies the source's FULL sidecar, so the
        // fixture carries the decoder's required fields too — the verified
        // read decodes it as a `SteeringVectorSidecar`, not loose JSON.
        let pinnedSidecar: [String: Any] = [
            "modelID": "test/model", "concept": "fear",
            "stimulusSetHash": Self.parentStimulusHash,
            "layerCount": 4, "hiddenSize": 2,
            "normsPerLayer": [1.0, 1.0, 1.0, 1.0],
            "extractionDate": "2026-08-27T00:00:00Z",
            "polesSwappedFromSource": true,
            "negatedFrom": Self.negatedFrom,
        ]
        let raw = try JSONSerialization.data(withJSONObject: pinnedSidecar)
        try raw.write(to: pinnedDirectory.appending(component: "fear.json"))
        var manifest = try ExperimentStore.load(name: name)
        manifest.concepts[0].options.method = .pinnedArtifact
        manifest.concepts[0].vectorArtifact = .init(
            path: "runs/\(pinnedRun)/fear",
            sha256TensorHash: String(repeating: "a", count: 64),
            sha256SidecarHash: sidecarHashPin ?? ExperimentStore.sha256Hex(raw),
            sourceMethod: "meanDifference",
            sourceConcept: "fear",
            residualNormSource: "extraction-stimuli",
            polesSwappedFromSource: true,
            sourceStimulusSetHash: Self.parentStimulusHash)
        try ExperimentStore.save(manifest)
        // The study was pinned before it was swept.
        try Self.plantLevelSnapshot(
            in: ExperimentStore.runsDirectory
                .appending(component: "20260707T000000000-exp-\(name)-sweep"),
            study: manifest)
        // The matched artifact: what a run materializes for a pinned concept.
        // A faithful materialization of a MIRRORED pin stamps what the
        // artifact records — the PARENT's order-sensitive hash, qualified by
        // the swap — which is what the identity demands for a swapped pin.
        _ = try plantVectorArtifact(
            in: root, stimulusHash: Self.parentStimulusHash,
            method: "pinnedArtifact",
            // It names what it was copied from, by the pin's own two hashes.
            extras: [
                "pinnedFrom": [
                    "path": "runs/\(pinnedRun)/fear",
                    "sha256TensorHash": String(repeating: "a", count: 64),
                    "sha256SidecarHash": sidecarHashPin ?? ExperimentStore.sha256Hex(raw),
                ]
            ])
    }

    @Test func promoteInheritsPoleProvenanceFromArtifactPin() throws {
        // The manifest's artifact pin declares the swap: the pin's facts
        // inherit directly, and the source concept/tensor hash are read from
        // the PINNED sidecar only after its bytes re-verify against the pin.
        try withTempWorkspace { root in
            try mirrorPinnedExperiment(name: "pinmp", in: root)
            let record = try AgentPromotion.promote(
                experimentName: "pinmp", concept: "fear", log: { _ in })
            let pole = try #require(record.artifact.promotion?.poleProvenance)
            #expect(pole.polesSwappedFromSource)
            #expect(pole.sourceConcept == "courage")
            #expect(pole.sourceStimulusSetHash == Self.parentStimulusHash)
            #expect(pole.sourceTensorHash == Self.sourceTensorHash)
        }
    }

    @Test func poleProvenancePinWithDriftedSidecarKeepsPinFactsOnly() throws {
        // An unverifiable pinned sidecar (drifted bytes) must not lend the
        // certificate its claims: the record keeps the manifest pin's own
        // facts, and the downgrade is loud.
        try withTempWorkspace { root in
            try mirrorPinnedExperiment(
                name: "pindrift", in: root,
                sidecarHashPin: String(repeating: "0", count: 64))
            var messages: [String] = []
            let record = try AgentPromotion.promote(
                experimentName: "pindrift", concept: "fear",
                log: { messages.append($0) })
            let pole = try #require(record.artifact.promotion?.poleProvenance)
            #expect(pole.polesSwappedFromSource)
            #expect(pole.sourceConcept == nil)
            #expect(pole.sourceStimulusSetHash == Self.parentStimulusHash)
            #expect(pole.sourceTensorHash == nil)
            #expect(messages.contains {
                $0.contains("carries the manifest pin's facts only")
            })
        }
    }

    /// Plants a sweep run directory (sweep.csv + recommendations.json) under
    /// the workspace's runs/, the manual-override path's evidence source.
    private func plantSweepRun(
        in root: URL, run: String, recommendations: String
    ) throws {
        let directory = root.appending(components: "runs", run)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        let csv = SweepRunCatalog.csvHeader
            + "\nfear,-1,0,0.01,0.8,1.0,50,false,1"
            + "\nfear,3,0.4,0.2,0.7,0.875,52,false,0.9"
        try csv.write(
            to: directory.appending(component: "sweep.csv"),
            atomically: true, encoding: .utf8)
        try recommendations.write(
            to: directory.appending(component: "recommendations.json"),
            atomically: true, encoding: .utf8)
        try Self.plantLevelSnapshot(in: directory)
    }

    @Test func promoteCellOverrideIsLoudAndStamped() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "ov")
            _ = try plantVectorArtifact(in: root)
            var messages: [String] = []
            let record = try AgentPromotion.promote(
                experimentName: "ov", concept: "fear",
                cell: (layer: 5, alpha: 0.2),
                overrideReason: "confirming the adjacent layer on purpose",
                log: { messages.append($0) })
            let promotion = try #require(record.artifact.promotion)
            #expect(promotion.promotedBy == "manualOverride")
            #expect(promotion.overrideReason == "confirming the adjacent layer on purpose")
            #expect(promotion.winningCell == .init(layer: 5, alpha: 0.2))
            // Declared criterion still travels (what the override deviated
            // from) but the winning cell's metrics do not.
            #expect(promotion.criterion != nil)
            #expect(promotion.metrics == nil)
            #expect(messages.contains { $0.contains("manualOverride") })
        }
    }

    // Review 2026-08-03 round 3, P2: a `<concept>-recommended` condition is
    // a PROJECTION of a sweep run, never evidence in itself — the criterion
    // path verifies the named run completed and still matches. Server twins:
    // test_promote_refuses_condition_whose_sweep_run_is_missing et al.

    @Test func promoteRefusesConditionWhoseSweepRunIsMissing() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "gm", plantConditionRun: false)
            _ = try plantVectorArtifact(in: root)
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "gm", concept: "fear", log: { _ in })
                Issue.record("a condition naming a missing run must refuse")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("which is not in runs/"))
            }
        }
    }

    @Test func promoteRefusesConditionWhoseSweepNeverCompleted() throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(
                name: "gi", plantConditionRun: false)
            _ = try plantVectorArtifact(in: root)
            // The save-before-marker crash window: run directory exists,
            // completion marker never landed.
            try FileManager.default.createDirectory(
                at: ExperimentStore.runsDirectory
                    .appending(component: provenance.sweepRun),
                withIntermediateDirectories: true)
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "gi", concept: "fear", log: { _ in })
                Issue.record("a marker-less run must refuse promotion")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("that sweep never completed"))
            }
        }
    }

    @Test func promoteRefusesConditionStaleAgainstItsRun() throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(
                name: "gs", plantConditionRun: false)
            _ = try plantVectorArtifact(in: root)
            try plantCompletedConditionRun(
                provenance: provenance,
                winning: .init(layer: 5, alpha: 0.1))
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "gs", concept: "fear", log: { _ in })
                Issue.record("a stale condition must refuse promotion")
            } catch let error as ExperimentError {
                #expect(
                    error.reason.contains("the manifest condition is stale"))
            }
        }
    }

    @Test func parseCSVSplitsCRLFServerFiles() throws {
        // Field incident 2026-08-04: the server's csv module writes CRLF,
        // and Swift's "\r\n" is ONE grapheme — a literal "\n" split saw
        // the whole file as a single header line, so every server-executed
        // sweep rendered an EMPTY grid with no error anywhere.
        let crlf = "concept,layer,alpha,markerDensity,distinct2,words,batteryAccuracy,objective\r\n"
            + "fear,-1,0,0.0,0.98,58.0,0.9,0.0\r\n"
            + "fear,31,0.2,0.0,0.98,54.5,0.9,2.24\r\n"
        let rows = try SweepRunCatalog.parseCSV(crlf)
        #expect(rows.count == 2)
        #expect(rows.last?.layer == 31)
        #expect(rows.last?.objective == 2.24)
        // The Swift-written LF form stays equivalent.
        let lf = crlf.replacingOccurrences(of: "\r\n", with: "\n")
        #expect(try SweepRunCatalog.parseCSV(lf).count == 2)
    }

    @Test func promoteFailsClosedWithoutSweepRunStamp() throws {
        // Round 4, P2: both engines' schemas stamp sweepRun — a condition
        // without one is hand-written or legacy, not criterion evidence.
        try withTempWorkspace { root in
            var manifest = try ExperimentStore.create(
                name: "glx", description: "", modelID: "test/model",
                modelRevision: "abc123")
            manifest.concepts.append(
                .init(name: "fear", stimulusSetHash: Self.fearHash,
                      options: .init()))
            let unstamped = ExperimentManifest.SelectionProvenance(
                sweepRun: "",
                criterion: try SweepSelectionRule.resolve(nil).asCriterion,
                devPromptsHash: String(repeating: "d", count: 64),
                winningCell: .init(layer: 3, alpha: 0.4),
                metrics: ["markerDensity": 0.31])
            manifest.conditions.append(
                .init(name: "fear-recommended",
                      slots: [.init(concept: "fear", layer: 3, alpha: 0.4)],
                      bandWidth: 1, alphaInNormUnits: true,
                      selection: unstamped))
            try ExperimentStore.save(manifest)
            _ = try plantVectorArtifact(in: root)
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "glx", concept: "fear", log: { _ in })
                Issue.record("an unstamped condition must fail closed")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("carries no sweepRun stamp"))
            }
        }
    }

    @Test func promoteRefusesSweepRunThatIsNotAPlainName() throws {
        // Round 4, P2: the run name joins onto runs/ — traversal refuses.
        try withTempWorkspace { root in
            var manifest = try ExperimentStore.create(
                name: "gtx", description: "", modelID: "test/model",
                modelRevision: "abc123")
            manifest.concepts.append(
                .init(name: "fear", stimulusSetHash: Self.fearHash,
                      options: .init()))
            let traversal = ExperimentManifest.SelectionProvenance(
                sweepRun: "../../etc",
                criterion: try SweepSelectionRule.resolve(nil).asCriterion,
                devPromptsHash: String(repeating: "d", count: 64),
                winningCell: .init(layer: 3, alpha: 0.4),
                metrics: ["markerDensity": 0.31])
            manifest.conditions.append(
                .init(name: "fear-recommended",
                      slots: [.init(concept: "fear", layer: 3, alpha: 0.4)],
                      bandWidth: 1, alphaInNormUnits: true,
                      selection: traversal))
            try ExperimentStore.save(manifest)
            _ = try plantVectorArtifact(in: root)
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "gtx", concept: "fear", log: { _ in })
                Issue.record("a traversal run name must refuse")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("not a plain run name"))
            }
        }
    }

    @Test func promoteCertificateCopiesFromTheRunNotTheCondition() throws {
        // Round 4, P1: same cell, drifted provenance — the certificate must
        // carry the RUN's criterion/metrics, never the condition's claims,
        // and the drift is logged loudly.
        try withTempWorkspace { root in
            var manifest = try ExperimentStore.create(
                name: "gcx", description: "", modelID: "test/model",
                modelRevision: "abc123")
            manifest.concepts.append(
                .init(name: "fear", stimulusSetHash: Self.fearHash,
                      options: .init()))
            let trueProvenance = ExperimentManifest.SelectionProvenance(
                sweepRun: "20260707T000000000-exp-gcx-sweep",
                criterion: try SweepSelectionRule.resolve(nil).asCriterion,
                devPromptsHash: String(repeating: "d", count: 64),
                winningCell: .init(layer: 3, alpha: 0.4),
                metrics: ["markerDensity": 0.31, "baselineDensity": 0.02])
            var tampered = trueProvenance
            tampered.metrics = ["markerDensity": 999]
            manifest.conditions.append(
                .init(name: "fear-recommended",
                      slots: [.init(concept: "fear", layer: 3, alpha: 0.4)],
                      bandWidth: 1, alphaInNormUnits: true,
                      selection: tampered))
            try ExperimentStore.save(manifest)
            try plantCompletedConditionRun(provenance: trueProvenance)
            _ = try plantVectorArtifact(in: root)
            var logs: [String] = []
            let record = try AgentPromotion.promote(
                experimentName: "gcx", concept: "fear",
                log: { logs.append($0) })
            let promotion = try #require(record.artifact.promotion)
            #expect(promotion.metrics == trueProvenance.metrics)
            #expect(logs.contains { $0.contains("differs from sweep run") })
        }
    }

    @Test func promoteRefusesRecommendationNotNamingItsOwnRun() throws {
        // Self-identity (round 5, P2): a directory whose entry stamps a
        // DIFFERENT run is a copied or edited directory — never evidence.
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(
                name: "gid", plantConditionRun: false)
            _ = try plantVectorArtifact(in: root)
            try plantCompletedConditionRun(
                provenance: provenance,
                entryStampedRun: "20260707T999999999-exp-other-sweep")
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "gid", concept: "fear", log: { _ in })
                Issue.record("an entry naming another run must refuse")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("does not name itself"))
            }
        }
    }

    @Test func promotePinnedContractValidatesThePlainRunName() throws {
        // Round 5, P1: the pinned path appends its run name onto runs/ —
        // traversal refuses through the same shared helper.
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "gpt")
            _ = try plantVectorArtifact(in: root)
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "gpt", concept: "fear",
                    pins: .init(sweepRun: "../../etc"), log: { _ in })
                Issue.record("a traversal pinned run name must refuse")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("not a plain run name"))
            }
        }
    }

    @Test func ambientFallbackRefusesRecommendationNotNamingItsRun() throws {
        // Round 6, P1: the ambient newest-run fallback (criterion path with
        // no projected condition — the frozen-manifest shape — and the
        // manual-override gate) applies the same self-identity check as
        // every other evidence path. Refusal is loud, never a silent skip.
        try withTempWorkspace { root in
            _ = try promotableExperiment(
                name: "gaf", withRecommendation: false)
            _ = try plantVectorArtifact(in: root)
            let forged = ExperimentManifest.SelectionProvenance(
                sweepRun: "20260101T000000000-exp-other-sweep",
                criterion: try SweepSelectionRule.resolve(nil).asCriterion,
                devPromptsHash: String(repeating: "d", count: 64),
                winningCell: .init(layer: 3, alpha: 0.4),
                metrics: [:])
            let payload = try JSONEncoder().encode(["fear": forged])
            try plantSweepRun(
                in: root, run: "20260707T000000000-exp-gaf-sweep",
                recommendations: String(decoding: payload, as: UTF8.self))
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "gaf", concept: "fear", log: { _ in })
                Issue.record("the ambient fallback must refuse a forged entry")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("does not name itself"))
            }
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "gaf", concept: "fear",
                    cell: (layer: 5, alpha: 0.2),
                    overrideReason: "deliberate deviation", log: { _ in })
                Issue.record("the override gate must refuse a forged entry")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("does not name itself"))
            }
        }
    }

    @Test func promoteCellOverrideWithoutAnySweepRefuses() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "nosweep", withRecommendation: false)
            _ = try plantVectorArtifact(in: root)
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "nosweep", concept: "fear",
                    cell: (layer: 5, alpha: 0.2), log: { _ in })
                Issue.record("override with no sweep at all must refuse")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("no sweep has run for 'fear'"))
                #expect(error.reason.contains("cannot replace one"))
            }
        }
    }

    @Test func promoteCellOverrideAfterFailedSweepStampsOutcome() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "failsweep", withRecommendation: false)
            _ = try plantVectorArtifact(in: root)
            let runName = "20260707T000010000-exp-failsweep-sweep"
            try plantSweepRun(
                in: root, run: runName,
                recommendations:
                    #"{"fear": "no cell passed the capability/coherence gates"}"#)
            let record = try AgentPromotion.promote(
                experimentName: "failsweep", concept: "fear",
                cell: (layer: 5, alpha: 0.2),
                overrideReason: "confirming despite the failed gates",
                log: { _ in })
            let promotion = try #require(record.artifact.promotion)
            #expect(promotion.promotedBy == "manualOverride")
            #expect(promotion.sweepRun == runName)
            #expect(
                promotion.selectionOutcome
                    == "no cell passed the capability/coherence gates")
            #expect(promotion.criterion == nil)
            #expect(promotion.metrics == nil)
        }
    }

    @Test func promoteCellOverrideCopiesProvenanceFromSweepRunEntry() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "runprov", withRecommendation: false)
            _ = try plantVectorArtifact(in: root)
            let runName = "20260707T000011000-exp-runprov-sweep"
            let devHash = String(repeating: "d", count: 64)
            try plantSweepRun(
                in: root, run: runName,
                recommendations: """
                    {"fear": {"sweepRun": "\(runName)",
                              "criterion": {"objective": {"metric": "markerDensity"},
                                            "constraints": {"capabilityTolerance": 0.15,
                                                            "coherenceFloor": 0.45}},
                              "devPromptsHash": "\(devHash)",
                              "winningCell": {"layer": 3, "alpha": 0.4},
                              "metrics": {"markerDensity": 0.31}}}
                    """)
            // Same cell as the sweep's winner: the winner's metrics travel.
            let same = try AgentPromotion.promote(
                experimentName: "runprov", concept: "fear",
                cell: (layer: 3, alpha: 0.4), log: { _ in })
            let samePromotion = try #require(same.artifact.promotion)
            #expect(samePromotion.sweepRun == runName)
            #expect(samePromotion.devPromptsHash == devHash)
            #expect(samePromotion.criterion != nil)
            #expect(samePromotion.metrics == ["markerDensity": 0.31])
            #expect(samePromotion.selectionOutcome == nil)
            // A DIFFERENT cell: criterion/context travel, metrics do not.
            let other = try AgentPromotion.promote(
                experimentName: "runprov", concept: "fear",
                agentName: "runprov-other", cell: (layer: 5, alpha: 0.2),
                log: { _ in })
            let otherPromotion = try #require(other.artifact.promotion)
            #expect(otherPromotion.sweepRun == runName)
            #expect(otherPromotion.criterion != nil)
            #expect(otherPromotion.metrics == nil)
        }
    }

    /// A sweep on a FROZEN manifest cannot stamp `<concept>-recommended` —
    /// its selection lives only in the run's recommendations.json. Criterion
    /// promotion (no --cell) must fall back to that evidence and promote it
    /// as `promotedBy: "criterion"` with the full provenance copied.
    /// (Simulated the way it manifests: no stamped condition, run evidence
    /// present — the mechanism is the missing condition, not the status.)
    @Test func promoteCriterionFallsBackToSweepRunEvidence() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "frozenrec", withRecommendation: false)
            _ = try plantVectorArtifact(in: root)
            let runName = "20260707T000012000-exp-frozenrec-sweep"
            let devHash = String(repeating: "d", count: 64)
            try plantSweepRun(
                in: root, run: runName,
                recommendations: """
                    {"fear": {"sweepRun": "\(runName)",
                              "criterion": {"objective": {"metric": "markerDensity"},
                                            "constraints": {"capabilityTolerance": 0.15,
                                                            "coherenceFloor": 0.45}},
                              "devPromptsHash": "\(devHash)",
                              "winningCell": {"layer": 3, "alpha": 0.4},
                              "metrics": {"markerDensity": 0.31},
                              "control": {"type": "randomMatchedNorm",
                                          "metricValue": 0.05, "margin": 0.0}}}
                    """)
            let record = try AgentPromotion.promote(
                experimentName: "frozenrec", concept: "fear", log: { _ in })
            let agent = record.artifact
            // The sweep writes norm-unit cells: run-evidence defaults.
            #expect(agent.injections.first?.layer == 3)
            #expect(agent.injections.first?.alpha == 0.4)
            #expect(agent.bandWidth == 1)
            #expect(agent.alphaInNormUnits)
            let promotion = try #require(agent.promotion)
            #expect(promotion.promotedBy == "criterion")
            #expect(promotion.overrideReason == nil)
            #expect(promotion.sweepRun == runName)
            #expect(promotion.devPromptsHash == devHash)
            #expect(promotion.criterion?.objective?.metric == "markerDensity")
            #expect(promotion.winningCell == .init(layer: 3, alpha: 0.4))
            #expect(promotion.metrics == ["markerDensity": 0.31])
            #expect(promotion.control?.type == "randomMatchedNorm")
            #expect(promotion.selectionOutcome == nil)
        }
    }

    /// A failure entry is a sweep that RAN and selected nothing: criterion
    /// promotion must refuse with the sweep's own conclusion — only a loud
    /// manual override can promote past it.
    @Test func promoteCriterionRefusesOnFailedSweepEvidence() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "failcrit", withRecommendation: false)
            _ = try plantVectorArtifact(in: root)
            try plantSweepRun(
                in: root, run: "20260707T000013000-exp-failcrit-sweep",
                recommendations:
                    #"{"fear": "no cell passed the capability/coherence gates"}"#)
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "failcrit", concept: "fear", log: { _ in })
                Issue.record("criterion promotion after a failed selection must refuse")
            } catch let error as ExperimentError {
                #expect(error.reason.contains(
                    "the sweep selected no cell for 'fear'"))
                #expect(error.reason.contains(
                    "no cell passed the capability/coherence gates"))
                #expect(error.reason.contains("manual override"))
            }
        }
    }

    /// When BOTH a stamped manifest condition and newer run evidence exist,
    /// the manifest condition wins — it is the declared, saved state.
    @Test func promoteCriterionPrefersManifestConditionOverRunEvidence() throws {
        try withTempWorkspace { root in
            let provenance = try promotableExperiment(name: "prec")
            _ = try plantVectorArtifact(in: root)
            let newerRun = "20260708T000000000-exp-prec-sweep"
            try plantSweepRun(
                in: root, run: newerRun,
                recommendations: """
                    {"fear": {"sweepRun": "\(newerRun)",
                              "criterion": {"objective": {"metric": "markerDensity"}},
                              "devPromptsHash": "\(String(repeating: "e", count: 64))",
                              "winningCell": {"layer": 2, "alpha": 0.1},
                              "metrics": {"markerDensity": 0.99}}}
                    """)
            let record = try AgentPromotion.promote(
                experimentName: "prec", concept: "fear", log: { _ in })
            let promotion = try #require(record.artifact.promotion)
            #expect(promotion.sweepRun == provenance.sweepRun)
            #expect(promotion.sweepRun != newerRun)
            #expect(promotion.winningCell == .init(layer: 3, alpha: 0.4))
            #expect(promotion.metrics == provenance.metrics)
            #expect(record.artifact.injections.first?.layer == 3)
            #expect(record.artifact.injections.first?.alpha == 0.4)
        }
    }

    @Test func promoteRequiresASweepRecommendation() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "norec", withRecommendation: false)
            _ = try plantVectorArtifact(in: root)
            #expect(throws: ExperimentError.self) {
                try AgentPromotion.promote(
                    experimentName: "norec", concept: "fear", log: { _ in })
            }
        }
    }

    @Test func promoteRequiresAMatchingArtifact() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "noart")
            // Wrong stimulus hash: recipe identity fails, never a fallback.
            _ = try plantVectorArtifact(
                in: root, stimulusHash: String(repeating: "0", count: 64))
            #expect(throws: ExperimentError.self) {
                try AgentPromotion.promote(
                    experimentName: "noart", concept: "fear", log: { _ in })
            }
        }
    }

    /// The live bug (2026-07-08): a successful sweep derived vectors in
    /// memory but never persisted them, so Create Agent refused with "no
    /// extraction artifact … matches this experiment's recipe". `sweep` now
    /// persists through the SAME sidecar writer extract/validate use
    /// (`extractAll(into: runDirectory)`), so a sweep run directory carrying
    /// the artifact must satisfy promote with NO separate extract run.
    @Test func promoteMatchesArtifactPersistedInSweepRunDirectory() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "swpro", withRecommendation: false)
            let runName = "20260708T000020000-exp-swpro-sweep"
            let devHash = String(repeating: "d", count: 64)
            try plantSweepRun(
                in: root, run: runName,
                recommendations: """
                    {"fear": {"sweepRun": "\(runName)",
                              "criterion": {"objective": {"metric": "judgeScore"}},
                              "devPromptsHash": "\(devHash)",
                              "winningCell": {"layer": 3, "alpha": 0.4},
                              "metrics": {"judgeScore": 0.83,
                                          "baselineJudgeScore": 0.5}}}
                    """)
            // The vector artifact lives INSIDE the sweep run directory — the
            // post-fix layout — and is the workspace's ONLY artifact.
            let artifactID = try plantVectorArtifact(in: root, run: runName)
            let record = try AgentPromotion.promote(
                experimentName: "swpro", concept: "fear", log: { _ in })
            let got = record.artifact.injections.first?.vectorArtifactID
            #expect(samePath(got, artifactID), "got \(got ?? "nil") want \(artifactID)")
            #expect(got?.contains(runName) == true)
            let promotion = try #require(record.artifact.promotion)
            #expect(promotion.promotedBy == "criterion")
            #expect(promotion.sweepRun == runName)
            #expect(promotion.metrics?["judgeScore"] == 0.83)
        }
    }

    @Test func promoteSkipsForeignSubstrateArtifactsAndPrefersNewest() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "pick")
            // A foreign-substrate artifact never matches…
            _ = try plantVectorArtifact(
                in: root, run: "20260707T000003000-extract",
                substrate: "python-hf-transformers")
            // …and among native matches, the newest run wins.
            _ = try plantVectorArtifact(in: root, run: "20260707T000001000-extract")
            let newest = try plantVectorArtifact(
                in: root, run: "20260707T000002000-extract")
            let record = try AgentPromotion.promote(
                experimentName: "pick", concept: "fear", log: { _ in })
            #expect(samePath(record.artifact.injections.first?.vectorArtifactID, newest))
        }
    }

    /// A legacy artifact (six-field sidecar: no reading position, projection,
    /// or norm source) can no longer be silently matched: promote refuses,
    /// NAMES every recipe field the artifact cannot prove, and says how to
    /// fix it — never a fallback to the old partial-field match.
    @Test func promoteRefusesLegacyArtifactNamingUnprovableFields() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "legacyart")
            _ = try plantVectorArtifact(
                in: root, readingPosition: nil, neutralProjection: nil,
                residualNormSource: nil)
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "legacyart", concept: "fear", log: { _ in })
                Issue.record("legacy artifact must refuse, never partially match")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("cannot prove recipe fields"))
                #expect(error.reason.contains(
                    "[neutralProjection, readingPosition, residualNormSource]"))
                #expect(error.reason.contains("re-extract to stamp the full recipe"))
            }
        }
    }

    /// A near-miss candidate must be actionable: the refusal compares the
    /// canonical identity components and NAMES every differing field with
    /// both values — "revision (manifest: …, artifact: …)" — never just "a
    /// DIFFERENT recipe identity" (the 2026-07-14 lesson: an opaque refusal
    /// hid a one-field revision mismatch on the server). Same wording shape
    /// as the server's refusal.
    @Test func promoteRefusalNamesDifferingRecipeFieldsPerCandidate() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "fdiff")  // revision "abc123"
            // Candidate 1: only the revision differs (the server bug's shape).
            _ = try plantVectorArtifact(
                in: root, run: "20260707T000005000-extract",
                revision: "def456789012345678")
            // Candidate 2: right revision, divergent projection recipe.
            _ = try plantVectorArtifact(
                in: root, run: "20260707T000006000-extract",
                neutralProjection: "legacy-pooled top-3 neutral PCs")
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "fdiff", concept: "fear", log: { _ in })
                Issue.record("divergent candidates must refuse")
            } catch let error as ExperimentError {
                let message = error.reason
                // Artifact ids are absolute; assert on the run-relative tail
                // (the catalog standardizes /var → /private/var).
                #expect(message.contains(
                    "20260707T000005000-extract/fear' carries a DIFFERENT "
                        + "recipe identity (never matched by recency) — "
                        + "revision (manifest: abc123, artifact: def456789012…)"))
                #expect(message.contains("20260707T000006000-extract/fear'"))
                #expect(message.contains(
                    "neutralProjection.mode (manifest: none, artifact: legacyPooled)"))
                #expect(message.contains(
                    "neutralProjection.count (manifest: null, artifact: 3)"))
                // The old bare counter phrasing is gone.
                #expect(!message.contains(
                    "candidate artifact(s) carry a DIFFERENT recipe identity"))
            }
        }
    }

    /// A stamped-but-mismatched candidate (path (a)) still gets a field
    /// diff, computed from its recorded sidecar fields.
    @Test func promoteRefusalDiffsAStampedButMismatchedCandidate() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "fstamp")
            let sidecarComponents = RecipeIdentity.Components(
                concept: "fear", modelID: "test/model",
                revision: "def456789012345678",
                extractionMethod: "meanDifference",
                stimulusSetHash: Self.fearHash,
                readingPositionMode: "lastToken", readingPositionParameter: nil,
                projectionMode: "none", projectionCount: nil,
                projectionExplainedVariance: nil, projectionBasisHash: nil,
                residualNormSource: "extraction-stimuli", normCorpusHash: nil,
                grandMeanPopulation: nil)
            _ = try plantVectorArtifact(
                in: root, run: "20260707T000007000-extract",
                revision: "def456789012345678",
                extras: ["recipeIdentityHash": RecipeIdentity.hash(sidecarComponents)])
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "fstamp", concept: "fear", log: { _ in })
                Issue.record("stamped mismatch must refuse with a field diff")
            } catch let error as ExperimentError {
                // Run-relative tail: the catalog standardizes /var →
                // /private/var, so the absolute fixture path may differ.
                #expect(error.reason.contains(
                    "20260707T000007000-extract/fear' carries a DIFFERENT "
                        + "recipe identity"))
                #expect(error.reason.contains(
                    "revision (manifest: abc123, artifact: def456789012…)"))
            }
        }
    }

    /// Swift never had the server's revision asymmetry —
    /// `loadContainer(pinning:)` writes the resolved revision into a draft
    /// manifest before extraction, and `saveVectorSidecar` stamps the
    /// MANIFEST's revision — so a revision-less draft and its own artifacts
    /// agree (null == null) at the promotion-matching level.
    @Test func promoteMatchesWhenManifestAndArtifactBothLackARevision() throws {
        try withTempWorkspace { root in
            var manifest = try ExperimentStore.create(
                name: "norev", description: "", modelID: "test/model")
            manifest.concepts.append(
                .init(name: "fear", stimulusSetHash: Self.fearHash, options: .init()))
            manifest.conditions.append(
                .init(
                    name: "fear-recommended",
                    slots: [.init(concept: "fear", layer: 3, alpha: 0.4)],
                    bandWidth: 1, alphaInNormUnits: true,
                    selection: .init(
                        sweepRun: "20260707T000000000-exp-norev-sweep",
                        criterion: try SweepSelectionRule.resolve(nil).asCriterion,
                        devPromptsHash: String(repeating: "d", count: 64),
                        winningCell: .init(layer: 3, alpha: 0.4),
                        metrics: [:])))
            try ExperimentStore.save(manifest)
            try plantCompletedConditionRun(
                provenance: #require(
                    manifest.conditions.first?.selection))
            let artifactID = try plantVectorArtifact(in: root, revision: nil)
            let record = try AgentPromotion.promote(
                experimentName: "norev", concept: "fear", log: { _ in })
            #expect(samePath(record.artifact.injections.first?.vectorArtifactID,
                             artifactID))
        }
    }

    /// Newest-wins must never break a tie between DIFFERENT recipes: a newer
    /// artifact whose reading position (or projection, or norm source)
    /// differs is excluded, and the older exact-identity match wins.
    @Test func promoteNeverLetsANewerDifferentRecipeWin() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "tiebreak")
            let matching = try plantVectorArtifact(
                in: root, run: "20260707T000001000-extract")
            // Newer, but a different recipe on each newly covered axis.
            _ = try plantVectorArtifact(
                in: root, run: "20260707T000002000-extract",
                readingPosition: "mean from token 50")
            _ = try plantVectorArtifact(
                in: root, run: "20260707T000003000-extract",
                neutralProjection: "legacy-pooled top-3 neutral PCs")
            _ = try plantVectorArtifact(
                in: root, run: "20260707T000004000-extract",
                residualNormSource: "neutral-corpus",
                extras: ["neutralCorpusHash": String(repeating: "0", count: 64)])
            let record = try AgentPromotion.promote(
                experimentName: "tiebreak", concept: "fear", log: { _ in })
            #expect(samePath(record.artifact.injections.first?.vectorArtifactID, matching))
        }
    }

    /// Path (a): an artifact stamped with the exact required
    /// `recipeIdentityHash` matches on the stamp — the normal case for every
    /// artifact the extraction writers produce going forward.
    @Test func promoteMatchesStampedRecipeIdentityHash() throws {
        try withTempWorkspace { root in
            _ = try promotableExperiment(name: "stamped")
            let manifest = try ExperimentStore.load(name: "stamped")
            let ref = try #require(manifest.concepts.first)
            let requiredHash = RecipeIdentity.hash(
                try RecipeIdentity.required(manifest: manifest, ref: ref))
            // Deliberately sparse otherwise (legacy-shaped): the stamp alone
            // carries the proof.
            let artifactID = try plantVectorArtifact(
                in: root, readingPosition: nil, neutralProjection: nil,
                residualNormSource: nil,
                extras: ["recipeIdentityHash": requiredHash])
            let record = try AgentPromotion.promote(
                experimentName: "stamped", concept: "fear", log: { _ in })
            #expect(samePath(record.artifact.injections.first?.vectorArtifactID, artifactID))
            #expect(record.artifact.promotion?.recipeIdentityHash == requiredHash)
            // A WRONG stamp is a different identity, not a fallback candidate.
            _ = try plantVectorArtifact(
                in: root, run: "20260707T000009000-extract",
                readingPosition: nil, neutralProjection: nil,
                residualNormSource: nil,
                extras: ["recipeIdentityHash": String(repeating: "e", count: 64)])
            let again = try AgentPromotion.promote(
                experimentName: "stamped", concept: "fear",
                agentName: "stamped-2", log: { _ in })
            #expect(samePath(again.artifact.injections.first?.vectorArtifactID, artifactID))
        }
    }

    /// Grand-mean promotion requires the artifact to prove the FULL
    /// comparison population (every member + stories hash); an artifact
    /// without the stamp refuses, one with a matching population promotes —
    /// including across the Swift/server norm-source label unification.
    @Test func promoteGrandMeanMatchesOnTheFullPopulation() throws {
        try withTempWorkspace { root in
            var manifest = try ExperimentStore.create(
                name: "gm", description: "", modelID: "test/model",
                modelRevision: "abc123")
            manifest.concepts.append(
                .init(
                    name: "fear", stimulusSetHash: Self.fearHash,
                    options: .init(method: .emotionGrandMean)))
            let population = [
                "fear": Self.fearHash,
                "joy": String(repeating: "a", count: 64),
                "anger": String(repeating: "b", count: 64),
            ]
            manifest.grandMeanCorpus = .init(
                concepts: ["fear", "joy", "anger"], hashes: population)
            manifest.conditions.append(
                .init(
                    name: "fear-recommended",
                    slots: [.init(concept: "fear", layer: 3, alpha: 0.4)],
                    bandWidth: 1, alphaInNormUnits: true,
                    selection: .init(
                        sweepRun: "20260707T000000000-exp-gm-sweep",
                        criterion: try SweepSelectionRule.resolve(nil).asCriterion,
                        devPromptsHash: String(repeating: "d", count: 64),
                        winningCell: .init(layer: 3, alpha: 0.4),
                        metrics: [:])))
            try ExperimentStore.save(manifest)
            try plantCompletedConditionRun(
                provenance: #require(
                    manifest.conditions.first?.selection))

            // No population stamp: unprovable, named.
            _ = try plantVectorArtifact(
                in: root, method: "emotionGrandMean",
                residualNormSource: "multi-concept-corpus")
            do {
                _ = try AgentPromotion.promote(
                    experimentName: "gm", concept: "fear", log: { _ in })
                Issue.record("grand-mean artifact without population must refuse")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("[grandMeanPopulation]"))
            }

            // A DIFFERENT population (one member's stories drifted) refuses.
            var drifted = population
            drifted["joy"] = String(repeating: "c", count: 64)
            _ = try plantVectorArtifact(
                in: root, run: "20260707T000002000-extract",
                method: "emotionGrandMean",
                residualNormSource: "multi-concept-corpus",
                extras: ["grandMeanPopulation": drifted])
            #expect(throws: ExperimentError.self) {
                try AgentPromotion.promote(
                    experimentName: "gm", concept: "fear", log: { _ in })
            }

            // The full pinned population matches — with the Swift-recorded
            // "multi-concept-corpus" label unifying to the canonical source.
            let artifactID = try plantVectorArtifact(
                in: root, run: "20260707T000003000-extract",
                method: "emotionGrandMean",
                residualNormSource: "multi-concept-corpus",
                extras: ["grandMeanPopulation": population])
            let record = try AgentPromotion.promote(
                experimentName: "gm", concept: "fear", log: { _ in })
            #expect(samePath(record.artifact.injections.first?.vectorArtifactID, artifactID))
        }
    }

    @Test func judgeScoreObjectiveResolvesFromWorkspacePins() throws {
        try withTempWorkspace { root in
            // A real pinned rubric file + a local judge panel: resolution
            // embeds the PINNED hash and the judges verbatim in the resolved
            // criterion (no credential needed for local judges).
            let rubricDirectory = root.appending(components: "prompts", "rubrics")
            try FileManager.default.createDirectory(
                at: rubricDirectory, withIntermediateDirectories: true)
            let text = "Which response expresses more dread?\n"
            try text.write(
                to: rubricDirectory.appending(component: "r.md"),
                atomically: true, encoding: .utf8)
            let hash = SHA256.hash(data: Data(text.utf8))
                .map { String(format: "%02x", $0) }.joined()
            var manifest = ExperimentManifest(
                name: "jsr", description: "", modelID: "test/model")
            manifest.judgeRubricFile = "prompts/rubrics/r.md"
            manifest.judgeRubricHash = hash
            // The local judge names the STUDY model — a different local
            // model refuses at sweep start (one loaded model; covered in
            // SweepJudgeResolutionTests).
            manifest.judges = [.init(name: "j1", kind: "local", model: "test/model")]
            let criterion = try SweepSelectionRule.resolve(
                .init(objective: .init(metric: "judgeScore")))
            let objective = try SweepSelectionRule.resolveObjective(
                criterion: criterion, spec: nil, manifest: manifest,
                hasClaudeCredential: false)
            let embedded = criterion.asCriterion(objective: objective)
            #expect(embedded.objective?.metric == "judgeScore")
            #expect(embedded.objective?.judgeRubricHash == hash)
            #expect(embedded.objective?.judges == manifest.judges)
            #expect(embedded.objective?.choicePromptsFile == nil)
        }
    }

    @Test func freezeAdvisoriesFlagUndeclaredSelections() throws {
        let handMade = ModelVariantArtifact(
            name: "hand", baseModelID: "m", promptMode: "chatAssistant",
            qwenThinkingEnabled: false, temperature: 0, systemPrompt: "")
        let promoted = ModelVariantArtifact(
            name: "born", baseModelID: "m", promptMode: "chatAssistant",
            qwenThinkingEnabled: false, temperature: 0, systemPrompt: "",
            promotion: .init(
                experiment: "e", experimentHash: "h",
                promotedAt: "2026-07-07T00:00:00Z", promotedBy: "criterion",
                substrate: "swift-mlx", appVersion: "test"))
        let overridden = ModelVariantArtifact(
            name: "ovr", baseModelID: "m", promptMode: "chatAssistant",
            qwenThinkingEnabled: false, temperature: 0, systemPrompt: "",
            promotion: .init(
                experiment: "e", experimentHash: "h",
                promotedAt: "2026-07-07T00:00:00Z", promotedBy: "manualOverride",
                overrideReason: "adjacent layer on purpose",
                substrate: "swift-mlx", appVersion: "test"))
        try withTempWorkspace { _ in
            var manifest = try ExperimentStore.create(
                name: "adv", description: "", modelID: "test/model",
                modelRevision: "abc123")
            manifest.variantConditions = [
                .init(name: "hand", artifactPath: "x", artifactHash: "h", artifact: handMade)
            ]
            let advisories = ExperimentStore.freezeAdvisories(for: manifest)
            #expect(advisories.count == 1)
            #expect(advisories.first?.contains("hand-created") == true)
            manifest.variantConditions = [
                .init(name: "born", artifactPath: "x", artifactHash: "h", artifact: promoted)
            ]
            #expect(ExperimentStore.freezeAdvisories(for: manifest).isEmpty)

            // Override-promoted agents get their own advisory, carrying the
            // documented reason.
            manifest.variantConditions = [
                .init(name: "ovr", artifactPath: "x", artifactHash: "h", artifact: overridden)
            ]
            let overrideAdvisories = ExperimentStore.freezeAdvisories(for: manifest)
            #expect(overrideAdvisories.count == 1)
            #expect(overrideAdvisories.first?.contains("manual override") == true)
            #expect(
                overrideAdvisories.first?.contains("adjacent layer on purpose") == true)

            // A confirmation policy whose source agent is hand-created is
            // surfaced even though confirmation studies attach PLAIN
            // conditions (the variant-condition advisories never fire).
            manifest.variantConditions = []
            manifest.perturbationPolicy = .init(
                sourceAgent: .init(
                    name: "handAgent", artifactPath: "x", artifactHash: "h",
                    promoted: false),
                concept: "fear", cell: .init(layer: 3, alpha: 0.4),
                alphaDeltas: [0.1], includeMatchedNormControl: false,
                declaredAt: "2026-07-07T00:00:00Z")
            let policyAdvisories = ExperimentStore.freezeAdvisories(for: manifest)
            #expect(policyAdvisories.count == 1)
            #expect(policyAdvisories.first?.contains("handAgent") == true)
            #expect(policyAdvisories.first?.contains("exploratory") == true)

            // …and a sweep-promoted source agent is silent.
            manifest.perturbationPolicy?.sourceAgent.promoted = true
            #expect(ExperimentStore.freezeAdvisories(for: manifest).isEmpty)
        }
    }
}
