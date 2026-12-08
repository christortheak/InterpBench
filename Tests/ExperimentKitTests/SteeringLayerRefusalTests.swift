import Foundation
import Testing

@testable import ExperimentKit
@testable import SteeringKit

/// A steering injection at a layer its vector does not have refuses at run
/// time.
///
/// `verify` and `freeze` already refused such an agent on both clients. The
/// run itself did not: `ExperimentTasks.injections(for:)` (and its server
/// twin, `model_variant.variant_injections`) moved the layer to the vector's
/// last one and ran, so the run completed and reported as steered at a layer
/// nobody declared (algorithmic review, 2026-12-07). Both engines now refuse
/// with one sentence and the repair. Server twin:
/// `Server/tests/test_steering_layer_refusal.py`, which holds the same
/// literal sentence.
@Suite struct SteeringLayerRefusalTests {

    /// A saved 12-layer vector; the layers in `zero` carry no direction.
    private func writeVector(zero: Set<Int> = []) throws -> (dir: URL, id: String) {
        let vectors = ConceptVectors(
            perLayer: (0..<12).map { zero.contains($0) ? [0, 0, 0] : [Float($0 + 1), 1, 0] })
        let sidecar = SteeringVectorSidecar(
            modelID: "test/model", concept: "fear",
            stimulusSetHash: "abc123", vectors: vectors)
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "steering-layers-\(UUID().uuidString)")
        try SteeringVectorStore.save(
            vectors: vectors, sidecar: sidecar, to: dir, name: "fear")
        return (dir, dir.appending(component: "fear").path)
    }

    private func agent(
        _ id: String, layer: Int, bandWidth: Int = 1,
        mode: InterventionPlan.Mode? = nil
    ) -> ModelVariantArtifact {
        ModelVariantArtifact(
            name: "fear-steer", baseModelID: "test/model",
            injections: [
                .init(
                    concept: "fear", vectorArtifactID: id, layer: layer, alpha: 2,
                    mode: mode)
            ],
            bandWidth: bandWidth, alphaInNormUnits: false,
            promptMode: "chatAssistant", qwenThinkingEnabled: false,
            temperature: 0, systemPrompt: "")
    }

    /// Never moved to the last layer (12 and 40 used to run at 11) or to
    /// the first (-1 used to run at 0).
    @Test func aSteeringLayerTheVectorDoesNotHaveRefuses() throws {
        let (dir, id) = try writeVector()
        defer { try? FileManager.default.removeItem(at: dir) }
        for layer in [12, 40, -1] {
            let sentence =
                "variant 'fear-steer': its injection of 'fear' is at layer \(layer), "
                + "which its vector does not have (layers 0 to 11); set the "
                + "injection's layer to one the vector has; in a frozen study, save "
                + "the corrected agent as a new agent, duplicate the study, attach "
                + "the new agent to the copy, then validate and freeze it"
            #expect {
                try ExperimentTasks.injections(for: agent(id, layer: layer))
            } throws: { error in
                (error as? ExperimentError)?.reason == sentence
            }
        }
    }

    /// A band wide enough to reach real layers from an absent centre still
    /// refuses: the centre is what the agent declares.
    @Test func theRefusalDoesNotDependOnTheBand() throws {
        let (dir, id) = try writeVector()
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: ExperimentError.self) {
            try ExperimentTasks.injections(for: agent(id, layer: 12, bandWidth: 5))
        }
    }

    /// The band is still cut at the vector's ends; only the centre refuses.
    @Test func aLayerTheVectorHasRunsWhereItIsDeclared() throws {
        let (dir, id) = try writeVector()
        defer { try? FileManager.default.removeItem(at: dir) }
        for (layer, band, covered) in [
            (0, 1, [0]), (11, 1, [11]), (5, 3, [4, 5, 6]),
            (0, 3, [0, 1]), (11, 3, [10, 11]),
        ] {
            let cells = try ExperimentTasks.injections(
                for: agent(id, layer: layer, bandWidth: band))
            #expect(cells.map(\.layer) == covered)
        }
    }

    /// Not a refusal: a trained vector is zero outside its own layer, and a
    /// band that crosses such a row steers only where there is a direction.
    @Test func aZeroRowInsideTheVectorIsStillSkipped() throws {
        let (dir, id) = try writeVector(zero: [4, 6])
        defer { try? FileManager.default.removeItem(at: dir) }
        let cells = try ExperimentTasks.injections(
            for: agent(id, layer: 5, bandWidth: 3))
        #expect(cells.map(\.layer) == [5])
    }

    /// An ablation acts on its listed layers, or every layer; its `layer`
    /// is not where it acts, so this rule leaves it alone.
    @Test func anAblationIsNotJudgedByItsLayer() throws {
        let (dir, id) = try writeVector()
        defer { try? FileManager.default.removeItem(at: dir) }
        let ablating = agent(id, layer: 40, mode: .ablate)
        #expect(ablating.injections[0].steeringLayerProblem(layerCount: 12) == nil)
        let cells = try ExperimentTasks.injections(for: ablating)
        #expect(cells.map(\.layer).sorted() == Array(0..<12))
    }

    @Test func theRuleNamesTheEdges() {
        func steering(_ layer: Int) -> ModelVariantArtifact.InjectionRef {
            .init(concept: "fear", vectorArtifactID: "x", layer: layer, alpha: 1)
        }
        #expect(steering(0).steeringLayerProblem(layerCount: 12) == nil)
        #expect(steering(11).steeringLayerProblem(layerCount: 12) == nil)
        #expect(
            steering(12).steeringLayerProblem(layerCount: 12)
                == "its injection of 'fear' is at layer 12, which its vector does "
                + "not have (layers 0 to 11)")
    }

    // MARK: - A condition's own slot (no agent)
    //
    // Measured before the refusal, on a 12-layer vector: this engine left an
    // out-of-range layer where it was declared, so 12 with band 3 steered 11
    // alone and 12 with band 1 formed an invalid range and ended the
    // process, while the server moved the layer to the nearest end (10 and
    // 11). Server twin: the condition tests in
    // `Server/tests/test_steering_layer_refusal.py`.

    private func slotCells(
        layer: Int, band: Int = 1, mode: InterventionPlan.Mode? = nil,
        normUnits: Bool = false
    ) throws -> [ExperimentTasks.CellInjection] {
        let extraction = ExperimentTasks.ConceptExtraction(
            result: ExtractionResult(
                vectors: ConceptVectors(perLayer: (0..<12).map { [Float($0 + 1), 1, 0] }),
                residualNormPerLayer: Array(repeating: 10, count: 12),
                residualNormSource: "neutral-corpus",
                options: ExtractionOptions(method: .meanDifference)),
            stimuli: nil)
        let condition = ExperimentManifest.Condition(
            name: "steered",
            slots: [.init(concept: "fear", layer: layer, alpha: 0.1, mode: mode)],
            bandWidth: band, alphaInNormUnits: normUnits)
        return try ExperimentTasks.injections(for: condition, extractions: ["fear": extraction])
    }

    /// Whatever the band: (12, 3), (12, 5), (13, 5) and (-1, 3) used to run
    /// on both engines, at different layers on each, and the rest ended the
    /// process here.
    @Test func aConditionSlotTheVectorDoesNotHaveRefuses() {
        for (layer, band) in [
            (12, 1), (12, 3), (12, 5), (13, 5), (40, 1), (-1, 1), (-1, 3), (-5, 5),
        ] {
            let sentence =
                "condition 'steered': its slot for 'fear' is at layer \(layer), which "
                + "its vector does not have (layers 0 to 11); set the slot's layer to "
                + "one the vector has; in a frozen study, duplicate the study, correct "
                + "the condition in the copy, then validate and freeze it"
            for normUnits in [false, true] {
                #expect {
                    try slotCells(layer: layer, band: band, normUnits: normUnits)
                } throws: { error in
                    (error as? ExperimentError)?.reason == sentence
                }
            }
        }
    }

    @Test func aConditionSlotTheVectorHasRunsWhereItIsDeclared() throws {
        for (layer, band, covered) in [
            (0, 1, [0]), (11, 1, [11]), (5, 3, [4, 5, 6]), (5, 5, [3, 4, 5, 6, 7]),
            (0, 3, [0, 1]), (11, 3, [10, 11]), (11, 5, [9, 10, 11]),
        ] {
            #expect(try slotCells(layer: layer, band: band).map(\.layer) == covered)
        }
    }

    /// It covers every layer, whatever its layer says.
    @Test func anAblatingConditionSlotIsNotJudgedByItsLayer() throws {
        let cells = try slotCells(layer: 40, mode: .ablate)
        #expect(cells.map(\.layer) == Array(0..<12))
        #expect(cells.allSatisfy { $0.mode == .ablate })
        let slot = ExperimentManifest.Condition.Slot(
            concept: "fear", layer: 40, alpha: 1, mode: .ablate)
        #expect(slot.steeringLayerProblem(layerCount: 12) == nil)
    }

    @Test func theSlotRuleNamesTheEdges() {
        func slot(_ layer: Int) -> ExperimentManifest.Condition.Slot {
            .init(concept: "fear", layer: layer, alpha: 1)
        }
        #expect(slot(0).steeringLayerProblem(layerCount: 12) == nil)
        #expect(slot(11).steeringLayerProblem(layerCount: 12) == nil)
        #expect(
            slot(12).steeringLayerProblem(layerCount: 12)
                == "its slot for 'fear' is at layer 12, which its vector does not "
                + "have (layers 0 to 11)")
        #expect(slot(-1).steeringLayerProblem(layerCount: 12) != nil)
    }
}
