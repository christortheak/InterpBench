import Foundation
import Testing

@testable import ExperimentKit

/// A condition's steering slot at a layer its vector will not have is met
/// before the run: where the slot is written, at `verify` on a draft, at
/// submission and run start by a depth read from files, and once more
/// against the vectors themselves before anything is measured. The server
/// twin of these tests is `Server/tests/test_condition_slot_layers.py`,
/// which holds the same sentences.
@Suite(.serialized) struct ConditionSlotLayersTests {

    static let model = "test/model"
    static let revision = String(repeating: "a", count: 40)

    static let outside =
        "condition 'steered': its slot for 'fear' is at layer 4, which its "
        + "vector does not have (layers 0 to 3)"

    /// The vector catalog reads the workspace through `WorkspaceRoot`, and
    /// the store through its own override, so both point at the temp root.
    func withTempRoot<T>(_ body: (URL) throws -> T) rethrows -> T {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "slot-layers") { root in
            WorkspaceRoot.programmaticOverride = root
            defer { WorkspaceRoot.programmaticOverride = nil }
            return try body(root)
        }
    }

    /// A vector sidecar and tensor pair of `layers` layers: the only thing in
    /// a workspace that states how deep a model is. Returns its reference.
    @discardableResult
    func vector(
        _ root: URL, _ layers: Int, run: String = "20261208-000000-a",
        name: String = "fear", model: String = ConditionSlotLayersTests.model,
        revision: String = ConditionSlotLayersTests.revision, method: String? = nil
    ) throws -> String {
        let directory = root.appending(components: "runs", run)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        var sidecar: [String: Any] = [
            "modelID": model, "revision": revision, "layerCount": layers,
            "hiddenSize": 2, "concept": name,
            "stimulusSetHash": String(repeating: "0", count: 64),
            "normsPerLayer": Array(repeating: 1.0, count: layers),
            "extractionDate": "2026-12-08T00:00:00Z",
        ]
        if let method { sidecar["extractionMethod"] = method }
        try JSONSerialization.data(withJSONObject: sidecar, options: [.sortedKeys])
            .write(to: directory.appending(component: "\(name).json"))
        try Data([0]).write(to: directory.appending(component: "\(name).safetensors"))
        return "runs/\(run)/\(name)"
    }

    /// A draft with `fear` attached and one condition, `steered`.
    @discardableResult
    func study(
        _ slots: [ExperimentManifest.Condition.Slot] = [],
        concept: ExperimentManifest.ConceptRef? = nil,
        _ adjust: (inout ExperimentManifest) -> Void = { _ in }
    ) throws -> ExperimentManifest {
        var manifest = try ExperimentStore.create(
            name: "study", description: "", modelID: Self.model)
        manifest.modelRevision = Self.revision
        manifest.concepts = [
            concept ?? .init(name: "fear", stimulusSetHash: "abc", options: .init())
        ]
        if !slots.isEmpty {
            manifest.conditions = [.init(name: "steered", slots: slots)]
        }
        adjust(&manifest)
        try ExperimentStore.save(manifest)
        return manifest
    }

    func slot(_ layer: Int, concept: String = "fear", ablate: Bool = false)
        -> ExperimentManifest.Condition.Slot
    {
        .init(concept: concept, layer: layer, alpha: 0.2, mode: ablate ? .ablate : nil)
    }

    func sentences(_ manifest: ExperimentManifest, _ root: URL) -> [String] {
        ConditionSlotLayers.problems(manifest, workspaceRoot: root)
    }

    // MARK: where the depth comes from

    @Test func theWorkspacesVectorsForTheModelSayHowDeepItIs() throws {
        try withTempRoot { root in
            try vector(root, 4)
            let manifest = try study([slot(4)])
            #expect(sentences(manifest, root) == [Self.outside])
            #expect(
                ConditionSlotLayers.findings(manifest, workspaceRoot: root).map(\.source)
                    == ["the vectors this workspace holds for test/model"])
        }
    }

    @Test(arguments: [0, 3]) func aSlotInsideTheModelIsNotNamed(layer: Int) throws {
        try withTempRoot { root in
            try vector(root, 4)
            #expect(sentences(try study([slot(layer)]), root).isEmpty)
        }
    }

    /// The run derives the slot's vector again, so its depth is the model's,
    /// whichever concept's vector states it.
    @Test func anyConceptsVectorForTheModelIsAWitness() throws {
        try withTempRoot { root in
            try vector(root, 4, name: "calm")
            #expect(sentences(try study([slot(4)]), root) == [Self.outside])
        }
    }

    @Test func noVectorsForTheModelDecideNothing() throws {
        try withTempRoot { root in
            try vector(root, 4, model: "another/model")
            #expect(sentences(try study([slot(40)]), root).isEmpty)
        }
    }

    @Test func vectorsThatDisagreeDecideNothing() throws {
        try withTempRoot { root in
            try vector(root, 4)
            try vector(root, 6, run: "20261208-000001-b", name: "calm")
            #expect(sentences(try study([slot(5)]), root).isEmpty)
        }
    }

    @Test func aVectorOfAnotherRevisionDecidesNothing() throws {
        try withTempRoot { root in
            try vector(root, 4, revision: String(repeating: "b", count: 40))
            #expect(sentences(try study([slot(40)]), root).isEmpty)
        }
    }

    /// A reader-derived vector stops at its reader's layer: its layer count
    /// is not the model's depth, and a concept derived that way has fewer
    /// layers than the model, so neither is read here.
    @Test func aPartialVectorIsNotAWitnessAndAPartialConceptIsNotJudged() throws {
        try withTempRoot { root in
            try vector(root, 4, method: "repeReaderLAT")
            var manifest = try study([slot(40)])
            #expect(sentences(manifest, root).isEmpty)
            try vector(root, 6, run: "20261208-000001-b", name: "calm")
            #expect(sentences(manifest, root).count == 1)
            manifest.concepts[0].options.method = .repeReaderLAT
            #expect(sentences(manifest, root).isEmpty)
        }
    }

    /// Exact: the bytes that are pinned are the bytes that steer, however
    /// deep the workspace's other vectors say the model is.
    @Test func aPinnedConceptHasItsOwnFilesLayers() throws {
        try withTempRoot { root in
            let reference = try vector(root, 4)
            try vector(root, 6, run: "20261208-000001-b", name: "calm")
            var pinned = ExperimentManifest.ConceptRef(
                name: "fear", stimulusSetHash: "abc", options: .init(),
                vectorArtifact: .init(
                    path: reference, sha256TensorHash: "t", sha256SidecarHash: "s",
                    sourceMethod: "caa", sourceConcept: "fear",
                    residualNormSource: "neutral"))
            pinned.options.method = .pinnedArtifact
            var manifest = try study([slot(4)], concept: pinned)
            let found = ConditionSlotLayers.findings(manifest, workspaceRoot: root)
            #expect(found.map(\.sentence) == [Self.outside])
            #expect(found.map(\.source) == ["the vector file its concept is pinned to"])
            manifest.concepts[0].vectorArtifact?.path = "runs/missing/fear"
            #expect(sentences(manifest, root).isEmpty)
        }
    }

    @Test func anAblatingSlotIsNotJudgedByItsLayer() throws {
        try withTempRoot { root in
            try vector(root, 4)
            #expect(sentences(try study([slot(40, ablate: true)]), root).isEmpty)
        }
    }

    @Test func aSlotForAConceptThatIsNotAttachedIsLeftToItsOwnViolation() throws {
        try withTempRoot { root in
            try vector(root, 4)
            #expect(sentences(try study([slot(40, concept: "anger")]), root).isEmpty)
        }
    }

    @Test func conditionsTheStudyTypeKeepsInertAreNotJudged() throws {
        try withTempRoot { root in
            try vector(root, 4)
            let manifest = try study([slot(40)]) { $0.studyType = "agentComparison" }
            #expect(sentences(manifest, root).isEmpty)
        }
    }

    /// A study with agent arms runs its baseline and its agents. The
    /// conditions it carries are not run, so their slots are not refused.
    @Test func conditionsCarriedBesideAgentArmsDoNotRunAndAreNotJudged() throws {
        try withTempRoot { root in
            try vector(root, 4)
            var manifest = try study([slot(40)])
            #expect(sentences(manifest, root).count == 1)
            // An agent its own sweep will promote: the concept machinery
            // stays operative, and the declared conditions are still not run.
            manifest.variantConditions = [
                .init(
                    name: "agent", artifactPath: "", artifactHash: "",
                    artifact: .init(
                        name: "", baseModelID: "", promptMode: "",
                        qwenThinkingEnabled: false, temperature: 0, systemPrompt: ""),
                    fromPromotion: .init(concept: "fear"))
            ]
            #expect(ExperimentStore.conceptMachineryOperative(manifest))
            #expect(sentences(manifest, root).isEmpty)
        }
    }

    /// An empty revision is no revision, as on the server: every vector for
    /// the model is a witness.
    @Test func anEmptyRevisionIsNoRevision() throws {
        try withTempRoot { root in
            try vector(root, 4)
            let manifest = try study([slot(4)]) { $0.modelRevision = "" }
            #expect(sentences(manifest, root) == [Self.outside])
        }
    }

    // MARK: verify, freeze, submission, run start

    @Test func verifyNamesItOnADraft() throws {
        try withTempRoot { root in
            try vector(root, 4)
            #expect(ExperimentStore.verify(try study([slot(4)])).contains(Self.outside))
        }
    }

    @Test func aRunOrSubmissionIsRefusedWithTheRepair() throws {
        try withTempRoot { root in
            try vector(root, 4)
            let manifest = try study([slot(4)])
            let refusal = try #require(
                ConditionSlotLayers.refusal(manifest, workspaceRoot: root))
            #expect(refusal.reason == Self.outside)
            #expect(refusal.lifecycleRefusal?.gate == .studyDeclaration)
            #expect(
                refusal.lifecycleRefusal?.repairAction
                    == "declare the condition again with a layer its vector has (the same "
                    + "name replaces it): steerlab-cli experiment declare-condition study "
                    + "<condition> --slots <concept>:<layer>:<alpha> --alpha-units "
                    + "norm|raw (the layers are read from the vectors this workspace "
                    + "holds for test/model)")
            // Submission, as every client site asks it: a step that runs the
            // study is refused, and one that does not is not.
            let submitted = try #require(
                SubstrateRouting.agentArmSubmissionRefusal(
                    manifest: manifest, verb: "run", workspaceRoot: root))
            #expect(submitted.reason == Self.outside)
            #expect(
                SubstrateRouting.agentArmSubmissionRefusal(
                    manifest: manifest, verb: "analyze", workspaceRoot: root) == nil)
        }
    }

    /// Frozen before the rule: verify stays open, so its runs stay readable,
    /// and says what a run will meet.
    @Test func aFrozenStudyStillVerifiesAndIsToldItWillBeRefused() throws {
        try withTempRoot { root in
            try vector(root, 4)
            var manifest = try study([slot(4)]) { $0.status = .frozen }
            #expect(!ExperimentStore.verify(manifest).contains(Self.outside))
            let note = try #require(
                ConditionSlotLayers.frozenAdvisory(manifest, workspaceRoot: root))
            #expect(
                note.hasPrefix(
                    "this study will be refused when its run is submitted or started, "
                        + "because " + Self.outside + ". To run it: duplicate the study, "
                        + "declare the condition again in the copy with a layer its vector "
                        + "has, then validate and freeze the copy: "))
            #expect(note.contains("steerlab-cli experiment duplicate study study-v2"))
            #expect(
                note.contains("steerlab-cli experiment declare-condition study-v2 <condition>"))
            let refusal = try #require(
                ConditionSlotLayers.refusal(manifest, workspaceRoot: root))
            #expect(
                refusal.lifecycleRefusal?.repairAction.hasPrefix(
                    "duplicate the study, declare the ") == true)
            manifest.status = .draft
            #expect(ConditionSlotLayers.frozenAdvisory(manifest, workspaceRoot: root) == nil)
        }
    }

    // MARK: where the slot is written

    func steered(_ layer: Int, name: String = "steered") -> ExperimentManifest.Condition {
        .init(name: name, slots: [slot(layer)], alphaInNormUnits: true)
    }

    @Test func declaringSuchASlotIsRefusedAndWritesNothing() throws {
        try withTempRoot { root in
            try vector(root, 4)
            try study()
            let before = try ExperimentStore.load(name: "study")
            do {
                try ExperimentStore.upsertCondition(
                    steered(4, name: "other"), experimentName: "study")
                Issue.record("a slot outside its vector was written")
            } catch let error as ExperimentError {
                #expect(
                    error.reason
                        == Self.outside.replacingOccurrences(of: "'steered'", with: "'other'"))
                #expect(error.lifecycleRefusal?.gate == .studyDeclaration)
                #expect(
                    error.lifecycleRefusal?.repairAction.contains(
                        "declare the condition again with a layer its vector has") == true)
            }
            #expect(try ExperimentStore.load(name: "study") == before)
        }
    }

    @Test func declaringASlotTheModelHasWritesIt() throws {
        try withTempRoot { root in
            try vector(root, 4)
            try study()
            let written = try ExperimentStore.upsertCondition(
                steered(3), experimentName: "study")
            #expect(written.conditions.last?.slots.map(\.layer) == [3])
        }
    }

    /// Nothing here says how deep the model is, so nothing is refused here:
    /// the run checks the slot against the vector itself.
    @Test func declaringWithNoKnownDepthWritesIt() throws {
        try withTempRoot { _ in
            try study()
            let written = try ExperimentStore.upsertCondition(
                steered(4), experimentName: "study")
            #expect(written.conditions.last?.name == "steered")
        }
    }

    // MARK: through the command line and the run itself

    func withTempRoot<T>(_ body: (URL) async throws -> T) async rethrows -> T {
        ExperimentRootOverrideLock.acquire()
        let temp = FileManager.default.temporaryDirectory
            .appending(component: "slot-layers-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        WorkspaceRoot.programmaticOverride = temp
        ExperimentStore.rootOverride = temp
        defer {
            ExperimentStore.rootOverride = nil
            WorkspaceRoot.programmaticOverride = nil
            try? FileManager.default.removeItem(at: temp)
            ExperimentRootOverrideLock.release()
        }
        return try await body(temp)
    }

    @discardableResult
    func invoke(_ args: [String]) async -> ExperimentCLIOutcome {
        await ExperimentCLIRunner(sink: .discarding).run(namespace: "experiment", args)
    }

    /// A draft named `demo` with a real concept attached, so verify has
    /// nothing else to say, and a four-layer vector for its model.
    func attachedDraft(_ root: URL) async throws {
        try ExperimentStore.create(name: "demo", description: "", modelID: Self.model)
        let concepts = root.appending(components: "prompts", "concepts")
        try FileManager.default.createDirectory(at: concepts, withIntermediateDirectories: true)
        try FileManager.default.copyItem(
            at: CodeResources.compiledCheckoutPath.appending(
                components: "prompts", "concepts", "french"),
            to: concepts.appending(component: "french"))
        #expect(await invoke(["attach", "demo", "french"]).exitCode == 0)
        try vector(root, 4, name: "french")
    }

    static let demoOutside =
        "condition 'steered': its slot for 'french' is at layer 4, which its "
        + "vector does not have (layers 0 to 3)"

    /// As a release before the rule froze it: a sound freeze hash, a slot
    /// nothing had checked.
    func freezeWithTheSlot(_ layer: Int) throws -> ExperimentManifest {
        var manifest = try ExperimentStore.load(name: "demo")
        manifest.conditions = [
            .init(
                name: "steered", slots: [.init(concept: "french", layer: layer, alpha: 0.2)],
                alphaInNormUnits: true)
        ]
        manifest.status = .frozen
        manifest.freezeHash = ExperimentStore.manifestHash(manifest)
        try ExperimentStore.save(manifest)
        return manifest
    }

    @Test func theCommandLinesDeclareConditionRefusesItAndWritesNothing() async throws {
        try await withTempRoot { root in
            try await attachedDraft(root)
            let refused = await invoke([
                "declare-condition", "demo", "steered", "--slots", "french:4:0.2",
                "--alpha-units", "norm",
            ])
            #expect(refused.envelope.exitCode == 65)
            #expect(refused.envelope.state == .refused)
            #expect(refused.envelope.error?.gate == LifecycleGate.studyDeclaration.rawValue)
            #expect(refused.envelope.error?.reason == Self.demoOutside)
            #expect(
                refused.envelope.error?.repairAction
                    == "declare the condition again with a layer its vector has (the same "
                    + "name replaces it): steerlab-cli experiment declare-condition demo "
                    + "<condition> --slots <concept>:<layer>:<alpha> --alpha-units "
                    + "norm|raw (the layers are read from the vectors this workspace "
                    + "holds for test/model)")
            #expect(try ExperimentStore.load(name: "demo").conditions.isEmpty)
            let written = await invoke([
                "declare-condition", "demo", "steered", "--slots", "french:3:0.2",
                "--alpha-units", "norm",
            ])
            #expect(written.exitCode == 0)
        }
    }

    @Test func verifyTellsAFrozenStudyOnTheCommandLine() async throws {
        try await withTempRoot { root in
            try await attachedDraft(root)
            _ = try freezeWithTheSlot(4)
            let verified = await invoke(["verify", "demo"])
            #expect(verified.envelope.exitCode == 0)
            let notes = (verified.envelope.advisories ?? []).filter {
                $0.code == CLIAdvisory.refusedWhenRun.rawValue
            }
            #expect(notes.count == 1)
            #expect(
                notes.first?.detail.hasPrefix(
                    "this study will be refused when its run is submitted or started, "
                        + "because " + Self.demoOutside + ". To run it: ") == true)
        }
    }

    /// Through the run itself: refused before anything is read or loaded,
    /// so no run directory exists.
    @Test func theRunItselfRefusesBeforeAnythingIsLoaded() async throws {
        try await withTempRoot { root in
            try await attachedDraft(root)
            _ = try freezeWithTheSlot(4)
            await #expect {
                try await ExperimentTasks.run(experimentName: "demo")
            } throws: { error in
                let refusal = (error as? ExperimentError)?.lifecycleRefusal
                return refusal?.gate == .studyDeclaration && refusal?.reason == Self.demoOutside
            }
            let runs = root.appending(component: "runs")
            let written = (try? FileManager.default.contentsOfDirectory(atPath: runs.path)) ?? []
            #expect(!written.contains { $0.contains("exp-demo-run") }, "\(written)")
        }
    }

    // MARK: run start, against the vectors themselves

    @Test func theVectorsThemselvesAreAskedBeforeAnythingIsMeasured() throws {
        let conditions: [ExperimentManifest.Condition] = [
            .init(name: "baseline", slots: []), steered(4),
        ]
        do {
            try ConditionSlotLayers.refuseAgainstVectors(conditions) { _ in 4 }
            Issue.record("a slot outside its vector was not refused")
        } catch let error as ExperimentError {
            #expect(
                error.reason
                    == Self.outside + "; set the slot's layer to one the vector has; in a "
                    + "frozen study, duplicate the study, correct the condition in the "
                    + "copy, then validate and freeze it")
        }
        try ConditionSlotLayers.refuseAgainstVectors(conditions) { _ in 5 }
        // A concept with no vector is the run's own refusal, not this one.
        try ConditionSlotLayers.refuseAgainstVectors(conditions) { _ in nil }
        // An ablating slot covers every layer.
        try ConditionSlotLayers.refuseAgainstVectors(
            [.init(name: "ablated", slots: [slot(40, ablate: true)])]
        ) { _ in 4 }
    }
}
