import Foundation
import Testing

@testable import ExperimentKit
@testable import SteeringKit

/// A promoted agent carries the vector its study pinned, and a sweep's
/// recommendation does not outlive the recipe that earned it (tenth review,
/// P1 and P2), on the Mac.
///
/// Two halves. The shared cases of
/// `Tests/Fixtures/cross-engine/recipe-since-sweep.json` (server twin:
/// `test_recipe_since_sweep_cross_engine.py`), and this command line over
/// workspaces the Python engine wrote with its own sweeps and vector files
/// (`Server/tests/recipe_sweep_workspace.py`, scripted replies, no model):
/// there each saved agent is loaded and the direction it injects compared
/// with the sweep's own vector.
@Suite(.serialized) struct RecipeSinceSweepCrossEngineTests {

    struct Source: Codable { let sha256TensorHash, sha256SidecarHash, path: String }
    struct Contract: Decodable {
        struct Expect: Decodable {
            let outcome: String
            let differences: [String]?
            let reason: String?
        }
        struct Recipe: Decodable {
            let label: String
            let now: ExperimentManifest
            let inTheSweep: JSONValue?
            let runVector: JSONValue?
            let expect: Expect
        }
        struct Candidate: Decodable {
            let run: String
            let pinnedFrom: JSONValue?
        }
        struct Pinned: Decodable {
            let label: String
            let candidates: [Candidate]
            let named: String?
            let chosen: String?
            let refusal: String?
        }
        struct Moved: Decodable {
            struct Candidate: Decodable {
                let run: String
                let sidecar: [String: JSONValue]
            }
            let label: String
            let now: ExperimentManifest
            let inTheSweep: JSONValue
            let candidates: [Candidate]
            let expect: Expect
            let chosen: String?
            let recipeIdentityHash: String?
        }
        let sweepRun: String
        let recipe: [Recipe]
        let movedRevision: [Moved]
        let pinnedStudy: ExperimentManifest
        let sidecar: [String: JSONValue]
        let pinnedSource: [Pinned]
    }
    struct Built: Decodable { let sweepRun, other: String }

    static let checkout = CodeResources.compiledCheckoutPath

    private func contract() throws -> Contract {
        try JSONDecoder().decode(
            Contract.self,
            from: Data(
                contentsOf: Self.checkout.appending(
                    components: "Tests", "Fixtures", "cross-engine", "recipe-since-sweep.json")))
    }

    private func write(_ value: JSONValue, _ run: String, _ file: String) throws {
        let folder = ExperimentStore.runsDirectory.appending(component: run)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try JSONEncoder().encode(value).write(to: folder.appending(component: file))
    }

    // MARK: - The shared cases

    @Test func theComparisonAnswersAsTheContractSays() throws {
        let contract = try contract()
        #expect(contract.recipe.count >= 45)
        for entry in contract.recipe {
            try ExperimentRootOverrideLock.withTempRoot(prefix: "recipe-since-sweep") { _ in
                if let snapshot = entry.inTheSweep, snapshot != .null {
                    try write(snapshot, contract.sweepRun, "experiment.json")
                }
                if let vector = entry.runVector, vector != .null {
                    try write(vector, contract.sweepRun, "fear.json")
                }
                #expect(
                    RecipeSinceSweep.compare(
                        manifest: entry.now, concept: "fear", sweepRun: contract.sweepRun)
                        == comparison(entry.expect), "\(entry.label)")
            }
        }
    }

    private func comparison(_ expect: Contract.Expect) -> RecipeSinceSweep.Comparison {
        switch expect.outcome {
        case "same": .same
        case "different": .different(expect.differences ?? [])
        default: .cannotTell(expect.reason ?? "")
        }
    }

    /// A model revision that is a name is settled by the commits the vectors
    /// record, and the agent carries the vector the sweep scored.
    @Test func aRevisionThatIsANameIsSettledAsTheContractSays() throws {
        let contract = try contract()
        #expect(contract.movedRevision.count >= 23)
        for entry in contract.movedRevision {
            try ExperimentRootOverrideLock.withTempRoot(prefix: "moved-revision") { root in
                WorkspaceRoot.programmaticOverride = root
                defer { WorkspaceRoot.programmaticOverride = nil }
                try write(entry.inTheSweep, contract.sweepRun, "experiment.json")
                for candidate in entry.candidates {
                    try write(.object(candidate.sidecar), candidate.run, "fear.json")
                    try write(.string("not tensors"), candidate.run, "fear.safetensors")
                }
                let found = RecipeSinceSweep.compare(
                    manifest: entry.now, concept: "fear", sweepRun: contract.sweepRun)
                #expect(found == comparison(entry.expect), "\(entry.label)")
                let match = try? AgentPromotion.matchingVectorArtifact(
                    manifest: entry.now, ref: entry.now.concepts[0], experimentName: "study",
                    sweepRun: contract.sweepRun, since: found)
                #expect(
                    match?.artifact.directory.lastPathComponent == entry.chosen,
                    "\(entry.label)")
                #expect(match?.recipeIdentityHash == entry.recipeIdentityHash, "\(entry.label)")
            }
        }
    }

    @Test func theCopyOfAPinnedArtifactIsTheContracts() throws {
        let contract = try contract()
        #expect(contract.pinnedSource.count >= 10)
        for entry in contract.pinnedSource {
            try ExperimentRootOverrideLock.withTempRoot(prefix: "pinned-source") { root in
                // The vector catalog reads the workspace root, not the store's.
                WorkspaceRoot.programmaticOverride = root
                defer { WorkspaceRoot.programmaticOverride = nil }
                for candidate in entry.candidates {
                    var card = contract.sidecar
                    card["substrate"] = nil
                    if let source = candidate.pinnedFrom, source != .null {
                        card["pinnedFrom"] = source
                    }
                    try write(.object(card), candidate.run, "fear.json")
                    try write(.string("not tensors"), candidate.run, "fear.safetensors")
                }
                let match = Result {
                    try AgentPromotion.matchingVectorArtifact(
                        manifest: contract.pinnedStudy, ref: contract.pinnedStudy.concepts[0],
                        experimentName: "study",
                        pinnedArtifactID: entry.named.map { "runs/\($0)/fear" },
                        sweepRun: contract.sweepRun
                    ).artifact.directory.lastPathComponent
                }
                switch match {
                case .success(let run):
                    #expect(run == entry.chosen, "\(entry.label)")
                case .failure(let error):
                    #expect(entry.chosen == nil, "\(entry.label): \(error)")
                    #expect((error as? ExperimentError)?.reason == entry.refusal, "\(entry.label)")
                }
            }
        }
    }

    // MARK: - This command line over the Python engine's workspaces

    @discardableResult
    func python(_ root: URL, _ kind: String) throws -> Built {
        let server = Self.checkout.appending(component: "Server")
        let local = server.appending(path: ".venv.nosync/bin/python").path
        let interpreter =
            ProcessInfo.processInfo.environment["STEERLAB_TEST_PYTHON"]
            ?? (FileManager.default.isExecutableFile(atPath: local) ? local : "python3")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.currentDirectoryURL = server
        process.arguments = [
            interpreter, "-B", server.appending(path: "tests/recipe_sweep_workspace.py").path,
            root.path, kind,
        ]
        let log = FileManager.default.temporaryDirectory
            .appending(component: "recipe-since-sweep-\(UUID().uuidString).log")
        FileManager.default.createFile(atPath: log.path, contents: nil)
        defer { try? FileManager.default.removeItem(at: log) }
        let handle = try FileHandle(forWritingTo: log)
        process.standardOutput = handle
        process.standardError = handle
        try process.run()
        process.waitUntilExit()
        try handle.close()
        let text = String(decoding: try Data(contentsOf: log), as: UTF8.self)
        guard process.terminationStatus == 0,
            let line = text.split(separator: "\n").last(where: { $0.hasPrefix("ANSWER ") })
        else {
            throw ExperimentError(
                reason: "the Python engine did not answer: \(text.suffix(3000))"
                    + "\nSet TEST_RUNNER_STEERLAB_TEST_PYTHON=<engine python> before xcodebuild.")
        }
        return try JSONDecoder().decode(
            Built.self, from: Data(line.dropFirst("ANSWER ".count).utf8))
    }

    /// Also used by `SweepInputsChangedTests` and `SelectionInputsTests`.
    func withWorkspace(
        _ kind: String, _ body: (URL, Built) async throws -> Void
    ) async throws {
        let base = FileManager.default.temporaryDirectory
            .appending(component: "recipe-since-sweep-\(UUID().uuidString)")
            .resolvingSymlinksInPath()
        defer { try? FileManager.default.removeItem(at: base) }
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        let root = base.appending(component: "workspace")
        let built = try python(root, kind)
        try WorkspaceCompute.declare(.cluster, root: root)
        ExperimentRootOverrideLock.acquire()
        ExperimentStore.rootOverride = root
        WorkspaceRoot.programmaticOverride = root
        defer {
            WorkspaceRoot.programmaticOverride = nil
            ExperimentStore.rootOverride = nil
            ExperimentRootOverrideLock.release()
        }
        try await body(root, built)
    }

    private func mac(_ arguments: [String]) async -> (exit: Int32, text: String) {
        let recorder = ExperimentCLIRecorder()
        let outcome = await ExperimentCLIRunner(sink: recorder.sink)
            .run(namespace: "experiment", arguments)
        return (
            outcome.exitCode,
            recorder.standardOutput + recorder.standardError
                + (outcome.failure.map { $0.reason + ($0.repairAction ?? "") } ?? "")
        )
    }

    private func agents() -> [ModelVariantArtifact] { ModelVariantStore.scan().map(\.artifact) }

    private func unit(_ vector: [Float]) -> [Float] {
        let norm = vector.reduce(0) { $0 + $1 * $1 }.squareRoot()
        return vector.map { ($0 / norm * 1e4).rounded() / 1e4 }
    }

    /// The direction a saved agent injects, as a run computes it.
    private func injected(_ agent: ModelVariantArtifact) throws -> [Float] {
        let cells = try ExperimentTasks.injections(for: agent)
        #expect(cells.count == 1)
        return unit(try #require(cells.first).vector)
    }

    private func sweptDirection(_ run: String) throws -> [Float] {
        let (vectors, _) = try SteeringVectorStore.load(
            from: ExperimentStore.runsDirectory.appending(component: run), name: "fear")
        return unit(vectors.perLayer[2])
    }

    @Test func theAgentInjectsTheDirectionTheSweepMeasured() async throws {
        try await withWorkspace("pinned") { _, built in
            let ordinary = await mac(["promote", "a", "fear"])
            #expect(ordinary.exit == 0, "\(ordinary.text)")
            let agent = try #require(agents().first)
            #expect(try injected(agent) == sweptDirection(built.sweepRun))
            #expect(agent.injections[0].vectorArtifactID == "runs/\(built.sweepRun)/fear")

            // By name: the sweep alone, the right copy, and another study's.
            for (name, artifact) in [("run", nil), ("copy", "runs/\(built.sweepRun)/fear")] {
                let record = try AgentPromotion.promote(
                    experimentName: "a", concept: "fear", agentName: name,
                    pins: .init(sweepRun: built.sweepRun, vectorArtifactID: artifact),
                    log: { _ in })
                #expect(try injected(record.artifact) == sweptDirection(built.sweepRun))
            }
            #expect(throws: ExperimentError.self) {
                try AgentPromotion.promote(
                    experimentName: "a", concept: "fear", agentName: "wrong",
                    pins: .init(sweepRun: built.sweepRun, vectorArtifactID: built.other),
                    log: { _ in })
            }
            #expect(!agents().contains { $0.name == "wrong" })
        }
    }

    /// A copy that records no source passes alone when its tensors are the
    /// pinned source's, and not when they are another's.
    @Test(arguments: [true, false])
    func aCopyWithNoSourceIsCheckedAgainstThePin(_ equal: Bool) async throws {
        try await withWorkspace("pinned") { root, built in
            let files = FileManager.default
            let own = root.appending(path: "runs/\(built.sweepRun)/fear")
            let other = root.appending(path: built.other)
            let sidecar = own.appendingPathExtension("json")
            guard case .object(var card) = try JSONDecoder().decode(
                JSONValue.self, from: Data(contentsOf: sidecar))
            else { return }
            card["pinnedFrom"] = nil
            try JSONEncoder().encode(JSONValue.object(card)).write(to: sidecar)
            if !equal {
                let tensors = own.appendingPathExtension("safetensors")
                try files.removeItem(at: tensors)
                try files.copyItem(at: other.appendingPathExtension("safetensors"), to: tensors)
            }
            try files.removeItem(at: other.deletingLastPathComponent())
            let promoted = await mac(["promote", "a", "fear"])
            #expect((promoted.exit == 0) == equal, "\(promoted.text)")
            #expect(agents().count == (equal ? 1 : 0))
            if !equal {
                #expect(promoted.text.contains("its tensors are not the pinned source's"))
            }
        }
    }

    @Test func theCriterionFreezeAndVerifyRefuseTheOldRecommendation() async throws {
        try await withWorkspace("changed") { root, built in
            let line =
                "the recipe of 'fear' changed after sweep run '\(built.sweepRun)', whose scores "
                + "were earned by a different vector: extractionMethod (now: lat, in the sweep: "
                + "meanDifference)"
            let ordinary = await mac(["promote", "s", "fear"])
            #expect(ordinary.exit != 0 && ordinary.text.contains(line), "\(ordinary.text)")
            #expect(throws: ExperimentError.self) {
                try AgentPromotion.promote(
                    experimentName: "s", concept: "fear",
                    pins: .init(sweepRun: built.sweepRun), log: { _ in })
            }
            #expect(agents().isEmpty)
            let study = try ExperimentStore.load(name: "s")
            #expect(
                RecipeSinceSweep.promotionRepair(study, "fear", layer: 2, alpha: 0.4)
                    == "choose one: (a) sweep again, so the scores are the new vector's: "
                    + "steerlab-cli experiment sweep s; or (b) promote the cell by hand, with "
                    + "your reason, and the agent carries none of the old scores: steerlab-cli "
                    + "experiment promote s fear --cell 2:0.4 --reason "
                    + "\"<why this strength, given the recipe changed>\"")

            // The by-hand command, as printed.
            let byHand = await mac([
                "promote", "s", "fear", "--cell", "2:0.4", "--reason",
                RecipeSinceSweep.reasonPlaceholder,
            ])
            #expect(byHand.exit == 0, "\(byHand.text)")
            let agent = try #require(agents().first)
            let promotion = try #require(agent.promotion)
            #expect(promotion.metrics == nil && promotion.control == nil)
            #expect(promotion.recipeChangedSinceSweep == line)
            #expect(promotion.sweepRun == built.sweepRun)
            #expect(try injected(agent) == [0, 1])

            // Verify says freeze refuses it; freeze does, and force records it.
            let verified = await mac(["verify", "s"])
            #expect(verified.exit == 0, "\(verified.text)")
            #expect(verified.text.contains("Freeze refuses it (gate 'selectionEvidence')"))
            let gate = try #require(RecipeSinceSweep.freezeOutcome(study, name: "s"))
            #expect(gate.gate == .selectionEvidence)
            #expect(
                gate.refusal
                    == "cannot freeze 's': condition 'fear-recommended' is a sweep's "
                    + "recommendation for 'fear' (L2 α0.4), and it was earned by a different "
                    + "recipe: " + line)
            let refused = await mac(["freeze", "s"])
            #expect(refused.exit != 0, "\(refused.text)")
            #expect(refused.text.contains("it was earned by a different recipe"))
            #expect(try ExperimentStore.load(name: "s").status == .draft)

            // Declaring the strength, with the printed command, settles it.
            let printed = try #require(
                gate.repairAction.firstMatch(
                    of: #/steerlab-cli experiment (declare-condition .*? --alpha-units norm)/#))
            let declared = await mac(printed.1.split(separator: " ").map(String.init))
            #expect(declared.exit == 0, "\(declared.text)")
            #expect(
                RecipeSinceSweep.freezeOutcome(try ExperimentStore.load(name: "s"), name: "s")
                    == nil)
        }
    }

    @Test func aForcedFreezeRecordsTheGate() async throws {
        try await withWorkspace("changed") { _, _ in
            let frozen = try ExperimentStore.freeze(name: "s", force: true)
            #expect(frozen.forcedGatesSkipped?.contains("selectionEvidence") == true)
            // A frozen study is never decided again.
            #expect(RecipeSinceSweep.draftFindings(for: frozen).isEmpty)
        }
    }

    @Test func aFreshSweepRestoresTheCriterion() async throws {
        try await withWorkspace("changed") { root, _ in
            let again = try python(root, "again")
            let promoted = await mac(["promote", "s", "fear"])
            #expect(promoted.exit == 0, "\(promoted.text)")
            let agent = try #require(agents().first)
            #expect(agent.promotion?.sweepRun == again.sweepRun)
            #expect(agent.promotion?.metrics != nil)
            #expect(agent.promotion?.recipeChangedSinceSweep == nil)
            #expect(try injected(agent) == sweptDirection(again.sweepRun))
        }
    }

    /// Guards: a setting outside the recipe is no change, and a sweep release
    /// 0.9.26 wrote is read as this engine's.
    @Test(arguments: ["swept", "released"])
    func anUnchangedRecipePromotesAsBefore(_ kind: String) async throws {
        try await withWorkspace(kind) { _, built in
            let edited = await mac(["set-sampling", "s", "--max-tokens", "99"])
            #expect(edited.exit == 0, "\(edited.text)")
            let study = try ExperimentStore.load(name: "s")
            #expect(RecipeSinceSweep.draftFindings(for: study).isEmpty)
            let promoted = await mac(["promote", "s", "fear"])
            #expect(promoted.exit == 0, "\(promoted.text)")
            let promotion = try #require(agents().first?.promotion)
            #expect(promotion.promotedBy == "criterion" && promotion.metrics != nil)
            #expect(promotion.sweepRun == built.sweepRun)
            #expect(!promoted.text.contains("is not known"))
        }
    }

    @Test func aSweepThatIsNotHereIsANote() async throws {
        try await withWorkspace("swept") { root, built in
            try FileManager.default.moveItem(
                at: root.appending(path: "runs/\(built.sweepRun)"),
                to: root.appending(path: "elsewhere"))
            let study = try ExperimentStore.load(name: "s")
            #expect(RecipeSinceSweep.freezeOutcome(study, name: "s") == nil)
            let note =
                "condition 'fear-recommended' is a sweep's recommendation, and whether the "
                + "recipe of 'fear' is still the one the sweep measured is not known: "
                + "sweep run '\(built.sweepRun)' has no readable experiment.json in this "
                + "workspace's runs/ folder. Nor is it known whether the study still holds the "
                + "capability battery that sweep was scored on. Freeze does not refuse it for "
                + "this. To check, "
                + "bring the sweep's results into runs/ and verify again"
            #expect(ExperimentStore.freezeAdvisories(for: study).contains(note))
            let verified = await mac(["verify", "s"])
            #expect(verified.exit == 0 && verified.text.contains(note), "\(verified.text)")
        }
    }

    // MARK: - Follow-ups: the pinned commit, the mark, and what is printed

    /// Swept at `main` or a short commit, then pinned to the commit it was,
    /// as the app's Set Revision does: the same recipe, for promotion and
    /// freeze alike. Another commit is another recipe.
    @Test(arguments: ["branch", "short"])
    func pinningTheCommitTheSweepRanOnChangesNothing(_ kind: String) async throws {
        try await withWorkspace(kind) { _, built in
            try ExperimentStore.setModelRevision(
                String(repeating: "a", count: 40), experimentName: "s")
            let study = try ExperimentStore.load(name: "s")
            #expect(RecipeSinceSweep.freezeOutcome(study, name: "s") == nil)
            #expect(RecipeSinceSweep.verifyAdvisories(study).isEmpty)
            let promoted = await mac(["promote", "s", "fear"])
            #expect(promoted.exit == 0, "\(promoted.text)")
            let agent = try #require(agents().first)
            #expect(agent.promotion?.promotedBy == "criterion" && agent.promotion?.metrics != nil)
            #expect(agent.promotion?.recipeChangedSinceSweep == nil)
            #expect(try injected(agent) == sweptDirection(built.sweepRun))

            try ExperimentStore.setModelRevision(
                String(repeating: "b", count: 40), experimentName: "s")
            let refusal = try #require(
                RecipeSinceSweep.freezeOutcome(ExperimentStore.load(name: "s"), name: "s"))
            #expect(refusal.refusal.hasSuffix(
                "revision (now: bbbbbbbbbbbb…, in the sweep: aaaaaaaaaaaa…)"))
        }
    }

    /// The server engine's mark on a recommendation whose baseline was
    /// generated again reaches the agent, its notes, and the log; an unmarked
    /// one gains no key. The mark is copied whole, whatever it holds.
    @Test(arguments: ["regenerated", "unrecorded", "swept"])
    func theRegeneratedBaselineMarkReachesTheAgent(_ kind: String) async throws {
        let marked = kind != "swept"
        try await withWorkspace(kind) { root, built in
            var notes: [String] = []
            var lines: [String] = []
            let record = try AgentPromotion.promote(
                experimentName: "s", concept: "fear",
                note: { notes.append($0) }, log: { lines.append($0) })
            #expect(record.artifact.promotion?.promotedBy == "criterion")
            func fields(_ url: URL, _ key: String) throws -> [String: JSONValue] {
                guard case .object(let all) = try JSONDecoder().decode(
                    JSONValue.self, from: Data(contentsOf: url)),
                    case .object(let found)? = all[key]
                else { return [:] }
                return found
            }
            let saved = try fields(record.url, "promotion")
            let block = try fields(
                root.appending(path: "runs/\(built.sweepRun)/recommendations.json"), "fear")
            for key in ["baselineRegeneratedAtResume", "baselineRegeneratedAtResumeNote"] {
                #expect((saved[key] != nil) == marked)
                #expect(saved[key] == block[key])
            }
            guard marked else {
                #expect(notes.isEmpty)
                return
            }
            guard case .string(let said)? = block["baselineRegeneratedAtResumeNote"] else {
                Issue.record("the sweep's block carries no note")
                return
            }
            #expect(notes == [said] && lines.contains { $0.contains(said) })
        }
    }

    /// Straight after the attach there is no vector of the new recipe: the
    /// printed choice says to extract first. The Mac cannot extract without a
    /// model, so the Python engine does; the promotion is run as printed.
    @Test(arguments: [false, true])
    func theWayToPromoteByHandExtractsFirst(_ held: Bool) async throws {
        try await withWorkspace(held ? "held" : "reattached") { root, _ in
            let first = "extract the new vector, which is not in this workspace yet "
                + "(steerlab-cli experiment extract s), then "
            let study = try ExperimentStore.load(name: "s")
            var printed = ""
            if held {
                let notes = RecipeSinceSweep.verifyAdvisories(study)
                #expect(notes.count == 1 && notes[0].0 == .sweepRecommendationHeld)
                #expect(notes[0].1.components(separatedBy: "choose one: ").count == 2)
                #expect(notes[0].1.contains("before the answer rules"))
                #expect(notes[0].1.contains("it was earned by a different recipe"))
                printed = try #require(
                    RecipeSinceSweep.freezeOutcome(study, name: "s")).repairAction
                #expect(notes[0].1.contains(first))
            } else {
                do {
                    _ = try AgentPromotion.promote(
                        experimentName: "s", concept: "fear", log: { _ in })
                } catch let error as ExperimentError {
                    printed = try #require(error.lifecycleRefusal?.repairAction)
                }
            }
            #expect(printed.contains(first), "\(printed)")
            _ = try python(root, "extract")
            #expect(
                !RecipeSinceSweep.needsExtraction(study, "fear", sweepRun: nil))
            let command = try #require(
                printed.firstMatch(
                    of: #/steerlab-cli experiment (promote s fear --cell \S+) --reason "(.*?)"/#))
            let promoted = await mac(
                command.1.split(separator: " ").map(String.init)
                    + ["--reason", String(command.2)])
            #expect(promoted.exit == 0, "\(promoted.text)")
            let agent = try #require(agents().first)
            #expect(try injected(agent) == [0, 1])
            #expect(agent.promotion?.metrics == nil && agent.promotion?.control == nil)
            #expect(agent.promotion?.recipeChangedSinceSweep != nil)
        }
    }

    // MARK: - A model revision that is a branch, through the real loader

    /// `main` at the sweep and `main` at the later extraction, which read
    /// other weights: refused by the criterion and by freeze, and by hand the
    /// new vector carries none of the old scores.
    @Test func aBranchThatMovedIsAnotherRecipe() async throws {
        try await withWorkspace("moved") { _, built in
            let said = "revision (now: main at b2b2b2b2b2b2…, in the sweep: main at a1a1a1a1a1a1…)"
            let ordinary = await mac(["promote", "s", "fear"])
            #expect(ordinary.exit != 0 && ordinary.text.contains(said), "\(ordinary.text)")
            #expect(agents().isEmpty)
            let study = try ExperimentStore.load(name: "s")
            let gate = try #require(RecipeSinceSweep.freezeOutcome(study, name: "s"))
            #expect(gate.gate == .selectionEvidence && gate.refusal.contains(said))

            let byHand = await mac([
                "promote", "s", "fear", "--cell", "2:0.4", "--reason", "a first look",
            ])
            #expect(byHand.exit == 0, "\(byHand.text)")
            let agent = try #require(agents().first)
            #expect(agent.promotion?.metrics == nil && agent.promotion?.control == nil)
            #expect(agent.promotion?.recipeChangedSinceSweep?.contains(said) == true)
            #expect(agent.injections[0].vectorArtifactID == built.other)
            #expect(try injected(agent) != sweptDirection(built.sweepRun))
        }
    }

    /// The first way out of a moved branch, run as printed, by each of the
    /// refusals that print it: the scores and the scored vector are kept.
    @Test(arguments: ["promotion", "a promotion naming a copy", "freeze"])
    func thePrintedPinKeepsTheSweepsScores(_ askedOf: String) async throws {
        try await withWorkspace("moved") { _, built in
            let commit = String(repeating: "a1", count: 20)
            let study = try ExperimentStore.load(name: "s")
            var repair = ""
            if askedOf == "freeze" {
                repair = try #require(
                    RecipeSinceSweep.freezeOutcome(study, name: "s")).repairAction
            } else {
                let named = askedOf == "promotion" ? nil : built.other
                let error = try #require(throws: ExperimentError.self) {
                    try AgentPromotion.promote(
                        experimentName: "s", concept: "fear",
                        pins: .init(sweepRun: built.sweepRun, vectorArtifactID: named),
                        log: { _ in })
                }
                repair = try #require(error.lifecycleRefusal?.repairAction)
            }
            #expect(
                repair.contains(
                    "choose one: (a) pin the study to the commit the sweep ran on, which keeps "
                        + "the sweep's scores: steerlab-cli experiment pin-revision s \(commit)"),
                "\(repair)")
            let printed = try #require(
                repair.firstMatch(of: #/steerlab-cli experiment (pin-revision s [0-9a-f]+)/#))
            let pinned = await mac(printed.1.split(separator: " ").map(String.init))
            #expect(pinned.exit == 0, "\(pinned.text)")
            #expect(try ExperimentStore.load(name: "s").modelRevision == commit)
            if askedOf != "freeze" {
                #expect(
                    repair.firstMatch(
                        of: #/then promote without naming [a-z ]+: steerlab-cli experiment promote s fear;/#
                    ) != nil, "\(repair)")
            }
            let promoted = await mac(["promote", "s", "fear"])
            #expect(promoted.exit == 0, "\(promoted.text)")
            let agent = try #require(agents().first)
            #expect(agent.promotion?.promotedBy == "criterion" && agent.promotion?.metrics != nil)
            #expect(agent.promotion?.recipeChangedSinceSweep == nil)
            #expect(agent.injections[0].vectorArtifactID == "runs/\(built.sweepRun)/fear")
            #expect(try injected(agent) == sweptDirection(built.sweepRun))
            #expect(
                RecipeSinceSweep.freezeOutcome(try ExperimentStore.load(name: "s"), name: "s")
                    == nil)
        }
    }

    private func editCard(
        _ root: URL, _ run: String, _ changes: [String: JSONValue?]
    ) throws {
        let url = root.appending(path: "runs/\(run)/fear.json")
        guard case .object(var card) = try JSONDecoder().decode(
            JSONValue.self, from: Data(contentsOf: url))
        else { return }
        for (key, value) in changes { card[key] = value }
        try JSONEncoder().encode(JSONValue.object(card)).write(to: url)
    }

    /// Two commits in one load, and a second change: no pin settles those.
    @Test func noPinIsOfferedWhereItWouldNotSettleIt() async throws {
        try await withWorkspace("moved") { root, built in
            func repair() throws -> String {
                try #require(
                    RecipeSinceSweep.freezeOutcome(ExperimentStore.load(name: "s"), name: "s")
                ).repairAction
            }
            #expect(try repair().contains("pin-revision"))
            try editCard(
                root, built.sweepRun,
                ["resolvedTokenizerRevision": .string(String(repeating: "b2", count: 20))])
            // A pin comes before another sweep, and is not said to keep the scores.
            #expect(try !repair().contains("keeps the sweep's scores"))
            #expect(try repair().contains("then sweep again"))
        }
    }

    /// The branch moved while the sweep's model was loaded, and the engine
    /// pinned the model's commit: study and sweep name one whole commit, and
    /// the sweep read its tokenizer at another (review of 4ea86c11, R4).
    @Test func aLoadSplitBetweenTwoCommitsIsNotTheCommitItWasPinnedTo() async throws {
        try await withWorkspace("split") { root, built in
            let (a, b) = (String(repeating: "a1", count: 20), String(repeating: "b2", count: 20))
            #expect(try ExperimentStore.load(name: "s").modelRevision == b)
            let said =
                "the scores of sweep run '\(built.sweepRun)' for 'fear' were not earned on one "
                + "revision of the model: the sweep read the model at commit \(b.prefix(12))… "
                + "and the tokenizer at commit \(a.prefix(12))…, which is not one snapshot"
            let again =
                "sweep again, so the model and the tokenizer are read from the one commit the "
                + "study pins: steerlab-cli experiment sweep s"
            let error = try #require(throws: ExperimentError.self) {
                try AgentPromotion.promote(experimentName: "s", concept: "fear", log: { _ in })
            }
            #expect(agents().isEmpty)
            #expect(error.lifecycleRefusal?.gate == .promotionEvidence)
            #expect(
                error.reason
                    == "promote: \(said). A run reads both from the commit its study pins, so an "
                    + "agent promoted by the criterion would carry scores that were not earned "
                    + "on the model it runs on")
            #expect(
                error.lifecycleRefusal?.repairAction.hasPrefix("choose one: (a) \(again); or (b) ")
                    == true)
            let named = try #require(throws: ExperimentError.self) {
                try AgentPromotion.promote(
                    experimentName: "s", concept: "fear",
                    pins: .init(sweepRun: built.sweepRun, vectorArtifactID: built.other),
                    log: { _ in })
            }
            #expect(named.lifecycleRefusal?.repairAction == again)

            let gate = try #require(
                RecipeSinceSweep.freezeOutcome(ExperimentStore.load(name: "s"), name: "s"))
            #expect(
                gate.refusal
                    == "cannot freeze 's': condition 'fear-recommended' is a sweep's "
                    + "recommendation for 'fear' (L2 α0.4), and \(said)")
            #expect(gate.repairAction.contains("(a) \(again); or (b) "))

            let byHand = await mac([
                "promote", "s", "fear", "--cell", "2:0.4", "--reason",
                RecipeSinceSweep.reasonPlaceholder,
            ])
            #expect(byHand.exit == 0, "\(byHand.text)")
            let agent = try #require(agents().first)
            #expect(agent.promotion?.metrics == nil && agent.promotion?.control == nil)
            #expect(agent.promotion?.recipeChangedSinceSweep == said)

            // A draft that names the branch is pinned first, as printed.
            try ExperimentStore.setModelRevision("main", experimentName: "s")
            let choice = try #require(
                RecipeSinceSweep.freezeOutcome(ExperimentStore.load(name: "s"), name: "s")
            ).repairAction
            let pin = try #require(
                choice.firstMatch(
                    of: #/pin the study to one commit \(steerlab-cli experiment (pin-revision s [0-9a-f]+)\), then sweep again/#
                ), "\(choice)")
            #expect((await mac(pin.1.split(separator: " ").map(String.init))).exit == 0)
            #expect(try ExperimentStore.load(name: "s").modelRevision == b)

            // The control: the same vector with no split recorded.
            try editCard(root, built.sweepRun, ["resolvedTokenizerRevision": nil])
            let study = try ExperimentStore.load(name: "s")
            #expect(RecipeSinceSweep.freezeOutcome(study, name: "s") == nil)
            #expect(RecipeSinceSweep.verifyAdvisories(study).isEmpty)
            var notes: [String] = []
            let record = try AgentPromotion.promote(
                experimentName: "s", concept: "fear", agentName: "whole",
                note: { notes.append($0) }, log: { _ in })
            #expect(notes.isEmpty)
            #expect(record.artifact.promotion?.metrics != nil)
            #expect(try injected(record.artifact) == sweptDirection(built.sweepRun))
        }
    }

    /// The sweep's own vector is not usable here, so another copy is taken:
    /// its numbers decide.
    @Test(arguments: ["substrate", "identity", "stamp"])
    func aCopyThatIsNotTheSweepsIsHeldToItsNumbers(_ why: String) async throws {
        try await withWorkspace("still") { root, built in
            let changes: [String: JSONValue?] =
                switch why {
                case "substrate": ["substrate": .string("another-engine")]
                case "identity": ["recipeIdentityHash": nil, "readingPosition": nil]
                default: ["recipeIdentityHash": .string(String(repeating: "0", count: 64))]
                }
            try editCard(root, built.sweepRun, changes)
            var notes: [String] = []
            let record = try AgentPromotion.promote(
                experimentName: "s", concept: "fear", note: { notes.append($0) }, log: { _ in })
            #expect(notes.isEmpty)
            #expect(
                record.artifact.injections[0].vectorArtifactID == built.other)
            #expect(record.artifact.promotion?.metrics != nil)
            #expect(try injected(record.artifact) == sweptDirection(built.sweepRun))

            let folder = root.appending(path: built.other).deletingLastPathComponent()
            let (vectors, sidecar) = try SteeringVectorStore.load(from: folder, name: "fear")
            try SteeringVectorStore.save(
                vectors: ConceptVectors(perLayer: vectors.perLayer.map { $0.map { -$0 } }),
                sidecar: sidecar, to: folder, name: "fear")
            let error = try #require(throws: ExperimentError.self) {
                try AgentPromotion.promote(
                    experimentName: "s", concept: "fear", agentName: "again", log: { _ in })
            }
            #expect(error.reason.contains("a different vector: vector tensors (now: "))
            let mine = try AgentPromotion.promote(
                experimentName: "s", concept: "fear", agentName: "mine", cell: (2, 0.4),
                overrideReason: "a first look", log: { _ in })
            #expect(mine.artifact.promotion?.metrics == nil)
            #expect(
                mine.artifact.promotion?.recipeChangedSinceSweep?.contains("vector tensors")
                    == true)

            // Neither equal nor different: said.
            try Data("not tensors".utf8).write(to: folder.appending(component: "fear.safetensors"))
            _ = try AgentPromotion.promote(
                experimentName: "s", concept: "fear", agentName: "unread",
                note: { notes.append($0) }, log: { _ in })
            #expect(
                notes == [
                    "the vector this agent carries, '\(built.other)', cannot be read, "
                        + "so it could not be checked against the one sweep run "
                        + "'\(built.sweepRun)' scored"
                ])
        }
    }

    /// A sweep from before commits were recorded, whose own vector is not
    /// usable here either (review of 4ea86c11, R3): a copy with other numbers
    /// is refused, by hand it carries none of the old scores, and one with the
    /// same numbers keeps the note that the commit is not known.
    @Test(arguments: ["moved", "still"], ["substrate", "identity"])
    func aKnownDifferenceOutranksAnUnknownCommit(_ kind: String, _ why: String) async throws {
        try await withWorkspace(kind) { root, built in
            var changes: [String: JSONValue?] =
                why == "substrate" ? ["substrate": .string("another-engine")]
                : ["recipeIdentityHash": nil, "readingPosition": nil]
            changes.updateValue(nil, forKey: "resolvedRevision")
            try editCard(root, built.sweepRun, changes)
            let folder = root.appending(path: built.other).deletingLastPathComponent()
            let unknown =
                "whether the recipe of 'fear' is still the one the sweep measured is not known: "
                + "the study and sweep run '\(built.sweepRun)' both name model revision 'main', "
                + "and a branch name, a tag, or a shortened commit cannot show which commit "
                + "either vector was built on"
            var notes: [String] = []
            guard kind == "moved" else {
                let record = try AgentPromotion.promote(
                    experimentName: "s", concept: "fear", note: { notes.append($0) },
                    log: { _ in })
                #expect(notes == [unknown])
                #expect(record.artifact.injections[0].vectorArtifactID == built.other)
                #expect(record.artifact.promotion?.promotedBy == "criterion")
                #expect(record.artifact.promotion?.metrics != nil)
                #expect(record.artifact.promotion?.recipeChangedSinceSweep == nil)
                #expect(try injected(record.artifact) == sweptDirection(built.sweepRun))
                return
            }
            let error = try #require(throws: ExperimentError.self) {
                try AgentPromotion.promote(experimentName: "s", concept: "fear", log: { _ in })
            }
            #expect(agents().isEmpty)
            #expect(error.lifecycleRefusal?.gate == .promotionEvidence)
            #expect(
                error.reason.contains(
                    "the recipe of 'fear' changed after sweep run '\(built.sweepRun)', whose "
                        + "scores were earned by a different vector: vector tensors (now: "))
            #expect(
                error.lifecycleRefusal?.repairAction
                    == RecipeSinceSweep.promotionRepair(
                        try ExperimentStore.load(name: "s"), "fear", layer: 2, alpha: 0.4))

            // Naming that copy: promoting without the name would take it too.
            let named = try #require(throws: ExperimentError.self) {
                try AgentPromotion.promote(
                    experimentName: "s", concept: "fear",
                    pins: .init(sweepRun: built.sweepRun, vectorArtifactID: built.other),
                    log: { _ in })
            }
            #expect(
                named.lifecycleRefusal?.repairAction
                    == "sweep again, so the scores are the new vector's: "
                    + "steerlab-cli experiment sweep s")

            // By hand, as the first refusal prints it.
            let byHand = await mac([
                "promote", "s", "fear", "--cell", "2:0.4", "--reason",
                RecipeSinceSweep.reasonPlaceholder,
            ])
            #expect(byHand.exit == 0, "\(byHand.text)")
            let agent = try #require(agents().first)
            #expect(agent.promotion?.promotedBy == "manualOverride")
            #expect(agent.promotion?.metrics == nil && agent.promotion?.control == nil)
            #expect(
                agent.promotion?.recipeChangedSinceSweep?.contains("vector tensors (now: ")
                    == true)
            let (carried, _) = try SteeringVectorStore.load(from: folder, name: "fear")
            #expect(try injected(agent) == unit(carried.perLayer[2]))
            #expect(try injected(agent) != sweptDirection(built.sweepRun))

            // Neither equal nor different: both notes.
            try Data("not tensors".utf8).write(to: folder.appending(component: "fear.safetensors"))
            _ = try AgentPromotion.promote(
                experimentName: "s", concept: "fear", agentName: "unread",
                note: { notes.append($0) }, log: { _ in })
            #expect(
                notes == [
                    unknown,
                    "the vector this agent carries, '\(built.other)', cannot be read, "
                        + "so it could not be checked against the one sweep run "
                        + "'\(built.sweepRun)' scored",
                ])
        }
    }

    /// The sweep's own vector is usable and records no commit: carried, with
    /// the one note, whatever was extracted since.
    @Test func theSweepsOwnVectorWithAnUnknownCommitIsCarried() async throws {
        try await withWorkspace("moved") { root, built in
            try editCard(root, built.sweepRun, ["resolvedRevision": nil])
            var notes: [String] = []
            let record = try AgentPromotion.promote(
                experimentName: "s", concept: "fear", note: { notes.append($0) }, log: { _ in })
            #expect(notes.count == 1 && notes[0].contains("is not known: "))
            #expect(
                record.artifact.injections[0].vectorArtifactID == "runs/\(built.sweepRun)/fear")
            #expect(try injected(record.artifact) == sweptDirection(built.sweepRun))
            #expect(record.artifact.promotion?.metrics != nil)
        }
    }

    /// What verify and freeze advise where they cannot tell: another sweep
    /// where the vector is here and records no commit, and the results where
    /// they are not here.
    @Test func theAdviceWhereItCannotBeToldWorks() async throws {
        try await withWorkspace("still") { root, built in
            func advice() throws -> String {
                let study = try ExperimentStore.load(name: "s")
                let notes = ExperimentStore.freezeAdvisories(for: study)
                    .filter { $0.contains("is not known") }
                #expect(notes.count == 1)
                #expect(RecipeSinceSweep.verifyAdvisories(study).map(\.1) == notes)
                return try #require(
                    notes.first?.components(
                        separatedBy: ". Freeze does not refuse it for this. ").last)
            }
            try editCard(root, built.sweepRun, ["resolvedRevision": nil])
            #expect(
                try advice()
                    == "The sweep's vector was written before loaded commits were recorded. To "
                    + "settle it, sweep again: steerlab-cli experiment sweep s")
            for missing in ["fear.json", "experiment.json"] {
                let url = root.appending(path: "runs/\(built.sweepRun)/\(missing)")
                let aside = root.appending(path: "aside")
                try FileManager.default.moveItem(at: url, to: aside)
                #expect(
                    try advice()
                        == "To check, bring the sweep's results into runs/ and verify again")
                try FileManager.default.moveItem(at: aside, to: url)
            }
        }
    }

    /// Pinned afterwards to the commit the sweep ran on, though a newer
    /// vector of the moved branch exists; and a branch that did not move.
    @Test(arguments: ["moved", "still"])
    func theAgentCarriesTheVectorTheSweepScored(_ kind: String) async throws {
        try await withWorkspace(kind) { _, built in
            if kind == "moved" {
                try ExperimentStore.setModelRevision(
                    String(repeating: "a1", count: 20), experimentName: "s")
            }
            let study = try ExperimentStore.load(name: "s")
            #expect(RecipeSinceSweep.freezeOutcome(study, name: "s") == nil)
            let promoted = await mac(["promote", "s", "fear"])
            #expect(promoted.exit == 0, "\(promoted.text)")
            #expect(!promoted.text.contains("is not known"))
            let agent = try #require(agents().first)
            #expect(agent.injections[0].vectorArtifactID == "runs/\(built.sweepRun)/fear")
            #expect(try injected(agent) == sweptDirection(built.sweepRun))
            #expect(agent.promotion?.promotedBy == "criterion" && agent.promotion?.metrics != nil)
        }
    }

    /// A copy the promotion names passes by its numbers, not its labels, and
    /// the way out that is printed runs.
    @Test(arguments: [true, false])
    func aNamedCopyIsComparedByItsNumbers(_ equal: Bool) async throws {
        try await withWorkspace("still") { root, built in
            if !equal {
                let folder = root.appending(path: built.other).deletingLastPathComponent()
                let (vectors, sidecar) = try SteeringVectorStore.load(from: folder, name: "fear")
                let turned = ConceptVectors(perLayer: vectors.perLayer.map { $0.map { -$0 } })
                try SteeringVectorStore.save(
                    vectors: turned, sidecar: sidecar, to: folder, name: "fear")
            }
            let pins = AgentPromotion.Pins(
                sweepRun: built.sweepRun, vectorArtifactID: built.other)
            guard !equal else {
                let record = try AgentPromotion.promote(
                    experimentName: "s", concept: "fear", pins: pins, log: { _ in })
                #expect(record.artifact.injections[0].vectorArtifactID == built.other)
                #expect(try injected(record.artifact) == sweptDirection(built.sweepRun))
                #expect(record.artifact.promotion?.metrics != nil)
                return
            }
            let error = try #require(throws: ExperimentError.self) {
                try AgentPromotion.promote(
                    experimentName: "s", concept: "fear", pins: pins, log: { _ in })
            }
            #expect(error.reason.contains("vector tensors (now: "))
            #expect(agents().isEmpty)
            let repair = try #require(error.lifecycleRefusal?.repairAction)
            #expect(
                repair
                    == "promote without naming a copy, and the agent takes the vector the sweep "
                    + "scored: steerlab-cli experiment promote s fear; or sweep again, so the "
                    + "scores are the new vector's: steerlab-cli experiment sweep s")
            let printed = await mac(["promote", "s", "fear"])
            #expect(printed.exit == 0, "\(printed.text)")
            #expect(try injected(#require(agents().first)) == sweptDirection(built.sweepRun))
        }
    }

    @Test func aRunThatKeptNoVectorIsSaid() async throws {
        try await withWorkspace("swept") { root, built in
            let copy = try python(root, "extract")
            for suffix in ["json", "safetensors"] {
                try FileManager.default.removeItem(
                    at: root.appending(path: "runs/\(built.sweepRun)/fear.\(suffix)"))
            }
            let promoted = await mac(["promote", "s", "fear"])
            #expect(promoted.exit == 0, "\(promoted.text)")
            #expect(
                promoted.text.contains(
                    "sweep run '\(built.sweepRun)' holds no vector of 'fear' that can be read, so "
                        + "the vector it scored could not be checked against the one this agent carries, "
                        + "'runs/\(copy.sweepRun)/fear'"), "\(promoted.text)")
        }
    }

    /// The commit a load read is the name of its snapshot folder, and nothing
    /// else is; and a sidecar read and written again here keeps the record.
    @Test func theCommitALoadReadIsRecordedAndKept() throws {
        let commit = String(repeating: "a1", count: 20)
        let hub = URL(filePath: "/hub/models--org--m")
        func named(_ path: String) -> String? {
            SteeredContainerLoader.snapshotCommit(hub.appending(path: path))
        }
        #expect(named("snapshots/\(commit)") == commit)
        #expect(named("snapshots/main") == nil)
        #expect(named(commit) == nil)

        var card = try contract().sidecar
        let old = try JSONDecoder().decode(
            SteeringVectorSidecar.self, from: JSONEncoder().encode(card))
        #expect(old.resolvedRevision == nil && old.resolvedTokenizerRevision == nil)
        let other = String(repeating: "b2", count: 20)
        card["resolvedRevision"] = .string(commit)
        card["resolvedTokenizerRevision"] = .string(other)
        let read = try JSONDecoder().decode(
            SteeringVectorSidecar.self, from: JSONEncoder().encode(card))
        let again = try JSONDecoder().decode(
            [String: JSONValue].self, from: JSONEncoder().encode(read))
        #expect(again["resolvedRevision"] == .string(commit))
        #expect(again["resolvedTokenizerRevision"] == .string(other))
        #expect(
            RecipeIdentity.candidate(sidecar: read).components
                == RecipeIdentity.candidate(sidecar: old).components)
    }

    /// A study that reasons asks two questions of a sweep folder that is not
    /// here, and says so once.
    @Test func aMissingFolderIsSaidOnce() async throws {
        try await withWorkspace("swept") { root, built in
            try FileManager.default.moveItem(
                at: root.appending(path: "runs/\(built.sweepRun)"),
                to: root.appending(path: "elsewhere"))
            var study = try ExperimentStore.load(name: "s")
            study.modelID = "Qwen/Qwen3-8B"
            study.reasoningEffort = "medium"
            study.reasoningMaxTokens = 16
            try ExperimentStore.save(study)
            let notes = RecipeSinceSweep.verifyAdvisories(study)
            #expect(notes.count == 1 && notes.first?.0 == .sweepScoringUnchecked)
            let verified = await mac(["verify", "s"])
            #expect(
                verified.text.components(separatedBy: built.sweepRun).count == 2,
                "\(verified.text)")
            #expect(
                ExperimentStore.freezeAdvisories(for: study)
                    .filter { $0.contains(built.sweepRun) }.count == 1)
        }
    }
}
