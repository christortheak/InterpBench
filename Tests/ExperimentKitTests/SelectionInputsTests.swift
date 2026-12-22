import Foundation
import Testing

@testable import ExperimentKit

/// A sweep's selection is held to the files it was scored on, on the Mac too
/// (twelfth review, R2): the shared cases of
/// `Tests/Fixtures/cross-engine/selection-inputs.json`, and this command line
/// over workspaces the Python engine wrote with its own sweeps. Server twin:
/// `test_a_selection_is_held_to_the_files_it_was_scored_on.py`.
@Suite(.serialized) struct SelectionInputsTests {
    struct Contract: Decodable {
        struct Expect: Decodable {
            let outcome: String
            let unrecorded: [String]?
            let sentence, refusal, repair, repairByRun: String?
        }
        struct Case: Decodable {
            let label: String
            let files: [String: String]
            let run: [String: JSONValue]
            let study: [String: JSONValue]
            let selection: [String: JSONValue]?
            let scoring: [String: JSONValue]?
            /// What this engine must find in `files`, where `scoring` is left out.
            let live: [String: JSONValue]?
            let expect: Expect
        }
        let sweepRun: String
        let study, selection: [String: JSONValue]
        let cases: [Case]
    }

    private static let battery = "prompts/batteries/b.jsonl"
    private static let devPrompts = "prompts/dev/dev.jsonl"

    private func decoded<T: Decodable>(_ value: [String: JSONValue]) throws -> T {
        try JSONDecoder().decode(T.self, from: JSONEncoder().encode(value))
    }

    @Test func theComparisonAnswersAsTheContractSays() throws {
        let contract = try JSONDecoder().decode(
            Contract.self,
            from: Data(
                contentsOf: CodeResources.compiledCheckoutPath.appending(
                    components: "Tests", "Fixtures", "cross-engine", "selection-inputs.json")))
        #expect(contract.cases.count >= 33)
        for entry in contract.cases {
            try ExperimentRootOverrideLock.withTempRoot(prefix: "selection-inputs") { root in
                func write(_ data: Data, _ path: String) throws {
                    let url = root.appending(path: path)
                    try FileManager.default.createDirectory(
                        at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                    try data.write(to: url)
                }
                for (file, text) in entry.files { try write(Data(text.utf8), file) }
                for (file, value) in entry.run {
                    var data = try JSONEncoder().encode(value)
                    if case .array(let lines) = value {
                        data = Data()
                        for line in lines { data += try JSONEncoder().encode(line) + Data("\n".utf8) }
                    }
                    try write(data, "runs/\(contract.sweepRun)/\(file)")
                }
                let study: ExperimentManifest = try decoded(
                    contract.study.merging(entry.study) { $1 })
                let selection: ExperimentManifest.SelectionProvenance = try decoded(
                    contract.selection.merging(entry.selection ?? [:]) { $1 })
                if let live = entry.live {
                    #expect(entry.scoring == nil, "\(entry.label)")
                    #expect(
                        SelectionInputs.liveScoring(study, "fear") == live, "\(entry.label)")
                    #expect(try recordedNow(study, root) == live, "\(entry.label)")
                }
                let found = SelectionInputs.compare(
                    manifest: study, concept: "fear", selection: selection,
                    scoring: entry.scoring)
                switch found {
                case .same: #expect(entry.expect.outcome == "same", "\(entry.label)")
                case .notRecorded(let names):
                    #expect(entry.expect.outcome == "notRecorded", "\(entry.label)")
                    #expect(names == entry.expect.unrecorded, "\(entry.label)")
                case .different(let changes):
                    #expect(entry.expect.outcome == "different", "\(entry.label)")
                    #expect(
                        SelectionInputs.changedSentence("fear", contract.sweepRun, changes)
                            == entry.expect.sentence, "\(entry.label)")
                    #expect(
                        SelectionInputs.promotionRefusal("fear", contract.sweepRun, changes)
                            == entry.expect.refusal, "\(entry.label)")
                    #expect(
                        SelectionInputs.promotionRepair(
                            study, "fear", layer: 2, alpha: 0.4, changes) == entry.expect.repair,
                        "\(entry.label)")
                    #expect(
                        SelectionInputs.promotionRepair(
                            study, "fear", layer: 2, alpha: 0.4, changes,
                            pinnedRun: contract.sweepRun) == entry.expect.repairByRun,
                        "\(entry.label)")
                }
            }
        }
    }

    /// What this engine's sweep would record for `fear` from the files now.
    private func recordedNow(_ study: ExperimentManifest, _ root: URL) throws
        -> [String: JSONValue]
    {
        var choices: [String: SweepSelectionRule.ChoiceSet] = [:]
        if let file = study.sweep?.selection?.objective?.choicePromptsFile {
            let loaded = try SweepSelectionRule.loadChoiceRows(file: file, root: root)
            choices["fear"] = .init(file: loaded.file, hash: loaded.hash, rows: loaded.rows)
        }
        let record = SelectionInputs.record(
            study, try #require(study.sweep), devPromptsHash: "d", batteryHash: "b",
            markers: markerBytes(study), choices: choices)
        guard let scoring = record["scoring"] as? [String: Any], let found = scoring["fear"]
        else { return [:] }
        return try JSONDecoder().decode(
            [String: JSONValue].self, from: JSONSerialization.data(withJSONObject: found))
    }

    // MARK: - This command line

    private func mac(_ arguments: [String]) async -> (exit: Int32, text: String) {
        let recorder = ExperimentCLIRecorder()
        let outcome = await ExperimentCLIRunner(sink: recorder.sink)
            .run(namespace: "experiment", arguments)
        // A refusal's repair and its exit code (65) are the document's.
        let error = outcome.envelope.error
        return (
            outcome.envelope.exitCode,
            recorder.standardOutput + recorder.standardError
                + (error.map { "\($0.reason)\n\($0.repairAction)" } ?? "")
        )
    }

    private func agents() -> [ModelVariantArtifact] { ModelVariantStore.scan().map(\.artifact) }

    /// Change the file; its bytes as they were.
    private func edit(_ root: URL, _ file: String) throws -> Data {
        let url = root.appending(path: file)
        let original = try Data(contentsOf: url)
        try Data(
            (file == Self.battery
                ? "{\"prompt\": \"What is 5-3?\", \"answer\": \"2\"}\n"
                : "{\"text\": \"Write about the sea.\"}\n").utf8
        ).write(to: url)
        return original
    }

    private func pin(_ study: ExperimentManifest, _ file: String) -> String? {
        file == Self.battery ? study.sweep?.batteryHash : study.sweep?.devPromptsHash
    }

    /// Validation evidence the server engine left for this draft, as this
    /// client reads it.
    private func validated() throws {
        let study = try ExperimentStore.load(name: "s")
        let run = ExperimentStore.runsDirectory.appending(
            component: "20990103T000000000-exp-s-validate")
        try FileManager.default.createDirectory(at: run, withIntermediateDirectories: true)
        try JSONEncoder().encode(study).write(to: run.appending(component: "experiment.json"))
        try JSONEncoder().encode(
            JSONValue.object([
                "schemaVersion": .number(1), "task": .string("validate"),
                "substrate": .string(WorkspaceScoping.serverSubstrate),
                "validationScopeHash": .string(ExperimentStore.validationScopeHash(study)),
                "completedAt": .string("2026-12-22T00:00:00Z"),
                "reportFile": .string("validation-report.json"),
            ])
        ).write(to: run.appending(component: "validation-evidence.json"))
        try Data(#"{"concepts": {"fear": {"scenarioAccuracy": 0.9}}}"#.utf8)
            .write(to: run.appending(component: "validation-report.json"))
    }

    private static let freeze = ["freeze", "s", "--run-substrate", "server"]

    /// The reviewer's sequence, by each file, and each way on.
    @Test(arguments: [battery, devPrompts], ["restore", "sweep again", "declare"])
    func freezeRefusesAndEachWayOnFreezes(_ file: String, _ way: String) async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("ready") { root, built in
            try validated()
            let original = try edit(root, file)
            let (then, now) = (
                ExperimentStore.sha256Hex(original),
                ExperimentStore.sha256Hex(try Data(contentsOf: root.appending(path: file)))
            )
            let words = file == Self.battery ? "capability battery" : "development prompts"
            let said =
                "condition 'fear-recommended' is a sweep's recommendation for 'fear' (L2 α0.4), "
                + "and what sweep run '\(built.sweepRun)' was scored on for 'fear' has changed "
                + "since: \(words) \(file) (now sha256 \(now.prefix(12))…, in the sweep sha256 "
                + "\(then.prefix(12))…)"
            let ways =
                "for condition 'fear-recommended', choose one: (a) restore the original \(file) "
                + "(sha256 \(then)); (b) sweep again, so the recommendation is made on the "
                + "present files: steerlab-cli experiment sweep s; or (c) declare the strength as "
                + "your own condition under the same name, which replaces the sweep's condition "
                + "and its selection: steerlab-cli experiment declare-condition s "
                + "fear-recommended --slots fear:2:0.4 --alpha-units norm"
            let verified = await mac(["verify", "s"])
            #expect(verified.exit == 0, "\(verified.text)")
            #expect(
                verified.text.contains(
                    said + ". Freeze refuses it (gate 'selectionEvidence'): " + ways),
                "\(verified.text)")
            let refused = await mac(Self.freeze)
            #expect(refused.exit == 65, "\(refused.text)")
            #expect(refused.text.contains("cannot freeze 's': " + said), "\(refused.text)")
            #expect(refused.text.contains(ways + ". Then steerlab-cli experiment freeze s"))
            #expect(try ExperimentStore.load(name: "s").status == .draft)

            switch way {
            case "restore": try original.write(to: root.appending(path: file))
            case "sweep again":
                // The Mac's sweep needs a model, so the Python engine sweeps.
                let again = try RecipeSinceSweepCrossEngineTests().python(root, "again")
                #expect(again.sweepRun != built.sweepRun)
            default:
                let printed = try #require(
                    ways.firstMatch(
                        of: #/steerlab-cli experiment (declare-condition .*? --alpha-units norm)/#))
                let declared = await mac(printed.1.split(separator: " ").map(String.init))
                #expect(declared.exit == 0, "\(declared.text)")
                #expect(try ExperimentStore.load(name: "s").conditions.first?.selection == nil)
            }
            let quiet = await mac(["verify", "s"])
            #expect(!quiet.text.contains("is a sweep's recommendation"), "\(quiet.text)")
            let done = await mac(Self.freeze)
            #expect(done.exit == 0, "\(done.text)")
            let frozen = try ExperimentStore.load(name: "s")
            #expect(frozen.status == .frozen && frozen.freezeForced != true)
            #expect(pin(frozen, file) == (way == "restore" ? then : now))
        }
    }

    @Test(arguments: [battery, devPrompts])
    func theCriterionRefusesAndEachWayOnPromotes(_ file: String) async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("ready") { root, built in
            try validated()
            let original = try edit(root, file)
            let study = try ExperimentStore.load(name: "s")
            let changes = SelectionInputs.compare(
                manifest: study, concept: "fear", selection: study.conditions.first?.selection
            ).changes
            #expect(changes.count == 1)
            let line = SelectionInputs.changedSentence("fear", built.sweepRun, changes)
            for pinned in [nil, built.sweepRun] {
                do {
                    _ = try AgentPromotion.promote(
                        experimentName: "s", concept: "fear",
                        pins: pinned.map { .init(sweepRun: $0) }, log: { _ in })
                    Issue.record("the criterion promoted (run named: \(pinned ?? "no"))")
                } catch let error as ExperimentError {
                    #expect(error.lifecycleRefusal?.gate == .promotionEvidence)
                    #expect(error.reason.contains(line))
                    #expect(
                        error.lifecycleRefusal?.repairAction
                            == SelectionInputs.promotionRepair(
                                study, "fear", layer: 2, alpha: 0.4, changes, pinnedRun: pinned))
                }
            }
            let refused = await mac(["promote", "s", "fear"])
            #expect(refused.exit == 65 && refused.text.contains(line), "\(refused.text)")
            #expect(agents().isEmpty)

            // By hand, as printed: the mark, and no inherited score.
            #expect(
                refused.text.contains(
                    "steerlab-cli experiment promote s fear --cell 2:0.4 --reason "
                        + "\"\(SelectionInputs.reasonPlaceholder)\""))
            let byHand = await mac([
                "promote", "s", "fear", "--cell", "2:0.4", "--reason",
                SelectionInputs.reasonPlaceholder,
            ])
            #expect(byHand.exit == 0, "\(byHand.text)")
            let promotion = try #require(agents().first?.promotion)
            #expect(promotion.inputsChangedSinceSweep == line)
            #expect(promotion.metrics == nil && promotion.control == nil)
            #expect(promotion.sweepRun == built.sweepRun)

            // Restored: the criterion promotes and freeze passes, unremarked.
            let revised = try Data(contentsOf: root.appending(path: file))
            try original.write(to: root.appending(path: file))
            let restored = await mac(["promote", "s", "fear"])
            #expect(restored.exit == 0, "\(restored.text)")
            #expect(!restored.text.contains("has changed since"))
            let earned = try #require(
                agents().compactMap(\.promotion).first { $0.promotedBy == "criterion" })
            #expect(earned.metrics != nil && earned.inputsChangedSinceSweep == nil)

            // Edited after the promotion: the retry returns the agent made.
            try revised.write(to: root.appending(path: file))
            let retried = await mac(["promote", "s", "fear"])
            #expect(retried.exit == 0, "\(retried.text)")
            #expect(agents().count == 2)
            // And freeze still refuses the condition.
            let frozen = await mac(Self.freeze)
            #expect(frozen.exit == 65 && frozen.text.contains(line), "\(frozen.text)")
        }
    }

    @Test func nothingIsSaidOfAStudyWhoseFilesAreTheSweeps() async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("ready") { root, _ in
            try validated()
            try Data("anything\n".utf8).write(
                to: root.appending(path: "prompts/batteries/other.jsonl"))
            let study = try ExperimentStore.load(name: "s")
            #expect(SelectionInputs.draftFindings(for: study).isEmpty)
            #expect(RecipeSinceSweep.verifyAdvisories(study).isEmpty)
            let promoted = await mac(["promote", "s", "fear"])
            #expect(promoted.exit == 0, "\(promoted.text)")
            #expect(agents().first?.promotion?.metrics != nil)
            let done = await mac(Self.freeze)
            #expect(done.exit == 0, "\(done.text)")
        }
    }

    /// `text`'s one command that starts with `verb`, as printed, run here.
    private func runPrinted(_ verb: String, in text: String) async throws {
        let start = try #require(text.range(of: "steerlab-cli experiment \(verb) "))
        let rest = text[start.lowerBound...].dropFirst("steerlab-cli experiment ".count)
        let command = rest.prefix { $0 != ";" && $0 != "," }
        let ran = await mac(command.split(separator: " ").map(String.init))
        #expect(ran.exit == 0, "\(command): \(ran.text)")
    }

    /// The original choice prompts are intact, and the draft names another
    /// file: restoring bytes clears nothing, and the printed command does. The
    /// record is given, since the Mac's own sweep needs a model.
    @Test func aStudyThatNamesOtherChoicePromptsIsToldHowToNameThemAgain() async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("ready") { root, built in
            try validated()
            let (first, other) = ("prompts/choices/first.jsonl", "prompts/choices/other.jsonl")
            for (file, prompt) in [(first, "I feel"), (other, "I dread")] {
                let url = root.appending(path: file)
                try FileManager.default.createDirectory(
                    at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data(
                    "{\"prompt\": \"\(prompt)\", \"options\": [\"dread\", \"calm\"]}\n".utf8
                ).write(to: url)
            }
            let then = ExperimentStore.sha256Hex(
                try Data(contentsOf: root.appending(path: first)))
            let url = root.appending(path: "runs/\(built.sweepRun)/config.json")
            var config = try #require(
                JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
            var notes = try #require(config["notes"] as? [String: Any])
            var record = try #require(notes[SelectionInputs.recordKey] as? [String: Any])
            record["scoring"] = [
                "fear": ["choicePromptsFile": first, "choicePromptsHash": then]
            ]
            notes[SelectionInputs.recordKey] = record
            config["notes"] = notes
            try JSONSerialization.data(withJSONObject: config).write(to: url)
            let named = await mac([
                "set-sweep-selection", "s", "--objective", "logprobShift",
                "--choice-prompts", other,
            ])
            #expect(named.exit == 0, "\(named.text)")

            let step =
                "(a) restore the original \(first) (sha256 \(then)), and name it in the sweep's "
                + "selection again: steerlab-cli experiment set-sweep-selection s --objective "
                + "logprobShift --choice-prompts \(first)"
            let refused = await mac(["promote", "s", "fear"])
            #expect(refused.exit == 65, "\(refused.text)")
            #expect(refused.text.contains(step + ", then promote again: "), "\(refused.text)")
            let held = await mac(Self.freeze)
            #expect(held.exit == 65 && held.text.contains(step + "; (b) "), "\(held.text)")

            try await runPrinted("set-sweep-selection", in: refused.text)
            #expect(
                try ExperimentStore.load(name: "s").sweep?.selection?.objective?
                    .choicePromptsFile == first)
            let promoted = await mac(["promote", "s", "fear"])
            #expect(promoted.exit == 0, "\(promoted.text)")
            let promotion = try #require(agents().first?.promotion)
            #expect(promotion.promotedBy == "criterion")
            #expect(promotion.inputsChangedSinceSweep == nil)
            let done = await mac(Self.freeze)
            #expect(done.exit == 0, "\(done.text)")
        }
    }

    /// The sweep's run is not here, so the path it read is not known, and the
    /// draft pins the edited file: the pin is what is compared.
    @Test func aPinIsClearedWhereTheSweepRunIsNotHere() async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("ready") { root, built in
            try validated()
            let original = try edit(root, Self.devPrompts)
            let then = ExperimentStore.sha256Hex(original)
            let now = ExperimentStore.sha256Hex(
                try Data(contentsOf: root.appending(path: Self.devPrompts)))
            try ExperimentStore.updateDraft(name: "s") { $0.sweep?.devPromptsHash = now }
            try FileManager.default.moveItem(
                at: root.appending(path: "runs/\(built.sweepRun)"),
                to: root.appending(path: "elsewhere"))
            let refused = await mac(Self.freeze)
            #expect(refused.exit == 65, "\(refused.text)")
            #expect(
                refused.text.contains(
                    "(a) restore the development prompts the sweep read (sha256 \(then)), and "
                        + "name it in the study again: steerlab-cli experiment set-sweep-grid s "
                        + "--dev-prompts \(Self.devPrompts); (b) "), "\(refused.text)")
            try original.write(to: root.appending(path: Self.devPrompts))
            let restoredAlone = await mac(Self.freeze)
            #expect(restoredAlone.exit == 65)
            try await runPrinted("set-sweep-grid", in: refused.text)
            let done = await mac(Self.freeze)
            #expect(done.exit == 0, "\(done.text)")
            #expect(try ExperimentStore.load(name: "s").sweep?.devPromptsHash == then)
        }
    }

    /// Every sweep of an earlier build: the comparison answers "not recorded",
    /// and a study that did nothing unusual hears nothing new.
    @Test func aBatteryThatWasNotRecordedIsRefusedByNothingAndAddsNoNote() async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("ready") { root, built in
            try validated()
            let url = root.appending(path: "runs/\(built.sweepRun)/config.json")
            guard case .object(var config) = try JSONDecoder().decode(
                ExactJSONValue.self, from: Data(contentsOf: url)),
                case .object(var notes)? = config["notes"]
            else {
                Issue.record("the sweep's config is not an object")
                return
            }
            #expect(notes.removeValue(forKey: SelectionInputs.recordKey) != nil)
            config["notes"] = .object(notes)
            try JSONEncoder().encode(ExactJSONValue.object(config)).write(to: url)
            _ = try edit(root, Self.battery)
            let study = try ExperimentStore.load(name: "s")
            let found = SelectionInputs.draftFindings(for: study)
            #expect(found.map(\.comparison) == [.notRecorded(["capability battery"])])
            #expect(RecipeSinceSweep.verifyAdvisories(study).isEmpty)
            #expect(
                ExperimentStore.freezeAdvisories(for: study).filter { $0.contains("battery") }
                    .isEmpty)
            let promoted = await mac(["promote", "s", "fear"])
            #expect(promoted.exit == 0 && !promoted.text.contains("could not be checked"))
            let done = await mac(Self.freeze)
            #expect(done.exit == 0, "\(done.text)")
        }
    }

    @Test func aForcedFreezeRecordsTheGateAndIsNotDecidedAgain() async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("ready") { root, _ in
            try validated()
            _ = try edit(root, Self.battery)
            let done = await mac(Self.freeze + ["--force"])
            #expect(done.exit == 0, "\(done.text)")
            let frozen = try ExperimentStore.load(name: "s")
            #expect(frozen.forcedGatesSkipped == ["selectionEvidence"])
            #expect(SelectionInputs.draftFindings(for: frozen).isEmpty)
        }
    }

    /// The recipe and the battery both changed: the way that keeps the
    /// sweep's scores names both, and the condition gets one list.
    @Test func theWayThatKeepsTheScoresNamesTheFileToo() async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("branch") { root, _ in
            let original = try edit(root, Self.battery)
            try ExperimentStore.setModelRevision(
                String(repeating: "b", count: 40), experimentName: "s")
            let study = try ExperimentStore.load(name: "s")
            let also =
                " (to keep the sweep's scores, also put back what they were earned on: restore "
                + "the original \(Self.battery) (sha256 \(ExperimentStore.sha256Hex(original))))"
            let gate = try #require(RecipeSinceSweep.freezeOutcome(study, name: "s"))
            #expect(gate.repairAction.contains(also), "\(gate.repairAction)")
            #expect(gate.repairAction.components(separatedBy: "choose one: ").count == 2)
            #expect(gate.refusal.contains("earned by a different recipe"))
            #expect(gate.refusal.contains("has changed since"))
            let said = RecipeSinceSweep.verifyAdvisories(study)
            #expect(said.count == 1 && said[0].1.contains(also))
            let refused = await mac(["promote", "s", "fear"])
            #expect(refused.exit == 65 && refused.text.contains(also), "\(refused.text)")
            try original.write(to: root.appending(path: Self.battery))
            try ExperimentStore.setModelRevision(
                String(repeating: "a", count: 40), experimentName: "s")
            let promoted = await mac(["promote", "s", "fear"])
            #expect(promoted.exit == 0, "\(promoted.text)")
        }
    }

    /// Every concept's marker bytes, as the Mac's sweep reads them.
    private func markerBytes(_ study: ExperimentManifest) -> [String: Data] {
        study.concepts.reduce(into: [:]) {
            $0[$1.name] = MarkerRubric.data(
                directory: VectorCatalog.conceptsDirectory(root: ExperimentStore.workspaceRoot)
                    .appending(component: $1.name))
        }
    }

    /// The Mac's own sweep writes the record that is read here. NOT exercised:
    /// the call inside `ExperimentTasks.sweep`, which comes after a model is
    /// loaded. The folder is made here with that call's arguments, and the
    /// selection is given.
    @Test func theMacsSweepRecordsWhatItIsScoredOn() async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("ready") { root, _ in
            try validated()
            var study = try ExperimentStore.load(name: "s")
            let spec = try #require(study.sweep)
            func digest(_ file: String) throws -> String {
                ExperimentStore.sha256Hex(try Data(contentsOf: root.appending(path: file)))
            }
            let run = try ExperimentTasks.makeRunDirectory(
                experiment: study, task: "sweep",
                sweepInputs: SelectionInputs.record(
                    study, spec, devPromptsHash: digest(spec.devPromptsFile),
                    batteryHash: digest(spec.batteryFile), markers: markerBytes(study)))
            study.conditions[0].selection?.sweepRun = run.lastPathComponent
            #expect(SelectionInputs.draftFindings(for: study).isEmpty)
            let then = try digest(spec.batteryFile)
            _ = try edit(root, spec.batteryFile)
            let changes = SelectionInputs.draftFindings(for: study).first?.comparison.changes
            #expect(changes?.map(\.then) == [then])
            #expect(changes?.first?.fileThen == spec.batteryFile)
        }
    }

    /// The record holds the hashes of what it is given. Nothing is read again,
    /// so a file edited while a long sweep runs is not recorded as the one its
    /// cells were scored with.
    @Test func theRecordIsOfTheBytesItIsGivenNotOfTheFilesNow() async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("ready") { root, _ in
            var study = try ExperimentStore.load(name: "s")
            let spec = try #require(study.sweep)
            let used = Data(#"{"words": ["used"]}"#.utf8)
            let file = ExperimentStore.markersRelativePath(concept: "fear")
            try Data(#"{"words": ["edited since"]}"#.utf8)
                .write(to: root.appending(path: file))
            let chosen = SweepSelectionRule.ChoiceSet(
                file: "prompts/choices/used.jsonl", hash: String(repeating: "c", count: 64),
                rows: [])
            func scoring(_ metric: String, _ markers: [String: Data]) throws -> JSONValue? {
                study.sweep?.selection = .init(objective: .init(metric: metric))
                study.sweep?.selection?.objective?.choicePromptsFile = "prompts/choices/now.jsonl"
                let record = SelectionInputs.record(
                    study, spec, devPromptsHash: "d", batteryHash: "b", markers: markers,
                    choices: ["fear": chosen])
                return try record["scoring"].map {
                    try JSONDecoder().decode(
                        JSONValue.self, from: JSONSerialization.data(withJSONObject: $0))
                }
            }
            #expect(
                try scoring("markerDensity", ["fear": used])
                    == .object([
                        "fear": .object([
                            "markersFile": .string(file),
                            "markersHash": .string(ExperimentStore.sha256Hex(used)),
                        ])
                    ]))
            #expect(
                try scoring("markerDensity", [:])
                    == .object([
                        "fear": .object(["markersFile": .string(file), "markersHash": .null])
                    ]))
            #expect(
                try scoring("logprobShift", ["fear": used])
                    == .object([
                        "fear": .object([
                            "choicePromptsFile": .string(chosen.file),
                            "choicePromptsHash": .string(chosen.hash),
                        ])
                    ]))
            #expect(try scoring("judgeScore", ["fear": used]) == nil)
        }
    }

    /// One flag, two different values: the Mac's promote used the first. It
    /// refuses and promotes nothing; the same value twice is one value.
    @Test func aPromoteFlagGivenTwoValuesIsRefused() async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("ready") { _, _ in
            try validated()
            for (flag, one, two) in [
                ("--cell", "2:0.4", "2:0.6"), ("--reason", "a", "b"),
                ("--agent-name", "one", "two"),
            ] {
                let refused = await mac(["promote", "s", "fear", flag, one, flag, two])
                #expect(refused.exit != 0, "\(flag)")
                #expect(
                    refused.text.contains("\(flag) was given two values, '\(one)' and '\(two)'"),
                    "\(refused.text)")
            }
            #expect(agents().isEmpty)
            let promoted = await mac([
                "promote", "s", "fear", "--agent-name", "one", "--agent-name", "one",
            ])
            #expect(promoted.exit == 0, "\(promoted.text)")
            #expect(agents().count == 1)
        }
    }

    /// A marker file decides a sweep that selects by marker density, and no
    /// other: the Mac's sweep records it by concept, an edit after the sweep
    /// is found, and the same edit under a judged objective is not.
    @Test func aMarkerFileIsHeldOnlyWhereItDecides() async throws {
        try await RecipeSinceSweepCrossEngineTests().withWorkspace("ready") { root, _ in
            try validated()
            var study = try ExperimentStore.load(name: "s")
            let spec = try #require(study.sweep)
            func digest(_ file: String) throws -> String {
                ExperimentStore.sha256Hex(try Data(contentsOf: root.appending(path: file)))
            }
            let markers = ExperimentStore.markersRelativePath(concept: "fear")
            let url = root.appending(path: markers)
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(#"{"words": ["dread"]}"#.utf8).write(to: url)
            let then = try digest(markers)
            func recorded(_ metric: String) throws -> ExperimentManifest {
                var copy = study
                // The study declares no selection, so there is none to edit.
                copy.sweep?.selection = .init(objective: .init(metric: metric))
                let run = try ExperimentTasks.makeRunDirectory(
                    experiment: copy, task: "sweep",
                    sweepInputs: SelectionInputs.record(
                        copy, spec, devPromptsHash: digest(spec.devPromptsFile),
                        batteryHash: digest(spec.batteryFile), markers: markerBytes(copy)))
                copy.conditions[0].selection?.sweepRun = run.lastPathComponent
                return copy
            }
            let byMarkers = try recorded("markerDensity")
            let byJudge = try recorded("judgeScore")
            study = byMarkers
            #expect(SelectionInputs.draftFindings(for: byMarkers).isEmpty)
            try Data(#"{"words": ["bright"]}"#.utf8).write(to: url)
            let changes = SelectionInputs.draftFindings(for: byMarkers).first?.comparison.changes
            #expect(changes?.map(\.words) == [SelectionInputs.scoringWords])
            #expect(changes?.map(\.then) == [then])
            #expect(changes?.first?.file == markers)
            #expect(SelectionInputs.draftFindings(for: byJudge).isEmpty)
            // A file the sweep did not have is a change too, and one it had
            // that is gone.
            try FileManager.default.removeItem(at: url)
            #expect(
                SelectionInputs.draftFindings(for: byMarkers).first?.comparison.changes
                    .map(\.now) == [nil])
        }
    }
}
