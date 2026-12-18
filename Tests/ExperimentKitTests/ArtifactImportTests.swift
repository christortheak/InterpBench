import Foundation
import Testing
@testable import ExperimentKit

@Suite(.serialized) struct ArtifactImportTests {
    /// The dialog's last line is true whether the lens was imported or found.
    @Test func theDialogNamesALensTheWorkspaceAlreadyHolds() {
        let imported: [String: JSONValue] = [
            "kind": .string("jlens"), "lensID": .string("custom-lens-example"), "changed": .bool(true),
        ]
        #expect(ArtifactImportSelection.completionStatus(
            result: imported, workspaceRoot: "/workspace", modelID: "example/model", isLens: true)
            == "Imported into /workspace. Refresh the J-lens library for example/model and select the new lens.")
        let found = imported.merging(["existing": .bool(true), "changed": .bool(false)]) { _, new in new }
        #expect(ArtifactImportSelection.completionStatus(
            result: found, workspaceRoot: "/workspace", modelID: "example/model", isLens: true)
            == "This workspace already holds these files as lens custom-lens-example, so nothing was "
            + "imported. Refresh the lenses for example/model and select that lens.")
        // Its converted file was missing, and the import put it back.
        let restored = found.merging(["kind": .string("jlens"), "restored": .bool(true), "changed": .bool(true)]) { _, new in new }
        #expect(ArtifactImportSelection.completionStatus(
            result: restored, workspaceRoot: "/workspace", modelID: "example/model", isLens: true)
            == "This workspace already holds these files as lens custom-lens-example; its converted file was "
            + "missing and was put back. Refresh the lenses for example/model and select that lens.")
        // An SAE decoder import is always new, and a job with no result reads as before.
        for result in [found, nil] as [[String: JSONValue]?] {
            #expect(ArtifactImportSelection.completionStatus(
                result: result, workspaceRoot: "/workspace", modelID: "example/model", isLens: false)
                == "Imported into /workspace. Refresh Data → Concepts & Vectors or Playground → "
                + "Steering Vectors for example/model.")
        }
        #expect(ArtifactImportSelection.completionStatus(
            result: nil, workspaceRoot: "/workspace", modelID: "example/model", isLens: true)
            .hasSuffix("select the new lens."))
    }

    /// A failed import's job error is the refusal's sentence, then its
    /// repair, behind the name of the error's class (the engine's test:
    /// `test_a_refused_imports_job_error_is_its_sentence_then_its_repair`).
    /// The dialog shows the sentence and the repair, and not that name.
    @Test func theDialogShowsARefusalWithItsRepairAndWithoutAClassName() {
        let sentence = "This workspace already holds these files as lens custom-lens-example, but its converted "
            + "file (runs/jlens-lenses/custom-lens-example/jacobians.safetensors) differs from the SHA-256 its "
            + "record names. Nothing was imported, and that file was left as it is."
        let repair = "Move that file aside, then import again: the import puts back the file the record names."
        #expect(ArtifactImportSelection.failureStatus(
            jobStatus: "failed", error: "ImportRefusal: \(sentence) \(repair)")
            == "Import failed: \(sentence) \(repair)")
        // Only that name, and only in front: any other error reads as before.
        #expect(ArtifactImportSelection.failureStatus(jobStatus: "failed", error: "RuntimeError: out of memory")
            == "Import failed: RuntimeError: out of memory")
        #expect(ArtifactImportSelection.failureStatus(
            jobStatus: "failed", error: "ValueError: an ImportRefusal: was raised")
            == "Import failed: ValueError: an ImportRefusal: was raised")
        #expect(ArtifactImportSelection.failureStatus(jobStatus: "cancelled", error: nil)
            == "Import cancelled: See the job log.")
    }

    @Test func localDescriptionPlansAndPublishesThroughThePortableOwner() async throws {
        let repository = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let python = URL(filePath: try #require(ProcessInfo.processInfo.environment["STEERLAB_TEST_PYTHON"]))
        let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString).resolvingSymlinksInPath()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let header: [String: Any] = ["map": ["dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]]]
        var headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while headerData.count % 8 != 0 { headerData.append(0x20) }
        var length = UInt64(headerData.count).littleEndian
        var tensor = withUnsafeBytes(of: &length) { Data($0) }
        tensor.append(headerData)
        for value in [Float(1), 2, 3, 4] {
            var bits = value.bitPattern.littleEndian
            tensor.append(withUnsafeBytes(of: &bits) { Data($0) })
        }
        let weights = root.appending(component: "weights.safetensors")
        try tensor.write(to: weights)
        let description = root.appending(component: "import.json")
        let spec: [String: Any] = ["schemaVersion": 1, "kind": "jlens", "modelID": "example/model", "hiddenSize": 2,
                                  "layerCount": 4, "tensorFile": "weights.safetensors", "lens": ["tier": "evidence", "targetLayer": 3, "layers": ["1": "map"]]]
        try JSONSerialization.data(withJSONObject: spec).write(to: description)
        let selection = try ArtifactImportSelection.read(description, expectedKind: "jlens")
        #expect(selection.files.count == 2)
        #expect(selection.modelID == "example/model")
        #expect(throws: (any Error).self) { try ArtifactImportSelection.read(description, expectedKind: "sae-decoder") }
        let payload: [String: JSONValue] = ["workspaceRoot": .string(root.path), "descriptionFile": .string(description.path)]
        let review = try await DiagnosticWorkspace.perform("artifact-plan", payload: payload, python: python, source: repository.appending(component: "Server"))
        guard case .object(let object) = review else { Issue.record("Missing plan"); return }
        guard case .object(let details) = object["details"] else { Issue.record("Missing details"); return }
        #expect(details["tier"] == .string("evidence"))
        let hash = try #require(object["planSHA256"])
        let result = try await DiagnosticWorkspace.perform("artifact-import", payload: payload.merging(["planSHA256": hash]) { _, new in new }, python: python, source: repository.appending(component: "Server"))
        guard case .object(let output) = result, case .string(let directory) = output["outputDirectory"] else { Issue.record("Missing output"); return }
        #expect(FileManager.default.fileExists(atPath: directory + "/lens.json"))
        let record = try JSONDecoder().decode(JLensRecord.self, from: Data(contentsOf: URL(filePath: directory + "/lens.json")))
        #expect(record.source?.repo == nil)
        #expect(record.fit?.modelID == "example/model")
        #expect(record.fit?.revisionKnown == false)
        #expect(record.sourceLayers == [1])
        #expect(record.qualifications?.isEmpty == true)
        #expect(record.tier == "evidence")
        #expect(record.tierSource == "custom-artifact")
        #expect(record.intendedUse(catalogTier: "testing") == "evidence")
        var testing = record
        testing.tier = "testing"
        #expect(testing.intendedUse(catalogTier: "evidence") == "testing")
        testing.tierSource = "declared"
        #expect(testing.intendedUse(catalogTier: "evidence") == "evidence")
        #expect(try JSONDecoder().decode(JLensRecord.self, from: JSONEncoder().encode(record)) == record)
        #expect(try Data(contentsOf: URL(filePath: directory + "/source/tensorFile.safetensors")) == tensor)
        try Data("changed".utf8).write(to: description)
        await #expect(throws: (any Error).self) {
            _ = try await DiagnosticWorkspace.perform("artifact-import", payload: payload.merging(["planSHA256": hash]) { _, new in new }, python: python, source: repository.appending(component: "Server"))
        }
    }

    /// A natural language autoencoder is imported as a description: the same
    /// two actions, the portable owner, and no tensor file anywhere.
    @Test func anInstrumentDescriptionPlansAndImportsThroughThePortableOwner() async throws {
        let repository = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let python = URL(filePath: try #require(ProcessInfo.processInfo.environment["STEERLAB_TEST_PYTHON"]))
        let server = repository.appending(component: "Server")
        let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString).resolvingSymlinksInPath()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let sha = String(repeating: "a", count: 64)
        let spec: [String: Any] = [
            "schemaVersion": 1, "kind": "nla", "modelID": "example/model", "modelRevision": NSNull(),
            "hiddenSize": 8, "layerCount": 4,
            "nla": [
                "weights": "adapters", "convention": "additive-norm-matched-v1",
                "readSite": ["block": 2, "site": "resid_post"], "injectionSite": ["block": 1, "site": "resid_post"],
                "verbalizer": [
                    "adapters": [["fileSHA256": sha, "type": "lora", "rank": 4, "alpha": 16, "rankStabilized": true,
                                  "targetModules": ["q_proj"], "layers": NSNull()]],
                    "injectionTokenID": 7, "prompt": ["rendered": "Describe ? briefly.", "tokenIDs": [3, 7, 5]],
                ],
                "files": [["role": "verbalizerAdapter", "repository": "example/model-nla",
                           "revision": String(repeating: "c", count: 40), "path": "adapter/adapter_model.safetensors",
                           "bytes": 1024, "sha256": sha]],
            ],
        ]
        let description = root.appending(component: "description.json")
        try JSONSerialization.data(withJSONObject: spec).write(to: description)
        let payload: [String: JSONValue] = ["workspaceRoot": .string(root.path), "descriptionFile": .string(description.path)]
        let review = try await DiagnosticWorkspace.perform("artifact-plan", payload: payload, python: python, source: server)
        guard case .object(let plan) = review, case .object(let details) = plan["details"],
            case .string(let name) = details["instrumentID"]
        else { Issue.record("Missing plan"); return }
        #expect(plan["kind"] == .string("nla"))
        #expect(name.hasPrefix("nla-") && name.count == 36)
        #expect(details["tensorFilesRead"] == .bool(false))
        // The app decodes the same plan it decodes for a lens.
        let decoded = try JSONDecoder().decode(ArtifactImportPlan.self, from: JSONEncoder().encode(review))
        #expect(decoded.kind == "nla" && decoded.modelRevision == nil)
        let hash = try #require(plan["planSHA256"])
        // What the app's dialog shows of that plan: the plan's own facts.
        let shown = try InstrumentImportReview(plan: review)
        #expect(shown.instrumentID == name && JSONValue.string(shown.planSHA256) == hash)
        #expect(shown.modelID == "example/model" && shown.modelRevision == nil)
        // The owner names the workspace by its own spelling of the path.
        #expect(URL(filePath: shown.workspaceRoot).lastPathComponent == root.lastPathComponent)
        #expect(shown.instrumentRecord == "runs/nla-instruments/\(name)/instrument.json")
        #expect(shown.readSite == "the output of block 2 of 4, counted from 0")
        #expect(shown.injectionSite == "the output of block 1 of 4, counted from 0")
        #expect(shown.prompt == "3 tokens; the activation enters at position 1, counted from 0")
        #expect(shown.adapters == [
            .init(
                id: 0,
                summary: "Adapter 1: rank 4, alpha 16, scale 8 (alpha / sqrt(rank)), 1 target module; "
                    + "numbers from the description",
                targetModules: "q_proj")
        ])
        #expect(shown.convention == "additive-norm-matched-v1" && shown.hiddenSize == 8)
        // The chosen file is checked before the owner is asked anything.
        try InstrumentImportReview.checkDescription(description)
        #expect(shown.tensorFiles == [
            .init(
                source: "example/model-nla @ cccccccccccc : adapter/adapter_model.safetensors", size: "1024 bytes",
                sha256: sha, libraryPath: "nla/\(sha)/tensors.safetensors")
        ])
        #expect(shown.reconstructor == "none described")
        #expect(shown.warnings.contains { $0.contains("No tensor file is read or moved") })
        #expect(shown.warnings.contains { $0.contains("will remain unknown") })
        // The dialog's request is the command line's: full paths, and the
        // reviewed hash for the import.
        #expect(InstrumentImportReview.payload(description: description, workspaceRoot: root) == payload)
        let reviewed = InstrumentImportReview.payload(
            description: description, workspaceRoot: root, planSHA256: shown.planSHA256)
        #expect(reviewed == payload.merging(["planSHA256": hash]) { _, new in new })
        let result = try await DiagnosticWorkspace.perform("artifact-import", payload: reviewed, python: python, source: server)
        guard case .object(let output) = result, case .string(let record) = output["instrumentRecord"] else {
            Issue.record("Missing output"); return
        }
        #expect(try InstrumentImportReview.completion(result: result)
            == DiagnosticWorkspaceCLI.instrumentImportMessage(for: output))
        #expect(record == "runs/nla-instruments/\(name)/instrument.json")
        #expect(FileManager.default.fileExists(atPath: root.appending(path: record).path))
        #expect(output["changed"] == .bool(true))
        let said = try #require(DiagnosticWorkspaceCLI.instrumentImportMessage(for: output))
        #expect(said.hasPrefix("Imported instrument \(name). Name \(record) as instrumentRecord"))
        // A lens the workspace already held has its own sentence; an
        // instrument's answer is not mistaken for one, and the reverse.
        #expect(LensLibrary.importMessage(for: output) == nil)
        #expect(DiagnosticWorkspaceCLI.instrumentImportMessage(for: ["kind": .string("jlens"), "message": .string("x")]) == nil)
        #expect(DiagnosticWorkspaceCLI.instrumentImportMessage(for: ["kind": .string("nla")]) == nil)
        // Importing it again finds it.
        let again = try await DiagnosticWorkspace.perform("artifact-import", payload: reviewed, python: python, source: server)
        guard case .object(let repeated) = again else { Issue.record("Missing repeat"); return }
        #expect(repeated["existing"] == .bool(true) && repeated["changed"] == .bool(false))
        #expect(DiagnosticWorkspaceCLI.instrumentImportMessage(for: repeated)
            == "This workspace already holds this instrument as \(name), so nothing was imported.")
        #expect(try InstrumentImportReview.completion(result: again)
            == "This workspace already holds this instrument as \(name), so nothing was imported.")
        // A refused description reaches the dialog as its sentence and its
        // own repair, as on the command line.
        var whole = spec
        var block = try #require(spec["nla"] as? [String: Any])
        block["weights"] = "fullModel"
        whole["nla"] = block
        try JSONSerialization.data(withJSONObject: whole).write(to: description)
        do {
            _ = try await DiagnosticWorkspace.perform("artifact-plan", payload: payload, python: python, source: server)
            Issue.record("A description of whole models must be refused")
        } catch {
            let said = InstrumentImportReview.failureText(error)
            #expect(said.contains("whole fine-tuned models") && said.hasSuffix("published as adapters on the base model."))
        }
        // A description that is still valid, and is no longer the one that
        // was reviewed, does not import under the old review. This is the
        // guard the dialog relies on.
        var moved = try #require(spec["nla"] as? [String: Any])
        moved["readSite"] = ["block": 1, "site": "resid_post"]
        whole["nla"] = moved
        try JSONSerialization.data(withJSONObject: whole).write(to: description)
        let before = try FileManager.default.contentsOfDirectory(atPath: root.appending(path: "runs/nla-instruments").path)
        do {
            _ = try await DiagnosticWorkspace.perform("artifact-import", payload: reviewed, python: python, source: server)
            Issue.record("A changed description must not import under an old review")
        } catch {
            let said = InstrumentImportReview.failureText(error)
            #expect(said.contains("changed. Review a fresh plan"))
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.appending(path: "runs/nla-instruments").path) == before)
        // Reviewed again, it is another instrument.
        let fresh = try InstrumentImportReview(
            plan: try await DiagnosticWorkspace.perform("artifact-plan", payload: payload, python: python, source: server))
        #expect(fresh.instrumentID != name && fresh.readSite == "the output of block 1 of 4, counted from 0")
        // The folder is a library of the workspace, not a run: nothing
        // offers to import it as one.
        let classified = WorkspaceImportPolicy.classify(directoryName: "nla-instruments")
        #expect(classified.kind == .notARunDirectory)
        #expect(!WorkspaceImportPolicy.decision(for: classified).transfers)
    }

    /// The dialog shows a plan in full or not at all, and only a plan for an
    /// instrument.
    @Test func theInstrumentDialogRefusesAPlanItCannotShowInFull() throws {
        let sha = String(repeating: "b", count: 64)
        let adapter: [String: JSONValue] = [
            "fileSHA256": .string(sha), "rank": .number(64), "alpha": .number(16), "rankStabilized": .bool(false),
            "scale": .number(0.25), "targetModules": .array((0..<12).map { .string("m\($0)") }),
            "layers": .array([.number(3)]), "numbersFrom": .string("configFile"),
        ]
        let file: [String: JSONValue] = [
            "role": .string("verbalizerAdapter"), "repository": .string("example/model-nla"),
            "revision": .string(String(repeating: "d", count: 40)), "path": .string("a/adapter_model.safetensors"),
            "bytes": .number(1_867_782_664), "sha256": .string(sha),
            "libraryPath": .string("nla/\(sha)/tensors.safetensors"),
        ]
        let details: [String: JSONValue] = [
            "instrumentID": .string("nla-" + String(repeating: "0", count: 32)),
            "instrumentRecord": .string("runs/nla-instruments/nla-x/instrument.json"),
            "layerCount": .number(64), "promptTokens": .number(110), "injectionPosition": .number(93),
            "convention": .string("additive-norm-matched-v1"), "hiddenSize": .number(5120),
            "readSite": .object(["block": .number(42), "site": .string("resid_post")]),
            "injectionSite": .object(["block": .number(1), "site": .string("resid_post")]),
            "adapters": .array([.object(adapter)]), "tensorFiles": .array([.object(file)]),
            "reconstructor": .string("recorded, not checked or run"), "tensorFilesRead": .bool(false),
        ]
        let plan: [String: JSONValue] = [
            "kind": .string("nla"), "modelID": .string("example/model"), "modelRevision": .string("abc"),
            "workspaceRoot": .string("/workspace"), "planSHA256": .string(String(repeating: "e", count: 64)),
            "warnings": .array([.string("one")]), "details": .object(details),
        ]
        let shown = try InstrumentImportReview(plan: .object(plan))
        #expect(shown.modelRevision == "abc")
        #expect(shown.readSite == "the output of block 42 of 64, counted from 0")
        #expect(shown.prompt == "110 tokens; the activation enters at position 93, counted from 0")
        #expect(shown.adapters.map(\.summary) == [
            "Adapter 1: rank 64, alpha 16, scale 0.25 (alpha / rank), 12 target modules, in 1 block only; "
                + "numbers from its configuration file"
        ])
        #expect(shown.adapters.first?.targetModules == (0..<12).map { "m\($0)" }.joined(separator: ", "))
        #expect(shown.convention == "additive-norm-matched-v1" && shown.hiddenSize == 5120)
        #expect(shown.tensorFiles.first?.size == "1.87 GB")
        #expect(shown.tensorFiles.first?.source == "example/model-nla @ dddddddddddd : a/adapter_model.safetensors")
        #expect(InstrumentImportReview.size(5_716) == "5716 bytes")
        #expect(InstrumentImportReview.size(2_500_000) == "2.5 MB")

        // Another kind is sent to its own dialog; nothing is shown.
        for (kind, place) in [("jlens", "J-lens library"), ("sae-decoder", "Add an SAE feature"), ("probe", "kind is nla")] {
            let other = plan.merging(["kind": .string(kind)]) { _, new in new }
            #expect {
                _ = try InstrumentImportReview(plan: .object(other))
            } throws: { error in
                let said = InstrumentImportReview.failureText(error)
                return said.contains("is for \(kind), not a natural language autoencoder") && said.contains(place)
            }
        }
        // A plan missing any fact the dialog shows is refused by that fact's name.
        for key in details.keys.sorted() {
            var partial = details
            partial[key] = nil
            let missing = plan.merging(["details": .object(partial)]) { _, new in new }
            #expect {
                _ = try InstrumentImportReview(plan: .object(missing))
            } throws: { error in
                InstrumentImportReview.failureText(error).contains("is missing \(key)")
            }
        }
        // A plan that says it read a tensor file is not this import.
        let read = plan.merging(["details": .object(details.merging(["tensorFilesRead": .bool(true)]) { _, new in new })]) { _, new in new }
        #expect(throws: (any Error).self) { _ = try InstrumentImportReview(plan: .object(read)) }
        // A fractional or negative count is not a count.
        let odd = plan.merging(["details": .object(details.merging(["promptTokens": .number(1.5)]) { _, new in new })]) { _, new in new }
        #expect(throws: (any Error).self) { _ = try InstrumentImportReview(plan: .object(odd)) }

        // A refusal is its sentence, then its repair; an answer with no
        // message is not a completed import.
        let refusal = DiagnosticWorkspace.Refusal(code: "refused", reason: "No.", repairAction: "Do this.")
        #expect(InstrumentImportReview.failureText(refusal) == "No. Do this.")
        #expect(InstrumentImportReview.failureText(ExperimentError(reason: "Plain.")) == "Plain.")
        // A repair that only says how to run a command again is left out:
        // the dialog has a button for that.
        for commandLine in [
            "Correct what the reason names, then run `science artifact-plan` again. `science artifact-plan --help` shows what the command takes.",
            "Correct what the reason names, then run the command again.",
        ] {
            let general = DiagnosticWorkspace.Refusal(code: "refused", reason: "No.", repairAction: commandLine)
            #expect(InstrumentImportReview.failureText(general) == "No.")
        }
        // No Python client on this Mac: the app's next step is kept.
        let missing = ExperimentError.malformed("No client.", repair: ScientificPythonRuntime.setupHint)
        #expect(InstrumentImportReview.failureText(missing).hasPrefix("No client. Open Workspace → Research Setup"))
        // A warning that is not text is a gap, and a gap is refused.
        let gap = plan.merging(["warnings": .array([.string("one"), .number(2)])]) { _, new in new }
        #expect(throws: (any Error).self) { _ = try InstrumentImportReview(plan: .object(gap)) }

        // A chosen file is checked before the owner is asked anything, so a
        // lens description's tensor file is never read by this dialog.
        let folder = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: folder) }
        let chosen = folder.appending(component: "description.json")
        for (text, said) in [
            (#"{"kind": "jlens", "tensorFile": "missing.safetensors"}"#, "J-lens library"),
            (#"{"kind": "sae-decoder"}"#, "Add an SAE feature"),
            (#"[1, 2]"#, "not an import description"),
            (#"{"modelID": "x"}"#, "not an import description"),
        ] {
            try Data(text.utf8).write(to: chosen)
            #expect {
                try InstrumentImportReview.checkDescription(chosen)
            } throws: { error in InstrumentImportReview.failureText(error).contains(said) }
        }
        try Data(count: 1_048_577).write(to: chosen)
        #expect {
            try InstrumentImportReview.checkDescription(chosen)
        } throws: { error in InstrumentImportReview.failureText(error).contains("not a tensor file") }
        try Data(#"{"kind": "nla"}"#.utf8).write(to: chosen)
        try InstrumentImportReview.checkDescription(chosen)
        #expect(throws: (any Error).self) {
            _ = try InstrumentImportReview.completion(result: .object(["kind": .string("jlens"), "message": .string("x")]))
        }
        #expect(InstrumentImportReview.assistantInstructions.contains("docs/NLA-INSTRUMENTS.md"))
    }
}
