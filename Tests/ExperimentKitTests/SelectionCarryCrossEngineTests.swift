import CryptoKit
import Foundation
import Testing

@testable import ExperimentKit

/// The Mac keeps a sweep's whole selection block (ninth review, B1).
///
/// The Python engine writes more into a recommended condition's `selection`
/// than this engine models: the answer counts, the marker that holds a winner
/// back, the judgment run that chose it. The Mac used to drop them, so it
/// called a Python-frozen reasoning study drifted, and any save of a draft
/// lost the evidence freeze decides on. Every manifest here comes from the
/// Python engine's own sweep and freeze (`Server/tests/selection_carry_driver.py`,
/// scripted replies, no model), and every Mac step is the command line's.
@Suite(.serialized) struct SelectionCarryCrossEngineTests {

    struct Built: Decodable {
        let sweepRun: String?
        let recommended: [String: String]
        let selections: [String: String]
    }
    struct Frozen: Decodable, Equatable {
        let status: String
        var forced: Bool?
        var gate: String?
    }
    struct Selections: Decodable { let selections: [String: String] }
    struct Epoch: Decodable {
        let refusal: String?
        let unverified: Bool
    }

    static let checkout = CodeResources.compiledCheckoutPath
    static let condition = "fear-recommended"

    private func python<T: Decodable>(_ arguments: [String], as type: T.Type) throws -> T {
        let server = Self.checkout.appending(component: "Server")
        let local = server.appending(path: ".venv.nosync/bin/python").path
        let interpreter =
            ProcessInfo.processInfo.environment["STEERLAB_TEST_PYTHON"]
            ?? (FileManager.default.isExecutableFile(atPath: local) ? local : "python3")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.currentDirectoryURL = server
        process.arguments =
            [interpreter, "-B", server.appending(path: "tests/selection_carry_driver.py").path]
            + arguments
        let log = FileManager.default.temporaryDirectory
            .appending(component: "selection-carry-\(UUID().uuidString).log")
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
        return try JSONDecoder().decode(type, from: Data(line.dropFirst("ANSWER ".count).utf8))
    }

    private func withWorkspace(
        _ kind: String, _ body: (URL, Built) async throws -> Void
    ) async throws {
        let base = FileManager.default.temporaryDirectory
            .appending(component: "selection-carry-\(UUID().uuidString)")
            .resolvingSymlinksInPath()
        defer { try? FileManager.default.removeItem(at: base) }
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        let root = base.appending(component: "workspace")
        let built = try python(["build", root.path, kind], as: Built.self)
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

    private func selections(_ root: URL) throws -> [String: String] {
        try python(["selections", root.path, "study"], as: Selections.self).selections
    }

    private func mac(_ arguments: [String]) async -> (exit: Int32, text: String) {
        let recorder = ExperimentCLIRecorder()
        let outcome = await ExperimentCLIRunner(sink: recorder.sink)
            .run(namespace: "experiment", arguments)
        return (outcome.exitCode, recorder.standardOutput + recorder.standardError
            + (outcome.failure.map { "\($0)" } ?? ""))
    }

    /// Replace `old` by `new`, once, in the study's manifest file.
    private func edit(_ old: String, _ new: String) throws {
        let url = ExperimentStore.manifestURL("study")
        let text = try String(contentsOf: url, encoding: .utf8)
        let found = try #require(text.range(of: old, options: .regularExpression), "no \(old)")
        try text.replacingCharacters(in: found, with: new)
            .write(to: url, atomically: true, encoding: .utf8)
    }

    /// 1 and 5: a legitimate winner, frozen by Python and untouched, verifies
    /// on the Mac; a changed strength or count in it does not.
    @Test(arguments: ["inline", "markers", "deferred", "control"])
    func aPythonFrozenStudyVerifiesHereAndAChangeDoesNot(_ kind: String) async throws {
        try await withWorkspace(kind) { root, _ in
            #expect(
                try python(["freeze", root.path, "study"], as: Frozen.self)
                    == Frozen(status: "frozen", forced: false, gate: nil))
            let url = ExperimentStore.manifestURL("study")
            let frozen = try Data(contentsOf: url)
            let clean = await mac(["verify", "study"])
            #expect(clean.exit == 0, "\(kind): \(clean.text)")

            var changes = [(#""alpha": 0\.2"#, #""alpha": 0.4"#)]
            if kind != "control" { changes.append((#""answered": 1"#, #""answered": 0"#)) }
            for (old, new) in changes {
                try edit(old, new)
                let changed = await mac(["verify", "study"])
                #expect(changed.exit != 0, "\(kind), \(new): \(changed.text)")
                #expect(changed.text.contains("conditions: differs"), "\(kind), \(new)")
                try frozen.write(to: url)
            }
        }
    }

    /// 2: a Mac edit of something else leaves every selection as Python wrote
    /// it, to the byte, and Python decides the freeze as before the edit.
    @Test(arguments: ["inline", "markers", "deferred", "marked", "control"])
    func aMacEditLeavesTheSelectionAndTheFreezeDecisionAlone(_ kind: String) async throws {
        try await withWorkspace(kind) { root, built in
            #expect(built.selections[Self.condition] != nil)
            let before = await mac(["verify", "study"])
            let edited = await mac(["set-sampling", "study", "--max-tokens", "256"])
            #expect(edited.exit == 0, "\(edited.text)")
            #expect(try selections(root) == built.selections)
            // The Mac's own reading of the draft is the same too.
            let after = await mac(["verify", "study"])
            #expect(after.text.contains("Freeze refuses it") == (kind == "marked"), "\(after.text)")
            #expect(before.text.contains("Freeze refuses it") == (kind == "marked"))
            let frozen = try python(["freeze", root.path, "study"], as: Frozen.self)
            #expect(
                frozen
                    == (kind == "marked"
                        ? Frozen(status: "refused", gate: "selectionEvidence")
                        : Frozen(status: "frozen", forced: false, gate: nil)),
                "\(kind)")
        }
    }

    /// 3: a winner adopted from the run's files into a draft without it, then
    /// saved and reopened, is the engine's block, key for key.
    @Test(arguments: ["inline", "markers", "control"])
    func anAdoptedSelectionIsTheEnginesOwn(_ kind: String) async throws {
        try await withWorkspace(kind) { root, built in
            let run = ExperimentStore.runsDirectory.appending(
                component: try #require(built.sweepRun))
            var draft = try ExperimentStore.load(name: "study")
            draft.conditions.removeAll { $0.name == Self.condition }
            try ExperimentStore.save(draft, mayClearArms: true)
            #expect(try selections(root).isEmpty)

            #expect(
                SweepConditionAdoption.adoptProjectedConditions(fromSweepRun: run)
                    == .adopted(experiment: "study", added: 1, alreadyPresent: 0))
            #expect(try selections(root) == built.recommended)
            #expect(try selections(root) == built.selections)
            let edited = await mac(["set-sampling", "study", "--max-tokens", "256"])
            #expect(edited.exit == 0, "\(edited.text)")
            #expect(try selections(root) == built.recommended)
            #expect(
                try python(["freeze", root.path, "study"], as: Frozen.self)
                    == Frozen(status: "frozen", forced: false, gate: nil))
            let verified = await mac(["verify", "study"])
            #expect(verified.exit == 0, "\(verified.text)")
        }
    }

    /// A Mac freeze keeps the whole block and covers it: untouched it
    /// verifies, and a changed count or judgment run in it does not.
    @Test func aMacFreezeCoversTheWholeSelection() async throws {
        try await withWorkspace("deferred") { root, built in
            // Forced: this workspace holds no evidence of a Mac's own. No
            // gate here is about the selection.
            let frozen = try ExperimentStore.freeze(name: "study", force: true)
            #expect(frozen.forcedGatesSkipped?.contains("selectionEvidence") != true)
            #expect(try selections(root) == built.selections)
            let clean = await mac(["verify", "study"])
            #expect(clean.exit == 0, "\(clean.text)")
            let url = ExperimentStore.manifestURL("study")
            let bytes = try Data(contentsOf: url)
            for (old, new) in [
                (#""answered" : 1"#, #""answered" : 0"#),
                (#"-sweep-judgment""#, #"-sweep-judgment-2""#),
            ] {
                try edit(old, new)
                let changed = await mac(["verify", "study"])
                #expect(changed.exit != 0, "\(new): \(changed.text)")
                #expect(changed.text.contains("changed after freeze"), "\(new)")
                try bytes.write(to: url)
            }
        }
    }

    /// 7: a held winner, and a sweep with no winner, adopt nothing and remove
    /// nothing; the notice names the run the condition in the draft came from.
    @Test func aHeldOrAbsentWinnerLeavesTheEarlierOneAndNamesItsRun() async throws {
        try await withWorkspace("inline") { root, built in
            let url = ExperimentStore.manifestURL("study")
            let before = try Data(contentsOf: url)
            let earlier = try #require(built.sweepRun)
            let entries: [(String, String)] = [
                ("20990102T000000000-exp-study-sweep",
                 try #require(built.recommended[Self.condition])
                    .replacingOccurrences(of: earlier, with: "20990102T000000000-exp-study-sweep")
                    .replacingOccurrences(
                        of: #""devAnswers""#, with: #""scoredBeforeAnswerRules":{"rows":2},"devAnswers""#)),
                ("20990103T000000000-exp-study-sweep", #""no cell beat the baseline""#),
            ]
            for (name, entry) in entries {
                let run = ExperimentStore.runsDirectory.appending(component: name)
                try FileManager.default.copyItem(
                    at: ExperimentStore.runsDirectory.appending(component: earlier), to: run)
                try Data("{\"fear\": \(entry)}".utf8).write(
                    to: run.appending(component: "recommendations.json"))
                let outcome = SweepConditionAdoption.adoptProjectedConditions(fromSweepRun: run)
                #expect(try Data(contentsOf: url) == before, "\(name) changed the draft")
                let notice = SweepConditionAdoption.notice(for: outcome)
                #expect(notice?.message.contains(earlier) == true, "\(name): \(outcome)")
                #expect(notice?.message.contains(Self.condition) == true)
                #expect(notice?.message.contains("taken out") != true)
            }
        }
    }

    // MARK: - A run's copy of the study

    /// The file with its selection objects cut out as text, in order. Both
    /// files are key-sorted and indented alike, so equal text is equal bytes.
    private func selectionTexts(_ url: URL) throws -> [String] {
        let lines = try String(contentsOf: url, encoding: .utf8).components(separatedBy: "\n")
        var blocks: [String] = []
        var open: (indent: Substring, lines: [String])?
        for line in lines {
            let indent = line.prefix { $0 == " " }
            if open == nil, line.dropFirst(indent.count).hasPrefix("\"selection\" : {") {
                open = (indent, [line])
            } else if open != nil {
                open?.lines.append(line)
                if indent == open?.indent {
                    blocks.append(open!.lines.joined(separator: "\n"))
                    open = nil
                }
            }
        }
        // The sweep's own settings hold a `selection` too, which is no winner.
        return blocks.filter { $0.contains("\"sweepRun\"") }
    }

    /// A Mac run made from a draft that holds a Python sweep's winner carries
    /// the study exactly as the draft does, so the Python engine, which
    /// compares the two as JSON text, takes the run as this study's. The
    /// draft here also holds explicit nulls and a top-level key only a newer
    /// engine knows. A later change to the draft is still a change.
    @Test(arguments: ["inline", "markers", "deferred", "marked", "control"])
    func aMacRunsCopyIsTheDraftAsPythonReadsIt(_ kind: String) async throws {
        try await withWorkspace(kind) { root, _ in
            // `control` is a key this build models; `laterEvidence` is not.
            let nulls = (try selections(root)[Self.condition]?.contains(#""control":"#) == true)
                ? "" : #""control": null, "#
            try edit(#""sweepRun":"#, nulls + #""laterEvidence": null, "sweepRun":"#)
            try edit(#""name": "study""#, #""name": "study", "laterSetting": {"one": 1, "none": null}"#)
            let written = try selections(root)
            #expect(written[Self.condition]?.contains("1.0") == true, "\(kind): nothing to respell")
            let edited = await mac(["set-sampling", "study", "--max-tokens", "256"])
            #expect(edited.exit == 0, "\(edited.text)")
            #expect(try selections(root) == written)

            let url = ExperimentStore.manifestURL("study")
            let draft = try ExperimentStore.load(name: "study")
            var runs = try ["sweep", "validate", "extract", "run"].map {
                try ExperimentTasks.makeRunDirectory(experiment: draft, task: $0)
            }
            runs.append(
                try StudyAnalysisWriter(workspaceRoot: root)
                    .write(StudyAnalysisArtifacts(), manifest: draft, task: .analyze))
            for run in runs {
                let copy = run.appending(component: "experiment.json")
                let texts = try selectionTexts(copy)
                #expect(texts.count == draft.conditions.filter { $0.selection != nil }.count)
                #expect(try texts == selectionTexts(url), "\(kind), \(run.lastPathComponent)")
                #expect(try Data(contentsOf: copy) == Data(contentsOf: url))
                let answer = try python(
                    ["epoch", root.path, run.lastPathComponent], as: Epoch.self)
                #expect(
                    answer.refusal == nil,
                    "\(kind), \(run.lastPathComponent): \(answer.refusal ?? "")")
                #expect(!answer.unverified)
            }

            try edit(#""maxTokens" : 256"#, #""maxTokens" : 257"#)
            let changed = try python(
                ["epoch", root.path, runs[0].lastPathComponent], as: Epoch.self)
            #expect(changed.refusal?.contains("maxTokens") == true, "\(changed)")
        }
    }

    // MARK: - Bytes that do not change

    /// A guard, true before the copy was written this way too: a study with
    /// no number the Python engine spells its own way gives a run the bytes
    /// the plain encoder gave it. The digest was taken on `eac259c3`.
    @Test func aRunsCopyOfAStudyWithNothingToCarryKeepsItsBytes() throws {
        let root = FileManager.default.temporaryDirectory
            .appending(component: "selection-copy-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        ExperimentRootOverrideLock.acquire()
        ExperimentStore.rootOverride = root
        defer {
            ExperimentStore.rootOverride = nil
            ExperimentRootOverrideLock.release()
        }
        let manifest = try ManifestFileDocument.manifest(from: Data(Self.modelled(one: "1").utf8))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let plain = try encoder.encode(manifest)
        for run in [
            try ExperimentTasks.makeRunDirectory(experiment: manifest, task: "sweep"),
            try StudyAnalysisWriter(workspaceRoot: root)
                .write(StudyAnalysisArtifacts(), manifest: manifest, task: .analyze),
        ] {
            let copy = try Data(contentsOf: run.appending(component: "experiment.json"))
            let digest = SHA256.hash(data: copy).map { String(format: "%02x", $0) }.joined()
            #expect(copy == plain)
            #expect(digest == "a707bc1fcad89ef40d597cc062ce513702f41e5d7830f3dd927c3088b033c794", "\(digest)")
        }
    }

    /// 6: a selection this build models completely, here a non-reasoning
    /// sweep's as a Mac save writes it, encodes to the bytes it did before the
    /// rest was carried. The digests were taken on `82b4b14d`.
    @Test func aSelectionWithNothingToCarryKeepsItsBytes() throws {
        for (label, spelled) in [("the Mac's", "1"), ("Python's", "1.0")] {
            let manifest = try JSONDecoder().decode(
                ExperimentManifest.self, from: Data(Self.modelled(one: spelled).utf8))
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            func digest(_ data: Data) -> String {
                SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            }
            let typed = digest(try encoder.encode(manifest))
            let file = digest(try ManifestFileDocument.data(manifest))
            let hash = ExperimentStore.manifestHash(manifest)
            #expect(typed == "b6490df14fb9980960a13f07369b23339b9ae963f3aeafa814460aa633b39bc7", "\(label): \(typed)")
            #expect(file == "a707bc1fcad89ef40d597cc062ce513702f41e5d7830f3dd927c3088b033c794", "\(label): \(file)")
            #expect(hash == "772e3e93dfe61598831a8c5da23cf187928efb3bdea12958d6e10111f75349fd", "\(label): \(hash)")
        }
    }

    static func modelled(one: String) -> String {
        """
        {"name": "bytes", "experimentDescription": "", "modelID": "test/model",
         "createdAt": "2026-12-21T00:00:00Z", "status": "draft", "concepts": [],
         "conditions": [{"name": "fear-recommended", "bandWidth": 1, "alphaInNormUnits": true,
          "slots": [{"concept": "fear", "layer": 2, "alpha": \(one)}],
          "selection": {"sweepRun": "20261221T000000000-exp-bytes-sweep",
           "criterion": {"constraints": {"capabilityTolerance": 0.15, "coherenceFloor": 0},
            "objective": {"metric": "markerDensity"}},
           "devMaxTokens": 16, "devPromptsHash": "d", "winningCell": {"alpha": \(one), "layer": 2},
           "control": {"type": "randomMatchedNorm", "metricValue": 0.1, "margin": 0.05},
           "metrics": {"batteryAccuracy": \(one), "distinct2": 0.96875, "markerDensity": 1e-05}}}]}
        """
    }
}
