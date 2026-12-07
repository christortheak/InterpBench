import CryptoKit
import Foundation
import MLXLMCommon
import SteeringKit
import Testing
import Tokenizers

@testable import ExperimentKit

/// A record names the thinking the model's input actually carried, in raw
/// completion too.
///
/// A raw completion bypasses the chat template. All it can say about
/// thinking is the soft switch appended to the text: ` /think` or
/// ` /no_think` on a model whose template has a thinking switch, and nothing
/// on a model without one. So an agent that declares a level (low, high) and
/// uses raw completion feeds the model the same tokens as one that declares
/// plain on, and its records must say on, never the level. In chat-template
/// mode the levels are different inputs, and the records name them.
///
/// Twin of `Server/tests/test_agent_effort_raw_completion.py`, which runs the
/// same rule through generation on a real small model. The Mac's generating
/// call sites need a loaded model, so here the rule, the text the run loop
/// builds, and the panel's per-turn decision are tested directly, and the
/// two record writers are held to the loop's own prompt mode by their source.
@Suite(.serialized) struct RawCompletionEffortTests {
    private typealias Fixtures = PlaygroundAgentEffortFixtures

    static let qwen = "Qwen/Qwen3.8-27B"
    static let plain = "org/tiny"
    static let revision = String(repeating: "a", count: 40)
    static let agentPath = "runs/model-variants/seat-agent/model-variant.json"

    /// A probed record for a template that reads every level.
    static var graded: ModelCapabilities {
        let qwen = ModelCapabilities.heuristicView(modelID: Self.qwen, revision: nil)
        return ModelCapabilities(
            modelID: qwen.modelID, revision: nil, source: .probe, systemRole: qwen.systemRole,
            foldSeparator: qwen.foldSeparator, thinkingSwitch: qwen.thinkingSwitch,
            thinkOpenInPrompt: qwen.thinkOpenInPrompt, effortVariableRead: true,
            effortLevels: [
                "low": .accepted, "medium": .accepted, "high": .accepted, "xhigh": .accepted,
            ],
            thinkTokens: qwen.thinkTokens, architecture: nil, templateSha256: nil,
            tokenizerConfigSha256: nil)
    }

    private func withWorkspace<T>(_ body: (URL) async throws -> T) async throws -> T {
        ExperimentRootOverrideLock.acquire()
        let temp = FileManager.default.temporaryDirectory
            .resolvingSymlinksInPath()
            .appending(component: "raw-effort-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        let previous = WorkspaceRoot.programmaticOverride
        WorkspaceRoot.programmaticOverride = temp
        ExperimentStore.rootOverride = temp
        defer {
            ExperimentStore.rootOverride = nil
            WorkspaceRoot.programmaticOverride = previous
            try? FileManager.default.removeItem(at: temp)
            ExperimentRootOverrideLock.release()
        }
        return try await body(temp)
    }

    private func sha(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// Writes an agent file by hand at `path`; its digest and decoded form.
    @discardableResult
    private func writeAgent(
        _ root: URL, _ fields: [String: Any], name: String = "seat-agent",
        path: String = agentPath
    ) throws -> (sha256: String, artifact: ModelVariantArtifact) {
        var document: [String: Any] = [
            "schemaVersion": 1, "name": name, "baseModelID": Self.qwen,
            "baseRevision": Self.revision, "alphaInNormUnits": true,
            "createdAt": "2026-11-08T00:00:00Z",
        ]
        for (key, value) in fields { document[key] = value }
        let url = root.appending(path: path)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let data = try JSONSerialization.data(withJSONObject: document)
        try data.write(to: url)
        return (sha(data), try JSONDecoder().decode(ModelVariantArtifact.self, from: data))
    }

    private func decode(_ fields: [String: Any]) throws -> ModelVariantArtifact {
        var full: [String: Any] = ["name": "a", "baseModelID": Self.qwen]
        for (key, value) in fields { full[key] = value }
        return try JSONDecoder().decode(
            ModelVariantArtifact.self, from: JSONSerialization.data(withJSONObject: full))
    }

    /// The text the run loop builds for a raw completion at `effort`
    /// (`ExperimentTasks.userInput`, what generation tokenizes).
    private func rawText(_ effort: ReasoningEffort, model: String = qwen) throws -> String {
        let input = ExperimentTasks.userInput(
            prompt: "Decide.", modelID: model, promptMode: .rawCompletion,
            systemPrompt: nil, qwenThinkingEnabled: effort.isOn, reasoningEffort: effort)
        guard case .text(let text) = input.prompt else {
            Issue.record("a raw completion is plain text")
            return ""
        }
        return text
    }

    // MARK: - The renderer, and the one rule that reads it

    /// What the stamp must agree with: the text the raw renderer itself
    /// produces, and its tokens.
    @Test func aRawCompletionCarriesTheSoftSwitchAndNoLevel() async throws {
        let tokenizer = try await Fixtures.effortTokenizer()
        #expect(try rawText(.off) == "Decide. /no_think")
        let on = try rawText(.on)
        #expect(on == "Decide. /think")
        for level in ReasoningEffort.allCases where level.isLevel {
            #expect(try rawText(level) == on)
            #expect(tokenizer.encode(text: try rawText(level)) == tokenizer.encode(text: on))
        }
        #expect(tokenizer.encode(text: try rawText(.off)) != tokenizer.encode(text: on))
        // A model with no thinking switch gets no suffix, whatever is declared.
        for effort in ReasoningEffort.allCases {
            #expect(try rawText(effort, model: Self.plain) == "Decide.")
        }
        // The positive control: the chat template writes each level
        // differently, so the levels are different inputs there.
        let low = try Fixtures.render(tokenizer, thinking: true, effort: .low)
        let high = try Fixtures.render(tokenizer, thinking: true, effort: .high)
        #expect(low.text.hasPrefix("effort=low thinking=on"))
        #expect(high.text.hasPrefix("effort=high thinking=on"))
        #expect(low.ids != high.ids)
    }

    @Test func theStampFollowsTheRendererThatProducedTheInput() {
        for effort in ReasoningEffort.allCases {
            // Raw completion: on or off, as the appended switch says.
            #expect(
                ModelVariantArtifact.renderedReasoningEffort(
                    effort, modelID: Self.qwen, promptMode: .rawCompletion,
                    capabilities: Self.graded) == (effort.isOn ? .on : .off),
                "raw completion, \(effort.rawValue)")
            // Chat template: unchanged, the level itself where it is read.
            #expect(
                ModelVariantArtifact.renderedReasoningEffort(
                    effort, modelID: Self.qwen, promptMode: .chatAssistant,
                    capabilities: Self.graded) == effort,
                "chat template, \(effort.rawValue)")
            // No thinking switch: nothing of the effort reaches the input in
            // either mode.
            for mode in ExperimentManifest.PromptMode.allCases {
                #expect(
                    ModelVariantArtifact.renderedReasoningEffort(
                        effort, modelID: Self.plain, promptMode: mode) == .off,
                    "no thinking switch, \(mode.rawValue), \(effort.rawValue)")
            }
        }
    }

    // MARK: - The two record writers

    /// The study's two record writers and the panel's turn loop need a loaded
    /// model to run. Their source is held to one rule instead: each stamp is
    /// read with the prompt mode the same loop hands generation, never a
    /// second derivation.
    @Test func everyStampReadsTheModeItsLoopRendersWith() throws {
        func lines(_ path: String) throws -> [String] {
            try String(
                contentsOf: CodeResources.compiledCheckoutPath.appending(path: path),
                encoding: .utf8
            ).components(separatedBy: "\n")
        }
        func following(_ needle: String, in lines: [String], reach: Int) -> [String] {
            lines.indices.filter { lines[$0].contains(needle) }.map {
                lines[$0..<min(lines.count, $0 + 1 + reach)].joined(separator: "\n")
            }
        }
        // The choice record and the sampled record of an agent arm.
        let tasks = try lines("Sources/ExperimentKit/ExperimentTasks.swift")
        let stamps = following("ModelVariantArtifact.renderedReasoningEffort(", in: tasks, reach: 3)
        #expect(stamps.count == 2)
        for stamp in stamps {
            #expect(stamp.contains("promptMode: promptMode)"), "\(stamp)")
        }
        // The loop's one `promptMode` is the agent's own, else the study's.
        #expect(following("let promptMode = condition.variant", in: tasks, reach: 2).count == 1)
        // The panel: the turn's reasoning is decided with the seat's mode, as
        // `runtimeSettings` resolved it, and the stamp reads that mode.
        let panel = try lines("Sources/ExperimentKit/MultiAgent/MultiAgentRunner.swift")
        let decided = following("let reasoning = try turnReasoning(", in: panel, reach: 4)
        #expect(decided.count == 1)
        #expect(decided.first?.contains("promptMode: promptMode,") == true)
        let recorded = following(
            "ModelVariantArtifact.renderedReasoningEffort(", in: panel, reach: 1)
        #expect(recorded.count == 1)
        #expect(recorded.first?.contains("promptMode: promptMode)") == true)
    }

    // MARK: - A panel seat

    @Test func aRawPanelSeatRecordsOnForEveryLevel() async throws {
        try await withWorkspace { root in
            let seat = MultiAgentScenario.Agent(
                id: "a", name: "Ava", baseModelID: Self.qwen,
                variantArtifactPath: Self.agentPath)
            let table: [(String, ReasoningEffort, ReasoningEffort)] = [
                ("low", .on, .low), ("medium", .on, .medium), ("xhigh", .on, .xhigh),
                ("on", .on, .on), ("off", .off, .off),
            ]
            for (declared, raw, chat) in table {
                for (mode, expected) in [("rawCompletion", raw), ("chatAssistant", chat)] {
                    try writeAgent(root, ["promptMode": mode, "reasoningEffort": declared])
                    // The mode the turn loop renders with, as it resolves it.
                    let rendersWith = try MultiAgentRunner.runtimeSettings(for: seat).promptMode
                    #expect(rendersWith.rawValue == mode)
                    let reasoning = try MultiAgentRunner.turnReasoning(
                        for: seat, modelID: Self.qwen, revision: Self.revision,
                        promptMode: rendersWith, studyEffort: .off, studyBudget: nil)
                    // The seat still thinks at its own level; only what the
                    // record says of the input changes.
                    #expect(reasoning.effort.rawValue == declared)
                    #expect(reasoning.recorded == expected, "\(mode), \(declared)")
                }
            }
        }
    }

    // MARK: - Said before the queue

    /// The sentence both engines say (server twin:
    /// `agent_identity.raw_completion_level_note`, pinned by
    /// `test_agent_effort_raw_completion.py`).
    static let armNote =
        "agent arm 'arm': this agent uses raw completion, which can only switch thinking "
        + "on or off, so its level low runs as on, and its records say on."

    @Test func aRawAgentThatDeclaresALevelIsNoted() throws {
        let table: [([String: Any], String?)] = [
            (["promptMode": "rawCompletion", "reasoningEffort": "low"], "low"),
            (["promptMode": "rawCompletion", "reasoningEffort": "xhigh",
              "qwenThinkingEnabled": true], "xhigh"),
            // Plain on and off are what a raw completion can say.
            (["promptMode": "rawCompletion", "reasoningEffort": "on"], nil),
            (["promptMode": "rawCompletion", "reasoningEffort": "off"], nil),
            // The thinking switch alone declares no level.
            (["promptMode": "rawCompletion", "qwenThinkingEnabled": true], nil),
            // The chat template carries a level.
            (["promptMode": "chatAssistant", "reasoningEffort": "low"], nil),
            (["reasoningEffort": "low"], nil),
        ]
        for (fields, level) in table {
            let note = try decode(fields).rawCompletionLevelNote(label: "agent arm 'arm'")
            #expect(
                note == level.map {
                    Self.armNote.replacingOccurrences(of: "level low", with: "level \($0)")
                }, "\(fields)")
        }
    }

    private func codes(_ outcome: ExperimentCLIOutcome, _ code: CLIAdvisory) -> [String] {
        (outcome.envelope.advisories ?? []).filter { $0.code == code.rawValue }.map(\.detail)
    }

    /// A draft agent-comparison study whose one arm is the agent file with
    /// `fields`, saved in the workspace.
    private func studyWithArm(_ root: URL, _ fields: [String: Any]) throws -> ExperimentManifest {
        var manifest = try ExperimentStore.create(
            name: "study", description: "", modelID: Self.qwen, modelRevision: Self.revision)
        manifest.studyType = "agentComparison"
        let items = Data(#"{"id": "p0", "prompt": "Decide the case."}"#.utf8 + [0x0A])
        let itemsURL = root.appending(path: "prompts/tasks/items.jsonl")
        try FileManager.default.createDirectory(
            at: itemsURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try items.write(to: itemsURL)
        manifest.taskPromptsFile = "prompts/tasks/items.jsonl"
        manifest.taskPromptsHash = sha(items)
        let path = "runs/model-variants/arm/model-variant.json"
        let file = try writeAgent(root, fields, name: "arm", path: path)
        manifest.variantConditions = [.init(
            name: "arm", artifactPath: path, artifactHash: file.sha256, artifact: file.artifact)]
        try ExperimentStore.save(manifest)
        return try ExperimentStore.load(name: "study")
    }

    @Test func verifySaysARawAgentArmsLevelRunsAsOn() async throws {
        try await withWorkspace { root in
            let manifest = try studyWithArm(
                root, ["promptMode": "rawCompletion", "reasoningEffort": "low"])
            #expect(ModelVariantArtifact.manifestRawCompletionLevelNotes(
                manifest, workspaceRoot: root) == [Self.armNote])
            // An advisory, never a refusal: the arm breaks no rule.
            #expect(ModelVariantArtifact.manifestArmProblems(manifest, workspaceRoot: root).isEmpty)
            let verified = await ExperimentCLIRunner(sink: .discarding).run(
                namespace: "experiment", ["verify", "study", "--json"])
            #expect(verified.exitCode == 0, "\(verified.envelope.message)")
            #expect(verified.envelope.result?["violations"] == .array([]))
            #expect(codes(verified, .agentLevelRunsAsOn) == [Self.armNote])
        }
    }

    @Test func verifySaysNothingOfAChatTemplateAgentArm() async throws {
        try await withWorkspace { root in
            let manifest = try studyWithArm(
                root, ["promptMode": "chatAssistant", "reasoningEffort": "low"])
            #expect(ModelVariantArtifact.manifestRawCompletionLevelNotes(
                manifest, workspaceRoot: root).isEmpty)
            let verified = await ExperimentCLIRunner(sink: .discarding).run(
                namespace: "experiment", ["verify", "study", "--json"])
            #expect(verified.exitCode == 0, "\(verified.envelope.message)")
            #expect(codes(verified, .agentLevelRunsAsOn).isEmpty)
        }
    }

    @Test func aRawSeatAgentsLevelIsNotedForThePinnedPanelOnly() async throws {
        try await withWorkspace { root in
            try writeAgent(root, ["promptMode": "rawCompletion", "reasoningEffort": "medium"])
            let scenario = MultiAgentScenario(
                name: "p", baseModelID: Self.qwen,
                agents: [
                    .init(id: "a", name: "Ava", baseModelID: Self.qwen,
                          variantArtifactPath: Self.agentPath),
                    .init(id: "b", name: "Ben", baseModelID: Self.qwen),
                ],
                turns: [
                    .init(id: "t1", title: "Ava speaks", speakerAgentID: "a",
                          promptTemplate: "Speak.", outputLabel: "ava1"),
                ])
            let url = root.appending(path: "prompts/panels/p.json")
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            let bytes = try JSONEncoder().encode(scenario)
            try bytes.write(to: url)
            var manifest = ExperimentManifest(name: "study", description: "", modelID: Self.qwen)
            manifest.studyKind = .multiAgent
            manifest.multiAgentScenarioPath = "prompts/panels/p.json"
            manifest.multiAgentScenarioHash = sha(bytes)
            manifest.modelRevision = Self.revision
            let note = Self.armNote
                .replacingOccurrences(of: "agent arm 'arm'", with: "seat 'Ava'")
                .replacingOccurrences(of: "level low", with: "level medium")
            #expect(ModelVariantArtifact.manifestRawCompletionLevelNotes(
                manifest, workspaceRoot: root) == [note])
            // An advisory, never a refusal: the seat's agent breaks no rule.
            #expect(ModelVariantArtifact.manifestArmProblems(manifest, workspaceRoot: root).isEmpty)
            // A stale file at the pinned path says nothing of the study's seats.
            manifest.multiAgentScenarioHash = String(repeating: "0", count: 64)
            #expect(ModelVariantArtifact.manifestRawCompletionLevelNotes(
                manifest, workspaceRoot: root).isEmpty)
        }
    }
}
