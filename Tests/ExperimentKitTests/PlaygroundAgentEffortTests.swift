import Foundation
import MLXLMCommon
import Testing
import Tokenizers

@testable import ExperimentKit
@testable import SteeringKit

/// A saved agent's thinking level in the app's own playground chat.
///
/// An agent file may declare `reasoningEffort` (off, on, low, medium, high,
/// xhigh) beside the older thinking switch `qwenThinkingEnabled`. A study
/// reads the level (`ModelVariantArtifact.resolvedReasoningEffort`). The
/// playground copied only the switch into its controls, so an agent that
/// declares `low` chatted at the template's default effort, was sent to a
/// server without its level once anything was edited, and was saved back
/// without it.
///
/// The rule under test: the thinking switch keeps its meaning. Off is off.
/// On means "think at the loaded agent's own level": the agent's declared
/// level when it has one, and otherwise the switch's own meaning. An agent
/// that is off, at xhigh, or carries only the switch renders, sends, and
/// saves exactly as before.
enum PlaygroundAgentEffortFixtures {

    static let qwen = "Qwen/Qwen3-0.6B"

    /// An agent as its file states it: `level` nil is a file that carries
    /// only the thinking switch.
    static func agent(
        _ name: String, level: ReasoningEffort?, thinking: Bool = true,
        base: String = qwen
    ) -> ModelVariantArtifact {
        ModelVariantArtifact(
            name: name,
            baseModelID: base,
            alphaInNormUnits: true,
            promptMode: "chatAssistant",
            qwenThinkingEnabled: thinking,
            temperature: 0,
            systemPrompt: "",
            reasoningEffort: level)
    }

    static func record(_ artifact: ModelVariantArtifact) -> ModelVariantRecord {
        ModelVariantRecord(
            url: URL(filePath: "/tmp/\(artifact.name)/model-variant.json"),
            artifact: artifact)
    }

    static func json(_ artifact: ModelVariantArtifact) throws -> [String: Any] {
        try #require(
            JSONSerialization.jsonObject(
                with: JSONEncoder().encode(artifact)) as? [String: Any])
    }

    /// The synthetic model folder whose chat template writes the effort it
    /// was rendered with as the first line of the prompt
    /// (`Tests/Fixtures/chat-templates/effort-level`).
    static func effortTokenizer() async throws -> any Tokenizers.Tokenizer {
        let folder = URL(filePath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appending(components: "Fixtures", "chat-templates", "effort-level")
        return try await AutoTokenizer.from(modelFolder: folder)
    }

    /// One chat turn rendered by the study's renderer, exactly as the run
    /// loop renders it: `ExperimentTasks.userInput`, the message generator,
    /// and the tokenizer's chat template with the input's own context.
    static func render(
        _ tokenizer: any Tokenizers.Tokenizer, thinking: Bool,
        effort: ReasoningEffort?
    ) throws -> (ids: [Int], text: String) {
        let input = ExperimentTasks.userInput(
            prompt: "Decide.", modelID: qwen, promptMode: .chatAssistant,
            systemPrompt: nil, qwenThinkingEnabled: thinking,
            reasoningEffort: effort)
        let ids = try tokenizer.applyChatTemplate(
            messages: DefaultMessageGenerator().generate(from: input),
            tools: input.tools, additionalContext: input.additionalContext)
        return (ids, tokenizer.decode(tokens: ids, skipSpecialTokens: false))
    }
}

// MARK: - The rule

@Suite struct PlaygroundEffortRuleTests {

    private typealias Fixtures = PlaygroundAgentEffortFixtures

    /// The whole table: switch, the loaded agent's level, the effort the
    /// chat renders at, and the level a saved agent states.
    @Test func theSwitchAndTheAgentsLevelDecideTheEffort() {
        let table: [(Bool, ReasoningEffort?, ReasoningEffort, ReasoningEffort?)] = [
            // Off is off, whatever the agent declares.
            (false, nil, .off, nil),
            (false, .off, .off, nil),
            (false, .on, .off, nil),
            (false, .low, .off, nil),
            (false, .medium, .off, nil),
            (false, .high, .off, nil),
            (false, .xhigh, .off, nil),
            // On with no level to read: the switch's own meaning.
            (true, nil, .xhigh, nil),
            (true, .off, .xhigh, nil),
            // On with a level that thinks: that level.
            (true, .on, .on, .on),
            (true, .low, .low, .low),
            (true, .medium, .medium, .medium),
            (true, .high, .high, .high),
            (true, .xhigh, .xhigh, .xhigh),
        ]
        for (thinking, level, effort, stated) in table {
            #expect(
                ReasoningEffort.playground(thinkingEnabled: thinking, agentLevel: level)
                    == effort,
                "switch \(thinking), agent level \(String(describing: level))")
            #expect(
                ReasoningEffort.playgroundLevel(thinkingEnabled: thinking, agentLevel: level)
                    == stated,
                "switch \(thinking), agent level \(String(describing: level))")
        }
        // With no level, the rule IS the legacy reading of the switch.
        for thinking in [false, true] {
            #expect(
                ReasoningEffort.playground(thinkingEnabled: thinking, agentLevel: nil)
                    == ReasoningEffort.legacy(qwenThinkingEnabled: thinking))
        }
    }

    /// An agent just loaded (its switch and its level copied into the
    /// controls) chats at the level a study runs it at, for every kind of
    /// agent file.
    @Test func aLoadedAgentChatsAtTheLevelAStudyRunsItAt() {
        var agents = ReasoningEffort.allCases.map {
            Fixtures.agent("declared-\($0.rawValue)", level: $0)
        }
        agents.append(Fixtures.agent("switch-on", level: nil, thinking: true))
        agents.append(Fixtures.agent("switch-off", level: nil, thinking: false))
        for agent in agents {
            #expect(
                ReasoningEffort.playground(
                    thinkingEnabled: agent.qwenThinkingEnabled,
                    agentLevel: agent.declaredReasoningEffort)
                    == agent.resolvedReasoningEffort,
                "\(agent.name)")
        }
    }

    @Test func theHelpTextNamesTheLevelOnlyForAnAgentThatDeclaresOne() {
        let plain = ChatService.thinkingSwitchHelp(agentLevel: nil)
        #expect(
            plain == "a Qwen-only chat-template option; studies default to "
                + "no-think. Toggling this resets the chat, because the "
                + "rendered prompt format changes")
        #expect(ChatService.thinkingSwitchHelp(agentLevel: .off) == plain)
        let low = ChatService.thinkingSwitchHelp(agentLevel: .low)
        #expect(low.hasPrefix(plain))
        #expect(low.contains("thinks at the level 'low'"))
        #expect(
            ChatService.thinkingSwitchHelp(agentLevel: .on)
                .contains("the template's default level"))
    }
}

// MARK: - The inline spec and the edited-since-seeded comparison

@Suite struct PlaygroundEffortInlineSpecTests {

    private typealias Fixtures = PlaygroundAgentEffortFixtures

    private func state(
        thinking: Bool, level: ReasoningEffort?,
        slots: [InlineVariantComposer.Slot] = []
    ) -> InlineVariantComposer.ControlState {
        InlineVariantComposer.ControlState(
            baseModelID: Fixtures.qwen,
            slots: slots,
            promptMode: "chatAssistant",
            qwenThinkingEnabled: thinking,
            agentReasoningEffort: level)
    }

    private let slot = InlineVariantComposer.Slot(
        concept: "fear", vectorPath: "/srv/runs/fear/fear", layer: 3, alpha: 0.1)

    @Test func theComposedSpecStatesTheAgentsLevelWhileThinkingIsOn() throws {
        let spec = InlineVariantComposer.compose(state(thinking: true, level: .low))
        #expect(spec.reasoningEffort == "low")
        #expect(spec.qwenThinkingEnabled)
        #expect(spec.resolvedReasoningEffort == .low)
        let object = try Fixtures.json(spec)
        #expect(object["reasoningEffort"] as? String == "low")
        #expect(object["qwenThinkingEnabled"] as? Bool == true)
        // The two fields agree, so the file reads as one agent on both
        // engines (the Python reader refuses a file where they disagree).
        let decoded = try JSONDecoder().decode(
            ModelVariantArtifact.self, from: JSONEncoder().encode(spec))
        #expect(decoded == spec)
        #expect(decoded.fileProblem == nil)
    }

    @Test func switchedOffTheSpecIsOffInBothFields() throws {
        let spec = InlineVariantComposer.compose(state(thinking: false, level: .low))
        #expect(spec.reasoningEffort == nil)
        #expect(!spec.qwenThinkingEnabled)
        #expect(spec.resolvedReasoningEffort == .off)
        let object = try Fixtures.json(spec)
        #expect(object["reasoningEffort"] == nil)
        #expect(object["qwenThinkingEnabled"] as? Bool == false)
        let decoded = try JSONDecoder().decode(
            ModelVariantArtifact.self, from: JSONEncoder().encode(spec))
        #expect(decoded.fileProblem == nil)
    }

    /// No agent, or an agent whose file carries only the switch: the spec
    /// is the switch alone, the bytes it always was.
    @Test func withNoLevelTheSpecCarriesTheSwitchAlone() throws {
        for thinking in [false, true] {
            for level in [nil, ReasoningEffort.off] as [ReasoningEffort?] {
                let spec = InlineVariantComposer.compose(
                    state(thinking: thinking, level: level))
                // The spec as it was composed before the level existed.
                let before = ModelVariantArtifact(
                    name: "chat-inline", baseModelID: Fixtures.qwen,
                    bandWidth: 1, alphaInNormUnits: false,
                    promptMode: "chatAssistant", qwenThinkingEnabled: thinking,
                    temperature: 0, systemPrompt: "")
                var same = spec
                same.createdAt = before.createdAt
                #expect(same == before)
                #expect(try Fixtures.json(spec)["reasoningEffort"] == nil)
                #expect(spec.qwenThinkingEnabled == thinking)
            }
        }
    }

    @Test func aLevelThatCameFromTheAgentAndIsUnchangedIsNotAnEdit() {
        let seeded = state(thinking: true, level: .low, slots: [slot])
        // Untouched: the stored agent, by path and hash.
        #expect(
            InlineVariantComposer.disposition(
                storedVariantSelected: true, seeded: seeded, current: seeded)
                == .storedVariant)
        // Thinking switched off IS an edit, and the inline spec says off.
        var off = seeded
        off.qwenThinkingEnabled = false
        #expect(
            InlineVariantComposer.disposition(
                storedVariantSelected: true, seeded: seeded, current: off)
                == .inlineVariant)
        #expect(InlineVariantComposer.compose(off).resolvedReasoningEffort == .off)
        // Switched back on: the seeded agent again, at its own level.
        var backOn = off
        backOn.qwenThinkingEnabled = true
        #expect(backOn == seeded)
        #expect(
            InlineVariantComposer.disposition(
                storedVariantSelected: true, seeded: seeded, current: backOn)
                == .storedVariant)
        // Any other edit sends an inline spec that keeps the level.
        var edited = seeded
        edited.slots[0].alpha = 0.2
        #expect(
            InlineVariantComposer.disposition(
                storedVariantSelected: true, seeded: seeded, current: edited)
                == .inlineVariant)
        #expect(InlineVariantComposer.compose(edited).reasoningEffort == "low")
    }

    /// The plain generate wire carries only the thinking switch. An agent
    /// with nothing to arm but a level the switch cannot say is therefore
    /// sent as a spec; everything the switch can say stays a plain generate.
    @Test func aLevelTheSwitchCannotSayIsSentAsASpec() {
        func disposition(_ thinking: Bool, _ level: ReasoningEffort?)
            -> InlineVariantComposer.Disposition
        {
            let current = state(thinking: thinking, level: level)
            return InlineVariantComposer.disposition(
                storedVariantSelected: false, seeded: current, current: current)
        }
        for level in [ReasoningEffort.on, .low, .medium, .high] {
            #expect(disposition(true, level) == .inlineVariant, "\(level)")
            #expect(disposition(false, level) == .plainGenerate, "\(level)")
        }
        // What the switch says already: no level, off, and xhigh.
        for level in [nil, ReasoningEffort.off, .xhigh] as [ReasoningEffort?] {
            for thinking in [false, true] {
                #expect(
                    disposition(thinking, level) == .plainGenerate,
                    "\(String(describing: level)) \(thinking)")
            }
        }
    }

    @Test func aServerWorkspaceSaveKeepsTheLevel() throws {
        let captured = try #require(
            InlineVariantComposer.captureArtifact(
                state: state(thinking: true, level: .medium, slots: [slot]),
                name: "kept", loadedServerModelID: nil))
        #expect(captured.reasoningEffort == "medium")
        #expect(captured.qwenThinkingEnabled)
        let off = try #require(
            InlineVariantComposer.captureArtifact(
                state: state(thinking: false, level: .medium, slots: [slot]),
                name: "off", loadedServerModelID: nil))
        #expect(off.reasoningEffort == nil)
        #expect(!off.qwenThinkingEnabled)
    }
}

// MARK: - The chat service: load, render, send, clear

@MainActor
@Suite struct PlaygroundEffortChatServiceTests {

    private typealias Fixtures = PlaygroundAgentEffortFixtures

    private func freshDefaults(_ name: String) throws -> UserDefaults {
        let suite = "steerlab.tests.playground-agent-effort.\(name)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defaults.removePersistentDomain(forName: suite)
        return defaults
    }

    private func localService(_ name: String) throws -> ChatService {
        ChatService(cluster: clusterStore(defaults: try freshDefaults(name)))
    }

    private func serverService(_ name: String) throws -> ChatService {
        let store = clusterStore(defaults: try freshDefaults(name))
        let entry = store.addServer(name: "stub", urlString: "http://127.0.0.1:9")
        store.activeWorkspace = .server(entry.id)
        store.remoteState = RemoteState(
            models: [Fixtures.qwen], loadedModel: nil, loadedRevision: nil,
            device: nil, isBusy: false, loadedModels: [], jobs: [])
        return ChatService(cluster: store)
    }

    // MARK: Local (MLX) chat

    /// THE defect. A `low` agent's local chat is rendered at `low`: the
    /// chat session's template context, and every standalone render, through
    /// the renderer a study uses. The switch alone rendered it at the
    /// template's default.
    @Test func aLowAgentsLocalChatRendersAtLow() async throws {
        let service = try localService("local-low")
        service.applyModelVariantControls(
            Fixtures.record(Fixtures.agent("low-agent", level: .low)))

        #expect(service.qwenThinkingEnabled)
        #expect(service.agentReasoningEffort == .low)
        #expect(service.chatReasoningEffort == .low)
        #expect(service.chatTemplateContext?["enable_thinking"] as? Bool == true)
        #expect(service.chatTemplateContext?["reasoning_effort"] as? String == "low")

        let tokenizer = try await Fixtures.effortTokenizer()
        let chat = try Fixtures.render(
            tokenizer, thinking: service.qwenThinkingEnabled,
            effort: service.chatReasoningEffort)
        let switchOnly = try Fixtures.render(
            tokenizer, thinking: service.qwenThinkingEnabled, effort: nil)
        #expect(chat.text.hasPrefix("effort=low thinking=on\n"), "\(chat.text)")
        #expect(switchOnly.text.hasPrefix("effort=xhigh thinking=on\n"))
        #expect(chat.ids != switchOnly.ids)

        // The assistant-prefix continuation renders at the same level.
        let turns = [
            ExperimentTasks.ChatTurn(role: .user, text: "Decide."),
            ExperimentTasks.ChatTurn(role: .assistant, text: "The court", seeded: true),
        ]
        let continued = try ExperimentTasks.continuationRender(
            tokenizer: tokenizer, turns: turns, modelID: Fixtures.qwen,
            systemPrompt: nil, qwenThinkingEnabled: service.qwenThinkingEnabled,
            reasoningEffort: service.chatReasoningEffort)
        let continuedSwitchOnly = try ExperimentTasks.continuationRender(
            tokenizer: tokenizer, turns: turns, modelID: Fixtures.qwen,
            systemPrompt: nil, qwenThinkingEnabled: service.qwenThinkingEnabled)
        #expect(continued.text.hasPrefix("effort=low thinking=on\n"), "\(continued.text)")
        #expect(continued.text.hasSuffix("The court"))
        #expect(continuedSwitchOnly.text.hasPrefix("effort=xhigh thinking=on\n"))
        #expect(continued.tokenIDs != continuedSwitchOnly.tokenIDs)

        // Off is off: the agent's level does not apply.
        service.qwenThinkingEnabled = false
        #expect(service.chatReasoningEffort == .off)
        #expect(service.chatTemplateContext?["enable_thinking"] as? Bool == false)
        #expect(service.chatTemplateContext?["reasoning_effort"] == nil)
        // On again: the agent's own level, not the template's default.
        service.qwenThinkingEnabled = true
        #expect(service.chatReasoningEffort == .low)
    }

    /// Off, xhigh, and switch-only agents render byte for byte as the switch
    /// alone rendered them.
    @Test func offXhighAndSwitchOnlyAgentsRenderAsBefore() async throws {
        let tokenizer = try await Fixtures.effortTokenizer()
        let agents = [
            Fixtures.agent("switch-on", level: nil, thinking: true),
            Fixtures.agent("switch-off", level: nil, thinking: false),
            Fixtures.agent("declared-xhigh", level: .xhigh),
            Fixtures.agent("declared-off", level: .off),
        ]
        let turns = [
            ExperimentTasks.ChatTurn(role: .user, text: "Decide."),
            ExperimentTasks.ChatTurn(role: .assistant, text: "The court", seeded: true),
        ]
        for agent in agents {
            let service = try localService("local-\(agent.name)")
            service.applyModelVariantControls(Fixtures.record(agent))
            let thinking = agent.qwenThinkingEnabled
            #expect(service.qwenThinkingEnabled == thinking, "\(agent.name)")
            #expect(
                service.chatReasoningEffort
                    == ReasoningEffort.legacy(qwenThinkingEnabled: thinking),
                "\(agent.name)")
            let before = try Fixtures.render(tokenizer, thinking: thinking, effort: nil)
            let now = try Fixtures.render(
                tokenizer, thinking: service.qwenThinkingEnabled,
                effort: service.chatReasoningEffort)
            #expect(now.ids == before.ids, "\(agent.name)")
            #expect(now.text == before.text, "\(agent.name)")
            // The session's template context is the switch's own.
            let context = service.chatTemplateContext
            let legacy = PromptRendering.qwenContext(
                modelID: Fixtures.qwen, qwenThinkingEnabled: thinking)
            #expect(context?["enable_thinking"] as? Bool == legacy?["enable_thinking"] as? Bool)
            #expect(
                context?["reasoning_effort"] as? String
                    == legacy?["reasoning_effort"] as? String)
            #expect(context?.count == legacy?.count)
            let continuedBefore = try ExperimentTasks.continuationRender(
                tokenizer: tokenizer, turns: turns, modelID: Fixtures.qwen,
                systemPrompt: nil, qwenThinkingEnabled: thinking)
            let continuedNow = try ExperimentTasks.continuationRender(
                tokenizer: tokenizer, turns: turns, modelID: Fixtures.qwen,
                systemPrompt: nil, qwenThinkingEnabled: service.qwenThinkingEnabled,
                reasoningEffort: service.chatReasoningEffort)
            #expect(continuedNow.tokenIDs == continuedBefore.tokenIDs, "\(agent.name)")
        }
        // No agent loaded at all: the switch's own meaning.
        let bare = try localService("local-bare")
        #expect(bare.agentReasoningEffort == nil)
        #expect(bare.chatReasoningEffort == .off)
        bare.qwenThinkingEnabled = true
        #expect(bare.chatReasoningEffort == .xhigh)
    }

    /// Clearing the agent clears its level, and the chat resets when that
    /// changes what is rendered (as it does when the switch is toggled).
    @Test func clearingTheLocalAgentClearsItsLevel() async throws {
        let service = try localService("local-clear")
        let record = Fixtures.record(Fixtures.agent("low-agent", level: .low))
        service.applyModelVariantToSteering(record)
        service.applyModelVariantControls(record)
        #expect(service.chatReasoningEffort == .low)
        service.transcript = [ChatService.ChatMessage(role: .user, text: "hello")]

        await service.selectPlaygroundAgent(nil)

        #expect(service.playgroundAgentSelection == nil)
        #expect(service.agentReasoningEffort == nil)
        #expect(service.qwenThinkingEnabled)
        #expect(service.chatReasoningEffort == .xhigh)
        #expect(service.transcript.isEmpty)

        // With thinking off the level changes nothing rendered: no reset.
        service.applyModelVariantToSteering(record)
        service.applyModelVariantControls(record)
        service.qwenThinkingEnabled = false
        service.transcript = [ChatService.ChatMessage(role: .user, text: "hello")]
        await service.selectPlaygroundAgent(nil)
        #expect(service.agentReasoningEffort == nil)
        #expect(service.transcript.count == 1)
    }

    // MARK: Server workspace

    /// A local definition seeded in a server workspace carries its level in
    /// the control state, so the inline spec every send composes states it.
    @Test func aSeededDefinitionsLevelRidesTheInlineSpec() async throws {
        let service = try serverService("server-low")
        service.applyLocalDefinitionToServerSteering(
            Fixtures.record(Fixtures.agent("low-agent", level: .low)))

        #expect(service.agentReasoningEffort == .low)
        #expect(service.chatReasoningEffort == .low)
        let seeded = service.serverControlState()
        #expect(seeded.agentReasoningEffort == .low)
        #expect(seeded.statedReasoningEffort == .low)
        // Nothing to arm but the level: still a spec, never a plain generate
        // (which would chat at the template's default).
        #expect(
            InlineVariantComposer.disposition(
                storedVariantSelected: false, seeded: seeded, current: seeded)
                == .inlineVariant)
        let spec = InlineVariantComposer.compose(seeded)
        #expect(spec.reasoningEffort == "low")
        #expect(spec.qwenThinkingEnabled)

        // Thinking switched off: an edit, and the spec is off in both fields.
        service.qwenThinkingEnabled = false
        let off = service.serverControlState()
        #expect(off != seeded)
        #expect(InlineVariantComposer.compose(off).reasoningEffort == nil)
        #expect(!InlineVariantComposer.compose(off).qwenThinkingEnabled)
        service.qwenThinkingEnabled = true
        #expect(service.serverControlState() == seeded)

        // Picker to None: the level leaves with the agent.
        await service.selectPlaygroundAgent(nil)
        #expect(service.agentReasoningEffort == nil)
        #expect(service.serverControlState().agentReasoningEffort == nil)
        #expect(service.chatReasoningEffort == .xhigh)
    }

    @Test func aSwitchOnlyDefinitionSeedsNoLevel() throws {
        for thinking in [false, true] {
            let service = try serverService("server-switch-\(thinking)")
            service.applyLocalDefinitionToServerSteering(
                Fixtures.record(
                    Fixtures.agent("switch-agent", level: nil, thinking: thinking)))
            #expect(service.qwenThinkingEnabled == thinking)
            #expect(service.agentReasoningEffort == nil)
            let state = service.serverControlState()
            #expect(state.agentReasoningEffort == nil)
            #expect(InlineVariantComposer.compose(state).reasoningEffort == nil)
            #expect(InlineVariantComposer.compose(state).qwenThinkingEnabled == thinking)
            #expect(
                InlineVariantComposer.disposition(
                    storedVariantSelected: false, seeded: state, current: state)
                    == .plainGenerate)
        }
    }

    /// Each kind of workspace loads its own agent: a level loaded in the
    /// local workspace does not ride a send to a server.
    @Test func aLocalAgentsLevelDoesNotRideAServerSend() throws {
        let store = clusterStore(defaults: try freshDefaults("cross-workspace"))
        let service = ChatService(cluster: store)
        service.applyModelVariantControls(
            Fixtures.record(Fixtures.agent("low-agent", level: .low)))
        #expect(service.chatReasoningEffort == .low)

        let entry = store.addServer(name: "stub", urlString: "http://127.0.0.1:9")
        store.activeWorkspace = .server(entry.id)
        #expect(service.agentReasoningEffort == nil)
        #expect(service.serverControlState().agentReasoningEffort == nil)
        #expect(!service.serverControlState().needsVariantSpec)

        store.activeWorkspace = .local
        #expect(service.agentReasoningEffort == .low)
    }
}

// MARK: - Saving an agent from the playground

extension ExperimentStoreTests {

    /// The playground's Save Agent, in the local workspace: an agent loaded
    /// at `low` and saved again stays `low`; switched off it saves as off in
    /// both fields; an agent whose file carries only the switch saves the
    /// switch alone.
    @MainActor
    @Test func savingFromThePlaygroundKeepsTheLoadedAgentsLevel() async throws {
        typealias Fixtures = PlaygroundAgentEffortFixtures
        let raw = FileManager.default.temporaryDirectory
            .appending(component: "playground-effort-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: raw, withIntermediateDirectories: true)
        let temp = raw.resolvingSymlinksInPath()
        ExperimentRootOverrideLock.acquire()
        WorkspaceRoot.programmaticOverride = temp
        defer {
            WorkspaceRoot.programmaticOverride = nil
            ExperimentRootOverrideLock.release()
            try? FileManager.default.removeItem(at: temp)
        }
        let suite = "steerlab.tests.playground-agent-effort.save"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defaults.removePersistentDomain(forName: suite)
        let service = ChatService(cluster: clusterStore(defaults: defaults))

        func save(_ name: String) async throws -> (ModelVariantArtifact, [String: Any]) {
            service.fineTuning.variantName = name
            await service.fineTuning.captureVariant()
            let record = try #require(
                service.fineTuning.variants.first { $0.artifact.name == name },
                "\(name) was not saved")
            let object = try #require(
                JSONSerialization.jsonObject(
                    with: Data(contentsOf: record.url)) as? [String: Any])
            return (record.artifact, object)
        }

        // Loaded at low, saved again: low, in the file's own bytes.
        service.applyModelVariantControls(
            Fixtures.record(Fixtures.agent("low-agent", level: .low)))
        let (kept, keptFile) = try await save("low-again")
        #expect(kept.reasoningEffort == "low")
        #expect(kept.resolvedReasoningEffort == .low)
        #expect(kept.fileProblem == nil)
        #expect(keptFile["reasoningEffort"] as? String == "low")
        #expect(keptFile["qwenThinkingEnabled"] as? Bool == true)

        // Switched off: off, with the switch and the level agreeing.
        service.qwenThinkingEnabled = false
        let (off, offFile) = try await save("low-switched-off")
        #expect(off.resolvedReasoningEffort == .off)
        #expect(off.fileProblem == nil)
        #expect(offFile["reasoningEffort"] == nil)
        #expect(offFile["qwenThinkingEnabled"] as? Bool == false)

        // A switch-only agent, and no agent at all, save the switch alone.
        service.applyModelVariantControls(
            Fixtures.record(Fixtures.agent("switch-agent", level: nil, thinking: true)))
        let (legacy, legacyFile) = try await save("switch-again")
        #expect(legacy.reasoningEffort == nil)
        #expect(legacyFile["reasoningEffort"] == nil)
        #expect(legacyFile["qwenThinkingEnabled"] as? Bool == true)
    }
}

// MARK: - The call sites

/// The generating call sites need a loaded model, which a unit test does not
/// have. These read the source instead, and hold each place that hands the
/// thinking switch to a renderer or a saved file to handing the level with
/// it, so a new or edited call cannot quietly go back to the switch alone.
@Suite struct PlaygroundEffortCallSiteTests {

    private static func source(_ path: String) throws -> [String] {
        try String(
            contentsOf: CodeResources.compiledCheckoutPath.appending(path: path),
            encoding: .utf8
        ).components(separatedBy: "\n")
    }

    /// For every line containing `needle`: the text of the next `reach`
    /// lines, joined.
    private static func following(
        _ needle: String, in lines: [String], reach: Int
    ) -> [(line: Int, after: String)] {
        lines.indices.filter { lines[$0].contains(needle) }.map { index in
            (index + 1,
             lines[(index + 1)..<min(lines.count, index + 1 + reach)]
                .joined(separator: "\n"))
        }
    }

    @Test func everyLocalChatRenderCarriesTheChatsEffort() throws {
        let lines = try Self.source("Sources/ExperimentKit/ChatService.swift")
        let sites = Self.following(
            "qwenThinkingEnabled: qwenThinkingEnabled", in: lines, reach: 1)
        // The continuation render, the two standalone generations, the
        // prompt-token count, the composed server control state, and the
        // server's plain generate.
        #expect(sites.count == 6, "\(sites.map(\.line))")
        var plainGenerates = 0
        for site in sites {
            if site.after.contains("reasoningEffort: chatReasoningEffort")
                || site.after.contains("agentReasoningEffort: serverAgentReasoningEffort")
            {
                continue
            }
            // The one exception: the server's plain generate wire, which
            // carries only the switch. A level the switch cannot say never
            // reaches it (`ControlState.needsVariantSpec`).
            #expect(
                site.after.contains("continueFinalMessage: continuation"),
                "ChatService.swift line \(site.line) hands a renderer the thinking switch without the chat's effort")
            plainGenerates += 1
        }
        #expect(plainGenerates == 1)
        // The chat session's template context is the chat's effort, never
        // the switch alone.
        let text = lines.joined(separator: "\n")
        #expect(text.contains("additionalContext: chatTemplateContext"))
        #expect(!text.contains("qwenContext("))
    }

    @Test func everyPlaygroundSaveCarriesTheStatedLevel() throws {
        let panel = try Self.source("Sources/ExperimentKit/FineTuningPanel.swift")
        let panelSites = Self.following(
            "qwenThinkingEnabled: host.qwenThinkingEnabled", in: panel, reach: 8)
        #expect(panelSites.count == 1)
        for site in panelSites {
            #expect(
                site.after.contains("reasoningEffort: host.chatStatedReasoningEffort"),
                "FineTuningPanel.swift line \(site.line)")
        }
        let view = try Self.source("Sources/SteerLabApp/ModelVariantsPanelView.swift")
        let viewSites = Self.following(
            "qwenThinkingEnabled: service.qwenThinkingEnabled", in: view, reach: 8)
        #expect(viewSites.count == 1)
        for site in viewSites {
            #expect(
                site.after.contains("reasoningEffort: service.chatStatedReasoningEffort"),
                "ModelVariantsPanelView.swift line \(site.line)")
        }
        let chatView = try Self.source("Sources/SteerLabApp/ChatView.swift")
            .joined(separator: "\n")
        #expect(chatView.contains(".help(service.thinkingSwitchHelp)"))
    }

    @Test func theRobustnessChecksCoherenceGenerationsCarryTheAgentsEffort() throws {
        let lines = try Self.source("Sources/ExperimentKit/VariantRobustness.swift")
        // The two coherence generations (baseline and agent sides). The
        // battery's arming takes the switch through `resolveArming`, which
        // is a different argument shape (no trailing comma) and not a
        // generation.
        let sites = Self.following(
            "qwenThinkingEnabled: qwenThinking,", in: lines, reach: 1)
        #expect(sites.count == 2, "\(sites.map(\.line))")
        for site in sites {
            #expect(
                site.after.contains("reasoningEffort: coherenceEffort"),
                "VariantRobustness.swift line \(site.line)")
        }
    }
}

// MARK: - The robustness check's own generations

@Suite struct PlaygroundEffortRobustnessTests {

    private typealias Fixtures = PlaygroundAgentEffortFixtures

    /// The local robustness check generates its coherence responses under
    /// the agent's own prompt settings, so at the agent's own level: the one
    /// reading a study uses. Off, xhigh, and switch-only agents render as
    /// the switch alone rendered them.
    @Test func theCoherenceGenerationsRenderAtTheAgentsLevel() async throws {
        let tokenizer = try await Fixtures.effortTokenizer()
        let low = Fixtures.agent("low-agent", level: .low)
        #expect(VariantRobustness.coherenceReasoningEffort(for: low) == .low)
        let rendered = try Fixtures.render(
            tokenizer, thinking: low.qwenThinkingEnabled,
            effort: VariantRobustness.coherenceReasoningEffort(for: low))
        #expect(rendered.text.hasPrefix("effort=low thinking=on\n"))

        for agent in [
            Fixtures.agent("switch-on", level: nil, thinking: true),
            Fixtures.agent("switch-off", level: nil, thinking: false),
            Fixtures.agent("declared-xhigh", level: .xhigh),
            Fixtures.agent("declared-off", level: .off),
        ] {
            let before = try Fixtures.render(
                tokenizer, thinking: agent.qwenThinkingEnabled, effort: nil)
            let now = try Fixtures.render(
                tokenizer, thinking: agent.qwenThinkingEnabled,
                effort: VariantRobustness.coherenceReasoningEffort(for: agent))
            #expect(now.ids == before.ids, "\(agent.name)")
        }
    }
}
