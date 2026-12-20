import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import SteeringKit

public struct MultiAgentTurnResult: Codable, Identifiable, Sendable, Equatable {
    public var id: String { turnID }
    public var seed: UInt64? = nil
    public var promptTokenCount: Int? = nil
    /// The reasoning a thinking seat wrote, kept beside `output` (its answer)
    /// and passed on to no other seat (issue #15). nil for a turn whose seat
    /// did not think, and for a thinking turn whose text carried no block.
    /// Server twin: the `reasoning` key on `multi_agent.run_scenario`'s turn
    /// record.
    public var reasoning: String? = nil
    /// How a thinking turn's text was read (`MultiAgentRunner.ReasoningStatus`):
    /// `complete`, `cutOff` (nothing was passed on), or `notFound`. nil for a
    /// turn whose seat did not think, and for every turn written before the
    /// split existed.
    public var reasoningStatus: String? = nil
    /// The reasoning effort this turn ran under (`off` when its seat did not
    /// think). Every turn this engine writes carries it, which is how a
    /// resume tells a transcript an older engine started.
    public var reasoningEffort: String? = nil
    /// The study's reasoning budget, when this turn thought under one.
    public var reasoningMaxTokens: Int? = nil
    /// An `unclear` turn's whole text (none of it was passed on).
    public var withheldText: String? = nil
    /// Whether this thinking turn's rendered prompt ended inside an open
    /// reasoning block; nil when the turn did not think or the prompt tail
    /// was not read.
    public var reasoningOpenedInPrompt: Bool? = nil
    /// Where `temperature` came from: `study`, `panelSeat` (the panel's own
    /// declaration for this seat), or `panel` (the panel file, when no study
    /// runs it). Never the agent file.
    public var temperatureSource: String? = nil
    public let turnID: String
    public let turnIndex: Int
    public let title: String
    public let speakerAgentID: String
    public let speakerName: String
    /// Revision of the model that actually generated this turn (pinned when
    /// the study pins one, else the local cache's resolved commit). Optional
    /// so pre-existing turns.jsonl files still decode.
    public let modelRevision: String?
    public let prompt: String
    public let output: String
    public let outputLabel: String
    public let routedAgentIDs: [String]
    /// Which independent play-through of the scenario this turn belongs to.
    /// Optional so pre-existing turns.jsonl files still decode; absent means
    /// the single-replicate era, i.e. 0.
    public let replicateIndex: Int?
    /// Sampling temperature this turn actually generated at. Optional for the
    /// same reason; absent means the greedy-only era, i.e. 0.
    public let temperature: Double?
    /// The declared endpoint's parse, stamped at write time (Wave-2
    /// contract). nil ⇒ key omitted, which is exactly the case where the turn
    /// declared no endpoint — a turn that declared one and could not be read
    /// carries `{"name": …, "value": null, "unparsed": true}`, never a guess.
    /// Server twin: the `endpoint` key on `multi_agent.run_scenario`'s turn
    /// record.
    public let endpoint: TurnEndpointStamp?
    /// Which renderer produced `prompt`: `"contract-v1"` or `"template-v1"`.
    /// Optional so pre-contract turns.jsonl files still decode; absent means a
    /// run from before the two renderers existed, which was always the
    /// template one. Stamped here rather than derived later because the
    /// scenario file can be edited after the run and the record cannot.
    public let promptRenderer: String?
    /// The turn's voice lint (spec §5), stamped at write time on every
    /// generated turn. Optional so pre-lint turns.jsonl files still decode;
    /// absent means a run from before the lint existed, never "clean".
    /// Server twin: the `voiceLint` key on `multi_agent.run_scenario`'s turn
    /// record.
    public let voiceLint: VoiceLintStamp?
    /// WHICH LEVELS composed the system prompt this turn generated under
    /// (2026-08-24 casting ruling): the cast agent artifact's persona and the
    /// seat's cast-entry role text. Optional so pre-composition turns.jsonl
    /// files still decode, and so an absent key stays absent rather than
    /// claiming both levels were empty; every turn this engine generates
    /// stamps it. Server twin: the `systemPromptComposition` key on
    /// `multi_agent.run_scenario`'s turn record.
    public let systemPromptComposition: PanelSystemPromptCompositionStamp?
    /// Why this turn's generation ended (`ExperimentTasks.FinishReason`),
    /// classified against the TURN's own token budget — the only place that
    /// number is known, which is why the runner stamps it at write time
    /// instead of leaving the flattener to re-derive it against a manifest
    /// cap the generation never ran under. Optional so pre-existing
    /// turns.jsonl files still decode; absent means a turn nobody classified,
    /// never a turn that finished. Server twin: the `finishReason` key on
    /// `multi_agent.run_scenario`'s turn record.
    public let finishReason: String?

    public init(
        turnID: String, turnIndex: Int, title: String, speakerAgentID: String,
        speakerName: String, modelRevision: String?, prompt: String, output: String,
        outputLabel: String, routedAgentIDs: [String],
        replicateIndex: Int? = nil, temperature: Double? = nil,
        endpoint: TurnEndpointStamp? = nil, promptRenderer: String? = nil,
        voiceLint: VoiceLintStamp? = nil,
        systemPromptComposition: PanelSystemPromptCompositionStamp? = nil,
        finishReason: String? = nil, seed: UInt64? = nil, promptTokenCount: Int? = nil
    ) {
        self.seed = seed
        self.promptTokenCount = promptTokenCount
        self.turnID = turnID
        self.turnIndex = turnIndex
        self.title = title
        self.speakerAgentID = speakerAgentID
        self.speakerName = speakerName
        self.modelRevision = modelRevision
        self.prompt = prompt
        self.output = output
        self.outputLabel = outputLabel
        self.routedAgentIDs = routedAgentIDs
        self.replicateIndex = replicateIndex
        self.temperature = temperature
        self.endpoint = endpoint
        self.promptRenderer = promptRenderer
        self.voiceLint = voiceLint
        self.systemPromptComposition = systemPromptComposition
        self.finishReason = finishReason
    }
}

public struct MultiAgentRunReport: Codable, Sendable, Equatable {
    public let scenarioName: String
    public let conditionName: String
    public let strippedInterventions: Bool
    public let scenarioHash: String
    public let baseModelID: String
    public let runDirectory: String
    public let startedAt: String
    public let completedAt: String
    public let turnCount: Int
    public let warnings: [MultiAgentRunWarning]
    /// Sampling provenance. Optional so pre-existing report.json files still
    /// decode; absent means the greedy, single-replicate era.
    public let temperature: Double?
    public let replicateIndex: Int?
    /// "greedy" at temperature zero, otherwise "derivedSHA256".
    public let seedPolicy: String?
}

public struct MultiAgentRunWarning: Codable, Sendable, Equatable {
    public let agentName: String
    public let variantArtifactPath: String?
    public let expectedHash: String?
    public let actualHash: String?
    public let message: String
}

public struct MultiAgentRunErrorReport: Codable, Sendable, Equatable {
    public let scenarioName: String
    public let runDirectory: String
    public let failedAt: String
    public let turnIndex: Int?
    public let turnTitle: String?
    public let speakerName: String?
    public let error: String
}

public enum MultiAgentRunProgress: Sendable {
    case runDirectory(String)
    case turnStarted(index: Int, title: String, speaker: String)
    case turnChunk(index: Int, title: String, speaker: String, output: String)
    case turnCompleted(MultiAgentTurnResult)
    case runWarning(MultiAgentRunWarning)
    case runFailed(MultiAgentRunErrorReport)
}

public typealias MultiAgentRunProgressHandler = @Sendable (MultiAgentRunProgress) async -> Void

public enum MultiAgentRunner {
    private struct RuntimeAgent {
        var spec: MultiAgentScenario.Agent
        var context: [String] = []
    }

    private struct RuntimeModel {
        let container: ModelContainer
        let revision: String?
    }

    @discardableResult
    public static func run(
        scenario: MultiAgentScenario,
        scenarioURL: URL? = nil,
        runDirectory requestedRunDirectory: URL? = nil,
        conditionName: String = "configured",
        stripInterventions: Bool = false,
        defaultRevision: String? = nil,
        temperature: Double? = nil,
        replicateIndex: Int = 0,
        experimentHash: String? = nil,
        reasoningEffort studyEffort: ReasoningEffort? = nil,
        reasoningMaxTokens studyReasoningBudget: Int? = nil,
        progress: MultiAgentRunProgressHandler? = nil
    ) async throws -> URL {
        try validate(scenario)
        // Who owns the temperature a seat without its own runs at: the study,
        // when one runs this panel, else the panel file (an ad-hoc run).
        let studyOwnedTemperature = temperature != nil
        // Measured turns use a record-local stream shared across conditions.
        // Standalone exploratory panels derive identity from the scenario hash.
        // `temperature` overrides the scenario's authoring value: a STUDY
        // manifest owns measured-run sampling policy.
        let effectiveTemperature = temperature ?? scenario.temperature
        guard effectiveTemperature >= 0 else {
            throw ExperimentError(
                reason: "temperature must be >= 0, got \(effectiveTemperature)")
        }

        MLX.Memory.cacheLimit = 2 * 1024 * 1024 * 1024
        let runDirectory =
            if let requestedRunDirectory {
                requestedRunDirectory
            } else {
                try makeRunDirectory(scenario: scenario)
            }
        try FileManager.default.createDirectory(
            at: runDirectory, withIntermediateDirectories: true)
        await progress?(.runDirectory(runDirectory.path))

        let scenarioHash =
            if let scenarioURL {
                (try? MultiAgentScenarioStore.hash(scenarioURL)) ?? hash(scenario)
            } else {
                hash(scenario)
            }
        let scenarioCopy = runDirectory.appending(component: "scenario.json")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(scenario).write(to: scenarioCopy, options: .atomic)

        // Turn-level durability, matching the server. turns.jsonl used to be
        // written once at the END, so a cancelled or crashed run left NOTHING
        // on disk — the F2 cancellation note promised partial turns that did
        // not exist. Open it now, append as each turn lands, and replay
        // whatever a previous attempt finished.
        let turnsURL = runDirectory.appending(component: "turns.jsonl")
        // Truncate BEFORE loading. The other order loses data, and it is MORE
        // likely here than on the server because the record and its newline
        // are two separate writes: a record whose JSON landed but whose
        // newline did not is complete and parses, so loading first admits it
        // to `completed` — and then truncation, which can only see "no
        // trailing newline", deletes it. The turn would be neither on disk nor
        // regenerated. This way the worst case is a regenerated turn.
        truncateTornTail(at: turnsURL)
        let completed = completedTurns(at: turnsURL)
        if !completed.isEmpty {
            print("resuming transcript: \(completed.count) turn(s) already complete")
            // A transcript an older engine started passed every turn's whole
            // text on, reasoning included; finishing it under the answer-only
            // rule would mix two rules in one transcript.
            if let refusal = resumeRuleRefusal(
                scenario: scenario, completed: completed, studyEffort: studyEffort,
                studyTemperature: effectiveTemperature, studyRevision: defaultRevision)
            {
                throw refusal
            }
        }
        if !FileManager.default.fileExists(atPath: turnsURL.path) {
            FileManager.default.createFile(atPath: turnsURL.path, contents: nil)
        }
        let turnsHandle = try FileHandle(forWritingTo: turnsURL)
        defer { try? turnsHandle.close() }
        try turnsHandle.seekToEnd()
        let turnEncoder = JSONEncoder()
        turnEncoder.outputFormatting = [.sortedKeys]

        var agents = Dictionary(
            uniqueKeysWithValues: scenario.agents.map { ($0.id, RuntimeAgent(spec: $0)) })
        var outputsByLabel: [String: String] = [:]
        var reasoningByLabel: [String: String] = [:]
        var models: [ExperimentTasks.LoadedModelKey: RuntimeModel] = [:]
        var results: [MultiAgentTurnResult] = []
        var warnings: [MultiAgentRunWarning] = []
        var emittedWarningKeys = Set<String>()
        let startedAt = ISO8601DateFormatter().string(from: Date())

        /// Pass one turn on, exactly as `turnOutcome` decided: its answer
        /// under its label (empty for a withheld turn), and each routed
        /// seat's context entry.
        func apply(_ outcome: TurnOutcome) {
            outputsByLabel[outcome.label] = outcome.said.passedOn ? outcome.said.answer : ""
            reasoningByLabel[outcome.label] = outcome.said.passedOn ? outcome.said.reasoning : nil
            for (reader, entry) in outcome.entries {
                agents[reader]?.context.append(entry)
            }
        }

        for (index, turn) in scenario.turns.enumerated() {
            do {
                try Task.checkCancellation()
                guard let speaker = agents[turn.speakerAgentID] else {
                    throw ExperimentError(reason: "turn '\(turn.title)' has no valid speaker")
                }
                // Finished on a previous attempt: replay its recorded output
                // into the context and label state so later turns see exactly
                // what they would have, and generate nothing.
                if let replayed = completed[turn.id] {
                    apply(turnOutcome(
                        scenario: scenario, turn: turn, index: index,
                        said: TurnText(
                            answer: replayed.output, reasoning: replayed.reasoning,
                            status: replayed.reasoningStatus,
                            withheldText: replayed.withheldText)))
                    results.append(replayed)
                    await progress?(.turnCompleted(replayed))
                    continue
                }
                let (
                    variant, modelID, promptMode, systemPrompt, _,
                    injections, turnWarnings, systemComposition
                ) =
                    try runtimeSettings(for: speaker.spec, stripInterventions: stripInterventions)
                // Whether and how hard this seat thinks is its occupant's; the
                // budget is the study's; the level recorded is the one the
                // turn's input carries, in the mode the turn renders with
                // (`turnReasoning`, handed the `promptMode` generation is
                // handed below). Its temperature is the study's unless the
                // panel's design declares one for the seat.
                let reasoning = try turnReasoning(
                    for: speaker.spec, modelID: modelID,
                    revision: variant?.baseRevision ?? defaultRevision,
                    promptMode: promptMode,
                    studyEffort: studyEffort, studyBudget: studyReasoningBudget)
                let (effort, reasoningBudget) = (reasoning.effort, reasoning.budget)
                let (turnTemperature, temperatureSource) = seatTemperature(
                    speaker.spec, studyTemperature: effectiveTemperature,
                    studyOwned: studyOwnedTemperature)
                for warning in turnWarnings {
                    let key = warningKey(warning)
                    guard emittedWarningKeys.insert(key).inserted else { continue }
                    warnings.append(warning)
                    await progress?(.runWarning(warning))
                }
                // A variant pins its own base revision; bare agents inherit
                // the study's pinned revision instead of loading unpinned.
                let runtime = try await model(
                    for: modelID,
                    revision: variant?.baseRevision ?? defaultRevision,
                    models: &models)
                let turnMaxTokens = max(1, turn.maxTokens ?? scenario.maxTokens)
                let prompt = renderPrompt(
                    scenario: scenario,
                    turn: turn,
                    speakerName: speaker.spec.name,
                    speakerContext: speaker.context.joined(separator: "\n\n"),
                    outputsByLabel: outputsByLabel,
                    reasoningByLabel: reasoningByLabel)

                await progress?(
                    .turnStarted(index: index + 1, title: turn.title, speaker: speaker.spec.name))
                let adapter: LoRAContainer?
                if let variant {
                    adapter = try await ExperimentTasks.loadAdapter(variant, into: runtime.container)
                } else {
                    adapter = nil
                }

                // `generateMeasured`, not `generate`: the plain wrapper
                // discards the stream's own stop reason, and a panel turn's
                // budget is the TURN's — so this is the only place the
                // classification can honestly be made.
                let turnSeed = StudySampling.deriveSeed(
                    experimentHash: experimentHash ?? scenarioHash, condition: "",
                    promptID: turn.id, sampleIndex: replicateIndex)
                let measured: ExperimentTasks.MeasuredGeneration
                do {
                    let modelKey = Data("\(modelID)|\(runtime.revision ?? "")".utf8)
                    let modelStamp = SHA256.hash(data: modelKey).map { String(format: "%02x", $0) }.joined()
                    let provenanceDirectory = runDirectory.appending(components: "sampling-models", modelStamp)
                    if !FileManager.default.fileExists(atPath: provenanceDirectory.path) {
                        try FileManager.default.createDirectory(at: provenanceDirectory, withIntermediateDirectories: true)
                        try await RunSamplingProvenance.write(container: runtime.container, modelID: modelID,
                            revision: runtime.revision, to: provenanceDirectory)
                    }
                    measured = try await ExperimentTasks.generateMeasured(
                        runtime.container,
                        prompt: prompt,
                        modelID: modelID,
                        maxTokens: turnMaxTokens,
                        temperature: turnTemperature,
                        seed: turnSeed,
                        injections: injections,
                        promptMode: promptMode,
                        systemPrompt: systemPrompt,
                        qwenThinkingEnabled: effort.isOn,
                        // The study's reasoning budget, as an ordinary
                        // study's thinking arm gets it: the turn's
                        // `maxTokens` is then the ANSWER's budget.
                        reasoningEffort: effort,
                        reasoningMaxTokens: reasoningBudget
                    ) { output in
                        await progress?(
                            .turnChunk(
                                index: index + 1,
                                title: turn.title,
                                speaker: speaker.spec.name,
                                output: output))
                    }
                } catch {
                    if let adapter {
                        await ExperimentTasks.unloadAdapter(adapter, from: runtime.container)
                    }
                    try? await ExperimentTasks.setInterventions(runtime.container, [])
                    throw error
                }
                if let adapter {
                    await ExperimentTasks.unloadAdapter(adapter, from: runtime.container)
                }
                try await ExperimentTasks.setInterventions(runtime.container, [])
                try Task.checkCancellation()

                // What the seat SAID (its answer) and what it thought (its
                // reasoning), told apart once, here. `output` on the record is
                // the answer, which is what was routed (issue #15).
                // Whether this turn's own rendered prompt opened the
                // reasoning block, read from that prompt's tail (R2).
                // A seat on a template that always reasons is split even
                // when it declares off (server twin: `thinking` in
                // `multi_agent.run_scenario`).
                let thinking = effort.isOn
                    || templateAlwaysReasons(modelID: modelID, promptMode: promptMode)
                let opensInPrompt = thinking
                    ? measured.promptTail.map(ReasoningSplit.opensReasoning) : nil
                // Read from the sampled ids when the decode kept them (the
                // budgeted path), by the study's own reading of the same
                // generation, so a literal `</think>` the reasoning wrote never
                // moves the boundary. The chunk path hands back text alone,
                // and is read by the text rule.
                let outcome: TurnOutcome
                if thinking, measured.tokenIDs != nil, let reading = measured.answerReading {
                    outcome = turnOutcome(
                        scenario: scenario, turn: turn, index: index,
                        said: turnOfReading(
                            reading, output: measured.text,
                            finishReason: measured.finishReason))
                } else {
                    outcome = playTurn(
                        scenario: scenario, turn: turn, index: index, text: measured.text,
                        thinking: thinking, finishReason: measured.finishReason,
                        opensInPrompt: opensInPrompt)
                }
                apply(outcome)
                let said = outcome.said
                let output = said.answer
                let routed = outcome.routed
                let outputLabel = outcome.label

                var result = MultiAgentTurnResult(
                    turnID: turn.id,
                    turnIndex: index + 1,
                    title: turn.title,
                    speakerAgentID: speaker.spec.id,
                    speakerName: speaker.spec.name,
                    modelRevision: runtime.revision,
                    prompt: prompt,
                    output: output,
                    outputLabel: outputLabel,
                    routedAgentIDs: routed,
                    replicateIndex: replicateIndex,
                    temperature: turnTemperature,
                    // Parsed HERE, at write time, from the ANSWER this turn
                    // just produced — never its reasoning, where a thinking
                    // seat tries answers out — and the stamp lands on the same
                    // fsync as the output it describes.
                    endpoint: outcome.endpoint,
                    promptRenderer: promptRenderer(for: turn),
                    // Same seam, same fsync: the voice stamp describes the
                    // text it lands beside.
                    voiceLint: outcome.voiceLint,
                    // …and WHICH LEVELS composed the system prompt this turn
                    // actually generated under. Built with the effective text
                    // in `runtimeSettings`, so the stamp and the arming can
                    // never describe two different things.
                    systemPromptComposition: systemComposition,
                    // The stream's own account of why this turn ended,
                    // against the TURN's budget. Same seam, same fsync.
                    finishReason: measured.finishReason,
                    seed: turnSeed,
                    promptTokenCount: measured.promptTokenCount)
                result.reasoning = said.reasoning
                result.reasoningStatus = said.status?.rawValue
                // The level that reached the template (issue #16).
                result.reasoningEffort = reasoning.recorded.rawValue
                result.reasoningMaxTokens = reasoningBudget
                result.withheldText = said.withheldText
                // What the split used: the prompt tail's answer, or "opened"
                // when the tail could not be read.
                result.reasoningOpenedInPrompt = thinking ? (opensInPrompt ?? true) : nil
                result.temperatureSource = temperatureSource
                results.append(result)
                // Flush BEFORE the next turn starts: an unflushed transcript
                // is a transcript replayed from turn 1.
                try turnsHandle.write(contentsOf: turnEncoder.encode(result))
                try turnsHandle.write(contentsOf: Data("\n".utf8))
                try turnsHandle.synchronize()
                await progress?(.turnCompleted(result))
            } catch is CancellationError {
                // F2: a cancelled run is not a failed run. Stamping error.json
                // made a deliberate stop indistinguishable from a crash, and
                // left it visible to analyze/evaluate as if it were a
                // measurement — the study runner's cancellation note exists
                // for exactly this. Completed turns are already on disk —
                // they are appended as they land — so re-running this
                // scenario resumes from the last one.
                writeCancellationNote(
                    scenario: scenario, runDirectory: runDirectory,
                    turnIndex: index + 1, turnTitle: turn.title)
                throw CancellationError()
            } catch {
                let speakerName = agents[turn.speakerAgentID]?.spec.name
                let report = writeFailure(
                    scenario: scenario,
                    runDirectory: runDirectory,
                    turnIndex: index + 1,
                    turnTitle: turn.title,
                    speakerName: speakerName,
                    error: error)
                await progress?(.runFailed(report))
                throw error
            }
        }

        let completedAt = ISO8601DateFormatter().string(from: Date())
        let report = MultiAgentRunReport(
            scenarioName: scenario.name,
            conditionName: conditionName,
            strippedInterventions: stripInterventions,
            scenarioHash: scenarioHash,
            baseModelID: scenario.baseModelID,
            runDirectory: runDirectory.path,
            startedAt: startedAt,
            completedAt: completedAt,
            turnCount: results.count,
            warnings: warnings,
            temperature: effectiveTemperature,
            replicateIndex: replicateIndex,
            // Derived over the turns' OWN temperatures: a greedy study can
            // still seed a seat that declares a temperature.
            seedPolicy: (effectiveTemperature > 0
                || results.contains { ($0.temperature ?? 0) > 0 })
                ? "derivedSHA256" : "greedy")
        try encoder.encode(report).write(to: runDirectory.appending(component: "report.json"))

        // turns.jsonl is already complete — it was appended turn by turn.
        try markdownTranscript(scenario: scenario, results: results).write(
            to: runDirectory.appending(component: "transcript.md"),
            atomically: true,
            encoding: .utf8)
        return runDirectory
    }

    /// Authoring problems that are real but must not block a draft (plan F1),
    /// the twin of the server's `multi_agent.advisories`.
    ///
    /// All three fail SILENTLY today, which is the worst outcome — the run
    /// completes and the prompts are quietly wrong: a duplicate output label
    /// means the later turn wins every `{{outputs.X}}` interpolation; a label
    /// colliding with the `turn_<n>` default does the same; and an
    /// `{{outputs.X}}` naming a label no EARLIER turn produces is left
    /// verbatim, so the model is shown literal placeholder text.
    ///
    /// Advisory while drafting, freeze gate at the firewall: an
    /// authoring-time hard stop would block a researcher mid-thought for
    /// something freeze catches anyway, with better information.
    ///
    /// A turn may DECLARE the cross-routing reads it makes on purpose
    /// (`acknowledgedInputs`), silencing the private-read advisory for
    /// exactly those labels; `acknowledgmentAdvisories` then keeps the
    /// declarations honest. Emission order is part of the cross-engine
    /// contract: scenario-level fence first, then per turn in turn order —
    /// unknown `{{outputs.X}}` reference, unacknowledged private read,
    /// acknowledgment hygiene, strict-format budget, duplicate label.
    public static func advisories(_ scenario: MultiAgentScenario) -> [String] {
        var out: [String] = []
        // Scenario-level first: the fence marker the contract renderer builds
        // its blocks from, appearing inside the material those blocks wrap.
        if scenario.sharedMaterials.contains(contractFence) {
            out.append(
                "shared materials contain the fence marker '\(contractFence)' — a "
                    + "contract turn's fenced blocks would be ambiguous, and the model "
                    + "cannot tell where the record ends")
        }
        var produced = Set<String>()
        var producers: [String: MultiAgentScenario.Turn] = [:]
        var seenLabels: [String: String] = [:]
        for (index, turn) in scenario.turns.enumerated() {
            let explicit = turn.outputLabel.trimmingCharacters(in: .whitespacesAndNewlines)
            let label = explicit.isEmpty ? "turn_\(index + 1)" : explicit
            for reference in outputReferences(in: turn.promptTemplate)
            where !produced.contains(reference) {
                out.append(
                    "turn '\(turn.title)' interpolates {{outputs.\(reference)}} but "
                        + "no earlier turn produces the label '\(reference)' — the "
                        + "placeholder will be sent to the model verbatim")
            }
            // A read of an output this speaker was never routed. Legal —
            // `{{outputs.X}}` and contract inputs bypass routing by design —
            // but it is also exactly what a leaking private turn looks like,
            // and nothing else in the pipeline would ever say so.
            //
            // Routed MEMBERSHIP is the whole test. The spec's extra "and
            // routing ≠ all" clause is vacuous — `all` routes to every agent,
            // so the speaker is always a member — and spelling it out would
            // suggest there is a case where the two disagree. The Python twin
            // tests membership alone for the same reason.
            //
            // …unless the turn DECLARED the read (`acknowledgedInputs`), in
            // which case the design has already answered the question this
            // advisory asks, for exactly those labels and no others.
            let readLabels = outputReferences(in: turn.promptTemplate)
                + (turn.contract?.inputs ?? [])
            let acknowledged = Set(turn.acknowledgedInputs ?? [])
            for reference in readLabels where !acknowledged.contains(reference) {
                guard let producer = producers[reference],
                    !routedAgentIDs(for: producer, agents: scenario.agents)
                        .contains(turn.speakerAgentID)
                else { continue }
                out.append(
                    "turn '\(turn.title)' reads the output '\(reference)' of turn "
                        + "'\(producer.title)', which was never routed to this turn's "
                        + "speaker — check whether a private turn is leaking")
            }
            out += acknowledgmentAdvisories(
                scenario: scenario, turn: turn, readLabels: readLabels,
                producers: producers)
            // A strict-format turn with room to append a whole document is how
            // a disposition line came back with an opinion stapled to it.
            if let endpoint = turn.endpoint {
                let budget = turn.maxTokens ?? scenario.maxTokens
                if budget > strictFormatTokenBudget {
                    out.append(
                        "turn '\(turn.title)' declares the endpoint '\(endpoint.name)' but "
                            + "allows \(budget) tokens — a strict-format turn with room to "
                            + "append an opinion invites format contamination")
                }
            }
            if let owner = seenLabels[label] {
                let kind = explicit.isEmpty ? "default output label" : "output label"
                out.append(
                    "turn '\(turn.title)' reuses the \(kind) '\(label)' (also on "
                        + "'\(owner)') — the later turn silently wins every "
                        + "{{outputs.\(label)}} interpolation")
            }
            seenLabels[label] = turn.title
            produced.insert(label)
            producers[label] = turn
        }
        return out
    }

    /// Keeps `acknowledgedInputs` honest (spec §4.1), the twin of the
    /// server's `_acknowledgment_advisories`.
    ///
    /// An acknowledgment is a claim about the DESIGN — "this turn reads a
    /// colleague's private memo on purpose" — so it has to stay attached to a
    /// real read, or it is a silencer left behind after the read it silenced
    /// was edited away. Two ways it goes wrong, both advisory, both reported
    /// in the order the author declared them:
    ///
    /// - STALE: acknowledged but not read (or read but produced by nothing at
    ///   all, which is the same thing here — no advisory could ever have
    ///   fired for it);
    /// - NO-OP: read, but the producer's routing already includes this
    ///   speaker, so nothing would have fired. Harmless, but it says the
    ///   author believes a read is private when it is not, and that belief is
    ///   worth correcting before it becomes a design.
    ///
    /// Duplicates are not collapsed, for the same reason repeated reads are
    /// not: each declaration is a line in the file to fix.
    static func acknowledgmentAdvisories(
        scenario: MultiAgentScenario,
        turn: MultiAgentScenario.Turn,
        readLabels: [String],
        producers: [String: MultiAgentScenario.Turn]
    ) -> [String] {
        var out: [String] = []
        for label in turn.acknowledgedInputs ?? [] {
            guard readLabels.contains(label), let producer = producers[label] else {
                out.append(
                    "turn '\(turn.title)' acknowledges the read of '\(label)' but does "
                        + "not read it — remove the stale acknowledgment")
                continue
            }
            if routedAgentIDs(for: producer, agents: scenario.agents)
                .contains(turn.speakerAgentID)
            {
                out.append(
                    "turn '\(turn.title)' acknowledges the read of '\(label)', but its "
                        + "speaker was routed that output anyway — the acknowledgment "
                        + "is doing nothing")
            }
        }
        return out
    }

    /// The marker the contract renderer builds its block fences from.
    static let contractFence = "====="

    /// Above this, a turn that declares an endpoint has room to write past its
    /// declared format.
    static let strictFormatTokenBudget = 512

    /// The first layout placeholder a contract field is not allowed to carry
    /// (spec §1.3), spelled as it appears, or nil when the text is clean.
    static func forbiddenContractPlaceholder(in text: String) -> String? {
        for placeholder in ["{{scenario.materials}}", "{{agent.context}}"]
        where text.contains(placeholder) {
            return placeholder
        }
        guard text.contains("{{outputs.") else { return nil }
        return outputReferences(in: text).first.map { "{{outputs.\($0)}}" } ?? "{{outputs."
    }

    /// Labels referenced by `{{outputs.<label>}}` in a template, in order.
    static func outputReferences(in template: String) -> [String] {
        var out: [String] = []
        var rest = Substring(template)
        while let open = rest.range(of: "{{outputs."),
            let close = rest[open.upperBound...].range(of: "}}")
        {
            out.append(String(rest[open.upperBound ..< close.lowerBound]))
            rest = rest[close.upperBound...]
        }
        return out
    }

    // MARK: - Identifier uniqueness

    /// What to do about a duplicated ID: the edit, then the command that
    /// re-checks it. The parenthesis covers the case the validator cannot see
    /// from here — a study that already pins the panel pins its BYTES, so the
    /// corrected file has to be pinned again.
    static let duplicateIdentifierRepair =
        "give one of the two a different ID in the panel file ; then "
        + "steerlab-cli panel check <path-or-name>  (a study that already uses "
        + "this panel needs the corrected file pinned again before it is frozen "
        + "or run — for a semantic panel: steerlab-cli panel compile "
        + "<path-or-name> --experiment <name>)"

    /// The first ID two `entries` share, in file order, as a typed refusal.
    ///
    /// The refusal names the ID, both positions (1-based, as a reader counts
    /// them in the file), and both display labels, so the author can find the
    /// pair without searching. The prose is a cross-engine contract — server
    /// twin: `multi_agent._first_shared_id`.
    private static func firstSharedID(
        noun: String,
        entries: [(id: String, label: String)],
        because why: String
    ) -> ExperimentError? {
        var seen: [String: (position: Int, label: String)] = [:]
        for (offset, entry) in entries.enumerated() {
            let position = offset + 1
            if let first = seen[entry.id] {
                return .refusing(
                    .missingPrerequisite,
                    "\(noun)s \(first.position) and \(position) ('\(first.label)' and "
                        + "'\(entry.label)') share the ID '\(entry.id)' — each "
                        + "\(noun) needs its own ID, because \(why)",
                    repair: duplicateIdentifierRepair)
            }
            seen[entry.id] = (position, entry.label)
        }
        return nil
    }

    /// Two agents sharing one ID, or nil.
    ///
    /// An agent ID is what turns, routing, and records name a seat by. Two
    /// agents sharing one cannot be told apart in a record — and the run loop
    /// keys its seats by ID, so it could not hold both at all.
    ///
    /// The refusal says SEAT, the word a researcher uses for an entry in a
    /// panel's `agents` list; "agent" is kept for the configured model that
    /// is cast into one.
    static func duplicateAgentIDRefusal(_ scenario: MultiAgentScenario) -> ExperimentError? {
        firstSharedID(
            noun: "seat",
            entries: scenario.agents.map { ($0.id, $0.name) },
            because: "turns, routing, and records refer to a seat by its ID; "
                + "give one of them a different ID, and update any turn that "
                + "should name it")
    }

    /// Two turns sharing one ID, or nil.
    ///
    /// A turn ID keys turn-level resume and the per-turn seed. Two turns
    /// sharing one draw the same random stream, and a resumed transcript
    /// replays the first turn's recorded output in place of the second and
    /// never generates it.
    static func duplicateTurnIDRefusal(_ scenario: MultiAgentScenario) -> ExperimentError? {
        firstSharedID(
            noun: "turn",
            entries: scenario.turns.map { ($0.id, $0.title) },
            because: "a run uses the turn ID to pick up where it stopped and to "
                + "set each turn's random seed; give one of them a different ID")
    }

    /// The first duplicated agent ID, else the first duplicated turn ID, as a
    /// typed refusal — or nil when every agent and every turn has its own.
    ///
    /// IDs are identity, not labels, and both failures above are SILENT — the
    /// run completes and the records are quietly wrong — which is why this
    /// refuses instead of advising.
    ///
    /// Agents before turns, first collision in file order: the order is part
    /// of the cross-engine contract, like every other refusal here, and so is
    /// the wording (server twin: `multi_agent.duplicate_identifier_problem`).
    ///
    /// A named seam rather than a few lines inside `validate`: freeze asks the
    /// same question of a pinned panel without running the rest of validation.
    /// It is deliberately NOT part of decoding, so a panel that already ran —
    /// a run directory's `scenario.json` snapshot — still reads.
    public static func duplicateIdentifierRefusal(
        _ scenario: MultiAgentScenario
    ) -> ExperimentError? {
        duplicateAgentIDRefusal(scenario) ?? duplicateTurnIDRefusal(scenario)
    }

    /// `duplicateIdentifierRefusal` for the panel a multi-agent study pins —
    /// the question freeze asks, phrased for the study being frozen.
    ///
    /// Answers ONLY the identity question. A study that pins no panel, or
    /// whose panel cannot be read or decoded, answers nil here: `verify` and
    /// the run report those in their own words, and a second, vaguer refusal
    /// from this function would only hide them.
    static func pinnedPanelIdentityRefusal(
        for manifest: ExperimentManifest
    ) -> ExperimentError? {
        guard manifest.studyKind == .multiAgent,
            let path = manifest.multiAgentScenarioPath, !path.isEmpty,
            let data = try? Data(contentsOf: ExperimentStore.resolveProjectPath(path)),
            let scenario = try? JSONDecoder().decode(MultiAgentScenario.self, from: data),
            let refusal = duplicateIdentifierRefusal(scenario)?.lifecycleRefusal
        else { return nil }
        return .refusing(
            refusal.gate,
            "cannot freeze '\(manifest.name)': in its pinned panel, \(refusal.reason)",
            repair: "give one of the two a different ID in the panel file ; then "
                + "steerlab-cli panel check <path-or-name> ; then pin the "
                + "corrected panel in '\(manifest.name)' (for a semantic panel: "
                + "steerlab-cli panel compile <path-or-name> --experiment "
                + "\(manifest.name)) && steerlab-cli experiment freeze "
                + "\(manifest.name)")
    }

    public static func validate(_ scenario: MultiAgentScenario) throws {
        let name = scenario.name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { throw ExperimentError(reason: "scenario needs a name") }
        guard !scenario.agents.isEmpty else {
            throw ExperimentError(reason: "scenario needs at least one agent")
        }
        guard !scenario.turns.isEmpty else {
            throw ExperimentError(reason: "scenario needs at least one turn")
        }
        // Every agent and every turn has its own ID. Checked here — when a
        // panel is authored, checked, cast, or about to run — and never on
        // decode, so a finished run still reads. Server twin:
        // `multi_agent.validate`.
        if let refusal = duplicateIdentifierRefusal(scenario) { throw refusal }
        let agentIDs = Set(scenario.agents.map(\.id))
        for agent in scenario.agents {
            guard !agent.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ExperimentError(reason: "every agent needs a name")
            }
            guard !agent.baseModelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw ExperimentError(reason: "agent '\(agent.name)' needs a base model")
            }
        }
        for agent in scenario.agents {
            if let problem = seatTemperatureProblem(agent) {
                throw ExperimentError(reason: problem)
            }
        }
        // Labels produced by turns already seen, so a contract input can be
        // checked for "exists AND is earlier" in one pass.
        var produced = Set<String>()
        for (index, turn) in scenario.turns.enumerated() {
            defer { produced.insert(normalizedOutputLabel(turn: turn, index: index)) }
            guard agentIDs.contains(turn.speakerAgentID) else {
                throw ExperimentError(reason: "turn '\(turn.title)' speaker is not an agent")
            }
            let template = turn.promptTemplate.trimmingCharacters(in: .whitespacesAndNewlines)
            if let contract = turn.contract {
                // One renderer per turn. A contract plus a template is not a
                // merge to resolve, it is an author who meant one of the two.
                guard template.isEmpty else {
                    throw ExperimentError(
                        reason: "turn '\(turn.title)' declares both a contract and a "
                            + "prompt template — a turn has exactly one renderer")
                }
                guard !contract.task.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                else {
                    throw ExperimentError(
                        reason: "turn '\(turn.title)' declares a contract with no task")
                }
                for (field, text) in contract.textFields {
                    guard let placeholder = forbiddenContractPlaceholder(in: text) else {
                        continue
                    }
                    throw ExperimentError(
                        reason: "turn '\(turn.title)' contract \(field) uses \(placeholder), "
                            + "which the contract renderer places in its own canonical slot")
                }
                // Stricter than the template advisory on purpose: a contract's
                // inputs are structured data, not prose that might happen to
                // contain a placeholder, so an unresolvable one is a mistake
                // rather than a risk.
                for label in contract.inputs where !produced.contains(label) {
                    throw ExperimentError(
                        reason: "turn '\(turn.title)' contract input '\(label)' is not "
                            + "produced by any earlier turn")
                }
            } else {
                guard !template.isEmpty else {
                    throw ExperimentError(reason: "turn '\(turn.title)' needs a prompt template")
                }
            }
            if turn.routing == .selected {
                let unknown = turn.routedAgentIDs.filter { !agentIDs.contains($0) }
                guard unknown.isEmpty else {
                    throw ExperimentError(
                        reason: "turn '\(turn.title)' routes to unknown agent IDs")
                }
            }
            if let endpoint = turn.endpoint {
                // Re-checked here as well as on decode: a scenario built in
                // code (the Scenario Lab, a test) never passed through
                // `init(from:)`, and an endpoint that parses nothing must not
                // reach a measured run. Server twin: `multi_agent.validate`.
                try validate(endpoint, turn: turn.title)
            }
        }
    }

    /// Declaration rules, re-run over an already-constructed endpoint by
    /// round-tripping it through the validating decoder — one definition of
    /// "well formed", not two that can drift.
    private static func validate(_ endpoint: TurnEndpoint, turn: String) throws {
        do {
            _ = try JSONDecoder().decode(
                TurnEndpoint.self, from: try JSONEncoder().encode(endpoint))
        } catch let error as ExperimentError {
            throw ExperimentError(reason: "turn '\(turn)': \(error.reason)")
        }
    }

    /// The turn's declared endpoint parsed out of `output`, or nil when the
    /// turn declares none (in which case no key is stamped at all and the
    /// record is what it always was).
    ///
    /// A named seam so the artifact contract is testable without a model:
    /// this is exactly the expression the run loop uses.
    static func endpointStamp(
        for turn: MultiAgentScenario.Turn, output: String, reasoning: String? = nil
    ) -> TurnEndpointStamp? {
        turn.endpoint.map { TurnEndpointParser.stamp($0, in: output, reasoning: reasoning) }
    }

    /// The turn's voice lint (spec §5). Stamped on EVERY turn — no declaration
    /// gates it, because "did this seat write as itself" applies to every turn
    /// a panel produces — and never blocking: a noncompliant turn is recorded
    /// and the run completes. Regenerating it would select on the dependent
    /// variable, since the failure rate is what differs between arms.
    ///
    /// A named seam, like `endpointStamp`: exactly the expression the run loop
    /// uses, testable without a model.
    static func voiceLintStamp(
        for turn: MultiAgentScenario.Turn,
        output: String,
        agents: [MultiAgentScenario.Agent]
    ) -> VoiceLintStamp {
        let speaker = agents.first { $0.id == turn.speakerAgentID }
        return VoiceLint.stamp(
            in: output,
            speaker: speaker?.name ?? "",
            others: agents.filter { $0.id != turn.speakerAgentID }.map(\.name))
    }

    /// Resolve one seat's runtime settings.
    ///
    /// `systemPrompt` is the seat's EFFECTIVE system prompt — the composition
    /// of the cast agent artifact's persona and the seat's own cast-entry role
    /// text, never one of them alone (see the casting note below) — and
    /// `systemComposition` is the additive provenance stamp for exactly that
    /// text, built beside it here so a turn record cannot stamp a composition
    /// its generation did not run under. Server twin:
    /// `multi_agent._runtime_settings`.
    static func runtimeSettings(
        for agent: MultiAgentScenario.Agent,
        stripInterventions: Bool = false
    ) throws -> (
        variant: ModelVariantArtifact?,
        modelID: String,
        promptMode: ExperimentManifest.PromptMode,
        systemPrompt: String?,
        qwenThinking: Bool,
        injections: [ExperimentTasks.CellInjection],
        warnings: [MultiAgentRunWarning],
        systemComposition: PanelSystemPromptCompositionStamp
    ) {
        var warnings: [MultiAgentRunWarning] = []
        let variant = try agent.variantArtifactPath.map { path -> ModelVariantArtifact in
            let url = ModelVariantStore.absoluteURL(path)
            if let expected = agent.variantArtifactHash {
                let actual = try ModelVariantStore.hash(url)
                if actual != expected {
                    warnings.append(
                        MultiAgentRunWarning(
                            agentName: agent.name,
                            variantArtifactPath: path,
                            expectedHash: expected,
                            actualHash: actual,
                            message: "variant artifact drifted for agent '\(agent.name)'; using the current artifact on disk"))
                }
            }
            return try seatAgent(agent, at: url)
        }
        let modelID = variant?.baseModelID ?? agent.baseModelID
        let promptMode = variant.flatMap { ExperimentManifest.PromptMode(rawValue: $0.promptMode) }
            ?? .chatAssistant
        // Casting COMPOSES; it no longer replaces (maintainer ruling,
        // 2026-08-24). A seat has two levels of system content, and they used
        // to be mutually exclusive here — a cast entry with role text silently
        // discarded the agent's persona, and a seat with no role text ran on
        // the persona alone:
        //
        //   * the AGENT ARTIFACT's `systemPrompt` — the persona, who the model
        //     is;
        //   * the CAST ENTRY's `systemPrompt` — the role, "you represent Team
        //     South", which `PanelComposition.semanticForm` deliberately keeps
        //     on the seat because the role is the EXPERIMENT and the agent is
        //     what is cast into it.
        //
        // Persona first, role second, joined by one blank line — the SAME
        // order and the same principle as the study rule
        // (`SystemPromptComposition.compose`): identity precedes instruction,
        // and a cast role is situational instruction TO whoever the agent is,
        // exactly as a study frame is. Composed through that type's own
        // primitive rather than re-spelled here, so the joiner and the four
        // degradation cases cannot drift between the study path and this one.
        //
        // Degradation carries the legacy lock: every agent in the workspace
        // today has an EMPTY persona, so `compose` returns the cast text
        // itself — the same string, not a re-joined copy — and every existing
        // panel renders the bytes it always did.
        let seat = SeatSystemPrompt(
            agent: variant?.systemPrompt, cast: agent.systemPrompt)
        let qwenThinking = variant?.qwenThinkingEnabled ?? false
        let injections =
            stripInterventions
            ? []
            : (try variant.map(ExperimentTasks.injections(for:)) ?? [])
        let adapterVariant = stripInterventions ? nil : variant
        return (
            adapterVariant, modelID, promptMode, seat.effective, qwenThinking,
            injections, warnings, seat.stamp)
    }

    /// The model this turn generates through, held per (id, revision) for the
    /// rest of the run.
    ///
    /// The key carries the REVISION (review round 9, finding 1, the same
    /// class as the judge cache): a panel whose variants pin two base
    /// revisions of one checkpoint used to find the first-loaded container
    /// under the bare model id, so every later turn generated with revision
    /// A's weights while the variant declared B — and `modelRevision` on the
    /// turn record stamped A, an honest stamp for a declaration that was
    /// silently discarded.
    private static func model(
        for modelID: String,
        revision requestedRevision: String?,
        models: inout [ExperimentTasks.LoadedModelKey: RuntimeModel]
    ) async throws -> RuntimeModel {
        let key = ExperimentTasks.LoadedModelKey(
            model: modelID, revision: requestedRevision)
        if let runtime = models[key] { return runtime }
        let container = try await SteeredContainerLoader.load(
            modelID: modelID, revision: requestedRevision)
        let revision = requestedRevision ?? SteeredContainerLoader.cachedRevision(for: modelID)
        let runtime = RuntimeModel(container: container, revision: revision)
        models[key] = runtime
        return runtime
    }

    /// Render one turn's prompt. Pure over strings — the speaker arrives as a
    /// name plus already-joined context — so it mirrors the server's
    /// `multi_agent._render_prompt` signature and is unit-testable without a
    /// runtime agent. Internal rather than private for that reason.
    static func renderPrompt(
        scenario: MultiAgentScenario,
        turn: MultiAgentScenario.Turn,
        speakerName: String,
        speakerContext joinedContext: String,
        outputsByLabel: [String: String],
        reasoningByLabel: [String: String] = [:]
    ) -> String {
        // One renderer per turn, chosen by the turn's own declaration — never
        // a merge of the two. `validate` refuses a turn that carries both.
        // `outputsByLabel` holds each earlier turn's ANSWER (issue #15);
        // `reasoningByLabel` is read only by a contract turn's own-authored
        // inputs, and only when the panel declares `includeOwnReasoning`.
        if let contract = turn.contract {
            return renderContractPrompt(
                scenario: scenario, turn: turn, contract: contract,
                speakerName: speakerName, speakerContext: joinedContext,
                outputsByLabel: outputsByLabel, reasoningByLabel: reasoningByLabel)
        }
        var prompt = turn.promptTemplate
        let materials = turn.includeScenarioMaterials ? scenario.sharedMaterials : ""
        let speakerContext = turn.includeSpeakerContext ? joinedContext : ""
        let replacements: [String: String] = [
            "{{scenario.name}}": scenario.name,
            "{{scenario.description}}": scenario.description,
            "{{scenario.materials}}": materials,
            "{{agent.name}}": speakerName,
            "{{agent.context}}": speakerContext,
            "{{turn.title}}": turn.title,
        ]
        for (key, value) in replacements {
            prompt = prompt.replacingOccurrences(of: key, with: value)
        }
        for (label, output) in outputsByLabel {
            prompt = prompt.replacingOccurrences(of: "{{outputs.\(label)}}", with: output)
        }
        // The fallback is for templates that never ASKED for the context or
        // the materials — test the ORIGINAL template, not the substituted
        // string. Substitution has by definition just removed the placeholder,
        // so testing `prompt` here made both guards unconditionally true and
        // appended a second copy to every template that did interpolate them
        // (every built-in one). The server tests `turn.prompt_template` for the
        // same reason — see `multi_agent._render_prompt`.
        //
        // PREPENDED, not appended (spec §3.2, 2026-08-17). Appending put the
        // case record AFTER the instruction, which reads as an afterthought
        // and left the last thing before the model's turn being material
        // rather than the task; record first, transcript second, instruction
        // last is the order the contract renderer uses and the order that
        // stopped the voice failures.
        let template = turn.promptTemplate
        var sections: [String] = []
        if !template.contains("{{scenario.materials}}"), !materials.isEmpty {
            sections.append("Shared scenario materials:\n\(materials)")
        }
        if !template.contains("{{agent.context}}"), !speakerContext.isEmpty {
            sections.append("Visible prior context:\n\(speakerContext)")
        }
        sections.append(prompt)
        return sections.joined(separator: "\n\n")
    }

    // MARK: - Contract rendering (spec §2)

    /// The canonical sandwich. Pure over the scenario and the strings a turn
    /// has in hand, so the byte-level contract is testable without a model —
    /// which is the point: the Python twin asserts the identical worked
    /// example, and a divergence has to fail somewhere cheap.
    ///
    /// Blocks are joined by exactly one blank line and the prompt has no
    /// trailing newline. A block whose content is empty is OMITTED ENTIRELY:
    /// no empty fence, and no glue line left dangling with nothing above it.
    static func renderContractPrompt(
        scenario: MultiAgentScenario,
        turn: MultiAgentScenario.Turn,
        contract: TurnContract,
        speakerName: String,
        speakerContext joinedContext: String,
        outputsByLabel: [String: String],
        reasoningByLabel: [String: String] = [:]
    ) -> String {
        let speakerID = turn.speakerAgentID
        let speaker = scenario.agents.first { $0.id == speakerID }
        let colleagues = scenario.agents.filter { $0.id != speakerID }.map(\.name)
        func substitute(_ text: String) -> String {
            contractSubstitutions(
                text, scenario: scenario, turn: turn, speakerName: speakerName)
        }
        var blocks: [String] = []

        // Block 1 — identity opener (always).
        var opener = "You are \(speakerName)"
        if let role = MultiAgentScenario.Agent.normalizedRole(speaker?.role) {
            opener += ", \(role)"
        }
        opener += "."
        if !colleagues.isEmpty {
            opener += " The other participants are \(nameList(colleagues, conjunction: "and"))."
        }
        // `stage` and `task` are TRIMMED before being joined into a sentence —
        // they are clauses this renderer concatenates, and a stray newline in
        // an authored field would otherwise land mid-sentence. `format` and
        // `materialsTitle` are verbatim: one is a literal output specimen and
        // the other is a fence label. Same split in the Python twin.
        let stage = substitute(contract.stage)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if !stage.isEmpty { opener += " \(stage)" }
        blocks.append(opener)

        // Block 2 — shared materials, plus its glue line as its own block.
        let materials = turn.includeScenarioMaterials ? scenario.sharedMaterials : ""
        if !materials.isEmpty {
            let title = substitute(contract.materialsTitle)
            blocks.append(
                "===== \(title) =====\n\(materials)\n===== END OF \(title) =====")
            blocks.append("That was the shared material. Every participant has read it.")
        }

        // Block 3 — inputs, in declared order, attributed by the PRODUCING
        // turn's speaker. Own-authored inputs are named as the reader's own
        // work: presenting a judge's own draft in the same third person as a
        // colleague's is how a panel ends up signing someone else's opinion.
        let producers = earlierProducers(scenario: scenario, before: turn)
        var showedOtherOutput = false
        for label in contract.inputs {
            guard let producer = producers[label] else { continue }
            var output = outputsByLabel[label] ?? ""
            guard !output.isEmpty else { continue }
            if producer.speakerAgentID == speakerID {
                if scenario.showsOwnReasoning, let reasoning = reasoningByLabel[label],
                    !ReasoningSplit.trimmingWhitespace(reasoning).isEmpty
                {
                    output = ownReasoningText(reasoning: reasoning, answer: output)
                }
                blocks.append(
                    "===== YOUR OWN EARLIER OUTPUT — \(producer.title) =====\n\(output)\n"
                        + "===== END OF YOUR OWN EARLIER OUTPUT =====")
                blocks.append(
                    "That was your own earlier output, written by you, \(speakerName).")
            } else {
                let producerName =
                    scenario.agents.first { $0.id == producer.speakerAgentID }?.name
                    ?? producer.speakerAgentID
                blocks.append(
                    "===== OUTPUT OF \(producerName) — \(producer.title) =====\n\(output)\n"
                        + "===== END OF OUTPUT OF \(producerName) =====")
                showedOtherOutput = true
            }
        }
        if showedOtherOutput {
            blocks.append(
                "Those were the contributions of the other participants. "
                    + "You have now read them.")
        }

        // Block 4 — routed transcript.
        let context = turn.includeSpeakerContext ? joinedContext : ""
        let showedTranscript = !context.isEmpty
        if showedTranscript {
            blocks.append(
                "===== TRANSCRIPT SO FAR =====\n\(context)\n===== END OF TRANSCRIPT SO FAR =====")
        }

        // Block 5 — task (always).
        let task = substitute(contract.task).trimmingCharacters(in: .whitespacesAndNewlines)
        blocks.append("===== YOUR TASK =====\nYou are \(speakerName). \(task)")

        // Block 6 — own-voice constraint. Pointless with a single agent:
        // there is no one else to speak for.
        if contract.ownVoice, scenario.agents.count > 1 {
            var line =
                "Write only your own response, in your own voice, as \(speakerName) "
                + "and no one else. Do not write, draft, continue, quote at length, "
                + "or reply on behalf of \(nameList(colleagues, conjunction: "or"))."
            if showedOtherOutput || showedTranscript {
                line +=
                    " Their contributions above are finished documents; "
                    + "you are adding one document of your own."
            }
            blocks.append(line)
        }

        // Block 7 — format, verbatim.
        let format = substitute(contract.format)
        if !format.isEmpty { blocks.append(format) }

        // Block 8 — closing reminder (always).
        blocks.append(
            "Reminder: you are \(speakerName). Respond as \(speakerName) and as no one else.")

        return blocks.joined(separator: "\n\n")
    }

    /// The four substitutions a contract's text may use (spec §1.3). The
    /// layout placeholders — `{{scenario.materials}}`, `{{agent.context}}`,
    /// `{{outputs.*}}` — are deliberately absent: they have canonical slots,
    /// and `validate` refuses a contract that tries to place them by hand.
    static func contractSubstitutions(
        _ text: String,
        scenario: MultiAgentScenario,
        turn: MultiAgentScenario.Turn,
        speakerName: String
    ) -> String {
        var out = text
        for (key, value) in [
            ("{{scenario.name}}", scenario.name),
            ("{{scenario.description}}", scenario.description),
            ("{{agent.name}}", speakerName),
            ("{{turn.title}}", turn.title),
        ] {
            out = out.replacingOccurrences(of: key, with: value)
        }
        return out
    }

    /// `"Ben"`, `"Ben and Cal"`, `"Ben, Cal, and Dee"` — Oxford comma at three
    /// or more. `conjunction` is `"and"` for the roll call and `"or"` for the
    /// own-voice prohibition.
    static func nameList(_ names: [String], conjunction: String) -> String {
        switch names.count {
        case 0: ""
        case 1: names[0]
        case 2: "\(names[0]) \(conjunction) \(names[1])"
        default:
            names.dropLast().joined(separator: ", ") + ", \(conjunction) " + (names.last ?? "")
        }
    }

    /// Output label → the turn that produces it, restricted to turns STRICTLY
    /// EARLIER than `turn`. A turn absent from the script (one built in a
    /// test) sees the whole script as earlier. Duplicate labels resolve the
    /// way the run loop's `outputsByLabel` does: the later turn wins.
    static func earlierProducers(
        scenario: MultiAgentScenario,
        before turn: MultiAgentScenario.Turn
    ) -> [String: MultiAgentScenario.Turn] {
        let limit = scenario.turns.firstIndex { $0.id == turn.id } ?? scenario.turns.count
        var out: [String: MultiAgentScenario.Turn] = [:]
        for (index, candidate) in scenario.turns.enumerated() where index < limit {
            out[normalizedOutputLabel(turn: candidate, index: index)] = candidate
        }
        return out
    }

    /// Which renderer a turn goes through, as stamped on its record.
    static func promptRenderer(for turn: MultiAgentScenario.Turn) -> String {
        turn.contract == nil ? "template-v1" : "contract-v1"
    }

    /// Internal, not private: the cross-engine render fixture replays a
    /// scenario through the REAL routing and label rules rather than a copy
    /// of them that could drift.
    static func routedAgentIDs(
        for turn: MultiAgentScenario.Turn,
        agents: [MultiAgentScenario.Agent]
    ) -> [String] {
        switch turn.routing {
        case .all:
            return agents.map(\.id)
        case .speakerOnly:
            return [turn.speakerAgentID]
        case .selected:
            return turn.routedAgentIDs
        case .none:
            return []
        }
    }

    static func normalizedOutputLabel(
        turn: MultiAgentScenario.Turn,
        index: Int
    ) -> String {
        let explicit = turn.outputLabel.trimmingCharacters(in: .whitespacesAndNewlines)
        if !explicit.isEmpty { return explicit }
        return "turn_\(index + 1)"
    }

    // MARK: - What a seat passes on (issue #15)

    /// How a thinking turn's text was read (issue #15). Server twin: the
    /// `REASONING_*` values in `multi_agent`.
    public enum ReasoningStatus: String, Sendable, Equatable {
        /// The reasoning block closed, and what followed it is the answer.
        case complete
        /// A token limit ended the turn before its reasoning closed. Nothing
        /// was passed on.
        case cutOff
        /// The seat stopped by itself before its reasoning closed. Nothing
        /// was passed on.
        case unfinished
        /// A reasoning tag appeared where the answer should be, so reasoning
        /// could not be told from answer. Nothing was passed on.
        case unclear
        /// The template leaves the opening tag to the model and the text
        /// carries no tag anywhere, so the whole text is the answer.
        case notFound

        /// Whether nothing from a turn with this status reaches any seat.
        public var withheld: Bool { self == .cutOff || self == .unfinished || self == .unclear }
    }

    /// What one turn said: the answer other seats may read, the reasoning
    /// they may not, and (for a thinking turn) how the two were told apart.
    public struct TurnText: Sendable, Equatable {
        public let answer: String
        public let reasoning: String?
        public let status: ReasoningStatus?
        /// An `unclear` turn's whole text, kept apart from reasoning and
        /// answer alike; none of it is passed on.
        public let withheldText: String?
        /// A recorded status this engine does not know. Such a turn passes
        /// nothing on: unknown fails closed.
        let unrecognizedStatus: Bool

        public init(
            answer: String, reasoning: String? = nil, status: ReasoningStatus? = nil,
            withheldText: String? = nil
        ) {
            self.answer = answer
            self.reasoning = reasoning
            self.status = status
            self.withheldText = withheldText
            self.unrecognizedStatus = false
        }

        /// A record's own text, for replay on resume.
        init(answer: String, reasoning: String?, status: String?, withheldText: String?) {
            self.answer = answer
            self.reasoning = reasoning
            self.status = status.flatMap(ReasoningStatus.init(rawValue:))
            self.withheldText = withheldText
            self.unrecognizedStatus = status != nil && self.status == nil
        }

        /// Whether this turn's answer reaches any seat. An allow-list: a
        /// thinking turn passes on only when `complete` or `notFound`.
        public var passedOn: Bool {
            guard !unrecognizedStatus else { return false }
            guard let status else { return true }
            return status == .complete || status == .notFound
        }
    }

    /// Split one turn's generated text into answer and reasoning. When in
    /// doubt, nothing is passed on.
    ///
    /// A seat that was not thinking said exactly what it generated. A
    /// thinking seat's text is read by what its template does
    /// (`opensInPrompt`, the record's `thinkOpenInPrompt`): when it opens the
    /// block in the prompt, or the record has not probed it (nil), the first
    /// `</think>` is the boundary and no `</think>` withholds the turn; when
    /// it leaves the tag to the model (false), a leading `<think>` opens the
    /// block, text with no tag anywhere is the answer (`notFound`), and a
    /// tag anywhere else is `unclear`. An answer that still holds a reasoning
    /// tag is `unclear` too. Server twin: `multi_agent.turn_text`, pinned by
    /// `reasoning-split.json`.
    public static func turnText(
        _ output: String, thinking: Bool, finishReason: String?,
        opensInPrompt: Bool? = nil
    ) -> TurnText {
        guard thinking else { return TurnText(answer: output) }
        let neverClosed: ReasoningStatus =
            finishReason.map(ExperimentTasks.FinishReason.isCutOff) == true ? .cutOff : .unfinished
        let opened = ReasoningSplit.leadingOpenEnd(output)
        let start: Int
        let close: Int
        if opensInPrompt != false {
            guard let found = ReasoningSplit.firstClose(output) else {
                return TurnText(
                    answer: "", reasoning: ReasoningSplit.slice(output, opened ?? 0),
                    status: neverClosed)
            }
            close = found
            start = opened.map { $0 <= found ? $0 : 0 } ?? 0
        } else {
            guard let leading = opened else {
                if ReasoningSplit.hasTag(output) {
                    return TurnText(answer: "", status: .unclear, withheldText: output)
                }
                return TurnText(answer: output, status: .notFound)
            }
            start = leading
            guard let found = ReasoningSplit.firstClose(output, from: start) else {
                return TurnText(
                    answer: "", reasoning: ReasoningSplit.slice(output, start),
                    status: neverClosed)
            }
            close = found
        }
        let answer = ReasoningSplit.leadingWhitespaceRemoved(
            ReasoningSplit.slice(output, close + ReasoningSplit.closeTag.count))
        if ReasoningSplit.hasTag(answer) {
            return TurnText(answer: "", status: .unclear, withheldText: output)
        }
        return TurnText(
            answer: answer, reasoning: ReasoningSplit.slice(output, start, close),
            status: .complete)
    }

    /// One thinking turn's `TurnText` from the study's own reading of it
    /// (`AnswerReading.read`, from the sampled ids), so a panel and a study
    /// read the same generation alike. A generation that never got past its
    /// reasoning passes nothing on (`cutOff` under a token limit, else
    /// `unfinished`) and keeps its reasoning; one that answered with no block
    /// is `notFound`, its answer passed on as written; otherwise it is
    /// `complete`, its answer (leading whitespace removed, possibly empty)
    /// passed on. An answer that carries a reasoning tag is `unclear` and is
    /// withheld whole. Server twin: `multi_agent.turn_of_reading`, pinned by
    /// the `panelTurns` cases of `answer-reading.json`.
    public static func turnOfReading(
        _ reading: AnswerReading, output: String, finishReason: String?
    ) -> TurnText {
        let cut = finishReason.map(ExperimentTasks.FinishReason.isCutOff) == true
        guard reading.reachedAnswer == true else {
            if reading.status == .unclear {
                return TurnText(
                    answer: "", status: cut ? .cutOff : .unclear, withheldText: output)
            }
            return TurnText(
                answer: "", reasoning: reading.reasoning ?? "",
                status: cut ? .cutOff : .unfinished)
        }
        var answer = reading.answer ?? ""
        if reading.reasoning != nil {
            answer = ReasoningSplit.leadingWhitespaceRemoved(answer)
        }
        if ReasoningSplit.hasTag(answer) {
            return TurnText(answer: "", status: .unclear, withheldText: output)
        }
        guard let reasoning = reading.reasoning else {
            return TurnText(answer: answer, status: .notFound)
        }
        return TurnText(answer: answer, reasoning: reasoning, status: .complete)
    }

    /// Whether a seat that asks to think should be taken to think, for the
    /// older-engine checks: yes, unless a PROBED record for exactly this
    /// model and revision says its template has no thinking switch — never
    /// the id heuristic, never another revision's record. Server twin:
    /// `multi_agent._template_thinks`.
    static func templateThinks(modelID: String, revision: String?) -> Bool {
        let url = ModelCapabilitiesStore.recordURL(
            modelID: modelID, revision: revision, root: ExperimentStore.workspaceRoot)
        guard FileManager.default.fileExists(atPath: url.path),
            let record = try? ModelCapabilitiesStore.read(url)
        else { return true }
        return !(record.source == .probe && record.detected.thinkingSwitch == .unsupported)
    }

    /// Everything one turn passes on and records, decided in one place for
    /// the live and the replay path alike. Server twin:
    /// `multi_agent.TurnOutcome`.
    public struct TurnOutcome: Sendable {
        public let said: TurnText
        public let label: String
        public let routed: [String]
        /// `(reader id, context entry)`, in routing order.
        public let entries: [(reader: String, entry: String)]
        public let endpoint: TurnEndpointStamp?
        public let voiceLint: VoiceLintStamp
    }

    /// What one turn passes on, and the record fields that say so. Pure.
    /// Server twin: `multi_agent.turn_outcome`.
    public static func turnOutcome(
        scenario: MultiAgentScenario, turn: MultiAgentScenario.Turn, index: Int,
        said: TurnText
    ) -> TurnOutcome {
        let label = normalizedOutputLabel(turn: turn, index: index)
        let speaker = scenario.agents.first { $0.id == turn.speakerAgentID }
            ?? MultiAgentScenario.Agent(id: turn.speakerAgentID, name: turn.speakerAgentID, baseModelID: "")
        let routed = said.passedOn ? routedAgentIDs(for: turn, agents: scenario.agents) : []
        let entries = routed.map { reader in
            (reader: reader, entry: contextEntry(
                turn: turn, outputLabel: label, speaker: speaker,
                output: routedText(scenario: scenario, said: said, own: reader == speaker.id),
                reader: reader))
        }
        return TurnOutcome(
            said: said, label: label, routed: routed, entries: entries,
            // Only a complete turn has reasoning told apart from an answer.
            endpoint: endpointStamp(
                for: turn, output: said.answer,
                reasoning: said.status == .complete ? said.reasoning : nil),
            voiceLint: voiceLintStamp(for: turn, output: said.answer, agents: scenario.agents))
    }

    /// One generated turn, from its raw text and its seat's facts, to what
    /// it passes on and records. Server twin: `multi_agent.play_turn`.
    public static func playTurn(
        scenario: MultiAgentScenario, turn: MultiAgentScenario.Turn, index: Int,
        text: String, thinking: Bool, finishReason: String?, opensInPrompt: Bool?
    ) -> TurnOutcome {
        turnOutcome(
            scenario: scenario, turn: turn, index: index,
            said: turnText(
                text, thinking: thinking, finishReason: finishReason,
                opensInPrompt: opensInPrompt))
    }

    /// Framing of a seat's OWN earlier turn when the panel shows it its
    /// reasoning. Plain labels rather than `<think>` tags: the entry is
    /// user-turn text. Server twin: `multi_agent.own_reasoning_text`.
    static let ownReasoningHeading =
        "Your reasoning at the time (the other participants did not see it):"
    static let ownAnswerHeading = "What you wrote:"

    public static func ownReasoningText(reasoning: String, answer: String) -> String {
        "\(ownReasoningHeading)\n\(ReasoningSplit.trimmingWhitespace(reasoning))\n\n"
            + "\(ownAnswerHeading)\n\(answer)"
    }

    /// The text of one routed entry for its reader: the answer, or — for the
    /// speaker itself, when the panel declares it — the answer with its
    /// reasoning.
    static func routedText(scenario: MultiAgentScenario, said: TurnText, own: Bool) -> String {
        if own, scenario.showsOwnReasoning, let reasoning = said.reasoning,
            !ReasoningSplit.trimmingWhitespace(reasoning).isEmpty
        {
            return ownReasoningText(reasoning: reasoning, answer: said.answer)
        }
        return said.answer
    }

    /// The agent file a seat is cast with, decoded: refused, by the seat's
    /// name, when the file has a problem (fields that disagree, an unknown
    /// level, or two accounts of how it was made), as the server's
    /// `ModelVariant.from_file` refuses it, so a seat never plays on a file
    /// that says two things. Decoding itself records the problem rather than
    /// throwing (`ModelVariantArtifact.fileProblem`).
    static func seatAgent(
        _ agent: MultiAgentScenario.Agent, at url: URL
    ) throws -> ModelVariantArtifact {
        let variant = try JSONDecoder().decode(
            ModelVariantArtifact.self, from: Data(contentsOf: url))
        // Server twin: `agent_identity.seat_file_problem`, the same sentence.
        if let problem = variant.fileProblem {
            throw ExperimentError.refusing(
                .studyDeclaration, "seat '\(agent.name)': \(problem)",
                repair: ModelVariantArtifact.seatAgentRepair)
        }
        return variant
    }

    /// The reasoning one seat's turn runs under, decided in one place for the
    /// run loop: the seat's `(effort, budget)` (`seatReasoning`); off, with no
    /// budget, when an exact-revision probe says the template has no thinking
    /// switch (`templateThinks`, N3 — only a probe clears a seat that asks to
    /// think); and the level the turn records, which is what that effort
    /// reaches the model's input as in the mode the seat's turn renders with
    /// (`renderedReasoningEffort`, issue #16: a level the template ignores
    /// renders as plain `on`, a template without a thinking switch renders
    /// none, and a seat in raw completion, which bypasses the template, can
    /// only be switched on or off). `promptMode` is the seat's, as
    /// `runtimeSettings` resolved it for the generation. Server twin: the
    /// reasoning lines of `multi_agent.run_scenario`, which stamp
    /// `rendered_effort`.
    /// Whether the template a seat's turn renders through reasons whatever
    /// the seat declares: it takes an effort level and has no switch, by a
    /// probed record. Such a seat's turn is split like any thinking seat's,
    /// so its reasoning is never passed on. Server twin:
    /// `prompt_render.template_always_reasons`.
    static func templateAlwaysReasons(
        modelID: String, promptMode: ExperimentManifest.PromptMode
    ) -> Bool {
        let record = PromptRendering.capabilities(for: modelID)
        return promptMode != .rawCompletion && record.isProbed && record.isEffortOnly
    }

    static func turnReasoning(
        for agent: MultiAgentScenario.Agent, modelID: String, revision: String?,
        promptMode: ExperimentManifest.PromptMode,
        studyEffort: ReasoningEffort?, studyBudget: Int?
    ) throws -> (effort: ReasoningEffort, budget: Int?, recorded: ReasoningEffort) {
        var (effort, budget) = try seatReasoning(
            for: agent, studyEffort: studyEffort, studyBudget: studyBudget)
        // A template that takes an effort level and has no switch reasons
        // whatever the seat declares, so the seat keeps its level and budget
        // (server twin: `prompt_render.template_always_reasons`).
        let alwaysReasons = templateAlwaysReasons(modelID: modelID, promptMode: promptMode)
        if !templateThinks(modelID: modelID, revision: revision) && !alwaysReasons {
            (effort, budget) = (.off, nil)
        }
        // Read through the record the renderer itself reads
        // (`PromptRendering.capabilities(for:)`: the one registered at load,
        // else the id heuristic) and by the rule of the renderer the seat's
        // mode selects, so the stamp says what reached the model's input. A
        // turn played as thinking never records off: when no level could
        // reach a thinking switch it records `on`.
        let rendered = ModelVariantArtifact.renderedReasoningEffort(
            effort, modelID: modelID, promptMode: promptMode)
        return (effort, budget, effort.isOn && !rendered.isOn ? .on : rendered)
    }

    /// `(effort, reasoning budget)` one seat's turns generate under.
    ///
    /// Whether, and how hard, a seat thinks belongs to whoever sits in it: an
    /// agent's own level (`ModelVariantArtifact.resolvedReasoningEffort`,
    /// issue #16), or — for a bare seat — the study's `reasoningEffort`, as
    /// an ordinary study's baseline follows it (issue #15). The budget is the
    /// study's, applied only when the seat thinks. Server twin:
    /// `multi_agent.seat_reasoning`.
    static func seatReasoning(
        for agent: MultiAgentScenario.Agent, studyEffort: ReasoningEffort?,
        studyBudget: Int?
    ) throws -> (effort: ReasoningEffort, budget: Int?) {
        let effort: ReasoningEffort
        if let path = agent.variantArtifactPath {
            let variant = try seatAgent(agent, at: ModelVariantStore.absoluteURL(path))
            // The ONE reading of an agent's level (issue #16): its declared
            // `reasoningEffort`, else its legacy thinking switch's meaning, as
            // `StudySampling.reasoningEffort` reads it for an agent arm.
            effort = variant.resolvedReasoningEffort
        } else {
            effort = studyEffort ?? .off
        }
        return (effort, effort.isOn ? studyBudget : nil)
    }

    /// `(temperature, source)` one seat's turns generate at: `panelSeat` for
    /// a seat that declares its own, else `study` when a study runs the
    /// panel and `panel` when it runs on its own. The agent file's
    /// temperature is never read. Server twin: `multi_agent.seat_temperature`.
    static func seatTemperature(
        _ agent: MultiAgentScenario.Agent, studyTemperature: Double, studyOwned: Bool
    ) -> (temperature: Double, source: String) {
        if let own = agent.temperature { return (own, "panelSeat") }
        return (studyTemperature, studyOwned ? "study" : "panel")
    }

    /// Why a seat's declared temperature cannot run, or nil. Checked by
    /// `validate`, never on decode. Server twin:
    /// `multi_agent.seat_temperature_problem`; the wording is shared.
    static func seatTemperatureProblem(_ agent: MultiAgentScenario.Agent) -> String? {
        guard let value = agent.temperature else { return nil }
        guard value.isFinite, value >= 0 else {
            return "seat '\(agent.name)' declares temperature \(formatTemperature(value)); a "
                + "seat's temperature must be 0 or more (0 is greedy), or left out to use "
                + "the study's temperature"
        }
        return nil
    }

    /// Seats whose declared temperature equals the study's, in seat order: a
    /// declaration that changes nothing. Said by `experiment verify` for a
    /// panel study. Server twin: `multi_agent.seat_temperature_advisories`.
    public static func seatTemperatureAdvisories(
        _ scenario: MultiAgentScenario, studyTemperature: Double
    ) -> [String] {
        scenario.agents.compactMap { agent in
            guard let value = agent.temperature, value == studyTemperature else { return nil }
            return "seat '\(agent.name)' declares temperature \(formatTemperature(value)), "
                + "which is the study's temperature, so the declaration changes nothing. "
                + "Remove it from the panel, or give the seat the different temperature "
                + "you meant."
        }
    }

    /// `seatTemperatureAdvisories` for the panel a multi-agent study pins,
    /// against the study's temperature — what `experiment verify` says. A
    /// study that pins no readable panel says nothing here. Server twin:
    /// `multi_agent.study_seat_temperature_advisories`.
    public static func studySeatTemperatureAdvisories(
        _ manifest: ExperimentManifest
    ) -> [String] {
        guard manifest.studyKind == .multiAgent,
            let path = manifest.multiAgentScenarioPath, !path.isEmpty,
            let data = try? Data(contentsOf: ExperimentStore.resolveProjectPath(path)),
            let scenario = try? JSONDecoder().decode(MultiAgentScenario.self, from: data)
        else { return [] }
        return seatTemperatureAdvisories(scenario, studyTemperature: manifest.temperature)
    }

    /// One way an engine from before issue #15 plays a panel differently.
    /// Server twin: the `(kind, seat name)` pairs of
    /// `multi_agent.panel_rule_changes`.
    public struct RuleChange: Sendable, Equatable {
        public static let reasoningPassedOn = "reasoningPassedOn"
        public static let seatWouldNotThink = "seatWouldNotThink"
        public static let temperatureIgnored = "temperatureIgnored"
        public let kind: String
        public let seat: String
        public init(_ kind: String, _ seat: String) {
            self.kind = kind
            self.seat = seat
        }
    }

    /// What an engine from before issue #15 would run differently in this
    /// panel, in seat order (temperature, then thinking, per seat), or []
    /// when the two run it alike: an agent seat that thinks (its reasoning
    /// would be passed on), a bare seat under a thinking study (it would not
    /// think), or a seat temperature that differs from the study's (it would
    /// be ignored). Throws when an agent file cannot be read. Server twin:
    /// `multi_agent.panel_rule_changes`.
    public static func panelRuleChanges(
        _ scenario: MultiAgentScenario, studyEffort: ReasoningEffort?,
        studyTemperature: Double, seats: Set<String>? = nil, studyRevision: String? = nil
    ) throws -> [RuleChange] {
        var out: [RuleChange] = []
        for agent in scenario.agents where seats?.contains(agent.id) ?? true {
            if let own = agent.temperature, own != studyTemperature {
                out.append(RuleChange(RuleChange.temperatureIgnored, agent.name))
            }
            let (effort, _) = try seatReasoning(
                for: agent, studyEffort: studyEffort, studyBudget: nil)
            guard effort.isOn else { continue }
            var modelID = agent.baseModelID
            var revision = studyRevision
            if let path = agent.variantArtifactPath,
                let data = try? Data(contentsOf: ModelVariantStore.absoluteURL(path)),
                let variant = try? JSONDecoder().decode(ModelVariantArtifact.self, from: data)
            {
                if !variant.baseModelID.isEmpty { modelID = variant.baseModelID }
                revision = variant.baseRevision ?? studyRevision
            }
            guard templateThinks(modelID: modelID, revision: revision) else { continue }
            out.append(RuleChange(
                agent.variantArtifactPath == nil
                    ? RuleChange.seatWouldNotThink : RuleChange.reasoningPassedOn,
                agent.name))
        }
        return out
    }

    /// One true consequence clause per change: what the older engine would
    /// do (`past: false`) or did (`past: true`). Server twin:
    /// `multi_agent.rule_change_clauses`.
    public static func ruleChangeClauses(_ changes: [RuleChange], past: Bool) -> [String] {
        changes.map { change in
            switch change.kind {
            case RuleChange.reasoningPassedOn:
                return "the reasoning of seat '\(change.seat)' "
                    + (past ? "was" : "would be") + " passed on to the other seats"
            case RuleChange.seatWouldNotThink:
                return "seat '\(change.seat)' " + (past ? "did not think" : "would not think")
            default:
                return "the temperature of seat '\(change.seat)' "
                    + (past ? "was" : "would be") + " ignored"
            }
        }
    }

    /// The panel a multi-agent study pins, decoded, or nil.
    static func pinnedPanel(_ manifest: ExperimentManifest) -> MultiAgentScenario? {
        guard manifest.studyKind == .multiAgent,
            let path = manifest.multiAgentScenarioPath, !path.isEmpty,
            let data = try? Data(contentsOf: ExperimentStore.resolveProjectPath(path))
        else { return nil }
        return try? JSONDecoder().decode(MultiAgentScenario.self, from: data)
    }

    /// `panelRuleChanges` for the panel a study pins, when `verb` plays its
    /// turns: [] for every other study or verb, and nil for a panel study
    /// whose panel or agent files cannot be read here — the caller refuses
    /// on an engine without the capability. Server twin:
    /// `multi_agent.submission_panel_rule_changes`.
    public static func submissionPanelRuleChanges(
        _ manifest: ExperimentManifest, verb: String
    ) -> [RuleChange]? {
        guard SubstrateRouting.matrixExecutingVerbs.contains(verb),
            manifest.studyKind == .multiAgent
        else { return [] }
        guard let scenario = pinnedPanel(manifest) else { return nil }
        return try? panelRuleChanges(
            scenario, studyEffort: manifest.resolvedReasoningEffort,
            studyTemperature: manifest.temperature, studyRevision: manifest.modelRevision)
    }

    /// Whether a panel study casts an agent that thinks: the panel's clause
    /// of the one budget predicate
    /// (`ModelVariantArtifact.budgetPermittedWithoutEffort`), under which it
    /// may declare `reasoningMaxTokens` with its own effort off (FR6). Server
    /// twin: `multi_agent.panel_seat_thinks`.
    public static func panelSeatThinks(_ manifest: ExperimentManifest) -> Bool {
        guard let scenario = pinnedPanel(manifest) else { return false }
        return seatThinks(
            in: scenario, studyRevision: manifest.modelRevision,
            frozen: manifest.status != .draft)
    }

    /// Whether `scenario` casts an agent that thinks, for the budget rule.
    /// A draft is read as the older-engine checks read it: a seat whose agent
    /// asks to think counts unless a probed record for its exact revision
    /// says the template cannot. A study that is no longer a draft is read by
    /// the rules it froze under, never by a record probed since (its own
    /// first run probes one): a seat counts when its agent's level is not
    /// off, or when its agent file is no longer the one it pins or cannot be
    /// read. The run still asks the template whether a seat really thinks.
    /// For a draft, false for a panel whose agent files cannot be read.
    /// Server twin:
    /// `multi_agent.panel_seat_thinks`.
    static func seatThinks(
        in scenario: MultiAgentScenario, studyRevision: String?, frozen: Bool
    ) -> Bool {
        if frozen {
            for agent in scenario.agents {
                // An empty path is a bare seat, as the server reads it.
                guard let path = agent.variantArtifactPath, !path.isEmpty else { continue }
                // An agent whose file is no longer the one the seat pins
                // (saved in place after the freeze, or gone) counts as
                // thinking: the study froze with this budget allowed, and an
                // edit made since must never stop it verifying.
                if let pinned = agent.variantArtifactHash, !pinned.isEmpty {
                    let current = (try? Data(contentsOf: ModelVariantStore.absoluteURL(path)))
                        .map { SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined() }
                    if current != pinned { return true }
                }
                // Per seat: a file that cannot be read, pinned or not, counts
                // as thinking too, and never hides the seats after it.
                guard
                    let reasoning = try? seatReasoning(
                        for: agent, studyEffort: .off, studyBudget: nil)
                else { return true }
                if reasoning.effort.isOn { return true }
            }
            return false
        }
        guard
            let changes = try? panelRuleChanges(
                scenario, studyEffort: .off, studyTemperature: scenario.temperature,
                studyRevision: studyRevision)
        else { return false }
        return changes.contains { $0.kind == RuleChange.reasoningPassedOn }
    }

    /// Each seat's effective temperature in the panel a study pins: its own
    /// declaration, else the study's. [] when there is no readable panel.
    /// Server twin: `multi_agent.panel_seat_temperatures`.
    public static func panelSeatTemperatures(_ manifest: ExperimentManifest) -> [Double] {
        guard let scenario = pinnedPanel(manifest) else { return [] }
        // Only seats that speak generate anything.
        let speakers = Set(scenario.turns.map(\.speakerAgentID))
        return scenario.agents.filter { speakers.contains($0.id) }
            .map { $0.temperature ?? manifest.temperature }
    }

    /// Python's `{:g}` for the values a temperature takes.
    static func formatTemperature(_ value: Double) -> String {
        String(format: "%g", value)
    }

    /// A refusal when finishing this transcript would mix two routing
    /// rules, or nil: a finished turn an engine from before issue #15 wrote
    /// (no `reasoningEffort`), by a seat a change touches. Server twin:
    /// `multi_agent.resume_rule_problem`; the wording is shared.
    static func resumeRuleRefusal(
        scenario: MultiAgentScenario,
        completed: [String: MultiAgentTurnResult],
        studyEffort: ReasoningEffort?,
        studyTemperature: Double = 0,
        studyRevision: String? = nil
    ) -> ExperimentError? {
        let old = completed.values.filter { $0.reasoningEffort == nil }
        guard !old.isEmpty,
            let changes = try? panelRuleChanges(
                scenario, studyEffort: studyEffort, studyTemperature: studyTemperature,
                seats: Set(old.map(\.speakerAgentID)), studyRevision: studyRevision),
            !changes.isEmpty
        else { return nil }
        return .refusing(
            .manifestEpoch,
            "this transcript was started by an earlier engine, under which "
                + ruleChangeClauses(changes, past: true).joined(separator: "; ")
                + ". This engine runs the panel differently, so finishing the "
                + "transcript would mix two rules in one transcript, and it was not resumed.",
            repair: "Start a new run of the study without resuming, or finish this run "
                + "on the engine release that started it.")
    }

    /// One transcript entry, rendered FOR A PARTICULAR READER (spec §3.1).
    ///
    /// The same output is a different thing to different readers: to everyone
    /// else it is a colleague's document, and to its author it is the thing
    /// they themselves wrote. Rendering both the same way — `— Judge Marsden`
    /// either way — is what taught the model to continue its own prior turn in
    /// the third person, and then to continue everyone else's. So the entry is
    /// computed per RECEIVING agent, not once per turn.
    static func contextEntry(
        turn: MultiAgentScenario.Turn,
        outputLabel: String,
        speaker: MultiAgentScenario.Agent,
        output: String,
        reader readerID: String
    ) -> String {
        let attribution =
            readerID == speaker.id
            ? "your own earlier output (\(speaker.name))"
            : speaker.name
        return """
            [\(outputLabel)] \(turn.title) — \(attribution)
            \(output)
            """
    }

    /// Turns a previous attempt finished, by turn id. A torn final line is
    /// discarded rather than repaired — half a turn is not a turn, and
    /// trusting it would poison every turn after it.
    static func completedTurns(at url: URL) -> [String: MultiAgentTurnResult] {
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return [:] }
        let decoder = JSONDecoder()
        var out: [String: MultiAgentTurnResult] = [:]
        for line in text.split(separator: "\n", omittingEmptySubsequences: true) {
            guard
                let turn = try? decoder.decode(
                    MultiAgentTurnResult.self, from: Data(line.utf8))
            else { continue }
            out[turn.turnID] = turn
        }
        return out
    }

    /// Cut the file back to its last COMPLETE line. Skipping a torn tail is
    /// not enough: the fragment stays on disk and the next append lands on the
    /// same line, leaving a permanently malformed record that whatever parses
    /// turns.jsonl strictly will die on later, far from the kill that caused it.
    static func truncateTornTail(at url: URL) {
        guard let data = try? Data(contentsOf: url), !data.isEmpty else { return }
        guard data.last != UInt8(ascii: "\n") else { return }
        let newline = data.lastIndex(of: UInt8(ascii: "\n"))
        let tailStart = newline.map { data.index(after: $0) } ?? data.startIndex
        let tail = Data(data[tailStart...])
        // Complete JSON that merely lost its newline is a FINISHED turn.
        // Terminate it instead of discarding it.
        if (try? JSONDecoder().decode(MultiAgentTurnResult.self, from: tail)) != nil {
            try? (data + Data("\n".utf8)).write(to: url, options: .atomic)
            return
        }
        if let newline {
            try? Data(data[...newline]).write(to: url, options: .atomic)
        } else {
            try? Data().write(to: url, options: .atomic)
        }
    }

    private static func makeRunDirectory(scenario: MultiAgentScenario) throws -> URL {
        let directory = try VectorCatalog.makeUniqueRunDirectory(
            slug: "multi-agent-\(FineTuneStore.slugify(scenario.name))-run",
            under: VectorCatalog.runsDirectory)
        try RunMetadata.write(
            runType: "multi-agent", to: directory, modelID: scenario.baseModelID)
        return directory
    }

    private static func warningKey(_ warning: MultiAgentRunWarning) -> String {
        [
            warning.agentName,
            warning.variantArtifactPath ?? "",
            warning.expectedHash ?? "",
            warning.actualHash ?? "",
        ].joined(separator: "|")
    }

    /// Marks a run stopped by the user — deliberately a DIFFERENT artifact
    /// from error.json, so a stop never reads as a crash and never enters the
    /// analysis path as a measurement.
    private static func writeCancellationNote(
        scenario: MultiAgentScenario, runDirectory: URL,
        turnIndex: Int, turnTitle: String
    ) {
        let note = [
            "cancelled": true,
            "task": "multi-agent scenario run",
            "scenarioName": scenario.name,
            "stoppedAtTurnIndex": turnIndex,
            "stoppedAtTurnTitle": turnTitle,
            "cancelledAt": ISO8601DateFormatter().string(from: Date()),
        ] as [String: Any]
        guard
            let data = try? JSONSerialization.data(
                withJSONObject: note, options: [.prettyPrinted, .sortedKeys])
        else { return }
        try? data.write(to: runDirectory.appending(component: "cancelled.json"))
    }

    private static func writeFailure(
        scenario: MultiAgentScenario,
        runDirectory: URL,
        turnIndex: Int?,
        turnTitle: String?,
        speakerName: String?,
        error: any Error
    ) -> MultiAgentRunErrorReport {
        let report = MultiAgentRunErrorReport(
            scenarioName: scenario.name,
            runDirectory: runDirectory.path,
            failedAt: ISO8601DateFormatter().string(from: Date()),
            turnIndex: turnIndex,
            turnTitle: turnTitle,
            speakerName: speakerName,
            error: String(describing: error))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try? encoder.encode(report).write(to: runDirectory.appending(component: "error.json"))
        return report
    }

    private static func hash(_ scenario: MultiAgentScenario) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = (try? encoder.encode(scenario)) ?? Data()
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private static func markdownTranscript(
        scenario: MultiAgentScenario,
        results: [MultiAgentTurnResult]
    ) -> String {
        var lines: [String] = [
            "# \(scenario.name)",
            "",
            scenario.description,
            "",
            "## Turns",
        ]
        for result in results {
            lines.append("")
            lines.append("### \(result.turnIndex). \(result.title)")
            lines.append("")
            lines.append("Speaker: \(result.speakerName)")
            lines.append("Routed to: \(result.routedAgentIDs.joined(separator: ", "))")
            lines.append("")
            // A thinking turn's reasoning, shown for the reader and labelled
            // as what it is: the other seats never read it (issue #15).
            if let status = result.reasoningStatus,
                !TurnText(
                    answer: result.output, reasoning: result.reasoning, status: status,
                    withheldText: result.withheldText
                ).passedOn
            {
                lines.append(
                    "_Nothing from this turn was passed on (reasoning status "
                        + "\(status)). What it wrote:_")
                lines.append("")
                lines.append(result.reasoning ?? result.withheldText ?? "")
                lines.append("")
            } else if let reasoning = result.reasoning, !reasoning.isEmpty {
                lines.append("_Reasoning (not passed on to the other seats):_")
                lines.append("")
                lines.append(reasoning)
                lines.append("")
                lines.append("_Answer:_")
                lines.append("")
            }
            lines.append(result.output)
        }
        return lines.joined(separator: "\n")
    }
}
