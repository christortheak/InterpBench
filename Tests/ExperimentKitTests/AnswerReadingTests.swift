import CryptoKit
import Foundation
import SteeringKit
import Testing

@testable import ExperimentKit

/// A generation that reasons is scored by its ANSWER, never by its reasoning
/// (`AnswerReading`), on the Mac engine.
///
/// The review's case: a model reasons "NO because the sky" and then answers
/// YES. Every reader that scores the answer — the categorical choice and the
/// numeric parse, generated-text battery grading, the attention check, the
/// paired judge's two sides, the per-response coder, and the re-read of
/// stored choices — must read YES (incorrect against a reference of NO), NO
/// (correct), and, for a reply that stops without an answer, nothing at all.
///
/// The hand-authored cross-engine contract
/// `Tests/Fixtures/cross-engine/answer-reading.json` holds this engine and
/// the Python engine (`Server/tests/test_answer_reading_cross_engine.py`) to
/// the same readings.
@Suite(.serialized) struct AnswerReadingTests {

    static let reasoning = "NO because the sky"
    static let inlineRows = [
        "<think>\n\(reasoning)\n</think>\n\nYES",
        "<think>\n\(reasoning)\n</think>\n\nNO",
        "<think>\n\(reasoning)\n</think>\n\n",
    ]
    static let promptOpenedRows = [
        "\(reasoning)\n</think>\n\nYES",
        "\(reasoning)\n</think>\n\nNO",
        "\(reasoning)\n</think>\n\n",
    ]
    /// What each review row must read as: (choice, correct, status).
    static let expected: [(String?, Bool, AnswerReading.Status)] = [
        ("YES", false, .answered), ("NO", true, .answered), (nil, false, .noAnswer),
    ]
    static let options = ["YES", "NO"]
    static let reference = "NO"

    // MARK: - The cross-engine contract

    private static let fixtureURL = CodeResources.compiledCheckoutPath.appending(
        components: "Tests", "Fixtures", "cross-engine", "answer-reading.json")

    private func contract() throws -> [String: Any] {
        try #require(
            try JSONSerialization.jsonObject(with: Data(contentsOf: Self.fixtureURL))
                as? [String: Any])
    }

    /// A JSON value that may be null.
    private func string(_ value: Any?) -> String? { value as? String }
    private func bool(_ value: Any?) -> Bool? { value as? Bool }

    @Test func everyGenerationReadsAsTheContractSays() throws {
        let fixture = try contract()
        let options = try #require(fixture["options"] as? [String])
        let reference = try #require(fixture["reference"] as? String)
        let cases = try #require(fixture["read"] as? [[String: Any]])
        #expect(cases.count >= 20)
        for entry in cases {
            let label = try #require(entry["label"] as? String)
            let output = try #require(entry["output"] as? String)
            let finish = string(entry["finishReason"])
            let decoded = string(entry["decodedAnswer"])
            let reading = AnswerReading.read(
                output, reasoning: try #require(entry["reasoning"] as? Bool),
                finishReason: finish, opensInPrompt: bool(entry["opensInPrompt"]),
                tokenIDs: entry["tokenIDs"] as? [Int],
                thinkCloseID: entry["thinkCloseID"] as? Int,
                decode: decoded.map { text in { _ in text } })
            let expect = try #require(entry["expect"] as? [String: Any])
            #expect(reading.status?.rawValue == string(expect["answerStatus"]), "\(label)")
            #expect(reading.answer == string(expect["answer"]), "\(label)")
            #expect(reading.reasoning == string(expect["reasoning"]), "\(label)")
            // What the readers that score the answer read from it.
            let cut = finish.map(ExperimentTasks.FinishReason.isCutOff) ?? false
            let choice =
                reading.hasAnswer
                ? Judicial.parseChoice(reading.text, options: options, truncated: cut) : nil
            #expect(choice == string(expect["parsedChoice"]), "\(label)")
            let correct =
                reading.hasAnswer
                && CapabilityBattery.isCorrect(
                    response: reading.text, answer: reference, grading: .yesNo)
            #expect(correct == (expect["correct"] as? Bool), "\(label)")
            #expect(reading.text == string(expect["judgedText"]), "\(label)")
            // The record factory's parse reads the same.
            let parses = ExperimentTasks.judicialParses(
                output: output, options: options, caseFamily: nil, hitTokenCap: cut,
                answerReading: reading.structured ? reading : nil)
            #expect(parses.parsedChoice == .some(choice), "\(label)")
        }
    }

    /// A panel turn is read from the same token-aware reading a study makes
    /// (seventh review, R3): a literal `</think>` in the reasoning never
    /// routes the rest of the reasoning, and never withholds a real answer.
    /// Server twin: `test_a_panel_turn_reads_as_the_study_does`.
    @Test func everyPanelTurnReadsAsTheStudyDoes() throws {
        let fixture = try contract()
        let section = try #require(fixture["panelTurns"] as? [String: Any])
        let pieces = try #require(section["pieces"] as? [String: String])
        let decode: ([Int]) -> String = { ids in
            ids.map { pieces[String($0)] ?? "" }.joined()
        }
        let cases = try #require(section["cases"] as? [[String: Any]])
        #expect(cases.count >= 8)
        for entry in cases {
            let label = try #require(entry["label"] as? String)
            let output = try #require(entry["output"] as? String)
            let finish = string(entry["finishReason"])
            let reading = AnswerReading.read(
                output, reasoning: true, finishReason: finish,
                opensInPrompt: bool(entry["opensInPrompt"]),
                tokenIDs: entry["tokenIDs"] as? [Int],
                thinkCloseID: entry["thinkCloseID"] as? Int,
                decode: decode, decodeReasoning: decode)
            let expect = try #require(entry["expect"] as? [String: Any])
            #expect(reading.status?.rawValue == string(expect["answerStatus"]), "\(label)")
            #expect(reading.answer == string(expect["answer"]), "\(label)")
            let said = MultiAgentRunner.turnOfReading(
                reading, output: output, finishReason: finish)
            #expect(said.status?.rawValue == string(expect["reasoningStatus"]), "\(label)")
            #expect(said.answer == string(expect["panelAnswer"]), "\(label)")
            #expect(said.reasoning == string(expect["panelReasoning"]), "\(label)")
            #expect(said.withheldText == string(expect["withheldText"]), "\(label)")
            #expect(said.passedOn == bool(expect["passedOn"]), "\(label)")
        }
    }

    @Test func everyStoredRecordReadsAsTheContractSays() throws {
        let fixture = try contract()
        let cases = try #require(fixture["records"] as? [[String: Any]])
        #expect(cases.count >= 10)
        for entry in cases {
            let label = try #require(entry["label"] as? String)
            let record = try #require(entry["record"] as? [String: Any])
            let facts = (entry["facts"] as? [String: Any]).map {
                AnswerReading.RunFacts(
                    effort: ($0["effort"] as? String) ?? "off",
                    opensInPrompt: $0["opensInPrompt"] as? Bool)
            }
            let expect = try #require(entry["expect"] as? [String: Any])
            let reading = AnswerReading.ofRecord(record, facts: facts)
            #expect(reading.status?.rawValue == string(expect["answerStatus"]), "\(label)")
            #expect(reading.answer == string(expect["answer"]), "\(label)")
            // Why an older record's text cannot settle its reading (nil when
            // it can, and on the cases written before the kinds existed).
            #expect(reading.unsettled?.rawValue == string(expect["unsettled"]), "\(label)")
            let judged = try #require(expect["judgedText"] as? String)
            #expect(reading.text == judged, "\(label)")

            // The judge and the coder read the same through the decoded
            // evaluation record.
            var line = record
            line["condition"] = "baseline"
            line["seed"] = 1
            line["promptID"] = "q1"
            line["prompt"] = "hello"
            let data = try JSONSerialization.data(withJSONObject: line)
            let generation = try JSONDecoder().decode(
                ExperimentTasks.EvaluationGeneration.self, from: data)
            #expect(generation.answerText(facts: facts) == judged, "\(label)")

            // The attention check grades the same text, read under the run's
            // facts as the server's exclusions read it (nil grades the whole
            // output).
            let graded = ExperimentTasks.recordedAnswerText(jsonLine: data, facts: facts)
            #expect((graded ?? (record["output"] as? String ?? "")) == judged, "\(label)")
        }
    }

    @Test func aRunsSettingsDeclareItsEffort() throws {
        let cases = try #require(try contract()["settings"] as? [[String: Any]])
        for entry in cases {
            let settings = try #require(entry["settings"] as? [String: Any])
            #expect(
                AnswerReading.RunFacts.fromSettings(settings).effort
                    == entry["effort"] as? String, "\(entry["label"] ?? "")")
        }
    }

    // MARK: - The parses a run writes

    @Test func theReviewRowsParseFromTheAnswer() {
        for rows in [Self.inlineRows, Self.promptOpenedRows] {
            for (output, (choice, correct, status)) in zip(rows, Self.expected) {
                let reading = AnswerReading.read(
                    output, reasoning: true, finishReason: "stop",
                    opensInPrompt: rows == Self.promptOpenedRows)
                #expect(reading.status == status)
                let parses = ExperimentTasks.judicialParses(
                    output: output, options: Self.options, caseFamily: nil,
                    answerReading: reading)
                #expect(parses.parsedChoice == .some(choice))
                #expect((choice == Self.reference) == correct)
                // Before: the whole string parsed as the reasoning's NO.
                let whole = ExperimentTasks.judicialParses(
                    output: output, options: Self.options, caseFamily: nil)
                #expect(whole.parsedChoice == .some("NO"))
            }
        }
    }

    @Test func aNumberIsReadFromTheAnswerAndANoAnswerHasNone() {
        let output = "<think>\nmaybe 12 months\n</think>\n\n24 months."
        let reading = AnswerReading.read(output, reasoning: true, finishReason: "stop")
        let parses = ExperimentTasks.judicialParses(
            output: output, options: nil, caseFamily: "sentencing", answerReading: reading)
        #expect(parses.parsedMonths == .some(24))
        let none = AnswerReading.read(
            "<think>\nmaybe 12 months\n</think>\n", reasoning: true, finishReason: "stop")
        let unparsed = ExperimentTasks.judicialParses(
            output: "<think>\nmaybe 12 months\n</think>\n", options: nil,
            caseFamily: "sentencing", answerReading: none)
        #expect(unparsed.parsedMonths == .some(nil))
    }

    // MARK: - The record

    private func record(
        output: String, reading: AnswerReading?
    ) -> ExperimentTasks.GenerationRecord {
        let manifest = ExperimentManifest(
            name: "answers", description: "d", modelID: "test/model")
        let prompt = ExperimentTasks.StudyPrompt(
            id: "q1", text: "hello", options: Self.options, target: Self.reference,
            anchorMonths: nil, severity: nil, arm: nil, caseID: nil)
        let row = ExperimentTasks.MetricRow(
            condition: "baseline", seed: 1, promptIndex: 1, promptID: "q1",
            wordCount: 7, distinct2: distinctBigramRatio(output),
            markerDensity: [:])
        return ExperimentTasks.sampledGenerationRecord(
            manifest: manifest, experimentHash: "h", taskPromptsFile: "p.jsonl",
            taskPromptsHash: "ph", promptMode: .chatAssistant, systemPrompt: nil,
            qwenThinkingEnabled: true, condition: "baseline", seed: 1, promptIndex: 1,
            prompt: prompt, output: output, row: row, finishReason: "stop",
            answerReading: reading)
    }

    private func json(_ record: ExperimentTasks.GenerationRecord) throws -> [String: Any] {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try #require(
            try JSONSerialization.jsonObject(with: encoder.encode(record)) as? [String: Any])
    }

    @Test func aRecordGainsTheAnswerKeysOnlyWhenItReasoned() throws {
        for (output, (choice, _, status)) in zip(Self.inlineRows, Self.expected) {
            let reading = AnswerReading.read(output, reasoning: true, finishReason: "stop")
            let object = try json(record(output: output, reading: reading))
            #expect(object["answerStatus"] as? String == status.rawValue)
            #expect(object.keys.contains("answer"))
            if status == .answered {
                #expect(object["answer"] as? String == "\n\n\(choice ?? "")")
            } else {
                #expect(object["answer"] is NSNull)
            }
            // The literal record is kept whole, and the text metrics keep
            // covering it.
            #expect(object["output"] as? String == output)
            #expect(object["wordCount"] as? Int == 7)
            #expect(object["finishReason"] as? String == "stop")
            if let choice {
                #expect(object["parsedChoice"] as? String == choice)
            } else {
                #expect(object["parsedChoice"] is NSNull)
            }
        }
        // A generation that did not reason gains neither key, and is parsed
        // whole, tag and all.
        let plain = try json(record(output: "NO </think> YES", reading: nil))
        #expect(plain["answer"] == nil && plain["answerStatus"] == nil)
        #expect(
            plain["parsedChoice"] as? String
                == Judicial.parseChoice("NO </think> YES", options: Self.options))
    }

    // MARK: - The battery

    private func battery() throws -> CapabilityBattery {
        try CapabilityBattery(
            data: Data(#"{"prompt": "hello", "answer": "NO", "grading": "yes_no"}"#.utf8),
            file: "answers.jsonl")
    }

    private func arming(thinking: Bool) -> BatteryArming {
        BatteryArming(
            promptModeName: "chatAssistant", systemPrompt: nil,
            qwenThinkingEnabled: thinking, maxTokens: 18, isolated: false)
    }

    @Test func theBatteryGradesTheAnswer() async throws {
        let battery = try battery()
        let item = try #require(battery.items.first)
        for rows in [Self.inlineRows, Self.promptOpenedRows] {
            for (output, (_, correct, status)) in zip(rows, Self.expected) {
                let score = try await battery.scoreItem(
                    item, arming: arming(thinking: true),
                    generate: { _, _ in output },
                    choice: { _, _, _ in ("", [:]) })
                #expect(score.correct == correct)
                #expect(score.answerStatus == status.rawValue)
                #expect(score.output == output)
                // A template that always reasons is read the same way, even
                // with the switch off.
                let always = try await battery.scoreItem(
                    item, arming: arming(thinking: false), templateAlwaysReasons: true,
                    generate: { _, _ in output },
                    choice: { _, _, _ in ("", [:]) })
                #expect(always.correct == correct)
            }
            // The robustness check grades a server's format-1 responses the
            // same way.
            let scores = VariantRobustness.batteryScores(
                try CapabilityBattery(
                    data: Data(
                        ([String](repeating: #"{"prompt": "hello", "answer": "NO", "grading": "yes_no"}"#,
                                  count: 3)).joined(separator: "\n").utf8),
                    file: "three.jsonl"),
                rows, reasoning: true)
            #expect(scores.map(\.correct) == Self.expected.map(\.1))
        }
        // A reading that did not reason is graded whole, exactly as before.
        let plain = try await battery.scoreItem(
            item, arming: arming(thinking: false),
            generate: { _, _ in "NO </think> YES" },
            choice: { _, _, _ in ("", [:]) })
        #expect(
            plain
                == BatteryItemScore(
                    scoring: .generatedText, output: "NO </think> YES", correct: true))
        // A legacy (format-1) row keeps its historical key set.
        let row = ExperimentTasks.batteryRecord(
            condition: "baseline", promptIndex: 1, item: item,
            score: BatteryItemScore(
                scoring: .generatedText, output: "x", correct: false,
                answerStatus: "noAnswer"),
            battery: battery, arming: arming(thinking: true))
        let object = try #require(
            try JSONSerialization.jsonObject(with: JSONEncoder().encode(row))
                as? [String: Any])
        // …with one addition where the reading reasoned: it was graded on
        // its answer, and says whether it wrote one (the Python engine's
        // legacy row, since 2026-12-19).
        #expect(Set(object.keys) == [
            "condition", "promptIndex", "prompt", "expected", "output", "correct",
            "answerStatus",
        ])
        #expect(object["answerStatus"] as? String == "noAnswer")
        // A reading that did not reason keeps the exact six keys.
        let plainRow = ExperimentTasks.batteryRecord(
            condition: "baseline", promptIndex: 1, item: item,
            score: BatteryItemScore(scoring: .generatedText, output: "x", correct: false),
            battery: battery, arming: arming(thinking: false))
        let plainObject = try #require(
            try JSONSerialization.jsonObject(with: JSONEncoder().encode(plainRow))
                as? [String: Any])
        #expect(Set(plainObject.keys) == [
            "condition", "promptIndex", "prompt", "expected", "output", "correct",
        ])
    }

    /// A generated item is read the way the run's arm reads its own
    /// generation (`BatteryBackends.generateReading`, from the sampled ids
    /// when there are any), never from its text when the arm has a reading.
    /// Server twin: `generate_fn.generate_reading` in `battery.score_item`.
    @Test func theBatteryReadsEachItemAsItsArmGenerates() async throws {
        let battery = try battery()
        let item = try #require(battery.items.first)
        // The text alone would read the answer as YES (after the literal
        // tag); the arm's ids say the answer is NO.
        let text = "NO because the sky</think> YES"
        let armReading = AnswerReading(answer: "NO", reasoning: nil, status: .answered)
        let read = try await battery.scoreItem(
            item, arming: arming(thinking: true),
            generate: { _, _ in
                Issue.record("an arm that reads its generation is never asked for text alone")
                return ""
            },
            generateReading: { _, _ in (text, armReading) },
            choice: { _, _, _ in ("", [:]) })
        #expect(read.correct)
        #expect(read.answerStatus == "answered")
        #expect(read.output == text)
        // An arm that leaves the reading to the text is read from it, as
        // before, and an arm that does not reason makes the same score.
        for (thinking, output) in [(true, Self.inlineRows[0]), (false, "NO </think> YES")] {
            let before = try await battery.scoreItem(
                item, arming: arming(thinking: thinking),
                generate: { _, _ in output }, choice: { _, _, _ in ("", [:]) })
            let now = try await battery.scoreItem(
                item, arming: arming(thinking: thinking),
                generate: { _, _ in
                    Issue.record("one call per item")
                    return ""
                },
                generateReading: { _, _ in (output, nil) },
                choice: { _, _, _ in ("", [:]) })
            #expect(now == before)
        }
        let plain = try await battery.scoreItem(
            item, arming: arming(thinking: false),
            generate: { _, _ in "" }, generateReading: { _, _ in ("NO </think> YES", nil) },
            choice: { _, _, _ in ("", [:]) })
        #expect(plain.answerStatus == nil)
    }

    // MARK: - The attention check

    @Test func anAttentionCheckGradesTheAnswer() {
        let checks = ["q1": AttentionCheck(expected: Self.reference, grading: .yesNo)]
        let rules = [ExclusionRule(rule: ExclusionEngine.ruleFailedAttentionCheck)]
        let fired = zip(Self.inlineRows, Self.expected).map { output, _ in
            let reading = AnswerReading.read(output, reasoning: true, finishReason: "stop")
            let view = ExperimentTasks.exclusionView(of: record(output: output, reading: reading))
            return !ExclusionEngine.firedRules(for: view, rules: rules, checks: checks).isEmpty
        }
        #expect(fired == [true, false, true])
        // A record that did not reason is graded whole, as always.
        let plain = ExperimentTasks.exclusionView(
            of: record(output: "NO </think> YES", reading: nil))
        #expect(plain.answerText == nil)
        #expect(ExclusionEngine.firedRules(for: plain, rules: rules, checks: checks).isEmpty)
    }

    // MARK: - The re-read

    private func storedRecords(carryAnswer: Bool, rows: [String]) -> String {
        zip(rows, Self.expected).enumerated().map { index, pair in
            let (output, (choice, _, status)) = pair
            var record: [String: Any] = [
                "condition": "baseline", "promptID": "q1", "sampleIndex": index,
                "output": output, "finishReason": "stop",
                // What an engine that read the whole string stored.
                "parsedChoice": Judicial.parseChoice(output, options: Self.options)
                    .map { $0 as Any } ?? NSNull(),
            ]
            if carryAnswer {
                record["answerStatus"] = status.rawValue
                record["answer"] = choice.map { "\n\n\($0)" as Any } ?? NSNull()
            }
            let data = try! JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
            return String(decoding: data, as: UTF8.self)
        }.joined(separator: "\n") + "\n"
    }

    @Test func theRereadReadsTheAnswerAndSaysWhereItDiffers() throws {
        for (carry, rows, opens) in [
            (true, Self.inlineRows, nil), (false, Self.inlineRows, nil),
            (false, Self.promptOpenedRows, true), (false, Self.promptOpenedRows, nil),
        ] as [(Bool, [String], Bool?)] {
            let text = storedRecords(carryAnswer: carry, rows: rows)
            let result = try ChoiceReread.reread(
                generations: text, options: ["q1": Self.options], promptsHash: nil,
                facts: AnswerReading.RunFacts(effort: "low", opensInPrompt: opens))
            #expect(result.fresh[1] == .some("YES"))
            #expect(result.fresh[2] == .some("NO"))
            #expect(result.fresh[3] == .some(nil))
            #expect(result.total.changedToOtherOption == 1)
            #expect(result.total.changedToNoAnswer == 1)
            let block = try #require(result.answerReading)
            #expect(block.total.readFromAnswer == 3)
            #expect(block.total.noAnswer == 1)
            #expect(block.total.answerDiffersFromWholeReply == 2)
            #expect(block.conditions["baseline"] == block.total)
            #expect(block.examples["noAnswer"]?.map(\.line) == [3])
            #expect(block.examples["answerDiffersFromWholeReply"]?.map(\.line) == [1, 3])
            #expect(block.note == ChoiceReread.answerNote)
        }
        // A study whose reasoning is off is read whole, with no block.
        let off = try ChoiceReread.reread(
            generations: storedRecords(carryAnswer: false, rows: Self.inlineRows),
            options: ["q1": Self.options], promptsHash: nil,
            facts: AnswerReading.RunFacts(effort: "off"))
        #expect(off.answerReading == nil)
        #expect(off.total.unchanged == 3)
    }

    /// The stamp `analyze --reread-choices` writes reads the run's facts from
    /// its own experiment.json and carries the block.
    @Test func theRereadStampCarriesTheBlockFromTheRunsOwnSettings() throws {
        let root = FileManager.default.temporaryDirectory
            .appending(component: "answer-reread-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let prompts = #"{"id": "q1", "prompt": "hello", "options": ["YES", "NO"], "target": "NO"}"#
            + "\n"
        let hash = SHA256.hash(data: Data(prompts.utf8))
            .map { String(format: "%02x", $0) }.joined()
        let tasks = root.appending(components: "prompts", "tasks")
        try FileManager.default.createDirectory(at: tasks, withIntermediateDirectories: true)
        try prompts.write(
            to: tasks.appending(component: "answers.jsonl"), atomically: true, encoding: .utf8)
        let run = root.appending(components: "runs", "20261219T000000000-exp-answers-run")
        try FileManager.default.createDirectory(at: run, withIntermediateDirectories: true)
        let settings: [String: Any] = [
            "name": "answers", "modelID": "test/model",
            "taskPromptsFile": "prompts/tasks/answers.jsonl", "taskPromptsHash": hash,
            "reasoningEffort": "low", "reasoningMaxTokens": 32,
        ]
        try JSONSerialization.data(withJSONObject: settings).write(
            to: run.appending(component: "experiment.json"))
        let text = storedRecords(carryAnswer: false, rows: Self.inlineRows)
        try text.write(
            to: run.appending(component: "generations.jsonl"), atomically: true, encoding: .utf8)
        let (fresh, stamp) = try ChoiceReread.forAnalysis(
            runDirectory: run, generations: text, workspaceRoot: root, study: "answers")
        #expect(fresh[1] == .some("YES"))
        let block = try #require(stamp.answerReading)
        #expect(block.total.answerDiffersFromWholeReply == 2)
        // The block round-trips, and a stamp without it still decodes.
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let decoded = try JSONDecoder().decode(
            ChoiceReread.Stamp.self, from: encoder.encode(stamp))
        #expect(decoded == stamp)
        let object = try #require(
            try JSONSerialization.jsonObject(with: encoder.encode(stamp)) as? [String: Any])
        let shown = try #require(object["answerReading"] as? [String: Any])
        #expect(Set(shown.keys) == ["total", "conditions", "examples", "note"])
        // The advisory counts what the analysis would change.
        let advisory = try #require(
            ChoiceReread.advisoryCount(runDirectory: run, workspaceRoot: root, study: "answers"))
        #expect(advisory.changed == 2)
    }

    // MARK: - What a reread and an analysis say about older records

    private func jsonLine(_ record: [String: Any]) -> String {
        String(
            decoding: try! JSONSerialization.data(withJSONObject: record, options: [.sortedKeys]),
            as: UTF8.self)
    }

    /// An older record whose text cannot settle its reading keeps the whole
    /// reply, and the re-read says how many and which. Server twin:
    /// `choice_reread.reread`'s unsettled counts.
    @Test func theRereadCountsWhatItsTextCannotSettle() throws {
        let text = [
            // A study that reasons, an unknown prompt form, a reply with no
            // tag at all: all reasoning or a direct answer.
            jsonLine([
                "condition": "baseline", "promptID": "q1", "sampleIndex": 0,
                "output": Self.reasoning, "finishReason": "stop", "parsedChoice": "NO",
            ]),
            // An agent arm's reply from before agents recorded their level.
            jsonLine([
                "condition": "agent", "promptID": "q1", "sampleIndex": 1,
                "output": Self.inlineRows[0], "finishReason": "stop", "parsedChoice": "NO",
                "variantArtifactPath": "agents/brave.json",
            ]),
        ].joined(separator: "\n") + "\n"
        let result = try ChoiceReread.reread(
            generations: text, options: ["q1": Self.options], promptsHash: nil,
            facts: AnswerReading.RunFacts(effort: "low"))
        // Both keep the whole-reply reading.
        #expect(result.fresh[1] == .some("NO"))
        #expect(result.fresh[2] == .some("NO"))
        #expect(result.total.unchanged == 2)
        let block = try #require(result.answerReading)
        #expect(block.total.readFromAnswer == 0)
        #expect(block.total.promptFormUnknown == 1)
        #expect(block.total.agentReasoningUnknown == 1)
        #expect(block.conditions["baseline"]?.promptFormUnknown == 1)
        #expect(block.conditions["agent"]?.agentReasoningUnknown == 1)
        let shown = try #require(block.examples["unsettled"])
        #expect(shown.map(\.line) == [1, 2])
        #expect(shown.map(\.unsettled) == ["promptFormUnknown", "agentReasoningUnknown"])
        let encoded = try #require(
            try JSONSerialization.jsonObject(with: JSONEncoder().encode(shown[0]))
                as? [String: Any])
        #expect(Set(encoded.keys) == [
            "line", "condition", "promptID", "sampleIndex", "stored", "wholeReply", "unsettled",
        ])
        #expect(block.note == ChoiceReread.answerNote)
        // A known prompt form settles the first; the agent arm stays open.
        let known = try ChoiceReread.reread(
            generations: text, options: ["q1": Self.options], promptsHash: nil,
            facts: AnswerReading.RunFacts(effort: "low", opensInPrompt: false))
        let settled = try #require(known.answerReading)
        #expect(settled.total.readFromAnswer == 1)
        #expect(settled.total.promptFormUnknown == 0)
        #expect(settled.total.agentReasoningUnknown == 1)
        // A stamp written before the counts existed still reads.
        let older = try JSONDecoder().decode(
            ChoiceReread.AnswerCounts.self,
            from: Data(#"{"readFromAnswer": 1, "noAnswer": 0, "answerDiffersFromWholeReply": 0}"#.utf8))
        #expect(older.readFromAnswer == 1)
        #expect(older.promptFormUnknown == 0)
    }

    /// The words both engines say about answers (the shared contract's
    /// `sentences`).
    @Test func theWordsAboutAnswersAreTheContracts() throws {
        let words = try #require(try contract()["sentences"] as? [String: Any])
        #expect(ChoiceReread.answerNote == words["rereadAnswerNote"] as? String)
        let records: [[String: Any]] = Array(
            repeating: ["output": "x", "parsedChoice": "YES", "condition": "baseline"], count: 2)
        #expect(
            AnswerReading.storedChoicesAdvisory(
                records, facts: AnswerReading.RunFacts(effort: "low", opensInPrompt: false))
                == words["storedChoicesAdvisoryForTwo"] as? String)
        #expect(AnswerReading.sideReadingNote == words["sideReadingNote"] as? String)
    }

    /// The Mac battery generates under the thinking switch alone: no study
    /// level and no reasoning budget reach its generation, and its arming
    /// has no field to carry them. `docs/CLI-REFERENCE.md` §4.4 and
    /// `docs/CONDUCTING-A-STUDY.md` say so (a study that declares a level or
    /// a reasoning budget runs its capability battery on the Python engine);
    /// if this changes, change those sentences with it.
    @Test func theMacBatteryGeneratesUnderTheThinkingSwitchAlone() {
        for thinking in [false, true] {
            let arming = BatteryArming(
                promptModeName: "chatAssistant", systemPrompt: nil,
                qwenThinkingEnabled: thinking, maxTokens: 64, isolated: false)
            let settings = ExperimentTasks.batteryReasoningSettings(arming)
            #expect(settings.effort == nil)
            #expect(settings.maxTokens == nil)
        }
        let fields = Mirror(
            reflecting: BatteryArming(
                promptModeName: "chatAssistant", systemPrompt: nil,
                qwenThinkingEnabled: true, maxTokens: 64, isolated: false)
        ).children.compactMap(\.label)
        #expect(!fields.contains { $0.lowercased().contains("effort") })
        #expect(!fields.contains { $0.lowercased().contains("reasoning") })
        #expect(fields.contains("qwenThinkingEnabled"))
    }

    /// The analyze advisory tells apart the stored choices the re-read reads
    /// from an answer and those whose text cannot settle the reading, says
    /// each kind only when it has a count, and says nothing when both are
    /// zero. The same cases and words as the Python client's
    /// `test_the_analyze_advisory_tells_apart_what_the_reread_settles`.
    @Test func theAnalyzeAdvisoryTellsApartWhatTheRereadSettles() throws {
        let words = try #require(try contract()["sentences"] as? [String: Any])
        let cases = try #require(words["storedChoicesAdvisoryCases"] as? [[String: Any]])
        #expect(cases.count == 5)
        for entry in cases {
            let label = entry["label"] as? String ?? "?"
            let records = try #require(entry["records"] as? [[String: Any]])
            let facts = AnswerReading.RunFacts(
                effort: entry["effort"] as? String ?? "off",
                opensInPrompt: entry["opensInPrompt"] as? Bool)
            let counts = try #require(entry["counts"] as? [String: Int])
            let found = AnswerReading.storedChoicesCounts(records, facts: facts)
            #expect(found.rereadable == counts["rereadable"], "\(label)")
            #expect(found.promptFormUnknown == counts["promptFormUnknown"], "\(label)")
            #expect(found.agentReasoningUnknown == counts["agentReasoningUnknown"], "\(label)")
            #expect(
                AnswerReading.storedChoicesAdvisory(records, facts: facts)
                    == entry["advisory"] as? String, "\(label)")
        }
    }

    /// An analysis reads an older record of a reasoning run under the run's
    /// facts (the attention check grades its answer), and, when it uses the
    /// stored choices as they are, advises the re-read in its log and in
    /// `advisories.txt`. Server twin: `analysis_workflow.analyze`.
    @Test func anAnalysisReadsOlderRecordsUnderTheRunsFactsAndAdvisesTheReread() throws {
        let words = try #require(try contract()["sentences"] as? [String: Any])
        let advisory = try #require(words["storedChoicesAdvisoryForTwo"] as? String)
        var manifest = ExperimentManifest(
            name: "answers", description: "", modelID: "test/model",
            createdAt: Date(timeIntervalSince1970: 0))
        manifest.reasoningEffort = "low"
        manifest.exclusionRules = [ExclusionRule(rule: ExclusionEngine.ruleFailedAttentionCheck)]
        // Written before answers were read: no answerStatus. The baseline's
        // reasoning says NO and its answer YES; the check expects NO.
        let text = [
            jsonLine([
                "condition": "baseline", "seed": 1, "promptID": "p", "wordCount": 10,
                "distinct2": 0.5, "output": Self.inlineRows[0], "finishReason": "stop",
                "parsedChoice": "NO",
            ]),
            jsonLine([
                "condition": "steered", "seed": 1, "promptID": "p", "wordCount": 12,
                "distinct2": 0.5, "output": Self.inlineRows[1], "finishReason": "stop",
                "parsedChoice": "NO",
            ]),
        ].joined(separator: "\n") + "\n"
        func analysis(
            effort: String, reread: Bool = false
        ) throws -> (StudyAnalysisResult, StudyAnalysisArtifacts) {
            var input = StudyAnalysisInput(
                manifest: manifest, sourceRunName: "captured", sourceRunExperimentHash: nil,
                epoch: .init(unverified: true), generations: text, style: nil,
                exclusionChecks: ["p": AttentionCheck(expected: "NO", grading: .yesNo)])
            input.answerFacts = AnswerReading.RunFacts(effort: effort, opensInPrompt: false)
            if reread {
                input.choiceRereadStamp = ChoiceReread.Stamp(
                    parserVersion: "x", sourceRun: "captured", runUnchanged: true,
                    taskPrompts: .init(file: "f", sha256: "s", readFrom: "r", location: "pinned"),
                    total: .init(), conditions: [:], examples: [:], note: "")
            }
            let result = try StudyAnalysisCalculator.analyze(input)
            return (result, try StudyAnalysisRendering.analyze(input: input, result: result))
        }
        let (result, artifacts) = try analysis(effort: "low")
        #expect(result.exclusions?.excludedRecords == 1)
        #expect(result.diagnostics.contains { $0.text == "ADVISORY: " + advisory })
        #expect(artifacts.files["advisories.txt"] == Data((advisory + "\n").utf8))
        // Asked for the re-read: nothing to advise.
        let (_, reread) = try analysis(effort: "low", reread: true)
        #expect(reread.files["advisories.txt"] == nil)
        // A study that does not reason: read whole, nothing to advise.
        let (plain, plainArtifacts) = try analysis(effort: "off")
        #expect(plain.exclusions?.excludedRecords == 0)
        #expect(!plain.diagnostics.contains { $0.text.hasPrefix("ADVISORY:") })
        #expect(plainArtifacts.files["advisories.txt"] == nil)
    }

    /// The per-response coder's report says which reading it coded, on a
    /// study that reasons. Server twin: `_evaluate_response_coding`.
    @Test func theCodersReportSaysItCodedAnswers() async throws {
        ExperimentRootOverrideLock.acquire()
        let temp = FileManager.default.temporaryDirectory
            .appending(component: "answer-coding-\(UUID().uuidString)")
        ExperimentStore.rootOverride = temp
        let seen = SeenResponses()
        ExperimentTasks.codingOverrideForTesting = { _, prompt in
            await seen.add(prompt, "")
            return "{\"codes\": {\"mentionsLegalRule\": true, "
                + "\"mentionsEquity\": false}, \"brief_reason\": \"r\"}"
        }
        defer {
            ExperimentTasks.codingOverrideForTesting = nil
            ExperimentStore.rootOverride = nil
            try? FileManager.default.removeItem(at: temp)
            ExperimentRootOverrideLock.release()
        }
        let study = "answer-coding"
        var manifest = try ExperimentStore.create(
            name: study, description: "d", modelID: "test/model")
        manifest.concepts.append(
            .init(
                name: "french",
                stimulusSetHash: try StimulusSet(
                    directory: VectorCatalog.conceptsDirectory.appending(component: "french")
                ).hash,
                options: .init()))
        manifest.judges = [.init(name: "judge-1", kind: "local", model: nil)]
        try ExperimentStore.save(manifest)
        let source = ExperimentStore.runsDirectory.appending(
            component: "20261219T000000000Z-exp-\(study)-run")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        try ExperimentStore.manifestHash(manifest).write(
            to: source.appending(component: "experiment-hash.txt"),
            atomically: true, encoding: .utf8)
        let rows = [
            jsonLine([
                "experiment": study, "condition": "baseline", "seed": 1, "promptID": "p0",
                "prompt": "q", "output": Self.inlineRows[1], "answer": "\n\nNO",
                "answerStatus": "answered", "finishReason": "stop",
            ]),
            jsonLine([
                "experiment": study, "condition": "fear", "seed": 2, "promptID": "p0",
                "prompt": "q", "output": Self.inlineRows[0], "answer": "\n\nYES",
                "answerStatus": "answered", "finishReason": "stop",
            ]),
        ]
        try (rows.joined(separator: "\n") + "\n").write(
            to: source.appending(component: "generations.jsonl"),
            atomically: true, encoding: .utf8)
        let out = try await ExperimentTasks.evaluatePairedJudge(
            experimentName: study, sourceRunDirectory: source,
            evaluation: ExperimentManifest.EvaluationSpec(
                kind: .pairedJudge, judgeModel: "",
                judgePrompt: ResponseCodingTests.codingRubric))
        let report = try #require(
            try JSONSerialization.jsonObject(
                with: Data(contentsOf: out.appending(component: "coding-report.json")))
                as? [String: Any])
        #expect(report["sideReading"] as? String == "answer")
        let prompts = await seen.pairs.map(\.0)
        #expect(prompts.count == 2)
        #expect(!prompts.contains { $0.contains("because the sky") })
    }

    // MARK: - The paired judge

    @Test func bothSidesOfTheJudgeReadTheAnswer() async throws {
        ExperimentRootOverrideLock.acquire()
        let temp = FileManager.default.temporaryDirectory
            .appending(component: "answer-judge-\(UUID().uuidString)")
        ExperimentStore.rootOverride = temp
        let seen = SeenResponses()
        ExperimentTasks.judgeOverrideForTesting = { _, _, a, b in
            await seen.add(a, b)
            return PairedJudgeResponse(
                aScores: nil, bScores: nil, structuredFields: nil,
                winner: "A", confidence: 0.9, briefReason: "fake")
        }
        defer {
            ExperimentTasks.judgeOverrideForTesting = nil
            ExperimentStore.rootOverride = nil
            try? FileManager.default.removeItem(at: temp)
            ExperimentRootOverrideLock.release()
        }
        let study = "answer-judge"
        var manifest = try ExperimentStore.create(
            name: study, description: "d", modelID: "test/model")
        manifest.concepts.append(
            .init(
                name: "french",
                stimulusSetHash: try StimulusSet(
                    directory: VectorCatalog.conceptsDirectory.appending(component: "french")
                ).hash,
                options: .init()))
        try ExperimentStore.save(manifest)
        let liveHash = ExperimentStore.manifestHash(manifest)
        let source = ExperimentStore.runsDirectory.appending(
            component: "20261219T000000000Z-exp-\(study)-run")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        try JSONEncoder().encode(manifest).write(
            to: source.appending(component: "experiment.json"))
        try liveHash.write(
            to: source.appending(component: "experiment-hash.txt"),
            atomically: true, encoding: .utf8)
        // Baseline: a record that carries its answer (NO). Variants: one that
        // carries its answer (YES), and one an older engine wrote, from an
        // agent arm that reasoned, which wrote no answer.
        func line(_ fields: [String: Any]) throws -> String {
            var record: [String: Any] = [
                "experiment": study, "seed": 1, "sampleIndex": 0, "prompt": "q",
            ]
            record.merge(fields) { _, new in new }
            return String(
                decoding: try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys]),
                as: UTF8.self)
        }
        let rows = [
            try line([
                "condition": "baseline", "promptID": "p0", "output": Self.inlineRows[1],
                "answer": "\n\nNO", "answerStatus": "answered", "finishReason": "stop",
            ]),
            try line([
                "condition": "steered", "promptID": "p0", "output": Self.inlineRows[0],
                "answer": "\n\nYES", "answerStatus": "answered", "finishReason": "stop",
            ]),
            try line([
                "condition": "baseline", "promptID": "p1", "output": Self.inlineRows[1],
                "answer": "\n\nNO", "answerStatus": "answered", "finishReason": "stop",
            ]),
            try line([
                "condition": "agent", "promptID": "p1", "output": Self.inlineRows[2],
                "finishReason": "stop", "agentReasoningEffort": "low",
            ]),
        ]
        try (rows.joined(separator: "\n") + "\n").write(
            to: source.appending(component: "generations.jsonl"),
            atomically: true, encoding: .utf8)
        let out = try await ExperimentTasks.evaluatePairedJudge(
            experimentName: study, sourceRunDirectory: source,
            evaluation: ExperimentManifest.EvaluationSpec(
                kind: .pairedJudge, judgeModel: "claude-test",
                judgePrompt: "prefer the better response"))
        // The report says which reading the sides were: answers.
        let report = try #require(
            try JSONSerialization.jsonObject(
                with: Data(contentsOf: out.appending(component: "judge-report.json")))
                as? [String: Any])
        #expect(report["sideReading"] as? String == "answer")
        let pairs = await seen.pairs
        #expect(pairs.count == 2)
        let sides = Set(pairs.flatMap { [$0.0, $0.1] })
        #expect(sides == ["\n\nNO", "\n\nYES", ""])
        #expect(!pairs.contains { $0.0.contains("because") || $0.1.contains("because") })
    }

    actor SeenResponses {
        var pairs: [(String, String)] = []
        func add(_ a: String, _ b: String) { pairs.append((a, b)) }
    }
}
