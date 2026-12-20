import Foundation
import SteeringKit
import Testing

@testable import ExperimentKit

/// A judged evaluation never shows a judge one side whole and the other as
/// its answer alone, and says what it actually read (sixth review, F3); a
/// known missing answer never passes an attention check (N2).
///
/// The cases are the shared contract's (`pairs`, `readingSummaries`,
/// `attentionChecks` in `Tests/Fixtures/cross-engine/answer-reading.json`);
/// the Python engine checks the same cases in
/// `Server/tests/test_answer_reading_cross_engine.py`. This engine has no
/// deferred judging and no evaluation resume, so the saved reading facts a
/// resumed server evaluation reads under have no twin here.
@Suite(.serialized) struct EvaluationReadsEachPairOneWayTests {

    private static let fixtureURL = CodeResources.compiledCheckoutPath.appending(
        components: "Tests", "Fixtures", "cross-engine", "answer-reading.json")

    private func contract() throws -> [String: Any] {
        try #require(
            try JSONSerialization.jsonObject(with: Data(contentsOf: Self.fixtureURL))
                as? [String: Any])
    }

    private func facts(_ raw: Any?) -> AnswerReading.RunFacts? {
        (raw as? [String: Any]).map {
            AnswerReading.RunFacts(
                effort: ($0["effort"] as? String) ?? "off",
                opensInPrompt: $0["opensInPrompt"] as? Bool)
        }
    }

    @Test func bothSidesOfAJudgedPairAreReadOneWay() throws {
        let cases = try #require(try contract()["pairs"] as? [[String: Any]])
        #expect(cases.count >= 5)
        for entry in cases {
            let label = entry["label"] as? String ?? "?"
            let sides = AnswerReading.pairSides(
                try #require(entry["baseline"] as? [String: Any]),
                try #require(entry["variant"] as? [String: Any]),
                facts: facts(entry["facts"]))
            let expect = try #require(entry["expect"] as? [String: Any])
            #expect(sides.baseline == expect["baseline"] as? String, "\(label)")
            #expect(sides.variant == expect["variant"] as? String, "\(label)")
            #expect(sides.reading == expect["sideReading"] as? String, "\(label)")
            #expect(
                sides.baselineUnsettled?.rawValue == expect["baselineUnsettled"] as? String,
                "\(label)")
            #expect(
                sides.variantUnsettled?.rawValue == expect["variantUnsettled"] as? String,
                "\(label)")
            let row = try #require(expect["rowFields"] as? [String: Any])
            #expect(sides.rowUnsettled == row["unsettled"] as? [String], "\(label)")
        }
    }

    @Test func whatAnEvaluationReadIsCountedAndSaidAlike() throws {
        let cases = try #require(try contract()["readingSummaries"] as? [[String: Any]])
        #expect(cases.count >= 6)
        for entry in cases {
            let label = entry["label"] as? String ?? "?"
            let kinds = try #require(entry["unsettled"] as? [String]).compactMap {
                AnswerReading.Unsettled(rawValue: $0)
            }
            let summary = AnswerReading.readingsSummary(
                unit: try #require(entry["unit"] as? String),
                readings: try #require(entry["readings"] as? [String]),
                unsettled: kinds)
            let expect = try #require(entry["expect"] as? [String: Any])
            let encoded = try JSONSerialization.jsonObject(
                with: JSONEncoder().encode(summary)) as? NSDictionary
            #expect(encoded == (expect["summary"] as? NSDictionary), "\(label)")
            #expect(
                AnswerReading.summarySideReading(summary) == expect["sideReading"] as? String,
                "\(label)")
            #expect(
                AnswerReading.wholeOutputWarning(summary) == expect["warning"] as? String,
                "\(label)")
        }
    }

    @Test func aKnownMissingAnswerNeverPassesAnAttentionCheck() throws {
        let block = try #require(try contract()["attentionChecks"] as? [String: Any])
        let grading = CapabilityBattery.GradingMode(
            rawValue: try #require(block["grading"] as? String))
        let check = AttentionCheck(
            expected: try #require(block["expected"] as? String), grading: grading)
        let cases = try #require(block["cases"] as? [[String: Any]])
        #expect(cases.count >= 7)
        for entry in cases {
            let label = entry["label"] as? String ?? "?"
            var record = try #require(entry["record"] as? [String: Any])
            record["promptID"] = "q1"
            record["condition"] = "steered"
            let line = try JSONSerialization.data(withJSONObject: record)
            let runFacts = facts(entry["facts"])
            let view = ExclusionEngine.RecordView(
                condition: "steered", seed: 0, promptID: "q1",
                output: record["output"] as? String ?? "", endpoints: [:],
                answerText: ExperimentTasks.recordedAnswerText(jsonLine: line, facts: runFacts),
                answerMissing: ExperimentTasks.recordedAnswerMissing(
                    jsonLine: line, facts: runFacts))
            let fired = ExclusionEngine.firedRules(
                for: view,
                rules: [ExclusionRule(rule: ExclusionEngine.ruleFailedAttentionCheck)],
                checks: ["q1": check])
            #expect(!fired.isEmpty == (entry["fires"] as? Bool), "\(label)")
        }
    }

    // MARK: - The production paths

    actor Seen {
        var items: [(String, String)] = []
        func add(_ a: String, _ b: String) { items.append((a, b)) }
    }

    private func line(_ study: String, _ fields: [String: Any]) throws -> String {
        var record: [String: Any] = [
            "experiment": study, "seed": 1, "sampleIndex": 0, "prompt": "q",
            "finishReason": "stop",
        ]
        record.merge(fields) { _, new in new }
        return String(
            decoding: try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys]),
            as: UTF8.self)
    }

    /// The study, its source run, and its records as an older engine wrote
    /// them (no `answerStatus`): p0's variant is an agent arm's record from
    /// before agents recorded their level, everything else reads by its tag.
    private func study(_ name: String, judges: [ExperimentManifest.JudgeRef]? = nil)
        throws -> URL
    {
        var manifest = try ExperimentStore.create(
            name: name, description: "d", modelID: "Qwen/Qwen3-0.6B")
        manifest.concepts.append(
            .init(
                name: "french",
                stimulusSetHash: try StimulusSet(
                    directory: VectorCatalog.conceptsDirectory.appending(component: "french")
                ).hash,
                options: .init()))
        // A study that reasons, by the legacy switch (a declared level would
        // need a probed template that takes it).
        manifest.qwenThinkingEnabled = true
        manifest.judges = judges
        try ExperimentStore.save(manifest)
        let source = ExperimentStore.runsDirectory.appending(
            component: "20261220T000000000Z-exp-\(name)-run")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        try JSONEncoder().encode(manifest).write(
            to: source.appending(component: "experiment.json"))
        try ExperimentStore.manifestHash(manifest).write(
            to: source.appending(component: "experiment-hash.txt"),
            atomically: true, encoding: .utf8)
        let rows = [
            try line(name, [
                "condition": "baseline", "promptID": "p0",
                "output": "<think>pondering calm</think>calm",
            ]),
            try line(name, [
                "condition": "fear", "promptID": "p0", "seed": 2,
                "output": "<think>pondering scared</think>scared",
                "variantArtifactPath": "runs/fit/agent.json",
            ]),
            try line(name, [
                "condition": "baseline", "promptID": "p1",
                "output": "<think>pondering fine</think>fine",
            ]),
            try line(name, [
                "condition": "fear", "promptID": "p1", "seed": 2,
                "output": "<think>pondering afraid</think>afraid",
            ]),
        ]
        try (rows.joined(separator: "\n") + "\n").write(
            to: source.appending(component: "generations.jsonl"),
            atomically: true, encoding: .utf8)
        return source
    }

    @Test func aPairWithAnUnsettledSideIsJudgedWholeOnBothSides() async throws {
        ExperimentRootOverrideLock.acquire()
        let temp = FileManager.default.temporaryDirectory
            .appending(component: "one-way-judge-\(UUID().uuidString)")
        ExperimentStore.rootOverride = temp
        let seen = Seen()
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
        let source = try study("one-way-judge")
        let out = try await ExperimentTasks.evaluatePairedJudge(
            experimentName: "one-way-judge", sourceRunDirectory: source,
            evaluation: ExperimentManifest.EvaluationSpec(
                kind: .pairedJudge, judgeModel: "claude-test",
                judgePrompt: "prefer the better response"))
        let received = await seen.items.map { [$0.0, $0.1].sorted() }.sorted {
            $0.joined() < $1.joined()
        }
        #expect(
            received == [
                ["<think>pondering calm</think>calm", "<think>pondering scared</think>scared"],
                ["afraid", "fine"],
            ].sorted { $0.joined() < $1.joined() })
        let report = try #require(
            try JSONSerialization.jsonObject(
                with: Data(contentsOf: out.appending(component: "judge-report.json")))
                as? [String: Any])
        #expect(report["sideReading"] as? String == "mixed")
        let summary = try #require(report["sideReadings"] as? [String: Any])
        #expect(summary["unit"] as? String == "pairs")
        #expect(summary["answer"] as? Int == 1)
        #expect(summary["wholeOutput"] as? Int == 1)
        #expect(
            (summary["unsettled"] as? [String: Int])
                == ["promptFormUnknown": 0, "agentReasoningUnknown": 1])
        let rows = try String(
            contentsOf: out.appending(component: "judgments.jsonl"), encoding: .utf8
        ).split(separator: "\n").map {
            try #require(
                try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any])
        }
        let flagged = Dictionary(
            uniqueKeysWithValues: rows.map {
                ($0["promptID"] as? String ?? "", $0["unsettled"] as? [String])
            })
        #expect(flagged["p0"] == .some(["agentReasoningUnknown"]))
        #expect(flagged["p1"] == .some(nil))
    }

    @Test func theCoderReadsAnUnsettledRecordWhole() async throws {
        ExperimentRootOverrideLock.acquire()
        let temp = FileManager.default.temporaryDirectory
            .appending(component: "one-way-coding-\(UUID().uuidString)")
        ExperimentStore.rootOverride = temp
        let seen = Seen()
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
        let source = try study(
            "one-way-coding", judges: [.init(name: "judge-1", kind: "local", model: nil)])
        let out = try await ExperimentTasks.evaluatePairedJudge(
            experimentName: "one-way-coding", sourceRunDirectory: source,
            evaluation: ExperimentManifest.EvaluationSpec(
                kind: .pairedJudge, judgeModel: "",
                judgePrompt: ResponseCodingTests.codingRubric))
        let prompts = await seen.items.map(\.0)
        #expect(prompts.count == 4)
        #expect(prompts.filter { $0.contains("<think>pondering scared</think>scared") }.count == 1)
        #expect(!prompts.contains { $0.contains("pondering calm") || $0.contains("pondering fine") })
        let report = try #require(
            try JSONSerialization.jsonObject(
                with: Data(contentsOf: out.appending(component: "coding-report.json")))
                as? [String: Any])
        #expect(report["sideReading"] as? String == "mixed")
        let summary = try #require(report["sideReadings"] as? [String: Any])
        #expect(summary["unit"] as? String == "records")
        #expect(summary["answer"] as? Int == 3)
        #expect(summary["wholeOutput"] as? Int == 1)
    }
}
