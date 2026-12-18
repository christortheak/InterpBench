import Foundation
import Testing
@testable import ExperimentKit

@Suite struct FittingReviewSummaryTests {
    private func draft(_ json: String) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: Data(json.utf8))
    }

    @Test func distinguishesGlobalBudgetFromPerShardAndUnknownStorage() throws {
        let value = try draft(#"{"operationReview":{"globalRowBudget":8,"shards":[{},{}],"minimumLensAndCheckpointBytes":null}}"#)
        let lines = FittingReviewSummary.lines(operation: "jlens-fit-round", draft: value)
        #expect(lines.contains { $0.contains("8 total corpus rows") && $0.contains("2 shards") })
        #expect(lines.contains { $0.contains("Storage estimate unavailable") })
        #expect(lines.contains { $0.contains("starts no GPU fitting") })
    }

    @Test func partialCoverageAndPilotLimitationsStayVisible() throws {
        let value = try draft(#"{"fittingReview":{"pilotMeasurement":{"rowsPerHour":2,"extrapolatedHoursAtRowCap":4}},"operationReview":{"promptsFitted":3,"rowsConsidered":4,"partial":true,"missingRows":[4,5]}}"#)
        let lines = FittingReviewSummary.lines(operation: "jlens-fit-merge", draft: value)
        #expect(lines.contains { $0.contains("Measured pilot:") })
        #expect(lines.contains { $0.contains("Row lengths, hardware, and contention") })
        #expect(lines.contains { $0.contains("Partial merge: 2 planned rows") })
    }

    @Test func benchmarkBudgetAndAssessmentBoundaryUseOwnerValues() throws {
        let benchmark = try draft(#"{"operationReview":{"totalRowBudget":12,"cases":[{},{},{}]}}"#)
        #expect(FittingReviewSummary.lines(operation: "jlens-fit-benchmark", draft: benchmark).first?.contains("12 row evaluations across 3 benchmark cases") == true)
        let assessment = try draft(#"{"operationReview":{"rows":4,"sourceLayers":[0,1]}}"#)
        let lines = FittingReviewSummary.lines(operation: "jlens-fit-assess", draft: assessment)
        #expect(lines.first?.contains("4 corpus rows across 2 source layers") == true)
        #expect(lines.last?.contains("does not prove") == true)
    }

    @Test func assessmentListFormNamesComparisonsAndMaximumBudget() throws {
        let value = try draft(#"{"operationReview":{"rows":4,"sourceLayers":[0,1],"comparisons":6,"candidateLensIDs":["a","b"],"corpora":[{"path":"x","sha256":"0","rows":4},{"path":"y","sha256":"1","rows":2},{"path":"z","sha256":"2","rows":3}]}}"#)
        let lines = FittingReviewSummary.lines(operation: "jlens-fit-assess", draft: value)
        #expect(lines.contains { $0.contains("2 candidate lenses on 3 held-out corpora: 6 comparisons") && $0.contains("not a sum") })
        let single = try draft(#"{"operationReview":{"rows":4,"sourceLayers":[0,1]}}"#)
        #expect(!FittingReviewSummary.lines(operation: "jlens-fit-assess", draft: single).contains { $0.contains("comparisons in one job") })
        let workflow = try #require(ScienceCatalog.workflows().first { $0.id == "jlens-fit-assess" })
        for id in ["candidateLensIDs", "corpora", "candidateLensID", "corpus"] {
            #expect(workflow.fields.first { $0.id == id }?.required == false)
        }
    }

    @Test func assessmentStorageIsSeparateFromPeakMemory() throws {
        let value = try draft(#"{"operationReview":{"rows":16,"sourceLayers":[0,1],"resources":{"temporaryActivationBytesUpperBound":1073741824,"float32LensPairBytes":536870912}}}"#)
        let lines = FittingReviewSummary.lines(operation: "jlens-fit-assess", draft: value)
        #expect(lines.contains { $0.contains("1.00 GiB of temporary tensor storage") && $0.contains("0.50 GiB at float32") })
        #expect(lines.contains { $0.contains("not peak memory") })
    }

    @Test func assessmentReadoutExplainsAdditionalStorageAndBaseline() throws {
        let value = try draft(#"{"operationReview":{"rows":4,"sourceLayers":[0],"readoutReview":{"requested":"float32","summary":"Paired native and float32; additional output-head storage."}}}"#)
        let lines = FittingReviewSummary.lines(operation: "jlens-fit-assess", draft: value)
        #expect(lines.contains { $0.contains("plain-residual") })
        #expect(lines.contains { $0.contains("additional output-head storage") })
        let field = try #require(ScienceCatalog.workflows().first { $0.id == "jlens-fit-assess" }?.fields.first { $0.id == "readoutDtype" })
        #expect(!field.required)
        #expect(field.help.contains("float32"))
    }

    @Test func batchProbeShowsTheEngineReviewAndItsBoundary() throws {
        let value = try draft(#"{"operationReview":{"summary":["3 prompt(s) through 2 armed layer(s), every position: 96 full-vocabulary projections in all.","About 4.2 GiB of device memory."]}}"#)
        let lines = FittingReviewSummary.lines(operation: "jlens-probe-batch", draft: value)
        #expect(lines.first == "3 prompt(s) through 2 armed layer(s), every position: 96 full-vocabulary projections in all.")
        #expect(lines.contains("About 4.2 GiB of device memory."))
        #expect(lines.last?.contains("not evidence of what caused a behavior") == true)
        let empty = FittingReviewSummary.lines(operation: "jlens-probe-batch", draft: try draft(#"{"operationReview":{}}"#))
        #expect(empty.first?.contains("review is unavailable here") == true)
        let workflow = try #require(ScienceCatalog.workflows().first { $0.id == "jlens-probe-batch" })
        #expect(workflow.fields.filter(\.required).map(\.id) == ["modelID", "revision", "lensID", "prompts"])
        #expect(Set(workflow.fields.map(\.kind)).isSubset(of: ["text", "integer", "integers", "boolean", "artifacts", "file", "fileRef", "texts"]))
    }

    @Test func costMeasurementShowsItsWorkloadAndAdvisoriesBeforeAnythingRuns() throws {
        // Two planned configurations, two views, two prompts, and one warm-up plus three measured rounds.
        let value = try draft(#"{"operationReview":{"generations":32,"prompts":2,"warmupRounds":1,"measuredRounds":3,"generatedTokenBudget":192,"configurations":[{"id":"baseline","status":"planned"},{"id":"probeReadings","status":"planned"},{"id":"fixedPolicy","status":"notRequested","reason":"No fixedPolicy file was given."}],"advisories":["The policy given as conditional declares no rule that depends on a probe score."]}}"#)
        let lines = FittingReviewSummary.lines(operation: "instrumentation-cost", draft: value)
        #expect(lines.first?.contains("32 responses: 2 of 6 configurations on 2 prompts") == true)
        #expect(lines.first?.contains("1 warm-up and 3 measured rounds") == true)
        #expect(lines.contains { $0.contains("192 generated tokens") && $0.contains("nothing is downloaded") })
        #expect(lines.contains { $0.contains("declares no rule that depends on a probe score") })
        #expect(lines.last?.contains("sets no target") == true)
        // A review without the owner's numbers says so instead of showing zero.
        let empty = FittingReviewSummary.lines(operation: "instrumentation-cost", draft: try draft(#"{"operationReview":{}}"#))
        #expect(empty.first?.contains("unavailable responses: unavailable of 6 configurations") == true)
        let workflow = try #require(ScienceCatalog.workflows().first { $0.id == "instrumentation-cost" })
        #expect(workflow.fields.filter(\.required).map(\.id) == ["modelID", "revision", "prompts"])
        #expect(Set(workflow.fields.map(\.kind)).isSubset(of: ["text", "integer", "number", "boolean", "fileRef", "fileRefs", "texts"]))
    }

    /// Review finding NLA-4: the Mac imported an instrument and then showed
    /// nothing about the request that uses it. The owner's sentences are
    /// shown once each, in its order, whatever they say.
    @Test func aDescribeRequestShowsTheOwnersReviewOnce() throws {
        let counts = "1 direction(s), each beside its negation and 3 random direction(s): 5 described directions, 5 descriptions each (1 greedy and 4 sampled at temperature 0.7), 25 generations of up to 384 tokens."
        let layer = "Direct mode: each vector is read at block 42 (the instrument's read site) and added at block 1, at position 93 of the verbalizer's 110-token prompt. Only the direction enters."
        let guidance = "Read a direction's descriptions beside those of its negation and of the random directions."
        // Each state the review names: an authoring Mac without the weights,
        // an engine that holds them, one file missing, an unknown revision,
        // and a tokenizer that is not in the cache here.
        let away = { (held: Int) in "Files: this machine has the instrument's description and \(held) of its 2 verbalizer file(s). They are kept where the instrument runs. Next: review this request on the engine that will run it, after the files are placed there; that engine refuses a plan whose files it does not hold." }
        let states: [(checks: String, files: String?, advisories: [String])] = [
            ("Model checks: the instrument was trained on the pinned revision; 1 of 1 direction(s) record the pinned revision; the verbalizer prompt is checked against the tokenizer when the model loads.",
             nil,
             ["The pinned tokenizer is not in the local cache. The prompt's token ids are checked against the base model's tokenizer when the model loads, before any description is written.",
              away(0)]),
            ("Model checks: the instrument was trained on the pinned revision; 1 of 1 direction(s) record the pinned revision; the verbalizer prompt matches the base model's tokenizer.",
             "Files: this engine holds the instrument's description and all 2 verbalizer file(s). Next: submit this plan; each file is read once, and hashed before anything is made from it.", []),
            ("Model checks: the instrument does not say which revision it was trained on; 0 of 1 direction(s) record the pinned revision; the verbalizer prompt matches the base model's tokenizer.",
             nil,
             ["The instrument's source does not say which revision of the model it was trained on. The run proceeds and records that the trained-on revision is unknown.",
              "The direction runs/x/mercy does not record which revision of example/model it was extracted on. The run proceeds and records that as unknown.",
              away(1)]),
        ]
        for state in states {
            // Where files are missing, the owner states that once, as an advisory.
            let summary = [counts, layer, state.checks] + (state.files.map { [$0] } ?? []) + state.advisories
            let review: [String: JSONValue] = [
                "summary": .array(summary.map { .string($0) }),
                "advisories": .array(state.advisories.map { .string($0) }),
                "controlsGuidance": .string(guidance),
            ]
            let lines = FittingReviewSummary.lines(operation: "nla-describe", draft: .object(["operationReview": .object(review)]))
            #expect(lines == summary + [guidance])
            #expect(lines.filter { $0.hasPrefix("Files:") }.count == 1)
            for advisory in state.advisories { #expect(lines.filter { $0 == advisory }.count == 1) }
        }
        // A sentence the owner wrote twice is shown once, and a review this
        // machine could not make says so instead of showing nothing.
        let repeated = try draft(#"{"operationReview":{"summary":["One.","Two.","One."]}}"#)
        #expect(FittingReviewSummary.lines(operation: "nla-describe", draft: repeated) == ["One.", "Two."])
        let none = try draft(#"{"operationReview":{}}"#)
        #expect(FittingReviewSummary.lines(operation: "nla-describe", draft: none) == [
            "The review is unavailable here. Review the plan on the engine that will run it before submitting."
        ])
        // An operation with no case of its own still shows its owner's review.
        let later = try draft(#"{"operationReview":{"summary":["What a later operation will do."]}}"#)
        #expect(FittingReviewSummary.lines(operation: "an-operation-added-later", draft: later) == ["What a later operation will do."])
        #expect(FittingReviewSummary.lines(operation: "an-operation-added-later", draft: none).isEmpty)
    }

    @Test func queueCapacityExplainsOtherJobsUsingOwnerSummary() throws {
        let value = try draft(#"{"capacity":{"summary":"Two jobs occupy the controller capacity.","activeJobs":[{"jobID":"first","status":"running","belongsToThisRound":true},{"jobID":"second","status":"submitted","belongsToThisRound":false}]}}"#)
        #expect(FittingReviewSummary.capacityLines(value) == [
            "Two jobs occupy the controller capacity.",
            "first: running (this round).", "second: submitted (another scientific task).",
        ])
        #expect(FittingReviewSummary.capacityLines(.object([:])).isEmpty)
    }
}
