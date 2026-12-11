import Foundation
import Testing

@testable import ExperimentKit

// A split run whose shards did not all run under one environment is held
// until the researcher accepts the difference. The Mac side of that rule:
// the account (twin of the engine's `sharding.held_account`), the job
// record's `result.mergeHeld`, the acceptance request, `steerlab-cli remote
// merge`, `remote status`, and what the app offers and says. Against an
// engine stubbed below the client; the engine and the Python client have
// their own suite
// (`Server/tests/test_shards_under_different_environments_are_held_until_accepted.py`),
// and the record and the expected sentences here are that suite's.
@Suite(.serialized) struct HeldShardMergeTests {

    // MARK: - The record (the engine suite's `HELD_RECORD`)

    static var heldBlock: [String: Any] { [
        "reason": "mixedShardEnvironment", "needsAcceptance": ["card"],
        "differences": ["card": [
            ["shards": [0], "value": "card A"] as [String: Any],
            ["shards": [1], "value": "card B"] as [String: Any],
        ]],
        "shardConditions": [
            ["shard": 0, "conditions": [["condition": "baseline", "records": 7] as [String: Any]]]
                as [String: Any],
            ["shard": 1, "conditions": [["condition": "fear-a1", "records": 7] as [String: Any]]]
                as [String: Any],
        ],
        "repairAction": "steerlab-server jobs merge job-7 --accept-mixed-environment",
    ] }

    static var heldRecord: [String: Any] { [
        "id": "job-7", "kind": "study-submit-bundle", "status": "failed",
        "executor": "slurm",
        "error": "shard merge held for the researcher's acceptance: …",
        "result": ["mergeHeld": heldBlock],
    ] }

    /// `sharding.held_account` for that record, whole.
    static let account =
        "card: card A (shard 0), card B (shard 1). Shards are consecutive slices "
        + "of the run, in condition order: shard 0 ran baseline (7 records); "
        + "shard 1 ran fear-a1 (7 records). Results made under different "
        + "software or hardware can differ in their numbers, so a comparison "
        + "that sets one shard's records against another's carries that "
        + "difference, whether the two shards ran different conditions or "
        + "parts of one."

    static let endpoint = "http://runner.example.invalid:8080"

    static func json(_ object: Any) throws -> JSONValue {
        try JSONDecoder().decode(
            JSONValue.self, from: JSONSerialization.data(withJSONObject: object))
    }

    static func held() throws -> HeldShardMerge {
        try #require(HeldShardMerge(try json(heldBlock)))
    }

    // MARK: - The account

    @Test func theAccountIsTheEnginesSentenceForSentence() throws {
        let held = try Self.held()
        #expect(held.account == Self.account)
        for said in [
            "card: card A (shard 0), card B (shard 1)",
            "shard 0 ran baseline (7 records); shard 1 ran fear-a1 (7 records)",
            "a comparison that sets one shard's records against another's carries",
        ] {
            #expect(held.account.contains(said), "\(said)")
        }
        // Where the shard boundary falls is the allocation's to say: one
        // condition can be split across two shards.
        #expect(!held.account.contains("between conditions"))
        #expect(held.needsAcceptance == ["card"])
        #expect(held.reason == "mixedShardEnvironment")
        #expect(held.engineRepairAction
            == "steerlab-server jobs merge job-7 --accept-mixed-environment")
    }

    /// The engine's function reads any shape without failing, and so does
    /// this one, to the same sentences: a value that is missing, a number,
    /// or an object; several shards under one value; a name with nothing
    /// recorded; entries that are not objects; a count of one. The expected
    /// string is what `sharding.held_account` returns for this JSON.
    @Test func theAccountReadsAnyShapeAsTheEngineDoes() throws {
        let odd = #"""
            {"needsAcceptance": ["library torch", "CUDA", "Python thing", 3, "absent"],
             "differences": {
               "library torch": [{"shards": [0, 2], "value": "2.9.1+cu128"},
                                 {"shards": [1], "value": null}],
               "CUDA": [{"shards": [0],
                         "value": {"b": [1, 2.5, true, null], "a": "é \"q\" \\ \n"}},
                        {"shards": [1, 2], "value": 13}, "junk"],
               "Python thing": [{"shards": [], "value": false}, {"value": []},
                                {"shards": "x", "value": {}}],
               "operating-system build": [{"shards": [0], "value": "card A"},
                                          {"shards": [1], "value": "card B"}]},
             "shardConditions": [
               {"shard": 0, "conditions": [{"condition": "baseline", "records": 1},
                                           {"condition": "fear-a1", "records": 0}]},
               "junk",
               {"shard": 1, "conditions": []},
               {"conditions": [{"condition": null}, 5, {"records": 2}]},
               {"shard": "two"}]}
            """#
        let block = try JSONDecoder().decode(JSONValue.self, from: Data(odd.utf8))
        let held = try #require(HeldShardMerge(block))
        #expect(held.account
            == "library torch: 2.9.1+cu128 (shards 0, 2), not recorded (shard 1); "
            + #"CUDA: {"a": "é \"q\" \\ \n", "b": [1, 2.5, true, null]} (shard 0), "#
            + "13 (shards 1, 2); Python thing: false (shards ), [] (shards ), "
            + "{} (shards ); absent: . Shards are consecutive slices of the run, in "
            + "condition order: shard 0 ran baseline (1 record), fear-a1 "
            + "(0 records); shard 1 ran ; shard None ran None (None records), None "
            + "(2 records); shard two ran . Results made under different software "
            + "or hardware can differ in their numbers, so a comparison that sets "
            + "one shard's records against another's carries that difference, "
            + "whether the two shards ran different conditions or parts of one.")
        // The names asked about are the strings; the operating system's build
        // is recorded without asking, so it is not among them.
        #expect(held.needsAcceptance == ["library torch", "CUDA", "Python thing", "absent"])

        let empty = ". Shards are consecutive slices of the run, in condition order: . "
            + "Results made under different software or hardware can differ in "
            + "their numbers, so a comparison that sets one shard's records "
            + "against another's carries that difference, whether the two shards "
            + "ran different conditions or parts of one."
        #expect(HeldShardMerge.account(
            differences: nil, needsAcceptance: nil, shardConditions: nil) == empty)
        #expect(HeldShardMerge.account(
            differences: .object([:]), needsAcceptance: .string("card"),
            shardConditions: .object([:])) == empty)
        #expect(try #require(HeldShardMerge(.object([:]))).account == empty)
        // Only an object is a held merge.
        #expect(HeldShardMerge(nil) == nil)
        #expect(HeldShardMerge(.bool(true)) == nil)
        #expect(HeldShardMerge(.null) == nil)
    }

    // MARK: - The job record

    static func jobRecord(status: String, error: String?, result: [String: Any]) -> [String: Any] {
        var record: [String: Any] = [
            "id": "job-7", "kind": "study-submit-bundle", "status": status,
            "createdAt": 1_700_000_000.0, "startedAt": 1_700_000_100.0,
            "finishedAt": 1_700_000_900.0, "result": result,
            "logTail": [String](), "executor": "slurm", "cancellationRequested": false,
        ]
        if let error { record["error"] = error }
        return record
    }

    static func decodedJob(_ record: [String: Any]) throws -> RemoteJobRecord {
        try JSONDecoder().decode(
            RemoteJobRecord.self, from: JSONSerialization.data(withJSONObject: record))
    }

    @Test func aJobRecordSaysItsMergeIsHeldAndIsNotShownAsAFailure() throws {
        let engineSentence = "shard merge held for the researcher's acceptance: the "
            + "shards of 'demo' did not all run under one environment — …"
        let job = try Self.decodedJob(Self.jobRecord(
            status: "failed", error: engineSentence, result: ["mergeHeld": Self.heldBlock]))
        let held = try #require(job.mergeHeld)
        #expect(held.account == Self.account)
        #expect(job.mergeAccepted == nil)
        #expect(job.displayStatus == "merge held (needs your review)")
        // The engine's sentence is still the record's error; the row does
        // not show it in red.
        #expect(job.error == engineSentence)
        #expect(job.rowFailure == nil)
        #expect(HeldMergeText.rowLine(held: held)
            == "Every shard finished, and the merge is held for your acceptance: the "
            + "shards did not all run under one environment (card). The shards are "
            + "kept. Review and Merge… shows what differs.")

        // An ordinary failure, and every job on an engine from before held
        // merges, is what it always was: nothing is offered.
        let failed = try Self.decodedJob(Self.jobRecord(
            status: "failed", error: "shard merge refused: no", result: [:]))
        #expect(failed.mergeHeld == nil)
        #expect(failed.displayStatus == "failed")
        #expect(failed.rowFailure == "shard merge refused: no")
        var bare = Self.jobRecord(status: "failed", error: nil, result: [:])
        bare["result"] = NSNull()
        #expect(try Self.decodedJob(bare).mergeHeld == nil)
        #expect(try Self.decodedJob(Self.jobRecord(
            status: "failed", error: nil, result: ["mergeHeld": "yes"])).mergeHeld == nil)
    }

    @Test func aJobRecordSaysItsHeldMergeWasAccepted() throws {
        let merging = try Self.decodedJob(Self.jobRecord(
            status: "merging", error: nil,
            result: ["mergeAccepted": [
                "at": "2026-01-01T00:00:00Z", "differences": ["card"],
            ] as [String: Any]]))
        #expect(merging.mergeHeld == nil)
        #expect(merging.displayStatus == "merging")
        #expect(RemoteJobStatusClass.classify(status: merging.status) == .inFlight)
        let acceptance = try #require(merging.mergeAccepted)
        #expect(acceptance.at == "2026-01-01T00:00:00Z")
        #expect(acceptance.differences == ["card"])
        // The acceptance is on the record from the moment it is given, and
        // the merge follows it: the row says "merged" only of a job that did.
        #expect(merging.hasMergedRun == false)
        #expect(HeldMergeText.acceptedRowLine(acceptance, merged: false, status: "merging")
            == "its shards' different environments were accepted (card) at "
            + "2026-01-01T00:00:00Z; the engine merges the kept shards, and the run "
            + "and its methods record what differed")
        let mergedLine = "merged with its shards' different environments accepted (card) at "
            + "2026-01-01T00:00:00Z; the run and its methods record what differed"
        // A pipeline's job goes on to its remaining stages with the merged
        // run on its record, and may stop there: the merge still happened.
        for status in ["succeeded", "running", "failed", "cancelled"] {
            #expect(HeldMergeText.acceptedRowLine(acceptance, merged: true, status: status)
                == mergedLine)
        }
        for stopped in ["failed", "cancelled"] {
            #expect(HeldMergeText.acceptedRowLine(acceptance, merged: false, status: stopped)
                == "its shards' different environments were accepted (card) at "
                + "2026-01-01T00:00:00Z, and the job then stopped: see its error")
        }
        for key in ["runDirectory", "mergedRunDirectory"] {
            let done = try Self.decodedJob(Self.jobRecord(
                status: "running", error: nil,
                result: [key: "/runs/merged", "mergeAccepted": ["differences": ["card"]]]))
            #expect(done.hasMergedRun)
        }
    }

    // MARK: - The request

    struct Sent: Sendable, Equatable {
        var method: String
        var path: String
        var body: Data
    }

    /// A client whose every request is answered from `routes`, keyed by
    /// "METHOD path"; anything else is a 404, as an engine from before the
    /// request would answer.
    /// `later` answers a route from its second request on, for a record
    /// that changes between two reads.
    static func stubbed(
        routes: [String: (Int, Any)], later: [String: (Int, Any)] = [:]
    ) throws -> (session: URLSession, sent: WiringLocked<[Sent]>) {
        var routeData: [String: (Int, Data)] = [:]
        for (key, (status, body)) in routes {
            routeData[key] = (status, try JSONSerialization.data(withJSONObject: body))
        }
        var laterData: [String: (Int, Data)] = [:]
        for (key, (status, body)) in later {
            laterData[key] = (status, try JSONSerialization.data(withJSONObject: body))
        }
        let servedLater = laterData
        let capabilities = try JSONSerialization.data(withJSONObject: [
            "apiSchemaVersion": "2026-07-01", "engine": "python-hf-transformers",
            "cluster": ["jobStatus": true, "jobLogTail": true],
        ] as [String: Any])
        let served = routeData
        let sent = WiringLocked<[Sent]>([])
        HeldMergeStubURLProtocol.handler = { request in
            let method = request.httpMethod ?? "GET"
            let path = request.url?.path ?? ""
            let body = SubmitBundleExecutorWiringTests.bodyData(from: request) ?? Data()
            let earlier = sent.withLock { all in
                defer { all.append(Sent(method: method, path: path, body: body)) }
                return all.filter { $0.method == method && $0.path == path }.count
            }
            if path == "/api/capabilities" { return (capabilities, 200) }
            if earlier > 0, let (status, data) = servedLater["\(method) \(path)"] {
                return (data, status)
            }
            if let (status, data) = served["\(method) \(path)"] { return (data, status) }
            return (Data(#"{"detail":"Not Found"}"#.utf8), 404)
        }
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [HeldMergeStubURLProtocol.self]
        return (URLSession(configuration: configuration), sent)
    }

    static func client(_ session: URLSession) -> ClusterClient {
        ClusterClient(
            profile: ClusterConnectionProfile(baseURL: URL(string: endpoint)!),
            session: session)
    }

    static var accepted: [String: Any] { [
        "ok": true, "jobId": "job-7", "status": "merging", "accepted": ["card"],
        "aFieldThisClientDoesNotKnow": "kept",
    ] }

    @Test func theAcceptanceIsSentInSoManyWords() async throws {
        let (session, sent) = try Self.stubbed(routes: [
            "GET /api/jobs/job-7": (200, Self.heldRecord),
            "POST /api/jobs/job-7/merge": (200, Self.accepted),
        ])
        defer { HeldMergeStubURLProtocol.handler = nil }
        let answer = try await Self.client(session).acceptMixedMerge("job-7")
        #expect(answer.status == "merging")
        #expect(answer.accepted == ["card"])
        #expect(answer.jobId == "job-7")
        #expect(answer.document == (try Self.json(Self.accepted)))
        let requests = sent.withLock { $0 }
        #expect(requests.map { "\($0.method) \($0.path)" }
            == ["GET /api/jobs/job-7", "POST /api/jobs/job-7/merge"])
        let body = try #require(
            try JSONSerialization.jsonObject(with: requests[1].body) as? [String: Any])
        #expect(body.count == 1)
        #expect(body["acceptMixedEnvironment"] as? Bool == true)
    }

    /// The acceptance is for what was shown. The engine names that on the
    /// held record (`review`), and refuses an acceptance that carries
    /// another: the merge waits on something else by then.
    @Test func theAcceptanceCarriesTheReviewThatWasShown() async throws {
        func record(review: String) -> [String: Any] {
            var record = Self.heldRecord
            var block = Self.heldBlock
            block["review"] = review
            record["result"] = ["mergeHeld": block]
            return record
        }
        func sentReview(reviewed: HeldShardMerge?) async throws -> String? {
            let (session, sent) = try Self.stubbed(routes: [
                "GET /api/jobs/job-7": (200, record(review: "now")),
                "POST /api/jobs/job-7/merge": (200, Self.accepted),
            ])
            defer { HeldMergeStubURLProtocol.handler = nil }
            _ = try await Self.client(session).acceptMixedMerge("job-7", reviewed: reviewed)
            let body = try #require(try JSONSerialization.jsonObject(
                with: sent.withLock { $0 }[1].body) as? [String: Any])
            #expect(body["acceptMixedEnvironment"] as? Bool == true)
            return body["review"] as? String
        }
        // A caller that showed nothing of its own accepts what it just read.
        #expect(try await sentReview(reviewed: nil) == "now")
        // The app's sheet showed an earlier record: that is what is accepted,
        // and the engine refuses it if the merge waits on something else.
        let shown = try #require(HeldShardMerge.inJobRecord(
            try Self.json(record(review: "shown earlier"))))
        #expect(shown.review == "shown earlier")
        #expect(try await sentReview(reviewed: shown) == "shown earlier")
        // A record from an engine that names no review: none is sent.
        #expect(try Self.held().review == nil)
        #expect(try await sentReview(reviewed: try Self.held()) == nil)
        #expect(HeldShardMerge(.object(["review": .string("")]))?.review == nil)
        #expect(HeldShardMerge(.object(["review": .number(7)]))?.review == nil)
    }

    /// So an engine from before the request is never asked, and its "not
    /// found" never reads as "no such job".
    @Test func nothingIsSentForAJobWhoseRecordCarriesNoHeldMerge() async throws {
        for record: [String: Any] in [
            ["id": "job-7", "status": "succeeded", "result": ["runDirectory": "/runs/merged"]],
            ["id": "job-7", "status": "failed", "error": "shard merge refused: no"],
            ["id": "job-7", "status": "merging", "result": ["mergeAccepted": ["at": "now"]]],
        ] {
            let (session, sent) = try Self.stubbed(routes: ["GET /api/jobs/job-7": (200, record)])
            defer { HeldMergeStubURLProtocol.handler = nil }
            await #expect(throws: MergeNotHeld(
                jobID: "job-7", status: record["status"] as? String)
            ) {
                _ = try await Self.client(session).acceptMixedMerge("job-7")
            }
            #expect(sent.withLock { $0 }.filter { $0.method == "POST" }.isEmpty)
        }
        #expect(MergeNotHeld(jobID: "job-7", status: "succeeded").localizedDescription
            == "job job-7 is not waiting for an acceptance (it is succeeded): there is "
            + "no held merge to accept")
    }

    @Test func theEnginesRefusalOfAnAcceptanceKeepsItsSentence() async throws {
        let sentence = "the mixed environment of job job-7 has already been accepted, "
            + "and the job is merging"
        let (session, _) = try Self.stubbed(routes: [
            "GET /api/jobs/job-7": (200, Self.heldRecord),
            "POST /api/jobs/job-7/merge": (409, [
                "detail": sentence, "code": "mergeAcceptRefused",
            ]),
        ])
        defer { HeldMergeStubURLProtocol.handler = nil }
        await #expect(throws: MergeAcceptRefusal(detail: sentence)) {
            _ = try await Self.client(session).acceptMixedMerge("job-7")
        }
        // The app shows that sentence, after what the researcher tried.
        let shown = RefusalPresentation(
            MergeAcceptRefusal(detail: sentence), context: "Couldn't merge job job-7.",
            advice: HeldMergeText.refusedAdvice)
        #expect(shown.reason == "Couldn't merge job job-7. The mixed environment of job "
            + "job-7 has already been accepted, and the job is merging.")
        #expect(shown.whatToDo == "The job list has been read again: the row shows "
            + "where the job stands now.")
    }

    // MARK: - steerlab-cli remote merge

    struct Outcome {
        var envelope: SteerLabCLIEnvelope
        /// The exit code without `--json`.
        var exitCode: Int32
        var stdout: String
        var stderr: String
        var sent: [Sent]
        var posts: [Sent] { sent.filter { $0.method == "POST" } }
    }

    func run(
        _ args: [String], routes: [String: (Int, Any)], later: [String: (Int, Any)] = [:]
    ) async throws -> Outcome {
        let (session, sent) = try Self.stubbed(routes: routes, later: later)
        defer { HeldMergeStubURLProtocol.handler = nil }
        let stdout = WiringLocked("")
        let stderr = WiringLocked("")
        let sink = ExperimentCLISink(
            out: { text in stdout.withLock { $0 += text } }, outRaw: { _ in },
            err: { text in stderr.withLock { $0 += text } })
        ExperimentRootOverrideLock.acquire()
        let temp = FileManager.default.temporaryDirectory
            .appending(component: "held-merge-\(UUID().uuidString)")
        ExperimentStore.rootOverride = temp
        defer {
            ExperimentStore.rootOverride = nil
            try? FileManager.default.removeItem(at: temp)
            ExperimentRootOverrideLock.release()
        }
        let result = await ExperimentCLIRunner.$remoteSessionOverride.withValue(session) {
            await ExperimentCLIRunner(sink: sink).run(
                namespace: "remote", args + ["--url", Self.endpoint, "--token", "stub-token"])
        }
        return Outcome(
            envelope: result.envelope, exitCode: result.exitCode,
            stdout: stdout.withLock { $0 }, stderr: stderr.withLock { $0 },
            sent: sent.withLock { $0 })
    }

    static let acceptCommand =
        "steerlab-cli remote merge job-7 --accept-mixed-environment --url \(endpoint) --json"
    static let reviewCommand = "steerlab-cli remote merge job-7 --url \(endpoint) --json"
    static let statusCommand = "steerlab-cli remote status job-7 --url \(endpoint) --json"

    @Test func mergeShowsWhatWouldBeAcceptedAndSendsNothing() async throws {
        let outcome = try await run(
            ["merge", "job-7", "--json"], routes: ["GET /api/jobs/job-7": (200, Self.heldRecord)])
        #expect(outcome.envelope.exitCode == 11)
        #expect(outcome.exitCode == 11)
        #expect(outcome.envelope.state == .needsApproval)
        #expect(outcome.envelope.changed == false)
        #expect(outcome.envelope.error?.code == "mergeNeedsAcceptance")
        #expect(outcome.envelope.error?.repairAction == Self.acceptCommand)
        #expect(outcome.envelope.message
            == "the merge of job job-7 is held for your acceptance: its shards did not "
            + "all run under one environment — " + Self.account
            + " Nothing was sent. With --accept-mixed-environment the engine merges "
            + "the kept shards and records what differed and your acceptance in the "
            + "run and its methods.")
        #expect(outcome.envelope.result?["mergeHeld"] == (try Self.json(Self.heldBlock)))
        #expect(outcome.envelope.result?["jobID"] == .string("job-7"))
        #expect(outcome.posts.isEmpty)
        // The repair is aimed where the caller aimed, and never carries the
        // token; nor does anything else in the answer.
        #expect(!(try outcome.envelope.jsonText()).contains("stub-token"))
        #expect(!outcome.stderr.contains("stub-token"))
        // A person reading the terminal gets the same account and the command.
        #expect(outcome.stderr.contains(Self.account))
        #expect(outcome.stderr.contains("to accept: \(Self.acceptCommand)"))
    }

    @Test func mergeAcceptsInSoManyWords() async throws {
        let outcome = try await run(
            ["merge", "job-7", "--accept-mixed-environment", "--json"],
            routes: [
                "GET /api/jobs/job-7": (200, Self.heldRecord),
                "POST /api/jobs/job-7/merge": (200, Self.accepted),
            ])
        #expect(outcome.envelope.exitCode == 0)
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.state == .ready)
        #expect(outcome.envelope.changed == true)
        #expect(outcome.envelope.result?["jobID"] == .string("job-7"))
        #expect(outcome.envelope.result?["accepted"] == .array([.string("card")]))
        #expect(outcome.envelope.result?["response"] == (try Self.json(Self.accepted)))
        #expect(outcome.envelope.message
            == "accepted (card): the engine is merging the kept shards of job job-7, "
            + "and records what differed and your acceptance in the run")
        #expect(outcome.envelope.nextAction?.verb == Self.statusCommand)
        #expect(outcome.envelope.nextAction?.detail
            == "the merged run is ready when this job is succeeded")
        #expect(outcome.posts.map(\.path) == ["/api/jobs/job-7/merge"])
        let body = try #require(
            try JSONSerialization.jsonObject(with: outcome.posts[0].body) as? [String: Any])
        #expect(body["acceptMixedEnvironment"] as? Bool == true && body.count == 1)
    }

    @Test(arguments: [[String](), ["--accept-mixed-environment"]])
    func mergeSendsNothingForAJobThatIsNotWaiting(flags: [String]) async throws {
        let record: [String: Any] = [
            "id": "job-7", "kind": "study-submit-bundle", "status": "succeeded",
            "result": ["runDirectory": "/runs/merged"],
        ]
        let outcome = try await run(
            ["merge", "job-7", "--json"] + flags, routes: ["GET /api/jobs/job-7": (200, record)])
        #expect(outcome.envelope.exitCode == 65)
        #expect(outcome.exitCode == 65)
        #expect(outcome.envelope.state == .refused)
        #expect(outcome.envelope.error?.code == "mergeNotHeld")
        #expect(outcome.envelope.message
            == "job job-7 is not waiting for an acceptance (it is succeeded): there is "
            + "no held merge to accept")
        #expect(outcome.envelope.error?.repairAction == Self.statusCommand)
        #expect(outcome.posts.isEmpty)
    }

    /// The record stopped waiting between this command's read and the
    /// request (accepted from the app, say): the engine's own sentence.
    @Test func mergeReportsTheEnginesRefusalInItsWords() async throws {
        let sentence = "job job-7 is already merged (/runs/merged)"
        let outcome = try await run(
            ["merge", "job-7", "--accept-mixed-environment", "--json"],
            routes: [
                "GET /api/jobs/job-7": (200, Self.heldRecord),
                "POST /api/jobs/job-7/merge": (409, [
                    "detail": sentence, "code": "mergeAcceptRefused",
                ]),
            ])
        #expect(outcome.envelope.exitCode == 65)
        #expect(outcome.envelope.error?.code == "mergeAcceptRefused")
        #expect(outcome.envelope.message == sentence)
        #expect(outcome.envelope.changed == false)
        #expect(outcome.envelope.error?.repairAction == Self.statusCommand)
    }

    @Test func mergeOfAnUnknownJobIsNotFoundAndSendsNothing() async throws {
        let outcome = try await run(
            ["merge", "job-9", "--accept-mixed-environment", "--json"], routes: [:])
        #expect(outcome.envelope.exitCode == 66)
        #expect(outcome.exitCode == 66)
        #expect(outcome.envelope.error?.code == "notFound")
        #expect(outcome.envelope.message == "no job 'job-9' on this server")
        #expect(outcome.posts.isEmpty)
    }

    /// One job id, and a flag is never read as one (`--accept-…` is made of
    /// the characters a job id may have).
    @Test func mergeNeedsOneJobID() async throws {
        for args in [
            ["merge"], ["merge", "--accept-mixed-environment"], ["merge", "job-7", "job-8"],
        ] {
            let outcome = try await run(args + ["--json"], routes: [:])
            #expect(outcome.envelope.exitCode == 64, "\(args)")
            #expect(outcome.envelope.message.contains("remote merge needs one job id"))
            #expect(outcome.envelope.error?.repairAction
                == "steerlab-cli remote merge <job-id> --site <id> --json")
            #expect(outcome.sent.filter { $0.path != "/api/capabilities" }.isEmpty, "\(args)")
        }
        #expect(ExperimentCLIRunner.remoteMergePositionals(
            ["merge", "--site", "alpha", "job-7", "--accept-mixed-environment"]) == ["job-7"])
        let outcome = try await run(["merge", "a/b", "--json"], routes: [:])
        #expect(outcome.envelope.exitCode == 64)
        #expect(outcome.envelope.message.contains("is not a job id"))
    }

    @Test func theVerbIsDeclaredWithItsFlagAndTheConnectionFlagsResubmitTakes() throws {
        func spec(_ verb: String) throws -> ExperimentCLIVerbSpec {
            try #require(ExperimentCLIParser.specs.first {
                $0.namespace == "remote" && $0.verb == verb
            })
        }
        let merge = try spec("merge")
        #expect(merge.positional == "<job-id>")
        #expect(merge.booleanFlags == ["--accept-mixed-environment"])
        #expect(merge.valueFlags == ["--site", "--url", "--token", "--review"])
        #expect(merge.valueFlags.subtracting(["--review"])
            .isSubset(of: try spec("resubmit").valueFlags))
        #expect(CLIFlagVocabulary.purpose("--review").contains("for that and nothing else"))
        #expect(ExperimentCLIHelp.text(for: merge).contains("--review <review>"))
        #expect(merge.purpose.contains("Nothing is sent without --accept-mixed-environment"))
        #expect(CLIFlagVocabulary.purpose("--accept-mixed-environment")
            .contains("The researcher's decision"))
        #expect(ExperimentCLIHelp.text(for: merge).contains("--accept-mixed-environment"))
        // A saved site is named by its id, as the caller named it.
        #expect(HeldMergeText.mergeCommand(jobID: "job-7", target: "--site alpha", accept: true)
            == "steerlab-cli remote merge job-7 --accept-mixed-environment --site alpha --json")
        #expect(HeldMergeText.mergeCommand(jobID: "job-7", target: "--site alpha", accept: false)
            == "steerlab-cli remote merge job-7 --site alpha --json")
        #expect(HeldMergeText.statusCommand(jobID: "job-7", target: "--site alpha")
            == "steerlab-cli remote status job-7 --site alpha --json")
        // An accept command names the review it was printed for; a preview
        // command never does.
        #expect(HeldMergeText.mergeCommand(
            jobID: "job-7", target: "--site alpha", accept: true, review: Self.reviewA)
            == "steerlab-cli remote merge job-7 --accept-mixed-environment --review "
            + "\(Self.reviewA) --site alpha --json")
        #expect(HeldMergeText.mergeCommand(
            jobID: "job-7", target: "--site alpha", accept: false, review: Self.reviewA)
            == "steerlab-cli remote merge job-7 --site alpha --json")
        #expect(ExperimentCLIRunner.remoteMergePositionals(
            ["merge", "--review", Self.reviewA, "job-7", "--accept-mixed-environment"])
            == ["job-7"])
        #expect(HeldMergeText.isReview(Self.reviewA))
        for other in ["", "ab", String(repeating: "AB", count: 32),
                      String(repeating: "g", count: 64), Self.reviewA + "0"] {
            #expect(!HeldMergeText.isReview(other), "\(other)")
        }
    }

    // MARK: - The accept command is for the review it showed

    static let reviewA = String(repeating: "ab", count: 32)
    static let reviewB = String(repeating: "cd", count: 32)

    /// The held record naming `review`, with shard 1 on `second`.
    static func heldRecord(review: String, second: String = "card B") -> [String: Any] {
        var block = heldBlock
        block["review"] = review
        block["differences"] = ["card": [
            ["shards": [0], "value": "card A"] as [String: Any],
            ["shards": [1], "value": second] as [String: Any],
        ]]
        var record = heldRecord
        record["result"] = ["mergeHeld": block]
        return record
    }

    static func acceptCommand(review: String) -> String {
        "steerlab-cli remote merge job-7 --accept-mixed-environment --review \(review) "
            + "--url \(endpoint) --json"
    }

    @Test func thePreviewPrintsTheCommandForWhatItShowed() async throws {
        let outcome = try await run(
            ["merge", "job-7", "--json"],
            routes: ["GET /api/jobs/job-7": (200, Self.heldRecord(review: Self.reviewA))])
        #expect(outcome.envelope.exitCode == 11)
        #expect(outcome.envelope.error?.repairAction == Self.acceptCommand(review: Self.reviewA))
        #expect(outcome.stderr.contains("to accept: \(Self.acceptCommand(review: Self.reviewA))"))
        #expect(outcome.posts.isEmpty)
    }

    @Test func thePrintedCommandSendsTheReviewItNames() async throws {
        let outcome = try await run(
            ["merge", "job-7", "--accept-mixed-environment", "--review", Self.reviewA, "--json"],
            routes: [
                "GET /api/jobs/job-7": (200, Self.heldRecord(review: Self.reviewA)),
                "POST /api/jobs/job-7/merge": (200, Self.accepted),
            ])
        #expect(outcome.envelope.exitCode == 0)
        #expect(outcome.envelope.changed == true)
        let body = try #require(
            try JSONSerialization.jsonObject(with: outcome.posts[0].body) as? [String: Any])
        #expect(body["review"] as? String == Self.reviewA)
        #expect(body["acceptMixedEnvironment"] as? Bool == true && body.count == 2)
    }

    /// Copied from a preview of cards A and B; the merge now waits on A and C.
    @Test func aCommandFromAnEarlierPreviewAcceptsNothing() async throws {
        let outcome = try await run(
            ["merge", "job-7", "--accept-mixed-environment", "--review", Self.reviewA, "--json"],
            routes: [
                "GET /api/jobs/job-7": (
                    200, Self.heldRecord(review: Self.reviewB, second: "card C")),
                "POST /api/jobs/job-7/merge": (200, Self.accepted),
            ])
        #expect(outcome.envelope.exitCode == 11)
        #expect(outcome.exitCode == 11)
        #expect(outcome.envelope.state == .needsApproval)
        #expect(outcome.envelope.changed == false)
        #expect(outcome.envelope.error?.code == "mergeReviewChanged")
        #expect(outcome.posts.isEmpty)
        #expect(outcome.envelope.message.hasPrefix(
            "what the merge of job job-7 waits on is not what was reviewed "
            + "(--review abababababab…): it has changed since. It now waits on this: "
            + "card: card A (shard 0), card C (shard 1)."))
        #expect(outcome.envelope.message.hasSuffix(
            " Nothing was sent. To accept what it waits on now, run the command "
            + "this answer names."))
        #expect(outcome.envelope.error?.repairAction == Self.acceptCommand(review: Self.reviewB))
        #expect(outcome.stderr.contains("to accept: \(Self.acceptCommand(review: Self.reviewB))"))
    }

    /// A record from before reviews were named shows none, so no review can
    /// be the one it showed; and the answer does not say it changed.
    @Test func aReviewNamedForARecordThatNamesNoneAcceptsNothing() async throws {
        let outcome = try await run(
            ["merge", "job-7", "--accept-mixed-environment", "--review", Self.reviewA, "--json"],
            routes: [
                "GET /api/jobs/job-7": (200, Self.heldRecord),
                "POST /api/jobs/job-7/merge": (200, Self.accepted),
            ])
        #expect(outcome.envelope.exitCode == 11)
        #expect(outcome.envelope.error?.code == "mergeReviewChanged")
        #expect(outcome.envelope.error?.repairAction == Self.acceptCommand)
        #expect(outcome.envelope.message.contains(
            "(--review abababababab…): its record names no review. It waits on this: "))
        #expect(!outcome.envelope.message.contains("changed since"))
        #expect(outcome.posts.isEmpty)
    }

    /// A review another engine named in a form `--review` would refuse: the
    /// preview prints the flag alone, a command that can be run.
    @Test func aRecordWhoseReviewHasAnotherFormGetsTheFlagAlone() async throws {
        let outcome = try await run(
            ["merge", "job-7", "--json"],
            routes: ["GET /api/jobs/job-7": (200, Self.heldRecord(review: "v2:abc"))])
        #expect(outcome.envelope.exitCode == 11)
        #expect(outcome.envelope.error?.repairAction == Self.acceptCommand)
    }

    /// The record changes between this command's check and the read the
    /// acceptance is sent from: what is sent is the review the command
    /// named, which the engine then refuses.
    @Test func whatIsSentIsTheReviewTheCommandNamedWhateverIsReadNext() async throws {
        let outcome = try await run(
            ["merge", "job-7", "--accept-mixed-environment", "--review", Self.reviewA, "--json"],
            routes: [
                "GET /api/jobs/job-7": (200, Self.heldRecord(review: Self.reviewA)),
                "POST /api/jobs/job-7/merge": (200, Self.accepted),
            ],
            later: [
                "GET /api/jobs/job-7": (
                    200, Self.heldRecord(review: Self.reviewB, second: "card C")),
            ])
        #expect(outcome.sent.filter { $0.method == "GET" && $0.path == "/api/jobs/job-7" }
            .count == 2)
        let body = try #require(
            try JSONSerialization.jsonObject(with: outcome.posts[0].body) as? [String: Any])
        #expect(body["review"] as? String == Self.reviewA)
    }

    @Test func aReviewThatCannotBeUsedIsRefusedBeforeAnythingIsAsked() async throws {
        let cases: [([String], String)] = [
            (["--review", Self.reviewA], "it goes with --accept-mixed-environment"),
            (["--accept-mixed-environment", "--review", "not-a-review"],
             "--review takes the review"),
            (["--accept-mixed-environment", "--review", String(repeating: "AB", count: 32)],
             "--review takes the review"),
            (["--accept-mixed-environment", "--review", Self.reviewA, "--review", Self.reviewB],
             "--review is given once"),
            (["--accept-mixed-environment", "--review", Self.reviewA, "--review", Self.reviewA],
             "--review is given once"),
        ]
        for (flags, says) in cases {
            let outcome = try await run(
                ["merge", "job-7"] + flags + ["--json"],
                routes: ["GET /api/jobs/job-7": (200, Self.heldRecord(review: Self.reviewA))])
            #expect(outcome.envelope.exitCode == 64, "\(flags)")
            #expect(outcome.envelope.message.contains(says), "\(flags)")
            #expect(outcome.envelope.error?.repairAction == Self.reviewCommand, "\(flags)")
            #expect(outcome.sent.filter { $0.path != "/api/capabilities" }.isEmpty, "\(flags)")
        }
    }

    /// Unchanged: with no review named, the acceptance is for the record the
    /// accepting command read.
    @Test func theFlagAloneStillAcceptsWhatTheCommandReads() async throws {
        let outcome = try await run(
            ["merge", "job-7", "--accept-mixed-environment", "--json"],
            routes: [
                "GET /api/jobs/job-7": (200, Self.heldRecord(review: Self.reviewA)),
                "POST /api/jobs/job-7/merge": (200, Self.accepted),
            ])
        #expect(outcome.envelope.exitCode == 0)
        let body = try #require(
            try JSONSerialization.jsonObject(with: outcome.posts[0].body) as? [String: Any])
        #expect(body["review"] as? String == Self.reviewA)
    }

    // MARK: - steerlab-cli remote status

    static var heldStatus: [String: Any] { [
        "schemaVersion": 1, "jobId": "job-7", "kind": "study-submit-bundle",
        "status": "failed", "executor": "slurm", "createdAt": 1_700_000_000.0,
        "notes": [
            "every part finished, and the merge is held for your acceptance: the "
                + "parts did not all run under one environment (card). The parts are "
                + "kept; accepting the difference on this job merges them, with what "
                + "differed and the acceptance recorded in the run",
            "this run is split across shard jobs; each one's scheduler view is "
                + "under shards",
        ],
        "mergeHeld": heldBlock,
    ] }

    @Test func statusOfAHeldMergeNamesThisCommandLinesReview() async throws {
        let outcome = try await run(
            ["status", "job-7", "--json"],
            routes: ["GET /api/jobs/job-7/status": (200, Self.heldStatus)])
        #expect(outcome.envelope.exitCode == 0)
        #expect(outcome.envelope.message
            == "job job-7: every part finished, and the merge is held for your "
            + "acceptance (the parts did not all run under one environment)")
        #expect(outcome.envelope.nextAction?.verb == Self.reviewCommand)
        #expect(outcome.envelope.nextAction?.detail
            == "shows what differs and which conditions each part ran; nothing "
            + "changes without --accept-mixed-environment")
        #expect(outcome.envelope.result?["response"] == (try Self.json(Self.heldStatus)))
        #expect(outcome.posts.isEmpty)

        // A person reads the engine's note and the command.
        let plain = try await run(
            ["status", "job-7"], routes: ["GET /api/jobs/job-7/status": (200, Self.heldStatus)])
        #expect(plain.stdout.contains("job job-7 [failed]"))
        #expect(plain.stdout.contains(
            "  note: every part finished, and the merge is held for your acceptance"))
        #expect(plain.stdout.contains("  to see what would be accepted: \(Self.reviewCommand)"))

        // Any other job's status is what it was: no next action.
        var ordinary = Self.heldStatus
        ordinary["mergeHeld"] = nil
        let other = try await run(
            ["status", "job-7", "--json"],
            routes: ["GET /api/jobs/job-7/status": (200, ordinary)])
        #expect(other.envelope.nextAction == nil)
        #expect(other.envelope.message == "job job-7 is failed")
    }

    // MARK: - The app

    /// What the review states before anything is sent: the engine's account,
    /// whole, that results under different software or hardware can differ
    /// in their numbers, and what each button does.
    @Test func theReviewStatesWhatDiffersAndWhatAcceptingDoes() throws {
        let held = try Self.held()
        #expect(HeldMergeText.reviewLabel == "Review and Merge…")
        #expect(HeldMergeText.acceptLabel == "Accept and Merge")
        #expect(HeldMergeText.reviewTitle(jobID: "job-7") == "Review the held merge of job job-7")
        let paragraphs = HeldMergeText.reviewParagraphs(held: held)
        #expect(paragraphs.count == 4)
        #expect(paragraphs[0]
            == "Every shard of this run finished, and the engine has not merged them: "
            + "the shards did not all run under one environment.")
        #expect(paragraphs[1] == Self.account)
        #expect(paragraphs[1].contains(
            "Results made under different software or hardware can differ in their numbers"))
        // The account counts shards from 0, and the row's chips from 1.
        #expect(paragraphs[2]
            == "The numbers above count shards from 0: shard 0 is the first shard on "
            + "the job's row.")
        #expect(paragraphs[3]
            == "Accept and Merge asks the engine to merge the kept shards. The run and "
            + "its methods then record what differed, which conditions each shard ran, "
            + "and your acceptance. Cancel sends nothing, and the shards stay kept. To "
            + "avoid the difference instead, run the study again with every shard "
            + "under one environment.")
        #expect(HeldMergeText.acceptedLine(jobID: "job-7", accepted: ["card", "CUDA"])
            == "accepted (card, CUDA): the engine is merging the kept shards of job "
            + "job-7, and records what differed and your acceptance in the run")
    }

    /// Studies › Recent server jobs shows one word of state per job. A held
    /// merge there says what it is and where its review is, and offers
    /// neither Resume nor Import Evidence.
    @MainActor @Test func aHeldMergeIsNotAnOrdinaryFailureInTheStudysRecentJobs() async throws {
        let suite = "held-merge-recent-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        var ordinary = Self.jobRecord(status: "failed", error: "out of memory", result: [:])
        ordinary["id"] = "job-8"
        let (session, _) = try Self.stubbed(routes: [
            "GET /api/jobs": (200, ["jobs": [
                Self.jobRecord(
                    status: "failed", error: "shard merge held for the researcher's acceptance: …",
                    result: ["mergeHeld": Self.heldBlock]),
                ordinary,
            ]]),
        ])
        defer { HeldMergeStubURLProtocol.handler = nil }
        let noWorkspace = FileManager.default.temporaryDirectory
            .appending(component: "no-job-origins-\(UUID().uuidString)")
        let jobs = StudyRemoteJobController(defaults: defaults, workspaceRoot: { noWorkspace })
        await jobs.refreshRecentServerJobs(client: Self.client(session))
        let held = try #require(jobs.recentServerJobs.first { $0.id == "job-7" })
        #expect(held.mergeHeld)
        #expect(held.state == "failed")
        #expect(held.displayState
            == "merge held for your acceptance (review it in Compute › Server Jobs)")
        #expect(!RemoteJobStatusClass.offersResume(status: held.state))
        #expect(!ExperimentPanel.jobOffersEvidenceImport(verb: held.verb, state: held.state))
        let failed = try #require(jobs.recentServerJobs.first { $0.id == "job-8" })
        #expect(!failed.mergeHeld)
        #expect(failed.displayState == "failed")

        // Accepted from Server Jobs: the next refresh says so.
        let (after, _) = try Self.stubbed(routes: [
            "GET /api/jobs": (200, ["jobs": [
                Self.jobRecord(
                    status: "merging", error: nil,
                    result: ["mergeAccepted": ["differences": ["card"]]]),
            ]]),
        ])
        await jobs.refreshRecentServerJobs(client: Self.client(after))
        let merging = try #require(jobs.recentServerJobs.first { $0.id == "job-7" })
        #expect(!merging.mergeHeld)
        #expect(merging.displayState == "merging")
        #expect(HeldMergeText.followerLine(jobID: "job-7")
            == "job job-7 did not fail: every shard finished, and the merge is held "
            + "for your acceptance. Review it on this job in Compute › Server Jobs.")
    }
}

private final class HeldMergeStubURLProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var handler: (@Sendable (URLRequest) throws -> (Data, Int))?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let handler = Self.handler else {
            client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
            return
        }
        do {
            let (data, status) = try handler(request)
            let response = HTTPURLResponse(
                url: request.url!, statusCode: status, httpVersion: "HTTP/1.1",
                headerFields: ["Content-Type": "application/json"])!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}
}
