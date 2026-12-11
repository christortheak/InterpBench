import Foundation

// =============================================================================
// A split run's merge, held for the researcher.
//
// A fan-out gives each shard a consecutive slice of the run's records, in
// condition order, so shards that ran under different software or hardware
// put that difference on whatever is compared across them. The engine does not merge such
// shards on its own (`experiment/sharding.py`, `_prove_one_environment`): the
// run's job stops with what it waits for on its record, `result.mergeHeld`,
// and every shard is kept. `POST /api/jobs/{id}/merge` with the acceptance in
// so many words returns the job to `merging`.
//
// An engine from before this never writes `result.mergeHeld`, and its answer
// to the request would be a "not found" that reads like "no such job". So the
// acceptance is offered, and sent, only for a job whose record carries the
// block. `ClusterClient.acceptMixedMerge` holds that rule for every caller.
// =============================================================================

/// What a held merge waits on: `result.mergeHeld` on the job's record, as it
/// arrived. Every field is read on its own, so a block in a shape this client
/// does not expect still reads as a held merge and costs nothing else.
public struct HeldShardMerge: Sendable, Equatable {

    /// The block as the engine wrote it. The command line's answer carries
    /// it whole.
    public let record: [String: JSONValue]

    /// Nil unless `value` is a JSON object.
    public init?(_ value: JSONValue?) {
        guard case .object(let record)? = value else { return nil }
        self.record = record
    }

    /// The held merge on a job record read as plain JSON
    /// (`GET /api/jobs/{id}`), or nil when the job is not waiting.
    public static func inJobRecord(_ record: JSONValue) -> HeldShardMerge? {
        guard case .object(let job) = record, case .object(let result)? = job["result"]
        else { return nil }
        return HeldShardMerge(result["mergeHeld"])
    }

    /// Why the merge is held: `mixedShardEnvironment`.
    public var reason: String? {
        if case .string(let value)? = record["reason"] { return value }
        return nil
    }

    /// The names of the differences the merge asks about.
    public var needsAcceptance: [String] {
        Self.strings(record["needsAcceptance"])
    }

    /// The engine's name for what this record shows (which shards state
    /// what, and which conditions each ran). An acceptance sent with it is
    /// refused when the merge waits on something else by then. Nil from an
    /// engine that does not name it.
    public var review: String? {
        if case .string(let value)? = record["review"], !value.isEmpty { return value }
        return nil
    }

    /// The engine's own command for the acceptance, on the engine's host.
    /// Shown nowhere by this client, which names its own.
    public var engineRepairAction: String? {
        if case .string(let value)? = record["repairAction"] { return value }
        return nil
    }

    /// What differs, which conditions each shard ran, and what that touches,
    /// in the engine's sentences.
    public var account: String {
        Self.account(
            differences: record["differences"],
            needsAcceptance: record["needsAcceptance"],
            shardConditions: record["shardConditions"])
    }

    // MARK: - The account (twin of `sharding.held_account`)

    /// Twin of the engine's `sharding.held_account`: the same sentences for
    /// the same record, so the app, this command line, the Python client,
    /// and the engine's own command say one thing. Like the engine's, it
    /// reads any shape without failing.
    ///
    /// Two limits, both outside what the engine writes today (its values are
    /// strings, lists of strings, or missing). A number arrives here without saying whether it
    /// was written as a whole number, so `1.0` reads as `1`. And a list or
    /// an object where a shard index, a condition, or a record count belongs
    /// is shown as JSON, where Python would show its own notation.
    public static func account(
        differences: JSONValue?, needsAcceptance: JSONValue?, shardConditions: JSONValue?
    ) -> String {
        var differing: [String: JSONValue] = [:]
        if case .object(let object)? = differences { differing = object }
        let what = strings(needsAcceptance).map { name in
            "\(name): " + objects(differing[name]).map { group in
                "\(shown(group["value"])) (\(shardsSaid(group["shards"])))"
            }.joined(separator: ", ")
        }.joined(separator: "; ")
        let who = objects(shardConditions).map { entry in
            "shard \(pythonText(entry["shard"])) ran " + objects(entry["conditions"]).map { ran in
                let records = ran["records"]
                let one = records == .number(1) || records == .bool(true)
                return "\(pythonText(ran["condition"])) (\(pythonText(records)) "
                    + "record\(one ? "" : "s"))"
            }.joined(separator: ", ")
        }.joined(separator: "; ")
        return "\(what). Shards are consecutive slices of the run, in condition "
            + "order: \(who). Results made under different software or hardware "
            + "can differ in their numbers, so a comparison that sets one "
            + "shard's records against another's carries that difference, "
            + "whether the two shards ran different conditions or parts of one."
    }

    /// The strings of a JSON list; anything else in it is left out.
    static func strings(_ value: JSONValue?) -> [String] {
        guard case .array(let items)? = value else { return [] }
        return items.compactMap { item in
            if case .string(let text) = item { return text }
            return nil
        }
    }

    /// The objects of a JSON list; anything else in it is left out.
    private static func objects(_ value: JSONValue?) -> [[String: JSONValue]] {
        guard case .array(let items)? = value else { return [] }
        return items.compactMap { item in
            if case .object(let object) = item { return object }
            return nil
        }
    }

    /// "shard 0", "shards 0, 2": the whole numbers of the list.
    private static func shardsSaid(_ value: JSONValue?) -> String {
        var shards: [String] = []
        if case .array(let items)? = value {
            for item in items {
                switch item {
                case .number(let number):
                    if let whole = Int(exactly: number) { shards.append(String(whole)) }
                case .bool(let flag):
                    // Python counts a boolean as a whole number.
                    shards.append(flag ? "True" : "False")
                default:
                    break
                }
            }
        }
        return (shards.count == 1 ? "shard " : "shards ") + shards.joined(separator: ", ")
    }

    /// A value a shard states: a string as it is, a missing one as "not
    /// recorded", anything else as JSON with sorted keys (`sharding._shown`).
    private static func shown(_ value: JSONValue?) -> String {
        switch value {
        case nil, .null?: return "not recorded"
        case .string(let text)?: return text
        case .some(let other): return pythonJSON(other)
        }
    }

    /// A value inside a sentence, as Python's `str` writes it.
    private static func pythonText(_ value: JSONValue?) -> String {
        switch value {
        case nil, .null?: return "None"
        case .string(let text)?: return text
        case .bool(let flag)?: return flag ? "True" : "False"
        case .number(let number)?: return pythonNumber(number)
        case .some(let other): return pythonJSON(other)
        }
    }

    private static func pythonNumber(_ number: Double) -> String {
        if let whole = Int(exactly: number) { return String(whole) }
        return "\(number)"
    }

    /// `json.dumps(value, sort_keys=True, ensure_ascii=False)`.
    private static func pythonJSON(_ value: JSONValue) -> String {
        switch value {
        case .null: return "null"
        case .bool(let flag): return flag ? "true" : "false"
        case .number(let number): return pythonNumber(number)
        case .string(let text): return pythonQuoted(text)
        case .array(let items):
            return "[" + items.map(pythonJSON).joined(separator: ", ") + "]"
        case .object(let object):
            let keys = object.keys.sorted {
                $0.unicodeScalars.lexicographicallyPrecedes($1.unicodeScalars)
            }
            return "{" + keys.map { "\(pythonQuoted($0)): \(pythonJSON(object[$0] ?? .null))" }
                .joined(separator: ", ") + "}"
        }
    }

    private static func pythonQuoted(_ text: String) -> String {
        var quoted = "\""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"": quoted += "\\\""
            case "\\": quoted += "\\\\"
            case "\n": quoted += "\\n"
            case "\r": quoted += "\\r"
            case "\t": quoted += "\\t"
            case "\u{08}": quoted += "\\b"
            case "\u{0C}": quoted += "\\f"
            default:
                if scalar.value < 0x20 {
                    quoted += String(format: "\\u%04x", scalar.value)
                } else {
                    quoted.unicodeScalars.append(scalar)
                }
            }
        }
        return quoted + "\""
    }
}

/// `result.mergeAccepted` on a job whose held merge was accepted: when, and
/// which differences the acceptance covered.
public struct ShardMergeAcceptance: Sendable, Equatable {
    /// The engine's UTC stamp, `2026-01-01T00:00:00Z`.
    public var at: String?
    public var differences: [String]

    /// Nil unless `value` is a JSON object.
    public init?(_ value: JSONValue?) {
        guard case .object(let record)? = value else { return nil }
        if case .string(let stamp)? = record["at"] { at = stamp }
        differences = HeldShardMerge.strings(record["differences"])
    }
}

/// `POST /api/jobs/{id}/merge`: the engine's answer to an acceptance. The job
/// is `merging`; the merge itself runs on the engine's next pass.
public struct RemoteMergeAcceptance: Sendable, Equatable {
    /// The answer as it arrived, so a field this client does not know still
    /// reaches the caller.
    public var document: JSONValue

    public init(document: JSONValue) {
        self.document = document
    }

    public var jobId: String? { LenientFields(document)?.string("jobId") }
    public var status: String? { LenientFields(document)?.string("status") }
    /// The differences the engine recorded as accepted.
    public var accepted: [String] { LenientFields(document)?.strings("accepted") ?? [] }
}

/// The job is not waiting for an acceptance: its record carries no
/// `result.mergeHeld`. Thrown by `ClusterClient.acceptMixedMerge` before
/// anything is sent.
public struct MergeNotHeld: Error, CustomStringConvertible, LocalizedError, Equatable {
    public let jobID: String
    public let status: String?

    public init(jobID: String, status: String?) {
        self.jobID = jobID
        self.status = status
    }

    public var description: String {
        HeldMergeText.notHeldReason(jobID: jobID, status: status)
    }
    public var errorDescription: String? { description }
}

/// An acceptance the engine refused (HTTP 409, code `mergeAcceptRefused`):
/// `detail` is its sentence. The record changed between the read and the
/// request, for example because the merge was accepted from elsewhere.
public struct MergeAcceptRefusal: Error, CustomStringConvertible, LocalizedError, Equatable {
    public let detail: String
    public let code: String

    public init(detail: String, code: String = "mergeAcceptRefused") {
        self.detail = detail
        self.code = code
    }

    public var description: String { detail }
    public var errorDescription: String? { detail }

    /// The refusal a 409 body carries; nil for a body without a sentence.
    public static func from(errorBody: String) -> MergeAcceptRefusal? {
        struct Body: Decodable {
            var detail: String
            var code: String?
        }
        guard let data = errorBody.data(using: .utf8),
            let body = try? JSONDecoder().decode(Body.self, from: data)
        else { return nil }
        return MergeAcceptRefusal(detail: body.detail, code: body.code ?? "mergeAcceptRefused")
    }
}

extension RemoteJobRecord {
    /// What this job's merge waits on, when its shards did not all run under
    /// one environment. Nil for every other job, and for every job on an
    /// engine from before held merges: the acceptance is offered only where
    /// this is set.
    public var mergeHeld: HeldShardMerge? { HeldShardMerge(result?["mergeHeld"]) }

    /// The acceptance a held merge was given, once it has one.
    public var mergeAccepted: ShardMergeAcceptance? {
        ShardMergeAcceptance(result?["mergeAccepted"])
    }

    /// Whether the record names a merged run: a split run's own
    /// (`runDirectory`), or a pipeline's, which goes on to its remaining
    /// stages with it (`mergedRunDirectory`).
    public var hasMergedRun: Bool {
        ["runDirectory", "mergedRunDirectory"].contains { key in
            if case .string(let path)? = result?[key] { return !path.isEmpty }
            return false
        }
    }

    /// The status a job row reads. A held merge stops its job as `failed`,
    /// and it is not a failure: every shard finished and is kept.
    public var displayStatus: String {
        mergeHeld == nil
            ? RemoteJobStatusClass.displayText(for: status) : HeldMergeText.rowStatus
    }

    /// The failure a job row shows in red: the record's error, except on a
    /// held merge, whose row says what it waits for instead.
    public var rowFailure: String? {
        guard mergeHeld == nil, let error, !error.isEmpty else { return nil }
        return error
    }
}

/// Every sentence this client says about a held merge: the command line's
/// answers (twins of the Python client's `job_reads.merge` and `status`) and
/// the app's row, review, and report.
public enum HeldMergeText {

    public static let acceptFlag = "--accept-mixed-environment"
    /// Carries the name of what a preview showed (the held record's
    /// `review`): an acceptance that carries one is for that review only.
    public static let reviewFlag = "--review"

    // MARK: - The command line

    /// `steerlab-cli remote merge <id>` aimed where this invocation is.
    /// `target` is `--site <id>` or `--url <server>`, never a token. An
    /// accept command names the `review` it was printed for, so running it
    /// later accepts that and nothing the merge has come to wait on since.
    public static func mergeCommand(
        jobID: String, target: String, accept: Bool, review: String? = nil
    ) -> String {
        "steerlab-cli remote merge \(jobID)" + (accept ? " \(acceptFlag)" : "")
            + (accept && review != nil ? " \(reviewFlag) \(review!)" : "")
            + " \(target) --json"
    }

    /// Whether `value` has the form of a review's name: the 64 lowercase
    /// hexadecimal digits the engine gives (`sharding.is_review`).
    public static func isReview(_ value: String) -> Bool {
        value.utf8.count == 64 && value.utf8.allSatisfy {
            ($0 >= 0x30 && $0 <= 0x39) || ($0 >= 0x61 && $0 <= 0x66)
        }
    }

    public static let reviewUnusableReason =
        "\(reviewFlag) takes the review a merge's preview printed in its accept "
        + "command (64 hexadecimal digits)"

    public static let reviewGivenTwiceReason =
        "\(reviewFlag) is given once: an acceptance is for one review"

    public static let reviewWithoutAcceptReason =
        "\(reviewFlag) names the review an acceptance is for; it goes with "
        + "\(acceptFlag). Without either, remote merge shows what would be accepted"

    /// What `remote merge` answers when the review its command names is not
    /// what the merge waits on now (twin of the engine's
    /// `sharding.review_changed_account`, and the Python client's ending).
    public static func reviewChangedReason(
        jobID: String, asked: String, held: HeldShardMerge
    ) -> String {
        // A record that names no review (an engine from before reviews were
        // named) shows none, so nothing can be said to have changed.
        "what the merge of job \(jobID) waits on is not what was reviewed "
            + "(\(reviewFlag) \(asked.prefix(12))…): "
            + (held.review == nil
                ? "its record names no review. It" : "it has changed since. It now")
            + " waits on this: " + held.account
            + " Nothing was sent. To accept what it waits on now, run the command "
            + "this answer names."
    }

    /// `steerlab-cli remote status <id>` aimed where this invocation is.
    public static func statusCommand(jobID: String, target: String) -> String {
        "steerlab-cli remote status \(jobID) \(target) --json"
    }

    public static func notHeldReason(jobID: String, status: String?) -> String {
        "job \(jobID) is not waiting for an acceptance (it is \(status ?? "unknown")): "
            + "there is no held merge to accept"
    }

    /// What `remote merge` answers without the flag: what would be accepted,
    /// and that nothing was sent.
    public static func needsAcceptanceReason(jobID: String, held: HeldShardMerge) -> String {
        "the merge of job \(jobID) is held for your acceptance: its shards did "
            + "not all run under one environment — " + held.account
            + " Nothing was sent. With \(acceptFlag) the engine merges the kept "
            + "shards and records what differed and your acceptance in the run "
            + "and its methods."
    }

    /// The report of a sent acceptance, on the command line and in the app.
    public static func acceptedLine(jobID: String, accepted: [String]) -> String {
        "accepted (\(accepted.joined(separator: ", "))): the engine is merging the "
            + "kept shards of job \(jobID), and records what differed and your "
            + "acceptance in the run"
    }

    public static let afterAcceptanceDetail =
        "the merged run is ready when this job is succeeded"

    /// `remote status` of a job whose merge is held.
    public static func statusMessage(jobID: String) -> String {
        "job \(jobID): every part finished, and the merge is held for your "
            + "acceptance (the parts did not all run under one environment)"
    }

    public static let reviewDetail =
        "shows what differs and which conditions each part ran; nothing changes "
        + "without \(acceptFlag)"

    // MARK: - The app

    /// The row's status, in place of `failed`.
    public static let rowStatus = "merge held (needs your review)"

    public static let reviewLabel = "Review and Merge…"
    public static let acceptLabel = "Accept and Merge"

    public static let reviewHelp =
        "see what differs between this run's shards and which conditions each "
        + "one ran, then accept the difference and merge, or leave the run as "
        + "it is — nothing is sent until you accept"

    /// The line under a held job's row.
    public static func rowLine(held: HeldShardMerge) -> String {
        let needs = held.needsAcceptance.joined(separator: ", ")
        return "Every shard finished, and the merge is held for your acceptance: "
            + "the shards did not all run under one environment"
            + (needs.isEmpty ? "" : " (\(needs))")
            + ". The shards are kept. \(reviewLabel) shows what differs."
    }

    /// The line under a job whose held merge was accepted. The acceptance is
    /// on the record from the moment it is given and the merge follows it,
    /// so the line says "merged" only of a job whose record names the merged
    /// run (`RemoteJobRecord.hasMergedRun`), whatever its status then is: a
    /// pipeline's job goes on, and may stop, after its merge.
    public static func acceptedRowLine(
        _ acceptance: ShardMergeAcceptance, merged: Bool, status: String
    ) -> String {
        let covered = acceptance.differences.joined(separator: ", ")
        let accepted = (covered.isEmpty ? "" : " (\(covered))")
            + (acceptance.at.map { " at \($0)" } ?? "")
        if merged {
            return "merged with its shards' different environments accepted"
                + accepted + "; the run and its methods record what differed"
        }
        if RemoteJobStatusClass.classify(status: status) == .inFlight {
            return "its shards' different environments were accepted" + accepted
                + "; the engine merges the kept shards, and the run and its "
                + "methods record what differed"
        }
        return "its shards' different environments were accepted" + accepted
            + ", and the job then stopped: see its error"
    }

    public static func reviewTitle(jobID: String) -> String {
        "Review the held merge of job \(jobID)"
    }

    /// What the review states before anything is sent: that the merge is
    /// held, the engine's account of what differs and which conditions each
    /// shard ran, how its shard numbers read against the row, and what each
    /// button does.
    public static func reviewParagraphs(held: HeldShardMerge) -> [String] {
        [
            "Every shard of this run finished, and the engine has not merged "
                + "them: the shards did not all run under one environment.",
            held.account,
            "The numbers above count shards from 0: shard 0 is the first "
                + "shard on the job's row.",
            "\(acceptLabel) asks the engine to merge the kept shards. The run "
                + "and its methods then record what differed, which conditions "
                + "each shard ran, and your acceptance. Cancel sends nothing, "
                + "and the shards stay kept. To avoid the difference instead, "
                + "run the study again with every shard under one environment.",
        ]
    }

    /// What to do when the engine refuses an acceptance, where its sentence
    /// names no repair of its own.
    public static let refusedAdvice =
        "The job list has been read again: the row shows where the job stands now"

    /// A held merge in a list that shows one word of state (Studies › Recent
    /// server jobs): what it is, and where the review is.
    public static let recentJobState =
        "merge held for your acceptance (review it in Compute › Server Jobs)"

    /// The line a followed job's log gains when the job stopped at a held
    /// merge, so `failed` is not the last word on it.
    public static func followerLine(jobID: String) -> String {
        "job \(jobID) did not fail: every shard finished, and the merge is held "
            + "for your acceptance. Review it on this job in Compute › Server Jobs."
    }
}

extension ExperimentCLIRunner {

    /// The job ids on a `remote merge` command line: everything after the
    /// verb that is neither a flag nor a connection flag's value.
    static func remoteMergePositionals(_ args: [String]) -> [String] {
        var found: [String] = []
        var index = 1
        while index < args.count {
            let argument = args[index]
            if ["--site", "--url", "--token", HeldMergeText.reviewFlag].contains(argument) {
                index += 2
                continue
            }
            if !argument.hasPrefix("--") { found.append(argument) }
            index += 1
        }
        return found
    }

    /// `remote merge <job-id> [--accept-mixed-environment]`: a split run
    /// whose shards did not all run under one environment waits for the
    /// researcher (the job's record carries `result.mergeHeld`). Without the
    /// flag this shows what would be accepted and sends nothing
    /// (`needsApproval`, 11); with it, the engine merges the kept shards and
    /// records the difference and the acceptance in the run. A job that is
    /// not waiting is never asked about, so an engine from before the
    /// request cannot answer "not found". Twin of the Python client's
    /// `job_reads.merge`.
    ///
    /// `target` is `--site <id>` or `--url <server>`, as this invocation was
    /// aimed; every command this names carries it, and never a token.
    static func runRemoteMerge(
        _ args: [String], client: ClusterClient, json: Bool, target: String,
        endpoint: String, siteSummary: String?, sink: ExperimentCLISink
    ) async throws -> ExperimentCLIResult {
        let positionals = Self.remoteMergePositionals(args)
        guard positionals.count == 1 else {
            throw ExperimentError.malformed(
                "remote merge needs one job id",
                repair: "steerlab-cli remote merge <job-id> --site <id> --json")
        }
        let jobID = try Self.remoteJobID(positionals[0], verb: "merge")
        let accepting = args.contains(HeldMergeText.acceptFlag)
        // The review an acceptance is for, when the command names one.
        var asked: String?
        if let at = args.firstIndex(of: HeldMergeText.reviewFlag) {
            let preview = HeldMergeText.mergeCommand(
                jobID: jobID, target: target, accept: false)
            guard args.filter({ $0 == HeldMergeText.reviewFlag }).count == 1 else {
                throw ExperimentError.malformed(
                    HeldMergeText.reviewGivenTwiceReason, repair: preview)
            }
            guard at + 1 < args.count, HeldMergeText.isReview(args[at + 1]) else {
                throw ExperimentError.malformed(
                    HeldMergeText.reviewUnusableReason, repair: preview)
            }
            guard accepting else {
                throw ExperimentError.malformed(
                    HeldMergeText.reviewWithoutAcceptReason, repair: preview)
            }
            asked = args[at + 1]
        }
        var common: [String: JSONValue] = [
            "endpoint": .string(endpoint), "jobID": .string(jobID),
        ]
        if let siteSummary { common["site"] = .string(siteSummary) }
        let watch = HeldMergeText.statusCommand(jobID: jobID, target: target)

        func stop(_ state: SteerLabCLIState, code: String, reason: String, repair: String,
                  payload: [String: JSONValue]) -> ExperimentCLIStop {
            // A new verb, so both modes exit with the state's own code.
            sink.err("steerlab-cli remote: \(reason)\n")
            return ExperimentCLIStop(
                exitCode: state.exitCode, state: state, code: code, reason: reason,
                repairAction: repair, payload: payload)
        }
        func noSuchJob() -> ExperimentCLIStop {
            stop(.notFound, code: "notFound", reason: "no job '\(jobID)' on this server",
                 repair: "steerlab-cli remote jobs \(target) --json — list the server's "
                    + "job records, then re-run with an id from it",
                 payload: common)
        }
        func notHeld(status: String?) -> ExperimentCLIStop {
            stop(.refused, code: "mergeNotHeld",
                 reason: HeldMergeText.notHeldReason(jobID: jobID, status: status),
                 repair: watch, payload: common)
        }

        let record: JSONValue
        do {
            record = try await client.jobDocument(jobID)
        } catch let ClusterClient.ClientError.badResponse(status, _) where status == 404 {
            throw noSuchJob()
        }
        guard let held = HeldShardMerge.inJobRecord(record) else {
            throw notHeld(status: LenientFields(record)?.string("status"))
        }
        let accepted = held.needsAcceptance
        // The command names the review this answer shows, so running it
        // later accepts that and nothing the merge has come to wait on since.
        // A record whose own review has not the form of one (another engine
        // wrote it) gets the flag alone: `--review` would refuse that name.
        let accept = HeldMergeText.mergeCommand(
            jobID: jobID, target: target, accept: true,
            review: held.review.flatMap { HeldMergeText.isReview($0) ? $0 : nil })
        if let asked, asked != held.review {
            var payload = common
            payload["mergeHeld"] = .object(held.record)
            let refusal = stop(
                .needsApproval, code: "mergeReviewChanged",
                reason: HeldMergeText.reviewChangedReason(
                    jobID: jobID, asked: asked, held: held),
                repair: accept, payload: payload)
            sink.err("  to accept: \(accept)\n")
            throw refusal
        }
        guard accepting else {
            var payload = common
            payload["mergeHeld"] = .object(held.record)
            let refusal = stop(
                .needsApproval, code: "mergeNeedsAcceptance",
                reason: HeldMergeText.needsAcceptanceReason(jobID: jobID, held: held),
                repair: accept, payload: payload)
            sink.err("  to accept: \(accept)\n")
            throw refusal
        }

        let answer: RemoteMergeAcceptance
        do {
            answer = try await client.acceptMixedMerge(jobID, reviewed: held)
        } catch let gone as MergeNotHeld {
            // The record stopped waiting between the two reads.
            throw notHeld(status: gone.status)
        } catch let refusal as MergeAcceptRefusal {
            // The engine's own sentence: the job stopped waiting meanwhile.
            var payload = common
            payload["refusal"] = .string(refusal.code)
            throw stop(.refused, code: "mergeAcceptRefused", reason: refusal.detail,
                       repair: watch, payload: payload)
        } catch let ClusterClient.ClientError.badResponse(status, _) where status == 404 {
            throw noSuchJob()
        }
        let line = HeldMergeText.acceptedLine(jobID: jobID, accepted: accepted)
        if !json { sink.out(line) }
        var payload = common
        payload["accepted"] = .array(accepted.map { .string($0) })
        payload["response"] = answer.document
        var result = ExperimentCLIResult(message: line, changed: true, payload: payload)
        result.nextAction = SteerLabCLIEnvelope.NextAction(
            verb: watch, detail: HeldMergeText.afterAcceptanceDetail)
        return result
    }
}
