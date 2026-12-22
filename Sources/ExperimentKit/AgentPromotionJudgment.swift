import CryptoKit
import Foundation

/// Promotion from a deferred (client-judged) sweep, and the note promotion
/// adds when the run it uses is not the concept's most recent sweep.
///
/// A deferred sweep's own `recommendations.json` entry stays at "awaiting
/// judgment"; the selection is computed in the judgment run that completes
/// it. The Mac never writes such a sweep, but a workspace can hold one the
/// Python engine ran, and `AgentPromotion.promote` mints from it here. Server
/// twin: `promote.completed_judgment`, `promote._settled_entry`, and
/// `promote.newer_sweep_note`; the shared cases are
/// `Tests/Fixtures/cross-engine/deferred-sweep-promotion.json`.
extension AgentPromotion {

    /// How a deferred sweep's entry begins while its packets wait. Server
    /// twin: `promote.AWAITING_JUDGMENT`.
    static let awaitingJudgment = "awaiting judgment"

    static func isAwaitingJudgment(_ entry: SweepRunCatalog.Recommendation?) -> Bool {
        guard case .failure(let message)? = entry else { return false }
        return message.hasPrefix(awaitingJudgment)
    }

    /// What the judgment run that completed a sweep says of one concept.
    struct JudgedEntry {
        var judgmentRun: String
        var recommendation: SweepRunCatalog.Recommendation
        /// The entry as written, for the answer rules' raw reading.
        var raw: JSONValue
    }

    enum Completion {
        case none
        case completed(JudgedEntry)
        /// A judgment run names this sweep and cannot be relied on: refused,
        /// never read as absent.
        case unusable(String)
        /// Several verified judgments of this sweep disagree: none is used
        /// automatically.
        case conflicting(JudgmentConflict)
    }

    /// One verified completion of a sweep.
    struct AcceptedJudgment: Equatable, Sendable {
        var run: String
        /// Its `recommendations.json`, as written.
        var recommendations: [String: JSONValue]
    }

    enum AcceptedJudgments {
        case found([AcceptedJudgment])
        case unusable(String)
    }

    /// Every verified completion of a sweep, in name order. One that fails
    /// verification is unusable when no verified one comes before it, and is
    /// passed over after one. Server twin:
    /// `judgment_evidence.accepted_judgments`.
    static func acceptedJudgments(
        experiment: String, sweepRun: String,
        runsDirectory: URL = ExperimentStore.runsDirectory
    ) -> AcceptedJudgments {
        let entries =
            (try? FileManager.default.contentsOfDirectory(
                atPath: runsDirectory.path(percentEncoded: false))) ?? []
        var found: [AcceptedJudgment] = []
        for run in entries.sorted() {
            let directory = runsDirectory.appending(component: run)
            guard let marker = jsonObject(directory.appending(component: "judgment-source.json")),
                marker["sweepRun"] == .string(sweepRun)
            else { continue }
            if let why = markerProblem(
                marker, in: directory, experiment: experiment,
                judging: jsonObject(
                    runsDirectory.appending(components: sweepRun, "judging-manifest.json")))
            {
                if !found.isEmpty { continue }
                return .unusable(
                    "completion record in '\(run)' failed verification (\(why)) — an "
                        + "unverified judgment run is never canonical; inspect it by hand "
                        + "(completing again does not repair it: restore the run folder "
                        + "from an intact copy if you have one)")
            }
            found.append(
                .init(
                    run: run,
                    recommendations: jsonObject(
                        directory.appending(component: "recommendations.json")) ?? [:]))
        }
        return .found(found)
    }

    /// Accepted judgments of one sweep that disagree. Server twin:
    /// `judgment_evidence.ConflictingJudgments`.
    struct JudgmentConflict: Equatable, Sendable {
        let sweepRun: String
        let judgments: [AcceptedJudgment]

        /// Nil when they agree on every concept: the same winning cell and
        /// scores, or the same reason no cell won.
        init?(sweepRun: String, judgments: [AcceptedJudgment]) {
            self.sweepRun = sweepRun
            self.judgments = judgments
            if concepts.isEmpty { return nil }
        }

        private static func outcome(_ entry: JSONValue?) -> [JSONValue] {
            switch entry {
            case .string?: return [entry!]
            case .object(let fields)?:
                return ["winningCell", "metrics", "control"].map { fields[$0] ?? .null }
            default: return []
            }
        }

        /// The concepts they disagree on.
        var concepts: [String] {
            Set(judgments.flatMap(\.recommendations.keys)).sorted().filter { concept in
                let first = Self.outcome(judgments.first?.recommendations[concept])
                return judgments.dropFirst().contains {
                    Self.outcome($0.recommendations[concept]) != first
                }
            }
        }

        private static func number(_ value: JSONValue?) -> Double? {
            if case .number(let number)? = value { return number }
            return nil
        }

        private static func said(_ entry: JSONValue?) -> String {
            switch entry {
            case .string(let reason)?: return "no cell won (\(reason))"
            case .object(let fields)?:
                var cell: [String: JSONValue] = [:]
                if case .object(let found)? = fields["winningCell"] { cell = found }
                var metrics: [String: JSONValue] = [:]
                if case .object(let found)? = fields["metrics"] { metrics = found }
                func text(_ value: JSONValue?) -> String { number(value).map { "\($0)" } ?? "?" }
                let layer = text(cell["layer"])
                return "L\(layer.hasSuffix(".0") ? String(layer.dropLast(2)) : layer) "
                    + "α\(text(cell["alpha"])) (judgeScore \(text(metrics["judgeScore"])))"
            default: return "nothing is recorded"
            }
        }

        /// Every folder, and what each says.
        func sentence(_ subject: String? = nil) -> String {
            let differing = concepts
            let said = judgments.map { judgment in
                differing.map { "for '\($0)': \(Self.said(judgment.recommendations[$0]))" }
                    .joined(separator: ", and ")
            }
            return "\(subject ?? "sweep run '\(sweepRun)'") has \(judgments.count) accepted "
                + "judgments, and they disagree: "
                + zip(judgments, said).map { "judgment run '\($0.run)' says \($1)" }
                .joined(separator: "; ")
                + (Set(said).count == 1 ? " (the recorded scores differ)" : "")
        }

        /// The cell each judgment chose for `concept`, without repeats.
        func cells(_ concept: String) -> [HeldSweepConditions.Cell] {
            judgments.reduce(into: []) { out, judgment in
                guard case .object(let fields)? = judgment.recommendations[concept],
                    case .object(let cell)? = fields["winningCell"]
                else { return }
                let found = HeldSweepConditions.Cell(
                    layer: Self.number(cell["layer"]).flatMap { Int(exactly: $0) },
                    alpha: Self.number(cell["alpha"]))
                if !out.contains(found) { out.append(found) }
            }
        }
    }

    /// The disagreement among a sweep's accepted judgments, or nil.
    static func judgmentConflict(experiment: String, sweepRun: String) -> JudgmentConflict? {
        guard case .found(let found) = acceptedJudgments(experiment: experiment, sweepRun: sweepRun)
        else { return nil }
        return JudgmentConflict(sweepRun: sweepRun, judgments: found)
    }

    /// What is said of a sweep with more than one accepted judgment, or nil:
    /// which one counts where they agree, else the conflict. Server twin:
    /// `judgment_evidence.duplicates_note`.
    static func duplicatesNote(experiment: String, sweepRun: String?) -> String? {
        guard let sweepRun, !sweepRun.isEmpty,
            case .found(let found) = acceptedJudgments(experiment: experiment, sweepRun: sweepRun),
            found.count > 1
        else { return nil }
        if let conflict = JudgmentConflict(sweepRun: sweepRun, judgments: found) {
            return conflict.sentence()
        }
        return "sweep run '\(sweepRun)' has \(found.count) accepted judgments, and they agree: "
            + found.map { "'\($0.run)'" }.joined(separator: ", ")
            + ". The earliest, '\(found[0].run)', is the one used"
    }

    /// The completed judgment of a deferred sweep: the first of the verified
    /// ones, in name order, where they agree, chosen and verified as the
    /// engine's projection does it (`judgment_evidence.find_judgment_run`).
    static func completedJudgment(
        experiment: String, concept: String, sweepRun: String,
        runsDirectory: URL = ExperimentStore.runsDirectory
    ) -> Completion {
        let accepted: [AcceptedJudgment]
        switch acceptedJudgments(
            experiment: experiment, sweepRun: sweepRun, runsDirectory: runsDirectory)
        {
        case .unusable(let why): return .unusable(why)
        case .found(let found): accepted = found
        }
        guard let judgment = accepted.first else { return .none }
        if let conflict = JudgmentConflict(sweepRun: sweepRun, judgments: accepted) {
            return .conflicting(conflict)
        }
        let run = judgment.run
        switch judgment.recommendations[concept] {
        case .string(let reason)?:
            return .completed(
                .init(judgmentRun: run, recommendation: .failure(reason), raw: .string(reason)))
        case .object(let fields)?:
            let stampedRun = fields["judgmentRun"] ?? .string(run)
            guard fields["sweepRun"] == .string(sweepRun), stampedRun == .string(run) else {
                return .unusable(
                    "judgment run '\(run)' carries a recommendation stamped for sweep run "
                        + "'\(plain(fields["sweepRun"]))' and judgment run "
                        + "'\(plain(stampedRun))', so its evidence does not name itself "
                        + "(copied or edited run?)")
            }
            guard let data = try? JSONEncoder().encode(JSONValue.object(fields)),
                let selection = try? JSONDecoder().decode(
                    ExperimentManifest.SelectionProvenance.self, from: data)
            else {
                return .unusable(
                    "judgment run '\(run)' carries a recommendation for it that cannot be read")
            }
            return .completed(
                .init(judgmentRun: run, recommendation: .selected(selection), raw: .object(fields)))
        default:
            return .unusable("judgment run '\(run)' carries no recommendation for it")
        }
    }

    /// Why a completion marker does not verify, in the engine's words, or nil.
    private static func markerProblem(
        _ marker: [String: JSONValue], in directory: URL, experiment: String,
        judging: [String: JSONValue]?
    ) -> String? {
        func value(_ object: [String: JSONValue], _ key: String) -> JSONValue? {
            object[key] == .null ? nil : object[key]
        }
        if marker["schema"] != .number(1) {
            return "schema \(quoted(marker["schema"])), expected 1"
        }
        if marker["experiment"] != .string(experiment) {
            return "experiment \(quoted(marker["experiment"])), expected '\(experiment)'"
        }
        guard let judging else {
            return "the sweep run's judging manifest cannot be read — no packet pin to "
                + "verify against"
        }
        if value(marker, "packetsSha256") != value(judging, "packetsSha256") {
            return "packet pin does not match the sweep's judging manifest"
        }
        if value(marker, "experimentHashAtJudgment") != value(judging, "experimentHash") {
            return "judgment epoch does not match the sweep's experiment hash"
        }
        for (artifact, key) in [
            ("judgments.jsonl", "judgmentsSha256"),
            ("recommendations.json", "recommendationsSha256"),
        ] {
            guard case .string(let stamped)? = marker[key], !stamped.isEmpty else {
                return "no \(key) stamp"
            }
            guard let data = try? Data(contentsOf: directory.appending(component: artifact))
            else { return "\(artifact) is missing" }
            let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            if digest != stamped { return "\(artifact) does not hash to its stamp" }
        }
        return nil
    }

    private static func jsonObject(_ url: URL) -> [String: JSONValue]? {
        guard let data = try? Data(contentsOf: url),
            case .object(let object)? = try? JSONDecoder().decode(JSONValue.self, from: data)
        else { return nil }
        return object
    }

    /// A stored value as the engine's sentences print it.
    private static func plain(_ value: JSONValue?) -> String {
        switch value {
        case .string(let text)?: return text
        case .number(let number)?: return canonicalNumber(number)
        case .bool(let flag)?: return flag ? "True" : "False"
        case .null?, nil: return "None"
        default: return "a value that is not a name"
        }
    }

    private static func quoted(_ value: JSONValue?) -> String {
        if case .string(let text)? = value { return "'\(text)'" }
        if case .number(let number)? = value, number == number.rounded(), abs(number) < 1e15 {
            return "\(Int(number))"
        }
        return plain(value)
    }

    // MARK: resolving a sweep's entry

    static func unusableReason(sweepRun: String, concept: String, reason: String) -> String {
        "promote: the judgment that completed sweep run '\(sweepRun)' cannot be used for "
            + "'\(concept)': \(reason)"
    }

    /// The command that completes a deferred sweep. The Python engine's
    /// command line takes it; this one has no such verb.
    static func completeSweepCommand(_ experiment: String, sweepRun: String) -> String {
        ["steerlab-server", "experiment", "complete-sweep-judgment", experiment,
         "--awaiting-run", sweepRun]
            .map(WorkspaceHousekeepingCLI.shellQuoted).joined(separator: " ")
            + " --judgments <judgments-file>"
    }

    static func awaitingReason(_ experiment: String, _ concept: String, sweepRun: String) -> String {
        "sweep run '\(sweepRun)' is awaiting judgment for '\(concept)': its blinded packets "
            + "were emitted, and no completed judgment of them is in this workspace's runs/ "
            + "folder, so there is no recommendation to promote yet. Judge the packets, then "
            + "complete the sweep: " + completeSweepCommand(experiment, sweepRun: sweepRun)
    }

    /// A sweep run's entry for the concept, or, for a deferred sweep, the
    /// entry of the judgment run that completed it. A sweep still awaiting
    /// judgment, one whose completion does not verify, and one whose
    /// completions disagree are refused; by hand (an explicit cell) none of
    /// these stops a person, and the entry says what was there instead. Server twin: `promote._settled_entry`.
    static func settledEntry(
        experiment: String, concept: String, sweepRun: String,
        entry: SweepRunCatalog.Recommendation, byHand: Bool, pinned: Bool
    ) throws -> (entry: SweepRunCatalog.Recommendation, judged: JudgedEntry?) {
        guard isAwaitingJudgment(entry), case .failure(let own) = entry else { return (entry, nil) }
        switch completedJudgment(experiment: experiment, concept: concept, sweepRun: sweepRun) {
        case .completed(let judged):
            return (judged.recommendation, judged)
        case .unusable(let reason):
            guard byHand else {
                throw ExperimentError.refusing(
                    .promotionEvidence,
                    unusableReason(sweepRun: sweepRun, concept: concept, reason: reason),
                    repair: "put the judgment run's folder back as it was written (copy it "
                        + "again from where the sweep was judged) and promote again; or "
                        + "sweep again, then promote from the new run")
            }
            return (
                .failure("\(own) (a judgment run completed it and cannot be used: \(reason))"), nil
            )
        case .conflicting(let conflict):
            guard byHand else {
                throw ExperimentError.refusing(
                    .promotionEvidence,
                    "promote: \(conflict.sentence()), so none of them is used automatically "
                        + "for '\(concept)'",
                    repair: HeldSweepConditions.conflictChoices(
                        experiment, concept, conflict, pinned: pinned))
            }
            return (.failure("conflicting judgments: \(conflict.sentence())"), nil)
        case .none:
            guard byHand else {
                let again = ["experiment", "promote", experiment, concept]
                    + (pinned ? ["--sweep-run", sweepRun] : [])
                let program = pinned ? "steerlab-server" : ExperimentCLIHelp.program
                throw ExperimentError.refusing(
                    .promotionEvidence,
                    awaitingReason(experiment, concept, sweepRun: sweepRun),
                    repair: "judge the packets, then complete the sweep on the Python engine, "
                        + "in this workspace: "
                        + completeSweepCommand(experiment, sweepRun: sweepRun)
                        + " (if it was completed in another workspace, copy that judgment "
                        + "run's folder into runs/ instead); then promote again: "
                        + ([program] + again).map(WorkspaceHousekeepingCLI.shellQuoted)
                        .joined(separator: " "))
            }
            return (entry, nil)
        }
    }

    /// The judgment run the draft's own condition names, read raw (the typed
    /// selection does not keep it).
    static func claimedJudgmentRun(
        experiment: String, concept: String, sweepRun: String
    ) -> String? {
        guard case .array(let conditions)? =
            jsonObject(ExperimentStore.manifestURL(experiment))?["conditions"]
        else { return nil }
        for case .object(let condition) in conditions
        where condition["name"] == .string("\(concept)-recommended") {
            guard case .object(let selection)? = condition["selection"],
                selection["sweepRun"] == .string(sweepRun),
                case .string(let run)? = selection["judgmentRun"], !run.isEmpty
            else { continue }
            return run
        }
        return nil
    }

    // MARK: a newer sweep that is not used

    /// What promotion says when the run it uses is not the concept's most
    /// recent sweep: both runs, and why the newer one is not used. A note,
    /// never a refusal. Server twin: `promote.newer_sweep_note`.
    static func newerSweepNote(
        experiment: String, concept: String, usedRun: String?
    ) -> String? {
        guard let usedRun else { return nil }
        var newest: (run: String, entry: SweepRunCatalog.Recommendation)?
        for directory in SweepRunCatalog.sweepRunDirectories(experiment: experiment).reversed() {
            guard let run = try? SweepRunCatalog.load(directory: directory),
                let entry = run.recommendations[concept]
            else { continue }
            newest = (run.runName, entry)
            break
        }
        guard let newest, newest.run > usedRun else { return nil }
        var entry = newest.entry
        var judged: JudgedEntry?
        var why: String?
        if isAwaitingJudgment(entry) {
            switch completedJudgment(
                experiment: experiment, concept: concept, sweepRun: newest.run)
            {
            case .none: why = "it is awaiting judgment"
            case .unusable: why = "the judgment that completed it could not be verified"
            case .conflicting: why = "its accepted judgments disagree"
            case .completed(let found):
                judged = found
                entry = found.recommendation
            }
        }
        let reason: String
        if let why {
            reason = why
        } else {
            switch entry {
            case .failure(let message):
                reason = "it found no eligible winner (\(message))"
            case .selected(let selection):
                if selection.sweepRun != newest.run {
                    reason = "its recommendation does not name its own run"
                } else if answerRulesDecision(
                    sweepRun: newest.run, concept: concept, judged: judged?.raw
                ).scoredBefore {
                    reason = "its winner is held back, because its grid was scored, in whole "
                        + "or in part, before the answer rules"
                } else {
                    reason = "the study's condition '\(concept)-recommended' still names the "
                        + "earlier run"
                }
            }
        }
        return "this promotion of '\(concept)' uses sweep run '\(usedRun)', which is not the "
            + "most recent sweep of '\(concept)'. The newer sweep run '\(newest.run)' was not "
            + "used: \(reason)"
    }
}
