import Foundation
import SteeringKit

/// Is a concept's recipe still the one a sweep measured?
///
/// A sweep scores one direction, built by one recipe. Attaching the concept
/// again with another method, stimulus set, reading position, or pinned
/// artifact builds another direction, and the sweep's scores say nothing
/// about it. One comparison (`compare`) answers for every consumer:
/// promotion by the criterion refuses, promotion by hand goes ahead without
/// the old scores and the certificate says so (`recipeChangedSinceSweep`),
/// and freeze's `selectionEvidence` gate refuses a draft condition that rests
/// on such a sweep, as `verify` says it will.
///
/// The sweep-time recipe is read from the sweep run's own `experiment.json`,
/// which every sweep of either engine has written. Only the fields of the
/// concept's recipe (`RecipeIdentity`) and, for a concept pinned to an
/// artifact, the two hashes of the pin are compared. Where the record is
/// missing or does not say, the answer is `.cannotTell`, which is said and
/// never refused.
///
/// A model revision may be a branch, which is a name for weights that change.
/// Two equal names settle nothing, so the commits the two vectors were built
/// on do (`resolvedRevision` in a vector's sidecar): the one the sweep kept,
/// and the one the study's recipe builds now, which is the newest copy of it,
/// or the copy the promotion names.
///
/// One load can also read the model from one commit and the tokenizer from
/// another, when a branch moves between the two. The sweep's vector records
/// both, and that is read whatever the study's revision is: such a sweep did
/// not run on the model of any one revision, so no study's recipe is the one
/// it measured.
///
/// Server twin: `recipe_since_sweep`; shared cases:
/// `Tests/Fixtures/cross-engine/recipe-since-sweep.json`.
enum RecipeSinceSweep {
    enum Comparison: Equatable, Sendable {
        case same
        /// The changed fields, with both values.
        case different([String])
        case cannotTell(String)
    }

    /// How `compare` begins the difference of a sweep whose model and
    /// tokenizer were two commits. It is a statement about the sweep, not a
    /// field that changed, so the sentences built from it differ. Server twin:
    /// `recipe_since_sweep.SPLIT`.
    private static let split = "the sweep read the model at commit "

    /// Server twin: `recipe_since_sweep.REASON_PLACEHOLDER`.
    static let reasonPlaceholder = "<why this strength, given the recipe changed>"

    private static func object(_ url: URL) -> [String: JSONValue]? {
        guard let data = try? Data(contentsOf: url),
            case .object(let found)? = try? JSONDecoder().decode(JSONValue.self, from: data)
        else { return nil }
        return found
    }

    private static func string(_ value: JSONValue?) -> String? {
        if case .string(let text)? = value { return text }
        return nil
    }

    /// `named` is the copy of the vector to promote, where the promotion names
    /// one. Of a concept whose recipe builds its direction, another copy than
    /// the sweep's own must hold the same numbers.
    static func compare(
        manifest: ExperimentManifest, concept: String, sweepRun: String?,
        named: String? = nil
    ) -> Comparison {
        guard let sweepRun, AgentPromotion.isPlainRunName(sweepRun) else {
            return .cannotTell("the recommendation names no sweep run")
        }
        let directory = ExperimentStore.runsDirectory.appending(component: sweepRun)
        guard object(directory.appending(component: "experiment.json")) != nil else {
            return .cannotTell(
                "sweep run '\(sweepRun)' has no readable experiment.json in this "
                    + "workspace's runs/ folder")
        }
        guard let now = manifest.concepts.first(where: { $0.name == concept }) else {
            return .cannotTell("concept '\(concept)' is not attached to the study")
        }
        let unreadable = Comparison.cannotTell(
            "the recipe of '\(concept)' cannot be read from the study and the "
                + "experiment.json of sweep run '\(sweepRun)'")
        guard let sweptManifest = RunEpoch.snapshot(directory) else { return unreadable }
        guard let then = sweptManifest.concepts.first(where: { $0.name == concept }) else {
            return .cannotTell(
                "the experiment.json of sweep run '\(sweepRun)' does not describe "
                    + "concept '\(concept)'")
        }
        guard let required = try? RecipeIdentity.required(manifest: manifest, ref: now),
            var swept = try? RecipeIdentity.required(manifest: sweptManifest, ref: then)
        else { return unreadable }

        // A revision is a name for the weights, not the weights: a study may
        // pin the commit its `main` was after the sweep, or pin one it never
        // named. The vector the sweep kept says which revision it was built on.
        var unsettled: String?
        let (nowRevision, thenRevision) = (required.revision, swept.revision)
        let byName = isAName(nowRevision, then: thenRevision)
        let current = byName || named != nil
            ? currentVector(manifest, now, named: named) : nil
        let kept = object(directory.appending(component: "\(concept).json"))
        let today = builtOn(
            current.flatMap {
                object($0.directory.appending(component: "\($0.name).json"))
            })
        let settled = settleRevision(
            now: nowRevision, then: thenRevision, kept: kept, today: today)
        if settled == .cannotTell {
            if let nowRevision, nowRevision == thenRevision {
                unsettled =
                    "the study and sweep run '\(sweepRun)' both name model revision "
                    + "'\(RecipeIdentity.display(nowRevision))', and a branch name, a tag, or a "
                    + "shortened commit cannot show which commit either vector was built on"
                    + (kept == nil ? "; the run holds no vector of '\(concept)' to check" : "")
            } else if let nowRevision, let thenRevision {
                unsettled =
                    "the study names model revision '\(RecipeIdentity.display(nowRevision))' and "
                    + "sweep run '\(sweepRun)' names '\(RecipeIdentity.display(thenRevision))', and "
                    + "no vector of '\(concept)' in the run shows whether they are the same commit"
            } else if let only = nowRevision ?? thenRevision, !isCommit(only) {
                unsettled =
                    "only one of the study and sweep run '\(sweepRun)' names a model revision, "
                    + "'\(RecipeIdentity.display(only))', and a branch name or a tag cannot show "
                    + "which commit it was"
            } else {
                unsettled =
                    "the model revision is pinned in only one of the study and sweep run "
                    + "'\(sweepRun)', and the run holds no vector of '\(concept)' that "
                    + "records revision \((nowRevision ?? thenRevision ?? "").prefix(12))…"
            }
        }
        swept.revision = nowRevision
        var revisions: String?
        if case .different(let measured) = settled {
            swept.revision = measured
            var (a, b) = toldApart((byName ? today?.model : nowRevision) ?? "", measured)
            if byName {
                (a, b) = (at(nowRevision, a), at(thenRevision, b))
            }
            revisions = "revision (now: \(a), in the sweep: \(b))"
        }

        var differences = RecipeIdentity.diffFields(manifest: required, artifact: swept)
            .map { difference in
                difference.hasPrefix("revision (") ? revisions ?? reworded(difference)
                    : reworded(difference)
            }
        if let split = splitDifference(kept) { differences.insert(split, at: 0) }
        var unhashed = false
        if now.options.method == .pinnedArtifact, then.options.method == .pinnedArtifact {
            for (key, a, b) in [
                ("sha256SidecarHash", now.vectorArtifact?.sha256SidecarHash,
                 then.vectorArtifact?.sha256SidecarHash),
                ("sha256TensorHash", now.vectorArtifact?.sha256TensorHash,
                 then.vectorArtifact?.sha256TensorHash),
            ] {
                guard let a, let b, !a.isEmpty, !b.isEmpty else {
                    unhashed = true
                    continue
                }
                if a != b {
                    differences.append(
                        "vectorArtifact.\(key) (now: \(RecipeIdentity.display(a)), "
                            + "in the sweep: \(RecipeIdentity.display(b)))")
                }
            }
        }
        if named != nil, let current, now.options.method != .pinnedArtifact,
            current.directory.standardizedFileURL.path != directory.standardizedFileURL.path,
            let scored = keptVector(directory, concept)
        {
            differences += tensorDifferences(
                scored, keptVector(current.directory, current.name))
        }
        if !differences.isEmpty { return .different(differences) }
        if unhashed {
            return .cannotTell(
                "the study or sweep run '\(sweepRun)' does not record which artifact "
                    + "'\(concept)' was pinned to")
        }
        if let unsettled { return .cannotTell(unsettled) }
        return .same
    }

    /// Whether `value` is spelled as a commit: `shortest` to 40 lowercase
    /// hexadecimal characters. A branch or a tag is not.
    private static func isCommit(_ value: String, shortest: Int = 7) -> Bool {
        let bytes = value.utf8
        return (shortest...40).contains(bytes.count)
            && bytes.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
    }

    private enum Revision: Equatable {
        case same
        /// The revision the sweep ran on.
        case different(String)
        case cannotTell
    }

    /// The commits a vector's sidecar records its model and its tokenizer were
    /// read from. Server twin: `recipe_since_sweep._built_on`.
    private struct Built: Equatable {
        let model: String
        let tokenizer: String
    }

    /// Nil where the sidecar does not record the model's commit. A revision
    /// that is itself a whole commit is one.
    private static func builtOn(_ card: [String: JSONValue]?) -> Built? {
        if let model = string(card?["resolvedRevision"]), isCommit(model, shortest: 40) {
            let tokenizer = string(card?["resolvedTokenizerRevision"])
            return Built(
                model: model,
                tokenizer: tokenizer.flatMap { isCommit($0, shortest: 40) ? $0 : nil } ?? model)
        }
        guard let named = string(card?["revision"]), isCommit(named, shortest: 40) else {
            return nil
        }
        return Built(model: named, tokenizer: named)
    }

    /// The difference of a sweep whose kept vector, of sidecar `card`, records
    /// its model and its tokenizer at two commits; else nil.
    private static func splitDifference(_ card: [String: JSONValue]?) -> String? {
        guard let built = builtOn(card), built.model != built.tokenizer else { return nil }
        let (model, tokenizer) = toldApart(built.model, built.tokenizer)
        return "\(split)\(model) and the tokenizer at commit \(tokenizer), which is not one "
            + "snapshot"
    }

    private static func isSplit(_ differences: [String]) -> Bool {
        differences.first?.hasPrefix(split) == true
    }

    /// Whether only the vectors can say what the study's revision `now` is: a
    /// branch or a tag, or any name but a whole commit that the sweep used too.
    private static func isAName(_ now: String?, then: String?) -> Bool {
        guard let now, !isCommit(now, shortest: 40) else { return false }
        return now == then || !isCommit(now)
    }

    /// Whether the model revision `now` is the one the sweep ran on, where the
    /// study at the sweep said `then`, `kept` is the sidecar of the vector the
    /// sweep kept, and `today` what the vector the study's recipe builds now
    /// was built on. Equal whole commits are the same. A name (`isAName`) is
    /// settled by the commits the two vectors record, and by nothing else. A
    /// commit is settled by the vector the sweep kept: the same when it was
    /// built on `now` (a commit may be shortened), different when it was built
    /// on another commit. A vector that records no commit, or no vector,
    /// settles nothing, unless both spellings are whole commits. The model's
    /// commit is what is compared: a sweep whose tokenizer was another is
    /// `splitDifference`'s. Server twin: `recipe_since_sweep._settle_revision`.
    private static func settleRevision(
        now: String?, then: String?, kept: [String: JSONValue]?, today: Built?
    ) -> Revision {
        if now == then, now == nil || isCommit(now ?? "", shortest: 40) { return .same }
        let built = builtOn(kept)
        if isAName(now, then: then) {
            guard let built, let today else { return .cannotTell }
            if built.model != today.model { return .different(built.model) }
            return built == today ? .same : .cannotTell
        }
        if let recorded = built?.model ?? string(kept?["revision"]), !recorded.isEmpty {
            // No longer pinned: the sweep ran on the commit it pinned.
            guard let now else {
                return recorded == then && isCommit(recorded) ? .same : .cannotTell
            }
            if isCommit(recorded), recorded.hasPrefix(now) || now.hasPrefix(recorded) {
                return .same
            }
            if isCommit(recorded, shortest: 40) { return .different(recorded) }
        }
        if let now, let then, isCommit(now, shortest: 40), isCommit(then, shortest: 40) {
            return .different(then)
        }
        return .cannotTell
    }

    /// The vector the study's recipe builds now: the copy the promotion names,
    /// or the newest one. Nil where there is none, whatever the reason, which
    /// promotion itself reports.
    private static func currentVector(
        _ manifest: ExperimentManifest, _ ref: ExperimentManifest.ConceptRef, named: String?
    ) -> VectorArtifact? {
        try? AgentPromotion.matchingVectorArtifact(
            manifest: manifest, ref: ref, experimentName: manifest.name,
            pinnedArtifactID: named).artifact
    }

    typealias Loaded = (vectors: ConceptVectors, sidecar: SteeringVectorSidecar)

    /// The vector of `concept` kept in `directory`, or nil where it holds none
    /// that can be read.
    static func keptVector(_ directory: URL, _ concept: String) -> Loaded? {
        let tensors = directory.appending(component: "\(concept).safetensors")
        guard FileManager.default.fileExists(atPath: tensors.path) else { return nil }
        return try? SteeringVectorStore.load(from: directory, name: concept)
    }

    /// How the vector `other` (nil where it cannot be read) differs from the
    /// one the sweep kept, by content: the directions, and the residual norms
    /// that turn a strength into a dose. No label is read.
    private static func tensorDifferences(_ kept: Loaded, _ other: Loaded?) -> [String] {
        func digest(_ rows: [[Float]]) -> String {
            var bytes = Data()
            for value in rows.joined() {
                withUnsafeBytes(of: value.bitPattern.littleEndian) { bytes.append(contentsOf: $0) }
            }
            return ExperimentStore.sha256Hex(bytes)
        }
        let parts: [(String, (Loaded) -> [[Float]])] = [
            ("vector tensors", { $0.vectors.perLayer }),
            ("residual norms", { [$0.sidecar.residualNormPerLayer ?? []] }),
        ]
        return parts.compactMap { label, rows in
            let (a, b) = (other.map { digest(rows($0)) }, digest(rows(kept)))
            guard a != b else { return nil }
            return "\(label) (now: \(a.map(RecipeIdentity.display) ?? "not readable"), "
                + "in the sweep: \(RecipeIdentity.display(b)))"
        }
    }

    /// A promotion whose recipe is not known to be another than the sweep's
    /// (`since`: `.same` or `.cannotTell`) and that would carry `artifact`:
    /// the comparison once its numbers are held to those of the vector the
    /// sweep kept, and a note where one of the two cannot be read.
    /// Server twin: `recipe_since_sweep.held_to_the_scored`.
    static func heldToTheScored(
        _ since: Comparison, _ concept: String, sweepRun: String, artifact: VectorArtifact
    ) -> (Comparison, String?) {
        let directory = ExperimentStore.runsDirectory.appending(component: sweepRun)
        let shown = ArtifactIdentity.workspaceRelative(artifact.id)
        guard let scored = keptVector(directory, concept) else {
            return (
                since,
                "sweep run '\(sweepRun)' holds no vector of '\(concept)' that can be read, so "
                    + "the vector it scored could not be checked against the one this agent "
                    + "carries, '\(shown)'"
            )
        }
        if artifact.directory.standardizedFileURL.path == directory.standardizedFileURL.path {
            return (since, nil)
        }
        guard let carried = keptVector(artifact.directory, artifact.name) else {
            return (
                since,
                "the vector this agent carries, '\(shown)', cannot be read, so it could not be "
                    + "checked against the one sweep run '\(sweepRun)' scored"
            )
        }
        let differences = tensorDifferences(scored, carried)
        return (differences.isEmpty ? since : .different(differences), nil)
    }

    /// The commit to pin the study to, where that alone makes its recipe the
    /// sweep's again and so keeps the sweep's scores: the model revision is
    /// all that differs, and the vector the sweep kept records one whole
    /// commit. Nil otherwise, and for a study that is not a draft, whose pin
    /// cannot move. Server twin: `recipe_since_sweep.settling_commit`.
    static func settlingCommit(
        _ manifest: ExperimentManifest, _ concept: String, sweepRun: String?,
        _ comparison: Comparison
    ) -> String? {
        guard case .different(let differences) = comparison, manifest.status == .draft,
            differences.count == 1, differences[0].hasPrefix("revision ("), let sweepRun,
            let built = builtOn(
                object(
                    ExperimentStore.runsDirectory.appending(
                        components: sweepRun, "\(concept).json"))),
            built.model == built.tokenizer
        else { return nil }
        var pinned = manifest
        pinned.modelRevision = built.model
        return compare(manifest: pinned, concept: concept, sweepRun: sweepRun) == .same
            ? built.model : nil
    }

    /// A revision as it was named, and the commit it stood for.
    private static func at(_ name: String?, _ commit: String) -> String {
        guard let name, !isCommit(name, shortest: 40) else { return commit }
        return "\(RecipeIdentity.display(name)) at \(commit)"
    }

    /// Two different revisions, shortened as every hash is, and further only
    /// as far as they still read differently.
    private static func toldApart(_ a: String, _ b: String) -> (String, String) {
        let shown = (RecipeIdentity.display(a), RecipeIdentity.display(b))
        if shown.0 != shown.1 { return shown }
        let keep = a.commonPrefix(with: b, options: .literal).count + 4
        func cut(_ value: String) -> String {
            value.count <= keep ? value : String(value.prefix(keep)) + "…"
        }
        return (cut(a), cut(b))
    }

    /// `diffFields`' wording, with the two sides this type compares.
    private static func reworded(_ difference: String) -> String {
        var text = difference
        for (old, new) in [("(manifest: ", "(now: "), (", artifact: ", ", in the sweep: ")] {
            if let found = text.range(of: old) { text.replaceSubrange(found, with: new) }
        }
        return text
    }

    // MARK: - What is said (server twin: the same sentences, with this
    // command line's verbs)

    /// The certificate's sentence, and the core of every refusal.
    static func changedSentence(
        _ concept: String, _ sweepRun: String, _ differences: [String]
    ) -> String {
        if isSplit(differences) {
            let others = differences.dropFirst()
            return "the scores of sweep run '\(sweepRun)' for '\(concept)' were not earned on "
                + "one revision of the model: \(differences[0])"
                + (others.isEmpty
                    ? ""
                    : "; and the recipe of '\(concept)' changed after it: "
                        + others.joined(separator: ", "))
        }
        return "the recipe of '\(concept)' changed after sweep run '\(sweepRun)', whose scores "
            + "were earned by a different vector: " + differences.joined(separator: ", ")
    }

    static func cannotTellNote(_ concept: String, _ reason: String) -> String {
        "whether the recipe of '\(concept)' is still the one the sweep measured is not "
            + "known: \(reason)"
    }

    static func promotionRefusal(
        _ concept: String, _ sweepRun: String, _ differences: [String]
    ) -> String {
        if isSplit(differences) {
            return "promote: \(changedSentence(concept, sweepRun, differences)). A run reads "
                + "both from the commit its study pins, so an agent promoted by the criterion "
                + "would carry scores that were not earned on the model it runs on"
        }
        return "promote: \(changedSentence(concept, sweepRun, differences)). An agent promoted by "
            + "the criterion would carry that sweep's scores with a vector the sweep never "
            + "measured"
    }

    /// Sweeping the study again: on this Mac, or, for a study with a concept
    /// pinned to an artifact, on the server engine, which alone runs one.
    static func sweepAgain(_ manifest: ExperimentManifest) -> String {
        ExperimentTasks.localPinnedArtifactRefusal(manifest) == nil
            ? HeldSweepConditions.sweepAgain(manifest.name)
            : "on the server engine: steerlab-server experiment sweep \(manifest.name)"
    }

    /// Sweeping again, for a sweep whose model and tokenizer were two commits:
    /// at the whole commit the study pins, and for a draft that pins none, once
    /// it is pinned to the one the sweep read the model at. Nil for a sweep on
    /// one snapshot, which `sweepAgain` serves. Server twin:
    /// `recipe_since_sweep.consistent_sweep`.
    static func consistentSweep(
        _ manifest: ExperimentManifest, _ concept: String, sweepRun: String?,
        _ comparison: Comparison
    ) -> String? {
        guard case .different(let differences) = comparison, isSplit(differences) else {
            return nil
        }
        var first = ""
        if manifest.status == .draft, !isCommit(manifest.modelRevision ?? "", shortest: 40),
            let sweepRun,
            let built = builtOn(
                object(
                    ExperimentStore.runsDirectory.appending(
                        components: sweepRun, "\(concept).json")))
        {
            first = "pin the study to one commit (steerlab-cli experiment pin-revision "
                + "\(manifest.name) \(built.model)), then "
        }
        return first + "sweep again, so the model and the tokenizer are read from the one "
            + "commit the study pins: \(sweepAgain(manifest))"
    }

    /// Whether a promotion by hand of `concept` would find no vector of
    /// today's recipe: asked of the matcher that promotion itself uses.
    static func needsExtraction(
        _ manifest: ExperimentManifest, _ concept: String, sweepRun: String?
    ) -> Bool {
        guard let ref = manifest.concepts.first(where: { $0.name == concept }) else { return true }
        return (try? AgentPromotion.matchingVectorArtifact(
            manifest: manifest, ref: ref, experimentName: manifest.name, sweepRun: sweepRun)) == nil
    }

    private static func extractFirst(_ manifest: ExperimentManifest) -> String {
        let command = ExperimentTasks.localPinnedArtifactRefusal(manifest) == nil
            ? "steerlab-cli experiment extract \(manifest.name)"
            : "on the server engine: steerlab-server experiment extract \(manifest.name)"
        return "extract the new vector, which is not in this workspace yet (\(command)), then "
    }

    /// The ways forward where the promotion names a copy the sweep did not
    /// measure. `unnamed` is the same comparison with no copy named: unless
    /// that differs too, promoting without the name takes the sweep's own.
    /// The server's twin also prints the promotion by hand of the named copy;
    /// this command line has no flag that names one.
    /// `commit` and `again` are `settlingCommit` and `consistentSweep` of
    /// `unnamed`.
    static func namedCopyRepair(
        _ manifest: ExperimentManifest, _ concept: String, unnamed: Comparison,
        commit: String? = nil, again: String? = nil
    ) -> String {
        let again = again
            ?? "sweep again, so the scores are the new vector's: \(sweepAgain(manifest))"
        let program = "steerlab-cli experiment promote \(manifest.name) \(concept)"
        if case .different = unnamed {
            guard let commit else { return again }
            return choose([
                pinFirst(manifest.name, commit)
                    + ", then promote without naming a copy: \(program)", again,
            ])
        }
        return "promote without naming a copy, and the agent takes the vector the sweep "
            + "scored: \(program); or \(again)"
    }

    private static func pinFirst(_ name: String, _ commit: String) -> String {
        "pin the study to the commit the sweep ran on, which keeps the sweep's scores: "
            + "steerlab-cli experiment pin-revision \(name) \(commit)"
    }

    private static func choose(_ ways: [String]) -> String {
        let lettered = zip(["a", "b", "c"], ways).map { "(\($0)) \($1)" }
        return "choose one: " + lettered.dropLast().joined(separator: "; ") + "; or "
            + (lettered.last ?? "")
    }

    /// The ways forward, `extractFirst` as `needsExtraction` answers,
    /// `commit` as `settlingCommit` does, and `again` as `consistentSweep`.
    static func promotionRepair(
        _ manifest: ExperimentManifest, _ concept: String, layer: Int, alpha: Double,
        extractFirst: Bool = false, commit: String? = nil, again: String? = nil
    ) -> String {
        // A promotion that names the run is refused once the pin has moved,
        // since the run was made before it.
        let program = "steerlab-cli experiment promote \(manifest.name) \(concept)"
        return choose(
            (commit.map {
                [pinFirst(manifest.name, $0)
                    + ", then promote without naming the sweep run: \(program)"]
            } ?? []) + [
                again ?? "sweep again, so the scores are the new vector's: "
                    + sweepAgain(manifest),
                (extractFirst ? Self.extractFirst(manifest) : "")
                    + "promote the cell by hand, with your reason, and the agent carries "
                    + "none of the old scores: \(program) "
                    + "--cell \(HeldSweepConditions.commandCell(layer, alpha)) --reason "
                    + "\"\(reasonPlaceholder)\"",
            ])
    }

    struct Finding: Equatable, Sendable {
        let condition: String
        let concept: String
        let layer: Int?
        let alpha: Double?
        let sweepRun: String
        let comparison: Comparison
        /// `settlingCommit`.
        var commit: String?
        /// `consistentSweep`.
        var again: String?
        /// `SelectionInputs.compare`, where `commit` keeps the sweep's
        /// scores: they may have been earned on other files too.
        var files: SelectionInputs.Comparison = .same
    }

    /// Every condition of the DRAFT `manifest` that the study runs, carries a
    /// sweep's `selection`, and is not known to rest on today's recipe, in
    /// manifest order. Empty for a study that is not a draft.
    static func draftFindings(for manifest: ExperimentManifest) -> [Finding] {
        guard manifest.status == .draft else { return [] }
        let executed = Set(ExperimentTasks.effectiveConditionNames(for: manifest))
        return manifest.conditions.compactMap { condition in
            guard executed.contains(condition.name), let selection = condition.selection,
                !selection.sweepRun.isEmpty
            else { return nil }
            var concept = condition.slots.first?.concept ?? ""
            if concept.isEmpty {
                concept =
                    condition.name.hasSuffix("-recommended")
                    ? String(condition.name.dropLast("-recommended".count)) : condition.name
            }
            // One that is not attached is verify's own violation.
            guard manifest.concepts.contains(where: { $0.name == concept }) else { return nil }
            let found = compare(manifest: manifest, concept: concept, sweepRun: selection.sweepRun)
            guard found != .same else { return nil }
            let commit = settlingCommit(
                manifest, concept, sweepRun: selection.sweepRun, found)
            return Finding(
                condition: condition.name, concept: concept,
                layer: selection.winningCell.layer, alpha: selection.winningCell.alpha,
                sweepRun: selection.sweepRun, comparison: found,
                commit: commit,
                again: consistentSweep(
                    manifest, concept, sweepRun: selection.sweepRun, found),
                files: commit == nil
                    ? .same
                    : SelectionInputs.compare(
                        manifest: manifest, concept: concept, selection: selection))
        }
    }

    static func draftSentence(_ finding: Finding, _ differences: [String]) -> String {
        "condition '\(finding.condition)' is a sweep's recommendation for "
            + "'\(finding.concept)' (\(HeldSweepConditions.cellText(finding.layer, finding.alpha))), "
            + "and " + (isSplit(differences) ? "" : "it was earned by a different recipe: ")
            + changedSentence(finding.concept, finding.sweepRun, differences)
    }

    /// The ways forward for one condition.
    static func draftChoices(_ manifest: ExperimentManifest, _ finding: Finding) -> String {
        let cell = HeldSweepConditions.Finding(
            condition: finding.condition, concept: finding.concept, layer: finding.layer,
            alpha: finding.alpha, sweepRun: finding.sweepRun, outcome: .held)
        return "for condition '\(finding.condition)', "
            + choose(
                (finding.commit.map {
                    [pinFirst(manifest.name, $0)
                        + SelectionInputs.alsoChanged(manifest.name, finding.files)]
                } ?? []) + [
                    finding.again ?? "sweep again, so the recommendation is the new vector's: "
                        + sweepAgain(manifest),
                    "declare the strength as your own condition under the same name, which "
                        + "replaces the sweep's condition and its selection: "
                        + HeldSweepConditions.declareOwn(manifest.name, cell),
                ])
    }

    /// The ways forward for a condition the answer rules hold back whose
    /// recipe also changed: the held one's, which answer both. Promoting by
    /// hand needs the new vector, so where there is none yet, extracting
    /// comes first.
    private static func heldAndChangedChoices(
        _ manifest: ExperimentManifest, _ kept: HeldSweepConditions.Finding, _ finding: Finding
    ) -> String {
        let ways = HeldSweepConditions.choices(manifest.name, kept)
        guard needsExtraction(manifest, finding.concept, sweepRun: finding.sweepRun) else {
            return ways
        }
        // The command up to its cell: a conflict's choices name several cells.
        let command = HeldSweepConditions.promoteByHand(manifest.name, kept)
        let byHand = String(command[..<(command.range(of: "--cell ")?.lowerBound ?? command.endIndex)])
        return ways.replacingOccurrences(of: byHand, with: extractFirst(manifest) + byHand)
    }

    /// Freeze's `selectionEvidence` outcome: the conditions the answer rules
    /// hold back, and those whose recipe changed since their sweep. A
    /// condition that is both gets one list of choices. So does one whose
    /// sweep was scored on other files than the study's (`SelectionInputs`).
    /// Server twin: `recipe_since_sweep.freeze_selection`.
    static func freezeOutcome(
        _ manifest: ExperimentManifest, name: String
    ) -> ExperimentStore.FreezeGateOutcome? {
        let manifest = SelectionInputs.asSaved(manifest, name: name)
        let held = HeldSweepConditions.draftFindings(for: manifest).filter(\.outcome.refused)
        let changed = draftFindings(for: manifest).compactMap { finding -> (Finding, [String])? in
            guard case .different(let differences) = finding.comparison else { return nil }
            return (finding, differences)
        }
        let files = SelectionInputs.draftFindings(for: manifest)
            .filter { !$0.comparison.changes.isEmpty }
        guard !changed.isEmpty || !files.isEmpty else {
            return HeldSweepConditions.freezeOutcome(manifest, name: name)
        }
        let said = held.map(HeldSweepConditions.heldSentence)
            + changed.map { draftSentence($0.0, $0.1) }
            + files.map(SelectionInputs.draftSentence)
        let listed = Set(held.map(\.condition) + changed.map(\.0.condition))
        let ways = held.map { kept in
            changed.first { $0.0.condition == kept.condition }
                .map { heldAndChangedChoices(manifest, kept, $0.0) }
                ?? HeldSweepConditions.choices(name, kept)
        } + changed.filter { found in !held.contains { $0.condition == found.0.condition } }
            .map { draftChoices(manifest, $0.0) }
            + files.filter { !listed.contains($0.condition) }
            .map { SelectionInputs.draftChoices(manifest, $0) }
        return ExperimentStore.FreezeGateOutcome(
            gate: .selectionEvidence,
            refusal: "cannot freeze '\(name)': " + said.joined(separator: "; "),
            forced: said.joined(separator: "; "),
            repairAction: ways.joined(separator: "; and ")
                + ". Then steerlab-cli experiment freeze \(name). Freezing with --force "
                + "instead records in the frozen study, permanently, that this check was "
                + "skipped")
    }

    /// What `verify` and freeze say where the check could not be made, and
    /// what would settle it: the sweep's results where they are not here, and
    /// another sweep where they are and do not say. Server twin:
    /// `recipe_since_sweep.unchecked_advisory`.
    static func uncheckedAdvisory(
        _ manifest: ExperimentManifest, _ finding: Finding, _ reason: String
    ) -> String {
        let directory = ExperimentStore.runsDirectory.appending(component: finding.sweepRun)
        let settle: String
        if let card = object(directory.appending(component: "\(finding.concept).json")),
            object(directory.appending(component: "experiment.json")) != nil
        {
            settle =
                (builtOn(card) == nil
                    ? "The sweep's vector was written before loaded commits were recorded. " : "")
                + "To settle it, sweep again: \(sweepAgain(manifest))"
        } else {
            settle = "To check, bring the sweep's results into runs/ and verify again"
        }
        return "condition '\(finding.condition)' is a sweep's recommendation, and "
            + cannotTellNote(finding.concept, reason)
            + ". Freeze does not refuse it for this. \(settle)"
    }

    /// `(advisory, note)` for each condition of a draft that rests on a sweep
    /// the answer rules hold back or could not check
    /// (`HeldSweepConditions.verifyAdvisories`), or whose recipe changed since
    /// or is not known not to have, as `verify` says them. A condition that is
    /// both held and changed is one note, with one list of choices; and where
    /// the answer rules' check already says that the sweep's folder is not
    /// here, that is said once. The files the sweep was scored on join those
    /// notes (`SelectionInputs.joined`). Server twin:
    /// `recipe_since_sweep.verify_advisories`.
    static func verifyAdvisories(_ manifest: ExperimentManifest) -> [(CLIAdvisory, String)] {
        var recipe = draftFindings(for: manifest)
        let refuses = ". Freeze refuses it (gate 'selectionEvidence'): "
        var out: [(CLIAdvisory, String)] = []
        for kept in HeldSweepConditions.draftFindings(for: manifest) {
            let index = recipe.firstIndex { $0.condition == kept.condition }
            switch (kept.outcome, index.map { recipe[$0].comparison }) {
            case (.unchecked, let found):
                out.append((
                    .sweepScoringUnchecked,
                    HeldSweepConditions.uncheckedAdvisory(manifest.name, kept)))
                if let index, case .cannotTell? = found { recipe.remove(at: index) }
            case (.held, .different(let differences)?), (.conflicting, .different(let differences)?):
                let finding = recipe.remove(at: index!)
                out.append((
                    .sweepRecommendationHeld,
                    HeldSweepConditions.heldSentence(kept) + "; "
                        + draftSentence(finding, differences) + refuses
                        + heldAndChangedChoices(manifest, kept, finding)))
            case (.held, _), (.conflicting, _):
                out.append((
                    .sweepRecommendationHeld,
                    HeldSweepConditions.verifyAdvisory(manifest.name, kept)))
            }
        }
        for finding in recipe {
            switch finding.comparison {
            case .same: break
            case .different(let differences):
                out.append((
                    .sweepRecommendationHeld,
                    draftSentence(finding, differences) + refuses
                        + draftChoices(manifest, finding)))
            case .cannotTell(let reason):
                out.append((.sweepScoringUnchecked, uncheckedAdvisory(manifest, finding, reason)))
            }
        }
        return SelectionInputs.joined(manifest, out)
    }

    /// What freeze says of a condition it could not check: `verify`'s notes,
    /// without those the gate refuses.
    static func freezeAdvisories(for manifest: ExperimentManifest) -> [String] {
        verifyAdvisories(manifest).filter { $0.0 == .sweepScoringUnchecked }.map(\.1)
    }
}
