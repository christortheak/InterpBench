import Foundation
import Testing

@testable import ExperimentKit

/// The epoch guard must compare something that CAN match, and say what
/// changed when it doesn't.
///
/// Live failure, 2026-07-26: a cluster workspace's sweep run was refused with
/// "epoch stamps do not cross substrates — run promote on the engine that
/// produced the run". True, unactionable, and beside the point — the run
/// carries its own manifest snapshot, which this engine can hash itself. The
/// study HAD changed (a resolved `modelRevision` and an added pipeline stage),
/// but nothing in the message said so, so there was no way to tell a real edit
/// from an artifact of cross-engine hashing.
struct ManifestEpochDiagnosisTests {

    private func manifest(
        name: String = "s", revision: String? = nil
    ) -> ExperimentManifest {
        var m = ExperimentManifest(name: name, description: "", modelID: "org/m")
        m.modelRevision = revision
        return m
    }

    private func withRun<T>(
        substrate: String?, snapshot: ExperimentManifest?, stamp: String = "stale",
        _ body: (URL) throws -> T
    ) rethrows -> T {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "epoch-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        var config: [String: Any] = ["runType": "sweep", "experimentHash": stamp]
        if let substrate { config["substrate"] = substrate }
        try? JSONSerialization.data(withJSONObject: config)
            .write(to: directory.appending(component: "config.json"))
        if let snapshot {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            try? encoder.encode(snapshot).write(
                to: directory.appending(component: "experiment.json"))
        }
        return try body(directory)
    }

    // MARK: The guard

    /// The core fix. A foreign stamp is no evidence at all; the snapshot is
    /// evidence, and here it proves the epochs agree.
    @Test func aForeignRunWhoseSnapshotMatchesIsAccepted() {
        let live = manifest()
        withRun(substrate: "python-hf-transformers", snapshot: live) { directory in
            #expect(
                RunEpoch.refusal(
                    verb: "promote", experiment: "s",
                    liveHash: ExperimentStore.manifestHash(live),
                    runDirectory: directory, liveManifest: live) == nil)
        }
    }

    @Test func aForeignRunWhoseSnapshotDiffersNamesTheChangedField() throws {
        let live = manifest(revision: String(repeating: "a", count: 40))
        let snapshot = manifest()
        withRun(substrate: "python-hf-transformers", snapshot: snapshot) { directory in
            let refusal = RunEpoch.refusal(
                verb: "promote", experiment: "s",
                liveHash: ExperimentStore.manifestHash(live),
                runDirectory: directory, liveManifest: live)
            let message = try! #require(refusal)
            #expect(message.contains("modelRevision"))
            #expect(message.contains(String(repeating: "a", count: 40)))
            #expect(!message.contains("do not cross substrates"))
        }
    }

    /// Without a snapshot there is genuinely nothing comparable, and the
    /// original diagnosis is the correct one.
    @Test func aForeignRunWithNoSnapshotStillRefusesOnTheSubstrate() throws {
        let live = manifest()
        withRun(substrate: "python-hf-transformers", snapshot: nil) { directory in
            let message = try! #require(
                RunEpoch.refusal(
                    verb: "promote", experiment: "s",
                    liveHash: ExperimentStore.manifestHash(live),
                    runDirectory: directory, liveManifest: live))
            #expect(message.contains("no manifest snapshot"))
            #expect(message.contains("python-hf-transformers"))
        }
    }

    /// A SAME-engine mismatch is a genuine epoch difference and keeps
    /// refusing — the fix widens the diagnosis, never the gate.
    @Test func selfProjectedConditionsAreTheRunsOwnEpoch() throws {
        // Field incident 2026-08-04: the sweep projects <concept>-recommended
        // AFTER its start snapshot (and the Mac adopts the same projection
        // locally) — the guard then refused the state the run itself
        // produced. Self-projected conditions are stripped from BOTH sides;
        // a projection from any OTHER run still refuses. Server twin:
        // test_self_projected_conditions_are_the_runs_own_epoch.
        let base = manifest()
        var live = base
        try withRun(substrate: "python-hf-transformers", snapshot: base) { directory in
            let runName = directory.lastPathComponent
            live.conditions.append(
                .init(
                    name: "fear-recommended",
                    slots: [.init(concept: "fear", layer: 31, alpha: 0.2)],
                    bandWidth: 1, alphaInNormUnits: true,
                    selection: .init(
                        sweepRun: runName,
                        criterion: try SweepSelectionRule.resolve(nil).asCriterion,
                        devPromptsHash: String(repeating: "d", count: 64),
                        winningCell: .init(layer: 31, alpha: 0.2),
                        metrics: [:])))
            #expect(
                RunEpoch.refusal(
                    verb: "promote", experiment: "s",
                    liveHash: ExperimentStore.manifestHash(live),
                    runDirectory: directory, liveManifest: live)
                    == nil)
            // The Studies panel stamps studyType on open — declared-as-
            // derived is the same study; a DIFFERENT type still refuses.
            live.studyType = "conceptStudy"
            #expect(
                RunEpoch.refusal(
                    verb: "promote", experiment: "s",
                    liveHash: ExperimentStore.manifestHash(live),
                    runDirectory: directory, liveManifest: live)
                    == nil)
            live.studyType = "agentComparison"
            #expect(
                RunEpoch.refusal(
                    verb: "promote", experiment: "s",
                    liveHash: ExperimentStore.manifestHash(live),
                    runDirectory: directory, liveManifest: live)
                    != nil)
            live.studyType = nil
            live.conditions.append(
                .init(
                    name: "anger-recommended",
                    slots: [.init(concept: "anger", layer: 37, alpha: 0.1)],
                    bandWidth: 1, alphaInNormUnits: true,
                    selection: .init(
                        sweepRun: "20260101T000000000-exp-s-sweep",
                        criterion: try SweepSelectionRule.resolve(nil).asCriterion,
                        devPromptsHash: String(repeating: "d", count: 64),
                        winningCell: .init(layer: 37, alpha: 0.1),
                        metrics: [:])))
            let refusal = RunEpoch.refusal(
                verb: "promote", experiment: "s",
                liveHash: ExperimentStore.manifestHash(live),
                runDirectory: directory, liveManifest: live)
            #expect(refusal?.contains("anger-recommended") == true)
        }
    }

    /// A held sweep's withdrawal of an earlier projection (eighth review, B1)
    /// is the run's own completion: the run records it, and the guard sets
    /// exactly that condition aside. A person's change after the run still
    /// refuses. Server twin:
    /// `test_a_pinned_promotion_from_the_held_run_is_not_refused_for_its_withdrawal`.
    @Test func aWithdrawalTheRunRecordedIsTheRunsOwnEpoch() throws {
        var snapshot = manifest()
        snapshot.conditions.append(
            .init(
                name: "fear-recommended",
                slots: [.init(concept: "fear", layer: 31, alpha: 0.2)],
                bandWidth: 1, alphaInNormUnits: true,
                selection: .init(
                    sweepRun: "20260101T000000000-exp-s-sweep",
                    criterion: try SweepSelectionRule.resolve(nil).asCriterion,
                    devPromptsHash: String(repeating: "d", count: 64),
                    winningCell: .init(layer: 31, alpha: 0.2),
                    metrics: [:])))
        let live = manifest()
        try withRun(substrate: nil, snapshot: snapshot) { directory in
            func refusal(_ live: ExperimentManifest) -> String? {
                RunEpoch.refusal(
                    verb: "promote", experiment: "s",
                    liveHash: ExperimentStore.manifestHash(live),
                    runDirectory: directory, liveManifest: live)
            }
            // Without the run's record, the withdrawal reads as a change.
            #expect(refusal(live) != nil)
            let record: [String: Any] = [
                "sweepRun": directory.lastPathComponent,
                "withdrawn": [
                    ["condition": "fear-recommended",
                     "sweepRun": "20260101T000000000-exp-s-sweep"]
                ],
            ]
            try JSONSerialization.data(withJSONObject: record).write(
                to: directory.appending(component: RunEpoch.withdrawnFile))
            #expect(refusal(live) == nil)
            // A draft the withdrawal never reached is the same epoch too.
            #expect(refusal(snapshot) == nil)
            // A person declares the cell as their own condition: a change.
            var declared = live
            declared.conditions.append(
                .init(
                    name: "fear-recommended",
                    slots: [.init(concept: "fear", layer: 31, alpha: 0.2)],
                    bandWidth: 1, alphaInNormUnits: true))
            #expect(refusal(declared)?.contains("fear-recommended") == true)
            // A projection edited after the run: a change.
            var edited = snapshot
            edited.conditions[0].slots[0].alpha = 0.4
            #expect(refusal(edited) != nil)
            // A record naming another run counts for nothing.
            var foreign = record
            foreign["sweepRun"] = "someone-else"
            try JSONSerialization.data(withJSONObject: foreign).write(
                to: directory.appending(component: RunEpoch.withdrawnFile))
            #expect(refusal(live) != nil)
        }
    }

    /// A second sweep of a concept replaces the first's projection with its
    /// own; the run records the one it replaced, and the guard sets exactly
    /// that aside. Refused before (the guard set aside only the run's own
    /// projection). Server twin:
    /// `test_a_pinned_promotion_from_a_second_sweep_is_not_refused_for_its_replacement`.
    @Test func aProjectionTheRunReplacedIsTheRunsOwnEpoch() throws {
        func projection(_ run: String, alpha: Double = 0.2) throws -> ExperimentManifest.Condition {
            .init(
                name: "fear-recommended",
                slots: [.init(concept: "fear", layer: 31, alpha: alpha)],
                bandWidth: 1, alphaInNormUnits: true,
                selection: .init(
                    sweepRun: run,
                    criterion: try SweepSelectionRule.resolve(nil).asCriterion,
                    devPromptsHash: String(repeating: "d", count: 64),
                    winningCell: .init(layer: 31, alpha: alpha),
                    metrics: [:]))
        }
        let first = "20260101T000000000-exp-s-sweep"
        var snapshot = manifest()
        snapshot.conditions.append(try projection(first))
        try withRun(substrate: nil, snapshot: snapshot) { directory in
            func refusal(_ live: ExperimentManifest) -> String? {
                RunEpoch.refusal(
                    verb: "promote", experiment: "s",
                    liveHash: ExperimentStore.manifestHash(live),
                    runDirectory: directory, liveManifest: live)
            }
            var replaced = manifest()
            replaced.conditions.append(
                try projection(directory.lastPathComponent, alpha: 0.4))
            // Without the run's record, its own replacement reads as a change.
            #expect(refusal(replaced) != nil)
            // The Mac's local draft, where adoption kept the first projection,
            // is the snapshot's own state.
            #expect(refusal(snapshot) == nil)
            try RunEpoch.recordReplaced(snapshot.conditions, in: directory)
            #expect(refusal(replaced) == nil)
            #expect(refusal(snapshot) == nil)
            // A condition a person declared in its place: a change.
            var declared = manifest()
            declared.conditions.append(
                .init(
                    name: "fear-recommended",
                    slots: [.init(concept: "fear", layer: 31, alpha: 0.4)],
                    bandWidth: 1, alphaInNormUnits: true))
            #expect(refusal(declared) != nil)
            // A condition added after the run: a change.
            var added = replaced
            added.conditions.append(
                .init(
                    name: "mine", slots: [.init(concept: "fear", layer: 2, alpha: 0.6)],
                    bandWidth: 1, alphaInNormUnits: true))
            #expect(refusal(added) != nil)
            // A record naming another run counts for nothing.
            let url = directory.appending(component: RunEpoch.withdrawnFile)
            var record = try #require(
                try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
            #expect((record["replaced"] as? [Any])?.count == 1)
            record["sweepRun"] = first
            try JSONSerialization.data(withJSONObject: record).write(to: url)
            #expect(refusal(replaced) != nil)
        }
    }

    @Test func aNativeRunWithAStaleStampStillRefuses() throws {
        let live = manifest(revision: String(repeating: "b", count: 40))
        withRun(substrate: nil, snapshot: manifest()) { directory in
            let message = try! #require(
                RunEpoch.refusal(
                    verb: "promote", experiment: "s",
                    liveHash: ExperimentStore.manifestHash(live),
                    runDirectory: directory, liveManifest: live))
            #expect(message.contains("different manifest epoch"))
            #expect(message.contains("modelRevision"))
        }
    }

    @Test func aMatchingStampIsAcceptedWithoutConsultingTheSnapshot() {
        let live = manifest()
        let hash = ExperimentStore.manifestHash(live)
        withRun(substrate: "python-hf-transformers", snapshot: nil, stamp: hash) {
            directory in
            #expect(
                RunEpoch.refusal(
                    verb: "promote", experiment: "s", liveHash: hash,
                    runDirectory: directory, liveManifest: live) == nil)
        }
    }

    // MARK: The diff

    @Test func differencesAreDottedPathsWithBothValues() {
        let a = manifest()
        let b = manifest(revision: "abc")
        let diffs = ManifestDiff.differences(a, b)
        #expect(diffs.count == 1)
        #expect(diffs.first?.path == ".modelRevision")
        #expect(diffs.first?.left == "absent")
        #expect(diffs.first?.right == "abc")
    }

    @Test func identicalManifestsDifferNowhere() {
        #expect(ManifestDiff.differences(manifest(), manifest()).isEmpty)
        #expect(ManifestDiff.summary(manifest(), manifest()).isEmpty)
    }

    /// The diff must ignore exactly what `manifestHash` ignores. Naming a
    /// field the gate never checked would contradict its own verdict.
    @Test func volatileFreezeStampsAreNotReportedAsChanges() {
        var frozen = manifest()
        frozen.status = .frozen
        frozen.frozenAt = "2026-07-26T00:00:00Z"
        frozen.freezeHash = "abc"
        frozen.gitCommit = "def"
        frozen.frozenBy = "server"
        frozen.appVersion = "9.9"
        // `createdAt` is lifecycle too (2026-08-17): the hash used to treat
        // it as content while every sibling canonicalization ignored it, and
        // this test only caught the drift when two `manifest()` calls
        // straddled a second boundary. Set it explicitly so the contract is
        // pinned deterministically, not by timing.
        frozen.createdAt = "2001-01-01T00:00:00Z"
        #expect(ManifestDiff.differences(manifest(), frozen).isEmpty)
        #expect(
            ExperimentStore.manifestHash(manifest())
                == ExperimentStore.manifestHash(frozen),
            "the diff's canonicalization has drifted from the hash's")
    }

    /// A run stamped before `createdAt` left the hash canonicalization must
    /// stay eligible — the stamp is the legacy hash of the SAME manifest.
    @Test func aRunStampedUnderTheLegacyCanonicalizationStaysEligible() {
        let live = manifest()
        let legacy = ExperimentStore.legacyManifestHash(live)
        withRun(substrate: nil, snapshot: nil, stamp: legacy) { directory in
            #expect(
                RunEpoch.refusal(
                    verb: "promote", experiment: "s",
                    liveHash: ExperimentStore.manifestHash(live),
                    runDirectory: directory, liveManifest: live) == nil)
        }
    }

    @Test func theSummaryTruncatesAndSaysHowMany() {
        let a = ExperimentManifest(name: "s", description: "one", modelID: "org/m")
        var b = a
        b.modelID = "org/other"
        b.capabilityBatteryHash = "c"
        b.modelRevision = "r"
        b.neutralCorpusHash = "n"
        b.markersHash = "m"
        let summary = ManifestDiff.summary(a, b, limit: 2)
        #expect(summary.contains("; and "))
        #expect(summary.contains(" more"))
    }
}
