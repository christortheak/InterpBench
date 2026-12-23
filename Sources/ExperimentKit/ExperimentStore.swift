import CryptoKit
import Foundation
import SteeringKit

public enum ExperimentStore {
    private struct ValidationEvidenceFile: Codable {
        var schemaVersion: Int
        var task: String
        /// Optional: the server's evidence (`tasks.py`) does not stamp it.
        var completedAt: String?
        var validationScopeHash: String
        /// Engine that produced the evidence ("swift-mlx" here,
        /// "python-hf-transformers" on the server). nil = legacy evidence,
        /// necessarily from THIS engine (the historical filename divergence
        /// made cross-engine evidence impossible).
        var substrate: String?
        /// Validation-report filename within the run directory; nil = the
        /// legacy Swift default "report.json".
        var reportFile: String?
        /// Capability-battery-as-evidence: per-condition battery scores for
        /// variant studies (cross-engine evidence key "batteryResults" —
        /// the server's `tasks.py` writes the same). nil = legacy evidence
        /// (pre-battery) or a study with no variant conditions.
        var batteryResults: [CapabilityBatteryConditionResult]?
        /// Pinned concepts for which this validate run scored NO held-out
        /// probe — the concept was eligible for the convergent gate (its
        /// method reads off a source concept's stimuli) but no
        /// `validation.jsonl` existed, it was empty, or the probe could not
        /// be scored (cross-engine evidence key "vacuousConcepts"; the
        /// server's `tasks.py` writes the same).
        ///
        /// Three states, deliberately (the same shape as the
        /// `validationHash` pin): a NON-EMPTY list = this run is vacuous
        /// evidence for those concepts and freeze's `validateEvidence` gate
        /// refuses it; an EMPTY list = the run scored a probe for every
        /// eligible concept; nil = LEGACY evidence written before the stamp
        /// existed, which keeps satisfying the gate exactly as it did
        /// (2026-08-17 firewall repair — only newly vacuous runs stop).
        var vacuousConcepts: [String]?
    }

    /// Stamped into validation evidence so a freeze can enforce the
    /// same-substrate rule explicitly (mirror of the server's
    /// `_THIS_SUBSTRATE = "python-hf-transformers"`). Public so the
    /// cross-substrate advisory can default its perspective parameter.
    public static let evidenceSubstrate = "swift-mlx"

    /// Test seam: when set, experiments live under this root instead of the
    /// project. nonisolated(unsafe) is justified: mutated only by tests,
    /// once, before any concurrent access.
    nonisolated(unsafe) public static var rootOverride: URL?

    public static var directory: URL {
        (rootOverride ?? VectorCatalog.projectRoot).appending(component: "experiments")
    }

    /// Where experiment run directories live — the project's `runs/` in
    /// production, the override root in tests (so freeze's validation-
    /// evidence scan is testable without touching real runs).
    public static var runsDirectory: URL {
        workspaceRoot.appending(component: "runs")
    }

    /// The active workspace's root (test override honoured).
    public static var workspaceRoot: URL {
        rootOverride ?? VectorCatalog.projectRoot
    }

    /// The substrate this WORKSPACE computes on — the one whose artifacts and
    /// evidence it treats as native. Distinct from `evidenceSubstrate`, which
    /// names THIS ENGINE and must stay a constant so foreign evidence stays
    /// detectable. In a cluster workspace the Mac manages data it did not
    /// compute, so the two differ by design.
    public static var computeSubstrate: String {
        WorkspaceCompute.resolved(root: workspaceRoot).substrate
    }

    /// Multi-concept story corpora for grand-mean extraction
    /// (`prompts/emotions/<concept>/stories.jsonl`), under the same test
    /// seam as experiments/runs so lifecycle tests are hermetic.
    public static var emotionsDirectory: URL {
        (rootOverride ?? VectorCatalog.projectRoot).appending(
            components: "prompts", "emotions")
    }

    static func storiesURL(for concept: String) -> URL {
        emotionsDirectory.appending(components: concept, "stories.jsonl")
    }

    /// SHA-256 of a concept's stories.jsonl raw bytes (the firewall pin), or
    /// nil when the file is missing or unreadable.
    static func storiesHash(for concept: String) -> String? {
        (try? StimulusSet.loadMultiConceptTexts(url: storiesURL(for: concept)))?.hash
    }

    /// The text rows of one concept's stories.jsonl, in file order — the
    /// class loader for designated-reference extraction. Throws when the
    /// file is missing or empty: a silent empty class would extract a
    /// garbage mean.
    static func loadStoriesTexts(for concept: String) throws -> [String] {
        try StimulusSet.loadMultiConceptTexts(url: storiesURL(for: concept))
            .rows.map(\.text)
    }

    // MARK: - Measurement-side input pins (markers / validation / PC basis)

    static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// THE workspace-relative resolution rule for a concept's never-named
    /// validation scenarios — paired concepts under
    /// `prompts/concepts/<name>/validation.jsonl`, grand-mean concepts under
    /// `prompts/emotions/<name>/validation.jsonl`. Single source of truth:
    /// `conceptValidationURL` (the pin/verify reader) and
    /// `StudyDataReadiness` (the checklist) both resolve through it.
    public static func conceptValidationRelativePath(
        name: String, isPaired: Bool
    ) -> String {
        (isPaired ? "prompts/concepts/" : "prompts/emotions/")
            + name + "/validation.jsonl"
    }

    /// THE workspace-relative location of a concept's `markers.json` scoring
    /// rubric. The run loop and the sweep read this path for EVERY attached
    /// concept, grand-mean included (see `liveMarkersHash`).
    public static func markersRelativePath(concept: String) -> String {
        "prompts/concepts/\(concept)/markers.json"
    }

    /// The concept's never-named validation scenarios, resolved exactly as
    /// `ExperimentTasks.validate` reads them (see
    /// `conceptValidationRelativePath` for the rule).
    static func conceptValidationURL(name: String, isPaired: Bool) -> URL {
        // Paired concepts resolve against the live project root; grand-mean
        // concepts honor the test-seam override (matches `emotionsDirectory`).
        let root = isPaired
            ? VectorCatalog.projectRoot
            : (rootOverride ?? VectorCatalog.projectRoot)
        return root.appending(
            path: conceptValidationRelativePath(name: name, isPaired: isPaired))
    }

    /// Where a concept's held-out `validation.jsonl` was actually FOUND.
    ///
    /// `url` is the file the pin hashes and the probe reads; `canonicalURL`
    /// is the home this recipe owns. `usedFallback` is true when the two
    /// differ (the set is filed under the OTHER recipe's root);
    /// `bothHomesPresent` is true when a file sits in each home — ambiguous
    /// filing, worth its own advisory even though the canonical one wins.
    /// Python twin: `manifest.ValidationSetLocation`.
    public struct ValidationSetLocation: Sendable, Equatable {
        public let url: URL
        public let relativePath: String
        public let canonicalURL: URL
        public let canonicalRelativePath: String
        public let fallbackRelativePath: String
        public let usedFallback: Bool
        public let bothHomesPresent: Bool
    }

    /// THE dual-root lookup for a concept's held-out set (2026-08-19).
    ///
    /// Resolution order is deterministic and the canonical home ALWAYS wins:
    ///
    /// 1. the recipe's canonical home (`conceptValidationURL`),
    /// 2. failing that, the OTHER recipe's home.
    ///
    /// nil when neither holds a file — the historical "absent" state,
    /// unchanged. Only WHERE we look changed: a set filed under the wrong
    /// recipe's root used to be silently invisible (no hash pinned, no
    /// error), which is a measurement-side pin quietly missing from the
    /// firewall. Callers that land on the fallback must SAY SO —
    /// `validationLookupAdvisory` is the one wording. Python twin:
    /// `manifest.resolve_validation_file`.
    public static func resolveConceptValidation(
        name: String, isPaired: Bool
    ) -> ValidationSetLocation? {
        let fm = FileManager.default
        let canonical = conceptValidationURL(name: name, isPaired: isPaired)
        let fallback = conceptValidationURL(name: name, isPaired: !isPaired)
        let canonicalRelative = conceptValidationRelativePath(
            name: name, isPaired: isPaired)
        let fallbackRelative = conceptValidationRelativePath(
            name: name, isPaired: !isPaired)
        let canonicalPresent = fm.fileExists(atPath: canonical.path)
        let fallbackPresent =
            fm.fileExists(atPath: fallback.path)
            && fallback.standardizedFileURL != canonical.standardizedFileURL
        guard canonicalPresent || fallbackPresent else { return nil }
        let usedFallback = !canonicalPresent
        return ValidationSetLocation(
            url: usedFallback ? fallback : canonical,
            relativePath: usedFallback ? fallbackRelative : canonicalRelative,
            canonicalURL: canonical,
            canonicalRelativePath: canonicalRelative,
            fallbackRelativePath: fallbackRelative,
            usedFallback: usedFallback,
            bothHomesPresent: canonicalPresent && fallbackPresent)
    }

    /// The LOUD, non-fatal note a dual-root lookup owes its caller: the file
    /// was not in this recipe's home, or it is in both. nil when the filing
    /// is unambiguous (canonical only) or nothing was found.
    ///
    /// One wording, shared by every point of use (validate, freeze,
    /// data-readiness) so the same mistake reads the same everywhere.
    /// Python twin: `manifest.validation_lookup_advisory` — intent-twinned
    /// prose, not a byte-identical literal (these are engine-local
    /// log/advisory lines, like the other freeze advisories).
    public static func validationLookupAdvisory(
        concept: String, location: ValidationSetLocation?
    ) -> String? {
        guard let location else { return nil }
        if location.bothHomesPresent {
            return "concept '\(concept)': validation.jsonl exists under BOTH "
                + "recipe roots (\(location.canonicalRelativePath) and "
                + "\(location.fallbackRelativePath)) — this recipe reads and "
                + "pins the canonical \(location.canonicalRelativePath); "
                + "delete or merge the other so the held-out set is unambiguous"
        }
        if location.usedFallback {
            return "concept '\(concept)': validation.jsonl was found under the "
                + "OTHER recipe's root (\(location.relativePath)) and is being "
                + "read and pinned from there — this recipe's canonical home "
                + "is \(location.canonicalRelativePath); move it there so the "
                + "pin names the file the recipe owns"
        }
        return nil
    }

    /// SHA-256 over the concept's validation.jsonl raw bytes, or nil when
    /// the file does not exist in EITHER home (nothing to pin). Stamped into
    /// new `ConceptRef.validationHash` pins at attach; checked by `verify()`.
    ///
    /// Hashes the file the dual-root lookup actually found, canonical home
    /// first. The three-state pin semantics are untouched: a hash when a
    /// file exists in either home, an explicit null when neither does.
    public static func conceptValidationHash(name: String, isPaired: Bool) -> String? {
        guard let location = resolveConceptValidation(name: name, isPaired: isPaired)
        else { return nil }
        return conceptValidationHash(fileURL: location.url)
    }

    /// The same hash for a validation file the caller has already located
    /// (`DatasetInventory`, which walks the workspace itself). ONE definition
    /// of what the validation pin hashes — bytes of the file, SHA-256 — so a
    /// hash shown in the Data inventory is the hash a manifest would pin.
    public static func conceptValidationHash(fileURL: URL) -> String? {
        guard let data = try? Data(contentsOf: fileURL) else { return nil }
        return sha256Hex(data)
    }

    /// The one true attach constructor: pins the concept at the given
    /// stimulus hash AND always writes the measurement-side validation pin
    /// (the hash when validation.jsonl exists, an explicit null otherwise —
    /// cross-engine rule: new attaches always write the key).
    public static func makeConceptRef(
        name: String, stimulusSetHash: String, options: ExtractionOptions
    ) -> ExperimentManifest.ConceptRef {
        let hash = conceptValidationHash(name: name, isPaired: options.method.isPaired)
        return ExperimentManifest.ConceptRef(
            name: name, stimulusSetHash: stimulusSetHash, options: options,
            validationHash: hash, validationHashPinnedAbsent: hash == nil)
    }

    /// Cross-engine markers aggregate (pure; fixture-tested on both
    /// engines): for each DISTINCT concept name, sorted ascending by UTF-8
    /// bytes, that HAS markers bytes, emit the line
    /// `"<name>\t<sha256-hex-of-raw-bytes>\n"`; the aggregate is the SHA-256
    /// hex of the concatenated lines' UTF-8. nil when no entry has bytes.
    static func markersAggregateHash(_ entries: [(name: String, bytes: Data)]) -> String? {
        var byName: [String: Data] = [:]
        for entry in entries where byName[entry.name] == nil {
            byName[entry.name] = entry.bytes
        }
        let names = byName.keys.sorted {
            Array($0.utf8).lexicographicallyPrecedes(Array($1.utf8))
        }
        guard !names.isEmpty else { return nil }
        var lines = ""
        for name in names {
            lines += "\(name)\t\(sha256Hex(byName[name]!))\n"
        }
        return sha256Hex(Data(lines.utf8))
    }

    /// Combined pin over every attached concept's `markers.json`, resolved
    /// exactly where scoring resolves it (the run loop and the sweep both
    /// read `prompts/concepts/<name>/markers.json` for EVERY attached
    /// concept, grand-mean included). nil when no attached concept has a
    /// markers.json (nothing to pin).
    public static func liveMarkersHash(_ manifest: ExperimentManifest) -> String? {
        markersAggregateHash(
            manifest.concepts.compactMap { ref in
                let url = VectorCatalog.projectRoot.appending(
                    path: markersRelativePath(concept: ref.name))
                guard let data = try? Data(contentsOf: url) else { return nil }
                return (ref.name, data)
            })
    }

    /// Raw bytes of a neutral-PC basis artifact. A file path reads the file
    /// itself; a directory path resolves to the basis JSON inside it (this
    /// engine's `neutral-pcs.json`, else the server's
    /// `neutral-pc-basis.json`).
    static func neutralPCBasisBytes(path: String) -> Data? {
        let url =
            path.hasPrefix("/")
            ? URL(filePath: path)
            : (rootOverride ?? VectorCatalog.projectRoot).appending(path: path)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory)
        else { return nil }
        if isDirectory.boolValue {
            for name in ["neutral-pcs.json", "neutral-pc-basis.json"] {
                if let data = try? Data(contentsOf: url.appending(component: name)) {
                    return data
                }
            }
            return nil
        }
        return try? Data(contentsOf: url)
    }

    /// The canonical chain stage order (server `pipeline_spec.VALID_STAGES`).
    static let pipelineValidStages = ManifestDeclarationPolicy.pipelineValidStages

    /// Pure mirror of the server resolver's refusals over the passthrough
    /// `pipeline` block (stage 5): unknown/out-of-order/duplicate stages,
    /// evaluate/analyze without run, unknown gate names/keys, gates naming
    /// absent stages, out-of-range thresholds. The declaration is checked
    /// here; the SERVER remains the resolver of record at pipeline start.
    /// `verify()` for the manifest's optional `saeCandidates` pin — the
    /// MECHANICAL half of the server's `sae_candidates.pin_violations`.
    ///
    /// Same contract as `markersHash` and the reasoning-style taxonomy:
    /// absent pins nothing and violates nothing; a half-pin certifies
    /// nothing; an ABSOLUTE path is a violation (the Mac workspace is the
    /// source of truth, so stored refs are workspace-relative or they resolve
    /// to nothing on the cluster); a missing file or drifted bytes after
    /// pinning is a violation exactly like stimulus drift.
    ///
    /// What this deliberately does NOT do is validate the roster's SCHEMA.
    /// That is server-only semantics (`sae_candidates.CandidateManifest`),
    /// and a second validator of the same file drifts from the first by
    /// construction — the file-hash check is the part that is identical on
    /// both engines, so it is the part that lives here.
    /// The workspace-relative path of the SAE candidate roster a manifest
    /// pins, or nil when it pins none (or the pin is malformed, which
    /// `saeCandidatesPinViolations` names).
    static func saeCandidatesPath(_ manifest: ExperimentManifest) -> String? {
        guard case .object(let pin)? = manifest.saeCandidates,
            case .string(let path)? = pin["path"], !path.isEmpty, !path.hasPrefix("/")
        else { return nil }
        return path
    }

    public static func saeCandidatesPinViolations(_ block: JSONValue?) -> [String] {
        guard let block, !isNull(block) else { return [] }
        guard case .object(let pin) = block else {
            return [
                "saeCandidates must be an object {\"path\": …, \"hash\": …} "
                    + "naming the workspace-relative SAE candidate manifest"
            ]
        }
        let unknown = pin.keys.filter { $0 != "path" && $0 != "hash" }.sorted()
        if !unknown.isEmpty {
            return [
                "saeCandidates has unknown key(s) \(unknown.joined(separator: ", ")) "
                    + "— the pin block is path + hash only"
            ]
        }
        guard case .string(let path)? = pin["path"],
            case .string(let pinned)? = pin["hash"],
            !path.isEmpty, !pinned.isEmpty
        else {
            return [
                "SAE candidate manifest pin is incomplete — saeCandidates.path "
                    + "and saeCandidates.hash must both be set"
            ]
        }
        if path.hasPrefix("/") {
            return [
                "SAE candidate manifest path '\(path)' is absolute — pinned "
                    + "inputs are WORKSPACE-RELATIVE so the study resolves on any "
                    + "machine (the authoring client's workspace is the source "
                    + "of truth)"
            ]
        }
        guard let data = try? Data(contentsOf: resolveProjectPath(path)) else {
            return [
                "SAE candidate manifest '\(path)': file missing — the manifest "
                    + "pins it, so the bytes must be there (restore the file, or "
                    + "drop the saeCandidates block on a duplicate draft)"
            ]
        }
        let live = sha256Hex(data)
        if live != pinned {
            return [
                "SAE candidate manifest '\(path)' changed since pinning "
                    + "(have \(live.prefix(12))…, pinned \(pinned.prefix(12))…)"
            ]
        }
        return []
    }

    public static func pipelineBlockViolations(_ block: JSONValue?) -> [String] {
        ManifestDeclarationPolicy.pipelineBlockViolations(block)
    }

    private static func isNull(_ value: JSONValue) -> Bool {
        ManifestDeclarationPolicy.isNull(value)
    }

    /// The COMPLETE reader↔study binding, in one place (review 2026-08-02:
    /// verify and the runtime scorer each carried their own subset, so the
    /// runtime accepted readers verify would flag — and a forced freeze
    /// made that gap live). A reader is activation-, model-, revision-,
    /// and substrate-specific: substrate must be this engine's, modelID
    /// must equal the study model, a revision is REQUIRED and must equal
    /// the study's pin when one exists, and the artifact's concept must be
    /// the concept the ref claims. Used by `verify()` (violations) and
    /// `ExperimentTasks.loadReaderScorers` (refusals). Server twin:
    /// `repe_reader.binding_problems`.
    static func readerBindingProblems(
        _ artifact: RepEReader.Artifact, refConcept: String,
        manifest: ExperimentManifest
    ) -> [String] {
        var problems: [String] = []
        if artifact.substrate != RepEReader.substrate {
            problems.append(
                "reader '\(refConcept)' was fitted on substrate "
                    + "'\(artifact.substrate)', not this engine "
                    + "('\(RepEReader.substrate)') — reader artifacts are "
                    + "substrate-specific and must be re-fitted")
        }
        if artifact.modelID.isEmpty {
            problems.append(
                "reader '\(refConcept)': artifact carries no modelID — "
                    + "an unattributable reader cannot be bound to a study")
        } else if artifact.modelID != manifest.modelID {
            problems.append(
                "reader '\(refConcept)' was fitted on \(artifact.modelID), "
                    + "not the study model \(manifest.modelID)")
        }
        if artifact.revision?.isEmpty != false {
            problems.append(
                "reader '\(refConcept)': artifact carries no model "
                    + "revision — readers bind to exact fitted bytes")
        } else if let readerRevision = artifact.revision,
            let pinned = manifest.modelRevision, readerRevision != pinned
        {
            problems.append(
                "reader '\(refConcept)' was fitted on revision "
                    + "\(readerRevision.prefix(12))…, not the study's pinned "
                    + "\(pinned.prefix(12))…")
        }
        if artifact.concept != refConcept {
            problems.append(
                "reader '\(refConcept)': the pinned artifact is for "
                    + "concept '\(artifact.concept)' — the ref names the "
                    + "wrong instrument")
        }
        return problems
    }

    /// The declared accuracy-floor metric vocabulary (cross-engine; server
    /// twin `pipeline_spec.ACCURACY_FLOOR_METRICS`). Each name reads ONE
    /// place in the validation report; an entry that cannot produce the
    /// declared metric FAILS the gate — never a fallback.
    public static let pipelineAccuracyFloorMetrics = ManifestDeclarationPolicy.pipelineAccuracyFloorMetrics

    /// Shape/vocabulary check for `gates.validate.accuracyFloor` — the
    /// server resolver's refusals, mirrored.
    private static func accuracyFloorViolations(_ value: JSONValue) -> [String] {
        ManifestDeclarationPolicy.accuracyFloorViolations(value)
    }

    /// Freeze-time sweep-input pinning (see the call site in `freeze` for
    /// the contract): each absent pin whose file exists gains the SHA-256 of
    /// the file's raw bytes; existing pins are NEVER touched (a drifted pin
    /// must surface as a verify violation, not be silently repaired). A
    /// missing file pins nothing HERE — `missingSweepInputRefusals` (called
    /// right after this in `freeze`) then refuses the freeze, so an
    /// operative sweep can never be frozen with an unpinned input. Server
    /// twin: the sweep branch of `experiment_store.freeze`.
    /// The choice-instrument pin surface (review 2026-08-02, P1: the files
    /// that determine the WINNING CELL were the one sweep input not pinned
    /// at freeze). One entry per declared instrument: concept nil = the
    /// singular `choicePromptsFile` (pin `choicePromptsHash`), a concept
    /// names a `choicePromptsFiles` entry (pin map `choicePromptsHashes`).
    /// Shared by freeze (pin-when-absent), verify (drift), and the
    /// sweep-start refusal. Server twin: `sweep_choice_pin_entries`.
    static func sweepChoicePinEntries(
        _ sweep: ExperimentManifest.SweepSpec
    ) -> [(concept: String?, file: String, pinned: String?, label: String)] {
        guard let objective = sweep.selection?.objective else { return [] }
        // Only logprobShift READS choice instruments (review 2026-08-02
        // round 2, P2): a stale path carried under judgeScore/markerDensity
        // is inert at execution, so pinning it would let dead declarations
        // block freezes over files nothing reads.
        guard objective.metric == "logprobShift" else { return [] }
        var entries: [(String?, String, String?, String)] = []
        if let singular = objective.choicePromptsFile,
            !singular.trimmingCharacters(in: .whitespaces).isEmpty
        {
            entries.append(
                (nil, singular, objective.choicePromptsHash,
                 "sweep choice prompts"))
        }
        for (concept, rel) in (objective.choicePromptsFiles ?? [:])
            .sorted(by: { $0.key < $1.key })
        {
            entries.append(
                (concept, rel, objective.choicePromptsHashes?[concept],
                 "sweep choice prompts '\(concept)'"))
        }
        return entries
    }

    static func pinSweepInputs(into manifest: inout ExperimentManifest) {
        guard var sweep = manifest.sweep else { return }
        if sweep.devPromptsHash == nil,
            let data = try? Data(
                contentsOf: resolveProjectPath(sweep.devPromptsFile))
        {
            sweep.devPromptsHash = sha256Hex(data)
        }
        if sweep.batteryHash == nil,
            let data = try? Data(
                contentsOf: resolveProjectPath(sweep.batteryFile))
        {
            sweep.batteryHash = sha256Hex(data)
        }
        // Choice instruments: same contract — pin-when-absent, never
        // re-pin; a missing file pins nothing here and
        // `missingSweepInputRefusals` then refuses the freeze.
        for entry in sweepChoicePinEntries(sweep) where entry.pinned == nil {
            guard
                let data = try? Data(
                    contentsOf: resolveProjectPath(entry.file))
            else { continue }
            if let concept = entry.concept {
                var hashes = sweep.selection?.objective?
                    .choicePromptsHashes ?? [:]
                hashes[concept] = sha256Hex(data)
                sweep.selection?.objective?.choicePromptsHashes = hashes
            } else {
                sweep.selection?.objective?.choicePromptsHash = sha256Hex(data)
            }
        }
        manifest.sweep = sweep
    }

    /// Freeze-only refusals for sweep inputs that could NOT be pinned
    /// (firewall closure second pass, 2026-07-20): must run AFTER
    /// `pinSweepInputs`, so a still-nil hash means the file was missing or
    /// unreadable at the pin moment. Freezing anyway would leave an
    /// operative sweep with an unpinned input — and if the file appears
    /// AFTER freeze, sweep start's legacy-unpinned fallback would accept
    /// whatever bytes it finds, a preregistration hole. Freeze-time only:
    /// legacy manifests frozen before this rule (absent hashes) keep
    /// verifying clean — their documented epoch is the sweep-start legacy
    /// path, and only NEW freezes refuse. Server twin: the sweep branch of
    /// `experiment_store.freeze`.
    static func missingSweepInputRefusals(
        _ manifest: ExperimentManifest
    ) -> [String] {
        guard let sweep = manifest.sweep else { return [] }
        var refusals: [String] = []
        for entry in sweepChoicePinEntries(sweep) where entry.pinned == nil {
            refusals.append(
                "\(entry.label) file '\(entry.file)' is missing, so freeze "
                    + "cannot pin it — an operative sweep selects on that "
                    + "file; create the file, or remove/repoint the "
                    + "declaration, before freezing")
        }
        for (file, hash, label, fileKey) in [
            (sweep.devPromptsFile, sweep.devPromptsHash,
             "sweep dev prompts", "devPromptsFile"),
            (sweep.batteryFile, sweep.batteryHash,
             "sweep capability battery", "batteryFile"),
        ] where hash == nil {
            refusals.append(
                "\(label) file '\(file)' is missing, so freeze cannot pin "
                    + "it — an operative sweep selects on that file; create "
                    + "the file, or remove/repoint the sweep's \(fileKey), "
                    + "before freezing")
        }
        return refusals
    }

    /// Non-blocking freeze advisory when measurement-side inputs exist on
    /// disk but are not pinned by this manifest — legacy attaches (no
    /// `validationHash`) and legacy freezes (no `markersHash`). New attaches
    /// always pin; freeze pins `markersHash` itself, so post-2026-07-13
    /// drafts only trip the validation half.
    static func measurementPinAdvisory(for manifest: ExperimentManifest) -> String? {
        var unpinned = manifest.markersHash == nil && liveMarkersHash(manifest) != nil
        if !unpinned {
            unpinned = manifest.concepts.contains { ref in
                // An explicit null IS a pin ("no validation set existed") —
                // only the legacy keyless state is unpinned.
                ref.validationHash == nil && !ref.validationHashPinnedAbsent
                    && conceptValidationHash(
                        name: ref.name, isPaired: ref.options.method.isPaired) != nil
            }
        }
        return unpinned
            ? "measurement-side inputs unpinned (markers/validation) — re-attach to pin"
            : nil
    }

    /// Resolves a manifest-pinned path: absolute paths pass through, relative
    /// paths resolve against the project root (the test seam root in tests).
    static func resolveProjectPath(_ path: String) -> URL {
        resolveProjectPath(path, root: workspaceRoot)
    }

    /// The same rule against a NAMED workspace, for the scanners that already
    /// know which tree they are reading (`TaskPromptsStore.list(root:)`,
    /// reached from `DatasetInventory.scan(root:)`). One rule — a second
    /// spelling is how a pinned path and its listing would stop agreeing.
    static func resolveProjectPath(_ path: String, root: URL) -> URL {
        path.hasPrefix("/") ? URL(filePath: path) : root.appending(path: path)
    }

    private static var repository: ExperimentRepository {
        ExperimentRepository(workspaceRoot: workspaceRoot)
    }

    static func manifestURL(_ name: String) -> URL {
        repository.manifestURL(name)
    }

    public static func list() -> [ExperimentManifest] {
        repository.list()
    }

    public static func load(name: String) throws -> ExperimentManifest {
        try repository.load(name: name)
    }

    /// The one name rule for anything that becomes an `experiments/<name>/`
    /// path component: lowercase letters, digits, hyphens. Everything else
    /// (spaces → hyphens; slashes, dots, traversal sequences) is dropped —
    /// a manifest name is never allowed to be a path.
    public static func sanitizedExperimentName(_ name: String) -> String {
        name.lowercased()
            .replacingOccurrences(of: " ", with: "-")
            .filter { $0.isLetter || $0.isNumber || $0 == "-" }
    }

    public static func create(
        name: String, description: String, modelID: String,
        modelRevision: String? = nil
    ) throws -> ExperimentManifest {
        let sanitized = sanitizedExperimentName(name)
        guard !sanitized.isEmpty else { throw ExperimentError(reason: "empty name") }
        guard (try? load(name: sanitized)) == nil else {
            throw ExperimentError(reason: "experiment '\(sanitized)' already exists")
        }
        var manifest = ExperimentManifest(
            name: sanitized, description: description, modelID: modelID)
        manifest.modelRevision = modelRevision
        try save(manifest, allowCreate: true)
        return manifest
    }

    /// Whether a manifest holds concepts/conditions — the §8 transition's
    /// WATCHED pair. `variantConditions` is deliberately outside this pair on
    /// the EXISTING side: clearing only the variant arms is a legitimate edit
    /// that has never gone wrong. Server twin:
    /// `experiment_store.ARM_BEARING_KEYS`.
    static func holdsArms(_ manifest: ExperimentManifest) -> Bool {
        ManifestMutationPolicy.holdsArms(manifest)
    }

    /// Whether the INCOMING document still carries ANY measured surface —
    /// `variantConditions` included. An agentComparison-style save whose whole
    /// surface lives in variant conditions is not a disarm (that study type's
    /// arms LIVE there), and refusing it was the guard's first false positive
    /// (test_transcript_study, caught at landing 2026-08-20). Server twin:
    /// `experiment_store._clears_every_arm`'s incoming check.
    static func holdsAnySurface(_ manifest: ExperimentManifest) -> Bool {
        ManifestMutationPolicy.holdsAnySurface(manifest)
    }

    /// Persists a manifest. Frozen manifests are immutable: only the
    /// frozen → complete transition may be written.
    ///
    /// `mayClearArms` is the caller DECLARING that dropping every concept and
    /// condition is the point of this write (open-issues §8). Without it, such
    /// a save is refused. The reason is that `save` writes the WHOLE document
    /// and several callers hold a manifest they read some time ago —
    /// `StudyManagementController.selected` is a cache refreshed on selection, and the
    /// run paths hold a copy for the length of a sweep — so a document that
    /// arrives at both-empty over a populated draft is far more often a stale
    /// copy than an intentional reset, and the loss is silent: the only reason
    /// §8's arms survived at all is that a run directory had snapshotted them.
    /// Server twin: `experiment_store.save_raw(clearing_arms=…)`.
    public static func save(
        _ manifest: ExperimentManifest, allowCreate: Bool = false,
        mayClearArms: Bool = false, workspaceRoot: URL? = nil,
        expectedFile: ManifestFilePrecondition? = nil
    ) throws {
        let storage = ExperimentRepository(workspaceRoot: workspaceRoot ?? Self.workspaceRoot)
        try ManifestFileTransaction.withLock(
            manifestURL: storage.manifestURL(manifest.name), workspaceRoot: storage.workspaceRoot
        ) {
            if let expectedFile {
                try ManifestFileTransaction.requireCurrent(expectedFile, at: storage.manifestURL(manifest.name))
            }
            try ManifestMutationPolicy.admitSave(
                manifest, existing: try? storage.load(name: manifest.name),
                allowCreate: allowCreate, mayClearArms: mayClearArms)
            try storage.persistAdmitted(manifest)
        }
    }

    // MARK: - Draft science-manifest setters (App gap A2)

    /// Known vocabulary the editors OFFER (pickers), never a validation
    /// wall: the fields stay free strings in the manifest — concepts, case
    /// families, and phases are data (CLAUDE.md design rule), and the server
    /// may know values this engine does not.
    public static let knownPhases = [
        "shakedown", "screen", "confirm", "triangulate", "panel",
    ]
    /// Suggested `caseFamily` LABELS. None of them selects an instrument:
    /// `caseFamily` is provenance, and `numericParser` + the workspace parser
    /// registry are how a study declares how its answers are read. The one
    /// value that still behaves — `"sentencing"`, with no parser declared —
    /// does so through a DEPRECATED implicit rule that announces itself at
    /// every site where it fires (`implicitCaseFamilyAdvisory`).
    public static let knownCaseFamilies = [
        "siliconFormalism", "katzZamir", "sentencing",
    ]
    public static let knownSeedPolicies = ManifestDraftEdits.knownSeedPolicies
    /// The closed `promptMode` vocabulary, derived from the manifest's own
    /// enum so `--help`, the refusal, and the decoder cannot name different
    /// values (server twin: `experiment_store.KNOWN_PROMPT_MODES`).
    public static let knownPromptModes = ManifestDraftEdits.knownPromptModes
    public static let knownOutcomeInstruments = ManifestDraftEdits.knownOutcomeInstruments
    /// The closed `responseFormat` vocabulary an `outcomeInstrumentScope`
    /// may select over, derived from the type that owns it so `--help`, the
    /// refusal, and the decoder cannot name different values (server twin:
    /// `response_format.KNOWN_RESPONSE_FORMATS`).
    public static let knownResponseFormats =
        ResponseFormat.allCases.map(\.rawValue)

    /// The declared instruments no engine implements, in declaration order.
    ///
    /// The vocabulary was enforced at DECLARATION only (`setOutcomeInstruments`
    /// refuses at 64), which protects the one path that goes through this
    /// CLI's authoring verb and no other. A hand-edited manifest, an imported
    /// bundle, or a manifest authored against a newer vocabulary carries
    /// whatever string it likes — and every downstream reader is a SET
    /// MEMBERSHIP test (`CHOICE_INSTRUMENTS.contains`, `.contains("ordinalScale")`,
    /// `ExecutionPlan.resolve`), so an unrecognised value dispatches nothing,
    /// raises nothing, and the study completes having measured only the
    /// default sampled text. `sampledTxt` for `sampledText` is the whole
    /// failure. Server twin: `experiment_store.unknown_outcome_instruments`.
    public static func unknownOutcomeInstruments(
        _ manifest: ExperimentManifest
    ) -> [String] {
        (manifest.outcomeInstruments ?? []).filter {
            !knownOutcomeInstruments.contains($0)
        }
    }

    /// The plain-language problem for a run-start refusal, or nil. One rule,
    /// both engines (server twin:
    /// `experiment_store.unknown_outcome_instrument_problem`) — the sentence is
    /// the cross-engine contract because the claim is the same claim.
    static func unknownOutcomeInstrumentProblem(
        _ manifest: ExperimentManifest
    ) -> String? {
        let unknown = unknownOutcomeInstruments(manifest)
        guard !unknown.isEmpty else { return nil }
        let named = unknown.map { "'\($0)'" }.joined(separator: ", ")
        return "outcomeInstruments declares \(named), which this engine does "
            + "not implement — the declared instruments are read by set "
            + "membership, so an unrecognised value dispatches nothing and the "
            + "study would complete having measured only the default sampled "
            + "text. Known instruments: "
            + knownOutcomeInstruments.joined(separator: ", ")
    }

    /// THE repair for an unknown instrument, on both engines: `set-instruments`
    /// is authoring, and authoring is Mac-authority (audit §10.x), so the
    /// server's copy of this refusal names this binary too.
    static func unknownOutcomeInstrumentRepair(_ name: String) -> String {
        "steerlab-cli experiment set-instruments \(name) <"
            + knownOutcomeInstruments.joined(separator: "|") + ">[,…]"
    }

    /// The closed `ordinalAggregation` vocabulary (server
    /// `manifest.KNOWN_ORDINAL_AGGREGATIONS` twin) — the declared collapse
    /// of the ladder distribution for the `ordinalScale` instrument.
    public static let knownOrdinalAggregations = ManifestDraftEdits.knownOrdinalAggregations
    /// The closed judge-`kind` vocabulary verify() enforces (server twin:
    /// the same three strings). Named here so an AUTHORING path can refuse a
    /// typo at the point of writing instead of at the next verify.
    public static let knownJudgeKinds = ["claude", "local", "openrouter"]

    /// The one draft-edit gate every science-manifest setter goes through:
    /// load, refuse non-draft with the immutability line, mutate, save.
    ///
    /// Setters that go through here are load-fresh by construction, so the
    /// stale-copy hazard `save`'s arms guard exists for does not apply to
    /// them — but a setter whose whole job is to REMOVE the last arm still
    /// has to say so, which is what `mayClearArms` passes on.
    @discardableResult
    static func updateDraft(
        name: String, mayClearArms: Bool = false, workspaceRoot: URL? = nil,
        _ mutate: (inout ExperimentManifest) throws -> Void
    ) throws -> ExperimentManifest {
        let root = workspaceRoot ?? Self.workspaceRoot
        let storage = ExperimentRepository(workspaceRoot: root)
        return try ManifestFileTransaction.withLock(
            manifestURL: storage.manifestURL(name), workspaceRoot: root
        ) {
            let snapshot = try storage.snapshot(name: name)
            var manifest = try ManifestFileDocument.manifest(from: snapshot.data)
            try ManifestMutationPolicy.admitDraftEdit(manifest)
            try mutate(&manifest)
            try save(manifest, mayClearArms: mayClearArms, workspaceRoot: root,
                     expectedFile: .sha256(snapshot.sha256))
            return manifest
        }
    }

    /// THE repair for an arms-cleared refusal (open-issues §8), as runnable
    /// commands. The first is diagnostic — it prints what the manifest on
    /// disk still holds, which is the fact a caller writing a stale document
    /// does not know.
    static func clearedArmsRepair(_ name: String) -> String {
        ManifestMutationPolicy.clearedArmsRepair(name)
    }

    /// THE repair for every frozen-manifest refusal, as a runnable command
    /// pair (WP0 step 7). "Duplicate it to iterate" is the correct rule and
    /// was, until now, prose: an agent had to guess the verb, the argument
    /// order, and that the copy is what it then edits.
    static func duplicateToIterateRepair(_ name: String) -> String {
        ManifestMutationPolicy.duplicateToIterateRepair(name)
    }

    /// Persist the researcher's declared study type (the top-of-page
    /// picker). Draft-only, and it keeps the engine-facing `studyKind`
    /// consistent — the type is authoring vocabulary, but multi-agent vs
    /// model-output selects the run path.
    @discardableResult
    public static func setStudyType(
        _ type: StudyIntent, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            try ManifestDraftEdits.setStudyType(type, experimentName: experimentName, manifest: &manifest)
        }
    }

    /// The draft's model-revision pin (audit 2026-08-01: create-time only
    /// before — changing it required duplicate-or-paste-JSON). nil / empty
    /// clears back to the auto-pin path (resolved at freeze from the local
    /// HF cache, or by --revision). Draft-only like every setter, and safe
    /// to change BECAUSE evidence freshness is scope-matched by revision:
    /// validate evidence for the old revision reclassifies as stale rather
    /// than silently carrying over to the new one.
    @discardableResult
    public static func setModelRevision(
        _ revision: String?, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            try ManifestDraftEdits.setModelRevision(revision, experimentName: experimentName, manifest: &manifest)
        }
    }

    /// nil / empty clears the field.
    @discardableResult
    public static func setPhase(
        _ phase: String?, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            try ManifestDraftEdits.setPhase(phase, experimentName: experimentName, manifest: &manifest)
        }
    }

    @discardableResult
    public static func setCaseFamily(
        _ caseFamily: String?, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            try ManifestDraftEdits.setCaseFamily(caseFamily, experimentName: experimentName, manifest: &manifest)
        }
    }

    /// Declare the sweep's SELECTION CRITERION on a draft (WP0 step 7, punch
    /// list #1 P3).
    ///
    /// `sweep.selection` was manifest data with no authoring path outside the
    /// Optimizations panel: a headless caller could not declare it, so the
    /// sweep always resolved to `markerDensity` — the objective the methods
    /// note forbids for decision studies. The rule the document is most
    /// emphatic about was, in practice, unfollowable headlessly.
    ///
    /// Draft-only through `updateDraft`, and validated at DECLARATION through
    /// the same two checks the panel's save path runs (`validateSelection`
    /// for the criterion's shape and ranges, `validateObjectiveRequirements`
    /// for the instrument's own pins), so a criterion that could never arm is
    /// refused here rather than at sweep start after a model has loaded.
    /// A criterion whose METRIC is legal but unimplemented on this engine
    /// saves — declaring ahead is deliberate — and the sweep refuses at start.
    @discardableResult
    public static func setSweepSelection(
        _ selection: ExperimentManifest.SweepSelection?, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            guard let selection else {
                manifest.sweep?.selection = nil
                return
            }
            var spec = manifest.sweep ?? ExperimentManifest.SweepSpec()
            spec.selection = selection
            spec = SweepSpecForm.workspaceRelativeNormalized(spec)
            if case .invalid(let reason) = SweepSpecForm.validateSelection(
                spec.selection)
            {
                throw ExperimentError.refusing(
                    .sweepSelectionRule, reason,
                    repair: "steerlab-cli experiment set-sweep-selection "
                        + "\(experimentName) --objective "
                        + SweepSelectionRule.implementedMetrics.joined(
                            separator: "|"))
            }
            if let problem = SweepSpecForm.validateObjectiveRequirements(
                spec.selection, manifest: manifest)
            {
                throw ExperimentError.refusing(
                    .sweepSelectionRule, problem,
                    repair: "steerlab-cli experiment pin-rubric "
                        + "\(experimentName) <prompts/rubrics/file.md> "
                        + "--judges <name>:local  (judgeScore), or "
                        + "steerlab-cli experiment set-sweep-selection "
                        + "\(experimentName) --objective logprobShift "
                        + "--choice-prompts <a readable choice JSONL> "
                        + "(logprobShift)")
            }
            manifest.sweep = spec
        }
    }

    // MARK: - The sweep GRID (`set-sweep-grid`)

    /// The sweep block's fields, split by which verb owns each one. The split
    /// is the whole design of `set-sweep-grid`: `set-sweep-selection` already
    /// owns `sweep.selection` entire (objective, capability tolerance,
    /// coherence floor, matched-norm control, the per-concept choice
    /// instruments), so this verb owns exactly what was left — the two grid
    /// axes and the block-level inputs and budget no verb owned at all.
    ///
    /// `devPromptsHash` / `batteryHash` are owned by NEITHER: they are pinned
    /// at freeze from the bytes on disk and never authored.
    ///
    /// Server twin: `experiment_store.SWEEP_SELECTION_OWNED_FLAGS`.
    static let sweepSelectionOwnedFlags = [
        "--objective", "--choice-prompts", "--capability-tolerance",
        "--coherence-floor", "--coherence-ratio", "--coherence-backstop",
        "--control-margin", "--control-apply-to",
        "--control-top-k",
    ]

    /// THE pointer a caller gets for asking `set-sweep-grid` to write a field
    /// `set-sweep-selection` owns. Server twin:
    /// `experiment_store.sweep_selection_owns_repair`.
    static func sweepSelectionOwnsRepair(_ name: String, flag: String) -> String {
        "steerlab-cli experiment set-sweep-selection \(name) \(flag) <value>  "
            + "(the selection RULE is that verb's; set-sweep-grid writes the "
            + "layer × alpha grid the rule then picks a winner from)"
    }

    /// Why one declared grid cannot be swept, or nil when it can. Every check
    /// is on the DECLARATION, so it answers at authoring time rather than
    /// after a model has loaded.
    ///
    /// The two ascent rules are the ones the shape of a dose-response makes
    /// non-negotiable. Alphas are a LADDER: the sweep reports a dose-response
    /// curve, and a ladder declared out of order reads as a curve that doubles
    /// back — while a repeated rung is a cell paid for twice and reported once.
    /// Layer fractions are the same argument one axis over, with an extra
    /// wrinkle: `resolvedLayers` sorts and deduplicates them anyway, so an
    /// unsorted or repeated declaration is a grid whose written form and run
    /// form disagree. Requiring ascent here makes the manifest say what the
    /// sweep will do.
    ///
    /// Server twin: `experiment_store.sweep_grid_problem` — the strings are
    /// the cross-engine contract, because the refusal built from them is.
    static func sweepGridProblem(
        layerFractions: [Double], alphas: [Double], devPromptsFile: String,
        batteryFile: String, maxTokens: Int
    ) -> String? {
        if layerFractions.isEmpty {
            return "the layer axis is empty — a grid names at least one depth"
        }
        if let bad = layerFractions.first(where: { !$0.isFinite || $0 < 0 || $0 > 1 }) {
            return "layer fractions are depths in [0, 1] — got "
                + numberText(bad)
        }
        if let out = firstNonAscending(layerFractions) {
            return "the layer axis does not ascend at \(numberText(out)) — "
                + "declare depths in increasing order, each one once "
                + "(the sweep sorts and deduplicates them, so an unordered "
                + "declaration names a grid it will not run)"
        }
        if alphas.isEmpty {
            return "the alpha axis is empty — a grid names at least one dose"
        }
        if let bad = alphas.first(where: { !$0.isFinite || $0 <= 0 }) {
            return "alphas are residual-norm units above 0 — got "
                + numberText(bad)
                + " (0 is the baseline cell, which every sweep runs anyway)"
        }
        if let out = firstNonAscending(alphas) {
            return "the alpha ladder does not ascend at \(numberText(out)) — "
                + "declare doses in increasing order, each one once "
                + "(a ladder that doubles back is not a dose-response)"
        }
        if maxTokens <= 0 {
            return "max tokens must be above 0 — got \(maxTokens)"
        }
        if devPromptsFile.trimmingCharacters(in: .whitespaces).isEmpty {
            return "the dev-prompts file is required — the sweep generates on it"
        }
        if batteryFile.trimmingCharacters(in: .whitespaces).isEmpty {
            return "the capability-battery file is required — the sweep scores "
                + "every cell on it"
        }
        return nil
    }

    /// The first entry that is not strictly greater than the one before it,
    /// or nil when the list ascends. Server twin:
    /// `experiment_store._first_non_ascending`.
    static func firstNonAscending(_ values: [Double]) -> Double? {
        for (index, value) in values.enumerated() where index > 0 {
            if !(value > values[index - 1]) { return value }
        }
        return nil
    }

    /// Locale-independent rendering for a number inside refusal prose, so the
    /// twin literals compare byte-for-byte across engines. Server twin:
    /// `experiment_store._number_text`.
    static func numberText(_ value: Double) -> String {
        if value.isFinite, value == value.rounded(), abs(value) < 1e15 {
            return String(Int(value))
        }
        return "\(value)"
    }

    /// The depth fraction that resolves to exactly `layer` in a network of
    /// `depth` blocks — the MIDPOINT of the fraction band that truncates to
    /// it, `(layer + 0.5) / depth`.
    ///
    /// The midpoint is not an aesthetic choice. `resolvedLayers` truncates
    /// (`Int(depth · f)`), so every fraction in `[L/depth, (L+1)/depth)` names
    /// layer L, and the two ends of that band are one rounding error from
    /// naming L-1 or L+1 instead. The midpoint sits half a layer from either
    /// edge, which is ~10¹⁴ times the double-rounding error of the round trip,
    /// so `Int(depth · midpoint(L)) == L` for every depth a language model has.
    /// Checked anyway at the call site rather than asserted here.
    ///
    /// Server twin: `experiment_store.depth_fraction_for_layer`.
    static func depthFraction(forLayer layer: Int, depth: Int) -> Double {
        (Double(layer) + 0.5) / Double(depth)
    }

    /// What `setSweepGrid` wrote, and everything a caller needs to SHOW it —
    /// the fractions as this model's actual layers, and the depth that
    /// resolution stands on.
    public struct SweepGridOutcome: Sendable {
        public let manifest: ExperimentManifest
        /// The pinned model's depth, from any vector sidecar already on disk
        /// for it. nil = nothing has been extracted for this model yet, so
        /// the fractions stay unresolved until something has.
        public let layerCount: Int?
        /// `layerFractions` at that depth — empty when it is unknown.
        public let resolvedLayers: [Int]
        /// How many declared fractions landed on a layer another fraction
        /// already claimed. A grid of "four depths" that is really three is a
        /// silently smaller sweep, so it is reported rather than refused —
        /// the fractions themselves are legal and the collapse is a property
        /// of THIS model's depth, not of the declaration.
        public let collapsedFractions: Int
        /// True when the caller declared absolute layers and this verb
        /// converted them to the fractions the manifest stores.
        public let declaredAbsoluteLayers: Bool
    }

    /// Declare the sweep's GRID on a draft — the layer × alpha ladder, the two
    /// instrument files it reads, and its per-cell token budget.
    ///
    /// The gap this closes is the one the passenger-concept problem sat in:
    /// the grid was reachable only from the Optimizations panel, so the ONLY
    /// headless way to obtain one was to `duplicate` a study that already had
    /// it — which carries the donor's concepts along with its grid, and a
    /// concept that rode in that way is swept but not citable.
    ///
    /// Layers are declarable both ways. `layerFractions` are depths in [0, 1]
    /// and are what the manifest stores: they are the portable form, because
    /// the same declaration names the proportionally same site in a 26-block
    /// model and a 62-block one, and the sweep resolves them at run time
    /// against the model it actually loaded. `absoluteLayers` is the spelling
    /// a researcher reading a paper has ("L28"), and it is converted HERE,
    /// against the pinned model's depth as this workspace knows it, with both
    /// forms reported back. The manifest deliberately gains no second key for
    /// the absolute layers: an axis with two stored spellings is an axis that
    /// can disagree with itself, and the depth is a property of the pinned
    /// model, which the manifest already names.
    ///
    /// Alphas are RESIDUAL-NORM UNITS, the house convention everywhere in this
    /// schema (injected norm = α · r exactly). 0 is the implied baseline cell
    /// and is never a rung.
    ///
    /// Draft-only through `updateDraft`; nil arguments leave their field as it
    /// stands, so this verb can move one axis without restating the block.
    /// Refuses `sweepGridRule` for a grid no engine could sweep and
    /// `missingPrerequisite` for absolute layers on a model this workspace has
    /// extracted nothing for. Server twin: `experiment_store.set_sweep_grid`.
    @discardableResult
    public static func setSweepGrid(
        experimentName: String,
        layerFractions: [Double]? = nil,
        absoluteLayers: [Int]? = nil,
        alphas: [Double]? = nil,
        devPromptsFile: String? = nil,
        batteryFile: String? = nil,
        maxTokens: Int? = nil,
        layerCount: Int? = nil,
        selectionUpdate: ExperimentManifest.SweepSelection?? = nil
    ) throws -> SweepGridOutcome {
        var depth: Int?
        var resolved: [Int] = []
        var collapsed = 0
        let manifest = try updateDraft(name: experimentName) { manifest in
            var spec = manifest.sweep ?? ExperimentManifest.SweepSpec()
            let known =
                layerCount.map { SweepPanelModel.CachedDepth(depth: $0) }
                ?? SweepPanelModel.cachedDepth(
                    modelID: manifest.modelID, revision: manifest.modelRevision)
            depth = known.depth
            var fractions = layerFractions ?? spec.layerFractions
            if let absolute = absoluteLayers {
                if !known.conflict.isEmpty {
                    throw ExperimentError.refusing(
                        .missingPrerequisite,
                        conflictingDepthMessage(
                            modelID: manifest.modelID, witnesses: known.conflict),
                        repair: conflictingDepthRepair(experimentName))
                }
                guard let depth, depth > 0 else {
                    throw ExperimentError.refusing(
                        .missingPrerequisite,
                        "absolute layers were declared for '\(experimentName)', "
                            + "but nothing in this workspace states how deep "
                            + "'\(manifest.modelID)' is — no extracted vector "
                            + "for it carries a layer count, and a layer index "
                            + "means nothing without one",
                        repair: absoluteLayersNeedDepthRepair(experimentName))
                }
                if let out = firstNonAscending(absolute.map(Double.init)) {
                    // Checked on the INDICES, before conversion: the same
                    // rule fires on the fractions below, but it would say
                    // "the layer axis does not ascend at 0.42" about a
                    // declaration that named 11.
                    throw ExperimentError.refusing(
                        .sweepGridRule,
                        "the layer axis does not ascend at \(Int(out)) — "
                            + "declare blocks in increasing order, each one "
                            + "once (the sweep sorts and deduplicates them, "
                            + "so an unordered declaration names a grid it "
                            + "will not run)",
                        repair: absoluteLayersOutOfRangeRepair(
                            experimentName, depth: depth))
                }
                if let bad = absolute.first(where: { $0 < 0 || $0 >= depth }) {
                    throw ExperimentError.refusing(
                        .sweepGridRule,
                        "layer \(bad) is outside '\(manifest.modelID)', which "
                            + "has \(depth) block(s) — legal layers are 0…"
                            + "\(depth - 1)",
                        repair: absoluteLayersOutOfRangeRepair(
                            experimentName, depth: depth))
                }
                fractions = absolute.map {
                    depthFraction(forLayer: $0, depth: depth)
                }
                // Defensive, and cheap: the midpoint rule is exact for every
                // depth a language model has, but "exact by argument" is not
                // the standard this schema holds its own writes to.
                let roundTrip = ExperimentManifest.SweepSpec(
                    layerFractions: fractions
                ).resolvedLayers(layerCount: depth)
                guard roundTrip == absolute.sorted() else {
                    throw ExperimentError.refusing(
                        .sweepGridRule,
                        "the declared layers \(absolute) do not survive "
                            + "conversion to depth fractions at depth \(depth) "
                            + "(they would name \(roundTrip)) — declare the "
                            + "grid as fractions instead",
                        repair: absoluteLayersOutOfRangeRepair(
                            experimentName, depth: depth))
                }
            }
            let ladder = alphas ?? spec.alphas
            let dev = devPromptsFile ?? spec.devPromptsFile
            let battery = batteryFile ?? spec.batteryFile
            let budget = maxTokens ?? spec.maxTokens
            if let problem = sweepGridProblem(
                layerFractions: fractions, alphas: ladder, devPromptsFile: dev,
                batteryFile: battery, maxTokens: budget)
            {
                throw ExperimentError.refusing(
                    .sweepGridRule, problem,
                    repair: sweepGridRepair(experimentName))
            }
            spec.layerFractions = fractions
            spec.alphas = ladder
            spec.devPromptsFile = dev
            spec.batteryFile = battery
            spec.maxTokens = budget
            // A grid edit re-opens the two block-level pins: they certify the
            // bytes of files this verb may have just re-pointed, and a pin
            // kept over a path that moved is a claim about a file nobody read.
            // Freeze re-pins from disk when they are absent, which is the one
            // moment a pin is allowed to be minted.
            if devPromptsFile != nil { spec.devPromptsHash = nil }
            if batteryFile != nil { spec.batteryHash = nil }
            spec = SweepSpecForm.workspaceRelativeNormalized(spec)
            if let selection = selectionUpdate {
                spec.selection = selection
                spec = SweepSpecForm.workspaceRelativeNormalized(spec)
                if case .invalid(let reason) = SweepSpecForm.validateSelection(spec.selection) {
                    throw ExperimentError.refusing(.sweepSelectionRule, reason,
                        repair: "Review the sweep selection declaration before saving it.")
                }
                if let reason = SweepSpecForm.validateObjectiveRequirements(spec.selection, manifest: manifest) {
                    throw ExperimentError.refusing(.sweepSelectionRule, reason,
                        repair: "Attach the required outcome instrument and review the sweep declaration again.")
                }
            }
            manifest.sweep = spec
            if let depth, depth > 0 {
                resolved = spec.resolvedLayers(layerCount: depth)
                collapsed = max(0, Set(spec.layerFractions).count - resolved.count)
            }
        }
        return SweepGridOutcome(
            manifest: manifest, layerCount: depth, resolvedLayers: resolved,
            collapsedFractions: collapsed,
            declaredAbsoluteLayers: absoluteLayers != nil)
    }

    /// THE repair for a grid no engine could sweep. Server twin:
    /// `experiment_store.sweep_grid_repair`.
    static func sweepGridRepair(_ name: String) -> String {
        "steerlab-cli experiment set-sweep-grid \(name) "
            + "--layer-fractions 0.5,0.7,0.85 --alphas 0.05,0.08,0.1,0.13  "
            + "(both axes ascend, each value once; alphas are residual-norm "
            + "units above 0)"
    }

    /// THE repair for absolute layers with no depth to read them against.
    /// Extraction is named first because it is the one that makes the
    /// ORIGINAL request answerable; fractions are the answer that needs no
    /// model at all. Server twin:
    /// `experiment_store.absolute_layers_need_depth_repair`.
    /// THE refusal for a workspace whose artifacts disagree about a model's
    /// depth. Server twin: `experiment_store.conflicting_depth_message`.
    static func conflictingDepthMessage(
        modelID: String, witnesses: [SweepPanelModel.DepthWitness]
    ) -> String {
        let said = witnesses
            .map { "\($0.artifact) says \($0.depth)" }
            .joined(separator: ", ")
        return "the vector artifacts in this workspace disagree about how deep "
            + "'\(modelID)' is — \(said). A layer index means nothing until "
            + "they agree, and choosing one of them for you would silently "
            + "choose a network"
    }

    /// THE repair for that disagreement. Fractions come first because they
    /// need no stored depth at all. Server twin:
    /// `experiment_store.conflicting_depth_repair`.
    static func conflictingDepthRepair(_ name: String) -> String {
        "steerlab-cli experiment set-sweep-grid \(name) "
            + "--layer-fractions 0.5,0.7,0.85  (fractions resolve against the "
            + "model the sweep actually loads, so no stored depth is needed); "
            + "or remove the artifact whose depth is wrong for this model, then "
            + "steerlab-cli experiment set-sweep-grid \(name) --layers <L>,…"
    }

    static func absoluteLayersNeedDepthRepair(_ name: String) -> String {
        "steerlab-cli experiment extract \(name)  (any vector for the pinned "
            + "model states its depth) && steerlab-cli experiment "
            + "set-sweep-grid \(name) --layers <L>,…  ; or declare the grid in "
            + "depth fractions, which need no model: steerlab-cli experiment "
            + "set-sweep-grid \(name) --layer-fractions 0.5,0.7,0.85"
    }

    /// THE repair for an absolute layer outside the pinned model. Server twin:
    /// `experiment_store.absolute_layers_out_of_range_repair`.
    static func absoluteLayersOutOfRangeRepair(_ name: String, depth: Int) -> String {
        "steerlab-cli experiment set-sweep-grid \(name) --layers <0…\(depth - 1)>,…"
            + "  ; or declare depths instead, which survive a change of model: "
            + "steerlab-cli experiment set-sweep-grid \(name) "
            + "--layer-fractions 0.5,0.7,0.85"
    }

    /// nil / empty = the engine default (sampled text only). The declared
    /// list is provenance: it is written explicitly, never inferred from the
    /// prompt data (fields preserved ≠ measurement enabled).
    @discardableResult
    public static func setOutcomeInstruments(
        _ instruments: [String]?, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            try ManifestDraftEdits.setOutcomeInstruments(instruments, experimentName: experimentName, manifest: &manifest)
        }
    }

    /// The declared aggregation for the `ordinalScale` instrument. nil /
    /// empty clears the field; a non-empty value must be in
    /// `knownOrdinalAggregations`. The declaration is REQUIRED whenever
    /// ordinalScale is declared (verify refuses it otherwise) — the
    /// instrument-design choice is written down, never silently defaulted.
    @discardableResult
    public static func setOrdinalAggregation(
        _ aggregation: String?, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            try ManifestDraftEdits.setOrdinalAggregation(aggregation, experimentName: experimentName, manifest: &manifest)
        }
    }

    /// The opt-in acknowledgement that scored options tokenize to unequal
    /// lengths (the run loop refuses unequal option sets otherwise). Stored
    /// as true or ABSENT — never an explicit false (content-hash hygiene).
    @discardableResult
    public static func setAcknowledgeUnequalOptionLengths(
        _ acknowledged: Bool, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            try ManifestDraftEdits.setAcknowledgeUnequalOptionLengths(acknowledged, experimentName: experimentName, manifest: &manifest)
        }
    }

    /// Sampling policy. samplesPerItem ≤ 1 normalizes to ABSENT (the engine
    /// default is 1); seedPolicy must be a known policy or empty (absent).
    /// The server-only-stochastic rule is surfaced by the UI, not enforced
    /// here — a local draft may legitimately declare a stochastic design it
    /// will run on the server. FULL-STATE semantics (the panel's shape): nil
    /// clears, unlike the merge-semantics `setSamplingProtocol` below.
    @discardableResult
    public static func setSamplingPolicy(
        samplesPerItem: Int?, seedPolicy: String?, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            try ManifestDraftEdits.setSamplingPolicy(samplesPerItem: samplesPerItem, seedPolicy: seedPolicy, experimentName: experimentName, manifest: &manifest)
        }
    }

    /// One rule per field, shared by the two sampling setters so the
    /// full-state and merge paths cannot drift. An out-of-range/vocabulary
    /// value is a MALFORMED invocation (64) — the caller typed a value the
    /// field cannot hold, the shape `set-instruments` refuses at.
    /// Refusal sentences are the cross-engine contract (server twin: the
    /// per-field gates in `experiment_store.set_protocol`).
    private static func applySamplesPerItem(
        _ samples: Int, to manifest: inout ExperimentManifest,
        experimentName: String
    ) throws {
        try ManifestDraftEdits.applySamplesPerItem(samples, to: &manifest, experimentName: experimentName)
    }

    private static func applySeedPolicy(
        _ policy: String, to manifest: inout ExperimentManifest,
        experimentName: String
    ) throws {
        try ManifestDraftEdits.applySeedPolicy(policy, to: &manifest, experimentName: experimentName)
    }

    /// The study's SYSTEM PROMPT — the deployment frame every arm of the
    /// study is read under, headlessly.
    ///
    /// Field-discovered gap (2026-08-28): the manifest's `systemPrompt` was
    /// writable from the Study Setup panel's "Baseline system prompt" field
    /// and nowhere else on this engine, so a replication study whose donor
    /// carries a judge-persona frame could not be authored headlessly at
    /// all — and running it without the persona would have been a different
    /// study, so the authoring agent correctly stopped.
    ///
    /// **Inline text, no file, no pin.** The manifest holds the frame as
    /// TEXT (`ExperimentManifest.systemPrompt`) — there is no path field and
    /// no hash field beside it, unlike `pin-prompts`/`pin-rubric` — so this
    /// verb takes the text and stores it, exactly as the panel's TextField
    /// does. A `--file` spelling was deliberately NOT added: it would read a
    /// workspace file the manifest then does not pin, which reads as
    /// provenance the study does not actually have.
    ///
    /// **Trimmed, then empty-clears** — byte-identical to the panel's save
    /// path (`ExperimentPanel.saveProtocol` → `nilIfEmpty`), which is the
    /// writer this one has to agree with: two spellings of the same field
    /// that stored different bytes for the same typing would give two
    /// different `systemPromptHash` stamps for one study.
    ///
    /// **What the model actually sees** is capability-dependent and is
    /// decided at render time by `PromptRendering` (server twin:
    /// `prompt_render.render`), never here: a family whose chat template has
    /// a system role gets a genuine system turn; Gemma 3, which has none,
    /// gets the SAME text prepended to the first user turn
    /// (`system + "\n\n" + user`); `rawCompletion` prepends it to the prompt
    /// text. Every route delivers it — which is why this setter has no
    /// promptMode gate.
    ///
    /// The frame is the SECOND level of `SystemPromptComposition`: an arm
    /// carrying an agent persona runs under `persona + "\n\n" + frame`, so
    /// declaring one here does not displace an agent's identity.
    @discardableResult
    public static func setSystemPrompt(
        _ text: String?, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            let capabilities = (!(text ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                ? modelCapabilities(for: manifest) : nil
            try ManifestDraftEdits.setSystemPrompt(text, experimentName: experimentName, manifest: &manifest, capabilities: capabilities)
        }
    }

    // MARK: - Model capabilities (the chat-template record)

    /// The model's chat-template capability record, as every gate, echo and
    /// preregistration reads it: the workspace record (probed) when one
    /// exists, else the id heuristic — which says so. Server twin:
    /// `model_capabilities.resolve`.
    public static func modelCapabilities(for manifest: ExperimentManifest) -> ModelCapabilities {
        ModelCapabilitiesStore.resolve(
            modelID: manifest.modelID, revision: manifest.modelRevision,
            root: workspaceRoot)
    }

    /// The record the declaration RULES read at `verify`: the workspace
    /// record for a draft; the id heuristic — the rules it was frozen under
    /// — for anything frozen, so no frozen study stops verifying over a
    /// fact probed after its freeze. `capabilityAdvisories` says those out
    /// loud instead. Server twin: `Manifest._capabilities_for_gates`.
    static func capabilitiesForGates(_ manifest: ExperimentManifest) -> ModelCapabilities {
        manifest.status == .draft
            ? modelCapabilities(for: manifest)
            : ModelCapabilities.heuristicView(
                modelID: manifest.modelID, revision: manifest.modelRevision)
    }

    /// Non-blocking notes about a manifest's model capabilities: an effort
    /// level ASSUMED from a heuristic record, the record's own advisories,
    /// and — for a FROZEN manifest, which must keep verifying unchanged —
    /// every record-derived rule a draft would have been refused on. Printed
    /// by the declaration verbs and `verify`, stamped by runs. Server twin:
    /// `experiment_store.capability_advisories`.
    public static func capabilityAdvisories(
        for manifest: ExperimentManifest, capabilities: ModelCapabilities? = nil
    ) -> [String] {
        let record = capabilities ?? modelCapabilities(for: manifest)
        let effort = manifest.resolvedReasoningEffort
        var notes = ReasoningEffort.protocolAdvisories(
            effort: effort, modelID: manifest.modelID, capabilities: record)
        // A declared system prompt is the other thing the record decides
        // (its delivery route): say where the record came from beside it.
        if !(manifest.systemPrompt ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
            !effort.isOn
        {
            for note in record.advisories where !notes.contains(note) { notes.append(note) }
        }
        if manifest.status != .draft {
            if effort.isLevel, record.hasReasoningMode {
                notes += ReasoningEffort.effortLevelViolations(
                    effort, modelID: manifest.modelID, capabilities: record)
            }
            if !effort.isOn, record.isEffortOnly, manifest.promptMode != .rawCompletion {
                notes.append(ReasoningEffort.effortOffUnavailableReason(
                    modelID: manifest.modelID, capabilities: record))
            }
            notes += PromptRendering.systemPromptViolations(
                systemPrompt: manifest.systemPrompt, modelID: manifest.modelID,
                rawCompletion: manifest.promptMode == .rawCompletion,
                capabilities: record)
        }
        return notes
    }

    /// How many of a study's PINNED task items carry a scripted transcript
    /// whose first turn is the item's own `system` turn.
    ///
    /// Such an item's system turn REPLACES the study frame for that item —
    /// the transcript is the more specific declaration (`render_transcript`
    /// / `ExperimentTasks.transcriptMessages`, one rule on both engines). It
    /// is the one path on which a declared frame does not reach the model,
    /// and until now nothing said so at the moment the frame was declared.
    /// Returns 0 when there is no pin, or the pinned file cannot be read:
    /// this is an advisory input, never a gate, so an unreadable pin is
    /// `verify`'s business and not this counter's.
    ///
    /// Server twin: `experiment_store.transcript_system_turn_count`.
    public static func transcriptSystemTurnCount(
        in manifest: ExperimentManifest
    ) -> (replaced: Int, total: Int) {
        guard let file = manifest.taskPromptsFile, !file.isEmpty,
            let data = try? Data(contentsOf: resolveProjectPath(file)),
            let document = try? TaskPromptsDocument.load(data)
        else { return (0, 0) }
        return (
            document.items.count(where: \.hasOwnSystemTurn),
            document.items.count)
    }

    /// The one sentence both engines say when a declared frame will not
    /// reach every item, built from the counts so it names the real numbers.
    /// Server twin: `experiment_store.system_prompt_not_applied_detail`.
    public static func systemPromptNotAppliedDetail(
        replacedItems: Int, totalItems: Int, promptsFile: String
    ) -> String {
        "\(replacedItems) of \(totalItems) pinned item(s) in \(promptsFile) "
            + "carry their own leading system turn, which REPLACES this "
            + "study's system prompt for those items — the frame declared "
            + "here reaches the other "
            + "\(max(0, totalItems - replacedItems)) only. Remove the "
            + "transcripts' system turns to put every item under one frame, "
            + "or keep them and say in METHODS that the frame is per-item."
    }

    /// The study's generation/sampling protocol, headlessly — the writer the
    /// `set-sampling` verb dispatches to, with MERGE semantics like
    /// `setSweepGrid`: every nil parameter leaves the manifest's value as it
    /// stands, "" clears `promptMode`/`seedPolicy` to ABSENT, and
    /// `samplesPerItem` 1 clears to ABSENT (the engine default). Value
    /// refusals are malformed invocations (64); the JOINT stochastic rules
    /// (samplesPerItem > 1 needs temperature > 0 and seedPolicy
    /// derivedSHA256) stay verify() violations, because a merge setter that
    /// enforced them would forbid declaring the fields one flag at a time.
    ///
    /// The reasoning protocol (2026-09-03) is gated on the MERGED document,
    /// with the server's sentences (`experiment_store.set_protocol`): the
    /// effort is closed-vocabulary; a non-off effort needs a family with a
    /// thinking mode AND a declared `reasoningMaxTokens` (declared, never
    /// defaulted); an off effort takes no budget. Declaring the effort off
    /// retires a budget the draft already carried; declaring a budget IN THE
    /// SAME CALL as an off effort is refused, because that call says two
    /// things. Writing the effort drops the legacy `qwenThinkingEnabled`
    /// from the draft, so a draft never spells one parameter twice.
    ///
    /// `seeds` replaces the fixed seed list (`setSeeds`'s rules: never
    /// empty, no duplicates, order kept). It is how a duplicated
    /// temperature-0 study is given the one seed its run needs (public issue
    /// #9); that joint rule, too, stays a verify() violation.
    @discardableResult
    public static func setSamplingProtocol(
        temperature: Double? = nil, maxTokens: Int? = nil,
        promptMode: String? = nil, samplesPerItem: Int? = nil,
        seedPolicy: String? = nil, reasoningEffort: String? = nil,
        reasoningMaxTokens: Int? = nil, seeds: [UInt64]? = nil,
        experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            let capabilities = (reasoningEffort != nil || reasoningMaxTokens != nil)
                ? modelCapabilities(for: manifest) : nil
            try ManifestDraftEdits.setSamplingProtocol(temperature: temperature, maxTokens: maxTokens, promptMode: promptMode, samplesPerItem: samplesPerItem, seedPolicy: seedPolicy, reasoningEffort: reasoningEffort, reasoningMaxTokens: reasoningMaxTokens, seeds: seeds, experimentName: experimentName, manifest: &manifest, capabilities: capabilities)
        }
    }

    /// A seed list as `set-sampling --seeds` and the app's seed row spell
    /// it: comma-separated whole numbers, order kept (`ManifestDraftEdits.
    /// parseSeeds`). A word that is not one is a malformed invocation.
    public static func parseSeedList(
        _ text: String, experimentName: String
    ) throws -> [UInt64] {
        try ManifestDraftEdits.parseSeeds(text, experimentName: experimentName)
    }

    /// The layer(s) convergent validity reads at (D4) — declared, never
    /// inferred. At most one of the parameters may be non-nil; all nil
    /// clears the declaration back to the legacy rule (condition layer,
    /// else mid-network). A one-element list is stored as the scalar field,
    /// so a UI that always passes lists produces the exact manifests the
    /// scalar era did. Refusals reuse `ValidationLayerRule.violation` — the
    /// same rule verify and both engines' resolvers apply — so the UI
    /// cannot save a declaration the run would refuse. The out-of-depth
    /// check (`rangeRefusal`) stays at resolve time: no model is loaded
    /// here, so depth is unknowable.
    @discardableResult
    public static func setValidationReadDepth(
        layer: Int? = nil, fraction: Double? = nil,
        layers: [Int]? = nil, fractions: [Double]? = nil,
        experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            try ManifestDraftEdits.setValidationReadDepth(layer: layer, fraction: fraction, layers: layers, fractions: fractions, experimentName: experimentName, manifest: &manifest)
        }
    }

    /// The manifest's fixed seed list (audit 2026-08-01: only the default
    /// [20260610] and the confirm-draft carry could ever populate it; the
    /// app's seed row and `set-sampling --seeds` write it now).
    /// Refuses empty (the fixed-list policy indexes into this list) and
    /// duplicates (two identical seeds generate two identical records that
    /// look like independent samples). Order is data — it is preserved.
    @discardableResult
    public static func setSeeds(
        _ seeds: [UInt64], experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            try ManifestDraftEdits.setSeeds(seeds, experimentName: experimentName, manifest: &manifest)
        }
    }

    /// A promotionRule with every field empty normalizes to ABSENT.
    @discardableResult
    public static func setPromotionRule(
        _ rule: ExperimentManifest.PromotionRule?, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            try ManifestDraftEdits.setPromotionRule(rule, experimentName: experimentName, manifest: &manifest)
        }
    }

    /// Pin the human-effect table (R = delta_model − delta_human) by path +
    /// SHA-256 of its current bytes — hash pinned at SET time, drift after
    /// pinning is a verify()/readiness finding like every other input.
    /// Shape too (Usability Plan Phase 0 item 2): the header must carry the
    /// columns the analyze loader reads, checked NOW — feedback at the
    /// moment of action, not a failure much later at analyze.
    @discardableResult
    public static func pinHumanBaseline(
        path: String, experimentName: String
    ) throws -> ExperimentManifest.HumanBaseline {
        let trimmed = path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw ExperimentError(reason: "human-baseline path is empty")
        }
        guard let data = try? Data(contentsOf: resolveProjectPath(trimmed)) else {
            throw ExperimentError(
                reason: "human-baseline file not found: \(trimmed) — author or "
                    + "scaffold it first (Data readiness › human-baseline CSV)")
        }
        if let problem = PinShapeValidation.humanBaselineShapeProblem(
            data, file: trimmed)
        {
            throw ExperimentError(reason: problem)
        }
        let baseline = ExperimentManifest.HumanBaseline(
            path: trimmed, hash: sha256Hex(data))
        try updateDraft(name: experimentName) { manifest in
            manifest.humanBaseline = baseline
        }
        return baseline
    }

    /// Pin the human-validation subset (per-judge vs-human agreement rows;
    /// audit 2026-08-01: the field had no writer in any Swift target — it
    /// arrived only via pasted JSON). Same discipline as every pin: shape
    /// validated NOW (the cross-engine JSONL row contract), hashed at pin
    /// time, drift afterwards is a verify/readiness finding.
    @discardableResult
    public static func pinHumanValidation(
        path: String, experimentName: String
    ) throws -> ExperimentManifest.HumanBaseline {
        let trimmed = path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw ExperimentError(reason: "human-validation path is empty")
        }
        guard let data = try? Data(contentsOf: resolveProjectPath(trimmed)) else {
            throw ExperimentError(
                reason: "human-validation file not found: \(trimmed)")
        }
        if let problem = PinShapeValidation.humanValidationShapeProblem(
            data, file: trimmed)
        {
            throw ExperimentError(reason: problem)
        }
        let pin = ExperimentManifest.HumanBaseline(
            path: trimmed, hash: sha256Hex(data))
        try updateDraft(name: experimentName) { manifest in
            manifest.humanValidation = pin
        }
        return pin
    }

    @discardableResult
    public static func clearHumanValidation(
        experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            manifest.humanValidation = nil
        }
    }

    @discardableResult
    public static func clearHumanBaseline(
        experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            manifest.humanBaseline = nil
        }
    }

    // MARK: - Direct concept attach / detach (App gap A8)

    /// What stimulus data exists on disk for a concept name — drives the
    /// attach picker's method choices (paired methods need a
    /// positive/negative set; grand-mean needs stories.jsonl). Existence
    /// checks only; the attach itself re-validates through the real loaders.
    public struct ConceptSources: Sendable, Equatable {
        public let name: String
        /// `prompts/concepts/<name>/` loads as a paired StimulusSet.
        public let hasPairedStimuli: Bool
        /// `prompts/emotions/<name>/stories.jsonl` exists (grand-mean).
        public let hasStories: Bool

        public init(name: String, hasPairedStimuli: Bool, hasStories: Bool) {
            self.name = name
            self.hasPairedStimuli = hasPairedStimuli
            self.hasStories = hasStories
        }

        /// The RECIPE methods this concept's on-disk data can support.
        /// `pinnedArtifact` and `optvec` are excluded by construction — the
        /// former attaches through `attachArtifact` (bytes, not stimuli),
        /// the latter is only ever a pinned artifact's source method.
        public var supportedMethods: [ExtractionMethod] {
            ExtractionMethod.allCases.filter {
                $0.isRecipeMethod && ($0.isPaired ? hasPairedStimuli : hasStories)
            }
        }

        public var pickerLabel: String {
            var kinds: [String] = []
            if hasPairedStimuli { kinds.append("paired") }
            if hasStories { kinds.append("stories") }
            return kinds.isEmpty ? name : "\(name) (\(kinds.joined(separator: " + ")))"
        }
    }

    public static func conceptSources(name: String) -> ConceptSources {
        let pairedDirectory = VectorCatalog.conceptsDirectory.appending(component: name)
        return ConceptSources(
            name: name,
            hasPairedStimuli: (try? StimulusSet(directory: pairedDirectory)) != nil,
            hasStories: storiesHash(for: name) != nil)
    }

    /// One-step concept attach on a DRAFT manifest — the store twin of the
    /// CLI `experiment attach` verb (and of the web client's
    /// `POST /api/experiment/attach`): pins the stimulus hash at its CURRENT
    /// bytes, always writes the measurement-side `validationHash` pin
    /// (through `makeConceptRef`), pins the grand-mean corpus for
    /// emotionGrandMean, and re-pins the neutral corpus (norm denominator)
    /// exactly like the CLI. Draft-only via `updateDraft` — a frozen or
    /// completed study refuses with the immutability line.
    /// Declare a discriminant-validity CONTROL, computing its pin from disk.
    ///
    /// C2 removed the ambient "every concept on disk" control set and told
    /// researchers to declare controls instead — while giving them no way to
    /// do it, so the instruction meant hand-editing JSON and computing a
    /// SHA-256 by hand. This is that missing operation: pick a concept, and
    /// the store reads its stimuli, pins the hash, and records the control's
    /// OWN extraction options.
    @discardableResult
    public static func attachValidationControl(
        concept: String,
        options: ExtractionOptions = .init(),
        experimentName: String
    ) throws -> ExperimentManifest {
        let name = concept.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else {
            throw ExperimentError(reason: "control concept name is empty")
        }
        return try updateDraft(name: experimentName) { manifest in
            guard !manifest.concepts.contains(where: { $0.name == name }) else {
                throw ExperimentError(
                    reason: "'\(name)' is already a STUDY concept — a concept "
                        + "cannot be its own discriminant control")
            }
            let directory = VectorCatalog.conceptsDirectory.appending(component: name)
            let stimuli = try StimulusSet(directory: directory)
            var controls = manifest.validationControls ?? []
            controls.removeAll { $0.concept == name }
            controls.append(
                .init(
                    concept: name,
                    stimulusSetHash: stimuli.hash,
                    options: options,
                    modelRevision: manifest.modelRevision))
            manifest.validationControls = controls.sorted { $0.concept < $1.concept }
        }
    }

    @discardableResult
    public static func removeValidationControl(
        concept: String, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            var controls = manifest.validationControls ?? []
            controls.removeAll { $0.concept == concept }
            manifest.validationControls = controls.isEmpty ? nil : controls
        }
    }

    /// Declare which response formats the option-consuming instruments apply
    /// to, pinning the resulting row set.
    ///
    /// A2's refusal on a mixed-format file says "declare
    /// outcomeInstrumentScope to apply it to the label rows only" — advice
    /// the app could not follow. This computes the pin from the study's own
    /// task prompts so the researcher picks formats, not hashes.
    ///
    /// REPLACE semantics, like `setOutcomeInstruments` and
    /// `setExclusionRules`: the declaration is one pinned subset, and the
    /// pin (`itemCount` + `itemIDsHash`) is recomputed from the whole
    /// format list every time — a merge that appended a format would leave
    /// a count and a hash that belong to neither list.
    @discardableResult
    public static func declareOutcomeInstrumentScope(
        responseFormats: [String], experimentName: String
    ) throws -> ExperimentManifest {
        let root = workspaceRoot
        return try updateDraft(name: experimentName, workspaceRoot: root) { manifest in
            try OutcomeInstrumentScopeAuthoring.apply(responseFormats: responseFormats,
                into: &manifest, workspaceRoot: root)
        }
    }

    /// Declare (or clear) the study's EVALUATION SAMPLING DESIGN.
    ///
    /// THE RULING (review round 12, finding 4). The seeded evaluate subsample
    /// landed as flags and run stamps only. A stamp records what HAPPENED,
    /// and "preregistered" is a claim about what was decided BEFORE anything
    /// ran — a claim that has to live in the artifact chain to be evidence.
    /// The reviewer asked for a frozen, hashed design document; that does not
    /// fit the house flow, because judged re-measurement deliberately runs on
    /// never-frozen duplicates. The adapted remedy keeps the substance: the
    /// design becomes a DRAFT MANIFEST DECLARATION, and every run stamps the
    /// manifest snapshot into its own `experiment.json`. The snapshot is the
    /// provenance. A plan document is pre-registration; the snapshot is what
    /// proves the plan is what ran.
    ///
    /// Both halves or neither, INSIDE the declaration exactly as at the
    /// flags: `n` with no seed is a design nobody can redraw, a seed with no
    /// `n` is a stamp on a design it did not shape. Passing neither CLEARS,
    /// the affordance every declaration verb here carries.
    ///
    /// `rule` is DERIVED from `EvaluateSubsample.rule` and never accepted as
    /// an argument — the same guarantee as `parserRegistryHash`, for the same
    /// reason. Server twin:
    /// `experiment_store.declare_evaluation_sampling`.
    @discardableResult
    public static func declareEvaluationSampling(
        samplePerCondition: String?, sampleSeed: String?,
        experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            // Thrown INSIDE `updateDraft`, so a refused declaration saves
            // nothing — the same posture as the two declarations above.
            let declaration = try EvaluateSubsample.resolveDeclaration(
                samplePerCondition: samplePerCondition,
                sampleSeed: sampleSeed,
                experiment: experimentName, program: "steerlab-cli")
            // The rubric this study ALREADY pins decides whether the design
            // can ever run (review round 13): a paired rubric refuses every
            // sampling request at evaluate, so declaring a subsample over one
            // writes a design guaranteed to be refused — and a freeze would
            // make it permanent. When the rubric is pinned the
            // incompatibility is knowable HERE, so it is refused HERE, with
            // the sentence verify would say. When it is NOT pinned yet
            // nothing is knowable and the declaration stands: verify/freeze
            // is the backstop that sees whichever rubric eventually arrives.
            // The CLEAR (a nil declaration) is never gated — the repair this
            // refusal names has to stay runnable.
            if !EvaluateSubsample.instrumentViolations(
                declaration,
                rubricText: pinnedRubricText(manifest),
                rubricFile: manifest.judgeRubricFile
            ).isEmpty {
                throw EvaluateSubsample.instrumentRefusal(
                    rubricFile: manifest.judgeRubricFile)
            }
            manifest.evaluationSampling = declaration
        }
    }

    /// THE agent → condition constructor: an agent record becomes a study arm
    /// pinned by workspace-relative path + artifact hash, with the artifact
    /// itself snapshotted into the manifest so a later edit to the library
    /// cannot silently change a frozen study.
    ///
    /// Extracted from the Studies panel (2026-08-06) because study TEMPLATES
    /// mint the same arms headlessly. Two implementations of "add an agent"
    /// would drift, and the one the researcher clicks is not the one the
    /// paper's mint used — so both go through here.
    public static func agentCondition(
        for record: ModelVariantRecord, workspaceRoot: URL? = nil,
        expectedArtifactFileSHA256: String? = nil
    ) throws -> ExperimentManifest.VariantCondition {
        let data: Data
        let artifact: ModelVariantArtifact
        do {
            data = try Data(contentsOf: record.url)
            artifact = try JSONDecoder().decode(ModelVariantArtifact.self, from: data)
        } catch {
            throw ExperimentError.refusing(.artifactPin,
                "the selected agent '\(record.artifact.name)' cannot be read as an agent artifact",
                repair: "Reload the agent library and inspect the named artifact before attaching it. Restore missing immutable evidence from its verified archive; do not rewrite it.")
        }
        let digest = sha256Hex(data)
        guard artifact == record.artifact,
            expectedArtifactFileSHA256 == nil || expectedArtifactFileSHA256 == digest else {
            throw ExperimentError.refusing(.artifactPin,
                "the selected agent '\(record.artifact.name)' changed after it was displayed; no condition was attached",
                repair: "Reload the agent library and review the changed artifact before selecting it again.")
        }
        // The inline artifact and its pin must come from one read. Hashing the
        // live file alongside an older picker record can otherwise stamp two
        // different interventions as though they were one artifact.
        let artifactPath: String
        if let root = workspaceRoot {
            let prefix = try ManifestFileTransaction.canonicalPath(root) + "/"
            let path = try ManifestFileTransaction.canonicalPath(record.url)
            artifactPath = path.hasPrefix(prefix) ? String(path.dropFirst(prefix.count)) : path
        } else { artifactPath = ModelVariantStore.relativePath(for: record) }
        return ExperimentManifest.VariantCondition(
            name: artifact.name,
            artifactPath: artifactPath,
            artifactHash: digest,
            artifact: artifact)
    }

    /// Appends (or replaces) one agent arm. Replacement matches the panel's
    /// rule exactly: same artifact path OR same agent name, so re-adding an
    /// agent re-pins it rather than producing two arms that generate twice
    /// and analyze as separate conditions.
    ///
    /// Refuses an agent built on a different base model than the study: the
    /// arms of a comparison must differ by the intervention, not by which
    /// model produced the text.
    public static func attachAgent(
        _ record: ModelVariantRecord, into manifest: inout ExperimentManifest,
        workspaceRoot: URL? = nil, expectedArtifactFileSHA256: String? = nil,
        replacing arm: String? = nil
    ) throws {
        // `--replace`: the agent takes the named arm's place, at its
        // position. Server twin: `study_agents.attach`.
        var position = manifest.variantConditions.count
        if let arm {
            guard let index = manifest.variantConditions.firstIndex(where: { $0.name == arm })
            else {
                let listed = manifest.variantConditions.map(\.name).joined(separator: ", ")
                throw ExperimentError.refusing(.missingPrerequisite,
                    "Study \(manifest.name) has no agent arm named \(arm) to replace (its agent "
                        + "arms: \(listed.isEmpty ? "none" : listed)).",
                    repair: "Name an attached arm with --replace, or leave --replace out to add "
                        + "the agent as a new arm.")
            }
            position = index
        }
        guard record.artifact.baseModelID == manifest.modelID else {
            throw ExperimentError.refusing(.artifactPin,
                "agent '\(record.artifact.name)' uses "
                    + "\(record.artifact.baseModelID), not this study's base "
                    + "model \(manifest.modelID)",
                repair: "Choose an agent for this study's base model, or deliberately revise the draft's model before attaching it.")
        }
        // The revision too: refused only when both name commits and they
        // differ; a revision the spelling cannot check is a verify note.
        // Server twin: `study_agents.attach`.
        if let agentRevision = record.artifact.baseRevision, !agentRevision.isEmpty,
            let studyRevision = manifest.modelRevision, !studyRevision.isEmpty,
            ModelVariantArtifact.compareRevisions(agentRevision, studyRevision) == .differ
        {
            throw ExperimentError.refusing(.artifactPin,
                ModelVariantArtifact.revisionMismatchReason(
                    model: record.artifact.baseModelID, agentRevision: agentRevision,
                    studyRevision: studyRevision, agent: record.artifact.name),
                repair: ModelVariantArtifact.revisionMismatchRepair)
        }
        let condition = try agentCondition(for: record, workspaceRoot: workspaceRoot,
            expectedArtifactFileSHA256: expectedArtifactFileSHA256)
        var kept: [ExperimentManifest.VariantCondition] = []
        for (index, existing) in manifest.variantConditions.enumerated() where index != position {
            if existing.artifactPath == condition.artifactPath || existing.name == condition.name {
                if let arm {
                    // Replacing one arm never drops another one silently.
                    throw ExperimentError.refusing(.studyDeclaration,
                        "Study \(manifest.name) already has an agent arm, \(existing.name), with "
                            + "the name or the file of agent \(condition.name), besides arm "
                            + "\(arm); replacing \(arm) with it would drop that arm too.",
                        // The arm the researcher named comes first: a new
                        // name keeps both arms. Replacing the other arm is
                        // offered only as what it is, a different intent.
                        repair: "Make the corrected agent under a name no attached arm has "
                            + "(agent create <new-name> …), then attach it with --replace "
                            + "\(arm) again; or, if arm \(existing.name) is the one you "
                            + "meant to replace, use --replace \(existing.name).")
                }
                if index < position { position -= 1 }
                continue
            }
            kept.append(existing)
        }
        kept.insert(condition, at: min(position, kept.count))
        manifest.variantConditions = kept
    }

    @discardableResult
    /// The reading position an attach pins, or nil for the recipe's default.
    ///
    /// Every refusal fires HERE, before a manifest is loaded or written, and
    /// in THIS order — most specific first, so the message names the thing
    /// that is actually wrong: the two spellings together, a label this engine
    /// does not know, then a TEMPLATE-AWARE role under a raw rendering, which
    /// could never resolve and used to say so only at extraction time. Server
    /// twin: `experiment_store._declared_reading_position`.
    static func declaredReadingPosition(
        _ declaration: String?, poolFromToken: Int?,
        extractionRendering: ExtractionRendering?
    ) throws -> ReadingPosition? {
        if let conflict = ReadingPosition.declarationConflict(
            declaration, poolFromToken: poolFromToken)
        {
            let (reason, repair) = splitRepair(conflict)
            throw ExperimentError.malformed(reason, repair: repair)
        }
        let position: ReadingPosition?
        do {
            position = try ReadingPosition.declared(declaration)
        } catch let error as ReadingPosition.DeclarationError {
            throw ExperimentError.malformed(error.reason, repair: error.repair)
        }
        guard let position else { return nil }
        // nil and an explicit `.raw` are the same condition — the one those
        // roles cannot resolve under.
        if extractionRendering?.isRaw ?? true,
            let refusal = ReadingPosition.templatedRenderingRefusal(position)
        {
            let (reason, repair) = splitRepair(refusal)
            throw ExperimentError.malformed(reason, repair: repair)
        }
        return position
    }

    /// Split a shared "<reason> — repair: <repair>" sentence into the two
    /// halves the CLI envelope carries separately. The sentence is the
    /// cross-engine text; the split is this engine's presentation of it.
    private static func splitRepair(_ message: String) -> (String, String) {
        guard let range = message.range(of: " — repair: ") else {
            return (message, "retype the declaration")
        }
        return (String(message[message.startIndex ..< range.lowerBound]),
                String(message[range.upperBound...]))
    }

    public static func attachConcept(
        _ concept: String,
        method: ExtractionMethod,
        poolFromToken: Int? = nil,
        corpusConcepts: [String] = [],
        reference: String? = nil,
        /// HOW the stimulus reaches the model. nil is the legacy raw
        /// rendering AND what an explicit `{"mode": "raw"}` canonicalizes to,
        /// so an undeclared attach writes the bytes it always did.
        extractionRendering: ExtractionRendering? = nil,
        /// WHERE in the stimulus the residual stream is read, as one of the
        /// cross-engine LABELS ("last content token", "content offset 2", …).
        /// nil keeps the recipe's default byte-identically; `poolFromToken` is
        /// the legacy spelling of one position and the two may not both be
        /// declared. Server twin: `experiment_store.attach(reading_position=)`.
        readingPosition: String? = nil,
        experimentName: String
    ) throws -> ExperimentManifest {
        let name = concept.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else {
            throw ExperimentError(reason: "concept name is empty")
        }
        guard method.isRecipeMethod else {
            // Same rule as the server's attach dispatcher: optvec is a
            // SOURCE method, never an attachable recipe; a pinned artifact
            // attaches through attachArtifact with the bytes as the recipe.
            throw ExperimentError(
                reason: "'\(method.rawValue)' is not an attachable recipe "
                    + "method — attach a vector ARTIFACT (Attach Artifact / "
                    + "attach-artifact), which pins the bytes instead of a "
                    + "stimulus recipe")
        }
        if let token = poolFromToken, token < 0 {
            throw ExperimentError(
                reason: "pool-from expects a token index ≥ 0 — got \(token)")
        }
        let declaredPosition = try declaredReadingPosition(
            readingPosition, poolFromToken: poolFromToken,
            extractionRendering: extractionRendering)
        return try updateDraft(name: experimentName) { manifest in
            if method == .emotionGrandMean {
                try attachGrandMeanConcepts(
                    [name],
                    corpusConcepts: corpusConcepts,
                    poolFromToken: poolFromToken,
                    extractionRendering: extractionRendering,
                    readingPosition: declaredPosition,
                    into: &manifest)
            } else if method == .designatedReference {
                // mean(concept stories) − mean(REFERENCE stories), both
                // pooled: the reference pins beside the concept, and the
                // pooled reading is the method's POLICY — token 50 unless
                // deliberately overridden — because a last-token read on
                // paragraph stories extracts closing-sentence content.
                let refName = (reference ?? "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                guard !refName.isEmpty else {
                    throw ExperimentError(
                        reason: "designatedReference needs a reference stories "
                            + "concept — the reference corpus is part of the recipe")
                }
                guard let conceptHash = storiesHash(for: name) else {
                    throw ExperimentError(
                        reason: "no stories.jsonl for concept '\(name)' under "
                            + "prompts/emotions/")
                }
                guard let refHash = storiesHash(for: refName) else {
                    throw ExperimentError(
                        reason: "no stories.jsonl for reference '\(refName)' under "
                            + "prompts/emotions/")
                }
                var options = ExtractionOptions(method: method)
                // A DECLARED position wins over the method's pool policy —
                // that is the point of declaring one.
                options.readingPosition =
                    declaredPosition ?? .meanFromToken(poolFromToken ?? 50)
                options.extractionRendering = extractionRendering
                manifest.concepts.removeAll { $0.name == name }
                var ref = makeConceptRef(
                    name: name, stimulusSetHash: conceptHash, options: options)
                ref.designatedReference = .init(name: refName, hash: refHash)
                manifest.concepts.append(ref)
            } else {
                let directory = VectorCatalog.conceptsDirectory.appending(component: name)
                let stimuli = try StimulusSet(directory: directory)
                var options = ExtractionOptions(method: method)
                if let declaredPosition {
                    options.readingPosition = declaredPosition
                } else if let token = poolFromToken {
                    options.readingPosition = .meanFromToken(token)
                }
                options.extractionRendering = extractionRendering
                manifest.concepts.removeAll { $0.name == name }
                manifest.concepts.append(
                    makeConceptRef(
                        name: name, stimulusSetHash: stimuli.hash, options: options))
            }
            // The corpus is a pinned input whenever it exists: it denominates
            // norm-unit alphas (same rule as the CLI attach).
            pinNeutralCorpus(into: &manifest)
        }
    }

    /// Pin an EXISTING vector artifact into a draft manifest as a concept
    /// (method `pinnedArtifact`; cross-engine contract key `vectorArtifact`).
    /// Swift mirror of the server's `experiment_store.attach_artifact`
    /// (commit af1af0e promised "Swift will mirror them" — this is the
    /// mirror), with one adaptation: the server refuses artifacts from a
    /// substrate other than ITSELF, because it is also the engine that will
    /// steer; here the engine that will steer is the WORKSPACE's declared
    /// compute substrate (`computeSubstrate`), so a python-hf OptVec
    /// artifact attaches cleanly in a cluster workspace and is refused in a
    /// local-MLX one.
    ///
    /// Every other attach form pins a RECIPE and lets each run re-derive the
    /// vector. Some legitimate directions have no such recipe — family-
    /// grand-mean centring, and OPTVEC directions (optimized by backprop
    /// against hashed datasets: no stimuli, no source concept, no
    /// validation.jsonl). Pinning the BYTES is then the honest firewall:
    /// this records the workspace-relative extension-less locator plus the
    /// SHA-256 of BOTH files, and verify/freeze re-check them against the
    /// bytes on disk. The pin must be one verify() could pass the moment it
    /// is written — attach never records a hash the very next verify would
    /// reject.
    @discardableResult
    /// The named repair for attaching a reader-derived vector that has not
    /// been through the residual-norm backfill.
    ///
    /// Not a defect of the artifact but a missing LIFECYCLE STEP, exactly as
    /// for an OptVec vector: a reader measures a task template's LAT token, not
    /// a neutral corpus, so its reading direction is born with no denominator
    /// and α in norm units would be meaningless. Cross-engine twin literal
    /// (server: `experiment_store.reader_derived_norm_backfill_refusal`).
    public static func readerDerivedNormBackfillRefusal(artifact rel: String) -> String {
        "vector artifact '\(rel)' is a RepE-reader-derived direction with no "
            + "residualNormSource — a reader measures a task template's LAT "
            + "token, not a neutral corpus, so its reading direction is BORN "
            + "without a denominator. Measure its residual norms on the pinned "
            + "neutral corpus first and attach the NEW artifact: α in norm units "
            + "is meaningless until the denominator is measured. "
            + ResidualNormConvention.measureNormsRepair
    }

    public static func attachArtifact(
        _ concept: String,
        artifact reference: String,
        sourceConcept: String? = nil,
        evalRun: String? = nil,
        experimentName: String
    ) throws -> ExperimentManifest {
        let name = concept.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else {
            throw ExperimentError(reason: "concept name is empty")
        }
        // Extension-less locator: accept either file's path and strip it.
        var trimmed = reference.trimmingCharacters(in: .whitespacesAndNewlines)
        for suffix in [".safetensors", ".json"] where trimmed.hasSuffix(suffix) {
            trimmed = String(trimmed.dropFirst(0).dropLast(suffix.count))
        }
        guard !trimmed.isEmpty else {
            throw ExperimentError(reason: "artifact path is empty")
        }
        // Resolve against the ACTIVE workspace root (test seam honoured),
        // then require the reference to come back workspace-relative — the
        // only shape that survives moving the workspace to another machine.
        let resolved = trimmed.hasPrefix("/")
            ? URL(filePath: trimmed).standardizedFileURL
            : workspaceRoot.appending(path: trimmed).standardizedFileURL
        let rel = workspaceRelativePath(resolved.path)
        guard !rel.hasPrefix("/"), !rel.hasPrefix("..") else {
            throw ExperimentError(
                reason: "artifact path '\(reference)' is outside the workspace "
                    + "— pinned inputs must be workspace-relative")
        }
        let tensorURL = resolved.appendingPathExtension("safetensors")
        let sidecarURL = resolved.appendingPathExtension("json")
        for url in [tensorURL, sidecarURL]
        where !FileManager.default.fileExists(atPath: url.path) {
            throw ExperimentError(
                reason: "no vector artifact at '\(rel)' — expected both "
                    + "\(rel).safetensors and \(rel).json (the extension-less "
                    + "path is the artifact locator)")
        }
        // Containment is REAL-path, not lexical (review finding 2026-08-10):
        // a symlink inside the workspace can point at bytes outside it while
        // the relative-path check above passes, and a copy of the workspace
        // would then silently lose the pinned bytes. Server twin: the
        // safe_paths.is_contained check in attach_artifact.
        let realRoot = workspaceRoot.resolvingSymlinksInPath().path
        for url in [tensorURL, sidecarURL] {
            let real = url.resolvingSymlinksInPath().path
            if real != realRoot, !real.hasPrefix(realRoot + "/") {
                throw ExperimentError(
                    reason: "vector artifact '\(rel)' resolves outside the "
                        + "workspace (symlink target \(real)) — a pinned "
                        + "input's bytes must live under the workspace root, "
                        + "or a copy of the workspace silently loses them. "
                        + "Move or copy the artifact into the workspace and "
                        + "re-attach")
            }
        }
        let sidecarData = try Data(contentsOf: sidecarURL)
        let sidecar: SteeringVectorSidecar
        let rawSidecar: [String: Any]
        do {
            sidecar = try JSONDecoder().decode(
                SteeringVectorSidecar.self, from: sidecarData)
            rawSidecar = try JSONSerialization.jsonObject(with: sidecarData)
                as? [String: Any] ?? [:]
        } catch let error as ExtractionRendering.DeclarationError {
            // The rendering block is the one part of a sidecar this engine
            // reads STRICTLY (see `ExtractionRendering.init(from:)`), so its
            // refusal is surfaced by name rather than buried in a decoder
            // dump: a stranger here means the artifact was stamped by an
            // engine that knows a parameter this one does not. Server twin:
            // the same refusal in `experiment_store.attach_artifact`.
            throw ExperimentError(
                reason: "vector artifact '\(rel)' records an "
                    + "extractionRendering this engine cannot read "
                    + "(\(error.message)) — re-attach on the engine that "
                    + "wrote it")
        } catch {
            throw ExperimentError(
                reason: "vector artifact sidecar '\(rel).json' is not readable "
                    + "as a sidecar: \(error)")
        }
        return try updateDraft(name: experimentName) { manifest in
            try attachArtifactPin(
                concept: name, rel: rel, tensorURL: tensorURL,
                sidecarData: sidecarData, sidecar: sidecar,
                rawSidecar: rawSidecar, sourceConcept: sourceConcept,
                evalRun: evalRun, into: &manifest)
        }
    }

    /// The refusal-heavy body of `attachArtifact`, split out so the checks
    /// read in the server's order (`attach_artifact`, af1af0e) and stay
    /// diffable against it.
    private static func attachArtifactPin(
        concept name: String, rel: String, tensorURL: URL,
        sidecarData: Data, sidecar: SteeringVectorSidecar,
        rawSidecar: [String: Any], sourceConcept: String?, evalRun: String?,
        into manifest: inout ExperimentManifest
    ) throws {
        if sidecar.modelID != manifest.modelID {
            throw ExperimentError(
                reason: "vector artifact '\(rel)' was extracted on model "
                    + "\(sidecar.modelID), not this study's "
                    + "\(manifest.modelID) — a direction does not transfer "
                    + "between models")
        }
        if let pinned = manifest.modelRevision, let recorded = sidecar.revision,
            recorded != pinned
        {
            throw ExperimentError(
                reason: "vector artifact '\(rel)' was extracted at revision "
                    + "\(recorded.prefix(12))…, not this study's pinned "
                    + "\(pinned.prefix(12))…")
        }
        let native = computeSubstrate
        if let substrate = sidecar.substrate, substrate != native {
            throw ExperimentError(
                reason: "vector artifact '\(rel)' was extracted on substrate "
                    + "'\(substrate)'; this workspace computes on '\(native)' "
                    + "— steering vectors do not transfer across engines")
        }
        guard let sourceMethodRaw = sidecar.extractionMethod,
            !sourceMethodRaw.isEmpty
        else {
            throw ExperimentError(
                reason: "vector artifact '\(rel)' records no extractionMethod "
                    + "— without it the study cannot know what its held-out "
                    + "validation MEANS (contrastive vs population)")
        }
        guard !sidecar.stimulusSetHash.isEmpty else {
            throw ExperimentError(
                reason: "vector artifact '\(rel)' records no stimulusSetHash "
                    + "— the direction's data provenance is unpinnable")
        }
        guard let normSource = sidecar.residualNormSource, !normSource.isEmpty
        else {
            if sourceMethodRaw == ExtractionMethod.optvec.rawValue {
                // Not a defect of the artifact but a missing LIFECYCLE STEP
                // (plan §6): the training driver deliberately writes no
                // norms, so the refusal names the verb that supplies them.
                throw ExperimentError(
                    reason: "vector artifact '\(rel)' is an OptVec vector "
                        + "with no residualNormSource — an optvec vector is "
                        + "BORN without one. Measure its residual norms on the "
                        + "pinned neutral corpus first and attach the NEW "
                        + "artifact: α in norm units is meaningless until the "
                        + "denominator is measured. "
                        + ResidualNormConvention.measureNormsRepair)
            }
            if sourceMethodRaw == ExtractionMethod.repeReaderLAT.rawValue {
                throw ExperimentError(
                    reason: Self.readerDerivedNormBackfillRefusal(artifact: rel))
            }
            throw ExperimentError(
                reason: "vector artifact '\(rel)' records no "
                    + "residualNormSource — its norm denominator (and so its "
                    + "recipe identity, which promotion matches on) cannot "
                    + "be proved. " + ResidualNormConvention.measureNormsRepair)
        }
        guard let method = ExtractionMethod(rawValue: sourceMethodRaw) else {
            throw ExperimentError(
                reason: "vector artifact '\(rel)' records extractionMethod "
                    + "'\(sourceMethodRaw)', which this engine does not know "
                    + "— it cannot resolve where the concept's held-out data "
                    + "lives")
        }
        if method.isPinnedArtifact {
            throw ExperimentError(
                reason: "vector artifact '\(rel)' is itself a materialized "
                    + "pinned artifact — pin the ORIGINAL it names in "
                    + "pinnedFrom, so the study cites the bytes' actual origin")
        }
        let requestedSource = (sourceConcept ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let dataConcept = requestedSource.isEmpty ? name : requestedSource
        var optvecBlock: [String: Any]?
        if !method.hasSourceConcept {
            // Three families invert (or sidestep) the pipeline and have no
            // source concept anywhere in them: an OptVec direction is
            // behavior → vector with no stimulus set, an imported Gemma
            // Scope SAE decoder row is a coordinate in a published
            // dictionary, and a RepE-reader-derived direction's data is the
            // READER's own dataset and held-out split (its reader is pinned
            // separately as a readerRef). Every data-side question below must
            // be SKIPPED rather than answered with an invention; the
            // artifact's own identity and the provenance that says where it
            // came from are not skipped. Server twin: the
            // `has_source_concept` branch of `attach_artifact`.
            if !requestedSource.isEmpty, requestedSource != name,
                let absence = method.sourceConceptAbsence
            {
                let kind = absence.kind
                let evidence = absence.evidence
                throw ExperimentError(
                    reason: "vector artifact '\(rel)' is \(kind), which has "
                        + "no source concept — '\(requestedSource)' names "
                        + "stimuli and a held-out validation.jsonl that play "
                        + "no part in it. Attach it under the study's own "
                        + "concept name; its evidence is \(evidence), not a "
                        + "concept's held-out set")
            }
        }
        if method.isOptvec {
            guard let block = rawSidecar["optvec"] as? [String: Any],
                !block.isEmpty
            else {
                throw ExperimentError(
                    reason: "vector artifact '\(rel)' declares "
                        + "extractionMethod 'optvec' but carries no 'optvec' "
                        + "provenance block — a stripped sidecar cannot say "
                        + "WHAT was optimized (objective, λs, datasets, seed, "
                        + "chosen checkpoint, training run), and an optvec "
                        + "vector with no recorded objective certifies "
                        + "nothing. Re-attach the artifact the training run "
                        + "wrote (or its norm-backfilled copy, which "
                        + "preserves the block verbatim)")
            }
            optvecBlock = block
        }
        // The lens, token, and conventions are what a lens direction IS: a
        // record whose provenance is missing, or does not hash to its own
        // identity, cannot say which direction a study would be citing.
        // Server twin: `jlens.provenance.problem` in `attach_artifact`.
        var jlensSource: [String: SidecarJSON]?
        if method.isJLensTokenDirection {
            if let trouble = JLensProvenance.problem(rawSidecar, artifact: rel) {
                throw ExperimentError(reason: trouble)
            }
            jlensSource = JLensProvenance.block(rawSidecar)
        }
        // A MIRRORED POLE declares its stimuli differently, and the difference
        // is the whole of external review round 8, finding 1.
        //
        // `PoleMirror` mints the opposite end of a contrastive direction and
        // carries the parent's `stimulusSetHash` VERBATIM, qualified by
        // `polesSwappedFromSource: true` — the honest stamp, because the
        // mirrored concept's stimuli are the same two files with the
        // positive/negative roles exchanged. But the hash is ORDER-SENSITIVE
        // (`sha256(positive ‖ negative)`), so the mirrored concept's own
        // directory hashes to something else entirely, and the equality check
        // below refused every mirrored artifact under its own concept: the
        // verb minted an artifact no study could cite.
        //
        // The fix is to compare the RIGHT CLAIM rather than to weaken any
        // hash. The sidecar's claim is "these are concept X's two files with
        // their roles swapped", so this concept's files are hashed in the
        // PARENT's order (negative ‖ positive) and compared to the inherited
        // hash. Nothing is loosened: a mirrored pole whose directory holds
        // different bytes, or the same bytes in the same order as the parent,
        // still refuses.
        let mirroredPole = sidecar.polesSwappedFromSource == true
            && method.hasSourceConcept && !method.usesStoryCorpus
        // The pin must be one verify() could pass the moment it is written.
        let live: String?
        let where_: String
        // For a mirrored pole this is the concept's OWN hash — what the
        // manifest pins and every later verify recomputes — while `live` above
        // carries the swapped-order hash the sidecar's claim is checked
        // against. For every other concept the two are the same value.
        var ownStimulusSetHash: String?
        if mirroredPole {
            let directory = VectorCatalog.conceptsDirectory
                .appending(component: dataConcept)
            let set = try? StimulusSet(directory: directory)
            live = set?.polesSwappedHash
            ownStimulusSetHash = set?.hash
            where_ = "prompts/concepts/\(dataConcept)/"
        } else if !method.hasSourceConcept {
            // The identity hash travels VERBATIM: nothing under prompts/
            // compares against it — for optvec the composite
            // "optvec:<sha256>" over the split files (pinned in the training
            // run), for a Gemma Scope import the
            // "gemmascope:<release>:<saeID>:<feature>" dictionary coordinate,
            // for a reader-derived vector the reader dataset's own hash.
            live = sidecar.stimulusSetHash
            where_ = method.sourceConceptAbsence?.hashReferent
                ?? "the artifact's own recorded identity"
        } else if method.usesStoryCorpus {
            live = storiesHash(for: dataConcept)
            where_ = "prompts/emotions/\(dataConcept)/stories.jsonl"
        } else {
            let directory = VectorCatalog.conceptsDirectory
                .appending(component: dataConcept)
            live = (try? StimulusSet(directory: directory))?.hash
            where_ = "prompts/concepts/\(dataConcept)/"
        }
        guard let liveHash = live else {
            let centring = rawSidecar["familyGrandMeanCentring"]
                as? [String: Any]
            let hint = (centring?["baseConcept"] as? String).map {
                " (the artifact names base concept '\($0)' — try attaching "
                    + "with source concept '\($0)')"
            } ?? ""
            throw ExperimentError(
                reason: "no stimulus data at \(where_) for concept "
                    + "'\(dataConcept)', so the study could never validate "
                    + "'\(name)' — pass the concept the artifact was derived "
                    + "from\(hint)")
        }
        if liveHash != sidecar.stimulusSetHash {
            if mirroredPole {
                throw ExperimentError(
                    reason: Self.mirroredPoleStimulusMismatch(
                        artifact: rel, where_: where_,
                        sourceConcept: rawSidecar["negatedFrom"]
                            .flatMap { ($0 as? [String: Any])?["concept"] as? String }
                            ?? "",
                        pinned: sidecar.stimulusSetHash, live: liveHash))
            }
            throw ExperimentError(
                reason: "vector artifact '\(rel)' was extracted from stimuli "
                    + "hashing \(sidecar.stimulusSetHash.prefix(12))…, but "
                    + "\(where_) now hashes \(liveHash.prefix(12))… — restore "
                    + "the bytes the artifact was built on, or pass the right "
                    + "source concept")
        }
        // Reading position: copied from the sidecar so held-out activations
        // are read where the vector was read; an unparseable label refuses
        // (verify compares the labels, and attach must not write a pin the
        // next verify rejects).
        var options = ExtractionOptions(method: .pinnedArtifact)
        if let recorded = sidecar.readingPosition {
            guard let position = ReadingPosition(label: recorded) else {
                throw ExperimentError(
                    reason: "vector artifact '\(rel)' records reading "
                        + "position '\(recorded)', which this engine cannot "
                        + "parse — re-attach on the engine that wrote it")
            }
            options.readingPosition = position
        }
        // The RENDERING travels with the position, for exactly the reason the
        // position does: verify compares the two canonically, so an artifact
        // extracted through the chat template must not attach into a manifest
        // that says raw. `stamp` is nil for a raw (or absent) recording, so a
        // legacy artifact still attaches to byte-identical manifest JSON.
        options.extractionRendering = sidecar.extractionRendering?.stamp
        var pin = ExperimentManifest.ConceptRef.VectorArtifactPin(
            path: rel,
            sha256TensorHash: sha256Hex(try Data(contentsOf: tensorURL)),
            sha256SidecarHash: sha256Hex(sidecarData),
            sourceMethod: sourceMethodRaw,
            sourceConcept: dataConcept,
            residualNormSource: normSource,
            normCorpusHash: sidecar.neutralCorpusHash,
            // The mirror linkage: the LIVE pin below is this concept's own
            // hash, and this is the parent hash the sidecar inherited, so the
            // manifest states both halves of the claim instead of leaving the
            // relation implicit in a sidecar nobody re-reads.
            polesSwappedFromSource: mirroredPole ? true : nil,
            sourceStimulusSetHash: mirroredPole ? sidecar.stimulusSetHash : nil)
        // A denominator taken from a stored residual-norm table says so, by
        // table name and identity; a lens direction carries its provenance.
        pin.normTable = sidecar.normTable
        pin.jlensSource = jlensSource.map { .object($0) }
        if let optvecBlock {
            // The optimization's own identity, copied so the manifest is
            // self-describing. Absent keys stay absent — never a guessed
            // reference.
            pin.optvecLayer = optvecBlock["layer"] as? Int
            pin.optvecTrainingRun = optvecBlock["runID"] as? String
            pin.optvecSeed = optvecBlock["seed"] as? Int
            if let recorded = evalRun ?? recordedOptvecEvalRun(optvecBlock) {
                // Evidence is not trusted by name (review finding
                // 2026-08-10): resolve the citation and check the eval run
                // certifies THIS artifact — mirror of the server's
                // `_verify_optvec_eval_run`.
                let verification = try verifyOptvecEvalRun(
                    recorded, tensorHash: pin.sha256TensorHash)
                pin.optvecEvalRun = recorded
                pin.optvecEvalRunVerified = verification.verified
                if !verification.verified {
                    pin.optvecEvalRunUnverifiedReason = verification.reason
                }
            }
        }
        // A source-concept-less concept (optvec, imported SAE feature) pins
        // validation EXPLICITLY NULL (never merely absent, which reads as a
        // legacy attach): there is no held-out validation.jsonl to pin, and
        // a file appearing later under this name would be unrelated to the
        // direction.
        let validationHash = !method.hasSourceConcept
            ? nil
            : conceptValidationHash(
                name: dataConcept, isPaired: !method.usesStoryCorpus)
        var ref = ExperimentManifest.ConceptRef(
            // A mirrored pole pins its OWN directory's hash as the live pin —
            // that is the value verify recomputes from prompts/concepts/ — and
            // the inherited parent hash travels in the artifact pin beside it.
            name: name,
            stimulusSetHash: ownStimulusSetHash ?? sidecar.stimulusSetHash,
            options: options, validationHash: validationHash,
            validationHashPinnedAbsent: validationHash == nil,
            vectorArtifact: pin)
        if method == .designatedReference {
            guard let reference = sidecar.designatedReference,
                let refName = reference["name"], !refName.isEmpty,
                let refHash = reference["hash"], !refHash.isEmpty
            else {
                throw ExperimentError(
                    reason: "vector artifact '\(rel)' is a designated-"
                        + "reference direction but records no "
                        + "designatedReference {name, hash} — the reference "
                        + "is part of what validation compares against")
            }
            let liveRef = storiesHash(for: refName)
            guard liveRef == refHash else {
                throw ExperimentError(
                    reason: "the artifact's reference '\(refName)' stories "
                        + "hash \(refHash.prefix(12))… does not match the "
                        + "bytes on disk (\((liveRef ?? "missing").prefix(12))…) "
                        + "— restore them before pinning the artifact")
            }
            ref.designatedReference = .init(name: refName, hash: refHash)
        }
        if method.isGrandMean {
            guard let population = sidecar.grandMeanPopulation,
                !population.isEmpty
            else {
                throw ExperimentError(
                    reason: "vector artifact '\(rel)' is a grand-mean "
                        + "direction but records no grandMeanPopulation — "
                        + "the population IS the comparison, so validation "
                        + "cannot be reproduced without it")
            }
            var members = manifest.grandMeanCorpus?.concepts ?? []
            var hashes = manifest.grandMeanCorpus?.hashes ?? [:]
            for (member, digest) in population.sorted(by: { $0.key < $1.key }) {
                let liveMember = storiesHash(for: member)
                guard liveMember == digest else {
                    throw ExperimentError(
                        reason: "grand-mean population member '\(member)' "
                            + "hashes \((liveMember ?? "missing").prefix(12))… "
                            + "on disk but \(digest.prefix(12))… in the "
                            + "artifact — restore the bytes the artifact was "
                            + "built on")
                }
                if !members.contains(member) { members.append(member) }
                hashes[member] = digest
            }
            manifest.grandMeanCorpus = ExperimentManifest.GrandMeanCorpus(
                concepts: members, hashes: hashes)
        }
        manifest.concepts.removeAll { $0.name == name }
        manifest.concepts.append(ref)
        pinNeutralCorpus(into: &manifest)
    }

    /// A mirrored pole whose concept directory does not hold the parent's two
    /// files with their roles swapped. Named once, because attach and verify
    /// both say it. Server twin:
    /// `experiment_store.mirrored_pole_stimulus_mismatch`.
    static func mirroredPoleStimulusMismatch(
        artifact: String, where_: String, sourceConcept: String,
        pinned: String, live: String
    ) -> String {
        let parent = sourceConcept.isEmpty
            ? "its source concept's"
            : "source concept '\(sourceConcept)''s"
        return "vector artifact '\(artifact)' is a MIRRORED pole "
            + "(polesSwappedFromSource) of stimuli hashing "
            + "\(pinned.prefix(12))…, so \(where_) must hold \(parent) two "
            + "files with their positive/negative roles SWAPPED — but hashing "
            + "them in the source's order gives \(live.prefix(12))…. Author "
            + "the mirrored concept's positive.jsonl from the source's "
            + "negative.jsonl and its negative.jsonl from the source's "
            + "positive.jsonl (byte for byte), or pass the right source concept"
    }

    /// An absolute path under the ACTIVE workspace root (test override
    /// honoured — `ArtifactIdentity.workspaceRelative` deliberately keys on
    /// the app-level `WorkspaceRoot`, which the `rootOverride` test seam
    /// does not move), made workspace-relative; anything else passes
    /// through unchanged. Symlinked roots (macOS `/var` → `/private/var`,
    /// which is exactly where test temp roots live) are handled the same
    /// way `ArtifactIdentity.canonical` handles them.
    static func workspaceRelativePath(_ reference: String) -> String {
        guard reference.hasPrefix("/") else { return reference }
        func tail(of path: String, under root: String) -> String? {
            let prefix = root.hasSuffix("/") ? root : root + "/"
            guard path.hasPrefix(prefix), path.count > prefix.count
            else { return nil }
            return String(path.dropFirst(prefix.count))
        }
        let root = workspaceRoot.standardizedFileURL
        let target = URL(filePath: reference).standardizedFileURL
        if let relative = tail(of: target.path, under: root.path) {
            return relative
        }
        let resolvedTarget = target.deletingLastPathComponent()
            .resolvingSymlinksInPath()
            .appending(component: target.lastPathComponent)
        if let relative = tail(
            of: resolvedTarget.path,
            under: root.resolvingSymlinksInPath().path)
        {
            return relative
        }
        return reference
    }

    /// The eval run an OptVec sidecar's provenance block already names, if
    /// any (server twin: `_recorded_optvec_eval_run` — same key vocabulary).
    static func recordedOptvecEvalRun(_ block: [String: Any]) -> String? {
        for key in ["evalRun", "evalRunID", "evalRunId", "evalRunDirectory"] {
            guard let value = block[key] else { continue }
            if let text = value as? String,
                !text.trimmingCharacters(in: .whitespaces).isEmpty
            {
                return text.trimmingCharacters(in: .whitespaces)
            }
            if let nested = value as? [String: Any] {
                for inner in ["runID", "runDirectory", "path"] {
                    if let text = nested[inner] as? String,
                        !text.trimmingCharacters(in: .whitespaces).isEmpty
                    {
                        return text.trimmingCharacters(in: .whitespaces)
                    }
                }
            }
        }
        return nil
    }

    /// Resolve a named OptVec eval run and check it certifies THIS artifact
    /// (server twin: `_verify_optvec_eval_run`, review finding 2026-08-10 —
    /// evidence must not be trusted by name). Throws on a reference that
    /// names no run directory (a typo'd citation is an input error) and on
    /// an eval.json that certifies a DIFFERENT tensor; returns unverified-
    /// with-reason for a run directory without a readable eval.json (a
    /// crashed or partially imported eval may legitimately complete later).
    static func verifyOptvecEvalRun(
        _ reference: String, tensorHash: String
    ) throws -> (verified: Bool, reason: String?) {
        var candidates: [URL] = []
        if reference.hasPrefix("/") {
            candidates.append(URL(filePath: reference))
        } else {
            candidates.append(workspaceRoot.appending(path: reference))
            let basename = URL(filePath: reference).lastPathComponent
            candidates.append(
                workspaceRoot.appending(components: "runs", basename))
        }
        var isDirectory: ObjCBool = false
        guard
            let runURL = candidates.first(where: {
                FileManager.default.fileExists(
                    atPath: $0.path, isDirectory: &isDirectory)
                    && isDirectory.boolValue
            })
        else {
            throw ExperimentError(
                reason: "OptVec eval run '\(reference)' names no run "
                    + "directory in this workspace — the eval evidence must "
                    + "exist where it is cited. Import the eval run (or fix "
                    + "the reference), then re-attach")
        }
        let evalURL = runURL.appending(component: "eval.json")
        guard FileManager.default.fileExists(atPath: evalURL.path) else {
            return (
                false,
                "run directory exists but has no eval.json (crashed or "
                    + "partially imported eval run)"
            )
        }
        let payload: [String: Any]
        do {
            payload = try JSONSerialization.jsonObject(
                with: Data(contentsOf: evalURL)) as? [String: Any] ?? [:]
        } catch {
            return (false, "eval.json is unreadable: \(error)")
        }
        guard
            let recorded = (payload["artifact"] as? [String: Any])?[
                "tensorSHA256"] as? String,
            !recorded.trimmingCharacters(in: .whitespaces).isEmpty
        else {
            return (
                false,
                "eval.json records no artifact.tensorSHA256 (pre-identity "
                    + "eval schema)"
            )
        }
        let cited = recorded.trimmingCharacters(in: .whitespaces).lowercased()
        guard cited == tensorHash.lowercased() else {
            throw ExperimentError(
                reason: "OptVec eval run '\(reference)' evaluated tensor "
                    + "\(cited.prefix(12))…, not this artifact's "
                    + "\(tensorHash.lowercased().prefix(12))… — it is "
                    + "evidence for a DIFFERENT direction. Name the eval run "
                    + "that read THIS artifact's test split (or run the eval "
                    + "verb on it first)")
        }
        return (true, nil)
    }

    /// Every DECLARATION in a manifest that reads a pinned concept BY NAME and
    /// would be left dangling if the pin went away, as `"<label> '<name>'"`
    /// strings in a fixed order. Empty means the pin can be removed without
    /// orphaning anything.
    ///
    /// The audit behind the list (every concept-name reference in the schema)
    /// and what is deliberately OUT of it:
    ///
    /// * `grandMeanCorpus.concepts` / `.hashes` — HANDLED, not gated:
    ///   `detachConcepts` drops the corpus when the last grand-mean target
    ///   leaves, and keeps a corpus wider than the remaining targets (the
    ///   population is part of the remaining vectors' recipe).
    /// * `concepts[].designatedReference.name` and
    ///   `concepts[].vectorArtifact.sourceConcept` — they name an on-disk DATA
    ///   concept (`prompts/emotions/<n>/stories.jsonl`,
    ///   `prompts/concepts/<n>/`), which need never be attached, so detaching
    ///   a pin cannot dangle them.
    /// * `validationControls[].concept` — a discriminant control is refused if
    ///   it IS a study concept, so it is never a dependent of one.
    /// * `readerRefs[].concept` — binds to a fitted reader ARTIFACT, checked
    ///   against that artifact's own concept, never against the pin list.
    /// * `conditions[].selection` and `variantConditions[].artifact.promotion`
    ///   embed a criterion copy whose `choicePromptsFiles` is concept-keyed —
    ///   but those are stamped PROVENANCE (what a past sweep selected on), and
    ///   the live reference in the same condition is its slot, which is the
    ///   first row below.
    ///
    /// Server twin: `experiment_store.concept_dependents` — the strings are
    /// the cross-engine contract, because the refusal built from them is.
    public static func conceptDependents(
        _ concept: String, in manifest: ExperimentManifest
    ) -> [String] {
        var found: [String] = []
        for condition in manifest.conditions
        where condition.slots.contains(where: { $0.concept == concept }) {
            found.append("condition '\(condition.name)'")
        }
        // The per-concept sweep instrument: one choice-prompt file per
        // attached concept, so a multi-concept sweep never scores one
        // concept's cells on another's items. Keyed BY concept — detaching
        // the key leaves an instrument pointing at nothing.
        if let objective = manifest.sweep?.selection?.objective {
            if objective.choicePromptsFiles?[concept] != nil {
                found.append(
                    "sweep selection instrument "
                        + "'sweep.selection.objective.choicePromptsFiles[\(concept)]'")
            }
            if objective.choicePromptsHashes?[concept] != nil {
                found.append(
                    "sweep selection instrument "
                        + "'sweep.selection.objective.choicePromptsHashes[\(concept)]'")
            }
        }
        for variant in manifest.variantConditions
        where variant.fromPromotion?.concept == concept {
            found.append("variant condition '\(variant.name)'")
        }
        if manifest.perturbationPolicy?.concept == concept {
            found.append("perturbation policy 'perturbationPolicy'")
        }
        return found
    }

    /// THE repair for a `conceptInUse` refusal, as runnable commands. Server
    /// twin: `experiment_store.concept_in_use_repair`.
    static func conceptInUseRepair(_ name: String) -> String {
        "remove or re-declare those conditions first: steerlab-cli "
            + "experiment declare-condition \(name) <condition> … (re-declare "
            + "onto a concept that stays), then steerlab-cli experiment detach "
            + "\(name) <concept>…"
    }

    /// THE repair for detaching a concept the manifest never pinned: read what
    /// IS pinned. Server twin: `experiment_store.concept_not_pinned_repair`.
    static func conceptNotPinnedRepair(_ name: String) -> String {
        "steerlab-cli experiment list  (result.experiments[].concepts names "
            + "what '\(name)' pins), then steerlab-cli experiment detach "
            + "\(name) <one of those>"
    }

    /// Removes pinned concepts from a DRAFT manifest — the inverse of
    /// `attachConcept`, and the reason the verb exists: before it, a pinned
    /// concept could not be removed or re-pointed HEADLESSLY, so a draft
    /// carried whatever it was first attached with and re-pointing one concept
    /// across many drafts was not expressible as a command.
    ///
    /// All-or-nothing: every named concept is checked against the whole
    /// manifest before anything is written, so a two-concept detach cannot
    /// land the first and refuse on the second, leaving a draft nobody asked
    /// for.
    ///
    /// Two typed refusals — a concept the manifest does not pin
    /// (`missingPrerequisite`, naming what IS pinned, because the commonest
    /// cause is a typo and the list is the answer) and a concept some
    /// DECLARATION still reads by name (`conceptInUse`, naming every
    /// dependent). Detaching over a dependent would leave a dangling
    /// reference that only the next `verify` finds, and a run in between would
    /// have measured a study nobody declared.
    ///
    /// When the last grand-mean target leaves, the pinned grand-mean corpus
    /// goes with it (nothing left to define); a corpus wider than the
    /// remaining targets is deliberately kept. Server twin:
    /// `experiment_store.detach`.
    @discardableResult
    public static func detachConcepts(
        _ concepts: [String], experimentName: String
    ) throws -> ExperimentManifest {
        let wanted = concepts.map {
            $0.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard !wanted.isEmpty, !wanted.contains(where: \.isEmpty) else {
            throw ExperimentError(
                reason: "detach needs at least one concept name — "
                    + "'\(experimentName)' keeps every pin it has")
        }
        // Declared intent (open-issues §8): detaching the last concept of a
        // condition-less draft legitimately lands on both-empty. It is a
        // researcher removing one named pin they authored, one call at a
        // time — not a document arriving from somewhere stale.
        return try updateDraft(name: experimentName, mayClearArms: true) { manifest in
            let pinned = manifest.concepts.map(\.name)
            for concept in wanted where !pinned.contains(concept) {
                throw ExperimentError.refusing(
                    .missingPrerequisite,
                    "concept '\(concept)' is not pinned to "
                        + "'\(experimentName)' — pinned: "
                        + (pinned.isEmpty
                            ? "(none)" : pinned.joined(separator: ", ")),
                    repair: conceptNotPinnedRepair(experimentName))
            }
            for concept in wanted {
                let dependents = conceptDependents(concept, in: manifest)
                guard dependents.isEmpty else {
                    throw ExperimentError.refusing(
                        .conceptInUse,
                        "concept '\(concept)' is still declared by "
                            + dependents.joined(separator: ", ")
                            + " — remove or re-declare those conditions first",
                        repair: conceptInUseRepair(experimentName))
                }
            }
            let removed = Set(wanted)
            manifest.concepts.removeAll { removed.contains($0.name) }
            if !manifest.concepts.contains(where: { $0.options.method.isGrandMean }) {
                manifest.grandMeanCorpus = nil
            }
        }
    }

    /// The one-concept spelling the Studies panel's detach button calls.
    @discardableResult
    public static func detachConcept(
        _ concept: String, experimentName: String
    ) throws -> ExperimentManifest {
        try detachConcepts([concept], experimentName: experimentName)
    }

    // MARK: - Run-directory lookup (App gap A11)

    /// Newest run directory the given task wrote for an experiment —
    /// `<stamp>-exp-<name>-<task>` with an optional `-N` collision suffix
    /// (`VectorCatalog.makeUniqueRunDirectory` naming). Used to report the
    /// artifact directory of tasks whose API predates returning one
    /// (`ExperimentTasks.extract` prints it but returns Void). Newest by
    /// `StudyRunName`'s order: the stamp, then the suffix as a number, so the
    /// tenth folder of a millisecond is newer than the second.
    public static func newestRunDirectory(
        experimentName: String, task: String
    ) -> URL? {
        guard
            let entries = try? FileManager.default.contentsOfDirectory(
                at: runsDirectory, includingPropertiesForKeys: nil)
        else { return nil }
        return StudyRunName.newestFirst(entries, study: experimentName, kinds: [task]).first
    }

    // MARK: - Native condition editing (App gap A4)

    /// Adds (or replaces, by name) a condition on a draft manifest, pinning
    /// the neutral corpus like the capture path does (norm denominator).
    @discardableResult
    public static func upsertCondition(
        _ condition: ExperimentManifest.Condition, experimentName: String
    ) throws -> ExperimentManifest {
        let name = condition.name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else {
            throw ExperimentError(reason: "condition name is empty")
        }
        return try updateDraft(name: experimentName) { manifest in
            for slot in condition.slots {
                guard manifest.concepts.contains(where: { $0.name == slot.concept })
                else {
                    throw ExperimentError(
                        reason: "condition '\(name)' references concept "
                            + "'\(slot.concept)', which is not attached to "
                            + "'\(experimentName)' — attach (pin) it first")
                }
            }
            // A steering slot at a layer its vector will not have, where
            // that depth is known, is refused where it is written. Server
            // twin: `experiment_store.declare_condition`.
            try ConditionSlotLayers.refuseDeclared(condition, in: manifest)
            manifest.conditions.removeAll { $0.name == name }
            manifest.conditions.append(condition)
            if !condition.slots.isEmpty {
                pinNeutralCorpus(into: &manifest)
            }
        }
    }

    @discardableResult
    public static func removeCondition(
        named name: String, experimentName: String
    ) throws -> ExperimentManifest {
        // Declared intent, same rule as `detachConcept` (open-issues §8).
        try updateDraft(name: experimentName, mayClearArms: true) { manifest in
            manifest.conditions.removeAll { $0.name == name }
        }
    }

    /// The negative-α counterpart (direction control, Step-5 item 2): same
    /// slots with every alpha negated, deterministic name `<name>-neg`.
    /// Pure — the scaffold and the one-click button share it.
    public static func signControlCondition(
        for condition: ExperimentManifest.Condition
    ) -> ExperimentManifest.Condition {
        var control = condition
        control.name = condition.name + "-neg"
        control.slots = condition.slots.map { slot in
            .init(concept: slot.concept, layer: slot.layer, alpha: -slot.alpha)
        }
        control.controlType = nil
        control.selection = nil
        return control
    }

    /// The matched-norm random control (coherence control, Step-5 item 4):
    /// same slots/alphas, `controlType: randomMatchedNorm` — the run loop
    /// substitutes a deterministic random direction of the SAME norm per
    /// slot. Deterministic name `<name>-random`. Pure.
    public static func matchedNormRandomCondition(
        for condition: ExperimentManifest.Condition
    ) -> ExperimentManifest.Condition {
        var control = condition
        control.name = condition.name + "-random"
        control.controlType = "randomMatchedNorm"
        control.selection = nil
        return control
    }

    /// The ABLATION control: same slots and λ, `controlType:
    /// randomDirectionAblation` — the run loop removes a deterministic random
    /// DIRECTION instead of the concept's. Deterministic name
    /// `<name>-random`. Pure.
    ///
    /// Norm-matching, the steering control's whole mechanism, means nothing
    /// here: a projection removes whatever the residual stream contains along
    /// the direction, so scaling the direction changes nothing at all. The
    /// question an ablation raises is different — is the effect specific to
    /// THIS direction, or does removing any rank-1 subspace of the residual
    /// stream produce it? — and this is the condition that answers it.
    public static func randomDirectionAblationCondition(
        for condition: ExperimentManifest.Condition
    ) -> ExperimentManifest.Condition {
        var control = condition
        control.name = condition.name + "-random"
        control.controlType = "randomDirectionAblation"
        control.selection = nil
        return control
    }

    /// The right random control for a condition, by what the condition does.
    /// Callers should not have to know the vocabulary; attaching a
    /// matched-norm control to an ablation would silently produce a cell that
    /// ablates the CONCEPT (the substitution never fires) and therefore
    /// duplicates the treatment.
    public static func randomControlCondition(
        for condition: ExperimentManifest.Condition
    ) -> ExperimentManifest.Condition {
        condition.slots.contains(where: { $0.effectiveMode == .ablate })
            ? randomDirectionAblationCondition(for: condition)
            : matchedNormRandomCondition(for: condition)
    }

    /// Whether a condition counts as a TREATMENT for scaffolding: it steers
    /// (has slots), is not itself a control cell, and pushes INTO the
    /// concept (all alphas positive — a negative-α condition is already a
    /// direction control).
    static func isTreatmentCondition(
        _ condition: ExperimentManifest.Condition
    ) -> Bool {
        !condition.slots.isEmpty
            && condition.controlType == nil
            && condition.slots.allSatisfy { $0.alpha > 0 }
            && !condition.name.hasSuffix("-neg")
    }

    public struct ControlMatrixScaffold: Sendable, Equatable {
        /// Conditions the scaffold added, in order.
        public var added: [String]
        /// Deterministically-named controls that already existed (idempotence:
        /// the scaffold never duplicates or overwrites).
        public var skipped: [String]
        /// The Step-5 pieces no scaffold can author — data decisions that
        /// stay with the researcher.
        public var notes: [String]
    }

    /// One-click Step-5 control-matrix scaffold over a draft's TREATMENT
    /// conditions: ensures an explicit no-steer baseline, a negative-α
    /// counterpart per treatment, and a matched-norm random control per
    /// treatment. Idempotent — existing conditions (by name) are never
    /// touched — and honest about what remains manual (the sympathy
    /// positive-control concept, the capability battery pin).
    @discardableResult
    public static func scaffoldControlMatrix(
        experimentName: String
    ) throws -> ControlMatrixScaffold {
        var added: [String] = []
        var skipped: [String] = []
        var notes: [String] = []
        let updated = try updateDraft(name: experimentName) { manifest in
            let treatments = manifest.conditions.filter(isTreatmentCondition)
            guard !treatments.isEmpty else {
                throw ExperimentError(
                    reason: "no treatment conditions to scaffold controls for — "
                        + "add at least one positive-α vector condition first")
            }
            func ensure(_ candidate: ExperimentManifest.Condition) {
                if manifest.conditions.contains(where: { $0.name == candidate.name }) {
                    skipped.append(candidate.name)
                } else {
                    manifest.conditions.append(candidate)
                    added.append(candidate.name)
                }
            }
            // Step-5 item 1: an explicit named baseline (any no-slot
            // condition counts — do not force the name).
            if let existing = manifest.conditions.first(where: { $0.slots.isEmpty }) {
                skipped.append(existing.name)
            } else {
                ensure(.init(name: "baseline", slots: []))
            }
            for treatment in treatments {
                ensure(signControlCondition(for: treatment))  // item 2
                ensure(randomControlCondition(for: treatment))  // item 4
            }
        }
        // Items the scaffold CANNOT author — say so instead of pretending.
        notes.append(
            "manual: the relevant-concept POSITIVE control (e.g. sympathy) is "
                + "its own concept + condition — author its stimuli and attach it")
        notes.append(
            "manual: ≥2 positive alphas per treatment (dose-response) — add "
                + "further vector conditions at other alphas")
        if updated.capabilityBatteryFile == nil {
            notes.append(
                "manual: pin a capability battery so every condition is "
                    + "battery-scored inside run (Step-5 item 5)")
        }
        return ControlMatrixScaffold(added: added, skipped: skipped, notes: notes)
    }

    // MARK: - Draft delete (App gap A12)

    /// Moves a DRAFT experiment's directory to a `.trash-<timestamp>` sibling
    /// under experiments/ — never a destructive delete, and never for frozen
    /// or completed studies (immutability). The trashed directory is nested
    /// (`experiments/.trash-<ts>/<name>/…`) so `list()`/`load(name:)` can
    /// never resolve it as a live experiment.
    @discardableResult
    public static func moveDraftToTrash(name: String) throws -> URL {
        let manifest = try load(name: name)
        guard manifest.status == .draft else {
            throw ExperimentError(
                reason: "experiment '\(name)' is \(manifest.status.rawValue) — "
                    + "frozen/completed studies are immutable and cannot be "
                    + "deleted; duplicate to iterate")
        }
        let stamp = ISO8601DateFormatter().string(from: Date())
            .replacingOccurrences(of: ":", with: "")
        let trashRoot = directory.appending(component: ".trash-\(stamp)")
        try FileManager.default.createDirectory(
            at: trashRoot, withIntermediateDirectories: true)
        var destination = trashRoot.appending(component: name)
        var counter = 2
        while FileManager.default.fileExists(atPath: destination.path) {
            destination = trashRoot.appending(component: "\(name)-\(counter)")
            counter += 1
        }
        try FileManager.default.moveItem(
            at: directory.appending(component: name), to: destination)
        return destination
    }

    // MARK: - Study naming: canonical rename + hash-exempt display label

    /// The display-label sidecar, one plain-text line in the study directory.
    ///
    /// It lives OUTSIDE `experiment.json` on purpose: `name` participates in
    /// the manifest content hash on both engines, so writing a new name into
    /// a frozen manifest would change its epoch — every completed run's
    /// stamped experiment hash would mismatch, `evaluate`/`analyze` would
    /// refuse the study's own runs, and `verify()` would report the frozen
    /// manifest as drifted. A sidecar cannot perturb the hash, is not on the
    /// pin surface (`pinnedInputEntries` enumerates declared inputs plus
    /// `pinned/` — never the study directory itself), and so is neither
    /// git-gated at freeze nor packed into a run bundle. It is workspace
    /// presentation data, not evidence.
    public static let displayLabelFileName = "display-label.txt"

    static func displayLabelURL(name: String) -> URL {
        directory.appending(components: name, displayLabelFileName)
    }

    /// This study's researcher-facing label, or nil when none is set. Never
    /// throws: a missing or unreadable sidecar simply means "no label".
    public static func displayLabel(name: String) -> String? {
        guard let data = try? Data(contentsOf: displayLabelURL(name: name)) else {
            return nil
        }
        let text = normalizedDisplayLabel(String(decoding: data, as: UTF8.self))
        return text.isEmpty ? nil : text
    }

    /// What to show for this study: the label when set, the canonical name
    /// otherwise. The canonical name stays the identity everywhere else —
    /// directory, run stamps, CLI arguments.
    public static func displayName(_ manifest: ExperimentManifest) -> String {
        displayLabel(name: manifest.name) ?? manifest.name
    }

    /// Labels for a whole list, read once (the app renders study pickers
    /// every frame; disk reads belong in a refresh, not a view body).
    public static func displayLabels(_ manifests: [ExperimentManifest]) -> [String: String] {
        var out: [String: String] = [:]
        for manifest in manifests {
            if let label = displayLabel(name: manifest.name) { out[manifest.name] = label }
        }
        return out
    }

    /// A label is one line of free text — newlines and surrounding
    /// whitespace collapse, because it renders in single-line pickers.
    static func normalizedDisplayLabel(_ raw: String) -> String {
        raw.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
            .joined(separator: " ")
            .trimmingCharacters(in: .whitespaces)
    }

    /// Sets or clears the display label. Allowed at EVERY status: the label
    /// is not manifest content, so it changes nothing the firewall protects.
    /// Empty (or nil) clears it, removing the sidecar.
    public static func setDisplayLabel(_ label: String?, experimentName: String) throws {
        // Load, so labelling a name that is not a study refuses instead of
        // creating a stray directory.
        _ = try load(name: experimentName)
        let normalized = normalizedDisplayLabel(label ?? "")
        let url = displayLabelURL(name: experimentName)
        guard !normalized.isEmpty else {
            if FileManager.default.fileExists(atPath: url.path) {
                try FileManager.default.removeItem(at: url)
            }
            return
        }
        guard let data = (normalized + "\n").data(using: .utf8) else {
            throw ExperimentError(reason: "display label is not valid UTF-8")
        }
        try data.write(to: url)
    }

    /// The directory name a typed rename resolves to. Surrounding
    /// whitespace is trimmed BEFORE sanitizing, because the sanitizer maps
    /// spaces to hyphens and a pasted " my-study " would otherwise become
    /// "-my-study-"; interior spaces still hyphenate, which is the
    /// intended convention. Callers use this to tell "no change" from a real
    /// rename without duplicating the rule.
    public static func resolvedRenameTarget(_ raw: String) -> String {
        sanitizedExperimentName(raw.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    /// What a rename did, so the caller can tell the researcher the part
    /// that is not obvious: existing runs keep the OLD name.
    public struct RenameOutcome: Sendable, Equatable {
        public let oldName: String
        public let newName: String
        /// Run directories whose manifest snapshot stamps the old name.
        /// They are immutable and are never touched — after the rename they
        /// no longer list under this study.
        public let runsKeepingOldName: Int

        /// The sentence the UI shows when runs were left behind, or nil.
        public var runsNote: String? {
            guard runsKeepingOldName > 0 else { return nil }
            let plural = runsKeepingOldName == 1 ? "run" : "runs"
            return "\(runsKeepingOldName) existing \(plural) still stamp "
                + "'\(oldName)' — runs are immutable and were not touched, so "
                + "they no longer list under '\(newName)'"
        }
    }

    /// How many run directories stamp this experiment name in their manifest
    /// snapshot — the same association `StudyResultStore.list` reads.
    public static func runsStamped(experimentName: String) -> Int {
        let fm = FileManager.default
        guard
            let entries = try? fm.contentsOfDirectory(
                at: runsDirectory, includingPropertiesForKeys: [.isDirectoryKey])
        else { return 0 }
        return entries.filter { url in
            guard
                let data = try? Data(contentsOf: url.appending(component: "experiment.json")),
                let manifest = try? JSONDecoder().decode(ExperimentManifest.self, from: data)
            else { return false }
            return manifest.name == experimentName
        }.count
    }

    /// Renames a DRAFT: the whole directory moves (`pinned/` snapshots, the
    /// display-label sidecar, everything inside travels with it) and the
    /// manifest's `name` is rewritten.
    ///
    /// Draft-only is a firewall requirement, not a policy preference: `name`
    /// is hashed into the manifest content hash, so renaming a frozen study
    /// would re-epoch it and orphan the runs that stamped the old hash. Use
    /// `setDisplayLabel(_:experimentName:)` for those — a label is hash-exempt and
    /// works at every status.
    ///
    /// Name safety follows the one existing rule
    /// (`sanitizedExperimentName`): the candidate is sanitized down to
    /// lowercase letters/digits/hyphens — path separators, dots and
    /// traversal sequences cannot survive it — and an empty result refuses,
    /// exactly as `create` does.
    @discardableResult
    public static func rename(
        experimentName oldName: String, to newName: String,
        reviewed: DraftAuthoringSnapshot? = nil
    ) throws -> RenameOutcome {
        let root = reviewed?.workspaceRoot ?? workspaceRoot
        let storage = ExperimentRepository(workspaceRoot: root)
        let target = resolvedRenameTarget(newName)
        guard target.contains(where: { $0.isLetter || $0.isNumber }) else {
            throw ExperimentError(reason: "empty name — a study name needs at least one letter or digit")
        }
        _ = try storage.snapshot(name: oldName) // Validate the source path component before locking.
        if let reviewed, reviewed.manifest.name != oldName {
            throw ExperimentError(reason: "rename review identifies another study")
        }
        let sourceURL = storage.manifestURL(oldName)
        let destinationURL = storage.manifestURL(target)
        let ordered = try [sourceURL, destinationURL].sorted {
            try ManifestFileTransaction.canonicalPath($0) < ManifestFileTransaction.canonicalPath($1)
        }
        return try ManifestFileTransaction.withLock(manifestURL: ordered[0], workspaceRoot: root) {
            try ManifestFileTransaction.withLock(manifestURL: ordered[1], workspaceRoot: root) {
                if let reviewed {
                    try ManifestFileTransaction.requireCurrent(.sha256(reviewed.file.sha256), at: sourceURL)
                }
                let manifest = try storage.load(name: oldName)
                guard manifest.status == .draft else {
                    // Typed (statusImmutable) so the app can offer Duplicate and
                    // a command line gets a runnable repair; the reason is unchanged.
                    throw ExperimentError.refusing(
                        .statusImmutable,
                        "experiment '\(oldName)' is \(manifest.status.rawValue) — its name is stamped into run provenance; set a display label instead, or duplicate to iterate",
                        repair: ManifestMutationPolicy.duplicateToIterateRepair(oldName))
                }
                guard target != oldName else {
                    return RenameOutcome(oldName: oldName, newName: oldName, runsKeepingOldName: 0)
                }
                let source = storage.directory.appending(component: oldName)
                let destination = storage.directory.appending(component: target)
                guard !FileManager.default.fileExists(atPath: destination.path) else {
                    throw ExperimentError(reason: "experiment '\(target)' already exists")
                }
                // Run provenance is counted and reported, never rewritten.
                guard root.standardizedFileURL == workspaceRoot.standardizedFileURL else {
                    throw ExperimentError.refusing(.staleManifest, "The rename workspace changed.",
                        repair: "Return to the reviewed workspace before renaming.")
                }
                let stranded = runsStamped(experimentName: oldName)
                try FileManager.default.moveItem(at: source, to: destination)
                do {
                    var renamed = manifest
                    renamed.name = target
                    try save(renamed, workspaceRoot: root)
                } catch {
                    do { try FileManager.default.moveItem(at: destination, to: source) }
                    catch let rollback {
                        throw ExperimentError(reason: "Rename publication failed and restoration failed: \(rollback). Inspect '\(target)' before retrying.")
                    }
                    throw error
                }
                return RenameOutcome(oldName: oldName, newName: target, runsKeepingOldName: stranded)
            }
        }
    }

    /// A study name not yet taken: `base`, else `base-2`, `base-3`, … (the
    /// same suffix shape `duplicate` produces, so a workspace reads
    /// consistently).
    public static func unusedExperimentName(base: String) -> String {
        let sanitized = sanitizedExperimentName(base)
        guard !sanitized.isEmpty else { return sanitized }
        var candidate = sanitized
        var counter = 1
        while (try? load(name: candidate)) != nil
            || FileManager.default.fileExists(
                atPath: directory.appending(component: candidate).path)
        {
            counter += 1
            candidate = "\(sanitized)-\(counter)"
        }
        return candidate
    }

    /// The placeholder a one-click New Study starts from — readable and
    /// unique, meant to be renamed immediately.
    public static func placeholderStudyName(date: Date = Date()) -> String {
        let formatter = DateFormatter()
        formatter.calendar = Calendar(identifier: .gregorian)
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone.current
        formatter.dateFormat = "yyyy-MM-dd"
        return unusedExperimentName(base: "new-study-\(formatter.string(from: date))")
    }

    // MARK: - Verification & freeze

    /// Checks every pinned input against reality. Empty result = sound.
    /// Coherence-gate wording (2026-07-22 incident: a frozen study whose
    /// pipeline declared evaluate carried no `evaluation` block and died at
    /// the evaluate stage after generation). Cross-engine identical string —
    /// server twin: `manifest.EVALUATE_WITHOUT_JUDGING_MESSAGE`.
    public static let evaluateWithoutJudgingViolation =
        "the pipeline declares evaluate but the study declares no paired "
        + "judging — pin at least one judge and a rubric, or remove evaluate "
        + "from the pipeline"

    /// The paired-judge evaluation this manifest EFFECTIVELY declares
    /// (2026-07-22 incident: the app's rubric-FILE + judges path pinned
    /// `judges` and `judgeRubricFile` but never wrote an `evaluation`
    /// block, so the engines refused a frozen study at evaluate).
    ///
    /// Resolution rule (cross-engine, server twin
    /// `Manifest.effective_evaluation`): an explicit `evaluation` block
    /// always wins (`source == "manifest"`, unchanged semantics — including
    /// an explicit `kind: none`). With no block, at least one pinned judge
    /// PLUS a pinned `judgeRubricFile` ARE a paired-judge declaration: the
    /// spec is synthesized at the documented defaults (kind pairedJudge;
    /// judgeModel/judgePrompt empty — the panel carries the judges and the
    /// pinned file carries the rubric text, hash-verified at read time; no
    /// structured fields) and `source == "pinnedRubric"`. nil = no judging
    /// declared.
    public static func effectiveEvaluation(
        _ manifest: ExperimentManifest
    ) -> (spec: ExperimentManifest.EvaluationSpec, source: String)? {
        if let evaluation = manifest.evaluation {
            return (evaluation, "manifest")
        }
        let rubricFile = (manifest.judgeRubricFile ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if !(manifest.judges ?? []).isEmpty, !rubricFile.isEmpty {
            return (
                ExperimentManifest.EvaluationSpec(
                    kind: .pairedJudge, judgeModel: "", judgePrompt: "",
                    structuredPrompt: nil),
                "pinnedRubric"
            )
        }
        return nil
    }

    /// The PURE half of the server's `_check_jlens_readout`, mirrored so the
    /// freeze firewall does not diverge across engines.
    ///
    /// `data check` grew J-lens coverage first, but that is a UI checklist —
    /// freeze runs through `verify()`, so a Swift/CLI freeze could still
    /// accept a readout with no `qualificationID`, one that records nothing,
    /// or one attached to a choice-only plan, and only the server would refuse
    /// it later (external review round 4). Same defect shape as the rest of
    /// this program: mechanism implemented, enforcement one boundary short.
    ///
    /// Deliberately structural only. Resolving the lens, checking its tier,
    /// and matching a qualification against the runtime all need the lens
    /// store and a loaded model, which are SERVER-ONLY by hard requirement —
    /// this engine renders lens artifacts and never produces or resolves them.
    /// Those checks stay server-side; what is mirrored is everything decidable
    /// from the manifest alone.
    public static func jlensReadoutViolations(
        _ manifest: ExperimentManifest
    ) -> [String] {
        guard let declared = manifest.jlensReadout else { return [] }
        guard case .object(let block) = declared else {
            // Present but not an object. Returning no violations let a
            // malformed block through this engine entirely, and the server
            // then assumed a dictionary (external review round 5).
            return ["jlensReadout is present but is not an object — a readout "
                        + "block is a JSON object of pinned declarations"]
        }
        var violations: [String] = []

        func text(_ key: String) -> String? {
            if case .string(let value)? = block[key], !value.isEmpty { return value }
            return nil
        }
        func nonEmptyArray(_ key: String) -> Bool {
            if case .array(let values)? = block[key] { return !values.isEmpty }
            return false
        }

        var missing: [String] = []
        for key in ["lensID", "lensSHA256", "configHash", "tokenizerHash",
                    "qualificationID"] where text(key) == nil {
            missing.append(key)
        }
        if !nonEmptyArray("layers") { missing.append("layers") }
        if !missing.isEmpty {
            violations.append(
                "jlensReadout is missing \(missing.joined(separator: ", ")) — "
                    + "a readout that is not fully pinned cannot be reproduced, "
                    + "and qualificationID names the exact acceptance the study "
                    + "rests on")
        }

        let records = nonEmptyArray("watchlist") || {
            if case .number(let k)? = block["topK"] { return k > 0 }
            return false
        }()
        if !records {
            violations.append(
                "jlensReadout declares neither a token watchlist nor a top-k "
                    + "width, so it would record nothing")
        }

        // The readout observes the GENERATION path. A deterministic
        // choice/logprob study runs none, so an armed readout there records
        // nothing and closes with an empty trace.
        if !ExecutionPlan.resolve(instruments: manifest.outcomeInstruments).generatesSampledText {
            violations.append(
                "jlensReadout is declared but this study's outcome instruments "
                    + "generate no sampled text — the readout observes the "
                    + "generation path, so it would record nothing")
        }
        return violations
    }

    public static func verify(_ manifest: ExperimentManifest) -> [String] {
        var violations: [String] = ProbeMeasurements.violations(manifest.probeMeasurements, root: workspaceRoot)
        // F2: pins are checked for the study kind that USES them. A panel
        // study may CARRY a readout block from before a kind switch and never
        // arms one, so validating it would refuse a legal manifest over an
        // instrument that cannot run (round-12 sweep).
        if manifest.studyKind == .modelOutput {
            violations += jlensReadoutViolations(manifest)
        }
        // Condition names are a CROSS-ENGINE record-identity contract — both
        // engines' `record_key` leads with them — so the uniqueness invariant
        // belongs on both (external review round 11). Checked against the
        // conditions a run EXECUTES: the baseline is implicit and in no
        // declared collection, and carried-but-inert configuration is
        // declared but never runs.
        var conditionNameCounts: [String: Int] = [:]
        for name in ExperimentTasks.effectiveConditionNames(for: manifest)
        where !name.isEmpty {
            conditionNameCounts[name, default: 0] += 1
        }
        let duplicateNames = conditionNameCounts.filter { $0.value > 1 }
            .keys.sorted()
        if !duplicateNames.isEmpty {
            violations.append(
                "duplicate condition name(s) \(duplicateNames) among the "
                    + "conditions this study EXECUTES — condition names are record "
                    + "identity (resume keys, shard ownership, merge completeness "
                    + "all lead with them), so two cannot be told apart in the "
                    + "outputs; rename one. Note the baseline condition is "
                    + "implicit and always executes")
        }
        if manifest.studyKind == .multiAgent {
            if let path = manifest.multiAgentScenarioPath,
                let pinned = manifest.multiAgentScenarioHash
            {
                let url = resolveProjectPath(path)
                if let hash = try? MultiAgentScenarioStore.hash(url), hash != pinned {
                    violations.append(
                        "multi-agent scenario changed since pinning "
                            + "(have \(hash.prefix(12))…, pinned \(pinned.prefix(12))…)")
                } else if (try? MultiAgentScenarioStore.hash(url)) == nil {
                    violations.append("multi-agent scenario missing (\(path))")
                }
            } else {
                violations.append("multi-agent study needs a pinned scenario")
            }
        } else if manifest.concepts.isEmpty && manifest.variantConditions.isEmpty,
            saeLatentConditionCount(manifest) == 0,
            !isBaselineOnlyStudy(manifest)
        {
            // An SAE latent arm is attached: the server executes it, and a
            // latent-only study is legal (`latentArmsNotExecutableProblem`
            // refuses only this engine's run). A study DECLARED baseline-only
            // has one arm, the unmodified base model (public issue #4;
            // `isBaselineOnlyStudy`). An undeclared or concept-study draft
            // with nothing attached is still the empty study. Server twin:
            // `Manifest.verify`.
            violations.append("no concepts or variants attached")
        }
        // A study of the baseline alone measures its task prompts and nothing
        // else, so they must be pinned: without them it froze cleanly and its
        // run refused, by which time the repair was a duplicate. Server twin:
        // `Manifest.verify`.
        if isBaselineOnlyStudy(manifest),
            (manifest.taskPromptsFile ?? "").isEmpty || (manifest.taskPromptsHash ?? "").isEmpty
        {
            violations.append(VerificationRefusal.baselineOnlyUnpinnedPromptsViolation)
        }
        violations += studyTypeContractViolations(manifest)
        // F2 (2026-07-19): pins are checked for the study kind that
        // USES them. A multi-agent study CARRIES model-output
        // configuration untouched (the type picker's never-delete
        // promise) but does not run it, so its pins neither block
        // verification nor enter packaging; the carried state surfaces
        // as a freeze advisory instead.
        if manifest.studyKind == .modelOutput {
            violations += modelOutputPinViolations(manifest)
        }
        // Reasoning-style taxonomy pin: the taxonomy IS a measurement
        // instrument, so drift or disappearance after pinning is a violation
        // exactly like markers drift; a half-pin certifies nothing. Absent
        // (both keys nil) = no reasoning-style scoring, no violation.
        if let path = manifest.reasoningStyleTaxonomyPath {
            if let pinned = manifest.reasoningStyleTaxonomyHash {
                if let data = try? Data(contentsOf: resolveProjectPath(path)) {
                    let live = sha256Hex(data)
                    if live != pinned {
                        violations.append(
                            "reasoning-style taxonomy changed since pinning "
                                + "(have \(live.prefix(12))…, pinned \(pinned.prefix(12))…)")
                    }
                } else {
                    violations.append(
                        "pinned reasoning-style taxonomy missing (\(path))")
                }
            } else {
                violations.append(
                    "reasoning-style taxonomy pin is incomplete — "
                        + "reasoningStyleTaxonomyPath and reasoningStyleTaxonomyHash "
                        + "must both be set")
            }
        } else if manifest.reasoningStyleTaxonomyHash != nil {
            violations.append(
                "reasoningStyleTaxonomyHash pinned without a path — an "
                    + "unresolvable pin certifies nothing")
        }
        // SAE candidate roster: same contract as the taxonomy pin above. The
        // roster fixes WHICH features a study may seat before behaviour is
        // measured, so drift or disappearance after pinning is a violation,
        // and a half-pin certifies nothing. ABSENT = no roster, no violation.
        violations += saeCandidatesPinViolations(manifest.saeCandidates)
        // Pipeline block (chain runner, stage 5): the chain is preregistered
        // DATA, so a malformed declaration is a verify violation on THIS
        // engine too — not a refusal discovered at first cluster submission.
        let pipelineViolations = pipelineBlockViolations(manifest.pipeline)
        violations += pipelineViolations
        // Coherence gate (2026-07-22 incident): a chain declaring 'evaluate'
        // with no effective paired-judge declaration is a GUARANTEED runtime
        // failure after generation — a verify violation here, never a
        // surprise at the evaluate stage. Judges + a pinned rubric file
        // COUNT as the declaration (both engines synthesize the spec from
        // those pins), so only manifests that could never have produced a
        // judged report trip. A malformed pipeline block already has its own
        // violations above; the stage list is only read once it parses.
        if manifest.pipeline != nil, pipelineViolations.isEmpty,
            let draft = PipelineDraft.parse(manifest.pipeline),
            draft.stages.contains("evaluate"),
            effectiveEvaluation(manifest)?.spec.kind != .pairedJudge
        {
            violations.append(evaluateWithoutJudgingViolation)
        }
        // Human-baseline table drift (when pinned) — the alien-residual R is
        // only meaningful against the exact table the study froze.
        if let baseline = manifest.humanBaseline {
            let url = resolveProjectPath(baseline.path)
            if let data = try? Data(contentsOf: url) {
                let hash = SHA256.hash(data: data)
                    .map { String(format: "%02x", $0) }.joined()
                if hash != baseline.hash {
                    violations.append(
                        "human baseline '\(baseline.path)' changed since pinning "
                            + "(have \(hash.prefix(12))…, pinned \(baseline.hash.prefix(12))…)")
                } else if let problem =
                    PinShapeValidation.humanBaselineShapeProblem(
                        data, file: baseline.path)
                {
                    // Shape check ONLY when the hash matches (drift is
                    // already reported above): a present-but-malformed
                    // baseline would otherwise pass verify and die at
                    // analyze. Same checker as the pin — verify is the
                    // backstop for files that entered without it.
                    violations.append(problem)
                }
            } else {
                violations.append("human baseline missing (\(baseline.path))")
            }
        }
        // Judge rubric pin: a judge-evaluated study's rubric is a pinned
        // input like any other — drift or a half-pin is a violation.
        if let file = manifest.judgeRubricFile, let pinned = manifest.judgeRubricHash {
            let url = resolveProjectPath(file)
            if let data = try? Data(contentsOf: url) {
                let hash = SHA256.hash(data: data)
                    .map { String(format: "%02x", $0) }.joined()
                if hash != pinned {
                    violations.append(
                        "judge rubric '\(file)' changed since pinning "
                            + "(have \(hash.prefix(12))…, pinned \(pinned.prefix(12))…)")
                }
            } else {
                violations.append("judge rubric missing (\(file))")
            }
        } else if manifest.judgeRubricFile != nil || manifest.judgeRubricHash != nil {
            violations.append("judge rubric is incompletely pinned (need file AND hash)")
        }
        // Judge panel sanity: kinds are a closed set. A local judge without
        // a model id is LEGAL — it resolves to the study model
        // (manifest.modelID) at run/sweep start (cross-engine rule,
        // 2026-07-08). An OpenRouter judge has NO defaults: model slug and
        // serving provider are both pins (server rule, 2026-07-19), so a
        // missing one is a violation here, not a mid-sweep surprise.
        for judge in manifest.judges ?? [] {
            if judge.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                violations.append("judge entry has an empty name")
            }
            switch judge.kind {
            case "claude", "local":
                break
            case "openrouter":
                if (judge.model ?? "")
                    .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                {
                    violations.append(
                        "openrouter judge '\(judge.name)' has no model slug "
                            + "— there is no default to resolve")
                }
                if (judge.provider ?? "")
                    .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                {
                    violations.append(
                        "openrouter judge '\(judge.name)' has no pinned "
                            + "provider — an unpinned provider is not a "
                            + "pinned judge")
                }
            default:
                violations.append(
                    "judge '\(judge.name)' has unknown kind '\(judge.kind)' "
                        + "(expected claude|openrouter|local)")
            }
        }
        // Human-validation subset (per-judge vs-human agreement source).
        if let human = manifest.humanValidation {
            let url = resolveProjectPath(human.path)
            if let data = try? Data(contentsOf: url) {
                let hash = SHA256.hash(data: data)
                    .map { String(format: "%02x", $0) }.joined()
                if hash != human.hash {
                    violations.append(
                        "human validation set '\(human.path)' changed since pinning "
                            + "(have \(hash.prefix(12))…, pinned \(human.hash.prefix(12))…)")
                } else if let data = try? Data(
                    contentsOf: resolveProjectPath(human.path))
                {
                    // Hash-clean is not row-clean: a pin authored by pasted
                    // JSON or a bundle can hash a file this engine's parser
                    // refuses — verified through the SAME parser evaluate
                    // uses (review 2026-08-02; server twin parses via
                    // `human_validation.parse_rows` in its verify).
                    do {
                        _ = try ExperimentTasks.parseHumanValidation(data)
                    } catch let error as ExperimentError {
                        violations.append(
                            "human validation set '\(human.path)': "
                                + error.reason)
                    } catch {
                        violations.append(
                            "human validation set '\(human.path)': \(error)")
                    }
                }
            } else {
                violations.append("human validation set missing (\(human.path))")
            }
        }
        // Stochastic sampling policy: samplesPerItem > 1 requires
        // temperature > 0 and a deterministic per-record seed derivation —
        // only where the run reads the count (review round 3): a study of
        // answer-token readouts alone reads each item once, and is told its
        // samplesPerItem is inert instead. Server twin:
        // sampling.samples_per_item_problems, same sentences.
        violations += StudySampling.samplesPerItemProblems(manifest)
        // …and at temperature 0 an ordinary study lists exactly one seed
        // (public issue #9): every seed gives the same greedy response, so
        // each extra seed writes an identical record per item. A DRAFT only,
        // so freeze refuses it; a study frozen under an older release is
        // refused where it would run (run start, `refuseGreedySeedList`, and
        // the engine's submission preflight), because verify also admits
        // analysis and evaluation of runs that already exist. Server twin:
        // Manifest.verify, same sentence.
        if manifest.status == .draft,
            let greedySeeds = StudySampling.greedySeedListProblem(manifest)
        {
            violations.append(greedySeeds)
        }
        // The settings-only rules of each attached agent arm (FR6-B round 2):
        // a DRAFT only, by the same pattern, so freeze refuses it; a study
        // frozen before them meets them at submission and run start
        // (`ModelVariantArtifact.armRefusal`). Server twin: Manifest.verify.
        if manifest.status == .draft {
            violations += ModelVariantArtifact.manifestArmProblems(
                manifest, workspaceRoot: workspaceRoot)
            // A condition's own steering slot at a layer its vector will not
            // have, where the depth is known before the run: a DRAFT only,
            // by the same pattern (`ConditionSlotLayers.refusal` for a study
            // frozen before the rule). Server twin: Manifest.verify.
            violations += ConditionSlotLayers.problems(
                manifest, workspaceRoot: workspaceRoot)
        }
        // The declared prompt reading (issue #6): a block outside the
        // contract is a violation, never a silent fallback to a device
        // default. Server twin: Manifest.verify's promptReading block, same
        // sentences (`Tests/Fixtures/cross-engine/prompt-reading.json`).
        // Read as the file spells it, so a fractional spelling such as
        // `4096.0` is refused here exactly as the Python client refuses it.
        if let declared = PromptReading.declarationAsWritten(manifest) {
            violations += PromptReading.violations(declared)
        }
        // A PRESERVED researcher-authored preregistration is a frozen
        // artifact: freeze stamps its sha256 and verify re-hashes it like any
        // other pinned input (server twin: Manifest.verify's preregistration
        // block). Kind-agnostic — every study may carry one.
        violations += preregistrationViolations(manifest)
        if let frozen = manifest.freezeHash, manifest.status != .draft {
            if manifest.frozenBy == "server" {
                violations += serverFreezeCanonicalViolations(manifest, freezeHash: frozen)
            } else if frozen != freezeContentHash(manifest),
                manifest.conditions.contains(where: { $0.selection?.carried.fields.isEmpty == false })
                    || frozen != legacyManifestHash(manifest)
            {
                // The legacy branch accepts manifests frozen before
                // `createdAt` left the hash — same acceptance the old code
                // gave them, nothing wider. A build from then could not write
                // a carried selection key, so it is not offered to a manifest
                // that has one.
                violations.append("manifest content changed after freeze (hash mismatch)")
            }
        }
        return violations
    }
    /// Whether the CONCEPT MACHINERY (concepts, injection conditions,
    /// markers, grand-mean corpus, neutral corpus, sweep inputs) is
    /// operative for this manifest — the finer rule under `studyKind`
    /// (engineer finding 2026-07-19: the three model-output study types
    /// share a kind, so kind-level gating alone left carried concepts
    /// ACTIVE inside a compare-agents study). Operative for concept
    /// studies and confirmations (whose conditions ARE injections), and
    /// for ANY study carrying forward-referenced agents (its own sweep
    /// must extract and select on those concepts). A compare-agents study
    /// with no forward references derives nothing — its carried concept
    /// configuration is inert. The durable `studyType` decides ties (a
    /// declared agentComparison keeps carried concepts inert even though
    /// content derivation would call it a concept study).
    static func conceptMachineryOperative(_ manifest: ExperimentManifest) -> Bool {
        guard manifest.studyKind == .modelOutput else { return false }
        switch StudyIntent.derive(from: manifest) {
        case .conceptStudy:
            // Both phases: the screen funnel and the confirm phase's
            // perturbation conditions are the same machinery.
            return true
        case .agentComparison:
            return manifest.variantConditions.contains { $0.fromPromotion != nil }
        case .multiAgent:
            return false
        }
    }

    /// One sentence for an attach that records concepts this study type will
    /// not use, or nil when it will. Advice only: the attach stands. Server
    /// twin: `experiment_store.concept_not_used_advisory` (the text is pinned
    /// by `pinned-vector-inputs.json`).
    static func conceptNotUsedAdvisory(
        _ manifest: ExperimentManifest, concepts: [String]
    ) -> String? {
        guard !concepts.isEmpty, !conceptMachineryOperative(manifest) else { return nil }
        let kind =
            switch StudyIntent.derive(from: manifest) {
            case .agentComparison: "an agent comparison"
            case .multiAgent: "a multi-agent study"
            case .conceptStudy: "this study type"
            }
        let names = concepts.map { "'\($0)'" }.joined(separator: ", ")
        let one = concepts.count == 1
        let them = one ? "it" : "them"
        return "concept\(one ? "" : "s") \(names) \(one ? "is" : "are") recorded in "
            + "this draft, but \(kind) does not use, verify, or package \(them). "
            + "To extract, sweep, or run with \(them), start a new study with "
            + "`experiment create` and attach there"
    }

    /// A study that would SILENTLY measure baseline only (observed live
    /// 2026-08-11: the c20-* cluster fan-out burned a 4-shard GPU
    /// allocation producing 12 baseline records instead of 96): a
    /// modelOutput manifest whose DECLARED study type keeps the concept
    /// machinery inert — a declared agentComparison with no fromPromotion
    /// arms — while attaching NO variant conditions to run instead, yet
    /// still carrying non-baseline injection conditions. Both engines drop
    /// those conditions by the 2026-07-19 inert-machinery rule, so every
    /// declared arm vanishes from the evidence without a word. Returns the
    /// plain-language problem (shared by verify and run start — one rule,
    /// both surfaces; Python twin `inert_conditions_problem`), or nil.
    ///
    /// Deliberately narrow: a manifest WITH variant conditions keeps the
    /// 2026-07-19 behavior (agents run; carried injection conditions are
    /// inert, surfaced by the mixed-arm check), and a baseline-only
    /// manifest with no injection conditions is a legal, if unusual,
    /// study.
    static func inertConditionsProblem(
        _ manifest: ExperimentManifest
    ) -> String? {
        guard manifest.studyKind == .modelOutput,
              !conceptMachineryOperative(manifest),
              manifest.variantConditions.isEmpty
        else { return nil }
        let dropped = manifest.conditions
            .filter { !isCanonicalBaseline($0) }
            .map(\.name)
        guard !dropped.isEmpty else { return nil }
        return "declared studyType '\(manifest.studyType ?? "?")' keeps "
            + "the concept machinery inert and the manifest attaches no "
            + "agent (variant) conditions, so a run would execute BASELINE "
            + "ONLY — silently dropping injection condition(s) "
            + dropped.joined(separator: ", ")
            + ". Remove the studyType declaration (content derivation "
            + "would make this a concept study), declare 'conceptStudy', "
            + "or attach the agent conditions the declaration promises"
    }

    /// A concept study that would measure NOTHING: the concept machinery is
    /// operative, yet the manifest declares no injection condition, no agent
    /// (variant) condition, and no SAE latent arm — so a run executes the
    /// implicit BASELINE alone and `analyze` reports zero effect sizes, both
    /// exiting 0. A pipeline that "succeeds" end to end and measures nothing
    /// (WP0 dry run #0, P0-2).
    ///
    /// The sibling of `inertConditionsProblem` (2026-08-11), which catches
    /// the other way of reaching a silent baseline-only run: there the arms
    /// were DECLARED and dropped, here they were never declared. Same
    /// remedy shape — say what is missing, and name the sanctioned spelling
    /// of a deliberate baseline-only run.
    ///
    /// Deliberately narrow: a study with agents runs them; a declared
    /// `agentComparison` keeps the machinery inert and is the explicit
    /// baseline-only declaration, so it never trips this. Python twin:
    /// `manifest.no_measured_conditions_problem`.
    ///
    /// WP0 step 5½: the "declare a condition" half of the remedy now names
    /// the verb that performs it (`experiment declare-condition`), which did
    /// not exist when this refusal was written — the message described an
    /// operation only the Studies panel could do. The Python twin keeps its
    /// wording until the server's authoring verbs land (audit §7 step 8);
    /// the cross-engine contract both suites assert is the SUBSTANCE
    /// ("BASELINE", "promote", "agentComparison"), not the byte string.
    static func noMeasuredConditionsProblem(
        _ manifest: ExperimentManifest
    ) -> String? {
        guard manifest.studyKind == .modelOutput,
              conceptMachineryOperative(manifest),
              manifest.variantConditions.isEmpty,
              saeLatentConditionCount(manifest) == 0,
              !manifest.conditions.contains(where: { !isCanonicalBaseline($0) }),
              // No concepts either: nothing was ever DERIVED, so there is no
              // arm that "vanished" and nothing to promise. That is the plain
              // baseline-only manifest the 2026-08-11 rule already calls
              // legal, if unusual — this refusal is about a manifest that
              // attached concepts and then never gave them an arm.
              !manifest.concepts.isEmpty
        else { return nil }
        return "study '\(manifest.name)' runs the concept machinery "
            + "(\(manifest.concepts.count) concept(s) attached) but declares "
            + "NO injection condition, NO agent (variant) condition and NO "
            + "SAE latent arm, so a run would execute the implicit BASELINE "
            + "only and measure nothing — analyze would then report zero "
            + "effect sizes. Add an arm: sweep layer×alpha and "
            + "'steerlab-cli experiment promote \(manifest.name) <concept>' "
            + "mints one from the winning cell, or declare one directly — "
            + "'steerlab-cli experiment declare-condition \(manifest.name) "
            + "<condition> --slots <concept>:<layer>:<alpha> "
            + "--alpha-units norm|raw'. For a DELIBERATE "
            + "baseline-only study, declare studyType 'agentComparison' and "
            + "detach the concepts it does not use — the study then measures "
            + "the baseline agent alone, and verify, analyze, and its results "
            + "say so"
    }

    /// Whether a model-output study measures the BASELINE AGENT ALONE, by
    /// declaration (public issue #4: replicating published studies on an
    /// unmodified model). The shape: a declared `studyType` that keeps the
    /// concept machinery inert (an `agentComparison` with no forward-
    /// referenced agents), no agent (variant) condition, no SAE latent arm,
    /// and no injection condition other than the canonical baseline. Its run
    /// executes exactly one arm, `baseline` (`ordinaryRunConditions`).
    /// Concepts may be carried, as any agent comparison may carry them; they
    /// are inert and never execute.
    ///
    /// `verify` accepts this shape with nothing attached, where an undeclared
    /// draft or a declared concept study with nothing attached is still the
    /// empty study: there the emptiness is the mistake it catches. A declared
    /// agentComparison that carries injection conditions and no agents is not
    /// this shape either; `inertConditionsProblem` refuses it. Python twin:
    /// `study_shape.baseline_only_study`.
    public static func isBaselineOnlyStudy(_ manifest: ExperimentManifest) -> Bool {
        manifest.studyKind == .modelOutput
            && !conceptMachineryOperative(manifest)
            && manifest.variantConditions.isEmpty
            && saeLatentConditionCount(manifest) == 0
            && manifest.conditions.allSatisfy(isCanonicalBaseline)
    }

    /// The `baselineOnlyStudy` advisory's detail, said at verify, at freeze,
    /// and by an analysis of such a study's run. Python twin:
    /// `study_shape.BASELINE_ONLY_STUDY_ADVISORY`, byte for byte.
    public static let baselineOnlyStudyAdvisory =
        "This study measures the baseline agent alone: the pinned base model, "
        + "with no vectors or adapters, at the study's sampling settings. With "
        + "no comparison arm, analyze computes no effects; the run's summaries "
        + "describe the baseline's responses. If the study is judged, use a "
        + "rubric that codes each response (perResponseCoding), because paired "
        + "judging compares a condition with the baseline and has nothing to "
        + "pair here."

    /// The sentence the settings summary (`preregistration.md`) adds under
    /// Conditions for a baseline-only study. Python twin:
    /// `study_shape.BASELINE_ONLY_SUMMARY`, byte for byte.
    static let baselineOnlySummary =
        "Baseline only: this study measures the baseline agent alone (the "
        + "pinned base model, with no vectors or adapters). It has no "
        + "comparison arm, so its analysis reports no effects."

    /// How many SAE latent arms the manifest declares (server-only to RUN,
    /// carried verbatim here). Counting them keeps the baseline-only refusal
    /// from firing on a study whose arms are latent interventions.
    private static func saeLatentConditionCount(
        _ manifest: ExperimentManifest
    ) -> Int {
        guard case .array(let entries)? = manifest.saeLatentConditions else { return 0 }
        return entries.count
    }

    /// SAE latent arms are carried faithfully by this engine but only the
    /// Python server EXECUTES them (2026-08-28 audit, F12) — nothing on the
    /// local run path reads `saeLatentConditions`, which appear here only in
    /// decode/preserve/count.
    ///
    /// Two ways that went wrong, both silent. A latent-ONLY manifest ran
    /// BASELINE ALONE, because the count above deliberately suppresses
    /// `noMeasuredConditionsProblem` — the very arms that do not execute were
    /// what convinced the baseline-only refusal there was something to
    /// measure. And a MIXED manifest ran its ordinary/agent arms and produced
    /// a run directory that looks complete while the latent arms simply were
    /// not there. The 2026-08-11 declared-`studyType` incident through a
    /// different door.
    ///
    /// **Mixed manifests refuse too**, deliberately. A partial run whose
    /// record says nothing about the arms it skipped is the failure mode this
    /// whole family of refusals exists to stop; the honest answer is one
    /// place that executes every declared arm, and that place is the server.
    /// Run-path only: `verify` must NOT reject these manifests — a latent
    /// study authored on a Mac and submitted to the server is entirely legal,
    /// and refusing at verify would make it unfreezable and unpackageable.
    ///
    /// Python twin: latent arms are ordinary members of
    /// `manifest.effective_condition_names` there, because that engine runs
    /// them.
    static func latentArmsNotExecutableProblem(
        _ manifest: ExperimentManifest
    ) -> String? {
        guard manifest.studyKind == .modelOutput else { return nil }
        let count = saeLatentConditionCount(manifest)
        guard count > 0 else { return nil }
        return "study '\(manifest.name)' declares \(count) SAE latent arm(s), "
            + "which EXECUTE on the Python server engine only — no local run "
            + "path reads them. Running here would record the study's other "
            + "arms (or, for a latent-only study, the implicit BASELINE "
            + "alone) and say nothing about the latent arms that never "
            + "happened. Submit this study to a server instead"
    }

    /// The fourth road to a silently incomplete run (release review
    /// 2026-10-04, F1): a declared J-lens readout. The manifest, the store,
    /// and the readiness checklist all carry and grade the block, but no run
    /// path on this engine reads it; the Python engine is the one that takes
    /// the measurement.
    ///
    /// Observed, not inferred: before this refusal a study declaring a
    /// readout was run on this engine. It verified clean, ran to completion,
    /// wrote every response, reported itself complete — and left no readout
    /// trace, and nothing in its results to say one was owed.
    ///
    /// Run-path only, for the same reason as the latent arms above: a study
    /// authored on a Mac and run on the Python engine is legitimate, so
    /// `verify` and freeze stay open. The notice a researcher gets while
    /// still authoring is `jlensReadoutEngineAdvisory`.
    ///
    /// A multi-agent study never arms a readout — it may carry a block from
    /// before a kind switch (the never-delete rule) — so it is not refused.
    static func jlensReadoutNotExecutableProblem(
        _ manifest: ExperimentManifest
    ) -> String? {
        guard manifest.studyKind == .modelOutput, manifest.jlensReadout != nil
        else { return nil }
        return "This study declares a J-lens readout, and the engine built "
            + "into this app does not take that measurement. A run here would "
            + "finish and record every response, but no readout. Nothing was "
            + "run, and no model was loaded. "
            + jlensReadoutWhereToRun
    }

    /// Where a study with a declared readout runs, in the words of the
    /// workspace's three compute choices.
    static let jlensReadoutWhereToRun =
        "The Python engine records the readout: in the Workspace menu, choose "
        + "\u{201C}\(ComputeChoice.macFullCapabilities.title)\u{201D} or "
        + "\u{201C}\(ComputeChoice.anotherMachine.title)\u{201D} as where "
        + "this workspace runs studies, and run the study there."

    /// The command-line route to the same place, as the repair a refusal
    /// carries.
    static func jlensReadoutRunRepair(experiment: String) -> String {
        "steerlab-cli remote package \(experiment) && steerlab-cli remote "
            + "submit-bundle <bundle> --verb run (--site <id> | --url <server>)"
            + "  — the Python engine records the readout; in the app, change "
            + "where this workspace runs studies in the Workspace menu"
    }

    /// The same fact while the study is still being authored, and only where
    /// it applies: the study declares a readout, and it is headed for the
    /// engine built into this app (`runSubstrate` is this engine's). Never a
    /// gate — verify and freeze stay open — so the researcher learns before
    /// freezing rather than when the run stops.
    static func jlensReadoutEngineAdvisory(
        _ manifest: ExperimentManifest,
        runSubstrate: String = ExperimentStore.evidenceSubstrate
    ) -> String? {
        guard manifest.studyKind == .modelOutput, manifest.jlensReadout != nil,
            runSubstrate == evidenceSubstrate
        else { return nil }
        return "This study declares a J-lens readout, and this workspace runs "
            + "studies on the engine built into this app "
            + "(\u{201C}\(ComputeChoice.macQuickStart.title)\u{201D}), which "
            + "does not take that measurement. Designing and freezing the "
            + "study are not affected; a run here will stop before it "
            + "starts. " + jlensReadoutWhereToRun
    }

    /// One-line record of INERT carried concept machinery, for the runs
    /// that legally proceed (agent arms exist, so `inertConditionsProblem`
    /// does not refuse): a declared agent comparison whose manifest still
    /// carries concepts or injection conditions runs agents+baseline only,
    /// by the 2026-07-19 rule. Correct — and it must be LOUD and stamped,
    /// not silent (the 2026-08-11 c20-* incident: a baseline-only result
    /// that looked completed and ordinary cost two GPU rounds). The run
    /// start prints this and stamps it into config.json's `notes` under
    /// `inertConceptMachinery` (Python twin `inert_machinery_note`).
    /// Returns nil when the machinery is operative, the study is not
    /// modelOutput, or nothing is carried.
    static func inertMachineryNote(
        _ manifest: ExperimentManifest
    ) -> String? {
        guard manifest.studyKind == .modelOutput,
              !conceptMachineryOperative(manifest)
        else { return nil }
        let conditions = manifest.conditions
            .filter { !isCanonicalBaseline($0) }
            .map(\.name)
        let concepts = manifest.concepts.map(\.name)
        guard !conditions.isEmpty || !concepts.isEmpty else { return nil }
        return "declared studyType '\(manifest.studyType ?? "?")' keeps "
            + "the concept machinery INERT — \(conditions.count) carried "
            + "injection condition(s) "
            + "(\(conditions.isEmpty ? "none" : conditions.joined(separator: ", "))) "
            + "and \(concepts.count) concept(s) will NOT execute; this run "
            + "measures baseline and agent (variant) conditions only"
    }

    /// The canonical baseline the Add Baseline affordance creates: named
    /// "baseline", no slots. The agent-comparison path executes an
    /// equivalent baseline, so this one never "vanishes".
    static func isCanonicalBaseline(
        _ condition: ExperimentManifest.Condition
    ) -> Bool {
        condition.name == "baseline" && condition.slots.isEmpty
    }

    /// STRUCTURALLY VALIDATED sweep provenance (fourth engineer round —
    /// a decodable `selection` block alone is not proof): the block must
    /// name a sweep run, and the condition must BE the winning cell —
    /// exactly one slot whose layer/alpha equal `winningCell`, named
    /// "<concept>-recommended" (the name the sweep stamps). A fabricated
    /// block now has to forge a fully consistent record; the firewall
    /// guards against accidents, not determined fraud (same stance as
    /// `freeze --force`: loud, stamped, checkable).
    static func isSweepStamped(
        _ condition: ExperimentManifest.Condition
    ) -> Bool {
        guard let selection = condition.selection,
            !selection.sweepRun.trimmingCharacters(in: .whitespaces).isEmpty,
            condition.slots.count == 1,
            let slot = condition.slots.first,
            slot.layer == selection.winningCell.layer,
            slot.alpha == selection.winningCell.alpha,
            condition.name == "\(slot.concept)-recommended"
        else { return false }
        return true
    }

    /// Whether a sweep-stamped "-recommended" condition's EXECUTABLE TWIN
    /// is among the study's agent arms (fifth engineer round, 2026-07-19:
    /// structural self-consistency alone proved nothing about what RUNS —
    /// an unrelated agent could execute while the recommended cell's
    /// effect silently never did; sixth round, same day: the twin now
    /// requires COMPLETE birth-certificate identity). The twin is a
    /// CONCRETE variant whose artifact carries a promotion birth
    /// certificate with all three identity legs:
    /// - concept + cell, as EXECUTED: the artifact carries EXACTLY ONE
    ///   injection, and that injection's concept/layer/alpha equal the
    ///   condition's slot / `selection.winningCell` (seventh round,
    ///   2026-07-20: the certificate alone proved what was CLAIMED, not
    ///   what RUNS — an artifact certifying L4/α2 while injecting L9/α9,
    ///   or carrying a second injection, passed). `promote` on both
    ///   engines mints exactly one injection stamped from the same
    ///   layer/alpha values as the certificate's winningCell, so exact
    ///   Double equality on alpha is correct here (both sides are the
    ///   same stamp, never recomputed). The `Promotion` certificate
    ///   itself carries NO concept field (a known shape gap) — concept
    ///   identity is read from the injection;
    /// - sweepRun: the certificate's sweepRun is NON-EMPTY and equal to
    ///   `selection.sweepRun` (a stamped selection always names its run,
    ///   so "when both carry one" was a hole: an empty certificate run
    ///   matched any recommendation);
    /// - cell: winningCell layer/alpha equal to the condition's
    ///   `selection.winningCell`.
    /// A `fromPromotion` forward reference NO LONGER exempts a STAMPED
    /// condition: it binds to no selection — its future sweep may pick a
    /// different cell. (Pipeline chains are unaffected: frozen chains
    /// never carry mid-chain stamps, and chains resolve forward refs from
    /// their OWN sweep at run time.)
    /// Server twin: `_sweep_stamped_executable_twin` in
    /// `steerlab_server/experiment/manifest.py` — keep identical.
    static func sweepStampedExecutableTwinPresent(
        _ condition: ExperimentManifest.Condition,
        among variants: [ExperimentManifest.VariantCondition]
    ) -> Bool {
        guard let selection = condition.selection,
            let slot = condition.slots.first
        else { return false }
        let conditionRun = selection.sweepRun
            .trimmingCharacters(in: .whitespaces)
        guard !conditionRun.isEmpty else { return false }
        return variants.contains { variant in
            guard variant.fromPromotion == nil,
                let promotion = variant.artifact.promotion,
                variant.artifact.injections.count == 1,
                let injection = variant.artifact.injections.first,
                injection.concept == slot.concept,
                injection.layer == selection.winningCell.layer,
                injection.alpha == selection.winningCell.alpha,
                let cell = promotion.winningCell,
                cell.layer == selection.winningCell.layer,
                cell.alpha == selection.winningCell.alpha
            else { return false }
            let promotedRun = (promotion.sweepRun ?? "")
                .trimmingCharacters(in: .whitespaces)
            return !promotedRun.isEmpty && promotedRun == conditionRun
        }
    }

    /// The studyType contract (2026-07-19): LLM-authored JSON gets loud
    /// feedback — an unknown vocabulary value, or a label contradicting
    /// the engine-facing studyKind, is a violation, never a silent
    /// re-derive (derive() ignores it as a fail-safe; verify SAYS so).
    /// Absent is legal: legacy manifests derive from content.
    static func studyTypeContractViolations(
        _ manifest: ExperimentManifest
    ) -> [String] {
        guard let declared = manifest.studyType else { return [] }
        // Alias-aware parse: legacy "confirmAgent" (a type until
        // 2026-07-19, now the concept study's confirm phase) stays legal
        // in shipped manifests and LLM packs.
        guard let intent = StudyIntent.parse(declared) else {
            return [
                "unknown studyType '\(declared)' — one of "
                    + StudyIntent.allCases.map(\.rawValue)
                        .joined(separator: ", ")
                    + " (legacy alias: confirmAgent)"
            ]
        }
        guard intent.mappedKind == manifest.studyKind else {
            return [
                "studyType '\(declared)' contradicts studyKind "
                    + "'\(manifest.studyKind.rawValue)' — a study runs its "
                    + "studyKind; fix whichever is wrong"
            ]
        }
        return []
    }

    /// Pins OPERATIVE only for model-output studies: concepts, injection
    /// conditions, agents, task prompts, battery, readers, the confirm
    /// pool rule, and the thinking-mode instrument gate. A multi-agent
    /// study carries this configuration untouched but never runs it, so
    /// its drift must not block verify/freeze (it surfaces as a freeze
    /// advisory) and packaging skips it (`pinnedInputEntries`).
    /// Drift/completeness violations for artifact-pinned concepts. The
    /// pinned bytes ARE the recipe here, so both files are re-hashed at
    /// every verify and the refusal names the file and both hashes — the
    /// same rule and the same loudness as stimulus drift. Contradictions
    /// that are pure DATA (a sidecar recorded against another model, or a
    /// sourceMethod that disagrees with the sidecar's own record) are
    /// violations too: they are checkable on either engine and can never
    /// become true later. Substrate is deliberately NOT checked here — a
    /// manifest must stay verifiable on the engine that authored it; the
    /// foreign-substrate refusal belongs at the load path, before any
    /// steering. Server twin: `Manifest._verify_vector_artifact_pins`.
    static func vectorArtifactPinViolations(
        _ manifest: ExperimentManifest, machinery: Bool
    ) -> [String] {
        var violations: [String] = []
        for ref in machinery ? manifest.concepts : [] {
            guard ref.options.method == .pinnedArtifact else {
                if ref.vectorArtifact != nil {
                    violations.append(
                        "concept '\(ref.name)' pins a vectorArtifact but "
                            + "declares method '\(ref.options.method.rawValue)' "
                            + "— a pinned artifact is only read under method "
                            + "'pinnedArtifact'")
                }
                continue
            }
            guard let pin = ref.vectorArtifact, !pin.path.isEmpty else {
                violations.append(
                    "concept '\(ref.name)': method 'pinnedArtifact' with no "
                        + "vectorArtifact.path — there is nothing to "
                        + "materialize")
                continue
            }
            guard !pin.sha256TensorHash.isEmpty, !pin.sha256SidecarHash.isEmpty
            else {
                violations.append(
                    "concept '\(ref.name)' vectorArtifact pin is incomplete — "
                        + "sha256TensorHash and sha256SidecarHash must both "
                        + "be set for '\(pin.path)' (a half-pin certifies "
                        + "nothing)")
                continue
            }
            // pin.path is workspace-relative by construction (attach
            // enforces it), so resolve against the active workspace root
            // directly — the test seam and cross-machine imports both hold.
            let base = workspaceRoot.appending(path: pin.path)
            var sidecarOK = true
            for (suffix, pinned, label) in [
                ("safetensors", pin.sha256TensorHash,
                 "vector artifact '\(pin.path).safetensors'"),
                ("json", pin.sha256SidecarHash,
                 "vector artifact sidecar '\(pin.path).json'"),
            ] {
                let url = base.appendingPathExtension(suffix)
                guard let data = try? Data(contentsOf: url) else {
                    violations.append(
                        "concept '\(ref.name)' \(label) missing")
                    if suffix == "json" { sidecarOK = false }
                    continue
                }
                let live = sha256Hex(data)
                if live != pinned {
                    violations.append(
                        "concept '\(ref.name)' \(label) changed since pinning "
                            + "(have \(live.prefix(12))…, pinned "
                            + "\(pinned.prefix(12))…)")
                    if suffix == "json" { sidecarOK = false }
                }
            }
            guard sidecarOK,
                let data = try? Data(contentsOf: base.appendingPathExtension("json"))
            else { continue }
            let sidecar: SteeringVectorSidecar
            do {
                sidecar = try JSONDecoder().decode(
                    SteeringVectorSidecar.self, from: data)
            } catch let error as ExtractionRendering.DeclarationError {
                // The rendering block is read STRICTLY (see
                // `ExtractionRendering.init(from:)`), and a stranger in it is
                // a NAMED violation rather than a silent skip: an artifact
                // stamped by an engine that knows a parameter this one does
                // not is exactly the case where reading on regardless would
                // certify a rendering nobody can prove. Server twin: the same
                // violation in `Manifest._verify_vector_artifact_pins`.
                violations.append(
                    "concept '\(ref.name)' vector artifact sidecar "
                        + "'\(pin.path).json' declares an extractionRendering "
                        + "this engine cannot read (\(error.message))")
                continue
            } catch {
                continue
            }
            if pin.sourceMethod != (sidecar.extractionMethod ?? "") {
                violations.append(
                    "concept '\(ref.name)' vectorArtifact.sourceMethod "
                        + "'\(pin.sourceMethod)' contradicts the pinned "
                        + "sidecar's extractionMethod "
                        + "'\(sidecar.extractionMethod ?? "nil")' — re-attach "
                        + "the artifact")
            }
            if sidecar.modelID != manifest.modelID {
                violations.append(
                    "concept '\(ref.name)' vector artifact was extracted on "
                        + "'\(sidecar.modelID)', not this study's model "
                        + "'\(manifest.modelID)' — a direction does not "
                        + "transfer between models")
            }
            if let pinnedRevision = manifest.modelRevision,
                let recorded = sidecar.revision, recorded != pinnedRevision
            {
                violations.append(
                    "concept '\(ref.name)' vector artifact was extracted at "
                        + "revision \(recorded.prefix(12))…, not this study's "
                        + "pinned \(pinnedRevision.prefix(12))…")
            }
            if let recorded = sidecar.readingPosition,
                recorded != ref.options.readingPosition.label
            {
                violations.append(
                    "concept '\(ref.name)' reading position "
                        + "'\(ref.options.readingPosition.label)' contradicts "
                        + "the pinned artifact's '\(recorded)' — held-out "
                        + "activations must be read where the vector was read")
            }
            // The rendering is recipe identity exactly as the position is, so
            // a declaration that contradicts the artifact's own stamp is the
            // same kind of violation. Compared CANONICALLY (the identity
            // hash's rule): absent ≡ an explicit raw ≡ an explicit user
            // voice, so every legacy artifact — none of which carries a
            // rendering stamp — still matches an absent or raw declaration
            // and does not start failing here. Server twin: the same check in
            // `Manifest._verify_vector_artifact_pins`.
            let declaredRendering = RecipeIdentity.Components.canonicalRendering(
                ref.options.extractionRendering)
            let recordedRendering = RecipeIdentity.Components.canonicalRendering(
                sidecar.extractionRendering)
            if declaredRendering != recordedRendering {
                let declaredLabel = (ref.options.extractionRendering ?? .raw).label
                let recordedLabel = (sidecar.extractionRendering ?? .raw).label
                violations.append(
                    "concept '\(ref.name)' extraction rendering "
                        + "'\(declaredLabel)' contradicts the pinned "
                        + "artifact's '\(recordedLabel)' — held-out "
                        + "activations must be read as the vector was rendered")
            }
        }
        return violations
    }

    static func modelOutputPinViolations(
        _ manifest: ExperimentManifest
    ) -> [String] {
        var violations: [String] = []
        // The concept machinery's pins apply only where the machinery is
        // operative (see `conceptMachineryOperative`): a compare-agents
        // study without forward references carries them inert.
        let machinery = conceptMachineryOperative(manifest)
        // Data-side questions ask the EFFECTIVE method and the DATA concept:
        // an artifact-pinned concept keeps the base concept's stimuli and
        // held-out data (crit-gm reads crit's), so its pins are checked
        // against those bytes. A concept with NO SOURCE CONCEPT has no
        // stimuli at all — its stimulusSetHash is the verbatim
        // "optvec:<composite>" dataset hash (pinned in the training run) or
        // the "gemmascope:<release>:<saeID>:<feature>" dictionary
        // coordinate, both re-proved through the artifact-pin hash checks
        // below — so a stimulus-directory lookup here would refuse it for
        // missing data it never had. Server twin: the concept loop of
        // `Manifest.verify`.
        for ref in machinery ? manifest.concepts : [] {
            guard let effective = ref.effectiveMethod else {
                violations.append(
                    "concept '\(ref.name)' pins an artifact whose "
                        + "sourceMethod '\(ref.vectorArtifact?.sourceMethod ?? "")' "
                        + "this engine does not know — it cannot resolve where "
                        + "the concept's held-out data lives")
                continue
            }
            if !effective.hasSourceConcept { continue }
            let dataName = ref.dataConcept
            guard effective.isPaired else {
                // Grand-mean concept: pinned against its stories.jsonl, never
                // a positive/negative StimulusSet directory.
                if let live = storiesHash(for: dataName) {
                    if live != ref.stimulusSetHash {
                        violations.append(
                            "concept '\(ref.name)' stories changed since pinning "
                                + "(have \(live.prefix(12))…, pinned \(ref.stimulusSetHash.prefix(12))…)")
                    }
                } else {
                    violations.append(
                        "concept '\(ref.name)': no stories.jsonl under prompts/emotions/")
                }
                if effective == .designatedReference {
                    if let pin = ref.designatedReference {
                        if let liveRef = storiesHash(for: pin.name) {
                            if liveRef != pin.hash {
                                violations.append(
                                    "concept '\(ref.name)' reference '\(pin.name)' stories "
                                        + "changed since pinning (have \(liveRef.prefix(12))…, "
                                        + "pinned \(pin.hash.prefix(12))…)")
                            }
                        } else {
                            violations.append(
                                "concept '\(ref.name)' reference '\(pin.name)': "
                                    + "stories.jsonl missing under prompts/emotions/")
                        }
                    } else {
                        violations.append(
                            "designated-reference concept '\(ref.name)' has no pinned "
                                + "reference (designatedReference.name/hash) — re-attach "
                                + "with a reference")
                    }
                }
                continue
            }
            let conceptDir = VectorCatalog.conceptsDirectory.appending(component: dataName)
            guard let set = try? StimulusSet(directory: conceptDir) else {
                violations.append("concept '\(ref.name)': stimulus files missing/unreadable")
                continue
            }
            if set.hash != ref.stimulusSetHash {
                violations.append(
                    "concept '\(ref.name)': stimulus files changed since pinning "
                        + "(have \(set.hash.prefix(12))…, pinned \(ref.stimulusSetHash.prefix(12))…)")
            }
            // A MIRRORED POLE pins TWO hashes and verify checks both: the
            // concept's own (just above, like any concept), and the claim that
            // links it to the artifact — that these same files, hashed in the
            // SOURCE's order, are the sidecar's inherited stimulusSetHash. The
            // second is what makes the mirror citable rather than merely
            // present, so it is re-proved at every verify and not left to the
            // moment of attach. Server twin: the same pair in `Manifest.verify`.
            if let pin = ref.vectorArtifact, pin.polesSwappedFromSource == true {
                let claimed = pin.sourceStimulusSetHash ?? ""
                let swapped = set.polesSwappedHash ?? ""
                if claimed.isEmpty {
                    violations.append(
                        "concept '\(ref.name)' pins a mirrored pole "
                            + "(polesSwappedFromSource) with no "
                            + "sourceStimulusSetHash — the hash it inherited "
                            + "from its source is what makes the swap "
                            + "checkable; re-attach the artifact")
                } else if swapped != claimed {
                    violations.append(
                        mirroredPoleStimulusMismatch(
                            artifact: ref.vectorArtifact?.path ?? ref.name,
                            where_: "prompts/concepts/\(dataName)/",
                            sourceConcept: "", pinned: claimed, live: swapped))
                }
            }
        }
        // Artifact-pinned concepts: the VECTOR BYTES are the pinned input,
        // so both artifact files are re-hashed here exactly like a stimulus
        // file (and the block's own completeness is checked — a half-pin
        // certifies nothing).
        violations += vectorArtifactPinViolations(manifest, machinery: machinery)
        // Measurement-side pins: each concept's never-named validation.jsonl
        // (the convergent gate's input) is checked like any other pinned
        // file. Three-state contract: key absent = legacy (verify passes,
        // freeze advises); key null = pinned-as-absent (a file appearing
        // later is drift); key set = hash-checked.
        for ref in machinery ? manifest.concepts : [] {
            // A source-concept-less direction has NOTHING to validate: no
            // stimuli, no held-out validation.jsonl. An optvec vector's
            // evidence is the OptVec eval run's eval.json (plan §6); an
            // imported Gemma Scope SAE decoder row's is the discovery
            // snapshot + qualification artifact in the pinned candidate
            // roster. attach pins the hash explicitly null so neither is
            // mistaken for a legacy unpinned attach; checking a validation
            // FILE that can never exist would be inventing an obligation.
            if ref.effectiveMethod?.hasSourceConcept == false { continue }
            // Dual-root lookup (2026-08-19): the canonical home wins, the
            // other recipe's home is the fallback. A file in the CANONICAL
            // home resolves exactly as before, so verify()'s verdict on an
            // already-frozen manifest is unchanged; only a misfiled set —
            // previously invisible to the pin — now participates.
            let live = conceptValidationHash(
                name: ref.dataConcept,
                isPaired: !(ref.effectiveMethod ?? ref.options.method)
                    .usesStoryCorpus)
            if let pinned = ref.validationHash {
                if let live {
                    if live != pinned {
                        violations.append(
                            "concept '\(ref.name)': validation.jsonl changed since pinning "
                                + "(have \(live.prefix(12))…, pinned \(pinned.prefix(12))…)")
                    }
                } else {
                    violations.append(
                        "concept '\(ref.name)': validation.jsonl missing "
                            + "(pinned \(pinned.prefix(12))…)")
                }
            } else if ref.validationHashPinnedAbsent, live != nil {
                violations.append(
                    "concept '\(ref.name)': validation.jsonl appeared after attach "
                        + "(pinned as absent) — re-attach to pin it")
            }
        }
        // Study-level markers pin (scoring rubrics): drift or disappearance
        // after pinning is a violation like stimulus drift.
        if machinery, let pinned = manifest.markersHash {
            if let live = liveMarkersHash(manifest) {
                if live != pinned {
                    violations.append(
                        "concept markers.json changed since pinning "
                            + "(have \(live.prefix(12))…, pinned \(pinned.prefix(12))…)")
                }
            } else {
                violations.append(
                    "markersHash is pinned but no attached concept has a markers.json")
            }
        }
        // Sweep-input pins (firewall closure, 2026-07-20 — cross-engine
        // contract keys "sweep.devPromptsHash" + "sweep.batteryHash"): the
        // sweep's dev prompts and capability battery decide which cell
        // WINS, so they are measurement-side inputs exactly like markers —
        // a pinned hash is enforced against the file bytes (freeze pins
        // them; sweep start additionally refuses to select on drifted
        // inputs). Legacy manifests without the keys verify clean. Server
        // twin: `Manifest._sweep_input_pin_violations`.
        if machinery, let sweep = manifest.sweep {
            // Choice instruments join the same two-state contract (review
            // 2026-08-02, P1): key absent = legacy/unpinned (clean — freeze
            // pins it); key present = enforced against the bytes.
            let sweepPins: [(String, String?, String)] = [
                (sweep.devPromptsFile, sweep.devPromptsHash,
                 "sweep dev prompts"),
                (sweep.batteryFile, sweep.batteryHash,
                 "sweep capability battery"),
            ] + sweepChoicePinEntries(sweep).map { entry in
                (entry.file, entry.pinned, entry.label)
            }
            for (file, pinned, label) in sweepPins {
                guard let pinned else { continue }
                if let data = try? Data(contentsOf: resolveProjectPath(file)) {
                    let live = sha256Hex(data)
                    if live != pinned {
                        violations.append(
                            "\(label) '\(file)' changed since pinning "
                                + "(have \(live.prefix(12))…, pinned "
                                + "\(pinned.prefix(12))…)")
                    }
                } else {
                    violations.append(
                        "\(label) '\(file)': file missing at \(file)")
                }
            }
        }
        // A grand-mean vector also depends on every OTHER corpus member: the
        // whole pinned population must exist unchanged, and every grand-mean
        // target must be a member of it.
        let grandMeanNames = manifest.concepts
            .filter { $0.options.method.isGrandMean }
            .map(\.name)
        if machinery, !grandMeanNames.isEmpty {
            if let corpus = manifest.grandMeanCorpus {
                for name in grandMeanNames where !corpus.concepts.contains(name) {
                    violations.append(
                        "grand-mean concept '\(name)' is not a member of the pinned "
                            + "grandMeanCorpus")
                }
                for member in corpus.concepts {
                    guard let pinned = corpus.hashes[member], !pinned.isEmpty else {
                        violations.append(
                            "grandMeanCorpus member '\(member)' has no pinned hash")
                        continue
                    }
                    if let live = storiesHash(for: member) {
                        if live != pinned {
                            violations.append(
                                "grandMeanCorpus member '\(member)' stories changed since "
                                    + "pinning (have \(live.prefix(12))…, pinned \(pinned.prefix(12))…)")
                        }
                    } else {
                        violations.append(
                            "grandMeanCorpus member '\(member)': stories.jsonl missing")
                    }
                }
            } else {
                violations.append(
                    "grand-mean concepts attached but no grandMeanCorpus pinned "
                        + "(the population the grand mean is computed over)")
            }
        }
        let legacyProjectionConcepts = manifest.concepts
            .filter { ($0.options.neutralPCCount ?? 0) > 0 }
            .map(\.name)
        if machinery, !legacyProjectionConcepts.isEmpty {
            violations.append(
                "legacy fixed-k neutral PC projection is disabled for verified/frozen "
                    + "experiments until a token-position neutral activation bank exists "
                    + "(remove --project-neutral from: "
                    + legacyProjectionConcepts.joined(separator: ", ") + ")")
        }
        // Mixed arm modes refuse (engineer finding 2026-07-19): when agent
        // conditions exist, BOTH run engines execute agents only, so a
        // HAND-DECLARED injection condition would silently vanish from the
        // evidence. Two exemptions, both narrow:
        // - the canonical empty "baseline" (Add Baseline creates it, and
        //   the agent path executes an equivalent baseline — nothing
        //   vanishes); a CUSTOM-named empty condition still refuses
        //   because its identity would disappear from the evidence.
        // - a sweep-stamped "-recommended" condition whose provenance is
        //   STRUCTURALLY CONSISTENT (fourth round: presence of a selection
        //   block is not proof — the block must name a sweep run and the
        //   condition must BE the winning cell: one slot, layer/alpha
        //   matching winningCell, name "<concept>-recommended") AND whose
        //   EXECUTABLE TWIN is among the agent arms (fifth round:
        //   self-consistency alone did not prove the promoted agent
        //   actually runs; sixth round: the twin needs complete
        //   birth-certificate identity — concept + sweepRun + cell — and
        //   an unbound forward reference no longer counts; seventh
        //   round, 2026-07-20: the artifact must EXECUTE the identity it
        //   certifies — exactly one injection, at exactly that
        //   concept/layer/alpha — see
        //   `sweepStampedExecutableTwinPresent`). The
        //   promoted agent is that cell's executable form. Run-directory
        //   existence is deliberately NOT required here: runs are
        //   per-substrate trees, and a bundle-imported study legitimately
        //   references the other engine's sweep evidence.
        if machinery, !manifest.variantConditions.isEmpty {
            var handDeclared: [String] = []
            for condition in manifest.conditions {
                if isCanonicalBaseline(condition) { continue }
                guard isSweepStamped(condition) else {
                    handDeclared.append(condition.name)
                    continue
                }
                if !sweepStampedExecutableTwinPresent(
                    condition, among: manifest.variantConditions)
                {
                    let concept = condition.slots.first?.concept ?? "?"
                    let sweepRun = condition.selection?.sweepRun
                        .trimmingCharacters(in: .whitespaces) ?? "?"
                    violations.append(
                        "recommended condition '\(condition.name)': the "
                            + "promoted agent for concept '\(concept)' is "
                            + "not among this study's arms — the "
                            + "recommendation is bound to sweep run "
                            + "'\(sweepRun)', and a study with agent "
                            + "conditions runs agents only, so the "
                            + "recommended cell would never execute. "
                            + "Promote that sweep's agent and add it (its "
                            + "birth certificate must match this concept, "
                            + "sweep run, and winning cell, and its "
                            + "artifact must inject exactly that cell — "
                            + "one injection, same concept/layer/alpha; "
                            + "an unbound fromPromotion forward reference "
                            + "does not count), or remove the stale "
                            + "recommendation")
                }
            }
            if !handDeclared.isEmpty {
                violations.append(
                    "mixed arm modes: hand-declared injection condition(s) "
                        + handDeclared.joined(separator: ", ")
                        + " would NOT execute — a study with agent conditions "
                        + "runs agents only. Remove one side or split into "
                        + "two studies")
            }
        }
        // The DEGENERATE inert case (observed live 2026-08-11: the c20-*
        // cluster fan-out produced baseline-only evidence): a declared
        // agentComparison with no agent arms at all but carrying injection
        // conditions runs baseline only, silently — the mixed-arm check
        // above cannot see it because the machinery is inert and there are
        // no variants. The run path refuses through the same rule.
        if let inertProblem = inertConditionsProblem(manifest) {
            violations.append(inertProblem)
        }
        let known = Set(manifest.concepts.map(\.name))
        for condition in machinery ? manifest.conditions : [] {
            for slot in condition.slots where !known.contains(slot.concept) {
                violations.append(
                    "condition '\(condition.name)': references unattached concept "
                        + "'\(slot.concept)'")
            }
            // Neutral-PC basis pin (cross-engine rule): the pinned hash is
            // the SHA-256 of the basis FILE BYTES at neutralPCBasisPath —
            // it was historically written (as the corpus hash) but never
            // checked, so a swapped or regenerated basis silently changed
            // frozen studies. Path-without-hash = legacy, passes;
            // hash-without-path is an unresolvable pin, a violation.
            if let path = condition.neutralPCBasisPath,
                let pinned = condition.neutralPCBasisHash
            {
                if let data = neutralPCBasisBytes(path: path) {
                    let live = sha256Hex(data)
                    if live != pinned {
                        violations.append(
                            "condition '\(condition.name)': neutral-PC basis changed "
                                + "since pinning (have \(live.prefix(12))…, "
                                + "pinned \(pinned.prefix(12))…)")
                    }
                } else {
                    violations.append(
                        "condition '\(condition.name)': neutral-PC basis missing (\(path))")
                }
            } else if condition.neutralPCBasisPath == nil,
                condition.neutralPCBasisHash != nil
            {
                violations.append(
                    "condition '\(condition.name)': neutral-PC basis hash pinned "
                        + "without a path")
            }
        }
        let attachedConcepts = Set(manifest.concepts.map(\.name))
        for variant in manifest.variantConditions {
            if let forward = variant.fromPromotion {
                // Forward-referenced (stage 4, server-resolved): the
                // DECLARATION is what verify can check — a named, attached
                // concept, and exactly one identity.
                let concept = forward.concept
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if concept.isEmpty {
                    violations.append(
                        "variant '\(variant.name)' fromPromotion names no concept")
                } else if !attachedConcepts.contains(concept) {
                    violations.append(
                        "variant '\(variant.name)' forward-references concept "
                            + "'\(concept)', which is not attached to this "
                            + "experiment")
                }
                // An EMBEDDED artifact counts as a concrete identity too
                // (cross-engine parity with the server's check — an
                // artifact-only conflict must not pass here).
                let embedded = variant.artifact
                let hasEmbeddedArtifact = !embedded.name.isEmpty
                    || !embedded.baseModelID.isEmpty
                    || !embedded.injections.isEmpty
                    || !embedded.adapters.isEmpty
                if !variant.artifactPath.isEmpty || !variant.artifactHash.isEmpty
                    || hasEmbeddedArtifact
                {
                    violations.append(
                        "variant '\(variant.name)' declares BOTH fromPromotion "
                            + "and a concrete artifact — a condition has exactly "
                            + "one identity")
                }
                continue
            }
            if variant.artifact.baseModelID != manifest.modelID {
                violations.append(
                    "variant '\(variant.name)' uses \(variant.artifact.baseModelID), "
                        + "not study base model \(manifest.modelID)")
            }
            let url = resolveProjectPath(variant.artifactPath)
            if let hash = try? ModelVariantStore.hash(url), hash != variant.artifactHash {
                violations.append(
                    "variant '\(variant.name)' changed since pinning "
                        + "(have \(hash.prefix(12))…, pinned \(variant.artifactHash.prefix(12))…)")
            } else if (try? ModelVariantStore.hash(url)) == nil {
                violations.append("variant '\(variant.name)' artifact missing (\(variant.artifactPath))")
            }
            // Training-dataset pins (LoRA readiness §0 amendment 1): a
            // trained adapter's dataset manifest is a pinned input like
            // stimuli — drift after freeze is a violation.
            violations += trainingProvenanceViolations(variant)
        }
        // The neutral corpus is pinned whenever it participates — as the
        // norm-unit denominator (pinned at attach when the corpus exists)
        // and/or the confound-projection basis.
        if machinery, let pinned = manifest.neutralCorpusHash {
            let url = VectorCatalog.projectRoot.appending(
                components: "prompts", "neutral", "corpus.jsonl")
            if let (_, hash) = try? StimulusSet.loadTexts(url: url), hash != pinned {
                violations.append(
                    "neutral corpus changed since pinning "
                        + "(have \(hash.prefix(12))…, pinned \(pinned.prefix(12))…)")
            } else if (try? StimulusSet.loadTexts(url: url)) == nil {
                violations.append("neutral corpus missing (prompts/neutral/corpus.jsonl)")
            }
        } else if machinery,
            manifest.concepts.contains(where: { ($0.options.neutralPCCount ?? 0) > 0 })
        {
            violations.append(
                "confound projection requested but neutral corpus not pinned "
                    + "(re-attach with --project-neutral)")
        }
        if let file = manifest.taskPromptsFile, let pinned = manifest.taskPromptsHash {
            // Same resolution + parser as the run loop (`loadTaskPrompts`):
            // task items are `{"prompt": …}` (server style) or `{"text": …}`
            // rows with optional science-layer keys. Verifying through the
            // text-only stimulus loader rejected valid choice files the run
            // loop accepts — a pinned study must verify with the parser that
            // will actually read it.
            let url = resolveProjectPath(file)
            if let data = try? Data(contentsOf: url) {
                let hash = SHA256.hash(data: data)
                    .map { String(format: "%02x", $0) }.joined()
                if hash != pinned {
                    violations.append(
                        "task prompts changed since pinning "
                            + "(have \(hash.prefix(12))…, pinned \(pinned.prefix(12))…)")
                } else {
                    // Scripted-transcript pin checks ride on the parse: a
                    // transcript schema violation IS the parse error (its
                    // message is the cross-engine contract), and parsed
                    // transcripts are checked against the study model
                    // family's chat-template constraints + the rawCompletion
                    // incompatibility at verify/freeze time, not first at
                    // run start (server `Manifest._transcript_violations`
                    // twin).
                    do {
                        let prompts = try ExperimentTasks.parseTaskPrompts(data)
                        violations.append(
                            contentsOf: ExperimentTasks.transcriptPinViolations(
                                prompts, manifest: manifest))
                    } catch {
                        let reason = (error as? ExperimentError)?.reason ?? "\(error)"
                        violations.append(
                            "task prompts unparseable (\(file)): \(reason)")
                    }
                }
            } else {
                violations.append("task prompts missing (\(file))")
            }
        } else if manifest.taskPromptsFile != nil || manifest.taskPromptsHash != nil {
            violations.append("task prompts are incompletely pinned")
        }
        // Capability battery pin (evidence tier): validate runs the battery
        // through every variant condition, so its file is a pinned input.
        if let file = manifest.capabilityBatteryFile,
            let pinned = manifest.capabilityBatteryHash
        {
            let url = resolveProjectPath(file)
            if let data = try? Data(contentsOf: url) {
                let hash = SHA256.hash(data: data)
                    .map { String(format: "%02x", $0) }.joined()
                if hash != pinned {
                    violations.append(
                        "capability battery '\(file)' changed since pinning "
                            + "(have \(hash.prefix(12))…, pinned \(pinned.prefix(12))…)")
                } else if let problem =
                    PinShapeValidation.capabilityBatteryShapeProblem(
                        data, file: file)
                {
                    // Shape check ONLY when the hash matches (drift is
                    // already its own violation): a present-but-malformed
                    // battery would otherwise pass verify and die at task
                    // load. Same checker as the pin (PinShapeValidation)
                    // — the file legally enters a manifest without the
                    // pin path (hand-edit, import, legacy), so verify is
                    // the cross-engine backstop.
                    violations.append(problem)
                }
            } else {
                violations.append("capability battery missing (\(file))")
            }
        } else if manifest.capabilityBatteryFile != nil
            || manifest.capabilityBatteryHash != nil
        {
            violations.append(
                "capability battery is incompletely pinned (need file AND hash)")
        }
        // RepE reader instruments (server `Manifest.verify` twin): each
        // pinned reader must match its hash, be a reader artifact at all, be
        // fitted on THIS substrate (activations do not transfer between
        // engines), and be fitted on the study's model.
        if (manifest.outcomeInstruments ?? []).contains("repeReaderScore"),
            (manifest.readerRefs ?? []).isEmpty
        {
            violations.append(
                "outcomeInstruments includes repeReaderScore but no readerRefs "
                    + "are pinned")
        }
        for ref in manifest.readerRefs ?? [] {
            let url = resolveProjectPath(ref.path)
            guard let data = try? Data(contentsOf: url) else {
                violations.append("reader '\(ref.concept)' missing (\(ref.path))")
                continue
            }
            let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            if hash != ref.hash {
                violations.append(
                    "reader '\(ref.concept)' changed since pinning "
                        + "(have \(hash.prefix(12))…, pinned \(ref.hash.prefix(12))…)")
            }
            // THROUGH THE REAL LOADER (review 2026-08-02, P1): a loose JSON
            // inspection let an artifact missing `template`/`probe` pass
            // verification and fail much later at evaluate. What the
            // scorer cannot load, verify refuses NOW. Server twin:
            // Manifest.verify's reader block via `repe_reader.load_reader`.
            let artifact: RepEReader.Artifact
            do {
                artifact = try JSONDecoder().decode(
                    RepEReader.Artifact.self, from: data)
            } catch {
                violations.append(
                    "reader '\(ref.concept)': unloadable artifact — "
                        + "verified through the same loader scoring uses "
                        + "(\(error))")
                continue
            }
            // The COMPLETE binding through the ONE helper the runtime
            // scorer also calls (review 2026-08-02: two hand-kept subsets
            // meant the runtime accepted readers verify would flag).
            violations += readerBindingProblems(
                artifact, refConcept: ref.concept, manifest: manifest)
        }
        // Funnel: a confirm-phase study must use an item pool DISJOINT from
        // the screen pool it references (study guide: held-out items for
        // Phase 2).
        if manifest.phase == "confirm" {
            if manifest.screenTaskPromptsHash == nil {
                violations.append(
                    "confirm-phase study must pin screenTaskPromptsHash "
                        + "(the screen pool it is held out from)")
            } else if let pinned = manifest.taskPromptsHash,
                pinned == manifest.screenTaskPromptsHash
            {
                violations.append(
                    "confirm-phase item pool is IDENTICAL to the screen pool "
                        + "(held-out items required)")
            }
        }
        // Thinking-mode gate: a reasoning model's answer distribution is a
        // marginal over sampled reasoning paths, so the answer-token logprob
        // instrument (conditional on NO reasoning prefix) is only valid with
        // thinking off. Thinking-mode arms must use sampled answers instead.
        //
        // A model whose template always reasons (it takes an effort level
        // and has no thinking switch) cannot be read this way at any
        // declaration: there is no off to declare. It gets its own sentence,
        // whose repair is true of it, in place of the one below. A
        // raw-completion study renders no template and is not such a study.
        let answerToken = !Set(manifest.outcomeInstruments ?? []).isDisjoint(
            with: ["answerTokenLogprob", "choiceProbability", "ordinalScale"])
        if answerToken, manifest.promptMode != .rawCompletion,
            capabilitiesForGates(manifest).isEffortOnly
        {
            violations.append(
                ReasoningEffort.alwaysReasonsInstrumentReason(modelID: manifest.modelID))
        } else if manifest.thinkingEnabled,
            let instruments = manifest.outcomeInstruments,
            !Set(instruments).isDisjoint(
                with: ["answerTokenLogprob", "choiceProbability", "ordinalScale"])
        {
            violations.append(
                "outcomeInstruments includes an answer-token instrument but "
                    + "reasoningEffort is '\(manifest.resolvedReasoningEffort.rawValue)' "
                    + "(thinking mode on) — thinking-mode answers are marginals "
                    + "over reasoning paths; declare reasoningEffort off or use "
                    + "sampled answers")
        }
        // The reasoning protocol's joint rules, for a manifest that SPELLS
        // reasoningEffort (a legacy `qwenThinkingEnabled` manifest is exempt:
        // it was frozen under one budget and must keep verifying unchanged).
        // The same sentences `setSamplingProtocol` refuses with — here as
        // defence in depth for a hand-edited manifest. Server twin:
        // `Manifest.verify`.
        //
        // The template-derived rules (which LEVELS the pinned template
        // accepts, whether it can deliver a system prompt) read the model's
        // capability record for a DRAFT and the id heuristic for anything
        // frozen (`capabilitiesForGates`). Server twin: `Manifest.verify`.
        let capabilityRecord = capabilitiesForGates(manifest)
        // The budget rule asks the one predicate
        // (`ModelVariantArtifact.budgetPermittedWithoutEffort`), which reads
        // the panel's cast seats for a panel study.
        violations += manifest.reasoningProtocolViolations(capabilities: capabilityRecord)
        violations += PromptRendering.systemPromptViolations(
            systemPrompt: manifest.systemPrompt, modelID: manifest.modelID,
            rawCompletion: manifest.promptMode == .rawCompletion,
            capabilities: capabilityRecord)
        // Ordinal-scale contract: the collapse of the ladder distribution to
        // one position is an instrument-design choice — DECLARED in the
        // manifest, never silently defaulted (workbench rule). Server twin:
        // Manifest.verify in steerlab_server/experiment/manifest.py.
        if (manifest.outcomeInstruments ?? []).contains("ordinalScale"),
            manifest.ordinalAggregation == nil
        {
            violations.append(
                "outcomeInstruments includes ordinalScale but ordinalAggregation "
                    + "is not declared — declare 'expectedValue' "
                    + "(probability-weighted mean ladder position) or 'argmax' "
                    + "(position of the highest-probability option)")
        }
        if let aggregation = manifest.ordinalAggregation,
            !knownOrdinalAggregations.contains(aggregation)
        {
            violations.append(
                "unknown ordinalAggregation '\(aggregation)' — one of "
                    + "expectedValue, argmax")
        }
        // An inoperative per-control layer: reported so it is removed
        // deliberately. See ValidationControl.validationLayer for why it can
        // never be honoured.
        for control in manifest.validationControls ?? []
        where control.validationLayer != nil {
            violations.append(
                "validation control '\(control.concept)' declares "
                    + "validationLayer \(control.validationLayer ?? 0), which "
                    + "nothing reads: the cosine matrix compares every cell at "
                    + "ONE layer, so a per-control layer would conflate "
                    + "concept differences with depth differences. Remove the "
                    + "field; declare the study-wide validationLayer instead")
        }
        // The validation read layer is a measurement declaration (D4):
        // declaring an index AND a fraction is ambiguous, and both disagree
        // on any model whose depth differs from the one assumed.
        if let problem = ValidationLayerRule.violation(
            declaredLayer: manifest.validationLayer,
            declaredFraction: manifest.validationLayerFraction,
            declaredLayers: manifest.validationLayers,
            declaredFractions: manifest.validationLayerFractions)
        {
            violations.append(problem)
        }
        // Declared numeric parser: the registry entry IS a measurement
        // instrument, so a missing registry, an undefined/malformed parser,
        // or registry drift after pinning is a violation like markers drift.
        // A study that names no parser (and pins no hash) gains NOTHING here
        // (server `parser_pin_violations` twin).
        violations.append(contentsOf: ParserRegistry.pinViolations(manifest))
        // Declared exclusion rules are measurement declarations: a typo'd
        // rule id or a malformed range surfaces at verify — before any
        // behavior is measured — never first at analyze. Absent key = no
        // rules = nothing to check (server twin: Manifest.verify →
        // exclusions.rule_violations).
        violations.append(contentsOf: ExclusionEngine.violations(manifest.exclusionRules))
        // The declared EVALUATION SAMPLING DESIGN (review round 12): a
        // preregistration fact, so what a desk can check is checked at the
        // desk — a whole positive per-condition size, a seed that parses, and
        // a `rule` this build actually derives. The POPULATION check is
        // deliberately absent: at verify time the source run this design will
        // be drawn from need not exist, and it usually does not, since
        // declaring before running is the point. That check lives in
        // `EvaluateSubsample.selectedPositions`, where the records are.
        // ABSENT key = no declaration = no violations (server twin:
        // Manifest.verify → evaluate_subsample.declaration_violations).
        violations.append(
            contentsOf: EvaluateSubsample.declarationViolations(
                manifest.evaluationSampling))
        // …and the declaration against the INSTRUMENT that would draw it
        // (review round 13). The sampled evaluate is per-response coding ONLY
        // — the paired path refuses every sampling request unconditionally —
        // so a manifest carrying both a declaration and a PAIRED pinned
        // rubric describes a study that can never execute its own declared
        // design. Freezing is permanent and a frozen declaration can never be
        // cleared, so the incompatibility is caught here rather than at the
        // evaluate it would refuse every time. Either half absent = clean:
        // the declaration may legitimately precede the rubric (server twin:
        // Manifest.verify → evaluate_subsample.instrument_violations).
        violations.append(
            contentsOf: EvaluateSubsample.instrumentViolations(
                manifest.evaluationSampling,
                rubricText: pinnedRubricText(manifest),
                rubricFile: manifest.judgeRubricFile))
        // A study that measures the baseline agent alone and is judged with a
        // PAIRED rubric: paired judging compares a condition with the
        // baseline, and this study has one arm, so evaluate would refuse it
        // after the run. Caught here, before a freeze and a run are spent on
        // it (server twin: Manifest.verify → _baseline_only_rubric_violations).
        violations.append(contentsOf: baselineOnlyRubricViolations(manifest))
        return violations
    }

    /// The paired-rubric refusal for a study of the baseline alone: only when
    /// the study is that shape, its effective evaluation is judged, and its
    /// pinned rubric reads as paired. The mode is read the way evaluate forks
    /// (`EvaluateSubsample.rubricHonorsSampling`); an unreadable rubric is its
    /// own violation and a malformed one its own refusal.
    static func baselineOnlyRubricViolations(_ manifest: ExperimentManifest) -> [String] {
        guard isBaselineOnlyStudy(manifest),
            effectiveEvaluation(manifest)?.spec.kind == .pairedJudge,
            let text = pinnedRubricText(manifest),
            EvaluateSubsample.rubricHonorsSampling(text) == false
        else { return [] }
        return [
            VerificationRefusal.baselineOnlyPairedRubricViolation(
                rubricFile: manifest.judgeRubricFile)
        ]
    }

    /// The pinned judge rubric's bytes as text, or nil when there is no pin
    /// or it cannot be read.
    ///
    /// Unreadable reads as absent on purpose: a missing or unreadable rubric
    /// is already a verify violation of its own, and a second sentence about
    /// the same file would be noise. Drift is NOT special either — the bytes
    /// on disk are what a rerun would judge with, so they are what the mode
    /// is read from. Server twin: `evaluate_subsample.pinned_rubric_text`.
    static func pinnedRubricText(_ manifest: ExperimentManifest) -> String? {
        guard let file = manifest.judgeRubricFile, !file.isEmpty,
            let data = try? Data(contentsOf: resolveProjectPath(file))
        else { return nil }
        return String(data: data, encoding: .utf8)
    }

    private static let volatileFreezeKeys = [
        "status", "frozenAt", "freezeHash", "gitCommit", "frozenBy", "createdAt",
        "appVersion", "freezeForced", "forcedGatesSkipped",
        "capabilityBatteryNotApplied",
        "preregistrationHash", "preregistrationGeneratedHash",
    ]

    /// Keys this engine's encoder ALWAYS writes and the server OMITS when they
    /// hold their default — with the default itself, which is IDENTICAL on
    /// both engines. `multiAgentIncludeBaseline` defaults to true here
    /// (`ExperimentManifest.init`) and on the server (`Manifest.from_dict`);
    /// `recordTokenIDs` defaults to false on both. So absent-at-default and
    /// present-at-default describe the SAME study, and only a key-set
    /// comparison could disagree.
    ///
    /// Portability gap G1 (`docs/PORTABILITY-CONTRACTS.md`): a study authored
    /// ENTIRELY on the server — which is exactly what the cross-platform
    /// client does — carried neither key, so the post-freeze document
    /// comparison below read it as drifted and refused with the generic
    /// "changed after freeze", naming no field. Mac-authored studies frozen on
    /// the server were invisible to it, because their documents already
    /// carried both keys.
    ///
    /// Server twin: the omission is `experiment_store.create`'s key set (which
    /// stamps neither) plus `Manifest.from_dict`'s two defaults. A key added
    /// here must hold its default on BOTH engines — that is the whole licence
    /// for eliding it — and the pin that proves the server really elides it is
    /// `PortabilityContractTests.aServerAuthoredFrozenManifestVerifiesHere`
    /// over the fixture `test_a_python_authored_manifest_fixture_is_current`
    /// writes.
    static let defaultElidedFreezeKeys: [String: Bool] = [
        "multiAgentIncludeBaseline": true,
        "recordTokenIDs": false,
    ]

    /// Drop each `defaultElidedFreezeKeys` entry that is PRESENT and holds its
    /// default. Applied to both sides, so absent ≡ present-at-default while a
    /// present NON-default value still differs from an absence (the server
    /// omits only at the default, so an omission means the default and a
    /// non-default value really is a change).
    private static func droppingDefaultElidedKeys(
        _ object: [String: Any]
    ) -> [String: Any] {
        var result = object
        for (key, defaultValue) in defaultElidedFreezeKeys
        where (result[key] as? Bool) == defaultValue {
            result.removeValue(forKey: key)
        }
        return result
    }

    /// Post-freeze verification for SERVER-frozen manifests. Swift cannot
    /// reproduce Python's canonical JSON byte-for-byte, so the server writes
    /// `freeze-canonical.json` — the exact bytes it hashed. The contract:
    /// sha256(file bytes) == freezeHash, AND the file's parsed content equals
    /// the manifest minus the volatile freeze stamps (compared as parsed JSON,
    /// with explicit nulls stripped — Python writes `null` where Swift omits
    /// the key — and with `defaultElidedFreezeKeys` dropped at their default,
    /// which is the same class of difference one level up: a key one engine
    /// writes and the other elides, both meaning the same thing).
    ///
    /// The two normalizations are DELIBERATELY NOT part of
    /// `comparableFreezeObject`: that function also backs
    /// `canonicalManifestBodyHash`, a value shown to researchers, and moving
    /// it would change a displayed fingerprint for every existing manifest to
    /// close a gap that only this comparison has.
    private static func serverFreezeCanonicalViolations(
        _ manifest: ExperimentManifest, freezeHash: String
    ) -> [String] {
        let canonicalURL = directory.appending(
            components: manifest.name, "freeze-canonical.json")
        guard let canonicalData = try? Data(contentsOf: canonicalURL) else {
            return [
                "server-frozen manifest has no freeze-canonical.json — legacy server "
                    + "freezes must be re-frozen on the server to restore post-freeze "
                    + "verification"
            ]
        }
        let liveHash = SHA256.hash(data: canonicalData)
            .map { String(format: "%02x", $0) }.joined()
        guard liveHash == freezeHash else {
            return ["manifest content changed after freeze (hash mismatch)"]
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        // The file document: a key the server froze that this build does not
        // model is still in the manifest, so it is compared rather than
        // reported as a difference nobody made.
        guard
            let canonicalObject = comparableFreezeObject(canonicalData)
                .map(droppingDefaultElidedKeys),
            let manifestData = try? encoder.encode(ManifestFileDocument(manifest)),
            let manifestObject = comparableFreezeObject(manifestData)
                .map(droppingDefaultElidedKeys)
        else {
            return ["manifest content changed after freeze (hash mismatch)"]
        }
        guard !(canonicalObject as NSDictionary).isEqual(to: manifestObject) else {
            return []
        }
        // NAME the differing fields. The generic line sent a reader looking
        // for tampering when the difference was two keys nobody had edited
        // (G1); the same reuse the remote-freeze identity check already makes
        // of `manifestFieldMismatches` costs nothing and ends that.
        let mismatches = manifestFieldMismatches(
            local: manifestObject, server: canonicalObject)
        return [
            "manifest content changed after freeze — the manifest differs from "
                + "freeze-canonical.json in: "
                + (mismatches.isEmpty
                    ? "no top-level key (a nested value differs)"
                    : mismatches.joined(separator: "; "))
        ]
    }

    private static func comparableFreezeObject(_ data: Data) -> [String: Any]? {
        guard var object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else { return nil }
        for key in volatileFreezeKeys { object.removeValue(forKey: key) }
        return strippingNulls(object) as? [String: Any]
    }

    private static func strippingNulls(_ value: Any) -> Any {
        if let dictionary = value as? [String: Any] {
            var result: [String: Any] = [:]
            for (key, entry) in dictionary where !(entry is NSNull) {
                result[key] = strippingNulls(entry)
            }
            return result
        }
        if let array = value as? [Any] {
            return array.map(strippingNulls)
        }
        return value
    }

    // MARK: - Remote-freeze manifest identity (document-level comparison)

    /// Raw bytes of the named experiment's manifest file, or nil when it does
    /// not exist. This is "the manifest on screen" for the remote-freeze
    /// identity check — the document as stored, not the decoded model (so
    /// nothing is lost or reordered before comparison).
    public static func manifestData(name: String) -> Data? {
        try? Data(contentsOf: manifestURL(name))
    }

    /// Outcome of comparing two manifest DOCUMENTS (raw JSON bytes) with the
    /// SAME canonicalization the frozenBy:"server" freeze-canonical
    /// verification uses: the volatile freeze-stamp keys
    /// (`volatileFreezeKeys`) removed and explicit nulls stripped, then
    /// parsed-JSON equality. Both documents are canonicalized by THIS engine
    /// — same-engine canonicalization of two documents is well-defined; a
    /// cross-engine byte-canonical hash deliberately does not exist.
    public enum ManifestDocumentComparison: Sendable, Equatable {
        case equal
        /// Field-level mismatch lines (top-level keys that differ; array
        /// valued keys carry element counts).
        case different([String])
        /// One side is not a JSON object — nothing meaningful to compare.
        case unparseable
    }

    /// Compare the LOCAL displayed manifest document against the SERVER's
    /// same-named manifest body, modulo the volatile freeze stamps.
    public static func compareManifestDocuments(
        local: Data, server: Data
    ) -> ManifestDocumentComparison {
        guard
            let localObject = comparableFreezeObject(local),
            let serverObject = comparableFreezeObject(server)
        else { return .unparseable }
        if (localObject as NSDictionary).isEqual(to: serverObject) {
            return .equal
        }
        return .different(
            manifestFieldMismatches(local: localObject, server: serverObject))
    }

    /// One human line per differing TOP-LEVEL key, sorted by key: which side
    /// has it, or that both do but the values differ (with element counts for
    /// array-valued keys — "conditions: differs (local 3, server 5)").
    static func manifestFieldMismatches(
        local: [String: Any], server: [String: Any]
    ) -> [String] {
        var lines: [String] = []
        for key in Set(local.keys).union(server.keys).sorted() {
            switch (local[key], server[key]) {
            case (nil, nil):
                continue
            case (let value?, nil):
                lines.append("\(key): local only\(arrayCountSuffix(value))")
            case (nil, let value?):
                lines.append("\(key): server only\(arrayCountSuffix(value))")
            case (let localValue?, let serverValue?):
                if jsonValuesEqual(localValue, serverValue) { continue }
                if let localArray = localValue as? [Any],
                    let serverArray = serverValue as? [Any]
                {
                    lines.append(
                        "\(key): differs (local \(localArray.count), "
                            + "server \(serverArray.count))")
                } else {
                    lines.append("\(key): differs")
                }
            }
        }
        return lines
    }

    private static func arrayCountSuffix(_ value: Any) -> String {
        guard let array = value as? [Any] else { return "" }
        return " (\(array.count) item\(array.count == 1 ? "" : "s"))"
    }

    /// Foundation JSON values (NSDictionary/NSArray/NSNumber/NSString/NSNull)
    /// compare correctly through `isEqual` — both sides came from
    /// JSONSerialization, so this is parsed-JSON equality.
    private static func jsonValuesEqual(_ a: Any, _ b: Any) -> Bool {
        (a as AnyObject).isEqual(b as AnyObject)
    }

    /// SHA-256 over the canonicalized manifest body (volatile stamps removed,
    /// nulls stripped, sorted keys) — a SAME-ENGINE display fingerprint so a
    /// researcher can confirm a server-only copy against something real.
    /// Never a cross-engine freeze hash; never persisted.
    public static func canonicalManifestBodyHash(_ data: Data) -> String? {
        guard
            let object = comparableFreezeObject(data),
            let canonical = try? JSONSerialization.data(
                withJSONObject: object, options: [.sortedKeys])
        else { return nil }
        return sha256Hex(canonical)
    }

    /// Canonical content hash: the manifest minus its lifecycle fields,
    /// encoded with sorted keys. `createdAt` is a lifecycle field like the
    /// rest — two manifests differing only in creation time describe the
    /// same study, and every sibling canonicalization (`volatileFreezeKeys`,
    /// the server's `content_hash` and `manifest_diff`) already excludes it;
    /// this hash was the lone holdout until 2026-08-17. Cleared to "" (not a
    /// dropped key) so `StudyTemplate.strippedBody` bodies — already "" —
    /// hash unchanged.
    public static func manifestHash(_ manifest: ExperimentManifest) -> String {
        var canonical = manifest
        canonical.createdAt = ""
        return legacyManifestHash(canonical)
    }

    /// The pre-2026-08-17 canonicalization, which treated `createdAt` as
    /// content. Kept ONLY so artifacts stamped under it — Swift-frozen
    /// `freezeHash`, native runs' `experiment-hash.txt` — keep verifying
    /// without a false "changed after freeze"/"different epoch" alarm.
    /// Swift-only compat: the server's hash never included `createdAt`, so
    /// there is no server twin. Never stamp new artifacts with this.
    static func legacyManifestHash(_ manifest: ExperimentManifest) -> String {
        contentHash(manifest, coveringCarriedSelection: false)
    }

    /// What this engine's freeze stamps: `manifestHash`, covering in addition
    /// the selection keys this build carries without modelling
    /// (`CarriedSelection`), so a frozen study's marker, answer counts, and
    /// judgment run cannot change unnoticed. The same value as `manifestHash`
    /// for every study that has none, which is every study an earlier Mac
    /// build froze.
    static func freezeContentHash(_ manifest: ExperimentManifest) -> String {
        var canonical = manifest
        canonical.createdAt = ""
        return contentHash(canonical, coveringCarriedSelection: true)
    }

    /// Carried selection keys are outside `manifestHash` because it also
    /// stamps runs: a run made before this build carried them was stamped
    /// without them, and stays a run of the same study.
    private static func contentHash(
        _ manifest: ExperimentManifest, coveringCarriedSelection: Bool
    ) -> String {
        var canonical = manifest
        if !coveringCarriedSelection {
            for index in canonical.conditions.indices {
                canonical.conditions[index].selection?.carried = CarriedSelection()
            }
        }
        canonical.status = .draft
        canonical.frozenAt = nil
        canonical.freezeHash = nil
        canonical.frozenBy = nil
        canonical.gitCommit = nil
        canonical.appVersion = nil
        canonical.freezeForced = nil
        canonical.forcedGatesSkipped = nil
        canonical.capabilityBatteryNotApplied = nil
        canonical.preregistrationHash = nil
        canonical.preregistrationGeneratedHash = nil
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = (try? encoder.encode(canonical)) ?? Data()
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// Pins the neutral corpus's current hash into the manifest when the
    /// corpus exists on disk. Called at attach: extraction denominates
    /// norm-unit alphas against this corpus, so it is a pinned input even
    /// when confound projection is off. Returns the pinned hash, if any.
    @discardableResult
    public static func pinNeutralCorpus(
        into manifest: inout ExperimentManifest
    ) -> String? {
        let url = VectorCatalog.projectRoot.appending(
            components: "prompts", "neutral", "corpus.jsonl")
        guard let (_, hash) = try? StimulusSet.loadTexts(url: url) else { return nil }
        manifest.neutralCorpusHash = hash
        return hash
    }

    @discardableResult
    public static func pinTaskPrompts(
        _ file: String, into manifest: inout ExperimentManifest,
        workspaceRoot: URL = ExperimentStore.workspaceRoot
    ) throws -> String {
        // Same resolution as verify() (root-override aware — the study-pack
        // import pins under the test seam and any future root override).
        let url = resolveProjectPath(file, root: workspaceRoot)
        guard let data = try? Data(contentsOf: url) else {
            // Typed at the PIN, not only at the run (2026-08-18): the run
            // loop's twin (`ExperimentTasks.loadTaskPrompts`) has thrown this
            // exact sentence as a `missingPrerequisite` refusal since step 7,
            // while the pin verb that an agent hits FIRST threw it bare — so
            // the same rule answered `refused`/65 with a runnable repair at
            // run time and `failed`/70 with "read the reason" at pin time.
            // Same gate, same sentence, same repair as the twin.
            throw ExperimentError.refusing(
                .missingPrerequisite,
                "task prompt file not found: \(url.path)",
                repair: "author \(file) as {\"id\": …, \"prompt\": …} JSONL rows, "
                    + "then steerlab-cli experiment pin-prompts "
                    + "\(manifest.name) \(file)")
        }
        return try pinTaskPrompts(file, data: data, into: &manifest)
    }

    /// Validate and pin exactly the bytes an authoring transaction will publish.
    /// The caller owns filesystem publication; this helper performs no I/O.
    @discardableResult
    public static func pinTaskPrompts(
        _ file: String, data: Data, into manifest: inout ExperimentManifest
    ) throws -> String {
        // Same parser the run loop uses (`{"prompt": …}` or `{"text": …}`
        // rows plus science-layer keys) — the historical text-only loader
        // refused valid choice files the run loop accepts. The hash is the
        // raw file bytes either way, so existing pins stay valid.
        _ = try ExperimentTasks.parseTaskPrompts(data)
        let hash = sha256Hex(data)
        manifest.taskPromptsFile = file
        manifest.taskPromptsHash = hash
        return hash
    }

    /// The draft-gated entry to the task-prompts pin — the store twin of the
    /// Studies panel's setup save and of the CLI's `experiment pin-prompts`
    /// (WP0 step 5½: until it existed, "pin a prompt set" was a remedy only
    /// the GUI could perform, and a headless agent could not author a study
    /// that measures anything).
    ///
    /// Deliberately the same shape as `setCapabilityBatteryFile`: nil/empty
    /// CLEARS the pin, anything else goes through the ONE validating pin
    /// helper (`pinTaskPrompts`) so a GUI-authored and a CLI-authored study
    /// carry byte-identical `taskPromptsFile` + `taskPromptsHash`.
    @discardableResult
    public static func setTaskPromptsFile(
        _ file: String?, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            let trimmed = file?.trimmingCharacters(in: .whitespacesAndNewlines)
            guard let path = trimmed, !path.isEmpty else {
                manifest.taskPromptsFile = nil
                manifest.taskPromptsHash = nil
                return
            }
            _ = try pinTaskPrompts(path, into: &manifest)
        }
    }

    /// The explicit `evaluation` block a draft write produces from the pins
    /// (2026-07-22 incident: the rubric-FILE + judges path never wrote one,
    /// and a frozen study died at the evaluate stage).
    ///
    /// HOISTED from `ExperimentPanel` (WP0 step 5½): it was already static
    /// and pure, but it lived in view-adjacent code, so the headless
    /// `experiment pin-rubric` verb would have had to re-derive the rule —
    /// two implementations of "what did the researcher declare", and the one
    /// the paper's study used would not be the one the panel wrote.
    /// `ExperimentPanel.evaluationDeclaration` now forwards here.
    ///
    /// Pinned judges + a chosen rubric file ARE a paired-judge declaration
    /// (kind pairedJudge; judgeModel and judgePrompt empty — the manifest
    /// carries the judges, the pinned file the rubric). Without the pin
    /// pair, inline text declares a draft-only inline evaluation, and
    /// nothing declares none.
    public static func evaluationDeclaration(
        judges: [ExperimentManifest.JudgeRef],
        rubricFile: String,
        inlineRubric: String,
        structuredPrompt: String?,
        inlineJudgeModel: String
    ) -> ExperimentManifest.EvaluationSpec? {
        let rubric = rubricFile.trimmingCharacters(in: .whitespacesAndNewlines)
        if !judges.isEmpty, !rubric.isEmpty {
            return ExperimentManifest.EvaluationSpec(
                kind: .pairedJudge, judgeModel: "", judgePrompt: "",
                structuredPrompt: structuredPrompt)
        }
        let inline = inlineRubric.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !inline.isEmpty else { return nil }
        return ExperimentManifest.EvaluationSpec(
            kind: .pairedJudge, judgeModel: inlineJudgeModel,
            judgePrompt: inline, structuredPrompt: structuredPrompt)
    }

    /// The draft-gated judge-rubric pin — the store twin of the Studies
    /// panel's rubric picker + judge rows, and of `experiment pin-rubric`.
    ///
    /// Pins the rubric FILE at its current bytes through `JudgeRubricStore`
    /// (the same hash the panel writes), optionally replaces the judge panel,
    /// and — exactly as the panel save does — writes the explicit
    /// `evaluation` declaration the pin pair implies, so a CLI-authored
    /// judged study cannot reach freeze in the 2026-07-22 shape (pins
    /// present, declaration absent). A nil/empty `file` clears the pin and
    /// re-derives the declaration from what is left.
    ///
    /// `judges == nil` keeps the manifest's existing panel; an empty array
    /// clears it. Judge rows are normalised through
    /// `keepingKindOwnedFields()`, the one write funnel, so no path can leak
    /// a kind-foreign pin (a local judge carrying `provider`).
    @discardableResult
    public static func setJudgeRubric(
        file: String?, judges: [ExperimentManifest.JudgeRef]? = nil,
        experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            let trimmed =
                (file ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty {
                manifest.judgeRubricFile = nil
                manifest.judgeRubricHash = nil
            } else {
                try JudgeRubricStore.pin(trimmed, into: &manifest)
            }
            if let judges {
                let cleaned = judges
                    .map { $0.keepingKindOwnedFields() }
                    .filter {
                        !$0.name.trimmingCharacters(in: .whitespacesAndNewlines)
                            .isEmpty
                    }
                manifest.judges = cleaned.isEmpty ? nil : cleaned
            }
            manifest.evaluation = evaluationDeclaration(
                judges: manifest.judges ?? [],
                rubricFile: manifest.judgeRubricFile ?? "",
                inlineRubric: manifest.evaluation?.judgePrompt ?? "",
                structuredPrompt: manifest.evaluation?.structuredPrompt,
                inlineJudgeModel: manifest.evaluation?.judgeModel ?? manifest.modelID)
        }
    }

    /// Pin a NAMED capability battery file by path + SHA-256, validating at
    /// pin time the JSONL row shape the battery runner (`CapabilityBattery`)
    /// will load — the ONE validating pin helper for every path that pins a
    /// battery the manifest names (study-pack auto-pin today; pickers next),
    /// so a shape-garbage battery refuses NOW instead of at run time.
    /// Distinct from `pinCapabilityBattery(into:)` below, which pins the
    /// manifest's existing file-or-default for the validate/freeze evidence
    /// path without changing that path's non-throwing contract.
    @discardableResult
    public static func pinCapabilityBattery(
        _ file: String, into manifest: inout ExperimentManifest
    ) throws -> String {
        let url = resolveProjectPath(file)
        guard let data = try? Data(contentsOf: url) else {
            throw ExperimentError(
                reason: "capability battery file not found: \(url.path)")
        }
        if let problem = PinShapeValidation.capabilityBatteryShapeProblem(
            data, file: file)
        {
            throw ExperimentError(reason: problem)
        }
        let hash = sha256Hex(data)
        manifest.capabilityBatteryFile = file
        manifest.capabilityBatteryHash = hash
        return hash
    }

    /// The draft-gated UI entry to the battery pin: pin a named battery file
    /// (shape-validated, hashed) or clear back to the engine default with
    /// nil. Wraps `pinCapabilityBattery(_:into:)` — the ONE validating pin
    /// helper — through the same gate every science-manifest setter uses,
    /// so the picker cannot write what verify would refuse.
    @discardableResult
    public static func setCapabilityBatteryFile(
        _ file: String?, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            let trimmed = file?.trimmingCharacters(in: .whitespacesAndNewlines)
            guard let path = trimmed, !path.isEmpty else {
                manifest.capabilityBatteryFile = nil
                manifest.capabilityBatteryHash = nil
                return
            }
            _ = try pinCapabilityBattery(path, into: &manifest)
        }
    }

    /// Pin a fitted RepE reader artifact by workspace path (audit
    /// 2026-08-01: `readerRefs` had no writer, so the reader-instrument
    /// button gated on a list nothing could populate). Decodes through the
    /// REAL `RepEReader.Artifact` loader (review P1: a loose field
    /// inspection pins artifacts the scorer cannot load), then refuses
    /// what is context-free at pin time — a missing file, a non-reader or
    /// unloadable artifact, a reader fitted on a different model, an
    /// artifact carrying no revision, or a revision that contradicts the
    /// study's pin. Substrate is deliberately NOT refused here: a
    /// server-destined study legitimately pins a server-fitted reader the
    /// LOCAL verify flags, and the substrate check belongs to the engine
    /// that freezes. Re-pinning a concept replaces its entry.
    @discardableResult
    public static func pinReader(
        path: String, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            let url = resolveProjectPath(path)
            guard let data = try? Data(contentsOf: url) else {
                throw ExperimentError(
                    reason: "reader artifact not found: \(url.path)")
            }
            let artifact: RepEReader.Artifact
            do {
                artifact = try JSONDecoder().decode(
                    RepEReader.Artifact.self, from: data)
            } catch {
                throw ExperimentError(
                    reason: "'\(path)' is not a loadable "
                        + "\(RepEReader.artifactType) artifact — pin the "
                        + "reader JSON a fit run wrote, not a steering "
                        + "vector or sidecar. Details: \(error)")
            }
            guard artifact.modelID == manifest.modelID else {
                throw ExperimentError(
                    reason: "reader '\(artifact.concept)' was fitted on "
                        + "\(artifact.modelID), not the study model "
                        + "\(manifest.modelID) — readers measure nothing on "
                        + "a model they were not fitted on")
            }
            guard let revision = artifact.revision, !revision.isEmpty else {
                throw ExperimentError(
                    reason: "reader '\(artifact.concept)' carries no model "
                        + "revision — readers bind to exact fitted bytes")
            }
            if let pinned = manifest.modelRevision, revision != pinned {
                throw ExperimentError(
                    reason: "reader '\(artifact.concept)' was fitted on "
                        + "revision \(revision.prefix(12))…, not the study's "
                        + "pinned \(pinned.prefix(12))…")
            }
            var refs = manifest.readerRefs ?? []
            refs.removeAll { $0.concept == artifact.concept }
            refs.append(
                ExperimentManifest.ReaderRef(
                    path: path, hash: sha256Hex(data),
                    concept: artifact.concept))
            manifest.readerRefs = refs
        }
    }

    /// Remove one concept's pinned reader; an emptied list stores as ABSENT.
    /// If the reader instrument would be orphaned by the removal (verify
    /// refuses `repeReaderScore` with no pinned readers), it is removed in
    /// the same write — one edit, never an invalid intermediate manifest.
    @discardableResult
    public static func removeReader(
        concept: String, experimentName: String
    ) throws -> ExperimentManifest {
        try updateDraft(name: experimentName) { manifest in
            var refs = manifest.readerRefs ?? []
            refs.removeAll { $0.concept == concept }
            manifest.readerRefs = refs.isEmpty ? nil : refs
            if refs.isEmpty,
                var instruments = manifest.outcomeInstruments,
                instruments.contains("repeReaderScore")
            {
                instruments.removeAll { $0 == "repeReaderScore" }
                manifest.outcomeInstruments =
                    instruments.isEmpty ? nil : instruments
            }
        }
    }

    /// Pins grand-mean concepts into a draft manifest. Each target pins its
    /// own `prompts/emotions/<name>/stories.jsonl` hash as stimulusSetHash,
    /// AND the manifest pins the grand-mean corpus (population membership +
    /// every member's hash): the vector is mean(concept) − mean(corpus), so
    /// the population is part of the recipe. `corpusConcepts` widens the
    /// population beyond the attached targets (targets are always members);
    /// the emotion paper's default reading position (mean from token 50)
    /// applies when no pooling token is given.
    public static func attachGrandMeanConcepts(
        _ concepts: [String],
        corpusConcepts: [String] = [],
        poolFromToken: Int? = nil,
        /// See `attachConcept` — nil is the legacy raw rendering.
        extractionRendering: ExtractionRendering? = nil,
        /// An already-declared position (see `declaredReadingPosition`). nil
        /// keeps the emotion recipe's own pooled policy, token 50.
        readingPosition: ReadingPosition? = nil,
        into manifest: inout ExperimentManifest
    ) throws {
        var members: [String] = []
        var seen = Set<String>()
        for name in (manifest.grandMeanCorpus?.concepts ?? []) + corpusConcepts + concepts
        where seen.insert(name).inserted {
            members.append(name)
        }
        var hashes: [String: String] = [:]
        for member in members {
            guard let hash = storiesHash(for: member) else {
                throw ExperimentError(
                    reason: "no stories.jsonl for grand-mean corpus member '\(member)' "
                        + "under prompts/emotions/")
            }
            hashes[member] = hash
        }
        for concept in concepts {
            guard let hash = hashes[concept] else { continue }  // targets are members
            let options = ExtractionOptions(
                method: .emotionGrandMean,
                // A DECLARED position wins over the method's pool policy —
                // that is the point of declaring one.
                readingPosition: readingPosition
                    ?? .meanFromToken(poolFromToken ?? 50),
                extractionRendering: extractionRendering)
            manifest.concepts.removeAll { $0.name == concept }
            manifest.concepts.append(
                makeConceptRef(name: concept, stimulusSetHash: hash, options: options))
        }
        manifest.grandMeanCorpus = .init(concepts: members, hashes: hashes)
    }

    // MARK: - Validation evidence

    /// The inputs a `validate` run actually certifies: vectors depend on
    /// (model, revision, pinned concepts + options, neutral corpus) and on
    /// nothing else — conditions and sampling settings are deliberately out
    /// of scope, so adding a condition does not invalidate prior validation.
    private struct ValidationScope: Codable {
        var modelID: String
        var modelRevision: String?
        var concepts: [ExperimentManifest.ConceptRef]
        var neutralCorpusHash: String?
        /// The population defines the grand-mean vectors: changing corpus
        /// membership or any member's stories invalidates validation. Nil is
        /// omitted from the encoding, so legacy scope hashes are unchanged.
        var grandMeanCorpus: ExperimentManifest.GrandMeanCorpus?
        /// Appended ONLY when the manifest has variant conditions (the
        /// battery is validation evidence for variants, so a battery change
        /// invalidates their validation). Nil is omitted from the encoding,
        /// so legacy and non-variant scope hashes are unchanged. The server
        /// extends its scope-hash function the same way — equivalent scope
        /// semantics, engine-local hashing.
        var capabilityBatteryHash: String?
        /// Appended ONLY when a validation depth is declared (any of the
        /// four D4 fields): evidence validated at one depth does not certify
        /// a manifest that now declares different depths, so the declaration
        /// enters the scope. Nil is omitted, so undeclared-legacy scope
        /// hashes are unchanged. Server twin: the `validationDepths` payload
        /// key in `validation_scope_hash`.
        var validationDepths: ValidationDepths?

        struct ValidationDepths: Codable {
            var validationLayer: Int?
            var validationLayerFraction: Double?
            var validationLayers: [Int]?
            var validationLayerFractions: [Double]?
        }
    }

    static func validationScopeHash(_ manifest: ExperimentManifest) -> String {
        let scope = ValidationScope(
            modelID: manifest.modelID, modelRevision: manifest.modelRevision,
            concepts: manifest.concepts, neutralCorpusHash: manifest.neutralCorpusHash,
            grandMeanCorpus: manifest.grandMeanCorpus.map {
                .init(concepts: $0.concepts.sorted(), hashes: $0.hashes)
            },
            capabilityBatteryHash: manifest.variantConditions.isEmpty
                ? nil
                : manifest.capabilityBatteryHash,
            validationDepths: manifest.validationLayer == nil
                && manifest.validationLayerFraction == nil
                && manifest.validationLayers == nil
                && manifest.validationLayerFractions == nil
                ? nil
                : .init(
                    validationLayer: manifest.validationLayer,
                    validationLayerFraction: manifest.validationLayerFraction,
                    validationLayers: manifest.validationLayers,
                    validationLayerFractions: manifest.validationLayerFractions))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = (try? encoder.encode(scope)) ?? Data()
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// The newest `validate` run whose manifest snapshot matches this
    /// manifest's validation scope, if any. The experiment name is not part
    /// of the scope: a duplicate with identical pins inherits the evidence.
    ///
    /// `runSubstrate` (Mac-authority mode, 2026-07-21) is the engine the
    /// study's measured runs will execute on — the substrate the evidence
    /// must certify. Default: this engine (freeze-where-you-run, the
    /// historical rule). A local freeze of a study that will RUN on the
    /// server passes `WorkspaceScoping.serverSubstrate`, so an imported
    /// server validate run (evidence bundle brought home) counts — it is
    /// substrate-MATCHED for those runs, while this engine's own evidence
    /// then does not count.
    public static func validationEvidence(
        for manifest: ExperimentManifest,
        runSubstrate: String = ExperimentStore.evidenceSubstrate
    ) -> URL? {
        let scope = validationScopeHash(manifest)
        let fm = FileManager.default
        guard
            let entries = try? fm.contentsOfDirectory(
                at: runsDirectory, includingPropertiesForKeys: nil)
        else { return nil }
        for entry in entries.sorted(by: { $0.lastPathComponent > $1.lastPathComponent }) {
            guard
                entry.lastPathComponent.range(
                    of: #"-validate(-\d+)?$"#, options: .regularExpression) != nil,
                let data = try? Data(
                    contentsOf: entry.appending(component: "experiment.json")),
                let snapshot = try? JSONDecoder().decode(
                    ExperimentManifest.self, from: data),
                validationScopeHash(snapshot) == scope,
                isCompleteValidationRun(entry, scope: scope, runSubstrate: runSubstrate)
            else { continue }
            return entry
        }
        return nil
    }

    /// `vacuousConcepts` names the eligible concepts this run scored no
    /// held-out probe for; pass `[]` (the default) when every eligible
    /// concept was probed. It is ALWAYS stamped, so a run written by this
    /// code is self-describing and an ABSENT key means "legacy evidence".
    public static func writeValidationEvidence(
        for manifest: ExperimentManifest,
        runDirectory: URL,
        capabilityBattery: [CapabilityBatteryConditionResult]? = nil,
        vacuousConcepts: [String] = []
    ) throws {
        let evidence = ValidationEvidenceFile(
            schemaVersion: 1,
            task: "validate",
            completedAt: ISO8601DateFormatter().string(from: Date()),
            validationScopeHash: validationScopeHash(manifest),
            substrate: evidenceSubstrate,
            reportFile: "validation-report.json",
            batteryResults: capabilityBattery,
            vacuousConcepts: vacuousConcepts.sorted())
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(evidence).write(
            to: runDirectory.appending(component: "validation-evidence.json"),
            options: .atomic)
    }

    /// Capability-battery results stamped in a validate run's evidence file
    /// (key "batteryResults"), or nil when the evidence is legacy/missing.
    /// Used by the freeze variant gate and surfaced to reports.
    public static func validationEvidenceBatteryResults(
        at runDirectory: URL
    ) -> [CapabilityBatteryConditionResult]? {
        guard
            let data = try? Data(
                contentsOf: runDirectory.appending(component: "validation-evidence.json")),
            let evidence = try? JSONDecoder().decode(ValidationEvidenceFile.self, from: data)
        else { return nil }
        return evidence.batteryResults
    }

    /// Whether a pinned concept OWES a held-out probe at validate time.
    ///
    /// False for directions that were never read off a concept's stimuli —
    /// an OptVec vector (its evidence is the eval run's eval.json, OptVec
    /// plan §6), an imported Gemma Scope SAE decoder row (its evidence is
    /// the roster's discovery snapshot + qualification), and any artifact
    /// pin whose source method cannot be resolved. Asking those for a
    /// `validation.jsonl` invents an obligation they can never meet.
    /// Server twin: `ExtractionMethod.has_source_concept`.
    static func owesHeldOutProbe(_ ref: ExperimentManifest.ConceptRef) -> Bool {
        guard let effective = ref.effectiveMethod else { return false }
        return effective.hasSourceConcept
    }

    /// Workspace-relative path of the `validation.jsonl` a pinned concept's
    /// held-out probe reads — the DATA concept's file, resolved by the
    /// effective method's family (an artifact-pinned "crit-gm" reads
    /// "crit"'s). Named in refusals so the remedy is a real file path.
    static func heldOutProbePath(_ ref: ExperimentManifest.ConceptRef) -> String {
        conceptValidationRelativePath(
            name: ref.dataConcept,
            isPaired: (ref.effectiveMethod ?? ref.options.method).isPaired)
    }

    /// Concepts the relied-upon validate evidence scored NO held-out probe
    /// for — VACUOUS evidence (2026-08-17 firewall repair).
    ///
    /// The default state of a seeded workspace is that no concept has a
    /// `validation.jsonl`, so `validate` completed as a no-op and its run
    /// satisfied the `validateEvidence` freeze gate: an unforced, unstamped
    /// freeze was indistinguishable from a validated one, while `data check`
    /// called the same missing file a blocker. `validate` now stamps what it
    /// could not probe and this reads the stamp back.
    ///
    /// Returns [] when there is no matching evidence at all (the plain
    /// missing-evidence gate covers that), when the evidence predates the
    /// stamp (legacy runs keep passing, by design), or when every eligible
    /// concept was probed. Server twin:
    /// `experiment_store._vacuous_validate_evidence`.
    static func vacuousValidationEvidence(
        for manifest: ExperimentManifest,
        runSubstrate: String = ExperimentStore.evidenceSubstrate
    ) -> [String] {
        guard
            let directory = validationEvidence(for: manifest, runSubstrate: runSubstrate),
            let data = try? Data(
                contentsOf: directory.appending(component: "validation-evidence.json")),
            let evidence = try? JSONDecoder().decode(ValidationEvidenceFile.self, from: data),
            let vacuous = evidence.vacuousConcepts
        else { return [] }
        // Only concepts this manifest still pins matter: evidence is matched
        // by SCOPE, and a duplicate that dropped a concept inherits it.
        let pinned = Set(manifest.concepts.map(\.name))
        return vacuous.filter(pinned.contains).sorted()
    }

    /// The `validateEvidence` gate's refusal text when the matching validate
    /// run is VACUOUS, naming the exact files that would make it real.
    /// nil when the evidence is not vacuous. Shared by `freeze`, the forced
    /// path, and `freezeReadiness`, so the three cannot disagree.
    static func vacuousValidationEvidenceProblem(
        for manifest: ExperimentManifest,
        runSubstrate: String = ExperimentStore.evidenceSubstrate
    ) -> String? {
        let vacuous = vacuousValidationEvidence(
            for: manifest, runSubstrate: runSubstrate)
        guard !vacuous.isEmpty else { return nil }
        guard
            let repair = vacuousValidationRepairAction(
                for: manifest, vacuousConcepts: vacuous)
        else { return nil }
        return "the matching validate run scored NO held-out probe for "
            + "concept(s) \(vacuous.joined(separator: ", ")) — it is VACUOUS "
            + "evidence, not validation. " + repair
    }

    /// The remedy half of the vacuous-evidence refusal, split out (WP0 step
    /// 2) so the `validateEvidence` gate can carry the file-path remedy as a
    /// machine-readable `repairAction` without a second copy of the paths.
    /// Composition is byte-preserving: problem-sentence + " " + this string
    /// is the message this gate has thrown since 2026-08-17.
    static func vacuousValidationRepairAction(
        for manifest: ExperimentManifest, vacuousConcepts: [String]
    ) -> String? {
        guard !vacuousConcepts.isEmpty else { return nil }
        let byName = Dictionary(
            manifest.concepts.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
        let paths = vacuousConcepts.compactMap { byName[$0].map(heldOutProbePath) }
        return "Author the never-named scenarios "
            + "(\(paths.joined(separator: ", "))) as "
            + "{\"text\": …, \"expresses\": true|false} rows and re-run "
            + "'steerlab-cli experiment validate \(manifest.name)', or freeze "
            + "--force to record an unvalidated experiment"
    }

    /// The EXECUTABLE form of the vacuous-evidence repair (WP0 step 7, P5).
    ///
    /// Identical to `vacuousValidationRepairAction` plus the step it was
    /// missing: `attach` re-pins `validationHash`, which `attach` set to
    /// explicitly-absent when the file did not exist. Without it the sequence
    /// the refusal asks for — author the file, re-run validate — refuses at
    /// the pin surface instead of validating, which is the loop dry run #1
    /// could not escape.
    ///
    /// Kept SEPARATE from the prose version deliberately: the prose is the
    /// cross-engine refusal string and is asserted byte-for-byte on both
    /// engines, so extending it would be a contract change; the repairAction
    /// is a machine field the envelope carries and can say more.
    static func vacuousValidationMachineRepair(
        for manifest: ExperimentManifest, vacuousConcepts: [String],
        runSubstrate: String = ExperimentStore.evidenceSubstrate
    ) -> String? {
        guard let prose = vacuousValidationRepairAction(
            for: manifest, vacuousConcepts: vacuousConcepts)
        else { return nil }
        guard !vacuousConcepts.isEmpty else { return prose }
        // The two halves name DIFFERENT binaries on purpose: authoring
        // (`attach`) is Mac-authority and only `steerlab-cli` has it, while
        // the evidence the gate then reads must come from the RUN substrate
        // — see `validateCLI(forRunSubstrate:)`.
        return prose + " — and note the ORDER: authoring the file makes it "
            + "\"appear after attach\" against a pin that recorded its "
            + "absence, so re-pin it first: steerlab-cli experiment attach "
            + "\(manifest.name) \(vacuousConcepts.joined(separator: " ")) && "
            + "\(validateCLI(forRunSubstrate: runSubstrate)) experiment "
            + "validate \(manifest.name)"
    }

    /// Which CLI can PRODUCE validate evidence for a given run substrate.
    ///
    /// Gate-5 dry run #2 (P2): under `freeze --run-substrate server` the
    /// `validateEvidence` gate reads evidence stamped with the SERVER
    /// substrate, and evidence from this engine will never satisfy it — but
    /// the refusal's repair named `steerlab-cli experiment validate` anyway,
    /// which is a repair that cannot work. A repair must name the engine that
    /// can satisfy the gate it repairs.
    static func validateCLI(forRunSubstrate substrate: String) -> String {
        ManifestDeclarationPolicy.validateCLI(forRunSubstrate: substrate)
    }

    /// The battery a variant study validates against: the manifest's pin, or
    /// the shared VariantRobustness default preset battery (the same
    /// constant, not retyped). Returns nil when the file cannot be read.
    public static func effectiveCapabilityBattery(
        for manifest: ExperimentManifest
    ) -> (file: String, hash: String)? {
        let file =
            manifest.capabilityBatteryFile ?? VariantRobustness.defaultPreset.batteryFile
        guard let data = try? Data(contentsOf: resolveProjectPath(file)) else { return nil }
        let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        if let pinned = manifest.capabilityBatteryHash, pinned != hash { return nil }
        return (file, hash)
    }

    /// Pins the capability battery (manifest's file or the shared default)
    /// into the manifest. Called by `validate`/`freeze` for variant studies
    /// so the validation scope hash and the evidence agree on the battery.
    /// Shape-checked like every other battery pin (one universal contract):
    /// a malformed file is treated exactly like an ABSENT one — the pin is
    /// skipped (nil), preserving this path's nil-tolerant freeze-time
    /// contract — and readiness reports the file as invalid with the plain
    /// shape detail, so the skip surfaces instead of pinning bytes the
    /// battery runner would refuse.
    @discardableResult
    public static func pinCapabilityBattery(
        into manifest: inout ExperimentManifest
    ) -> (file: String, hash: String)? {
        guard let battery = effectiveCapabilityBattery(for: manifest) else { return nil }
        guard
            let data = try? Data(contentsOf: resolveProjectPath(battery.file)),
            PinShapeValidation.capabilityBatteryShapeProblem(
                data, file: battery.file) == nil
        else { return nil }
        manifest.capabilityBatteryFile = battery.file
        manifest.capabilityBatteryHash = battery.hash
        return battery
    }

    private static func isCompleteValidationRun(
        _ runDirectory: URL, scope: String,
        runSubstrate: String = ExperimentStore.evidenceSubstrate
    ) -> Bool {
        // A run whose own status says it did not complete is never evidence
        // (retention 2026-07-24). Today this is belt-and-braces — a partial
        // validate run has no `validation-evidence.json`, so the check below
        // already refuses it — but partial run directories now legitimately
        // EXIST in runs/, imported from failed cluster jobs, and a gate that
        // only refuses them by accident is one refactor away from accepting
        // one.
        if RunStatusFile.isPartial(at: runDirectory) { return false }
        guard let evidence = completeValidationEvidence(runDirectory, scope: scope) else {
            return false
        }
        // Same-substrate rule (explicit, not accidental), re-keyed on the
        // RUN substrate (Mac-authority mode, 2026-07-21): evidence stamped
        // with a substrate other than the one the study's measured runs
        // will execute on never counts — CUDA/HF activations do not match
        // MLX/Metal, so vectors must be validated on the engine that RUNS
        // the study. The freeze may happen elsewhere (the Mac is the
        // authority; the cluster is a runner). Evidence without the stamp
        // is legacy, treated as native to the perspective engine (mirror of
        // the server's `_matching_validate_evidence`, which keeps
        // freeze-engine == run-engine — the server only ever freezes
        // studies that run on it).
        if let substrate = evidence.substrate, substrate != runSubstrate {
            return false
        }
        return true
    }

    /// The evidence file of a COMPLETE validate run whose scope matches,
    /// REGARDLESS of substrate (the same-substrate gate stays in
    /// `isCompleteValidationRun`; the raw read also feeds the cross-substrate
    /// advisory): schema-1 "validate" evidence with the matching scope hash
    /// plus a non-empty validation report.
    private static func completeValidationEvidence(
        _ runDirectory: URL, scope: String
    ) -> ValidationEvidenceFile? {
        let evidenceURL = runDirectory.appending(component: "validation-evidence.json")
        guard
            let evidenceData = try? Data(contentsOf: evidenceURL),
            let evidence = try? JSONDecoder().decode(ValidationEvidenceFile.self, from: evidenceData),
            evidence.schemaVersion == 1,
            evidence.task == "validate"
        else { return nil }
        // Scope proof. For evidence written by THIS engine (or legacy
        // unstamped evidence) the stamped hash must equal this engine's
        // scope hash, byte for byte. Evidence stamped with a FOREIGN
        // substrate (an imported server validate run, Mac-authority mode)
        // carries the OTHER engine's engine-local canonicalization of the
        // same scope — the hashes are deliberately not comparable across
        // engines, so the scope proof for foreign evidence is the run's
        // manifest SNAPSHOT, which every caller re-hashes with THIS
        // engine's function before this check. A foreign stamp must still
        // be present and non-empty: evidence certifying no scope at all is
        // incomplete on any engine.
        let foreignEngine =
            evidence.substrate != nil && evidence.substrate != evidenceSubstrate
        if foreignEngine {
            guard !evidence.validationScopeHash.isEmpty else { return nil }
        } else {
            guard evidence.validationScopeHash == scope else { return nil }
        }
        let reportURL = runDirectory.appending(component: evidence.reportFile ?? "report.json")
        // Non-empty validation content, either engine's report shape: Swift
        // writes a top-level "validation" object, the server's
        // validation-report.json a top-level "concepts" object.
        guard
            let reportData = try? Data(contentsOf: reportURL),
            let report = try? JSONSerialization.jsonObject(with: reportData) as? [String: Any],
            report["validation"] != nil || report["concepts"] != nil
        else { return nil }
        return evidence
    }

    // MARK: Cross-substrate validate-evidence advisory (WS7.1)

    /// Best-known engine of a validate run: the evidence's own `substrate`
    /// stamp, else the run's canonical `config.json` stamp (covers evidence
    /// written before the substrate field existed), else nil (unknowable —
    /// pre-stamp runs from either engine are never accused).
    private static func validateEvidenceEngine(
        at runDirectory: URL, evidence: ValidationEvidenceFile
    ) -> String? {
        if let substrate = evidence.substrate, !substrate.isEmpty {
            return substrate
        }
        guard
            let data = try? Data(
                contentsOf: runDirectory.appending(component: RunMetadata.fileName)),
            let object = try? JSONSerialization.jsonObject(with: data),
            let dictionary = object as? [String: Any],
            let substrate = dictionary["substrate"] as? String,
            !substrate.isEmpty
        else { return nil }
        return substrate
    }

    /// WS7.1 non-blocking advisory: scope-matched validate evidence exists,
    /// but the best evidence the freezing engine can name came from the OTHER
    /// engine — the study should re-validate on the freezing substrate before
    /// its runs count.
    ///
    /// Returns nil when (a) the evidence the freeze gate relies on is
    /// same-engine (or its engine is unknowable — legacy runs are never
    /// accused), or (b) no scope-matched evidence exists at all (the plain
    /// missing-evidence gate already covers that). Wording is byte-identical
    /// to the server's `cross_substrate_validation_advisory` modulo engine
    /// names.
    ///
    /// `perspective` is the substrate about to FREEZE (default: this engine).
    /// Passing `WorkspaceScoping.serverSubstrate` evaluates the same shared
    /// tree from the server's viewpoint — how the panel warns BEFORE a
    /// server-routed freeze on a workspace-PAIRED server, instead of only in
    /// the server's own freeze-time advisory. Unstamped legacy evidence is
    /// treated as native to the perspective engine, mirroring both engines'
    /// own gate rule.
    public static func crossSubstrateValidationAdvisory(
        for manifest: ExperimentManifest,
        perspective: String = ExperimentStore.evidenceSubstrate
    ) -> String? {
        let scope = validationScopeHash(manifest)
        let fm = FileManager.default
        guard
            let entries = try? fm.contentsOfDirectory(
                at: runsDirectory, includingPropertiesForKeys: nil)
        else { return nil }
        var candidates: [(directory: URL, evidence: ValidationEvidenceFile)] = []
        for entry in entries.sorted(by: { $0.lastPathComponent > $1.lastPathComponent }) {
            guard
                entry.lastPathComponent.range(
                    of: #"-validate(-\d+)?$"#, options: .regularExpression) != nil,
                let data = try? Data(
                    contentsOf: entry.appending(component: "experiment.json")),
                let snapshot = try? JSONDecoder().decode(
                    ExperimentManifest.self, from: data),
                validationScopeHash(snapshot) == scope,
                let evidence = completeValidationEvidence(entry, scope: scope)
            else { continue }
            candidates.append((entry, evidence))
        }
        // The newest gate-passing run is what freeze/run would rely on; its
        // config.json can still reveal a foreign engine behind a legacy
        // unstamped evidence file.
        if let reliedUpon = candidates.first(where: {
            $0.evidence.substrate == nil || $0.evidence.substrate == perspective
        }) {
            guard
                let engine = validateEvidenceEngine(
                    at: reliedUpon.directory, evidence: reliedUpon.evidence),
                engine != perspective
            else { return nil }
            return crossSubstrateMessage(engine: engine, perspective: perspective)
        }
        // No gate-passing evidence: advise when known-foreign evidence exists.
        for candidate in candidates {
            if let engine = validateEvidenceEngine(
                at: candidate.directory, evidence: candidate.evidence),
                engine != perspective
            {
                return crossSubstrateMessage(engine: engine, perspective: perspective)
            }
        }
        return nil
    }

    private static func crossSubstrateMessage(
        engine: String, perspective: String = evidenceSubstrate
    ) -> String {
        "validation evidence was produced on \(engine); runs on "
            + "\(perspective) should re-validate on-substrate"
    }

    /// Read-only answer to "would `freeze` succeed right now?" — the same
    /// verify pass and evidence gates `freeze(name:)` enforces, reported as
    /// plain-words unmet gates instead of a thrown error, and WITHOUT any of
    /// freeze's side effects (no revision save, no battery-pin save, no
    /// external-input copying). Empty `unmetGates` means ready to freeze.
    public struct FreezeReadiness: Sendable, Equatable {
        public let unmetGates: [String]
        /// Non-blocking notes — worth surfacing next to the gates but never
        /// a reason freeze would refuse (e.g. hand-created variants without
        /// sweep-selection provenance: fine for exploration, distinguishable
        /// from promoted agents in evidence-grade studies).
        public let advisories: [String]
        /// Gates that do NOT apply to part of this study, each as one plain
        /// sentence carrying the reason — never a blocker, and kept apart
        /// from `advisories` so a gate list can show "not applicable" as its
        /// own state. Today's one source: the capability battery, for a
        /// condition whose agent uses an intervention policy.
        public let notApplicable: [String]
        public var ready: Bool { unmetGates.isEmpty }

        public init(
            unmetGates: [String], advisories: [String] = [],
            notApplicable: [String] = []
        ) {
            self.unmetGates = unmetGates
            self.advisories = advisories
            self.notApplicable = notApplicable
        }

        /// Compact one-liner for UI captions: "ready to freeze", or the
        /// first `maxGates` unmet gates in plain words plus a remainder
        /// count. Pure formatting — unit-testable without a store.
        public func displayLine(maxGates: Int = 3) -> String {
            guard !unmetGates.isEmpty else { return "ready to freeze" }
            let shown = unmetGates.prefix(max(1, maxGates))
            var line = "not ready to freeze: " + shown.joined(separator: " · ")
            let remaining = unmetGates.count - shown.count
            if remaining > 0 {
                line += " · +\(remaining) more"
            }
            return line
        }
    }

    /// Strips freeze's error preamble ("cannot freeze '<name>': ") so gate
    /// reasons read as plain words in a readiness caption. Pure; testable.
    static func plainGateReason(_ reason: String, experimentName: String) -> String {
        ManifestDeclarationPolicy.plainGateReason(reason, experimentName: experimentName)
    }

    /// Computes `FreezeReadiness` for a manifest by running `verify` plus
    /// every freeze gate in report-only mode (the throwing gate checks are
    /// wrapped, never re-implemented, so readiness cannot drift from what
    /// `freeze` actually enforces). Pass `violations` when the caller has
    /// already run `verify` to avoid hashing every pinned file twice.
    /// Whether the MODEL-OUTPUT freeze surfaces apply to this manifest.
    ///
    /// The one decision shared by readiness and freeze, so the two cannot
    /// give opposite answers about the same manifest (external review round
    /// 13). A multi-agent study runs a SCENARIO; under the never-delete rule
    /// it may carry concepts, injection conditions, agents and a J-lens
    /// readout from before a kind switch, and executes none of them. Carried
    /// model-output state may ADVISE, and may not block or be auto-pinned.
    ///
    /// Deliberately outside this — a panel loads a model and is judged like
    /// any other study: pinned revision, loadable dtype, judge validity, git
    /// cleanliness. Python twin: `model_output_surfaces_operative`.
    public static func modelOutputSurfacesOperative(
        _ manifest: ExperimentManifest
    ) -> Bool {
        ManifestDeclarationPolicy.modelOutputSurfacesOperative(manifest)
    }

    public static func freezeReadiness(
        for manifest: ExperimentManifest,
        violations: [String]? = nil,
        runSubstrate: String = ExperimentStore.evidenceSubstrate
    ) -> FreezeReadiness {
        guard manifest.status == .draft else {
            return FreezeReadiness(
                unmetGates: ["'\(manifest.name)' is already \(manifest.status.rawValue)"])
        }
        var gates: [String] = []
        // Probe copy mirrors freeze's in-memory pinning (revision from the
        // local cache, default capability battery) WITHOUT saving anything.
        var probe = manifest
        if probe.modelRevision == nil {
            probe.modelRevision = SteeredContainerLoader.cachedRevision(for: probe.modelID)
        }
        if modelOutputSurfacesOperative(probe), !probe.variantConditions.isEmpty,
            probe.capabilityBatteryFile == nil
        {
            pinCapabilityBattery(into: &probe)
        }
        // Same in-memory mirror for a trained adapter's dataset pins, so
        // readiness answers "would freeze succeed right now?" rather than
        // reporting a gate that freeze's own auto-pin would have satisfied.
        pinTrainingProvenance(into: &probe)
        // A caller-supplied verify result is only reusable when the probe's
        // pins are the manifest's pins (a freshly probed battery or dataset
        // pin adds hash checks the caller's verify never saw).
        let pinsNewlyProbed =
            probe.capabilityBatteryFile != manifest.capabilityBatteryFile
            || probe.variantConditions.map(\.trainingProvenance)
                != manifest.variantConditions.map(\.trainingProvenance)
        gates += ((pinsNewlyProbed ? nil : violations) ?? verify(probe))
            .map { "pin violation: \($0)" }
        if probe.modelRevision == nil {
            gates.append(
                "model revision is not pinned and \(probe.modelID) is not in the "
                    + "local HF cache — load the model once or run Validate Study")
        }
        // Panel identity — the same question `freeze` asks after `verify`,
        // through the same function, so readiness cannot say "ready" about a
        // panel whose repeated agent or turn ID freeze is about to refuse.
        if let panelIdentity = MultiAgentRunner.pinnedPanelIdentityRefusal(for: probe) {
            gates.append(plainGateReason(panelIdentity.reason, experimentName: probe.name))
        }
        let usesLegacyConceptVectors = !probe.concepts.isEmpty || !probe.conditions.isEmpty
        // Readiness answers "would freeze succeed right now?", so it must
        // scope exactly as freeze does — otherwise a panel reads as unready
        // for gates freeze no longer asks of it (external review round 13).
        let modelOutputSurfaces = modelOutputSurfacesOperative(probe)
        if modelOutputSurfaces, usesLegacyConceptVectors,
            !optvecExemptFromValidateGate(probe), !isBaselineOnlyStudy(probe)
        {
            if validationEvidence(for: probe, runSubstrate: runSubstrate) == nil {
                gates.append(
                    "no validate run matches the current pins (model+revision, concepts, "
                        + "neutral corpus) — run Validate Study")
            } else if let vacuous = vacuousValidationEvidenceProblem(
                for: probe, runSubstrate: runSubstrate)
            {
                gates.append(vacuous)
            }
        }
        func gate(_ check: (ExperimentManifest) throws -> Void) {
            do {
                try check(probe)
            } catch let error as ExperimentError {
                gates.append(plainGateReason(error.reason, experimentName: probe.name))
            } catch {
                gates.append("\(error)")
            }
        }
        if modelOutputSurfaces {
            gate(checkVariantValidity)
            gate { try checkVariantBatteryEvidence($0, runSubstrate: runSubstrate) }
        }
        // Judge validity applies to every kind: a panel's turns are flattened
        // into generations and judged like any other study's output.
        gate(checkJudgeEvaluationValidity)
        // A condition the study runs that rests on a sweep recommendation
        // the answer rules hold back, or on a recipe that has changed since:
        // the same gate freeze asks.
        if let held = RecipeSinceSweep.freezeOutcome(probe, name: probe.name) {
            gates.append(held.forced)
        }
        // Where freeze would auto-commit the workspace (shipped-app
        // semantics), dirty pins are self-healing — reporting them as an
        // unmet gate would contradict "would freeze succeed right now?".
        // The gate is only a readiness blocker where auto-commit is off
        // (the legacy code-checkout root, where freeze never commits).
        if !freezeAutoCommitIsEnabled() {
            gate(checkGitPinCleanliness)
        }
        // The battery's not-applicable conditions are shown as their own
        // gate-list rows, so they are lifted out of the advisory list here
        // rather than rendered twice.
        let notApplicable = batteryNotAppliedSentences(manifest)
        return FreezeReadiness(
            unmetGates: gates,
            advisories: freezeAdvisories(for: manifest, runSubstrate: runSubstrate)
                .filter { !notApplicable.contains($0) },
            notApplicable: notApplicable)
    }

    /// One researcher-facing sentence per variant condition the capability
    /// battery cannot be applied to (its agent uses an intervention policy),
    /// in manifest order; empty for every other study. The same sentences
    /// the freeze advisories, the freeze result, the generated settings
    /// summary, and the readiness checklist carry. Server twin:
    /// `freeze_policy.battery_not_applied_sentence` over
    /// `freeze_policy.battery_not_applied`.
    public static func batteryNotAppliedSentences(
        _ manifest: ExperimentManifest
    ) -> [String] {
        FreezePolicy.batteryNotApplied(manifest)
            .map(FreezePolicy.batteryNotAppliedSentence)
    }

    /// Non-blocking freeze advisories. Hand-created variant conditions (no
    /// sweep-promotion birth certificate) are legal — exploration, pilots,
    /// robustness checks — but an evidence-grade study should compare agents
    /// whose settings were SELECTED on dev data by a declared rule, so the
    /// difference is surfaced at the moment of freezing, without forbidding
    /// anything.
    /// Every concept pinned to an OptVec artifact, as (concept name, pin)
    /// pairs. Pure manifest reading, so the freeze gates and advisories can
    /// both ask it. Server twin: `experiment_store.optvec_pinned_concepts`.
    static func optvecPinnedConcepts(
        _ manifest: ExperimentManifest
    ) -> [(name: String, pin: ExperimentManifest.ConceptRef.VectorArtifactPin)] {
        ManifestDeclarationPolicy.optvecPinnedConcepts(manifest)
    }

    /// Whether the validate-evidence freeze gate has nothing to ask of this
    /// manifest because every concept it declares is an OptVec direction.
    ///
    /// THE RULE (OptVec plan §6): an optvec concept has nothing to validate.
    /// `validate` scores a held-out probe against the recipe's class means;
    /// an optvec vector has no stimuli, no classes and no validation.jsonl,
    /// so a validate run could never exist — gating on one would make an
    /// optvec confirm study freezable only under --force, i.e. permanently
    /// non-citable, a stamp about the FIREWALL rather than the science. The
    /// evidence that certifies the direction is the OptVec eval run's
    /// eval.json (test split, untouched by gradients and by checkpoint
    /// selection), surfaced by `freezeAdvisories`.
    ///
    /// Deliberately narrow: applies only when concepts exist and EVERY one
    /// is optvec-pinned — a mixed study still owes a validate run for its
    /// ordinary concepts, and a variant study keeps the gate. Server twin:
    /// `experiment_store.optvec_exempt_from_validate_gate`.
    static func optvecExemptFromValidateGate(
        _ manifest: ExperimentManifest
    ) -> Bool {
        ManifestDeclarationPolicy.optvecExemptFromValidateGate(manifest)
    }

    /// Non-blocking advisories about MISFILED held-out sets (2026-08-19).
    ///
    /// A concept's `validation.jsonl` has two possible homes and the RECIPE
    /// decides which is canonical — paired recipes read `prompts/concepts/`,
    /// the grand-mean recipe reads `prompts/emotions/`. The lookup falls
    /// back to the other home rather than reading a misfiled set as absent,
    /// so the hash IS pinned; what the researcher still needs to be told is
    /// that the file is not where its recipe says it lives (or that it is in
    /// both places). Python twin:
    /// `experiment_store._validation_lookup_advisories`.
    static func validationLookupAdvisories(
        for manifest: ExperimentManifest
    ) -> [String] {
        guard conceptMachineryOperative(manifest) else { return [] }
        return manifest.concepts.compactMap { ref in
            // Nothing to validate — no home, no advisory.
            guard ref.effectiveMethod?.hasSourceConcept != false else { return nil }
            let location = resolveConceptValidation(
                name: ref.dataConcept,
                isPaired: !(ref.effectiveMethod ?? ref.options.method)
                    .usesStoryCorpus)
            return validationLookupAdvisory(concept: ref.name, location: location)
        }
    }

    /// The engine-independent half of a lens-pinned concept's freeze
    /// advisory. Server twin: `experiment_store.jlens_pinned_advisory` (the
    /// same sentence).
    public static func jlensPinnedAdvisory(
        concept: String, pin: ExperimentManifest.ConceptRef.VectorArtifactPin
    ) -> String {
        var source: [String: SidecarJSON] = [:]
        if case .object(let block)? = pin.jlensSource { source = block }
        func text(_ key: String) -> String {
            switch source[key] {
            case .string(let value)?: return value
            case .number(let value)?:
                return value == value.rounded() && abs(value) < 1e15
                    ? String(Int64(value)) : String(value)
            default: return "None"
            }
        }
        var token = "token \(text("tokenID"))"
        if case .string(let piece)? = source["tokenPiece"], !piece.isEmpty {
            // Quoted as Python's json.dumps(piece, ensure_ascii=False): the
            // quote, the backslash, and every character below 0x20 escaped,
            // everything else (DEL and non-ASCII included) as it is.
            var escaped = ""
            for scalar in piece.unicodeScalars {
                switch scalar.value {
                case 0x22: escaped += "\\\""
                case 0x5C: escaped += "\\\\"
                case 0x0A: escaped += "\\n"
                case 0x0D: escaped += "\\r"
                case 0x09: escaped += "\\t"
                case 0x08: escaped += "\\b"
                case 0x0C: escaped += "\\f"
                case 0x00..<0x20: escaped += String(format: "\\u%04x", scalar.value)
                default: escaped.unicodeScalars.append(scalar)
                }
            }
            token += " \"\(escaped)\""
        }
        return "concept '\(concept)' pins a J-lens token direction (lens "
            + "'\(text("lensID"))', \(token)): it has no stimuli and no "
            + "held-out validation.jsonl, so validate has nothing to check for "
            + "it. Its evidence is the lens it was derived from and any "
            + "qualification recorded for that lens on this model; "
            + "qualification is not a freeze gate"
    }

    /// The closing sentence of every lens-pinned freeze advisory, on both
    /// engines. Server twin: `experiment_store.JLENS_QUALIFICATION_SCOPE`;
    /// pinned by `Tests/Fixtures/cross-engine/jlens-attach.json`.
    public static let jlensQualificationScope =
        "A lens qualification says the lens reads this model faithfully; it does "
        + "not validate reading the token direction as a behavior"

    /// The advisory for one pinned concept whose residual norms were measured
    /// on another revision than the study pins, or nil. The measurement
    /// revision is read from the pin's own `normTable` stamp, else from
    /// `normBackfill.measurementRevision` in the pinned sidecar file, read
    /// only when its SHA-256 is the one the pin records. Best-effort and
    /// informational. Server twin: `experiment_store.pinned_norm_revision_advisory`.
    static func pinnedNormRevisionAdvisory(
        _ manifest: ExperimentManifest, concept ref: ExperimentManifest.ConceptRef
    ) -> String? {
        guard let pin = ref.vectorArtifact, !pin.path.isEmpty else { return nil }
        var record: [String: Any] = [:]
        let url = workspaceRoot.appending(path: pin.path).appendingPathExtension("json")
        if let data = try? Data(contentsOf: url), sha256Hex(data) == pin.sha256SidecarHash,
            let read = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        {
            record = read
        }
        // The pin's own normTable stamp (in the manifest) first; the sidecar
        // supplies normBackfill and what the repair depends on.
        record["sourceMethod"] = pin.sourceMethod
        let measured =
            NormMeasurementRevision.measurementRevision(normTable: pin.normTable, normBackfill: nil)
            ?? NormMeasurementRevision.measurementRevision(record)
        return NormMeasurementRevision.note(
            subject: "concept '\(ref.name)' (vector artifact '\(pin.path)')",
            measured: measured, model: manifest.modelID, pinned: manifest.modelRevision,
            whose: "the study's pinned", kind: NormMeasurementRevision.repairKind(record))
    }

    static func freezeAdvisories(
        for manifest: ExperimentManifest,
        runSubstrate: String = ExperimentStore.evidenceSubstrate
    ) -> [String] {
        var advisories: [String] = []
        // A declared J-lens readout headed for the engine built into this
        // app: said here, before freezing, because the run would refuse.
        if let readout = jlensReadoutEngineAdvisory(
            manifest, runSubstrate: runSubstrate)
        {
            advisories.append(readout)
        }
        // A one-judge panel freezes cleanly (the gate asks for a judge, not
        // for two) — and says what it costs, at the moment of freezing.
        if let singleCoder = singleJudgePanelAdvisory(manifest) {
            advisories.append(singleCoder)
        }
        // A draft condition from a sweep whose run is not in this workspace:
        // the selection gate could not check how its grid was scored, or
        // whether the concept's recipe is still the one it measured, and says
        // so once rather than guess. Server twin: `freeze_advisories`.
        advisories += RecipeSinceSweep.freezeAdvisories(for: manifest)
        // An earlier sweep's choice a later sweep left standing, and a study
        // with nothing to run. Server twin: `freeze_advisories`.
        advisories += SweepDraftNotes.earlierChoiceAdvisories(for: manifest)
        if let nothing = SweepDraftNotes.nothingToRunAdvisory(manifest) {
            advisories.append(nothing)
        }
        // OptVec-pinned concepts: name the evidence run that stands in for
        // validate (plan §6 — eval.json on the test split is the
        // validate-equivalent, advisory-first), or say that none is
        // recorded. Never a gate: an optvec concept has nothing to validate.
        for (name, pin) in optvecPinnedConcepts(manifest) {
            if let evalRun = pin.optvecEvalRun,
                pin.optvecEvalRunVerified == false
            {
                // Named but NOT verifiable at attach: say so instead of
                // describing contents nobody has seen.
                let reason = pin.optvecEvalRunUnverifiedReason ?? "unverified"
                advisories.append(
                    "concept '\(name)' is an OptVec direction naming eval "
                        + "run '\(evalRun)', but the reference could NOT be "
                        + "verified at attach (\(reason)) — treat it as no "
                        + "verifiable eval evidence: confirm the run "
                        + "completed and certifies this artifact's tensor "
                        + "hash, then re-attach so the citation is checked")
            } else if let evalRun = pin.optvecEvalRun {
                let verified =
                    pin.optvecEvalRunVerified == true
                    ? " — verified at attach: its eval.json certifies this "
                        + "artifact's tensor hash"
                    : " — recorded before attach-time verification; the "
                        + "reference was never checked against this artifact "
                        + "(re-attach to verify)"
                advisories.append(
                    "concept '\(name)' is an OptVec direction — its "
                        + "validate-equivalent evidence is the OptVec eval "
                        + "run '\(evalRun)' (test-split shift/anchor/"
                        + "capability/fluency), not a validate run\(verified)")
            } else {
                advisories.append(
                    "concept '\(name)' is an OptVec direction with NO "
                        + "recorded eval run — run optvec eval on the test "
                        + "split and re-attach with the eval run named, or "
                        + "the direction enters the study with no held-out "
                        + "evidence at all")
            }
        }
        // Concepts pinned to J-lens token directions: nothing to validate,
        // and where the lens's qualification is recorded. Never a gate. The
        // server engine adds whether a passing qualification exists; this
        // engine has no lens library to read.
        for ref in manifest.concepts {
            guard let pin = ref.vectorArtifact,
                pin.sourceMethod == ExtractionMethod.jlensTokenDirection.rawValue
            else { continue }
            advisories.append(
                jlensPinnedAdvisory(concept: ref.name, pin: pin)
                    + ". Whether the lens was qualified on this model is "
                    + "recorded in the server engine's lens library "
                    + "(steerlab-server jlens inspect <lens-id>), which this "
                    + "engine cannot read. " + jlensQualificationScope)
        }
        // Pinned vectors whose residual norms were measured on another
        // revision than the study pins. Never a gate.
        for ref in manifest.concepts {
            if let note = pinnedNormRevisionAdvisory(manifest, concept: ref) {
                advisories.append(note)
            }
        }
        // Forward-referenced conditions are BY DEFINITION sweep-promoted
        // (the server resolves them from a criterion promotion at run
        // time) — never "hand-created".
        // An ABLATION-only agent is correctly unpromoted: ablation has no
        // layer×alpha grid, so there was no cell to select and no sweep to
        // promote from. Advising "promote agents from sweeps" for one would
        // name a remedy that does not exist, and an advisory a researcher
        // learns to ignore stops catching the hand-tuned steering agents it
        // is actually for (2026-07-27).
        let handCreated = manifest.variantConditions.filter {
            $0.artifact.promotion == nil && $0.fromPromotion == nil
                && !$0.artifact.ablatesOnly
        }
        if !handCreated.isEmpty {
            advisories.append(
                "\(handCreated.count) variant condition(s) are hand-created (no "
                    + "sweep-selection provenance) — fine for exploration; "
                    + "an agent promoted from a sweep records the sweep that "
                    + "chose its settings")
        }
        // Trained-adapter arms (LoRA readiness §0 amendments 1 + 2). Both are
        // non-blocking BY DESIGN: an exploratory adapter is a legitimate pilot
        // arm, and a missing matched control is a design choice the researcher
        // must be able to make loudly rather than be refused for.
        advisories += adapterVariantAdvisories(manifest)
        // Override-promoted agents carry a birth certificate, but the cell
        // was a human's choice, not the declared rule's — surfaced with the
        // documented reason(s) so the deviation is visible at freeze time.
        let overridden = manifest.variantConditions.filter {
            $0.artifact.promotion?.promotedBy == "manualOverride"
        }
        if !overridden.isEmpty {
            var message =
                "\(overridden.count) variant condition(s) were promoted by "
                + "manual override (declared selection bypassed)"
            let reasons = overridden.compactMap { condition in
                condition.artifact.promotion?.overrideReason.map {
                    "\(condition.name): \($0)"
                }
            }
            if !reasons.isEmpty {
                message += " — " + reasons.joined(separator: "; ")
            }
            advisories.append(message)
        }
        // Confirmation studies attach PLAIN conditions expanded from the
        // perturbation policy, so the variant-condition advisories above
        // never fire for them — the policy's own source-agent provenance is
        // the honest place to look.
        if let policy = manifest.perturbationPolicy, !policy.sourceAgent.promoted {
            advisories.append(
                "confirmation policy source agent '\(policy.sourceAgent.name)' "
                    + "is hand-created (no sweep-selection provenance) — "
                    + "confirmation of an undeclared selection is exploratory")
        }
        // WS7.1: scope-matched validate evidence from an engine other than
        // the one the study will RUN on never satisfies the gate — say so
        // here instead of leaving a bare "no validate run matches" mystery
        // (and catch the legacy unstamped-evidence case whose config.json
        // names a foreign engine). The perspective is the RUN substrate
        // (Mac-authority mode, 2026-07-21): a local freeze of a
        // server-bound study with server-produced evidence is
        // substrate-MATCHED and must not draw a false advisory.
        if !manifest.concepts.isEmpty || !manifest.conditions.isEmpty
            || !manifest.variantConditions.isEmpty,
            let crossSubstrate = crossSubstrateValidationAdvisory(
                for: manifest, perspective: runSubstrate)
        {
            advisories.append(crossSubstrate)
        }
        // F1: panel-script authoring problems that fail SILENTLY at run time
        // — duplicate output labels, and {{outputs.X}} references no earlier
        // turn produces. Advisory rather than a gate: they make prompts
        // quietly wrong, not the study invalid, and a draft is exactly where
        // the researcher is still moving turns around.
        if manifest.studyKind == .multiAgent, let path = manifest.multiAgentScenarioPath,
            let data = try? Data(contentsOf: resolveProjectPath(path)),
            let scenario = try? JSONDecoder().decode(MultiAgentScenario.self, from: data)
        {
            advisories.append(contentsOf: MultiAgentRunner.advisories(scenario))
        }
        // Measurement-side inputs (markers.json / validation.jsonl) that
        // exist on disk but carry no pin — legacy attaches; scoring would
        // read files the firewall does not watch.
        if let unpinned = measurementPinAdvisory(for: manifest) {
            advisories.append(unpinned)
        }
        // Misfiled held-out sets (2026-08-19): the dual-root lookup FOUND a
        // concept's validation.jsonl under the other recipe's root, or under
        // both. Non-blocking — the file is read and pinned either way — but
        // freeze is the last moment the filing can still be corrected.
        advisories += validationLookupAdvisories(for: manifest)
        // An indistinct judge panel (finding 4) is a freeze GATE
        // (judgeValidity); surfaced here too so a DRAFT shows the problem
        // before the freeze attempt refuses.
        if let indistinct = judgePanelIndistinctProblem(manifest) {
            advisories.append(indistinct)
        }
        // `adapter_config.json` pinned? — advisory, deliberately not a gate.
        // Weights pinned and config unpinned means the config can be edited
        // (rank, target modules, scaling, WHICH layers the adapter touches)
        // while the agent's declared identity stays byte-identical — a real
        // hole (external review round 6). It is not a freeze refusal because
        // every agent minted before 2026-08-16 lacks the field and the value
        // is RECOVERABLE from bytes already on disk; refusing would push
        // whole studies onto --force, which stamps them non-citable — worse
        // than a loud advisory for a repairable gap. The enforcement that
        // bites is downstream, where it matters: a J-lens report over an
        // unpinned agent is downgraded off "qualified".
        for variant in manifest.variantConditions {
            for adapter in variant.artifact.adapters
            where (adapter.configHash ?? "").isEmpty {
                advisories.append(
                    "variant '\(variant.name)' adapter '\(adapter.name)' pins its "
                        + "WEIGHTS but not its adapter_config.json (no configHash) — "
                        + "the configuration can change without changing the agent's "
                        + "declared identity. The hash is computable from the adapter "
                        + "directory. Repair: re-save the Agent, then RE-ATTACH it to "
                        + "this study — re-saving the library Agent alone does not "
                        + "repair a condition already attached, which carries its own "
                        + "pinned copy. If the study is FROZEN, duplicate it, attach "
                        + "the repaired Agent, verify, and freeze again. A J-lens "
                        + "readout over this agent cannot claim 'qualified'")
            }
        }
        // Kind-foreign judge fields (field bug 2026-08-07) — stale leftovers
        // from a kind switch saved before the kind-owned write filter.
        // Advisory, never a gate: they name pins that do not exist for the
        // kind, but invalidate nothing.
        if let kindForeign = kindForeignJudgeFieldsAdvisory(manifest) {
            advisories.append(kindForeign)
        }
        // A judged SWEEP whose local judge cannot load inside the chain
        // (finding 1, live incident 2026-07-22) is a freeze GATE
        // (judgeValidity); surfaced here too so a DRAFT shows the problem
        // before the freeze attempt refuses.
        if let pipelineJudgeProblem = localJudgePipelineProblem(manifest) {
            advisories.append(pipelineJudgeProblem)
        }
        // An evaluate stage with such judges ROUTES to the server's
        // post-generation judge fan-out (2026-07-23) — informational,
        // never a gate.
        if let fanoutNote = localJudgeFanoutNote(manifest) {
            advisories.append(fanoutNote)
        }
        // WHERE this panel's judging would happen on THIS host
        // (2026-07-24). Informational, never a gate — deferring to the Mac
        // is a legitimate design. Surfaced because the fork was previously
        // invisible until after a run, and the surprising case (a mixed
        // panel deferring wholesale despite a deliberately placed key) is
        // worth seeing before a study is frozen.
        if let custody = judgingCustodyAdvisory(manifest) {
            advisories.append(custody)
        }
        // A foreign local judge with no revision/dtype pin is a freeze GATE
        // (judgeValidity); surfaced here so a DRAFT shows it before the
        // freeze attempt refuses.
        if let unpinned = unpinnedForeignLocalJudgeProblem(manifest) {
            advisories.append(unpinned)
        }
        // A declared chain with NO gates freezes legally but is worth a
        // loud word (stage 5, server twin): the frozen object then runs
        // every stage to completion with no scientific stop conditions.
        if case .object(let pipeline)? = manifest.pipeline {
            let hasGates: Bool
            if case .object(let gates)? = pipeline["gates"], !gates.isEmpty {
                hasGates = true
            } else {
                hasGates = false
            }
            if !hasGates {
                advisories.append(
                    "pipeline declares no gates — the chain will run every "
                        + "stage to completion with no scientific stop "
                        + "conditions; declare pipeline.gates to stop the "
                        + "chain when a stage fails its check")
            }
        }
        // Carried non-operative configuration (2026-07-19): preserved by
        // the type picker's never-delete promise, but invisible to this
        // kind's verification, snapshot, and bundle — say so at the
        // moment of freezing instead of letting it read as covered.
        var carried: [String] = []
        if manifest.studyKind == .multiAgent {
            if !manifest.concepts.isEmpty {
                carried.append("\(manifest.concepts.count) concept(s)")
            }
            if !manifest.conditions.isEmpty {
                carried.append("\(manifest.conditions.count) injection condition(s)")
            }
            if !manifest.variantConditions.isEmpty {
                carried.append("\(manifest.variantConditions.count) agent condition(s)")
            }
            if manifest.taskPromptsFile != nil {
                carried.append("a task-prompts pin")
            }
        } else {
            if manifest.multiAgentScenarioPath != nil {
                carried.append("a pinned multi-agent scenario")
            }
            // The finer rule within model-output: a compare-agents study
            // without forward references carries its concept machinery
            // inert (engineer finding 2026-07-19).
            if !conceptMachineryOperative(manifest) {
                if !manifest.concepts.isEmpty {
                    carried.append("\(manifest.concepts.count) concept(s)")
                }
                if !manifest.conditions.isEmpty {
                    carried.append(
                        "\(manifest.conditions.count) injection condition(s)")
                }
            }
        }
        if !carried.isEmpty {
            advisories.append(
                "carries configuration for another study type ("
                    + carried.joined(separator: ", ")
                    + ") — preserved, but NOT verified, snapshotted, or "
                    + "bundled for this study kind; switch the study type "
                    + "(and duplicate) to use it")
        }
        // The capability battery cannot run an agent that carries an
        // intervention policy, so the battery gate does not ask for evidence
        // about that condition. Said here in plain words, on a draft and on
        // the frozen study alike: the freeze is clean, and the missing
        // capability control is a fact a reader must be able to see.
        advisories += batteryNotAppliedSentences(manifest)
        // A forced freeze skipped evidence gates — the manifest says so
        // durably, and every readiness/report surface repeats it.
        if manifest.freezeForced == true {
            let skipped = manifest.forcedGatesSkipped ?? []
            advisories.append(
                "forced freeze — gates skipped: "
                    + (skipped.isEmpty ? "none" : skipped.joined(separator: ", "))
                    + "; the manifest records this permanently")
        }
        return advisories
    }

    // MARK: The pin-surface enumeration (cleanliness gate + run-bundle packer)

    /// One manifest-declared file input: URL, a human-readable label for
    /// packaging errors, and whether the manifest REQUIRES the file to exist
    /// (a declared pin — a study bundle without it is broken) or merely reads
    /// it when present (the pinned/ snapshot, an unpinned validation file).
    public struct PinnedInputEntry: Sendable {
        public let url: URL
        public let label: String
        public let required: Bool
        /// Whether freeze's git-cleanliness check asks that this input be
        /// committed. False for what a pinned vector brings: its two files,
        /// which normally live under gitignored `runs/`, and the source
        /// concept's data when that concept has another name. False too for
        /// the SAE candidate roster. Those inputs were not on this list
        /// before it learned about them, and asking git about them now would
        /// refuse freezes that pass. Their bytes are kept by the freeze
        /// snapshot instead.
        public var gitGated = true
    }

    /// The inputs of a concept attached as a pinned vector artifact.
    ///
    /// The BYTES are this concept's primary input: both files, required, for
    /// a bundle without them cannot steer at all. The data entries follow the
    /// artifact's SOURCE method and SOURCE concept, because validate reads
    /// them. A direction that was never read off a concept's stimuli (an
    /// OptVec vector, an imported Gemma Scope feature, a J-lens token
    /// direction, a RepE reader's direction) lists none: it has no stimuli and
    /// no held-out set, and requiring them made such a study impossible to
    /// package. Server twin: the `pinnedArtifact` branch of
    /// `experiment_store.pinned_input_entries`; both engines are held to one
    /// list by `pinned-vector-inputs.json`.
    private static func pinnedArtifactEntries(
        _ concept: ExperimentManifest.ConceptRef
    ) -> [PinnedInputEntry] {
        var entries: [PinnedInputEntry] = []
        let name = concept.name
        func add(
            _ url: URL, _ what: String, required: Bool, gitGated: Bool = true
        ) {
            entries.append(
                .init(
                    url: url, label: "concept '\(name)' \(what)",
                    required: required, gitGated: gitGated))
        }
        if let path = concept.vectorArtifact?.path, !path.isEmpty {
            let base = path.hasPrefix("/")
                ? URL(filePath: path) : workspaceRoot.appending(path: path)
            add(
                base.appendingPathExtension("safetensors"),
                "pinned vector artifact", required: true, gitGated: false)
            add(
                base.appendingPathExtension("json"),
                "pinned vector artifact sidecar", required: true, gitGated: false)
        }
        // A source method this engine does not know is verify's to name; the
        // list then reads as the server's does, as a paired concept.
        let method = concept.effectiveMethod ?? .meanDifference
        let markers = VectorCatalog.conceptsDirectory.appending(component: name)
        guard method.hasSourceConcept else {
            // The scoring markers may still exist under the study's own name
            // for the concept, so the directory stays, optional.
            add(markers, "markers directory", required: false)
            return entries
        }
        let source = concept.dataConcept
        let renamed = source != name
        if renamed {
            // The marker rubric is keyed on the STUDY's name for the concept,
            // the stimuli below on the source concept's.
            add(markers, "markers directory", required: false)
        }
        let paired = !method.usesStoryCorpus
        add(
            VectorCatalog.conceptsDirectory.appending(component: source),
            "stimulus directory", required: paired, gitGated: !renamed)
        if !paired {
            add(
                VectorCatalog.emotionsDirectory
                    .appending(components: source, "stories.jsonl"),
                "stories.jsonl", required: true, gitGated: !renamed)
        }
        if method == .designatedReference, let pin = concept.designatedReference {
            add(
                VectorCatalog.emotionsDirectory
                    .appending(components: pin.name, "stories.jsonl"),
                "designated reference '\(pin.name)' stories.jsonl",
                required: true, gitGated: false)
        }
        if concept.validationHash != nil || !paired {
            add(
                resolveConceptValidation(name: source, isPaired: paired)?.url
                    ?? conceptValidationURL(name: source, isPaired: paired),
                "validation.jsonl", required: concept.validationHash != nil,
                gitGated: !renamed)
        }
        return entries
    }

    /// THE pin-surface enumeration: every file input the manifest declares,
    /// as structured entries. Single source of truth shared by the git
    /// cleanliness gate (`checkGitPinCleanliness`) and the run-bundle packer
    /// (`RunBundlePackager.packageExperiment`) — add a new pin kind HERE and
    /// it is git-gated and packed automatically; a pin kind that bypasses
    /// this function is exactly the silent-bundle-gap bug this function
    /// exists to prevent. Pure path assembly (existence is not checked
    /// here); a directory entry means "the whole directory". Parallel to the
    /// server's `experiment_store.pinned_input_entries`.
    static func pinnedInputEntries(_ manifest: ExperimentManifest) -> [PinnedInputEntry] {
        var entries: [PinnedInputEntry] = []
        func add(_ rel: String?, _ label: String, required: Bool) {
            guard let rel, !rel.isEmpty else { return }
            let url =
                rel.hasPrefix("/")
                ? URL(filePath: rel)
                : VectorCatalog.projectRoot.appending(path: rel)
            entries.append(.init(url: url, label: label, required: required))
        }
        // The pin surface is the OPERATIVE surface for the study kind
        // (2026-07-19, engineer finding): configuration CARRIED from
        // another type — the picker's never-delete promise — is neither
        // verified nor packaged, so a stale hidden concept can never
        // block a multi-agent freeze or bloat its evidence bundle.
        // Kind-agnostic pins (judging, taxonomy, human data, snapshot)
        // stay on both surfaces.
        let modelOutputOperative = manifest.studyKind == .modelOutput
        // Finer rule within model-output (engineer finding 2026-07-19):
        // concept machinery is inert for compare-agents studies without
        // forward references — their carried concepts/conditions/sweep
        // inputs are neither git-gated, snapshotted, nor bundled.
        let machinery = conceptMachineryOperative(manifest)
        for concept in machinery ? manifest.concepts : [] {
            if concept.options.method == .pinnedArtifact {
                entries += pinnedArtifactEntries(concept)
                continue
            }
            let paired = concept.options.method.isPaired
            // Paired concepts pin their whole stimulus directory; grand-mean
            // concepts keep stimuli under prompts/emotions/ but may still
            // carry a markers.json in prompts/concepts/<name>/.
            entries.append(
                .init(
                    url: VectorCatalog.conceptsDirectory.appending(component: concept.name),
                    label: "concept '\(concept.name)' stimulus directory",
                    required: paired))
            if !paired {
                entries.append(
                    .init(
                        url: VectorCatalog.emotionsDirectory
                            .appending(components: concept.name, "stories.jsonl"),
                        label: "concept '\(concept.name)' stories.jsonl",
                        required: true))
            }
            if concept.options.method == .designatedReference,
                let pin = concept.designatedReference
            {
                entries.append(
                    .init(
                        url: VectorCatalog.emotionsDirectory
                            .appending(components: pin.name, "stories.jsonl"),
                        label: "concept '\(concept.name)' designated reference "
                            + "'\(pin.name)' stories.jsonl",
                        required: true))
            }
            // Measurement-side pin: a non-null validationHash names exact
            // bytes (beside the stories for grand-mean concepts, inside the
            // stimulus directory for paired ones).
            let validationURL =
                paired
                ? VectorCatalog.conceptsDirectory
                    .appending(components: concept.name, "validation.jsonl")
                : VectorCatalog.emotionsDirectory
                    .appending(components: concept.name, "validation.jsonl")
            entries.append(
                .init(
                    url: validationURL,
                    label: "concept '\(concept.name)' validation.jsonl",
                    required: concept.validationHash != nil))
        }
        for concept in machinery
            ? (manifest.grandMeanCorpus?.concepts ?? []) : []
        {
            entries.append(
                .init(
                    url: VectorCatalog.emotionsDirectory
                        .appending(components: concept, "stories.jsonl"),
                    label: "grand-mean corpus member '\(concept)' stories.jsonl",
                    required: true))
        }
        for ref in ProbeMeasurements.references(manifest.probeMeasurements) {
            add(ref.path, "study measurement probe", required: true)
        }
        if modelOutputOperative {
            add(manifest.taskPromptsFile, "task prompts", required: true)
            add(manifest.capabilityBatteryFile, "capability battery", required: true)
            if manifest.numericParser != nil {
                add(ParserRegistry.registryFile, "parser registry", required: true)
            }
            if machinery, manifest.neutralCorpusHash != nil {
                add("prompts/neutral/corpus.jsonl", "neutral corpus", required: true)
            }
            for condition in machinery ? manifest.conditions : [] {
                add(
                    condition.neutralPCBasisPath,
                    "condition '\(condition.name)' neutral-PC basis", required: true)
            }
            for reader in manifest.readerRefs ?? [] {
                add(reader.path, "reader '\(reader.concept)' artifact", required: true)
            }
            // Declared validation controls are pinned INPUTS (C2): their
            // stimuli must travel with the bundle and be git-gated at
            // freeze, exactly like a study concept's.
            for control in machinery ? (manifest.validationControls ?? []) : [] {
                add(
                    "prompts/concepts/\(control.concept)",
                    "validation control '\(control.concept)' stimulus directory",
                    required: true)
            }
            for variant in manifest.variantConditions
            where variant.fromPromotion == nil {
                // Forward-referenced conditions have no artifact yet — the
                // server resolves them at run time from its own runs tree.
                add(variant.artifactPath, "variant '\(variant.name)' artifact", required: true)
                // ...and everything that artifact POINTS AT. Packing the
                // agent's JSON alone shipped a bundle whose injections named
                // vectors that did not exist on the far side: the study
                // failed on the cluster, after the queue wait and the model
                // load, with a missing-artifact error that read as a server
                // problem. These are `required`, so an unresolvable
                // dependency now refuses packaging here instead (B3,
                // fail closed).
                for dependency in variantArtifactDependencies(variant) {
                    add(dependency.path, dependency.label, required: true)
                }
                // A trained adapter's DATASET MANIFEST is a pinned input like
                // any other (LoRA readiness §0 amendment 1): verify()
                // re-hashes it, so it must be git-gated, snapshotted, and
                // packed with the study. Declared-only — legacy adapter
                // variants gain no entry.
                add(
                    variant.trainingProvenance?.datasetManifestPath,
                    "variant '\(variant.name)' training dataset manifest",
                    required: true)
            }
            // Sweep inputs are manifest-declared data ON the verify()
            // hash-pin surface (firewall closure 2026-07-20:
            // sweep.devPromptsHash + sweep.batteryHash, pinned at freeze):
            // a declared sweep cannot run without them.
            if machinery, let sweep = manifest.sweep {
                add(sweep.devPromptsFile, "sweep dev prompts", required: true)
                add(sweep.batteryFile, "sweep battery", required: true)
                // Choice instruments are inputs only when the objective
                // READS them (logprobShift) — a stale path under another
                // metric is inert, and a required-but-unread file must not
                // refuse packaging. The pin enumeration applies the same
                // rule (`sweepChoicePinEntries`).
                if sweep.selection?.objective?.metric == "logprobShift" {
                    add(
                        sweep.selection?.objective?.choicePromptsFile,
                        "sweep choice prompts", required: true)
                    // Per-concept instruments (choicePromptsFiles,
                    // 2026-08-02): every map value is a declared, required
                    // input — a bundle without one cannot run the sweep it
                    // declares.
                    for (concept, rel) in (sweep.selection?.objective?
                        .choicePromptsFiles ?? [:])
                        .sorted(by: { $0.key < $1.key })
                    {
                        add(rel, "sweep choice prompts '\(concept)'",
                            required: true)
                    }
                }
            }
        } else {
            add(manifest.multiAgentScenarioPath, "multi-agent scenario", required: true)
            // ...and every AGENT artifact the panel script names, plus what
            // those point at. A scenario carries its seats by path INSIDE the
            // JSON, so enumerating the script alone shipped a bundle whose
            // seats named variants absent on the far side — the same failure
            // the variantConditions branch above was already fixed for,
            // reproduced here because this branch never looked inside the
            // script. Required, so an unresolvable seat refuses PACKAGING
            // rather than dying on the GPU after the queue wait.
            for (path, label) in panelAgentDependencies(manifest.multiAgentScenarioPath) {
                add(path, label, required: true)
            }
        }
        add(manifest.judgeRubricFile, "judge rubric", required: true)
        add(manifest.reasoningStyleTaxonomyPath, "reasoning-style taxonomy", required: true)
        // The SAE candidate roster is a pinned input that verify re-hashes on
        // both engines, so a bundle without it is refused where it lands.
        // Declared-only: a study with no roster gains no entry. Not asked of
        // git, for the reason `gitGated` gives. Server twin: the same entry
        // in `experiment_store.pinned_input_entries`.
        if let roster = saeCandidatesPath(manifest) {
            entries.append(
                .init(
                    url: resolveProjectPath(roster), label: "SAE candidate manifest",
                    required: true, gitGated: false))
        }
        add(manifest.humanBaseline?.path, "human baseline", required: true)
        add(manifest.humanValidation?.path, "human validation", required: true)
        // A PRESERVED researcher-authored preregistration is a frozen input
        // like any other once freeze has stamped its hash: git-gated, packed,
        // re-hashed by verify. Keyed on the stamp, so a draft (and every
        // legacy frozen manifest) gains no entry — and the freeze that
        // creates the stamp does so after the snapshot pass, which is why
        // `exportPreregistration` copies it into pinned/ itself. Optional: a
        // bundle is still executable without it, and the missing file is
        // already verify's loud violation.
        if manifest.preregistrationHash?.isEmpty == false {
            entries.append(
                .init(
                    url: directory.appending(
                        components: manifest.name, preregistrationFilename),
                    label: "researcher-authored preregistration",
                    required: false))
        }
        entries.append(
            .init(
                url: directory.appending(components: manifest.name, "pinned"),
                label: "pinned-input snapshot", required: false))
        return entries
    }

    /// Concepts sitting in the workspace that the study does NOT declare as
    /// controls — the set the old ambient rule silently folded into the
    /// cosine matrix.
    ///
    /// Removing an implicit behaviour must not be invisible: a researcher who
    /// relied on those cosines needs to be told they are gone and how to keep
    /// them. Advisory only — an undeclared concept on disk is not an error,
    /// it is simply not evidence.
    static func undeclaredControlAdvisories(
        _ manifest: ExperimentManifest, availableConcepts: [String]
    ) -> [String] {
        let declared = Set((manifest.validationControls ?? []).map(\.concept))
        let pinned = Set(manifest.concepts.map(\.name))
        let undeclared = availableConcepts
            .filter { !declared.contains($0) && !pinned.contains($0) }
            .sorted()
        guard !undeclared.isEmpty else { return [] }
        let names = undeclared.joined(separator: ", ")
        return [
            "note: \(undeclared.count) concept(s) in this workspace are not "
                + "declared as validation controls and are NOT in the cosine "
                + "matrix: \(names). Discriminant evidence covers declared "
                + "inputs only — add them to validationControls (each with its "
                + "own stimulus hash and extraction options) to measure "
                + "against them."
        ]
    }

    /// The files a variant condition's agent artifact REFERENCES: each
    /// injection's vector pair, each adapter directory, and the neutral-PC
    /// basis it projects against.
    ///
    /// Unlike the rest of `pinnedInputEntries` this reads a file — it has
    /// to, because the dependency list exists only inside the artifact. A
    /// artifact that cannot be read or decoded returns nothing: the artifact
    /// entry itself is `required`, so packaging already refuses, and
    /// guessing dependency paths from an unparsed file would be worse than
    /// the honest refusal.
    static func variantArtifactDependencies(
        _ variant: ExperimentManifest.VariantCondition
    ) -> [(path: String, label: String)] {
        variantArtifactDependencies(
            artifactPath: variant.artifactPath, label: "variant '\(variant.name)'")
    }

    /// Path-addressed form, so a PANEL SEAT — which names its artifact inside
    /// the scenario rather than as a variant condition — walks the identical
    /// dependency surface instead of a parallel copy of it.
    static func variantArtifactDependencies(
        artifactPath: String, label: String
    ) -> [(path: String, label: String)] {
        guard !artifactPath.isEmpty,
            let data = try? Data(contentsOf: resolveProjectPath(artifactPath)),
            let artifact = try? JSONDecoder().decode(
                ModelVariantArtifact.self, from: data)
        else { return [] }

        var dependencies: [(path: String, label: String)] = []
        for injection in artifact.injections {
            // `vectorArtifactID` is an extension-less locator; the store
            // opens the two files beside it.
            let reference = ArtifactIdentity.canonical(injection.vectorArtifactID)
            for suffix in ["safetensors", "json"] {
                dependencies.append(
                    (
                        "\(reference).\(suffix)",
                        "\(label) vector "
                            + "'\(injection.concept)' (.\(suffix))"
                    ))
            }
        }
        for adapter in artifact.adapters {
            dependencies.append(
                (
                    ArtifactIdentity.canonical(adapter.adapterDirectory),
                    "\(label) adapter"
                ))
        }
        if let basis = artifact.neutralPCBasisPath, !basis.isEmpty {
            dependencies.append(
                (
                    ArtifactIdentity.canonical(basis),
                    "\(label) neutral-PC basis"
                ))
        }
        return dependencies
    }

    /// Agent artifacts a panel script names, and what those artifacts point
    /// at. Reads files, because the dependency list exists only inside them:
    /// the scenario names its seats' variants, each variant names its
    /// vectors, adapters and neutral basis. An unreadable scenario
    /// contributes nothing — its own entry is already required, so the
    /// refusal lands there instead of on a guess. Twin of the server's
    /// `_panel_agent_dependencies`.
    static func panelAgentDependencies(_ scenarioPath: String?) -> [(String, String)] {
        guard let scenarioPath, !scenarioPath.isEmpty,
            let data = try? Data(contentsOf: resolveProjectPath(scenarioPath)),
            let scenario = try? JSONDecoder().decode(MultiAgentScenario.self, from: data)
        else { return [] }

        var out: [(String, String)] = []
        var seen = Set<String>()
        for agent in scenario.agents {
            guard let artifact = agent.variantArtifactPath, !artifact.isEmpty,
                seen.insert(artifact).inserted
            else { continue }
            out.append((artifact, "panel seat '\(agent.name)' agent artifact"))
            // A seat's artifact has the same shape and dependency surface as
            // a variant condition's, so it walks through the same code.
            out.append(
                contentsOf: variantArtifactDependencies(
                    artifactPath: artifact, label: "panel seat '\(agent.name)'"))
        }
        return out
    }


    // MARK: Git pin cleanliness (freeze-time reproducibility gate)

    /// Absolute URLs of every input the manifest declares — what the stamped
    /// gitCommit must actually contain for the frozen manifest's hashes to be
    /// resolvable to bytes forever. Existence-filtered, deduplicated view
    /// over the `gitGated` entries of `pinnedInputEntries`; shared by the cleanliness gate and its tests.
    static func pinnedInputPaths(_ manifest: ExperimentManifest) -> [URL] {
        var seen = Set<String>()
        var urls: [URL] = []
        for entry in pinnedInputEntries(manifest) where entry.gitGated {
            let key = entry.url.standardizedFileURL.path
            guard !seen.contains(key),
                FileManager.default.fileExists(atPath: entry.url.path)
            else { continue }
            seen.insert(key)
            urls.append(entry.url)
        }
        return urls
    }

    /// Paths named by `git status --porcelain` output — anything listed is
    /// modified or untracked. Pure; unit-testable without git.
    static func offendingPorcelainPaths(_ porcelain: String) -> [String] {
        porcelain.split(separator: "\n")
            .map { String($0) }
            .filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
            .map { line in
                String(line.dropFirst(min(3, line.count)))
                    .trimmingCharacters(in: .whitespaces)
            }
            .sorted()
    }

    /// Every pinned input must be COMMITTED — tracked and unmodified — or the
    /// gitCommit freeze stamps cannot resolve the pinned hashes to bytes (the
    /// "untracked inputs with completed runs" reproducibility hole, caught at
    /// the only moment it matters). Skipped when the workspace is not a git
    /// work tree or under a test root override; `freeze --force` skips loudly.
    private static func checkGitPinCleanliness(_ manifest: ExperimentManifest) throws {
        guard rootOverride == nil else { return }
        let root = VectorCatalog.projectRoot
        guard runGit(["rev-parse", "--is-inside-work-tree"], in: root) == "true" else {
            return
        }
        let pinned = pinnedInputPaths(manifest)
        guard !pinned.isEmpty else { return }
        guard
            let porcelain = runGit(
                ["status", "--porcelain", "--"] + pinned.map(\.path), in: root)
        else { return }
        let offending = offendingPorcelainPaths(porcelain)
        guard !offending.isEmpty else { return }
        let shown = offending.prefix(8).joined(separator: ", ")
            + (offending.count > 8 ? " …" : "")
        throw ExperimentError(
            reason: "cannot freeze '\(manifest.name)': pinned input(s) not "
                + "committed to git — \(shown) — the stamped gitCommit must "
                + "contain the bytes the manifest's hashes name (commit them, "
                + "or freeze --force)")
    }

    /// Freeze auto-commits only a MANAGED WORKSPACE: never under the test
    /// root override, never the legacy code-checkout fallback (auto-`git add
    /// -A` on the developer's repo would commit unrelated work — dev behavior
    /// stays byte-identical), only when the root is a git work tree
    /// (elsewhere the pinned/ snapshot is the reproducibility floor), and —
    /// since WP1 — never when the workspace is a SUBDIRECTORY of a larger
    /// repository (`nestedWorkspaceRepositoryRoot`, the Swift twin of the
    /// server's `_auto_commit_workspace` safety-skip).
    static func freezeAutoCommitIsEnabled() -> Bool {
        guard rootOverride == nil else { return false }
        let root = VectorCatalog.projectRoot.standardizedFileURL
        guard root.path != VectorCatalog.bundledSeedRoot.standardizedFileURL.path else {
            return false
        }
        guard runGit(["rev-parse", "--is-inside-work-tree"], in: root) == "true"
        else { return false }
        return nestedWorkspaceRepositoryRoot(of: root) == nil
    }

    /// The enclosing git work-tree root when `root` is a SUBDIRECTORY of a
    /// larger repository; nil when `root` IS its own work-tree root, or is
    /// no work tree at all.
    ///
    /// The hazard this closes (WP1, the server's rule since 2026-07-13):
    /// people hand-create workspaces inside bigger repos. Swift's freeze
    /// auto-commit scoped `git add -A .` to the workspace directory, which
    /// avoids sweeping up the parent repo's unrelated work — but it still
    /// lands a commit in the PARENT repo's history as a side effect of
    /// freezing a study. That is someone else's repository. Skip, say so
    /// loudly, and let `checkGitPinCleanliness` refuse dirty pins instead:
    /// the researcher commits the pinned inputs themselves, in the repo
    /// they own.
    static func nestedWorkspaceRepositoryRoot(of root: URL) -> URL? {
        guard let top = runGit(["rev-parse", "--show-toplevel"], in: root),
            !top.isEmpty
        else { return nil }
        let topURL = URL(filePath: top).resolvingSymlinksInPath().standardizedFileURL
        let base = root.resolvingSymlinksInPath().standardizedFileURL
        return topURL.path == base.path ? nil : topURL
    }

    /// The advisory printed when the skip above fires. Pure so it can be
    /// asserted; wording mirrors the server's message family.
    static func nestedWorkspaceAutoCommitAdvisory(
        freezing name: String, workspace: URL, repository: URL
    ) -> String {
        "⚠︎ freeze '\(name)': auto-commit skipped — workspace '\(workspace.path)' "
            + "is a subdirectory of the git repository at '\(repository.path)', "
            + "and committing that repo as a side effect would be hostile. "
            + "Commit the pinned inputs yourself (or freeze --force)."
    }

    // MARK: - The freeze-gate table (one table, both branches)

    /// How one gate would decline, in the two renderings freeze has always
    /// used: the full refusal prose, and the bare reason the `--force`
    /// warning prints. `repairAction` is the machine-readable remedy (WP0
    /// step 2); `underlying` is set only when the check threw something
    /// other than an `ExperimentError`, so the refusal path can rethrow that
    /// error verbatim rather than re-wrapping it.


    /// One freeze gate: its closed-vocabulary id, and the check that reports
    /// how it would decline (nil = the gate passes).


    /// Wraps a throwing gate check as a table entry. The refusal keeps the
    /// check's own prose verbatim; the forced rendering is the same string
    /// with freeze's preamble stripped — exactly what `forceEvaluate` did
    /// before this table existed.
    private static func freezeGateEntry(
        _ gate: FreezeGate, name: String, repairAction: String,
        _ check: @escaping (ExperimentManifest) throws -> Void
    ) -> FreezeGateEntry {
        FreezeGateEntry(gate: gate) { manifest in
            FreezePolicy.checkedOutcome(
                gate, name: name, repairAction: repairAction,
                result: Result { try check(manifest) })
        }
    }

    /// The git-cleanliness gate, built once because it is evaluated at one of
    /// TWO points: before the freeze transaction where freeze does not
    /// auto-commit (the legacy code-checkout root), and after the
    /// auto-commit where it does — dirty pins are self-healing there, so the
    /// gate can only speak once the commit has been attempted.
    private static func freezeGitCleanGate(name: String) -> FreezeGateEntry {
        freezeGateEntry(
            .gitClean, name: name,
            repairAction: "commit the pinned inputs to the workspace git repo, "
                + "or freeze --force"
        ) { try checkGitPinCleanliness($0) }
    }

    /// THE freeze-gate table: every force-skippable gate, in freeze's
    /// historical refusal order, each paired with its closed-vocabulary id.
    ///
    /// Hoisted out of the `--force` branch (WP0 step 2) so ONE table drives
    /// both branches — refusal names the gate, force stamps it — instead of
    /// the id existing only where `forcedGatesSkipped` was written. Python
    /// twin: `_evaluate_freeze_gates`, which has evaluated every gate on
    /// both paths since 2026-07-13 (its own historical order differs where
    /// `judgeValidity` sits; the VOCABULARY is what the engines share, not
    /// the evaluation order).
    ///
    /// Read-only: no gate mutates the manifest, so evaluating all of them on
    /// the refusal path — where freeze used to short-circuit at the first —
    /// changes nothing but the completeness of `FreezeRefusal.gates`.
    ///
    /// Never in this table, deliberately: `verify()` pin violations, missing
    /// sweep-input pins, and the frozen-status guard. Those are pin-surface
    /// integrity, the never-skippable class — `--force` does not reach them
    /// and they own no gate id.
    static func freezeGateTable(
        name: String, autoCommit: Bool,
        runSubstrate: String = ExperimentStore.evidenceSubstrate
    ) -> [FreezeGateEntry] {
        var table: [FreezeGateEntry] = []
        table.append(
            FreezeGateEntry(gate: .revision) { value in
                FreezePolicy.revision(value, name: name)
            })
        table.append(
            FreezeGateEntry(gate: .revision) { manifest in
                FreezePolicy.symbolicRevision(manifest, name: name)
            })
        // "measurementPins": measurement-pin DRIFT stays an unskippable
        // verify() violation and unpinned legacy inputs stay advisory, so
        // this gate covers only pins that are present and invalid. The study
        // dtype is the first (2026-07-24) — an input that determines what
        // gets measured rather than what gets loaded.
        table.append(
            FreezeGateEntry(gate: .measurementPins) { manifest in
                FreezePolicy.dtype(manifest, name: name)
            })
        // "selectionEvidence": a condition the study runs rests on a sweep
        // recommendation the answer rules hold back, or one another recipe
        // of its concept earned. Before the validation
        // gate, whose evidence the repair (a change to the conditions) would
        // otherwise make the researcher gather twice. Server twin:
        // `freeze_policy.evaluate`.
        table.append(
            FreezeGateEntry(gate: .selectionEvidence) { manifest in
                RecipeSinceSweep.freezeOutcome(manifest, name: name)
            })
        // Model-output surfaces: gated on the study kind that USES them. A
        // panel carrying these from a kind switch executes none of them, and
        // refusing its freeze over them contradicts the advisory this same
        // type emits about carried configuration. The predicate is asked per
        // evaluation, not baked into the table, so the table's SHAPE is the
        // vocabulary and only its answers depend on the manifest.
        table.append(
            FreezeGateEntry(gate: .validateEvidence) { manifest in
                guard modelOutputSurfacesOperative(manifest),
                    !manifest.concepts.isEmpty || !manifest.conditions.isEmpty,
                    !optvecExemptFromValidateGate(manifest),
                    !isBaselineOnlyStudy(manifest)
                else { return nil }
                var facts = FreezePolicy.ValidationFacts(
                    hasMatchingEvidence: validationEvidence(
                        for: manifest, runSubstrate: runSubstrate) != nil)
                if facts.hasMatchingEvidence {
                    facts.vacuousProblem = vacuousValidationEvidenceProblem(
                        for: manifest, runSubstrate: runSubstrate)
                    if facts.vacuousProblem != nil {
                        let concepts = vacuousValidationEvidence(
                            for: manifest, runSubstrate: runSubstrate)
                        facts.vacuousRepair = vacuousValidationMachineRepair(
                            for: manifest, vacuousConcepts: concepts,
                            runSubstrate: runSubstrate)
                    }
                } else {
                    // Matching evidence on the OTHER substrate turns a
                    // dead-end refusal into the one-flag repair it usually
                    // is: the study runs where that evidence was made. Only
                    // evidence that freeze would accept there counts — a
                    // vacuous run would trade this refusal for that one.
                    let other =
                        runSubstrate == evidenceSubstrate
                        ? WorkspaceScoping.serverSubstrate : evidenceSubstrate
                    if validationEvidence(for: manifest, runSubstrate: other) != nil,
                        vacuousValidationEvidenceProblem(
                            for: manifest, runSubstrate: other) == nil
                    {
                        facts.matchingEvidenceElsewhere = other
                    }
                }
                return FreezePolicy.validation(
                    manifest, name: name, runSubstrate: runSubstrate, facts: facts)
            })
        let variantValidity = freezeGateEntry(
            .variantValidity, name: name,
            repairAction: "re-save the variant with hashed adapter weights and re-attach "
                + "it so freeze can pin the dataset manifest, or freeze --force"
        ) { try checkVariantValidity($0) }
        table.append(
            FreezeGateEntry(gate: .variantValidity) { manifest in
                guard modelOutputSurfacesOperative(manifest) else { return nil }
                return variantValidity.evaluate(manifest)
            })
        // Same class as `validateEvidence` (dry run #2, P2): this gate reads
        // battery evidence stamped with the RUN substrate, so under
        // `--run-substrate server` a `steerlab-cli experiment validate` can
        // never satisfy it. The sentence is unchanged; only the binary moves.
        // Server twin: `freeze_gate_repair`, which names `steerlab-server`
        // unconditionally because THAT engine's `_check_battery_evidence`
        // has no run-substrate seam — it accepts only
        // `python-hf-transformers` evidence.
        let batteryRepair =
            "re-run '\(validateCLI(forRunSubstrate: runSubstrate)) "
            + "experiment validate \(name)' "
            + "(\(FreezePolicy.batteryScopePhrase)), or freeze --force"
        table.append(
            FreezeGateEntry(gate: .batteryEvidence) { manifest in
                guard modelOutputSurfacesOperative(manifest) else { return nil }
                // A study with a policy agent that owes a static-part
                // reading is told which engines take it (server twin: the
                // same sentence appended by `freeze_gate_repair`).
                let owes = manifest.variantConditions.contains(
                    where: FreezePolicy.owesStaticPartReading)
                return freezeGateEntry(
                    .batteryEvidence, name: name,
                    repairAction: batteryRepair
                        + (owes ? ". " + FreezePolicy.staticPartReadingNote : "")
                ) { try checkVariantBatteryEvidence($0, runSubstrate: runSubstrate) }
                .evaluate(manifest)
            })
        // Judge validity is NOT model-output-only: a panel's turns are
        // flattened into generations and judged like any other output.
        table.append(
            freezeGateEntry(
                .judgeValidity, name: name,
                repairAction: "steerlab-cli experiment pin-rubric \(name) "
                    + "\(JudgeRubricStore.defaultRubricFile) --judges "
                    + "<name>:<kind>[,…] — a rubric FILE and at least one "
                    + "judge the pipeline can actually run (a panel of two or "
                    + "more must be DISTINCT), or freeze --force"
            ) { try checkJudgeEvaluationValidity($0) })
        if !autoCommit {
            table.append(freezeGitCleanGate(name: name))
        }
        return table
    }

    /// Turns the table's failures into the typed refusal freeze throws:
    /// `reason` is the FIRST failure's prose (byte-identical to what freeze
    /// threw before the table existed), `gate` is that failure's id, and
    /// `gates` is every failure in vocabulary order — the same order and the
    /// same ids the `forcedGatesSkipped` stamp uses.
    private static func freezeRefusal(_ failures: [FreezeGateOutcome]) -> Error? {
        FreezePolicy.freezeRefusal(failures)
    }

    /// `git add -A . && git commit -m "freeze <name>"` on the workspace root.
    /// Best-effort: a clean tree is a no-op, and any git failure is left for
    /// `checkGitPinCleanliness` to report loudly — never silently.
    ///
    /// Reached only for a workspace that IS its own git work-tree root:
    /// `freezeAutoCommitIsEnabled` now safety-skips a workspace nested
    /// inside a larger repository, so the `.` pathspec below is no longer
    /// the only thing standing between a freeze and a commit in someone
    /// else's history.
    private static func autoCommitWorkspace(freezing name: String) {
        let root = VectorCatalog.projectRoot
        guard let porcelain = runGit(["status", "--porcelain"], in: root),
            !porcelain.isEmpty
        else { return }
        _ = runGit(["add", "-A", "."], in: root)
        _ = runGit(["commit", "-m", "freeze \(name)"], in: root)
    }

    private static func runGit(_ arguments: [String], in root: URL) -> String? {
        let process = Process()
        process.executableURL = URL(filePath: "/usr/bin/git")
        process.arguments = ["-C", root.path] + arguments
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = Pipe()
        do {
            try process.run()
        } catch {
            return nil
        }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { return nil }
        return String(decoding: data, as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// One-way: verifies all pinned inputs, requires a model revision and a
    /// matching `validate` run (the circularity firewall is mechanical, not
    /// remembered — `force` skips the evidence gates but never pin
    /// violations, and since 2026-07-13 a forced freeze is LOUD and STAMPED:
    /// every skipped-and-failing gate is logged and recorded in the manifest
    /// as `freezeForced` + `forcedGatesSkipped`), stamps the content hash
    /// and the current git commit, and makes the manifest read-only.
    @discardableResult
    /// `runSubstrate` (Mac-authority mode, 2026-07-21): the engine the
    /// study's measured runs will execute on — validate/battery evidence
    /// counts on THAT substrate, not on the substrate performing the
    /// freeze. Default keeps the historical freeze-where-you-run rule; the
    /// app passes `WorkspaceScoping.serverSubstrate` when freezing locally
    /// for a server-bound study (unpaired server Compute), and the CLI
    /// exposes `--run-substrate server`. Every other gate — pins, revision,
    /// judges, variants, git cleanliness — is substrate-independent and
    /// unchanged.
    public static func freeze(
        name: String, force: Bool = false,
        runSubstrate: String = ExperimentStore.evidenceSubstrate
    ) throws -> ExperimentManifest {
        let storage = ExperimentRepository(workspaceRoot: workspaceRoot)
        return try ManifestFileTransaction.withLock(
            manifestURL: storage.manifestURL(name), workspaceRoot: storage.workspaceRoot
        ) {
            var manifest = try load(name: name)
            try ManifestMutationPolicy.admitFreeze(manifest)
            // Pin the revision the local cache would actually run, if not set.
            if manifest.modelRevision == nil {
                manifest.modelRevision = SteeredContainerLoader.cachedRevision(
                    for: manifest.modelID)
            }
            // Variant studies pin the capability battery (default preset battery
            // if none chosen) so the frozen manifest names the exact battery its
            // validation evidence scored.
            // Every model-output-only PIN is scoped the same way the gates are: a
            // panel carrying agents or concepts across a kind switch must not have
            // a battery, marker rubric, training provenance or parser registry
            // stamped into its frozen manifest for configuration it never
            // executes (external review round 14). The predicate governs the whole
            // freeze transaction, not just gate evaluation.
            let modelOutputSurfaces = modelOutputSurfacesOperative(manifest)
            if modelOutputSurfaces, !manifest.variantConditions.isEmpty,
                manifest.capabilityBatteryFile == nil
            {
                pinCapabilityBattery(into: &manifest)
            }
            // Local-judge revision pin (cross-engine key "judges[].revision",
            // 2026-07-23): a local judge that resolves to the STUDY model
            // inherits the study's pinned revision when its own is blank — the
            // judging path then loads exactly the pinned bytes. Different-model
            // local judges keep a blank revision (no study pin to inherit); a
            // declared revision is never overwritten.
            if let studyRevision = manifest.modelRevision, var judges = manifest.judges {
                for index in judges.indices
                where judges[index].kind.trimmingCharacters(in: .whitespacesAndNewlines)
                    == "local" && (judges[index].revision ?? "").isEmpty
                {
                    let declared = (judges[index].model ?? "")
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if declared.isEmpty || declared == manifest.modelID {
                        judges[index].revision = studyRevision
                    }
                }
                manifest.judges = judges
            }
            // Measurement-side markers pin: the frozen manifest names the exact
            // scoring rubrics its runs will read. Only pinned when absent — a
            // pinned-but-drifted markersHash must surface as a verify violation
            // below, never be silently re-pinned.
            if modelOutputSurfaces, manifest.markersHash == nil {
                manifest.markersHash = liveMarkersHash(manifest)
            }
            // Adapter training-provenance pin (cross-engine key
            // "variantConditions[].trainingProvenance", LoRA readiness §0
            // amendment 1): freeze is the pin moment for a trained adapter's
            // DATASET — stamped from the adapter's own v2 sidecar, BEFORE the
            // freeze hash, so the frozen manifest is self-describing and later
            // drift in the training data is a verify violation. Usually a no-op
            // here: the sidecar is a server artifact (see the asymmetry note on
            // `pinTrainingProvenance`).
            if modelOutputSurfaces {
                pinTrainingProvenance(into: &manifest)
            }
            // Numeric-parser registry pin (cross-engine key "parserRegistryHash"):
            // freeze is the pin moment for the registry the named parser reads —
            // stamped only when absent, BEFORE the freeze hash, so later drift is
            // a verify violation, never a silent re-pin. A study that names no
            // parser gets no new key (legacy bytes unchanged).
            if modelOutputSurfaces, manifest.numericParser != nil,
                manifest.parserRegistryHash == nil
            {
                manifest.parserRegistryHash = ParserRegistry.liveHash()
            }
            // Sweep-input pins (cross-engine keys "sweep.devPromptsHash" +
            // "sweep.batteryHash", firewall closure 2026-07-20): freeze is the
            // pin moment for the files the sweep SELECTS on — stamped only when
            // absent and the file exists, BEFORE the freeze hash, so later
            // drift is a verify violation, never a silent re-pin. Only an
            // OPERATIVE declared sweep gains keys (legacy bytes unchanged
            // elsewhere). The ex-post provenance stamp
            // (selection.devPromptsHash) is unchanged — sweep start refuses on
            // a pin mismatch, so pin and provenance can only agree.
            if conceptMachineryOperative(manifest) {
                pinSweepInputs(into: &manifest)
                // A sweep input that could not be pinned (missing file) REFUSES
                // the freeze, force included: this is pin-surface integrity —
                // the never-skippable class, like verify() itself — not an
                // evidence gate. A forced freeze with an absent pin would leave
                // the sweep-start legacy-unpinned fallback open to whatever
                // bytes later appear at the path, and no `forcedGatesSkipped`
                // stamp can neutralize data accepted silently at run time.
                // Carried-inert sweeps (this whole branch) neither pin nor
                // block, exactly as before.
                let missingSweepInputs = missingSweepInputRefusals(manifest)
                guard missingSweepInputs.isEmpty else {
                    throw ExperimentError(
                        reason: "cannot freeze '\(name)':\n  - "
                            + missingSweepInputs.joined(separator: "\n  - "))
                }
            }
            let violations = verify(manifest)
            guard violations.isEmpty else {
                // Typed (`VerificationRefusal`): this was a bare error, so a
                // draft with nothing attached answered `failed`/`verbFailed`
                // — what a crash answers. The prose is unchanged except for
                // the empty study, which gets plain words and a repair that
                // says what to attach.
                throw VerificationRefusal.error(
                    name: name, violations: violations,
                    reason: "cannot freeze '\(name)':\n  - "
                        + violations.joined(separator: "\n  - "))
            }
            // Panel identity: a pinned panel in which two agents, or two
            // turns, share an ID REFUSES the freeze, force included. Record
            // identity is the never-skippable class, like the pins above — a
            // turn ID keys resume and the per-turn seed, and an agent ID is
            // what a record names its seat by, so a study frozen over a
            // repeated ID produces records nobody can attribute and no
            // `forcedGatesSkipped` stamp can repair. Asked HERE and not in
            // `verify`: verify also admits reads of runs that already exist,
            // and those must keep opening.
            if let refusal = MultiAgentRunner.pinnedPanelIdentityRefusal(for: manifest) {
                throw refusal
            }
            let autoCommit = freezeAutoCommitIsEnabled()
            // The nested-workspace safety-skip is LOUD: silently not committing
            // would look identical to "there was nothing to commit", and the
            // cleanliness gate's refusal moments later would read as a mystery.
            if !autoCommit, rootOverride == nil,
                let enclosing = nestedWorkspaceRepositoryRoot(
                    of: VectorCatalog.projectRoot.standardizedFileURL)
            {
                print(
                    nestedWorkspaceAutoCommitAdvisory(
                        freezing: name,
                        workspace: VectorCatalog.projectRoot.standardizedFileURL,
                        repository: enclosing))
            }
            // ONE gate table drives both branches (WP0 step 2). Under --force
            // every gate is still EVALUATED — each failure is logged loudly and
            // recorded in the frozen manifest ("freezeForced" +
            // "forcedGatesSkipped"), so a forced freeze can never pass as a
            // clean one. Without force the FIRST failure refuses, with its prose
            // unchanged, now carrying the gate id it always computed and dropped.
            var forcedGateFailures: [String] = []
            func recordForcedFailure(_ id: String, _ reason: String) {
                forcedGateFailures.append(id)
                print("⚠︎ freeze --force: skipping gate '\(id)' which would have failed — \(reason)")
            }
            let gateFailures = freezeGateTable(
                name: name, autoCommit: autoCommit, runSubstrate: runSubstrate
            ).compactMap { $0.evaluate(manifest) }
            if !force {
                if let refusal = freezeRefusal(gateFailures) { throw refusal }
            } else {
                for failure in gateFailures {
                    recordForcedFailure(failure.gate.rawValue, failure.forced)
                }
            }

            // Frozen studies must be self-contained: pinned scenario/variant
            // inputs that live under gitignored runs/ are copied into the
            // experiment directory (byte-identical, hash-checked by the
            // re-verify) so the git-tracked manifest never points at an
            // unversioned file. Happens BEFORE the freeze hash is stamped
            // because it rewrites the pinned paths.
            try pinExternalInputs(into: &manifest)
            // Full pinned snapshot: every pinned input, byte-copied into
            // experiments/<name>/pinned/ — the no-git reproducibility floor.
            try snapshotPinnedInputs(for: manifest)
            let postPinViolations = verify(manifest)
            guard postPinViolations.isEmpty else {
                throw ExperimentError(
                    reason: "cannot freeze (after pinning inputs):\n  - "
                        + postPinViolations.joined(separator: "\n  - "))
            }

            // Freeze = commit + stamp as one gesture (shipped-app semantics):
            // the workspace is committed BEFORE the gitCommit stamp is read, so
            // the stamped commit contains the pinned bytes and the snapshot. If
            // the workspace is not a git tree this is a silent skip (the pinned/
            // snapshot is the floor); if the commit fails, the cleanliness gate
            // below fires loudly.
            if autoCommit {
                autoCommitWorkspace(freezing: manifest.name)
                // The same table entry as the pre-transaction gate, evaluated at
                // the only moment it can speak here — after the auto-commit.
                if let failure = freezeGitCleanGate(name: name).evaluate(manifest) {
                    if !force {
                        if let refusal = freezeRefusal([failure]) { throw refusal }
                    } else {
                        recordForcedFailure(failure.gate.rawValue, failure.forced)
                    }
                }
            }

            manifest.appVersion = SteerLabVersion.current
            if force {
                // Ordered by the fixed vocabulary so the stamp is stable across
                // engines and re-freezes.
                manifest.freezeForced = true
                manifest.forcedGatesSkipped =
                    FreezeGate.vocabulary.filter(forcedGateFailures.contains)
            }
            // The battery-not-applied stamp (a lifecycle stamp like the two
            // above, excluded from the content hash): which conditions the
            // battery gate did not ask about, and why. Written on a clean
            // freeze and a forced one alike — it describes the study, not
            // how it was frozen — and nil when the battery applied to every
            // condition, so no other study's frozen bytes change.
            let batteryNotApplied = FreezePolicy.batteryNotApplied(manifest)
            manifest.capabilityBatteryNotApplied =
                batteryNotApplied.isEmpty ? nil : batteryNotApplied
            manifest.status = .frozen
            manifest.frozenAt = ISO8601DateFormatter().string(from: Date())
            manifest.frozenBy = "swift"
            manifest.freezeHash = freezeContentHash(manifest)
            manifest.gitCommit = currentGitCommit()

            // A9: export the freeze-time settings summary beside the frozen
            // manifest — generated at the freeze instant from the frozen
            // manifest so it cannot disagree with what was frozen (the server's
            // `_write_preregistration` twin: same sections, facts, and
            // destination rule; byte-identity across engines is a non-goal).
            // Best-effort like the server's — a failed export never un-freezes
            // a stamped manifest. BEFORE the manifest is written, because the
            // export stamps its own two freeze stamps into it, and a stamp that
            // lands after the write is a stamp nobody can read back.
            exportPreregistration(
                into: directory.appending(component: manifest.name), &manifest)
            // Bypass the frozen-immutability guard for this one transition.
            // (`admitFreeze` refused unknown keys, so the file document adds
            // none here; it is the one manifest writer either way.)
            let url = manifestURL(manifest.name)
            try ManifestFileDocument.data(manifest).write(to: url, options: .atomic)
            // The stamped manifest cannot be inside the commit it stamps (a
            // commit cannot contain its own hash), so a managed workspace gets a
            // follow-up stamp commit — freeze leaves the tree clean. The
            // gitCommit field still names the commit holding the pinned bytes.
            if autoCommit {
                autoCommitWorkspace(freezing: "\(manifest.name) (stamp)")
            }
            return manifest
        }
    }

    /// The generated preregistration's self-identification line — both
    /// engines emit it verbatim (server twin:
    /// `experiment_store.PREREG_GENERATED_MARKER`). It is the LAST line of
    /// the generated summary, and the destination rule keys on that
    /// position, never on the line merely appearing somewhere.
    public static let preregistrationGeneratedMarker =
        "*Generated at freeze; do not edit."

    /// The generated summary's first line, up to the study name (server twin:
    /// `experiment_store.PREREG_GENERATED_HEADER_PREFIX`). Together with the
    /// marker's terminal position this is the structural signature of a file
    /// this instrument wrote.
    public static let preregistrationGeneratedHeaderPrefix = "# Preregistration: "

    /// The canonical preregistration path inside an experiment directory
    /// (server twin: `experiment_store.PREREG_FILENAME`).
    public static let preregistrationFilename = "preregistration.md"

    /// Where the generated settings summary lands when preregistration.md is
    /// researcher-authored (server twin:
    /// `experiment_store.PREREG_FROZEN_SETTINGS_FILENAME`).
    public static let preregistrationFrozenSettingsFilename =
        "preregistration-frozen-settings.md"

    /// True only when the file at `url` is PROVABLY this instrument's own
    /// generated settings summary — the single case in which freeze may
    /// overwrite it. Everything else is researcher-authored and preserved;
    /// when in doubt, preserve (server twin:
    /// `experiment_store._preregistration_is_generated`).
    ///
    /// The rule, in order:
    ///
    /// 1. unreadable → authored (an unreadable file is never provably ours);
    /// 2. a stamped `preregistrationHash` the bytes match → authored;
    /// 3. a stamped `preregistrationGeneratedHash` the bytes match →
    ///    generated;
    /// 4. EITHER stamp present but matching neither → authored: a stamp
    ///    exists and these are not the bytes it names, so the file was
    ///    edited or replaced and its content is not ours to destroy;
    /// 5. no stamp at all (a freeze that predates them) → the structural
    ///    fallback: the first line must open with
    ///    `preregistrationGeneratedHeaderPrefix` AND the final non-empty
    ///    line must open with `preregistrationGeneratedMarker`.
    ///
    /// Step 5 is strictly POSITIONAL because the old rule was a substring
    /// test (`contains(marker)`): a researcher who copied a generated summary
    /// and wrote commitments above it — footer left in place, the natural way
    /// to do that — was classified as generated and destroyed. Commitments
    /// above the footer move the header off line 1; commitments below it move
    /// the marker off the last non-empty line; either way the file is
    /// preserved.
    static func preregistrationIsGenerated(
        at url: URL, manifest: ExperimentManifest
    ) -> Bool {
        guard let payload = try? Data(contentsOf: url) else { return false }
        let digest = sha256Hex(payload)
        if let authored = manifest.preregistrationHash, authored == digest {
            return false
        }
        if let generated = manifest.preregistrationGeneratedHash,
            generated == digest
        {
            return true
        }
        if manifest.preregistrationHash?.isEmpty == false
            || manifest.preregistrationGeneratedHash?.isEmpty == false
        {
            return false
        }
        guard let text = String(data: payload, encoding: .utf8) else { return false }
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        guard let first = lines.first,
            first.hasPrefix(preregistrationGeneratedHeaderPrefix)
        else { return false }
        for line in lines.reversed() {
            let stripped = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !stripped.isEmpty else { continue }
            return stripped.hasPrefix(preregistrationGeneratedMarker)
        }
        return false
    }

    /// Write the freeze-time settings summary into the experiment directory
    /// and STAMP the manifest with what it found there (server twin:
    /// `_write_preregistration`, destination rule and stamps included).
    ///
    /// Destination rule (field incident 2026-08-29): the summary lands at
    /// `preregistration.md` only when that path is free or holds a file that
    /// is provably this instrument's own output
    /// (`preregistrationIsGenerated`). A researcher-authored file at that
    /// path — analysis commitments written before any data existed, the
    /// scientifically load-bearing kind of preregistration — is preserved
    /// byte-for-byte, and the generated summary lands beside it as
    /// `preregistrationFrozenSettingsFilename` instead, announced loudly.
    /// Existing frozen directories are never rewritten by this rule — it
    /// governs future freezes only. Best-effort: a failed write never
    /// un-freezes a stamped manifest.
    ///
    /// STAMPS (review 2026-08-29, P1): a preserved authored file's SHA-256
    /// lands at `preregistrationHash` and the generated summary's at
    /// `preregistrationGeneratedHash`, so the freeze actually FREEZES what it
    /// preserved — verify re-hashes it, the pin surface carries it into
    /// bundles, and a copy goes into the experiment's `pinned/` for the
    /// no-git floor. The caller must therefore run this BEFORE it writes the
    /// manifest.
    static func exportPreregistration(
        into experimentDirectory: URL, _ manifest: inout ExperimentManifest
    ) {
        let fm = FileManager.default
        // No experiment directory (the server's legacy flat-manifest case):
        // nothing is written, so nothing is stamped either — a stamp naming
        // bytes that do not exist is worse than no stamp.
        var isDirectory: ObjCBool = false
        guard fm.fileExists(atPath: experimentDirectory.path, isDirectory: &isDirectory),
            isDirectory.boolValue
        else { return }
        let canonical = experimentDirectory.appending(
            component: preregistrationFilename)
        var target = canonical
        var authoredDigest: String?
        if fm.fileExists(atPath: canonical.path),
            !preregistrationIsGenerated(at: canonical, manifest: manifest),
            let authored = try? Data(contentsOf: canonical)
        {
            authoredDigest = sha256Hex(authored)
            print(
                "⚠︎ freeze '\(manifest.name)': \(preregistrationFilename) is "
                    + "researcher-authored — preserving it untouched and "
                    + "FREEZING it (sha256 \(authoredDigest!.prefix(12))…, "
                    + "stamped preregistrationHash, snapshotted into pinned/, "
                    + "verified from now on); the generated settings summary "
                    + "lands as \(preregistrationFrozenSettingsFilename).")
            // The no-git reproducibility floor for the one pinned input whose
            // identity is only decided HERE — `snapshotPinnedInputs` ran
            // earlier in the freeze, before this file was classified, so this
            // copy is made by hand. Flat destination on both engines.
            let snapshot = experimentDirectory.appending(
                components: "pinned", preregistrationFilename)
            try? fm.createDirectory(
                at: snapshot.deletingLastPathComponent(),
                withIntermediateDirectories: true)
            if fm.fileExists(atPath: snapshot.path) {
                try? fm.removeItem(at: snapshot)
            }
            try? authored.write(to: snapshot, options: .atomic)
            target = experimentDirectory.appending(
                component: preregistrationFrozenSettingsFilename)
        }
        let body = preregistrationMarkdown(manifest)
        try? body.write(to: target, atomically: true, encoding: .utf8)
        manifest.preregistrationGeneratedHash = sha256Hex(Data(body.utf8))
        // This freeze OWNS preregistration.md when nothing was preserved, so
        // a stale stamp inherited from a copied experiment directory must not
        // survive to make verify demand bytes nobody preserved.
        manifest.preregistrationHash = authoredDigest
    }

    /// Freeze-time preregistration integrity (review 2026-08-29, P1: freeze
    /// preserved the file but froze nothing about it, so a post-freeze edit —
    /// or a swap — was undetectable, and a no-git workspace or a shipped
    /// bundle had no integrity at all). ABSENT stamp = a freeze that owned
    /// the path, or a frozen experiment predating the stamp = no obligation
    /// and no violation; PRESENT with a mismatch is drift. Server twin:
    /// `Manifest.verify`'s preregistration block.
    static func preregistrationViolations(
        _ manifest: ExperimentManifest
    ) -> [String] {
        guard let pinned = manifest.preregistrationHash, !pinned.isEmpty,
            !manifest.name.isEmpty
        else { return [] }
        let url = directory.appending(
            components: manifest.name, preregistrationFilename)
        guard let data = try? Data(contentsOf: url) else {
            return [
                "researcher-authored preregistration: file missing at "
                    + "experiments/\(manifest.name)/\(preregistrationFilename)"
            ]
        }
        let live = sha256Hex(data)
        guard live != pinned else { return [] }
        return [
            "researcher-authored preregistration changed since pinning "
                + "(have \(live.prefix(12))…, pinned \(pinned.prefix(12))…)"
        ]
    }

    /// The preregistration export's content — the study's settings-chosen-
    /// before-measurement statement, derived from the FROZEN manifest.
    /// Section headings and facts mirror the server's
    /// `_write_preregistration` (experiment_store.py); engines are not
    /// byte-identical (number formatting differs), but a reader of either
    /// file sees the same design. Pure and fixture-testable.
    public static func preregistrationMarkdown(
        _ manifest: ExperimentManifest, capabilities: ModelCapabilities? = nil
    ) -> String {
        let formatNumber = preregistrationNumber
        var lines = [
            "# Preregistration: \(manifest.name)",
            "",
            "- **Frozen at:** \(manifest.frozenAt ?? "None")",
            "- **Freeze hash:** `\(manifest.freezeHash ?? "None")`",
            "- **Git commit:** `\(manifest.gitCommit ?? "None")`",
            "- **Model:** \(manifest.modelID) @ `\(manifest.modelRevision ?? "None")`",
            "- **Phase:** \(manifest.phase ?? "unspecified")",
            "- **Case family:** \(manifest.caseFamily ?? "unspecified")",
            "- **Outcome instruments:** "
                + ((manifest.outcomeInstruments ?? []).isEmpty
                    ? "sampledText"
                    : (manifest.outcomeInstruments ?? []).joined(separator: ", ")),
            // Which outcome every results summary of this study leads with.
            // Server twin: the same line in `_write_preregistration`.
            HeadlineOutcome.settingsSummaryLine(manifest),
            "- **Sampling:** temperature \(formatNumber(manifest.temperature)), "
                + "samplesPerItem \(manifest.samplesPerItem ?? 1), "
                + "seedPolicy \(manifest.seedPolicy ?? "manifestSeeds"), "
                + manifest.reasoningProtocolSummary,
        ]
        // The model's chat-template capabilities the Sampling line was gated
        // on — what the template actually does with a system turn and the
        // declared effort — from the workspace record (or the id heuristic,
        // which says so). Server twin: `_write_preregistration`.
        lines += (capabilities ?? modelCapabilities(for: manifest)).summaryLines
        lines += [
            "",
            "## Conditions",
            "",
        ]
        let arms = preregistrationArms(manifest)
        lines += arms.lines
        if !arms.inert.isEmpty {
            lines += [
                "",
                "Declared but not run by this study design: "
                    + arms.inert.joined(separator: ", ") + ".",
            ]
        }
        // A study that measures the baseline agent alone says so where its
        // arms are listed, so the one arm is not read as a missing
        // comparison. Server twin: the same line in `_write_preregistration`.
        if isBaselineOnlyStudy(manifest) {
            lines += ["", baselineOnlySummary]
        }
        let batteryNotApplied = batteryNotAppliedSentences(manifest)
        if !batteryNotApplied.isEmpty {
            lines += ["", "## Capability battery", ""]
            lines += batteryNotApplied.map { "- " + $0 }
        }
        // A forced freeze says so in the summary it generated, in facts:
        // that force was used and which gates it skipped. Present only when
        // the freeze was forced, so every other study's summary bytes are
        // unchanged. Server twin: `freeze_policy.forced_freeze_summary_lines`.
        lines += FreezePolicy.forcedFreezeSummaryLines(manifest)
        if let rule = manifest.promotionRule {
            lines += [
                "",
                "## Promotion rule (screen → confirm)",
                "",
                "- FDR threshold: \(formatNumber(rule.fdrThreshold ?? 0.05)) "
                    + "(Benjamini–Hochberg across concepts)",
                "- Dose-monotonicity required: \(rule.doseMonotone ?? true)",
                "- Must exceed matched-norm random floor: "
                    + "\(rule.exceedsRandomFloor ?? true)",
                "- Capability gate: "
                    + ((rule.capabilityGate?.isEmpty ?? true)
                        ? "none" : rule.capabilityGate!),
            ]
        }
        if let baseline = manifest.humanBaseline {
            lines += [
                "",
                "## Human baseline",
                "",
                "- `\(baseline.path)` (SHA-256 `\(baseline.hash)`)",
                "- Residual: R = delta_model − delta_human, per endpoint.",
            ]
        }
        // A study with one arm has no paired statistics to promise. Server
        // twin: the same lines in `_write_preregistration`.
        let statistics: [String] =
            isBaselineOnlyStudy(manifest)
            ? [
                "- None: the study has one arm, the baseline, so there is no "
                    + "paired difference to estimate or test."
            ]
            : [
                "- Paired to each item's same-case baseline; percentile bootstrap "
                    + "CIs on the mean paired difference; Wilcoxon signed-rank as "
                    + "the nonparametric companion.",
                "- Multiple comparisons: BH-FDR across concepts at screen; Holm "
                    + "within the pre-registered family at confirm.",
            ]
        lines += ["", "## Statistics", ""] + statistics + [
            "",
            preregistrationGeneratedMarker
                + " Duplicate the experiment to change anything.*",
            "",
        ]
        return lines.joined(separator: "\n")
    }

    /// How the preregistration prints a number: integral values without a
    /// fractional part, everything else as Swift spells it.
    static func preregistrationNumber(_ value: Double) -> String {
        value == value.rounded() && abs(value) < 1e15
            ? String(Int(value))
            : "\(value)"
    }

    /// The α-units clause an arm line ends with: empty when the arm does not
    /// steer (λ is never scaled by the residual norm), otherwise which units
    /// its α is in. One wording for condition and agent lines alike. Server
    /// twin: `_preregistration_alpha_units` (experiment_store.py).
    static func preregistrationAlphaUnits(steers: Bool, inNormUnits: Bool) -> String {
        guard steers else { return "" }
        return inNormUnits
            ? "; α in residual-norm units"
            : "; raw α (not scaled by the residual norm)"
    }

    /// The Conditions section: one line per arm a run of this manifest
    /// EXECUTES, in run order, plus the names of declared arms the run will
    /// not execute.
    ///
    /// The section used to print `conditions` alone, so a compare-agents
    /// study, whose arms are agents attached as variant conditions beside an
    /// implicit baseline, froze with an empty Conditions section (field
    /// report 2026-10-19), and a study carrying inert injection conditions
    /// listed arms that never run. The selection here is the run's own rule
    /// (`ExperimentTasks.ordinaryRunConditions` and `runVariantComparison`;
    /// server `manifest.effective_conditions`): a variant comparison runs the
    /// baseline and its agents, otherwise the operative declared conditions
    /// run with a baseline prepended when none is declared, and SAE latent
    /// arms follow (the server executes them; this engine refuses to run them
    /// but the study still declares them). A multi-agent study runs its
    /// scenario as cast, and the stripped baseline when
    /// `multiAgentIncludeBaseline` asks for it. Server twin:
    /// `_preregistration_arms` (experiment_store.py); the lines are
    /// identical wherever the two engines spell a number the same way.
    static func preregistrationArms(
        _ manifest: ExperimentManifest
    ) -> (lines: [String], inert: [String]) {
        let format = preregistrationNumber
        let declared = manifest.conditions
            .filter { !isCanonicalBaseline($0) }.map(\.name)
        var latents: [[String: JSONValue]] = []
        if case .array(let entries)? = manifest.saeLatentConditions {
            for case .object(let entry) in entries { latents.append(entry) }
        }
        let latentNames = latents.compactMap { entry -> String? in
            if case .string(let name)? = entry["name"], !name.isEmpty { return name }
            return nil
        }
        guard manifest.studyKind == .modelOutput else {
            var lines: [String] = []
            if manifest.multiAgentIncludeBaseline {
                lines.append(
                    "- **baseline**: the scenario with every seat's injections "
                        + "and adapter removed (personas and role text kept)")
            }
            lines.append(
                "- **configured**: the scenario as cast, "
                    + "`\(manifest.multiAgentScenarioPath ?? "None")` "
                    + "(SHA-256 `\(manifest.multiAgentScenarioHash ?? "None")`)")
            return (
                lines,
                declared + manifest.variantConditions.map(\.name) + latentNames)
        }
        let operative =
            manifest.variantConditions.isEmpty && conceptMachineryOperative(manifest)
            ? manifest.conditions : []
        var lines: [String] = []
        if !operative.contains(where: { $0.name == "baseline" }) {
            lines.append("- **baseline**: none (baseline, run implicitly)")
        }
        for condition in operative {
            // What the run does with each slot (`ExperimentTasks.injections(
            // for:extractions:)`): an ablating slot covers every layer
            // whatever its layer and the band say, and a condition slot has
            // no layers or centering of its own, so its direction is removed
            // uncentered; a steering slot covers its layer ± bandWidth / 2.
            let half = max(1, condition.bandWidth) / 2
            let band = half == 0
                ? ""
                : " (band width \(condition.bandWidth): ±\(half) "
                    + "layer\(half == 1 ? "" : "s"))"
            let slots = condition.slots
                .map { slot -> String in
                    slot.effectiveMode == .ablate
                        ? "\(slot.concept) ablated λ=\(format(slot.alpha)) "
                            + "at every layer"
                        : "\(slot.concept)@L\(slot.layer) "
                            + "α=\(format(slot.alpha))\(band)"
                }
                .joined(separator: ", ")
            // The condition's α units, stated once, as an agent line states
            // its own: the same α reads as a fraction of the residual norm or
            // as a raw coefficient, and the two are different doses (review
            // 2026-10-21, F2). They scale steering slots only — λ is never
            // scaled (`ExperimentTasks.injections(for:extractions:)`) — so a
            // baseline or an ablation-only arm states none.
            let units = preregistrationAlphaUnits(
                steers: condition.slots.contains { $0.effectiveMode != .ablate },
                inNormUnits: condition.alphaInNormUnits)
            let suffix = condition.controlType.map { " [\($0)]" } ?? ""
            lines.append(
                "- **\(condition.name)**\(suffix): "
                    + (slots.isEmpty ? "none (baseline)" : slots) + units)
        }
        for variant in manifest.variantConditions {
            if let reference = variant.fromPromotion {
                lines.append(
                    "- **\(variant.name)** (agent): forward reference — the "
                        + "agent this experiment's sweep promotes for "
                        + "\(reference.concept), resolved and pinned at run time")
                continue
            }
            let artifact = variant.artifact
            // What the run does with each injection (`ExperimentTasks.
            // injections(for:)` on a `ModelVariantArtifact`): a steering
            // injection covers its layer ± bandWidth / 2, so the line says
            // how far the band reaches with the condition lines' wording; an
            // ablating injection covers the layers it names and takes no
            // band. The agent's α units apply to its steering injections
            // only (λ is never scaled), so they are stated once, and only
            // when the agent steers.
            let half = max(1, artifact.bandWidth) / 2
            let band = half == 0
                ? ""
                : " (band width \(artifact.bandWidth): ±\(half) "
                    + "layer\(half == 1 ? "" : "s"))"
            let units = preregistrationAlphaUnits(
                steers: artifact.injections.contains { $0.effectiveMode != .ablate },
                inNormUnits: artifact.alphaInNormUnits)
            var parts = artifact.injections.map { injection -> String in
                guard injection.effectiveMode == .ablate else {
                    return "\(injection.concept)@L\(injection.layer) "
                        + "α=\(format(injection.alpha))\(band)"
                }
                // Sorted, each layer once: the set the run ablates
                // (`InjectionRef.declaredAblationLayers`), whatever order
                // the list was written in.
                let covered = injection.declaredAblationLayers ?? []
                let layers = covered.isEmpty
                    ? "every layer"
                    : covered.map { "L\($0)" }.joined(separator: "+")
                let centering = (injection.centering ?? "").isEmpty
                    ? "" : " (centering \(injection.centering ?? ""))"
                return "\(injection.concept) ablated "
                    + "λ=\(format(injection.alpha)) at \(layers)\(centering)"
            }
            for adapter in artifact.adapters {
                let path = adapter.adapterDirectory.isEmpty
                    ? adapter.artifactPath : adapter.adapterDirectory
                if !path.isEmpty { parts.append("adapter `\(path)`") }
            }
            let policies = artifact.interventionPolicies?.count ?? 0
            if policies > 0 {
                parts.append(
                    "\(policies) intervention polic\(policies == 1 ? "y" : "ies")")
            }
            if let hash = artifact.systemPromptHash, !hash.isEmpty {
                parts.append("agent system prompt (SHA-256 `\(hash)`)")
            }
            lines.append(
                "- **\(variant.name)** (agent): "
                    + (parts.isEmpty ? "no interventions" : parts.joined(separator: ", "))
                    + units
                    + "; base model \(artifact.baseModelID) "
                    + "@ `\(artifact.baseRevision ?? "None")`; pinned artifact "
                    + "`\(variant.artifactPath)` (SHA-256 `\(variant.artifactHash)`)")
        }
        func latentValue(_ value: JSONValue?) -> String {
            switch value {
            case .string(let text)?: return text
            case .number(let number)?: return format(number)
            case .bool(let flag)?: return flag ? "True" : "False"
            default: return "None"
            }
        }
        for entry in latents {
            var layer = ""
            if let value = entry["layer"], value != .null {
                layer = " at L\(latentValue(value))"
            }
            lines.append(
                "- **\(latentValue(entry["name"]))** (SAE latent): "
                    + "\(latentValue(entry["release"]))/\(latentValue(entry["saeID"])) "
                    + "feature \(latentValue(entry["feature"]))\(layer), "
                    + "mode \(latentValue(entry["mode"])), "
                    + "β=\(latentValue(entry["beta"])) (latent units)")
        }
        let executed = Set(operative.map(\.name))
        return (lines, declared.filter { !executed.contains($0) })
    }

    // MARK: - Trained-adapter provenance (LoRA readiness §0 amendments 1+2)
    //
    // CROSS-ENGINE ASYMMETRY, deliberate and documented: the training sidecar
    // (`<run>/<adapter>.json`) is a SERVER artifact — evidence-grade LoRA
    // training runs as a Slurm job on the cluster (amendment 3), and this
    // engine may never hold the runs/ tree it lives in. So:
    //
    //   * the DATASET MANIFEST is verified here unconditionally. It lives in
    //     the workspace `adapters/` tree, and the Mac workspace is the source
    //     of truth, so its bytes ARE local;
    //   * the ADAPTER SIDECAR hash is verified only when the file is present
    //     locally. An absent sidecar is not drift, it is a remote artifact,
    //     and refusing on it would make every cluster-trained adapter
    //     unverifiable on the authoring machine. The server verifies it
    //     unconditionally (`manifest._verify_training_provenance`), which is
    //     where the check has teeth;
    //   * the GATE below is armed from the manifest's own
    //     `trainingProvenance.evidenceGrade` in addition to the sidecar, so a
    //     declared evidence-grade adapter is gated on either engine.

    /// The adapter training sidecar's URL for a variant: `<run>/<name>.json`
    /// beside `<run>/<name>/` (server twin: `model_variant.adapter_sidecar_path`).
    /// nil when the variant applies no adapter.
    static func adapterSidecarURL(for variant: ExperimentManifest.VariantCondition)
        -> URL?
    {
        guard
            let adapter = variant.artifact.adapters.first(where: {
                !$0.adapterDirectory.isEmpty || !$0.artifactPath.isEmpty
            })
        else { return nil }
        let reference = adapter.adapterDirectory.isEmpty
            ? adapter.artifactPath : adapter.adapterDirectory
        let directory = resolveProjectPath(reference)
            .standardizedFileURL
        return directory.deletingLastPathComponent()
            .appending(path: directory.lastPathComponent + ".json")
    }

    /// The parsed adapter training sidecar, or nil when the variant has no
    /// adapter or the file is absent/unreadable here (the ordinary case for a
    /// cluster-trained adapter).
    static func adapterTrainingSidecar(
        for variant: ExperimentManifest.VariantCondition
    ) -> [String: Any]? {
        guard let url = adapterSidecarURL(for: variant),
            let data = try? Data(contentsOf: url),
            let parsed = try? JSONSerialization.jsonObject(with: data)
                as? [String: Any]
        else { return nil }
        return parsed
    }

    /// Whether a training sidecar claims EVIDENCE-GRADE provenance: schema v2
    /// or later AND `evidenceGrade: true`. Server twin:
    /// `manifest.sidecar_is_evidence_grade`.
    static func sidecarIsEvidenceGrade(_ sidecar: [String: Any]?) -> Bool {
        guard let sidecar else { return false }
        let version = (sidecar["schemaVersion"] as? Int)
            ?? Int((sidecar["schemaVersion"] as? Double) ?? 0)
        guard version >= trainingProvenanceSchemaVersion else { return false }
        return (sidecar["evidenceGrade"] as? Bool) ?? false
    }

    /// The sidecar schema version at which a trained adapter carries
    /// evidence-grade training provenance (contract §7). Below it — or no
    /// sidecar at all — the adapter is EXPLORATORY: legal in a study, never
    /// evidence.
    static let trainingProvenanceSchemaVersion = 2

    /// Whether an adapter variant is evidence-grade, from EITHER side of the
    /// pin: the manifest's own stamp (checkable anywhere) or the sidecar's
    /// (checkable only where the artifact tree is local). Server twin:
    /// `manifest.variant_is_evidence_grade`.
    static func variantIsEvidenceGrade(
        _ variant: ExperimentManifest.VariantCondition
    ) -> Bool {
        if variant.trainingProvenance?.evidenceGrade == true { return true }
        return sidecarIsEvidenceGrade(adapterTrainingSidecar(for: variant))
    }

    /// Drift/completeness violations for a variant's `trainingProvenance`.
    /// Absent block = no violations; a PRESENT block is checked exactly like
    /// stimuli, and a half-pin (path without hash, or hash without path)
    /// certifies nothing and refuses. Server twin:
    /// `manifest._verify_training_provenance`.
    static func trainingProvenanceViolations(
        _ variant: ExperimentManifest.VariantCondition
    ) -> [String] {
        guard let block = variant.trainingProvenance else { return [] }
        var violations: [String] = []
        let label = "variant '\(variant.name)' trainingProvenance"
        let path = (block.datasetManifestPath ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let hash = (block.datasetManifestHash ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if !path.isEmpty, hash.isEmpty {
            violations.append(
                "\(label) names dataset manifest '\(path)' with no "
                    + "datasetManifestHash — a half-pin certifies nothing")
        } else if path.isEmpty, !hash.isEmpty {
            violations.append(
                "\(label) pins a datasetManifestHash with no "
                    + "datasetManifestPath — a half-pin certifies nothing")
        } else if !path.isEmpty {
            let url = resolveProjectPath(path)
            if let data = try? Data(contentsOf: url) {
                let live = sha256Hex(data)
                if live != hash {
                    violations.append(
                        "\(label) dataset manifest changed since pinning "
                            + "(have \(live.prefix(12))…, pinned \(hash.prefix(12))…)")
                }
            } else {
                violations.append(
                    "\(label) dataset manifest: file missing at \(path)")
            }
        }
        let sidecarHash = (block.adapterSidecarHash ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if !sidecarHash.isEmpty {
            guard let url = adapterSidecarURL(for: variant) else {
                violations.append(
                    "\(label) pins an adapterSidecarHash but the variant "
                        + "declares no adapter directory")
                return violations
            }
            // Present-but-different is drift; ABSENT is a remote artifact
            // (see the asymmetry note above), never a violation here.
            if let data = try? Data(contentsOf: url) {
                let live = sha256Hex(data)
                if live != sidecarHash {
                    violations.append(
                        "\(label) adapter sidecar changed since pinning "
                            + "(have \(live.prefix(12))…, pinned "
                            + "\(sidecarHash.prefix(12))…)")
                }
            }
        }
        return violations
    }

    /// Stamp each adapter variant's `trainingProvenance` from the adapter's
    /// own v2 training sidecar, pin-when-absent PER KEY (the `markersHash`
    /// pattern one level down): a value already in the manifest is never
    /// overwritten — that would be a silent re-pin, and it would destroy the
    /// ex ante `matchedControl` declaration, which is researcher data the
    /// trainer knows nothing about.
    ///
    /// On this engine it is usually a no-op (the sidecar is a server
    /// artifact); it exists so a locally-held adapter freezes with the same
    /// pins the server would stamp. Server twin:
    /// `experiment_store._pin_training_provenance`.
    static func pinTrainingProvenance(into manifest: inout ExperimentManifest) {
        for index in manifest.variantConditions.indices {
            let variant = manifest.variantConditions[index]
            guard variant.fromPromotion == nil else { continue }
            guard let url = adapterSidecarURL(for: variant),
                let sidecar = adapterTrainingSidecar(for: variant),
                let data = try? Data(contentsOf: url)
            else { continue }
            let version = (sidecar["schemaVersion"] as? Int)
                ?? Int((sidecar["schemaVersion"] as? Double) ?? 0)
            guard version >= trainingProvenanceSchemaVersion else { continue }
            let dataset = sidecar["dataset"] as? [String: Any] ?? [:]
            var block = variant.trainingProvenance
                ?? ExperimentManifest.VariantCondition.TrainingProvenance()
            if block.datasetBundleID == nil {
                block.datasetBundleID = dataset["bundleID"] as? String
            }
            // Path and hash are ONE pin: stamping a path the sidecar could
            // not hash would mint a half-pin that refuses at verify.
            let datasetPath = (dataset["manifestPath"] as? String ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let datasetHash = (dataset["manifestHash"] as? String ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !datasetPath.isEmpty, !datasetHash.isEmpty {
                if block.datasetManifestPath == nil {
                    block.datasetManifestPath = datasetPath
                }
                if block.datasetManifestHash == nil {
                    block.datasetManifestHash = datasetHash
                }
            }
            if block.adapterSidecarHash == nil {
                block.adapterSidecarHash = sha256Hex(data)
            }
            if block.evidenceGrade == nil {
                block.evidenceGrade = (sidecar["evidenceGrade"] as? Bool) ?? false
            }
            manifest.variantConditions[index].trainingProvenance = block
        }
    }

    /// Non-blocking advisories about ADAPTER variant conditions. Server twin:
    /// `experiment_store._adapter_variant_advisories`.
    ///
    /// * an EXPLORATORY adapter — pre-v2 sidecar, no sidecar, or a v2 sidecar
    ///   that does not claim evidence grade. Legal (pilots, robustness arms),
    ///   but it cannot carry a citable intervention;
    /// * an evidence-grade adapter with NO `matchedControl` declared.
    ///   Amendment 2: every evidence-grade stance adapter trains alongside an
    ///   S0-analog control on an identical schedule, and WHICH neutralization
    ///   a study uses is manifest data declared before training. An adapter
    ///   arm with no declared control is an intervention with no
    ///   counterfactual.
    static func adapterVariantAdvisories(
        _ manifest: ExperimentManifest
    ) -> [String] {
        var advisories: [String] = []
        for variant in manifest.variantConditions
        where variant.fromPromotion == nil && !variant.artifact.adapters.isEmpty {
            guard variantIsEvidenceGrade(variant) else {
                advisories.append(
                    "variant '\(variant.name)' uses an EXPLORATORY adapter (no "
                        + "evidence-grade training provenance: the adapter's "
                        + "sidecar is pre-v2 or does not claim evidence grade) — "
                        + "fine for pilots and robustness arms; its training "
                        + "data and splits are not pinned, which the "
                        + "evidence-grade training path does")
                continue
            }
            if variant.trainingProvenance?.matchedControl == nil {
                advisories.append(
                    "variant '\(variant.name)' pins an evidence-grade adapter "
                        + "with NO matchedControl declared — an adapter "
                        + "intervention without its matched "
                        + "(neutralized/shuffled-label) control arm has no "
                        + "counterfactual; declare "
                        + "trainingProvenance.matchedControl before training")
            }
        }
        return advisories
    }

    /// Modality arms need a validity story (WORK-PLAN Phase E): a variant
    /// condition's interventions must be fully pinned — adapter content
    /// hashes, system-prompt hash, vector artifact ids — or the condition is
    /// unverifiable the moment it freezes. `freeze --force` skips this
    /// loudly, like the other evidence gates; the always-run verify() of the
    /// artifact-file hash is never skippable.
    private static func checkVariantValidity(_ manifest: ExperimentManifest) throws {
        let evidenceGrade = Set(manifest.variantConditions.indices.filter { index in
            let variant = manifest.variantConditions[index]
            return variant.fromPromotion == nil && !variant.artifact.adapters.isEmpty
                && variantIsEvidenceGrade(variant)
        })
        try FreezePolicy.checkVariantValidity(manifest, evidenceGradeVariants: evidenceGrade)
    }

    /// Capability-battery-as-evidence gate (server `experiment_store` twin):
    /// a variant study freezes only when its scope-matched validate evidence
    /// carries battery results for baseline AND every variant condition,
    /// all scored against the expected battery hash (the manifest's pin, or
    /// the live default battery). `freeze --force` skips this loudly, never
    /// silently.
    private static func checkVariantBatteryEvidence(
        _ manifest: ExperimentManifest,
        runSubstrate: String = ExperimentStore.evidenceSubstrate
    ) throws {
        guard !manifest.variantConditions.isEmpty else { return }
        let directory = validationEvidence(for: manifest, runSubstrate: runSubstrate)
        let facts = FreezePolicy.BatteryFacts(
            hasMatchingEvidence: directory != nil,
            results: directory.flatMap { validationEvidenceBatteryResults(at: $0) } ?? [],
            expectedHash: manifest.capabilityBatteryHash
                ?? effectiveCapabilityBattery(for: manifest)?.hash)
        try FreezePolicy.checkVariantBatteryEvidence(manifest, facts: facts)
    }

    /// Judge-rubric gate: a judge-evaluated study (paired-judge evaluation
    /// or an explicit judge panel) freezes only with a pinned rubric FILE
    /// (inline text is draft-only) and at least one judge; a single judge
    /// freezes with the `judgePanelTooSmall` advisory, since the report then
    /// carries no agreement statistics. `freeze --force` skips loudly, never silently;
    /// the rubric-hash drift check in verify() is never skippable.
    private static func checkJudgeEvaluationValidity(_ manifest: ExperimentManifest) throws {
        try ManifestDeclarationPolicy.checkJudgeEvaluationValidity(manifest)
    }

    /// The `judgeValidity` refusal for a judged study with no judge at all —
    /// the state the panel-size rule actually protects against. Cross-engine
    /// twin: `experiment_store._no_judge_declared_reason`.
    static func noJudgeDeclaredReason(experimentName name: String) -> String {
        ManifestDeclarationPolicy.noJudgeDeclaredReason(experimentName: name)
    }

    /// The single-coder advisory: LOUD, never blocking.
    ///
    /// A one-judge panel used to be refused at freeze (`judgeValidity`
    /// required ≥ 2 so the report could carry agreement statistics). The
    /// maintainer's ruling is that a researcher may declare any number of
    /// judges including exactly one — a single-coder design is a real
    /// methodology — so the consequence is stated instead of forbidden: no
    /// inter-rater agreement will exist for this study's codings, and the
    /// coding report records `fieldAgreement` as ABSENT with that reason
    /// rather than as an empty list that reads like "we measured agreement
    /// and found none".
    ///
    /// Nil for a panel of two or more, and for a study that is not judged at
    /// all. Cross-engine twin: `experiment_store.single_judge_panel_advisory`
    /// — the sentence is the contract.
    public static func singleJudgePanelAdvisory(
        _ manifest: ExperimentManifest
    ) -> String? {
        ManifestDeclarationPolicy.singleJudgePanelAdvisory(manifest)
    }

    /// The sentence itself, so declaration-time surfaces (which have a panel
    /// but not yet a manifest to hand) say exactly what freeze says.
    public static let singleJudgePanelAdvisoryText = ManifestDeclarationPolicy.singleJudgePanelAdvisoryText

    /// Why a coding report carries no `fieldAgreement` block. Written into
    /// the report as `fieldAgreementAbsentReason`; twin literal on both
    /// engines (`response_coding.SINGLE_CODER_AGREEMENT_ABSENT_REASON`).
    public static let singleCoderAgreementAbsentReason =
        "single-coder design: 1 judge coded this run, so no inter-rater "
        + "agreement statistics exist"

    /// Local judges whose declared model differs from the study model,
    /// rendered `'name' (model 'id')` — the server's
    /// `_foreign_local_judges` twin.
    private static func foreignLocalJudges(_ manifest: ExperimentManifest) -> [String] {
        ManifestDeclarationPolicy.foreignLocalJudges(manifest)
    }

    /// Finding 1 gate, fan-out era (2026-07-23; live incident 2026-07-22:
    /// judge-1=gemma-4b + judge-2=gemma-12b froze fine, then the frozen
    /// pipeline died at runtime because the chain holds ONE model). A
    /// judged SWEEP inside the chain still cannot use a local judge whose
    /// model differs from the study model — sweep judging is interleaved
    /// with the selection, not a separable post-stage, so no fan-out
    /// exists for it. The EVALUATE stage no longer refuses: it routes to
    /// the server's post-generation judge fan-out
    /// (`localJudgeFanoutNote`). Wording matches the server's
    /// `local_judge_pipeline_problem`.
    static func localJudgePipelineProblem(_ manifest: ExperimentManifest) -> String? {
        ManifestDeclarationPolicy.localJudgePipelineProblem(manifest)
    }

    /// Routing information (never a gate, 2026-07-23): a declared pipeline
    /// whose EVALUATE stage pins local judges resolving to models other
    /// than the study model judges them as the server's post-generation
    /// judge fan-out — one worker job per distinct judge model, merged
    /// when every judge × response-pair cell appears exactly once.
    /// Wording matches the server's `local_judge_fanout_note`.
    /// Foreign local judges whose model bytes are not pinned.
    ///
    /// A local judge resolving to the STUDY model inherits the study's
    /// pinned revision, so "the same judge" across two sessions is a fact.
    /// One naming a DIFFERENT model has no such pin to inherit, and freeze
    /// deliberately leaves its revision blank. That was tolerable while a
    /// judgment artifact merely RECORDED what loaded — but targeted retry
    /// compares recorded identities to decide whether an earlier session's
    /// verdicts may be REUSED, and two sessions can each load a different
    /// default while both records say nil, where nil == nil passes.
    ///
    /// Python twin: `experiment_store.unpinned_foreign_local_judge_problem`.
    /// Identical wording on both engines.
    /// Canonical dtype names a judge may pin. The Python twin is
    /// `experiment_store.JUDGE_DTYPE_VOCABULARY`; the server's loader
    /// (`model_loader.DTYPE_VOCABULARY`) is the same set, and a test on that
    /// engine asserts the two agree.
    public static let judgeDtypeVocabulary = ManifestDeclarationPolicy.judgeDtypeVocabulary

    private static let judgeDtypeAliases = ManifestDeclarationPolicy.judgeDtypeAliases

    /// Canonical spelling of a judge dtype alias, or nil if unrecognized.
    public static func normalizeJudgeDtype(_ value: String?) -> String? {
        ManifestDeclarationPolicy.normalizeJudgeDtype(value)
    }

    /// The pins to prefill for a local judge row, so a researcher is not
    /// asked to type a 40-character commit hash by hand (external review
    /// round 4, finding 5).
    ///
    /// Returns nil for anything that needs no pins — a blank model, or the
    /// study model, which inherits the study's own pin. Only ever fills a
    /// BLANK field: a pin already set is returned unchanged, so re-picking a
    /// model never silently rewrites a deliberate choice.
    ///
    /// `bfloat16` is the dtype every CUDA judge normally runs in and the
    /// server's own CUDA default. Prefilling it into a visible, editable
    /// field is not the silent defaulting that finding 2 was about — that
    /// was recording a dtype the LOAD never honored.
    public static func judgePinPrefill(
        model: String?,
        previousModel: String? = nil,
        studyModel: String,
        revision: String?,
        dtype: String?,
        resolveRevision: (String) -> String?
    ) -> (revision: String?, dtype: String?)? {
        let declared = (model ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !declared.isEmpty, declared != studyModel else { return nil }
        let previous = (previousModel ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        // A revision pins nothing on its own — only a (model, revision) PAIR
        // identifies bytes. So when the MODEL changes, the old revision stops
        // being a pin and becomes a wrong one: it would freeze happily and
        // then fail on the compute node, because the new model has no such
        // commit (external review round 5, finding 2).
        //
        // Conditioned on a genuine model→model transition, NOT merely on the
        // value having changed: the same notification fires when a different
        // study is loaded into the editor, and clearing there would wipe a
        // pin the manifest legitimately carries. An empty `previous` means
        // "no prior model to have moved away from" — leave the pins alone.
        let modelChanged = !previous.isEmpty && previous != declared
        let currentRevision = modelChanged ? "" : (revision ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let currentDtype = (dtype ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        // dtype survives a model change: it describes how to LOAD, not which
        // bytes, so it stays meaningful for a different model.
        return (currentRevision.isEmpty ? resolveRevision(declared) : revision,
                currentDtype.isEmpty ? "bfloat16" : dtype)
    }

    /// Whether a revision names FIXED bytes rather than a moving ref.
    ///
    /// Hexadecimal — the shape of a git commit hash, full or abbreviated.
    /// Branch names (`main`, `master`), `HEAD`, `refs/...` paths, and
    /// conventional tags (`v1.0`, `latest`) all fail it, which is the
    /// point: a branch is re-pointed by definition and a tag can be moved,
    /// so neither identifies the bytes a run used.
    ///
    /// Honest residual: a tag whose name happens to be hexadecimal would
    /// pass. No format check can distinguish that from a short hash — only
    /// asking the hub could — and it is not a shape anyone tags in practice.
    static func isCommitLike(_ revision: String) -> Bool {
        ManifestDeclarationPolicy.isCommitLike(revision)
    }

    /// Revision pins that name a moving ref instead of a commit.
    ///
    /// Applies to the STUDY revision and to every local judge's. `"main"`
    /// passed the old gate — it only required non-emptiness — and the
    /// loader then recorded the symbolic name it was handed rather than the
    /// commit it resolved to, so two runs a week apart could record the same
    /// "pin" and have run different weights (external review round 5,
    /// finding 4).
    ///
    /// Python twin: `experiment_store.symbolic_revision_problem`.
    static func symbolicRevisionProblem(
        _ manifest: ExperimentManifest
    ) -> String? {
        ManifestDeclarationPolicy.symbolicRevisionProblem(manifest)
    }

    /// A study-model local judge declaring pins that differ from the study's.
    ///
    /// Scoped to studies declaring a **judgeScore sweep** (external review
    /// round 5, finding 1). There, such a judge has no independent identity:
    /// the sweep judges with the already-HELD study model rather than
    /// loading anything, so a divergent `revision`/`dtype` is silently
    /// ignored while remaining in the criterion provenance.
    ///
    /// Deliberately NOT a blanket rule. `evaluate` genuinely LOADS a
    /// declared judge revision, so judging with a different checkpoint of
    /// the study repo is a legitimate design there — freeze has always
    /// preserved a declared revision for exactly that reason. The defect is
    /// the SWEEP path silently ignoring what evaluate honors: one manifest,
    /// two identities, depending on the verb.
    ///
    /// Forbidding divergence is preferred over verify-and-stamp: it is
    /// checkable while authoring, rather than producing an artifact merely
    /// honest about having judged with something else. Pins that AGREE with
    /// the study stay legal — redundant, not wrong.
    ///
    /// Python twin: `experiment_store.study_model_judge_pin_conflict`.
    static func studyModelJudgePinConflict(
        _ manifest: ExperimentManifest
    ) -> String? {
        ManifestDeclarationPolicy.studyModelJudgePinConflict(manifest)
    }

    /// A study-level `dtype` outside the closed vocabulary.
    ///
    /// The Mac is the AUTHORING surface and the cluster is the measurement
    /// one, so this is validated here even though only the server consumes
    /// the key — a manifest must not reach the cluster carrying a dtype that
    /// refuses at load after a queue wait. Python twin:
    /// `experiment_store.unloadable_study_dtype_problem`.
    static func unloadableStudyDtypeProblem(
        _ manifest: ExperimentManifest
    ) -> String? {
        ManifestDeclarationPolicy.unloadableStudyDtypeProblem(manifest)
    }

    static func unpinnedForeignLocalJudgeProblem(
        _ manifest: ExperimentManifest
    ) -> String? {
        ManifestDeclarationPolicy.unpinnedForeignLocalJudgeProblem(manifest)
    }

    /// Plain-language note about WHERE this panel's judging would run on
    /// this host, or nil when there is nothing notable to say.
    ///
    /// Silent on the two unsurprising cases — a purely local panel, and a
    /// fully credentialed external panel — because an advisory that fires
    /// on every study is one nobody reads. It speaks up when judging would
    /// DEFER or REFUSE, which a researcher would otherwise discover only
    /// from the artifacts after a run.
    ///
    /// The confusing case it exists for: the judge key holds ONE kind, so a
    /// panel of one claude and one openrouter judge with an openrouter key
    /// credentials half the panel and defers the whole thing — despite a key
    /// having been deliberately placed. Evaluated against the CURRENT host,
    /// so the same manifest honestly says different things on a Mac and on a
    /// cluster node. Python twin: `experiment_store.judging_custody_advisory`.
    /// Non-blocking cleanliness advisory (field bug 2026-08-07): names the
    /// judges whose manifest entries carry fields their kind does not own —
    /// stale leftovers from a kind switch saved before the kind-owned write
    /// filter existed (a local judge keeping `provider` from its OpenRouter
    /// past). Such fields are claims about pins that do not exist for that
    /// kind; they invite verify confusion but invalidate nothing, so this
    /// follows the freeze-advisory precedent — advise, never refuse. A
    /// re-save in the Studies panel (or on a duplicate, for frozen studies)
    /// drops them.
    static func kindForeignJudgeFieldsAdvisory(
        _ manifest: ExperimentManifest
    ) -> String? {
        func present(_ value: String?) -> Bool {
            !(value ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        let offenders: [String] = (manifest.judges ?? []).compactMap { judge in
            let kept = judge.keepingKindOwnedFields()
            var foreign: [String] = []
            if kept.provider == nil, present(judge.provider) {
                foreign.append("provider")
            }
            if kept.revision == nil, present(judge.revision) {
                foreign.append("revision")
            }
            if kept.dtype == nil, present(judge.dtype) {
                foreign.append("dtype")
            }
            guard !foreign.isEmpty else { return nil }
            return "'\(judge.name)' (\(judge.kind): "
                + foreign.joined(separator: ", ") + ")"
        }
        guard !offenders.isEmpty else { return nil }
        return "judge(s) " + offenders.joined(separator: ", ")
            + " carry fields their kind does not own — stale from a kind "
            + "switch saved before the kind-owned write filter; they name "
            + "pins that do not exist for that kind. Re-save Evaluation "
            + "Settings (or duplicate, for a frozen study) to drop them"
    }

    static func judgingCustodyAdvisory(
        _ manifest: ExperimentManifest,
        keyForKind: (String) -> String? = { JudgeKeyStore.resolveKey(kind: $0) }
    ) -> String? {
        let judges = (manifest.judges ?? []).filter { !$0.name.isEmpty }
        guard !judges.isEmpty else { return nil }
        let external = judges.filter { $0.kind == "claude" || $0.kind == "openrouter" }
        guard !external.isEmpty else { return nil }
        let local = judges.filter { $0.kind == "local" }

        // Credential kinds this host cannot serve. Mirrors the server's
        // `_missing_external_credentials`: a judge KIND maps to a key kind
        // ("claude" needs anthropic), and the two can differ.
        let uncredentialed = external.filter {
            keyForKind($0.kind == "claude" ? "anthropic" : "openrouter") == nil
        }
        guard !uncredentialed.isEmpty else { return nil }
        let named = uncredentialed
            .map { "'\($0.name)' (\($0.kind))" }
            .joined(separator: ", ")
        let kinds = Set(uncredentialed.map(\.kind)).sorted().joined(separator: "/")
        if !local.isEmpty {
            return "judging would REFUSE on this host: the panel mixes local "
                + "judges with uncredentialed \(kinds) judges (\(named)) — a "
                + "split panel cannot defer coherently. Pin an all-local or "
                + "all-external panel, or place a judge key here."
        }
        return "judging would DEFER on this host: no \(kinds) credential for "
            + "\(named) — the whole panel defers, including any judge that IS "
            + "credentialed here. That is a legitimate design (keyless is the "
            + "default posture) — but if you expected inline judging, note "
            + "the key holds ONE kind, so a mixed panel needs a matching "
            + "credential for every external judge."
    }

    static func localJudgeFanoutNote(_ manifest: ExperimentManifest) -> String? {
        ManifestDeclarationPolicy.localJudgeFanoutNote(manifest)
    }

    /// A judge's RESOLVED identity — what will actually run, not what the
    /// manifest happens to spell. Cross-engine rules: a LOCAL judge with a
    /// blank model resolves to the STUDY model; a claude judge with a blank
    /// model resolves to the default Claude judge model; openrouter judges
    /// have no defaults (their own verify rules apply).
    typealias ResolvedJudgeIdentity = ManifestDeclarationPolicy.ResolvedJudgeIdentity

    static func resolvedJudgeIdentity(
        _ judge: ExperimentManifest.JudgeRef, studyModelID: String
    ) -> ResolvedJudgeIdentity {
        ManifestDeclarationPolicy.resolvedJudgeIdentity(judge, studyModelID: studyModelID)
    }

    /// External review 2026-07-22 (finding 4): two blank-model local judges
    /// both resolve to the study model at temperature 0 — identical
    /// deterministic judges whose perfect agreement is guaranteed by
    /// construction, satisfying a count-only panel gate while providing
    /// zero independence. Returns the plain-language problem (identical
    /// wording on both engines) when a panel of >= 2 named judges collapses
    /// to fewer than 2 DISTINCT resolved identities, else nil. Shared by
    /// the freeze gate (judgeValidity), the freeze advisories, and the
    /// data-check judge-panel row.
    static func judgePanelIndistinctProblem(_ manifest: ExperimentManifest) -> String? {
        ManifestDeclarationPolicy.judgePanelIndistinctProblem(manifest)
    }

    /// Full pinned snapshot (freeze, after `pinExternalInputs`): byte-copies
    /// EVERY pinned input into `experiments/<name>/pinned/` — concept
    /// stimulus directories, grand-mean story files (targets and every
    /// corpus member), task prompts, judge rubric, capability battery,
    /// human baseline/validation tables, and the multi-agent scenario.
    /// Manifest paths for prompts-resident inputs are NOT rewritten: the
    /// pinned hashes prove identity, and the snapshot is the no-git
    /// reproducibility floor (a frozen study survives later stimulus edits
    /// even in an unversioned workspace). Inputs already under pinned/
    /// (runs-resident inputs `pinExternalInputs` just repointed) are
    /// skipped. Pure file copies — runs under the test root override, where
    /// the git auto-commit is skipped.
    static func snapshotPinnedInputs(for manifest: ExperimentManifest) throws {
        let fm = FileManager.default
        let pinnedDirectory = directory.appending(components: manifest.name, "pinned")
        let pinnedPrefix = pinnedDirectory.standardizedFileURL.path + "/"

        // destination (relative to pinned/) → source; first plan wins so a
        // grand-mean target that is also a corpus member copies once.
        var planned: [(relative: String, source: URL)] = []
        var seen = Set<String>()
        func plan(source: URL, destination relative: String) {
            guard fm.fileExists(atPath: source.path) else { return }
            guard !source.standardizedFileURL.path.hasPrefix(pinnedPrefix) else { return }
            guard seen.insert(relative).inserted else { return }
            planned.append((relative, source))
        }

        // Same source resolution as verify(): paired concepts read their
        // prompts/concepts/<name> directory, grand-mean concepts and corpus
        // members read prompts/emotions/<name>/stories.jsonl. Snapshot the
        // OPERATIVE surface only (2026-07-19): configuration carried from
        // another study type is neither verified nor snapshotted.
        let machinery = conceptMachineryOperative(manifest)
        let modelOutputOperative = manifest.studyKind == .modelOutput
        for ref in manifest.concepts
        where machinery && ref.options.method.isPaired {
            plan(
                source: VectorCatalog.conceptsDirectory.appending(component: ref.name),
                destination: "concepts/\(ref.name)")
        }
        // Story-corpus concepts + grand-mean members + DESIGNATED REFERENCES
        // (external review 2026-07-31, finding 4: the reference corpus was
        // bundled but not snapshotted — the no-git floor was incomplete).
        // TODO(review finding 4): derive this whole snapshot from
        // pinnedInputEntries so the two enumerations cannot drift again.
        let storyConcepts = machinery
            ? manifest.concepts.filter { $0.options.method.usesStoryCorpus }.map(\.name)
                + (manifest.grandMeanCorpus?.concepts ?? [])
                + manifest.concepts.compactMap { $0.designatedReference?.name }
            : []
        for name in storyConcepts {
            plan(
                source: storiesURL(for: name),
                destination: "emotions/\(name)/stories.jsonl")
        }
        // Measurement-side inputs of grand-mean concepts (a paired concept's
        // markers/validation ride along with its whole directory above).
        for ref in manifest.concepts
        where machinery && ref.options.method.usesStoryCorpus {
            // The SOURCE is the file the dual-root lookup found (canonical
            // home first, the other recipe's home as fallback) so a misfiled
            // set still travels into the no-git floor; the DESTINATION stays
            // the canonical layout, because that is where the snapshot's
            // reader will look for it.
            plan(
                source: resolveConceptValidation(name: ref.name, isPaired: false)?.url
                    ?? conceptValidationURL(name: ref.name, isPaired: false),
                destination: "emotions/\(ref.name)/validation.jsonl")
            plan(
                source: VectorCatalog.conceptsDirectory
                    .appending(components: ref.name, "markers.json"),
                destination: "concepts/\(ref.name)/markers.json")
        }
        // A pinned vector and the data behind it. The vector's two files take
        // the names the server's snapshot gives them; the data keeps this
        // snapshot's own layout. The vector usually lives under gitignored
        // `runs/`, so this copy is what keeps the frozen study's bytes beside
        // it. The manifest keeps naming the file it pinned.
        for ref in manifest.concepts
        where machinery && ref.options.method == .pinnedArtifact {
            if let path = ref.vectorArtifact?.path, !path.isEmpty {
                let base = path.hasPrefix("/")
                    ? URL(filePath: path) : workspaceRoot.appending(path: path)
                for suffix in ["safetensors", "json"] {
                    plan(
                        source: base.appendingPathExtension(suffix),
                        destination: "vector-\(canonicalSlug(ref.name)).\(suffix)")
                }
            }
            plan(
                source: VectorCatalog.conceptsDirectory
                    .appending(components: ref.name, "markers.json"),
                destination: "concepts/\(ref.name)/markers.json")
            let method = ref.effectiveMethod ?? .meanDifference
            guard method.hasSourceConcept else { continue }
            let source = ref.dataConcept
            guard method.usesStoryCorpus else {
                plan(
                    source: VectorCatalog.conceptsDirectory.appending(component: source),
                    destination: "concepts/\(source)")
                continue
            }
            plan(
                source: storiesURL(for: source),
                destination: "emotions/\(source)/stories.jsonl")
            plan(
                source: resolveConceptValidation(name: source, isPaired: false)?.url
                    ?? conceptValidationURL(name: source, isPaired: false),
                destination: "emotions/\(source)/validation.jsonl")
        }
        func planFile(_ path: String?, role: String) {
            guard let path, !path.isEmpty else { return }
            let source = resolveProjectPath(path)
            plan(source: source, destination: "\(role)-\(source.lastPathComponent)")
        }
        // The neutral corpus DENOMINATES norm-unit α, so a frozen study whose
        // α is in norm units cannot be re-derived without it — and it was the
        // one pinned input `pinnedInputEntries` git-gates and packs that this
        // snapshot omitted (gate-5 dry run #2, P2). The no-git floor was
        // incomplete for the α denominator: an unversioned workspace could
        // edit `prompts/neutral/corpus.jsonl` after freeze and leave the
        // frozen manifest naming a hash whose bytes exist nowhere. The
        // destination mirrors the source layout so the snapshot reads as the
        // workspace it came from.
        //
        // THE PREDICATE IS THE PIN, NOT THE MACHINERY (2026-08-18, WP0
        // residual (c)). The first cut mirrored the pin surface's
        // `machinery && modelOutput` guard, which excluded exactly the
        // studies that keep the field without operating the concept
        // machinery — a compare-agents study whose promoted agents' α is in
        // norm units, and a panel carrying the pin forward. Their manifests
        // still NAME a corpus hash, so the bytes behind that name still have
        // to survive beside the frozen manifest; whether this engine
        // re-derives vectors from them is a different question. Snapshotting
        // is additive and freeze-time-only: no gate, no verify() rule, and no
        // already-frozen study changes. Server twin:
        // `_snapshot_pinned_inputs`.
        if manifest.neutralCorpusHash != nil {
            plan(
                source: resolveProjectPath("prompts/neutral/corpus.jsonl"),
                destination: "neutral/corpus.jsonl")
        }
        for ref in ProbeMeasurements.references(manifest.probeMeasurements) {
            planFile(ref.path, role: "measurement-probe-\(ref.sha256)")
        }
        if modelOutputOperative {
            planFile(manifest.taskPromptsFile, role: "task-prompts")
            planFile(manifest.capabilityBatteryFile, role: "capability-battery")
        } else {
            planFile(manifest.multiAgentScenarioPath, role: "scenario")
        }
        // A trained adapter's DATASET MANIFEST is a pinned input (LoRA
        // readiness §0 amendment 1): verify() re-hashes it, so it belongs in
        // the no-git reproducibility floor beside the frozen manifest.
        if modelOutputOperative {
            for variant in manifest.variantConditions where variant.fromPromotion == nil {
                planFile(
                    variant.trainingProvenance?.datasetManifestPath,
                    role: "training-dataset")
            }
        }
        planFile(manifest.judgeRubricFile, role: "judge-rubric")
        planFile(manifest.reasoningStyleTaxonomyPath, role: "reasoning-style")
        planFile(saeCandidatesPath(manifest), role: "sae-candidates")
        planFile(manifest.humanBaseline?.path, role: "human-baseline")
        planFile(manifest.humanValidation?.path, role: "human-validation")

        for (relative, source) in planned {
            let destination = pinnedDirectory.appending(path: relative)
            try fm.createDirectory(
                at: destination.deletingLastPathComponent(),
                withIntermediateDirectories: true)
            if fm.fileExists(atPath: destination.path) {
                try fm.removeItem(at: destination)
            }
            try fm.copyItem(at: source, to: destination)
        }
    }

    /// Copies pinned inputs that live under gitignored `runs/` into the
    /// experiment's own directory (`experiments/<name>/pinned/`),
    /// byte-identical, and repoints the manifest. A frozen, git-committed
    /// The ONE filename slug rule, shared across engines: lowercase, every run
    /// of non-alphanumerics becomes a single `-`, leading/trailing `-`
    /// trimmed, empty falls back to "unnamed".
    ///
    /// Byte-identical to the Python `experiment_store._slugify`, and pinned by
    /// a cross-engine test over a shared fixture list. This matters wherever
    /// both engines name files in the SAME directory — panel scripts under
    /// `prompts/panels/` especially, where a disagreement produces two files
    /// for one panel on Linux and a silent overwrite on a case-insensitive
    /// Mac. Do not reach for `FineTuneStore.slugify` here: it passes `_`
    /// through and falls back to "adapter", so it is a different rule.
    public static func canonicalSlug(_ value: String) -> String {
        let slug = value.lowercased()
            .replacingOccurrences(
                of: "[^a-z0-9]+", with: "-", options: .regularExpression)
            .trimmingCharacters(in: CharacterSet(charactersIn: "-"))
        return slug.isEmpty ? "unnamed" : slug
    }

    /// manifest must never depend on a file the repository does not version.
    private static func pinExternalInputs(
        into manifest: inout ExperimentManifest
    ) throws {
        let base = (rootOverride ?? VectorCatalog.projectRoot).standardizedFileURL
        let runsPrefix = base.appending(component: "runs").path + "/"

        func underRuns(_ path: String) -> Bool {
            let absolute =
                path.hasPrefix("/")
                ? URL(filePath: path).standardizedFileURL.path
                : base.appending(path: path).standardizedFileURL.path
            return absolute.hasPrefix(runsPrefix)
        }

        func copyIn(_ path: String, destinationName: String, name: String) throws -> String {
            let source = path.hasPrefix("/") ? URL(filePath: path) : base.appending(path: path)
            let pinnedDirectory = directory.appending(components: name, "pinned")
            try FileManager.default.createDirectory(
                at: pinnedDirectory, withIntermediateDirectories: true)
            let destination = pinnedDirectory.appending(component: destinationName)
            if FileManager.default.fileExists(atPath: destination.path) {
                try FileManager.default.removeItem(at: destination)
            }
            try FileManager.default.copyItem(at: source, to: destination)
            return "experiments/\(name)/pinned/\(destinationName)"
        }

        if case .object(var config) = manifest.probeMeasurements, case .array(var probes) = config["probes"] {
            for index in probes.indices {
                guard case .object(var item) = probes[index], case .object(var ref) = item["probe"],
                      case .string(let path) = ref["path"], case .string(let sha) = ref["sha256"], underRuns(path) else { continue }
                ref["path"] = .string(try copyIn(path, destinationName: "probe-" + sha + ".probe.json", name: manifest.name))
                item["probe"] = .object(ref); probes[index] = .object(item)
            }
            config["probes"] = .array(probes); manifest.probeMeasurements = .object(config)
        }
        let slugify = canonicalSlug

        // The scenario is the PANEL's input, not a kind-neutral one — the
        // mirror of the carried-agent case below, and the round-14 comment
        // calling it kind-neutral was wrong. A model-output study carrying a
        // scenario across a kind switch executes none of it: relocating a
        // stale one fails the copy, and relocating a present one rewrites and
        // commits inactive configuration (external review round 15).
        if manifest.studyKind == .multiAgent,
            let scenarioPath = manifest.multiAgentScenarioPath,
            underRuns(scenarioPath)
        {
            manifest.multiAgentScenarioPath = try copyIn(
                scenarioPath, destinationName: "scenario.json", name: manifest.name)
        }
        // Agent artifacts are relocated only for the study kind that RUNS
        // them. A panel carrying one across a kind switch would otherwise have
        // its carried configuration silently rewritten and an irrelevant
        // artifact committed — or, when the stale file is simply gone, fail
        // the copy — immediately after freeze emitted the advisory promising
        // that carried state is "not verified, snapshotted, or bundled for
        // this study kind" (external review round 14).
        guard modelOutputSurfacesOperative(manifest) else { return }
        for index in manifest.variantConditions.indices {
            let variant = manifest.variantConditions[index]
            guard !variant.artifactPath.isEmpty, underRuns(variant.artifactPath) else {
                continue
            }
            manifest.variantConditions[index].artifactPath = try copyIn(
                variant.artifactPath,
                destinationName: "variant-\(slugify(variant.name)).json",
                name: manifest.name)
        }
    }

    /// New draft from any experiment — the only way to iterate on a frozen
    /// one.
    @discardableResult
    public static func duplicate(name: String, as newName: String) throws -> ExperimentManifest {
        let source = try load(name: name)
        var copy = source
        copy.name = newName
        copy.createdAt = ISO8601DateFormatter().string(from: Date())
        copy.status = .draft
        copy.frozenAt = nil
        copy.freezeHash = nil
        copy.frozenBy = nil
        copy.gitCommit = nil
        copy.appVersion = nil
        copy.freezeForced = nil
        copy.forcedGatesSkipped = nil
        copy.capabilityBatteryNotApplied = nil
        // The preregistration stamps name bytes in the SOURCE experiment's
        // directory; the duplicate is a fresh directory holding only a
        // manifest, so carrying them over would make verify demand a file
        // the copy never had (server twin: `experiment_store.duplicate`).
        copy.preregistrationHash = nil
        copy.preregistrationGeneratedHash = nil
        guard (try? load(name: newName)) == nil else {
            throw ExperimentError(reason: "experiment '\(newName)' already exists")
        }
        try save(copy, allowCreate: true)
        return copy
    }

    /// Confirmation draft from a screen study, built by ALLOWLIST — never
    /// by duplicating the whole manifest (P1 fix 2026-07-19, second pass:
    /// the duplicate-then-patch shortcut inherited the screen's EXECUTION
    /// state — its sweep, pipeline, conditions incl. the sweep-stamped
    /// recommendation, agent arms, promotion rule, and old perturbation
    /// policy — into a study that must preregister its own). The new draft
    /// carries ONLY the scientific pins; anything not listed below starts
    /// fresh, so a FUTURE manifest field defaults to NOT inherited.
    ///
    /// Field dispositions (every CodingKeys member decided explicitly):
    /// INHERITED (scientific pins):
    /// - model identity: `modelID`, `modelRevision`
    /// - concept recipes: `concepts`, `grandMeanCorpus`,
    ///   `neutralCorpusHash`, `markersHash`
    /// - generation settings: `promptMode`, `systemPrompt`,
    ///   `qwenThinkingEnabled`, `temperature`, `maxTokens`, `seeds`,
    ///   `samplesPerItem`, `seedPolicy`
    /// - measurement declarations: `outcomeInstruments`,
    ///   `ordinalAggregation`, `numericParser`+`parserRegistryHash`,
    ///   `exclusionRules`, `caseFamily`,
    ///   `reasoningStyleTaxonomyPath`+`Hash`, `capabilityBatteryFile`+`Hash`,
    ///   `judges`, `judgeRubricFile`+`Hash`, `evaluation`, `humanBaseline`,
    ///   `humanValidation`
    /// - protocol prose (describes the same task family and endpoints, not
    ///   execution state): `taskDescription`, `outcomeMeasures`
    /// - identity of THIS study: `studyType`=conceptStudy,
    ///   `studyKind`=modelOutput, `phase`="confirm",
    ///   `screenTaskPromptsHash` = the SCREEN's `taskPromptsHash` (the
    ///   held-out-pool rule's reference), `experimentDescription` derived
    ///   from the screen's.
    /// NOT inherited (fresh/empty — screen execution state or wrong-kind
    /// config):
    /// - lifecycle: `name` (new), `createdAt` (now), `status` (draft),
    ///   `frozenAt`/`freezeHash`/`frozenBy`/`gitCommit`/`appVersion`/
    ///   `freezeForced`/`forcedGatesSkipped` (nil)
    /// - item pool: `taskPromptsFile`/`taskPromptsHash` — confirm needs a
    ///   HELD-OUT pool; verify's disjointness rule must never be satisfied
    ///   by the inherited screen pool
    /// - screen execution machinery: `sweep`, `pipeline`, `conditions`
    ///   (ALL — including the sweep-stamped `<concept>-recommended`),
    ///   `variantConditions` (ALL — the confirm flow re-declares its agent
    ///   through the perturbation policy), `promotionRule` (the screen →
    ///   confirm gate already applied), `perturbationPolicy` (the OLD
    ///   policy; ConfirmationStudy.attach declares the new one)
    /// - `readerRefs`: fitted reader artifacts are substrate- and
    ///   phase-bound execution products; a confirm study re-pins them
    ///   deliberately
    /// - `acknowledgeUnequalOptionLengths`: acknowledges a property of the
    ///   SCREEN's option set; the held-out pool must earn its own
    /// - multi-agent config: `multiAgentScenarioPath`/`Hash` (nil),
    ///   `multiAgentIncludeBaseline` (default true) — other study kind.
    /// - `templateProvenance`: the confirm draft is minted from a SCREEN, not
    ///   from a study template; claiming the screen's template lineage would
    ///   make "reload as template" offer a study the template never described.
    @discardableResult
    public static func createConfirmationDraft(
        fromScreen screenName: String, named newName: String
    ) throws -> ExperimentManifest {
        let screen = try load(name: screenName)
        guard (try? load(name: newName)) == nil else {
            throw ExperimentError(reason: "experiment '\(newName)' already exists")
        }
        let description = screen.experimentDescription.isEmpty
            ? "Confirmation of '\(screenName)'"
            : "Confirmation of '\(screenName)' — \(screen.experimentDescription)"
        // The plain init IS the allowlist's floor: every field starts at
        // its fresh-draft default, then only the pins below are copied.
        var draft = ExperimentManifest(
            name: newName, description: description, modelID: screen.modelID)
        draft.modelRevision = screen.modelRevision
        draft.concepts = screen.concepts
        draft.grandMeanCorpus = screen.grandMeanCorpus
        draft.neutralCorpusHash = screen.neutralCorpusHash
        draft.markersHash = screen.markersHash
        draft.promptMode = screen.promptMode
        draft.systemPrompt = screen.systemPrompt
        draft.qwenThinkingEnabled = screen.qwenThinkingEnabled
        draft.reasoningEffort = screen.reasoningEffort
        draft.reasoningMaxTokens = screen.reasoningMaxTokens
        draft.temperature = screen.temperature
        draft.maxTokens = screen.maxTokens
        draft.seeds = screen.seeds
        draft.samplesPerItem = screen.samplesPerItem
        draft.seedPolicy = screen.seedPolicy
        draft.outcomeInstruments = screen.outcomeInstruments
        draft.ordinalAggregation = screen.ordinalAggregation
        draft.numericParser = screen.numericParser
        draft.parserRegistryHash = screen.parserRegistryHash
        // Exclusion rules are a measurement declaration: the confirm phase
        // inherits the screen's declared exclusions so the two phases
        // measure under the same instrument (change = duplicate + edit,
        // visible in the manifest diff).
        draft.exclusionRules = screen.exclusionRules
        draft.caseFamily = screen.caseFamily
        draft.reasoningStyleTaxonomyPath = screen.reasoningStyleTaxonomyPath
        draft.reasoningStyleTaxonomyHash = screen.reasoningStyleTaxonomyHash
        draft.capabilityBatteryFile = screen.capabilityBatteryFile
        draft.capabilityBatteryHash = screen.capabilityBatteryHash
        draft.judges = screen.judges
        draft.judgeRubricFile = screen.judgeRubricFile
        draft.judgeRubricHash = screen.judgeRubricHash
        draft.evaluation = screen.evaluation
        draft.humanBaseline = screen.humanBaseline
        draft.humanValidation = screen.humanValidation
        draft.taskDescription = screen.taskDescription
        draft.outcomeMeasures = screen.outcomeMeasures
        draft.studyType = StudyIntent.conceptStudy.rawValue
        draft.studyKind = StudyIntent.conceptStudy.mappedKind
        draft.phase = "confirm"
        draft.screenTaskPromptsHash = screen.taskPromptsHash
        try save(draft, allowCreate: true)
        return draft
    }

    private static func currentGitCommit() -> String? {
        let process = Process()
        process.executableURL = URL(filePath: "/usr/bin/git")
        process.arguments = [
            "-C", VectorCatalog.projectRoot.path, "rev-parse", "HEAD",
        ]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = Pipe()
        guard (try? process.run()) != nil else { return nil }
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { return nil }
        let output = String(
            decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        let commit = output.trimmingCharacters(in: .whitespacesAndNewlines)
        return commit.isEmpty ? nil : commit
    }
}
