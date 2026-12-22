import Foundation
import SteeringKit

/// Headless Promote: mint an agent (model-variant artifact) from a
/// sweep-selected cell — the lifecycle edge between screening and
/// confirmation.
///
/// A sweep selects `<concept>-recommended` under a data-declared criterion
/// and stamps selection provenance; `promote` turns that cell into a named,
/// reusable variant artifact carrying a *birth certificate* (which sweep run,
/// which resolved criterion, which dev split, which cell, which metrics), so
/// an evidence-grade agent can prove its settings were chosen on dev data by
/// a predeclared rule, before held-out confirmation or panel studies.
///
/// Promoting an arbitrary non-selected cell is possible but LOUD: it requires
/// the explicit `cell:` override and is stamped `promotedBy: "manualOverride"`
/// — never silently, the same pattern as `freeze --force`.
public enum AgentPromotion {

    /// The PINNED promotion contract (B2, 2026-07-26) — cross-engine twin of
    /// the server's `PromotionPins`.
    ///
    /// Promotion used to resolve its own inputs by recency: the newest sweep
    /// run in the workspace, and the newest extraction artifact matching the
    /// recipe. Both are ambient — they change when unrelated work lands.
    /// With several sweeps per concept (the ordinary state once a grid is
    /// being iterated), a promote issued after a re-sweep silently bound to
    /// whichever run was newest, and the birth certificate then recorded a
    /// cell the researcher had not chosen.
    ///
    /// Every field is supplied by the caller and VERIFIED against the
    /// evidence rather than discovered from it.
    public struct Pins: Sendable, Equatable {
        /// The only `recommendations.json` consulted.
        public var sweepRun: String
        /// The manifest epoch the caller believes it is promoting under.
        public var experimentHash: String?
        /// Must AGREE with the sweep's recommendation. A disagreement means
        /// the caller's view is stale and is refused — it is NOT reinterpreted
        /// as a manual override, which is a deliberate, separately stamped
        /// gesture.
        public var winningCell: (layer: Int, alpha: Double)?
        /// The exact extraction artifact to inject. Still checked against the
        /// full recipe identity: pinning selects WHICH artifact, it never
        /// waives WHETHER it matches.
        public var vectorArtifactID: String?
        /// The artifact bytes the caller expects.
        public var vectorArtifactHash: String?

        public init(
            sweepRun: String,
            experimentHash: String? = nil,
            winningCell: (layer: Int, alpha: Double)? = nil,
            vectorArtifactID: String? = nil,
            vectorArtifactHash: String? = nil
        ) {
            self.sweepRun = sweepRun
            self.experimentHash = experimentHash
            self.winningCell = winningCell
            self.vectorArtifactID = vectorArtifactID
            self.vectorArtifactHash = vectorArtifactHash
        }

        public static func == (lhs: Pins, rhs: Pins) -> Bool {
            lhs.sweepRun == rhs.sweepRun
                && lhs.experimentHash == rhs.experimentHash
                && lhs.winningCell?.layer == rhs.winningCell?.layer
                && lhs.winningCell?.alpha == rhs.winningCell?.alpha
                && lhs.vectorArtifactID == rhs.vectorArtifactID
                && lhs.vectorArtifactHash == rhs.vectorArtifactHash
        }
    }

    /// Mint a variant artifact from the concept's sweep-selected cell.
    /// Works on any manifest status: promoting from a frozen experiment is
    /// the expected confirmation-stage gesture. Pure CPU — no model load.
    @discardableResult
    public static func promote(
        experimentName: String,
        concept: String,
        agentName: String? = nil,
        cell: (layer: Int, alpha: Double)? = nil,
        overrideReason: String? = nil,
        pins: Pins? = nil,
        // What a caller's envelope repeats of the run used (`newerSweepNote`);
        // the same sentence goes to `log`.
        note: (String) -> Void = { _ in },
        log: (String) -> Void = { print($0) }
    ) throws -> ModelVariantRecord {
        let manifest = try ExperimentStore.load(name: experimentName)
        guard let ref = manifest.concepts.first(where: { $0.name == concept }) else {
            throw ExperimentError.refusing(
                .missingPrerequisite,
                "concept '\(concept)' is not attached to experiment "
                    + "'\(experimentName)'",
                repair: "steerlab-cli experiment attach \(experimentName) "
                    + "\(concept) && "
                    + Self.sweepThenPromoteRepair(experimentName, concept))
        }

        // The PINNED path resolves nothing by recency. The epoch guard runs
        // FIRST: a sweep run from a different manifest epoch selected its
        // cell under different settings, which makes every later check
        // meaningless.
        var pinnedEvidence: SweepRunCatalog.Recommendation?
        if let pins {
            let liveHash = ExperimentStore.manifestHash(manifest)
            if let declared = pins.experimentHash, declared != liveHash {
                throw ExperimentError.refusing(
                    .promotionEpoch,
                    "promote: the pinned contract names experiment "
                        + "hash \(declared), but '\(experimentName)' currently "
                        + "hashes \(liveHash) — the manifest changed since the "
                        + "promotion was planned; re-plan against the current "
                        + "manifest",
                    repair: Self.sweepThenPromoteRepair(experimentName, concept))
            }
            try Self.requirePlainRunName(
                pins.sweepRun, source: "the pinned contract")
            let runDirectory = ExperimentStore.runsDirectory
                .appending(component: pins.sweepRun)
            if let refusal = RunEpoch.refusal(
                verb: "promote", experiment: experimentName,
                liveHash: liveHash, runDirectory: runDirectory,
                liveManifest: manifest)
            {
                throw ExperimentError.refusing(
                    .promotionEpoch,
                    refusal + " — an agent minted from a sweep of a "
                        + "different epoch would carry a birth certificate "
                        + "naming settings selected under a different study",
                    repair: Self.sweepThenPromoteRepair(experimentName, concept))
            }
            guard let run = try? SweepRunCatalog.load(directory: runDirectory)
            else {
                throw ExperimentError.refusing(
                    .promotionEvidence,
                    "promote: sweep run '\(pins.sweepRun)' has no "
                        + "readable sweep.csv — cannot promote from it",
                    repair: Self.sweepThenPromoteRepair(experimentName, concept))
            }
            guard let recommendation = run.recommendations[concept] else {
                throw ExperimentError.refusing(
                    .promotionEvidence,
                    "promote: sweep run '\(pins.sweepRun)' carries no "
                        + "recommendation entry for '\(concept)'",
                    repair: Self.sweepThenPromoteRepair(experimentName, concept))
            }
            if case .selected(let provenance) = recommendation {
                try Self.requireEntryNamesItsRun(
                    provenance, sweepRun: pins.sweepRun, concept: concept)
            }
            pinnedEvidence = recommendation
        }

        let recommended = pins == nil
            ? manifest.conditions.first {
                $0.name == "\(concept)-recommended" && $0.selection != nil
            }
            : nil

        /// The sweep evidence this promotion is entitled to read: the pinned
        /// run when pinned, the newest matching run otherwise. Under pins the
        /// ambient lookup is never reached. A deferred sweep's evidence is
        /// the judgment run that completed it (`settledEntry`), kept in
        /// `judged` for the certificate and the answer rules.
        var judged: JudgedEntry?
        func sweepEvidence() throws
            -> (runName: String, recommendation: SweepRunCatalog.Recommendation)?
        {
            let runName: String
            let own: SweepRunCatalog.Recommendation
            if let pins {
                guard let pinnedEvidence else { return nil }
                (runName, own) = (pins.sweepRun, pinnedEvidence)
            } else {
                guard
                    let newest = try newestSweepEvidence(
                        experiment: experimentName, concept: concept)
                else { return nil }
                (runName, own) = (newest.runName, newest.recommendation)
            }
            let settled = try Self.settledEntry(
                experiment: experimentName, concept: concept, sweepRun: runName,
                entry: own, byHand: cell != nil, pinned: pins != nil)
            judged = settled.judged
            return (runName, settled.entry)
        }

        let layer: Int
        let alpha: Double
        let bandWidth: Int
        let alphaInNormUnits: Bool
        let promotedBy: String
        // The sweep provenance the certificate copies from: the manifest's
        // recommendation when present, else the newest sweep run's
        // recommendations.json entry for this concept (the only place a sweep
        // on a frozen manifest can record its selection).
        var selection = recommended?.selection
        // Set only when the sweep's entry was a FAILURE message: the run that
        // concluded it, and what it concluded — so an override after a failed
        // selection records what the human deviated from.
        var failureSweepRun: String?
        var selectionOutcome: String?
        if let cell {
            layer = cell.layer
            alpha = cell.alpha
            bandWidth = 1
            alphaInNormUnits = true
            promotedBy = "manualOverride"
            log(
                "⚠︎ promote --cell L\(layer) α\(alpha): bypassing the declared "
                    + "selection for '\(concept)' — stamped promotedBy=manualOverride")
            if selection == nil {
                // A manual override documents a DEVIATION from a sweep; with
                // no sweep at all it would be hand-creation wearing a
                // promotion badge, so it must refuse. A failed selection
                // (failure string in recommendations.json) is legitimate
                // evidence — overriding after it is loud, not forbidden.
                guard let evidence = try sweepEvidence() else {
                    throw ExperimentError.refusing(
                        .promotionEvidence,
                        "no sweep has run for '\(concept)' in "
                            + "'\(experimentName)' — run 'experiment sweep' first "
                            + "(manual override documents a deviation from a "
                            + "sweep, it cannot replace one)",
                        repair: Self.sweepThenPromoteRepair(experimentName, concept))
                }
                switch evidence.recommendation {
                case .selected(let provenance):
                    selection = provenance
                case .failure(let message):
                    failureSweepRun = evidence.runName
                    selectionOutcome = message
                }
            } else if let sweepRun = selection?.sweepRun, Self.isPlainRunName(sweepRun),
                let own = (try? Data(
                    contentsOf: ExperimentStore.runsDirectory.appending(
                        components: sweepRun, "recommendations.json")))
                    .flatMap({ try? SweepRunCatalog.parseRecommendations($0) })?[concept],
                Self.isAwaitingJudgment(own)
            {
                // The draft's condition projects a deferred sweep's judgment:
                // the certificate copies that judgment run's block, as the
                // criterion's path does. With no judgment run here, the
                // condition's own block stands, as an inline sweep's does.
                let settled = try Self.settledEntry(
                    experiment: experimentName, concept: concept, sweepRun: sweepRun,
                    entry: own, byHand: true, pinned: false)
                if settled.entry != own {
                    judged = settled.judged
                    switch settled.entry {
                    case .selected(let provenance):
                        selection = provenance
                    case .failure(let message):
                        selection = nil
                        failureSweepRun = sweepRun
                        selectionOutcome = message
                    }
                }
            }
        } else if let recommended, let slot = recommended.slots.first {
            layer = slot.layer
            alpha = slot.alpha
            bandWidth = recommended.bandWidth
            alphaInNormUnits = recommended.alphaInNormUnits
            // The manifest condition is a PROJECTION of a sweep run, not
            // evidence in itself: require the run it names to have actually
            // completed and to still recommend this exact cell — and take
            // the RUN's entry as the certificate source, so the birth
            // certificate can only carry the evidence's own criterion,
            // metrics, and control outcome (rounds 3–4).
            let evidence = try Self.conditionRunEvidence(
                concept: concept, selection: recommended.selection,
                layer: slot.layer, alpha: slot.alpha,
                experimentName: experimentName, log: log)
            selection = evidence.provenance
            judged = evidence.judged
            promotedBy = "criterion"
        } else {
            // No stamped manifest condition. A sweep on a FROZEN manifest
            // cannot stamp `<concept>-recommended` (the manifest is read-only)
            // — it only reports into its run directory's recommendations.json.
            // The declared criterion still selected that cell, so promoting it
            // from the run evidence IS criterion promotion, with the full
            // provenance copied from the run entry.
            guard let evidence = try sweepEvidence() else {
                throw ExperimentError.refusing(
                    .promotionEvidence,
                    "no sweep-selected recommendation for '\(concept)' in "
                        + "'\(experimentName)' — run 'experiment sweep' first",
                    repair: Self.sweepThenPromoteRepair(experimentName, concept))
            }
            switch evidence.recommendation {
            case .selected(let provenance):
                selection = provenance
                layer = provenance.winningCell.layer
                alpha = provenance.winningCell.alpha
                // The sweep writes norm-unit cells; a run-evidence promotion
                // gets the same defaults the sweep stamps on the manifest.
                bandWidth = 1
                alphaInNormUnits = true
                promotedBy = "criterion"
            case .failure(let message):
                if let changed = SweepInputsChanged.read(
                    sweepRun: evidence.runName, concept: concept)
                {
                    throw ExperimentError.refusing(
                        .promotionEvidence,
                        SweepInputsChanged.refusal(concept, evidence.runName, changed),
                        repair: SweepInputsChanged.repair(
                            experimentName, concept, sweepRun: evidence.runName, changed,
                            pinned: pins != nil))
                }
                throw ExperimentError.refusing(
                    .promotionEvidence,
                    "the sweep selected no cell for '\(concept)': "
                        + "\(message) — a manual override (--cell … --reason …) "
                        + "is the only way to promote from this sweep",
                    repair: "steerlab-cli experiment promote \(experimentName) \(concept) --cell <layer>:<alpha> --reason \"<why this cell, given the sweep selected none>\"")
            }
        }

        // The draft's condition can name an earlier sweep than the concept's
        // most recent one. That choice stands, and is said.
        if recommended != nil,
            let line = Self.newerSweepNote(
                experiment: experimentName, concept: concept,
                usedRun: selection?.sweepRun ?? failureSweepRun)
        {
            log("⚠︎ \(line)")
            note(line)
        }

        // A pinned cell must AGREE with the sweep's recommendation.
        // Disagreement means the caller's plan is stale — refuse rather than
        // silently reinterpret it as a deliberate override.
        if let pins, let wanted = pins.winningCell, cell == nil {
            if wanted.layer != layer || abs(wanted.alpha - alpha) > 1e-12 {
                throw ExperimentError.refusing(
                    .promotionEvidence,
                    "promote: the pinned contract names cell "
                        + "L\(wanted.layer) α\(wanted.alpha) for '\(concept)', "
                        + "but sweep run '\(pins.sweepRun)' selected L\(layer) "
                        + "α\(alpha) — the plan is stale. Re-read the sweep's "
                        + "recommendation, or pass an explicit cell override "
                        + "with a reason to deviate deliberately",
                    repair: Self.sweepThenPromoteRepair(experimentName, concept))
            }
        }

        // The sweep measured one recipe's vector. Asked here, where every
        // route to an agent ends, so the routes cannot disagree. Server twin:
        // `promote._mint`.
        let restsOn = selection?.sweepRun ?? failureSweepRun
        var recipeChanged: String?
        var since = RecipeSinceSweep.compare(
            manifest: manifest, concept: concept, sweepRun: restsOn,
            named: pins?.vectorArtifactID)
        var uncheckedVector: String?
        (since, uncheckedVector) = checkedAgainstTheScored(
            since, manifest: manifest, ref: ref, experimentName: experimentName,
            named: pins?.vectorArtifactID, sweepRun: restsOn)
        // And one set of files: the study may hold others now.
        let files = SelectionInputs.compare(
            manifest: manifest, concept: concept, selection: selection)
        switch since {
        case .same: break
        case .different(let differences):
            guard cell != nil else {
                let unnamed = checkedAgainstTheScored(
                    RecipeSinceSweep.compare(
                        manifest: manifest, concept: concept, sweepRun: restsOn),
                    manifest: manifest, ref: ref, experimentName: experimentName,
                    named: nil, sweepRun: restsOn
                ).0
                let commit = RecipeSinceSweep.settlingCommit(
                    manifest, concept, sweepRun: restsOn, unnamed)
                var keepsScores = commit != nil
                if pins?.vectorArtifactID != nil {
                    if case .different = unnamed {} else { keepsScores = true }
                }
                throw ExperimentError.refusing(
                    .promotionEvidence,
                    RecipeSinceSweep.promotionRefusal(concept, restsOn ?? "", differences),
                    repair: (pins?.vectorArtifactID != nil
                        ? RecipeSinceSweep.namedCopyRepair(
                            manifest, concept, unnamed: unnamed,
                            commit: commit,
                            again: RecipeSinceSweep.consistentSweep(
                                manifest, concept, sweepRun: restsOn, unnamed))
                        : RecipeSinceSweep.promotionRepair(
                            manifest, concept, layer: layer, alpha: alpha,
                            extractFirst: RecipeSinceSweep.needsExtraction(
                                manifest, concept, sweepRun: restsOn),
                            commit: RecipeSinceSweep.settlingCommit(
                                manifest, concept, sweepRun: restsOn, since),
                            again: RecipeSinceSweep.consistentSweep(
                                manifest, concept, sweepRun: restsOn, since)))
                        + (keepsScores
                            ? SelectionInputs.alsoChanged(manifest.name, files) : ""))
            }
            let said = RecipeSinceSweep.changedSentence(concept, restsOn ?? "", differences)
            recipeChanged = said
            log("⚠︎ \(said); the agent carries none of them")
        case .cannotTell(let reason):
            let line = RecipeSinceSweep.cannotTellNote(concept, reason)
            log("⚠︎ \(line)")
            note(line)
        }
        // More than one accepted judgment of the sweep: which one counts, or,
        // for a promotion by hand, that they disagree.
        if let line = Self.duplicatesNote(experiment: experimentName, sweepRun: restsOn) {
            log("⚠︎ \(line)")
            note(line)
        }
        // A sweep whose baseline was generated again at a resume says so on
        // its recommendation: a mark, never a gate, and the agent carries it.
        // Only the server engine resumes a sweep, so only it writes the mark
        // (`sweep_baseline`).
        let regenerated = selection?.carried.fields["baselineRegeneratedAtResume"]
        var regeneratedNote: String?
        if case .string(let line)? = selection?.carried.fields["baselineRegeneratedAtResumeNote"] {
            regeneratedNote = line
            log("⚠︎ \(line)")
            note(line)
        }
        // So does one resumed on files its checkpoint did not record, and one
        // whose files changed at a resume (which chose no winner, so only a
        // person's own cell reaches here from it).
        var inputsNotRecorded: String?
        if case .string(let line)? = selection?.carried.fields[SweepInputsChanged.notRecordedKey] {
            inputsNotRecorded = line
            log("⚠︎ \(line)")
            note(line)
        }
        let inputsChanged = SweepInputsChanged.read(sweepRun: restsOn, concept: concept)
        if let inputsChanged {
            log("⚠︎ \(inputsChanged.note)")
            note(inputsChanged.note)
        }

        let match = try matchingVectorArtifact(
            manifest: manifest, ref: ref, experimentName: experimentName,
            pinnedArtifactID: pins?.vectorArtifactID, sweepRun: restsOn, since: since)
        let artifact = match.artifact
        if let uncheckedVector {
            log("⚠︎ \(uncheckedVector)")
            note(uncheckedVector)
        }
        let artifactHash = artifactContentHash(artifact)
        if let pins, let expected = pins.vectorArtifactHash {
            // An expected hash with NO computable actual hash must refuse.
            // Comparing only when both exist fails OPEN: an unreadable or
            // missing .safetensors let the promotion proceed and mint an
            // agent whose claimed vector bytes were never verified — the one
            // thing the pin exists to prevent.
            guard let actual = artifactHash else {
                throw ExperimentError.refusing(
                    .artifactPin,
                    "promote: the pinned contract expects vector "
                        + "artifact bytes \(expected.prefix(12))… for "
                        + "'\(concept)', but the artifact's tensors could not "
                        + "be read at \(artifact.directory.path) — an "
                        + "unverifiable pin cannot pass",
                    repair: Self.extractThenPromoteRepair(experimentName, concept))
            }
            guard expected == actual else {
                throw ExperimentError.refusing(
                    .artifactPin,
                    "promote: the pinned contract expects vector artifact "
                        + "bytes \(expected.prefix(12))… for '\(concept)', but the "
                        + "artifact on disk hashes \(actual.prefix(12))… — it was "
                        + "re-extracted since the promotion was planned; re-plan "
                        + "against the current artifact",
                    repair: Self.extractThenPromoteRepair(experimentName, concept))
            }
        }

        // On a manual override the sweep's criterion/context still travel
        // (they say what the override DEVIATED from), but its metrics
        // describe the selected cell, so they only carry over when the cells
        // coincide. Nor do they describe a vector built by another recipe,
        // or a cell on files the sweep never read.
        let sameCell =
            recipeChanged == nil && files.changes.isEmpty
            && (cell == nil
                || selection?.winningCell
                    == ExperimentManifest.SelectionProvenance.Cell(layer: layer, alpha: alpha))
        // A reasoning sweep whose grid was scored, in whole or in part,
        // before the answer rules (its judge scores and battery accuracies
        // were earned on whole replies) is not promoted by the criterion; a
        // person accepts a cell with an explicit cell and reason, and the
        // certificate says so. Decided from what the run carries, as the
        // engine decides it. Server twin: `promote._require_established_answers`.
        let rules = Self.answerRulesDecision(
            sweepRun: selection?.sweepRun, concept: concept,
            experimentName: experimentName,
            heldCell: selection.map {
                .object([
                    "layer": .number(Double($0.winningCell.layer)),
                    "alpha": .number($0.winningCell.alpha),
                ])
            }, judged: selection == nil ? nil : judged?.raw)
        // Held, not thrown here: a retry of a promotion that already minted
        // its agent returns that agent unchanged (the reuse check below).
        var heldBack: ExperimentError?
        if rules.scoredBefore, cell == nil {
            var reason =
                "the sweep's recommendation for '\(concept)' (L\(layer) α\(alpha)) is not "
                + "promoted by the criterion: its grid was scored, in whole or in part, "
                + "before the answer rules, so its judge scores and battery accuracies were "
                + "earned on whole replies and are not comparable with a grid scored on answers"
            if let unknown = rules.unknown {
                reason += ", and it rests on answers that could not be established: "
                    + Self.answersUnknownNote(winning: unknown.winning, baseline: unknown.baseline)
            }
            heldBack = ExperimentError.refusing(
                .promotionEvidence, reason,
                repair: "promote the cell explicitly, with your reason: "
                    + Self.promoteCommand(
                        experimentName, concept,
                        agentName: agentName ?? "\(experimentName)-\(concept)-agent",
                        cell: (layer, alpha),
                        overrideReason: "<why accept this cell, given how it was scored>",
                        pins: pins)
                    + "; or sweep again, then promote from the new run")
        }
        var filesChanged: String?
        if case .different(let changes) = files {
            if cell != nil {
                let said = SelectionInputs.changedSentence(concept, restsOn ?? "", changes)
                filesChanged = said
                log("⚠︎ \(said); the agent carries none of that sweep's scores")
            } else if heldBack == nil {
                // Held too: the draft's own hash does not move when a file
                // does, so a retry finds the agent it already made.
                heldBack = ExperimentError.refusing(
                    .promotionEvidence,
                    SelectionInputs.promotionRefusal(concept, restsOn ?? "", changes),
                    repair: SelectionInputs.promotionRepair(
                        manifest, concept, layer: layer, alpha: alpha, changes,
                        pinnedRun: pins?.sweepRun))
            }
        }
        let variantName = agentName ?? "\(experimentName)-\(concept)-agent"
        let experimentHash = ExperimentStore.manifestHash(manifest)
        // WORKSPACE-RELATIVE, like the Python twin (`os.path.relpath` in
        // `promote.py`) — for the serialized injection below AND the
        // promotion key here, so the two engines mint identical keys for the
        // same promotion. The absolute catalog id (2026-08-04) named this
        // Mac's filesystem inside a portable artifact: every panel/run on
        // the cluster then resolved it literally and died on a path that
        // exists nowhere but here.
        let artifactReference = ArtifactIdentity.workspaceRelative(artifact.id)
        // The level the sweep's cells ran at (public issue #16), from the
        // run's own snapshot: a `set-sampling` after the sweep changes the
        // study, not what the sweep measured. Server twin: `promote._mint`.
        let swept = try Self.sweepRunLevel(
            sweepRun: selection?.sweepRun ?? failureSweepRun,
            experimentName: experimentName, concept: concept)
        let key = promotionKey(
            experiment: experimentName, experimentHash: experimentHash,
            concept: concept,
            sweepRun: selection?.sweepRun ?? failureSweepRun,
            layer: layer, alpha: alpha, vectorArtifactID: artifactReference,
            promotedBy: promotedBy, agentName: variantName,
            // The BYTES, not only the path — see the Python twin.
            vectorArtifactHash: artifactHash)

        // Idempotent retries: a re-submitted stage must not mint a second
        // agent from the same evidence — the duplicate would then compete
        // with the original in every picker, with nothing to tell them apart.
        if let existing = ModelVariantStore.scan().first(
            where: { $0.artifact.promotion?.promotionKey == key })
        {
            // The key leaves the thinking level out, so an agent minted
            // before promotion carried the sweep's level can match it while
            // thinking at another. Never hand that back silently (FR6-B round
            // 2). Server twin: `promote._mint`'s reuse check.
            let want = swept.effort
                ?? ReasoningEffort.legacy(qwenThinkingEnabled: swept.thinking)
            let have = existing.artifact.resolvedReasoningEffort
            guard have == want else {
                throw ExperimentError.refusing(
                    .promotionEvidence,
                    "promote '\(concept)': the agent already minted for this promotion "
                        + "(\(existing.url.lastPathComponent)) thinks at reasoning effort "
                        + "\(have.rawValue), but the sweep's cells ran at \(want.rawValue); "
                        + "returning it would hand back an agent at a level the sweep never "
                        + "measured",
                    repair: "promote again under a new name, which mints an agent at "
                        + "\(want.rawValue): " + Self.promoteCommand(
                            experimentName, concept,
                            agentName: "\(variantName)-\(want.rawValue)", cell: cell,
                            overrideReason: overrideReason, pins: pins))
            }
            log(
                "promote '\(concept)': an agent for this exact promotion "
                    + "already exists (\(existing.url.path)) — returning it "
                    + "unchanged")
            return existing
        }
        if let heldBack { throw heldBack }

        // MIRRORED-POLE inheritance: when the evidence proves the injected
        // direction is another concept's negation, the certificate says so.
        let poleProvenance = Self.poleProvenance(
            ref: ref, matchedSidecar: artifact.sidecar, log: log)
        if let pole = poleProvenance {
            let source = pole.sourceConcept.map { "'\($0)'" }
                ?? "its source concept"
            log(
                "promote '\(concept)': the injected direction is a MIRRORED "
                    + "POLE — the negation of \(source) — stamped "
                    + "poleProvenance")
        }

        var promotion = ModelVariantArtifact.Promotion(
            experiment: experimentName,
            experimentHash: experimentHash,
            promotedAt: ISO8601DateFormatter().string(from: Date()),
            promotedBy: promotedBy,
            // The reason documents a DEVIATION; a criterion-selected
            // promotion has nothing to explain, so it never carries one.
            overrideReason: cell != nil ? overrideReason : nil,
            sweepRun: selection?.sweepRun ?? failureSweepRun,
            criterion: selection?.criterion,
            devPromptsHash: selection?.devPromptsHash,
            winningCell: .init(layer: layer, alpha: alpha),
            metrics: sameCell ? selection?.metrics : nil,
            control: sameCell ? selection?.control : nil,
            selectionOutcome: selectionOutcome,
            recipeIdentityHash: match.recipeIdentityHash,
            // The substrate these settings APPLY to — the workspace's
            // compute engine, which is where the agent will be injected.
            substrate: ExperimentStore.computeSubstrate,
            appVersion: SteerLabVersion.current,
            // WHICH bytes were injected, not merely which recipe they claim.
            vectorArtifactHash: artifactHash,
            promotionKey: key,
            poleProvenance: poleProvenance)
        promotion.recipeChangedSinceSweep = recipeChanged
        promotion.inputsChangedSinceSweep = filesChanged
        promotion.baselineRegeneratedAtResume = regenerated
        promotion.baselineRegeneratedAtResumeNote = regeneratedNote
        promotion.inputsNotRecordedBeforeResume = inputsNotRecorded
        promotion.inputsChangedAtResume = inputsChanged?.mark
        promotion.inputsChangedAtResumeNote = inputsChanged?.note
        // A deferred sweep's certificate names the run that judged it too.
        promotion.judgmentRun = judged?.judgmentRun
            ?? (recommended == nil ? nil : selection.flatMap {
                Self.claimedJudgmentRun(
                    experiment: experimentName, concept: concept, sweepRun: $0.sweepRun)
            })
        // A sweep continued under settings other than its study's says so on
        // the agent's certificate, in the sweep's own words, with the level
        // the agent took. Server twin: `promote._stamp_promotion_drift`.
        if let drift = Self.promotionDrift(
            sweepRun: selection?.sweepRun ?? failureSweepRun, sweptEffort: swept.effort)
        {
            promotion.generationDriftAtContinuation = drift.entries
            promotion.generationDriftNote = drift.note
        }
        if cell != nil {
            let stamp = Self.answerRulesCertificate(rules, layer: layer, alpha: alpha)
            if case .bool(let scored)? = stamp["scoredBeforeAnswerRules"] {
                promotion.scoredBeforeAnswerRules = scored
            }
            if case .string(let note)? = stamp["scoredBeforeAnswerRulesNote"] {
                promotion.scoredBeforeAnswerRulesNote = note
            }
            promotion.answersUnknown = stamp["answersUnknown"]
            if case .string(let note)? = stamp["answersUnknownNote"] {
                promotion.answersUnknownNote = note
            }
        }

        let variant = ModelVariantArtifact(
            name: variantName,
            baseModelID: manifest.modelID,
            baseRevision: manifest.modelRevision,
            injections: [
                .init(concept: concept, vectorArtifactID: artifactReference,
                      layer: layer, alpha: alpha)
            ],
            bandWidth: bandWidth,
            alphaInNormUnits: alphaInNormUnits,
            promptMode: manifest.promptMode?.rawValue ?? "chatAssistant",
            qwenThinkingEnabled: swept.thinking,
            temperature: manifest.temperature,
            // A newborn agent's identity is BARE (2026-08-24 ruling). This
            // used to copy `manifest.systemPrompt`, which made the study's
            // deployment frame look like the agent's persona: the copy then
            // travelled with the agent into other studies, and — once
            // effective prompts compose rather than replace — would have been
            // concatenated with the new study's own frame, doubling it. The
            // frame belongs to the study and is applied at run time; a
            // persona is something a researcher gives the agent deliberately.
            // Empty here means the artifact carries neither `systemPrompt`
            // nor `systemPromptHash` (ModelVariantArtifact's initializer).
            // Server twin: `promote.py`'s `system_prompt=None`.
            systemPrompt: "",
            promotion: promotion,
            // The level the sweep's cells ran at travels with the agent
            // (public issue #16). Server twin: `promote._sweep_run_level`.
            reasoningEffort: swept.effort)
        let record = try ModelVariantStore.save(variant)
        log(
            "promoted '\(concept)' → agent '\(variant.name)' "
                + "(L\(layer), α\(alpha), \(promotedBy)) → \(record.url.path)")
        return record
    }

    /// The level a sweep run's cells ran at, as a promoted agent spells it:
    /// its `reasoningEffort` and thinking switch, read from the run's own
    /// `experiment.json` snapshot by the manifest's reading rule (a non-off
    /// level wins; else the legacy boolean; else off). A declared non-off
    /// level is the agent's `reasoningEffort`; a sweep that spelled only the
    /// legacy boolean gives the switch alone, so such an agent keeps the bytes
    /// it always had. Refused when the run holds no readable snapshot, or a
    /// level outside the vocabulary. Server twin: `promote._sweep_run_level`.
    static func sweepRunLevel(
        sweepRun: String?, experimentName: String, concept: String
    ) throws -> (effort: ReasoningEffort?, thinking: Bool) {
        guard let sweepRun, !sweepRun.isEmpty else {
            // A hand-written or legacy selection that names no sweep run.
            throw ExperimentError.refusing(
                .promotionEvidence,
                "the sweep evidence this promotion uses names no sweep run, so the thinking "
                    + "level the sweep's cells ran at cannot be read, and the agent would carry "
                    + "a level no cell was measured at",
                repair: sweepThenPromoteRepair(experimentName, concept))
        }
        try requirePlainRunName(sweepRun, source: "the promotion's sweep run")
        let runDirectory = ExperimentStore.runsDirectory.appending(component: sweepRun)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: runDirectory.path, isDirectory: &isDirectory),
            isDirectory.boolValue
        else {
            throw ExperimentError.refusing(
                .promotionEvidence,
                "sweep run '\(sweepRun)' is not in this workspace's runs/ folder, so its "
                    + "experiment.json, which records the thinking level the sweep's cells ran "
                    + "at, cannot be read",
                repair: "fetch the sweep's results into runs/ (a bundle-submitted sweep returns "
                    + "them in its results tarball) and promote again; or "
                    + sweepThenPromoteRepair(experimentName, concept))
        }
        guard let data = try? Data(contentsOf: runDirectory.appending(component: "experiment.json")),
            let snapshot = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            throw ExperimentError.refusing(
                .promotionEvidence,
                "sweep run '\(sweepRun)' holds no readable experiment.json, so the thinking "
                    + "level its cells ran at is unknown, and the agent would carry a level no "
                    + "cell was measured at",
                repair: sweepThenPromoteRepair(experimentName, concept))
        }
        let declared = snapshot["reasoningEffort"].flatMap { $0 is NSNull ? nil : $0 }
        let spelled = declared.map { ($0 as? String) ?? "\($0)" }
        let ranAt: String
        if let spelled, spelled != ReasoningEffort.off.rawValue {
            ranAt = spelled
        } else if (snapshot["qwenThinkingEnabled"] as? Bool) == true {
            ranAt = ReasoningEffort.legacy(qwenThinkingEnabled: true).rawValue
        } else {
            ranAt = spelled ?? ReasoningEffort.off.rawValue
        }
        guard let level = ReasoningEffort(rawValue: ranAt) else {
            throw ExperimentError.refusing(
                .promotionEvidence,
                "sweep run '\(sweepRun)' records reasoning effort '\(ranAt)', which "
                    + "is not a level SteerLab knows, so the agent's level cannot be read from it",
                repair: sweepThenPromoteRepair(experimentName, concept))
        }
        // A sweep continued from a checkpoint under the settings its
        // completed cells ran under ran at THAT level (what their input
        // carried), not the one its snapshot declares: the agent takes it,
        // and does not think when that input carried no thinking. Server
        // twin: `promote._sweep_run_continued_level`.
        if let continued = SweepGenerationDrift.continuedLevel(
            sweepRunGenerationDrift(runDirectory))
        {
            return continued
        }
        if spelled == ranAt, level.isOn { return (level, true) }
        return (nil, level.isOn)
    }

    /// The drift record a sweep run's `config.json` notes carry for a
    /// continuation under settings other than its study's (an empty array
    /// when none, or when it cannot be read).
    static func sweepRunGenerationDrift(_ runDirectory: URL) -> JSONValue {
        let config = (try? Data(contentsOf: runDirectory.appending(component: "config.json")))
            .flatMap { try? JSONDecoder().decode(JSONValue.self, from: $0) }
        if case .object(let object)? = config, case .object(let notes)? = object["notes"],
            case .array(let entries)? = notes[SweepGenerationDrift.entriesKey],
            !SweepGenerationDrift.readableEntries(.array(entries)).isEmpty
        {
            return .array(entries)
        }
        // No readable record of a continuation: a sweep that completed with
        // no record of its settings at all is described as promotion infers
        // it (Python twin: `promote._sweep_run_generation_drift`).
        guard let inferred = completedBeforeRecordEntry(runDirectory, config: config) else {
            if case .object(let object)? = config, case .object(let notes)? = object["notes"],
                case .array(let entries)? = notes[SweepGenerationDrift.entriesKey]
            {
                return .array(entries)
            }
            return .array([])
        }
        return .array([inferred])
    }

    /// What promotion reads for a sweep of a reasoning study, with its own
    /// reasoning budget, that completed with no record of the settings its
    /// generations ran under (`notes.sweepGeneration`): the Python engine
    /// from before the record gave every development generation the
    /// thinking switch alone (the legacy level, one budget shared by
    /// reasoning and answer), which is what a continuation of the same
    /// checkpoint infers, with the effort that input carried
    /// (`renderedReasoningEffort`, `legacyRendering`). Where the run does
    /// not establish its engine (`config.json` cannot be read, or names
    /// another substrate), or the rendered effort cannot be worked out, the
    /// settings are recorded as unknown. nil when nothing is to be said: a
    /// record exists, the study does not reason or has no reasoning budget,
    /// or the run is this engine's own (its sweeps never record their
    /// settings). Python twin: `promote._completed_before_record_entry`.
    static func completedBeforeRecordEntry(_ runDirectory: URL, config: JSONValue?) -> JSONValue? {
        guard
            let data = try? Data(contentsOf: runDirectory.appending(component: "experiment.json")),
            case .object(let snapshot)? = try? JSONDecoder().decode(JSONValue.self, from: data)
        else { return nil }
        // The manifest's reading rule: a non-off level wins; else the legacy
        // boolean; else the level as spelled, else off.
        let declared: String
        switch snapshot["reasoningEffort"] {
        case .string(let spelled)? where spelled != ReasoningEffort.off.rawValue:
            declared = spelled
        case nil, .null?, .string?:
            guard snapshot["qwenThinkingEnabled"] == .bool(true) else { return nil }
            declared = ReasoningEffort.legacy(qwenThinkingEnabled: true).rawValue
        default:
            return nil  // a level of another type is no level
        }
        guard let level = ReasoningEffort(rawValue: declared), level.isOn,
            let budget = positiveWhole(snapshot["reasoningMaxTokens"])
        else { return nil }
        var notes: [String: JSONValue]?
        var substrate: JSONValue?
        if case .object(let object)? = config {
            substrate = object["substrate"]
            switch object["notes"] {
            case nil: notes = [:]
            case .object(let found)?: notes = found
            default: notes = nil
            }
        }
        if let notes, notes["sweepGeneration"] != nil { return nil }
        if substrate == .string("swift-mlx") { return nil }
        var answerBudget = 80  // the Python sweep's own default
        if case .object(let spec)? = snapshot["sweep"], let declared = positiveWhole(spec["maxTokens"]) {
            answerBudget = declared
        }
        let study: JSONValue = .object([
            "devPrompts": .object([
                "reasoningEffort": .string(declared),
                "reasoningMaxTokens": .number(Double(budget)),
                "maxTokens": .number(Double(answerBudget)),
            ])
        ])
        if substrate == .string("python-hf-transformers"), let notes,
            let rendered = legacyRendering(snapshot: snapshot, notes: notes)
        {
            return .object([
                "kind": .string(SweepGenerationDrift.completedBeforeRecord),
                "ranUnder": .object([
                    "devPrompts": .object([
                        "promptMode": .string(rendered.promptMode.rawValue),
                        "reasoningEffort": .string(
                            ReasoningEffort.legacy(qwenThinkingEnabled: true).rawValue),
                        "renderedReasoningEffort": .string(rendered.effort.rawValue),
                        "reasoningMaxTokens": .null,
                        "maxTokens": .number(Double(answerBudget)),
                    ])
                ]),
                SweepGenerationDrift.renderingReadFromKey: .string(rendered.readFrom),
                "studySettings": study,
            ])
        }
        return .object([
            "kind": .string(SweepGenerationDrift.completedBeforeRecord),
            "ranUnder": .object(["devPrompts": .object([:])]),
            SweepGenerationDrift.ranUnderUnknownKey: .bool(true),
            "studySettings": study,
        ])
    }

    /// The prompt mode a sweep from before the generation record rendered its
    /// development prompts with, and the effort that input carried for the
    /// legacy thinking switch, by the rule a continuation of the same
    /// checkpoint stamps (`ModelVariantArtifact.renderedReasoningEffort` on
    /// the legacy level), with no model loaded: the run's own capability
    /// stamp where it is readable, else the id heuristic (never a record
    /// registered by a loaded model, which the engine cannot see). nil when
    /// it cannot be worked out (no model id, an unknown prompt mode, or a
    /// level the template rejects), and the settings are then recorded as
    /// unknown. Python twin: `promote._legacy_rendering`.
    static func legacyRendering(
        snapshot: [String: JSONValue], notes: [String: JSONValue]
    ) -> (promptMode: ExperimentManifest.PromptMode, effort: ReasoningEffort, readFrom: String)? {
        guard case .string(let modelID)? = snapshot["modelID"], !modelID.isEmpty else {
            return nil
        }
        let mode: ExperimentManifest.PromptMode
        switch snapshot["promptMode"] {
        case nil, .null?, .string("")?: mode = .chatAssistant
        case .string(let spelled)?:
            guard let known = ExperimentManifest.PromptMode(rawValue: spelled) else { return nil }
            mode = known
        default: return nil
        }
        let legacy = ReasoningEffort.legacy(qwenThinkingEnabled: true)
        let stamped = stampedCapabilities(notes["modelCapabilities"], modelID: modelID)
        let record = stamped ?? ModelCapabilities.heuristicView(modelID: modelID)
        let readFrom = stamped != nil
            ? SweepGenerationDrift.renderingFromStamp : SweepGenerationDrift.renderingFromModelName
        // The engines disagree on what a rejected level renders as; say
        // nothing rather than guess.
        if record.effortVerdict(legacy.rawValue) == .rejected { return nil }
        return (mode, ModelVariantArtifact.renderedReasoningEffort(
            legacy, modelID: modelID, promptMode: mode, capabilities: record), readFrom)
    }

    /// A run's own capability stamp (`notes.modelCapabilities`, written by
    /// `ModelCapabilities.stamp`) as the record the renderer reads, or nil
    /// when it is absent or not of the stamp's shape. Only the facts the
    /// rendering rule reads are taken. Python twin:
    /// `promote._stamped_capabilities`.
    static func stampedCapabilities(_ stamp: JSONValue?, modelID: String) -> ModelCapabilities? {
        guard case .object(let fields)? = stamp,
            case .string(let spelledSwitch)? = fields["thinkingSwitch"],
            let thinkingSwitch = ModelCapabilities.ThinkingSwitch(rawValue: spelledSwitch)
        else { return nil }
        var read: Bool?
        switch fields["effortVariableRead"] {
        case nil, .null?: read = nil
        case .bool(let flag)?: read = flag
        default: return nil
        }
        var levels: [String: ModelCapabilities.EffortVerdict]?
        switch fields["effortLevels"] {
        case nil, .null?: levels = nil
        case .object(let spelled)?:
            var parsed: [String: ModelCapabilities.EffortVerdict] = [:]
            for (level, verdict) in spelled {
                guard case .string(let word) = verdict,
                    let known = ModelCapabilities.EffortVerdict(rawValue: word)
                else { return nil }
                parsed[level] = known
            }
            levels = parsed
        default: return nil
        }
        var overrides: [String: ModelCapabilities.Override] = [:]
        switch fields["overrides"] {
        case nil, .null?: break
        case .object(let spelled)?:
            for (key, value) in spelled {
                switch value {
                case .string(let text):
                    overrides[key] = .init(value: .string(text), reason: "", setAt: "")
                case .bool(let flag):
                    overrides[key] = .init(value: .boolean(flag), reason: "", setAt: "")
                default: return nil
                }
            }
        default: return nil
        }
        return ModelCapabilities(
            modelID: modelID, revision: nil, source: .heuristic, systemRole: .systemTurn,
            foldSeparator: nil, thinkingSwitch: thinkingSwitch, thinkOpenInPrompt: nil,
            effortVariableRead: read, effortLevels: levels,
            thinkTokens: .init(open: nil, close: nil), architecture: nil,
            templateSha256: nil, tokenizerConfigSha256: nil, overrides: overrides)
    }

    /// A whole number of at least one, as the Python engine reads a budget
    /// (`prompt_render.read_reasoning_max_tokens`); nil otherwise.
    private static func positiveWhole(_ value: JSONValue?) -> Int? {
        guard case .number(let number)? = value, number.isFinite, number >= 1,
            number == number.rounded(), number < 1e15
        else { return nil }
        return Int(number)
    }

    /// What a certificate says of a cell a person accepted from a grid
    /// scored before the answer rules. Python twin:
    /// `sweep_selection.SCORED_BEFORE_RULES_CERTIFICATE_NOTE`.
    static let scoredBeforeRulesCertificateNote =
        "A person accepted this cell from a sweep whose grid was scored, in whole or in "
        + "part, before the answer rules: there, judge scores and battery accuracies were "
        + "earned on whole replies and are not comparable with a grid scored on answers, "
        + "so the criterion did not promote it."

    /// Whether a sweep's recommendation was scored, in whole or in part,
    /// before the answer rules, from the sweep run itself (its
    /// `recommendations.json` entry, manifest snapshot, and `config.json`),
    /// with no text read: the entry's `scoredBeforeAnswerRules` or
    /// `answersUnknown` marker, or an entry with no `devAnswers` from a run
    /// whose snapshot says the study reasons and whose engine is not this
    /// one (the Mac's sweeps do not read answers). Python twin:
    /// `promote.answer_rules_decision`.
    struct AnswerRulesDecision {
        var scoredBefore = false
        var unknown: (winning: Bool, baseline: Bool)?
        var winningCell: JSONValue?
    }

    static func answerRulesDecision(
        sweepRun: String?, concept: String, experimentName: String? = nil,
        heldCell: JSONValue? = nil, judged: JSONValue? = nil
    ) -> AnswerRulesDecision {
        guard let sweepRun, !sweepRun.isEmpty, !sweepRun.contains("/"),
            sweepRun != ".", sweepRun != ".."
        else { return AnswerRulesDecision() }
        let run = ExperimentStore.runsDirectory.appending(component: sweepRun)
        func read(_ name: String) -> JSONValue? {
            (try? Data(contentsOf: run.appending(component: name)))
                .flatMap { try? JSONDecoder().decode(JSONValue.self, from: $0) }
        }
        var block: JSONValue?
        if case .object(let all)? = read("recommendations.json") { block = all[concept] }
        if case .object? = block {
        } else {
            // A deferred sweep's run says "awaiting judgment": its selection
            // was computed in a judgment run, and the same rule reads that
            // block, with the snapshot and engine still the sweep run's own.
            // `judged` is the block promotion has already verified.
            block = judged ?? judgedSelection(
                sweepRun: sweepRun, concept: concept, experimentName: experimentName,
                heldCell: heldCell)
        }
        var substrate: JSONValue?
        if case .object(let config)? = read("config.json") { substrate = config["substrate"] }
        return answerRulesDecision(block: block, snapshot: read("experiment.json"),
                                   substrate: substrate)
    }

    /// The selection block a deferred (client-judged) sweep's recommendation
    /// rests on, for a sweep run whose own entry is the "awaiting judgment"
    /// string: the newest completed judgment run's block for the same sweep
    /// and the same cell, else the manifest's own projection of it, read as
    /// raw JSON, as the decision takes it. Nil when
    /// neither is found. Server twin: `promote._judged_selection`, which
    /// reads the selection promote holds.
    static func judgedSelection(
        sweepRun: String, concept: String, experimentName: String?, heldCell: JSONValue?
    ) -> JSONValue? {
        func decode(_ url: URL) -> JSONValue? {
            (try? Data(contentsOf: url))
                .flatMap { try? JSONDecoder().decode(JSONValue.self, from: $0) }
        }
        func matches(_ block: JSONValue?) -> Bool {
            guard case .object(let fields)? = block,
                fields["sweepRun"] == .string(sweepRun)
            else { return false }
            return heldCell == nil || fields["winningCell"] == heldCell
        }
        let runs = ExperimentStore.runsDirectory
        let names =
            (try? FileManager.default.contentsOfDirectory(atPath: runs.path(percentEncoded: false)))
            ?? []
        for name in names.sorted().reversed() where name.contains("-sweep-judgment") {
            let dir = runs.appending(component: name)
            guard
                FileManager.default.fileExists(
                    atPath: dir.appending(component: "judgment-source.json")
                        .path(percentEncoded: false)),
                case .object(let all)? = decode(dir.appending(component: "recommendations.json")),
                matches(all[concept])
            else { continue }
            return all[concept]
        }
        guard let experimentName,
            case .object(let manifest)? = decode(ExperimentStore.manifestURL(experimentName)),
            case .array(let conditions)? = manifest["conditions"]
        else { return nil }
        for condition in conditions {
            guard case .object(let fields) = condition,
                fields["name"] == .string("\(concept)-recommended"),
                matches(fields["selection"])
            else { continue }
            return fields["selection"]
        }
        return nil
    }

    static func answerRulesDecision(
        block: JSONValue?, snapshot: JSONValue?, substrate: JSONValue?
    ) -> AnswerRulesDecision {
        guard case .object(let fields)? = block else { return AnswerRulesDecision() }
        var decision = AnswerRulesDecision(winningCell: fields["winningCell"])
        var markers = false
        if case .object(let marker)? = fields["answersUnknown"] {
            markers = true
            let winning = marker["winningCell"] == .bool(true)
            let baseline = marker["baseline"] == .bool(true)
            if winning || baseline { decision.unknown = (winning, baseline) }
        }
        if case .object? = fields["scoredBeforeAnswerRules"] { markers = true }
        var completed = false
        if fields["devAnswers"] == nil, case .object(let snap)? = snapshot,
            substrate != .string("swift-mlx")
        {
            completed = snapshotReasons(snap)
        }
        decision.scoredBefore = markers || completed
        return decision
    }

    /// The certificate fields a promotion BY HAND gains from a grid scored
    /// before the answer rules (empty for any other grid): the marker and
    /// its sentence, and, for the recommended cell itself, which of its and
    /// the baseline's answers could not be established. Python twin: the
    /// stamp `promote._require_established_answers` returns.
    static func answerRulesCertificate(
        _ rules: AnswerRulesDecision, layer: Int, alpha: Double
    ) -> [String: JSONValue] {
        guard rules.scoredBefore else { return [:] }
        var stamp: [String: JSONValue] = [
            "scoredBeforeAnswerRules": .bool(true),
            "scoredBeforeAnswerRulesNote": .string(scoredBeforeRulesCertificateNote),
        ]
        if let unknown = rules.unknown,
            rules.winningCell
                == .object(["layer": .number(Double(layer)), "alpha": .number(alpha)])
        {
            stamp["answersUnknown"] = .object([
                "winningCell": .bool(unknown.winning), "baseline": .bool(unknown.baseline),
            ])
            stamp["answersUnknownNote"] = .string(
                answersUnknownNote(
                    winning: unknown.winning, baseline: unknown.baseline, accepted: true))
        }
        return stamp
    }

    /// Whether a manifest snapshot declares reasoning, by the engine's
    /// reading (`prompt_render.read_reasoning_effort`): a non-off
    /// `reasoningEffort` of any spelling, else the legacy boolean.
    static func snapshotReasons(_ snapshot: [String: JSONValue]) -> Bool {
        switch snapshot["reasoningEffort"] {
        case nil, .null?, .string("off")?:
            return snapshot["qwenThinkingEnabled"].map(pythonTruthy) ?? false
        default:
            return true
        }
    }

    /// Python's `bool(value)` for a JSON value.
    private static func pythonTruthy(_ value: JSONValue) -> Bool {
        switch value {
        case .null: return false
        case .bool(let flag): return flag
        case .number(let number): return number != 0
        case .string(let text): return !text.isEmpty
        case .array(let items): return !items.isEmpty
        case .object(let fields): return !fields.isEmpty
        }
    }

    /// The sentence for answers that could not be established. Python twin:
    /// `sweep_selection.answers_unknown_note`.
    static func answersUnknownNote(winning: Bool, baseline: Bool, accepted: Bool = false)
        -> String
    {
        let which = [("the winning cell", winning), ("the baseline", baseline)]
            .filter(\.1).map(\.0).joined(separator: " and ")
        let found = "Whether \(which) wrote an answer in each development generation could "
            + "not be established: the engine that generated them did not record it, and the "
            + "retained text does not settle it."
        if accepted { return found + " A person accepted the cell by promoting it explicitly." }
        return found + " The recommendation is kept for inspection and is not promoted by "
            + "the criterion; a person may accept the cell by promoting it explicitly with a "
            + "reason."
    }

    /// What a promoted agent's certificate carries when its sweep was
    /// continued under settings other than its study's: the sweep's drift
    /// entries, and their note with the level the agent took. nil when the
    /// sweep records none. Server twin: `promote._stamp_promotion_drift`.
    static func promotionDrift(
        sweepRun: String?, sweptEffort: ReasoningEffort?
    ) -> (entries: JSONValue, note: String)? {
        guard let sweepRun, !sweepRun.isEmpty else { return nil }
        let entries = sweepRunGenerationDrift(
            ExperimentStore.runsDirectory.appending(component: sweepRun))
        guard let note = SweepGenerationDrift.note(entries) else { return nil }
        return (
            // Only the entries every reader here saw, as the Python engine
            // copies them.
            SweepGenerationDrift.readableRecord(entries),
            note + SweepGenerationDrift.certificateTail(entries, sweptEffort: sweptEffort)
        )
    }

    /// `experiment promote` as the request was made, with `agentName`: the
    /// cell and its reason on this command line. This command line cannot
    /// pin a promotion to a sweep run (the app and pipeline pin it), so a
    /// pinned request is spelled for the Python engine's command line, which
    /// takes the pins as `--sweep-run` and `--expect-*` flags. Server twin:
    /// `promote._promote_command`.
    static func promoteCommand(
        _ experiment: String, _ concept: String, agentName: String,
        cell: (layer: Int, alpha: Double)?, overrideReason: String?, pins: Pins?
    ) -> String {
        var words = ["experiment", "promote", experiment, concept, "--agent-name", agentName]
        if let cell {
            words += ["--cell", "\(cell.layer):\(cell.alpha)"]
            if let overrideReason, !overrideReason.isEmpty { words += ["--reason", overrideReason] }
        }
        func spelled(_ words: [String]) -> String {
            words.map(WorkspaceHousekeepingCLI.shellQuoted).joined(separator: " ")
        }
        guard let pins else { return spelled([ExperimentCLIHelp.program] + words) }
        words += ["--sweep-run", pins.sweepRun]
        if let wanted = pins.winningCell {
            words += ["--expect-cell", "\(wanted.layer):\(wanted.alpha)"]
        }
        if let artifact = pins.vectorArtifactID { words += ["--expect-artifact", artifact] }
        if let bytes = pins.vectorArtifactHash { words += ["--expect-artifact-hash", bytes] }
        if let epoch = pins.experimentHash { words += ["--expect-epoch", epoch] }
        return "this command line cannot pin a promotion to a sweep run; the Python "
            + "engine's command line can, in this workspace: "
            + spelled(["steerlab-server"] + words) + " --root <workspace>"
    }

    /// Deterministic identity of a promotion REQUEST — the idempotency key.
    ///
    /// Built from the same canonical JSON as the server's
    /// `promote.promotion_key`, so the two engines agree on when two
    /// promotions are the same promotion. Deliberately EXCLUDES the
    /// timestamp: a retry is the same promotion even though it happens later.
    public static func promotionKey(
        experiment: String,
        experimentHash: String,
        concept: String,
        sweepRun: String?,
        layer: Int,
        alpha: Double,
        vectorArtifactID: String,
        promotedBy: String,
        agentName: String,
        vectorArtifactHash: String? = nil
    ) -> String {
        // Hand-built canonical form: key order fixed, separators compact, to
        // match Python's json.dumps(sort_keys=True, separators=(",", ":"),
        // ensure_ascii=False) — the recipe-identity house convention.
        // String escaping goes through `RecipeIdentity.jsonString` (raw
        // UTF-8, control characters escaped) rather than a local helper: a
        // local quote() that escaped only backslash and double-quote agreed
        // with Python on ASCII and silently diverged the moment a concept
        // or agent name carried an accent, defeating the "an imported
        // server agent is not re-minted" idempotency guarantee (2026-07-27,
        // the row-hash escaping lesson repeated).
        func quote(_ value: String) -> String {
            RecipeIdentity.jsonString(value)
        }
        let canonical = [
            "\"agentName\":\(quote(agentName))",
            "\"concept\":\(quote(concept))",
            "\"experiment\":\(quote(experiment))",
            "\"experimentHash\":\(quote(experimentHash))",
            "\"promotedBy\":\(quote(promotedBy))",
            "\"sweepRun\":\(sweepRun.map(quote) ?? "null")",
            "\"vectorArtifactHash\":\(vectorArtifactHash.map(quote) ?? "null")",
            "\"vectorArtifactID\":\(quote(vectorArtifactID))",
            "\"winningCell\":{\"alpha\":\(canonicalNumber(alpha)),"
                + "\"layer\":\(layer)}",
        ].joined(separator: ",")
        return ExperimentStore.sha256Hex(Data(("{" + canonical + "}").utf8))
    }

    /// Shortest round-trip decimal, matching Python's `repr`/`json.dumps`.
    ///
    /// Both languages emit the shortest representation that round-trips, so
    /// the two engines agree on the canonical form and therefore on the
    /// promotion key — which matters because a server-minted agent imported
    /// onto the Mac must not be re-minted as a duplicate by a Swift promote
    /// of the same request. `PromotionKeyParityTests` pins representative
    /// alphas against the strings the Python twin produces.
    static func canonicalNumber(_ value: Double) -> String {
        "\(value)"
    }

    /// SHA-256 over the artifact's tensor bytes — WHICH bytes were injected,
    /// not merely which recipe they claim. Nil when unreadable (an artifact
    /// that cannot be read will fail later, loudly, at load).
    static func artifactContentHash(_ artifact: VectorArtifact) -> String? {
        let url = artifact.directory
            .appending(component: "\(artifact.name).safetensors")
        guard let data = try? Data(contentsOf: url, options: .mappedIfSafe)
        else { return nil }
        return ExperimentStore.sha256Hex(data)
    }

    /// The certificate's MIRRORED-POLE inheritance (cross-engine contract;
    /// server twin: `promote._pole_provenance`). Nil unless the promotion's
    /// evidence carries a machine-readable swap claim, from one of two
    /// provable places, in order:
    ///
    /// 1. The MATCHED artifact's own sidecar declares
    ///    `polesSwappedFromSource` — the injected bytes are a minted mirror
    ///    (`PoleMirror`), and the same sidecar the rest of the certificate
    ///    already trusts names the source pole in `negatedFrom`.
    /// 2. The manifest's artifact pin declares it (`attachArtifactPin`'s
    ///    mirror linkage): the pin's own facts (`polesSwappedFromSource`,
    ///    `sourceStimulusSetHash`) are the study's hash-checked claim and
    ///    inherit directly; the source CONCEPT and TENSOR hash live in the
    ///    pinned artifact's sidecar, which is read here only after its bytes
    ///    re-verify against the pin's `sha256SidecarHash` — a missing or
    ///    drifted sidecar downgrades to the pin's facts, loudly, rather than
    ///    inheriting unverifiable claims or refusing a promotion the pin
    ///    itself supports.
    ///
    /// Deliberately NOT inherited: a fresh extraction over role-swapped
    /// stimulus files. It is tensor-identical to a minted mirror, but the
    /// swap is recorded nowhere the pins can prove (PROVENANCE.md is prose,
    /// and names are not evidence), so the honest certificate stays silent —
    /// mint the mirror (`vectors mirror-poles`) or attach the minted
    /// artifact to make the claim provable.
    static func poleProvenance(
        ref: ExperimentManifest.ConceptRef,
        matchedSidecar sidecar: SteeringVectorSidecar,
        log: (String) -> Void
    ) -> ModelVariantArtifact.Promotion.PoleProvenance? {
        if sidecar.polesSwappedFromSource == true {
            return .init(
                polesSwappedFromSource: true,
                sourceConcept: sidecar.negatedFrom?.concept,
                // The qualified hash the mirror carries VERBATIM — the
                // SOURCE concept's order-sensitive stimulus hash.
                sourceStimulusSetHash: sidecar.stimulusSetHash,
                sourceTensorHash: sidecar.negatedFrom?.sha256TensorHash)
        }
        guard let pin = ref.vectorArtifact, pin.polesSwappedFromSource == true
        else { return nil }
        var record = ModelVariantArtifact.Promotion.PoleProvenance(
            polesSwappedFromSource: true,
            sourceStimulusSetHash: pin.sourceStimulusSetHash)
        let sidecarURL = ArtifactIdentity.resolve(pin.path)
            .appendingPathExtension("json")
        if let bytes = try? Data(contentsOf: sidecarURL),
            ExperimentStore.sha256Hex(bytes) == pin.sha256SidecarHash
        {
            // RAW decoded JSON, not `SteeringVectorSidecar` — the same rule
            // `PoleMirror.mirroredSidecar` follows, and the Python twin's
            // shape: the verified claim lives in `negatedFrom`, and a
            // hash-verified sidecar carrying blocks this engine does not
            // model must still surrender it.
            let pinned = try? JSONDecoder().decode(
                [String: SidecarJSON].self, from: bytes)
            if case .object(let negated)? = pinned?["negatedFrom"] {
                record.sourceConcept = PoleMirror.stringValue(
                    negated["concept"])
                record.sourceTensorHash = PoleMirror.stringValue(
                    negated["sha256TensorHash"])
            }
            if record.sourceStimulusSetHash == nil {
                record.sourceStimulusSetHash = PoleMirror.stringValue(
                    pinned?["stimulusSetHash"])
            }
        } else {
            log(
                "⚠︎ promote '\(ref.name)': the pinned mirrored artifact's "
                    + "sidecar at \(pin.path).json is missing or no longer "
                    + "hashes \(pin.sha256SidecarHash.prefix(12))… — the "
                    + "certificate carries the manifest pin's facts only")
        }
        return record
    }

    /// Evidence that a sweep RAN for this concept — the manual-override gate,
    /// and the criterion path's fallback when the manifest was frozen at
    /// sweep time (no stamped `-recommended` condition exists).
    /// The newest sweep run directory (via `SweepRunCatalog` discovery, so
    /// the matching/ordering rule is the Optimizations surface's rule) whose
    /// `recommendations.json` carries an entry for the concept: either full
    /// selection provenance or the failure message the sweep recorded.
    /// The `<concept>-recommended` condition's named sweep run must carry
    /// the final completion marker (`recommendations.json`) and a
    /// recommendation matching the condition's cell — a condition is a
    /// PROJECTION of a run, never evidence in itself — and the RUN's entry
    /// is returned as the certificate source, so drifted or edited manifest
    /// provenance can never certify inaccurate claims (rounds 3–4).
    /// FAIL-CLOSED: no stamped sweepRun refuses; the run name must be a
    /// plain basename. Server twin: `_condition_run_evidence`; refusal
    /// strings are the cross-engine contract.
    static func conditionRunEvidence(
        concept: String,
        selection: ExperimentManifest.SelectionProvenance?,
        layer: Int, alpha: Double,
        // WP0 step 7: carried only so the typed refusals below can name a
        // RUNNABLE repair. Nothing else reads it, and no refusal prose
        // changed — the cross-engine refusal strings are unaffected.
        experimentName: String = "<name>",
        log: (String) -> Void
    ) throws -> (provenance: ExperimentManifest.SelectionProvenance, judged: JudgedEntry?) {
        guard let stamped = selection, !stamped.sweepRun.isEmpty else {
            throw ExperimentError.refusing(
                .promotionEvidence,
                "promote: condition '\(concept)-recommended' carries "
                    + "no sweepRun stamp — hand-written or legacy provenance "
                    + "is not criterion evidence; re-run the sweep (which "
                    + "stamps it), or promote with an explicit cell override "
                    + "(stamped manualOverride)",
                repair: Self.sweepThenPromoteRepair(experimentName, concept))
        }
        let sweepRun = stamped.sweepRun
        try Self.requirePlainRunName(
            sweepRun, source: "condition '\(concept)-recommended'")
        let runDirectory = ExperimentStore.runsDirectory
            .appending(component: sweepRun)
        var isDirectory: ObjCBool = false
        guard
            FileManager.default.fileExists(
                atPath: runDirectory.path, isDirectory: &isDirectory),
            isDirectory.boolValue
        else {
            throw ExperimentError.refusing(
                .promotionEvidence,
                "promote: condition '\(concept)-recommended' names "
                    + "sweep run '\(sweepRun)' which is not in runs/ — fetch "
                    + "the sweep's results (a bundle-submitted sweep returns "
                    + "them in its results tarball) or re-run the sweep "
                    + "before promoting",
                repair: Self.sweepThenPromoteRepair(experimentName, concept))
        }
        let markerURL = runDirectory.appending(
            component: "recommendations.json")
        guard
            let data = try? Data(contentsOf: markerURL),
            let recommendations = try? SweepRunCatalog.parseRecommendations(data)
        else {
            throw ExperimentError.refusing(
                .promotionEvidence,
                "promote: sweep run '\(sweepRun)' has no readable "
                    + "recommendations.json — that sweep never completed, so "
                    + "condition '\(concept)-recommended' is a projection "
                    + "without evidence; re-run the sweep",
                repair: Self.sweepThenPromoteRepair(experimentName, concept))
        }
        // A deferred sweep's entry says "awaiting judgment": the evidence is
        // the judgment run that completed it.
        var entry = recommendations[concept]
        var judged: JudgedEntry?
        if let own = entry, Self.isAwaitingJudgment(own) {
            if case .none = Self.completedJudgment(
                experiment: experimentName, concept: concept, sweepRun: sweepRun),
                let claimed = Self.claimedJudgmentRun(
                    experiment: experimentName, concept: concept, sweepRun: sweepRun)
            {
                // Completed elsewhere: its own projection changed the draft
                // since the sweep, so completing here again would be refused.
                throw ExperimentError.refusing(
                    .promotionEvidence,
                    "promote: condition '\(concept)-recommended' comes from judgment run "
                        + "'\(claimed)', which completed sweep run '\(sweepRun)' and is not "
                        + "in this workspace's runs/ folder, so its recommendation cannot "
                        + "be checked",
                    repair: "copy the folder runs/\(claimed) from the workspace where the "
                        + "sweep was judged into this workspace's runs/ folder, and promote "
                        + "again; or sweep again, then promote from the new run")
            }
            let settled = try Self.settledEntry(
                experiment: experimentName, concept: concept, sweepRun: sweepRun,
                entry: own, byHand: false, pinned: false)
            entry = settled.entry
            judged = settled.judged
        }
        guard case .selected(let provenance)? = entry
        else {
            throw ExperimentError.refusing(
                .promotionEvidence,
                "promote: sweep run '\(sweepRun)' carries no "
                    + "successful recommendation for '\(concept)' — "
                    + "condition '\(concept)-recommended' does not match its "
                    + "own evidence; re-run the sweep",
                repair: Self.sweepThenPromoteRepair(experimentName, concept))
        }
        guard
            provenance.winningCell.layer == layer,
            abs(provenance.winningCell.alpha - alpha) <= 1e-12
        else {
            throw ExperimentError.refusing(
                .promotionEvidence,
                "promote: sweep run '\(sweepRun)' recommends "
                    + "L\(provenance.winningCell.layer) "
                    + "α\(provenance.winningCell.alpha) for '\(concept)' but "
                    + "condition '\(concept)-recommended' pins L\(layer) "
                    + "α\(alpha) — the manifest condition is stale; re-run "
                    + "the sweep or promote with an explicit cell override",
                repair: Self.sweepThenPromoteRepair(experimentName, concept))
        }
        try Self.requireEntryNamesItsRun(
            provenance, sweepRun: sweepRun, concept: concept)
        if stamped != provenance {
            // Same cell, drifted provenance: not a refusal — the identity
            // check passed — but the certificate copies the RUN's block,
            // and the drift deserves a loud line.
            log("⚠︎ condition '\(concept)-recommended' stamped provenance "
                + "differs from sweep run '\(sweepRun)' — the run's "
                + "recommendation is the certificate source")
        }
        return (provenance, judged)
    }

    /// Whether `sweepRun` is a plain folder name (`requirePlainRunName`,
    /// asked where a refusal would be the wrong answer).
    static func isPlainRunName(_ sweepRun: String) -> Bool {
        (try? requirePlainRunName(sweepRun, source: "")) != nil
    }

    /// EVERY path that appends a caller- or manifest-provided sweep-run
    /// name onto runs/ funnels through here (round 5, P1: the condition
    /// path validated, but the pinned contract appended a raw value). A
    /// run name is a plain directory basename — never a path. Server
    /// twin: `_require_plain_run_name`.
    /// THE repair for a promotion with no usable sweep evidence (WP0 step 7).
    ///
    /// `promote` refuses in nine shapes — no recommendation, an unreadable
    /// sweep run, a stale pinned cell, an epoch mismatch — and every one of
    /// them is repaired by the same two commands. Dry run #1 hit this refusal
    /// as `failed/70` with "read the reason and repair the named input", which
    /// is true and useless: the reason names a sweep the agent has no reason to
    /// believe it can run.
    static func sweepThenPromoteRepair(_ experiment: String, _ concept: String) -> String {
        "steerlab-cli experiment sweep \(experiment) && "
            + "steerlab-cli experiment promote \(experiment) \(concept)"
    }

    /// The repair when the vector artifact the promotion would mint FROM is
    /// missing or hashes differently than its pin claims.
    static func extractThenPromoteRepair(
        _ experiment: String, _ concept: String
    ) -> String {
        "steerlab-cli experiment extract \(experiment) && "
            + "steerlab-cli experiment sweep \(experiment) && "
            + "steerlab-cli experiment promote \(experiment) \(concept)"
    }

    static func requirePlainRunName(
        _ sweepRun: String, source: String
    ) throws {
        guard !sweepRun.isEmpty else {
            throw ExperimentError.refusing(
                .promotionEvidence,
                "promote: \(source) carries no sweep run name",
                repair: Self.sweepThenPromoteRepair("<name>", "<concept>"))
        }
        if sweepRun.contains("/") || sweepRun.contains("\\")
            || sweepRun == "." || sweepRun == ".."
        {
            throw ExperimentError.refusing(
                .promotionEvidence,
                "promote: \(source) names sweep run '\(sweepRun)', "
                    + "which is not a plain run name — refusing to read "
                    + "outside runs/",
                repair: Self.sweepThenPromoteRepair("<name>", "<concept>"))
        }
    }

    /// Self-identity (round 5, P2): the recommendation read from directory
    /// `sweepRun` must STAMP that same run — an entry claiming another run
    /// means the directory was copied or its recommendations.json edited,
    /// and a certificate naming run B from bytes read under run A is
    /// exactly the provenance corruption the gate exists to stop. Server
    /// twin: `_require_entry_names_its_run`.
    static func requireEntryNamesItsRun(
        _ provenance: ExperimentManifest.SelectionProvenance,
        sweepRun: String, concept: String
    ) throws {
        guard provenance.sweepRun == sweepRun else {
            throw ExperimentError.refusing(
                .promotionEvidence,
                "promote: sweep run '\(sweepRun)' carries a "
                    + "recommendation for '\(concept)' stamped for run "
                    + "'\(provenance.sweepRun)' — the directory's evidence "
                    + "does not name itself (copied or edited run?); not "
                    + "promotable evidence",
                repair: Self.sweepThenPromoteRepair("<name>", concept))
        }
    }

    static func newestSweepEvidence(
        experiment: String, concept: String
    ) throws -> (runName: String, recommendation: SweepRunCatalog.Recommendation)? {
        let directories = SweepRunCatalog.sweepRunDirectories(experiment: experiment)
        for directory in directories.reversed() {
            guard
                let run = try? SweepRunCatalog.load(directory: directory),
                let recommendation = run.recommendations[concept]
            else { continue }
            // Self-identity applies to the AMBIENT fallback too (review
            // 2026-08-03 round 6, P1): a directory whose entry stamps
            // another run refuses LOUDLY — silently skipping to an older
            // run would promote from different evidence while hiding the
            // corruption. Failure entries carry no stamp to check.
            if case .selected(let provenance) = recommendation {
                try Self.requireEntryNamesItsRun(
                    provenance, sweepRun: run.runName, concept: concept)
            }
            return (run.runName, recommendation)
        }
        return nil
    }

    /// One source's two hashes, as a refusal names them.
    private static func sourceText(tensor: String?, sidecar: String?) -> String {
        "tensor \(RecipeIdentity.display(tensor)), sidecar \(RecipeIdentity.display(sidecar))"
    }

    /// The `matches` made from the artifact `ref` is pinned to.
    ///
    /// Each run's copy of a pinned artifact records what it was copied from
    /// (`pinnedFrom`), and two studies may pin one concept name to different
    /// artifacts: only a copy that records BOTH hashes of this study's pin is
    /// this study's vector. A copy that records no source is never chosen
    /// among others; alone, or named by the caller, it passes when its
    /// tensors are the pinned source's own (`unequalToThePinnedSource`).
    /// Empty only when `matches` is; otherwise a refusal says why none may be
    /// used. Server twin: `promote._of_the_pinned_source`.
    static func ofThePinnedSource(
        ref: ExperimentManifest.ConceptRef, matches: [VectorArtifact],
        experimentName: String, named: String?
    ) throws -> [VectorArtifact] {
        let wanted = named.map { ArtifactIdentity.canonical($0) }
        let candidates = matches
            .filter { wanted == nil || ArtifactIdentity.canonical($0.id) == wanted }
            .sorted { $0.directory.lastPathComponent < $1.directory.lastPathComponent }
        guard !candidates.isEmpty else { return [] }
        let pin = ref.vectorArtifact
        var ours: [VectorArtifact] = []
        var unsourced: [VectorArtifact] = []
        var others: [(id: String, source: String)] = []
        for artifact in candidates {
            let url = artifact.directory.appending(component: "\(artifact.name).json")
            var tensor: String?
            var sidecar: String?
            if let data = try? Data(contentsOf: url),
                case .object(let card)? = try? JSONDecoder().decode(JSONValue.self, from: data),
                case .object(let source)? = card["pinnedFrom"]
            {
                if case .string(let value)? = source["sha256TensorHash"] { tensor = value }
                if case .string(let value)? = source["sha256SidecarHash"] { sidecar = value }
            }
            if (tensor ?? "").isEmpty || (sidecar ?? "").isEmpty {
                unsourced.append(artifact)
            } else if tensor == pin?.sha256TensorHash, sidecar == pin?.sha256SidecarHash {
                ours.append(artifact)
            } else {
                others.append((
                    ArtifactIdentity.workspaceRelative(artifact.id),
                    sourceText(tensor: tensor, sidecar: sidecar)))
            }
        }
        if !ours.isEmpty { return ours }
        var reasons = others.suffix(5).map {
            "vector artifact '\($0.id)' was copied from another source (\($0.source))"
        }
        if unsourced.count == 1 {
            guard let problem = unequalToThePinnedSource(pin, unsourced[0]) else {
                return unsourced
            }
            reasons.append(
                "vector artifact '\(ArtifactIdentity.workspaceRelative(unsourced[0].id))' does "
                    + "not record which vector it was copied from, and \(problem)")
        } else if !unsourced.isEmpty {
            reasons.append(
                "\(unsourced.count) vector artifacts do not record which vector they were "
                    + "copied from: "
                    + unsourced.suffix(5).map {
                        "'\(ArtifactIdentity.workspaceRelative($0.id))'"
                    }.joined(separator: ", "))
        }
        // Only the server engine extracts a pinned concept: the repair is its.
        throw ExperimentError.refusing(
            .artifactPin,
            "promote: '\(ref.name)' is pinned to one vector artifact ("
                + sourceText(tensor: pin?.sha256TensorHash, sidecar: pin?.sha256SidecarHash)
                + "), and "
                + (named != nil
                    ? "the artifact named is not a copy of it: "
                    : "no extracted copy of it was found: ")
                + reasons.joined(separator: "; "),
            repair: "extract the study again on the server engine, which writes a copy that "
                + "records its source: steerlab-server experiment extract \(experimentName). "
                + "Then promote again" + (named != nil ? ", naming that copy" : ""))
    }

    /// nil when `artifact` holds the tensors and the residual norms of the
    /// source `pin` names, read from disk; else what is wrong. The source
    /// must itself still be the pinned one: its tensor file is checked
    /// against the pin first. Server twin:
    /// `promote._equal_to_the_pinned_source`.
    private static func unequalToThePinnedSource(
        _ pin: ExperimentManifest.ConceptRef.VectorArtifactPin?, _ artifact: VectorArtifact
    ) -> String? {
        let unchecked = "the check against the pinned source could not be made: "
        let path = pin?.path ?? ""
        let locator = ArtifactIdentity.resolve(path)
        let directory = locator.deletingLastPathComponent()
        let name = locator.lastPathComponent
        guard !path.isEmpty,
            let bytes = try? Data(
                contentsOf: directory.appending(component: "\(name).safetensors"))
        else { return unchecked + "'\(path)' is not in this workspace" }
        guard
            ExperimentStore.sha256Hex(bytes) == pin?.sha256TensorHash
        else { return unchecked + "'\(path)' is no longer the tensors the study pinned" }
        guard let source = try? SteeringVectorStore.load(from: directory, name: name),
            let copy = try? SteeringVectorStore.load(
                from: artifact.directory, name: artifact.name)
        else { return unchecked + "the tensors could not be read" }
        guard source.vectors.perLayer == copy.vectors.perLayer else {
            return "its tensors are not the pinned source's"
        }
        guard
            (source.sidecar.residualNormPerLayer ?? [])
                == (copy.sidecar.residualNormPerLayer ?? [])
        else { return "its residual norms are not the pinned source's" }
        return nil
    }

    /// `since`, once the vector this promotion would carry has been held to the
    /// one the sweep scored, and the note where it could not be.
    ///
    /// The recipe can be the sweep's, or not known to be another, and the
    /// vector another copy, where the sweep's own is not usable here. Its
    /// numbers decide: a difference between two vectors that can be read
    /// outranks a model revision that cannot be told. Where it cannot be told
    /// and the sweep's own vector is taken, there is nothing to add. That
    /// nothing matches is reported where the promotion itself asks. Server
    /// twin: `promote._checked_against_the_scored`.
    private static func checkedAgainstTheScored(
        _ since: RecipeSinceSweep.Comparison, manifest: ExperimentManifest,
        ref: ExperimentManifest.ConceptRef, experimentName: String,
        named: String?, sweepRun: String?
    ) -> (RecipeSinceSweep.Comparison, String?) {
        if case .different = since { return (since, nil) }
        guard let sweepRun, isPlainRunName(sweepRun), ref.options.method != .pinnedArtifact,
            let chosen = try? matchingVectorArtifact(
                manifest: manifest, ref: ref, experimentName: experimentName,
                pinnedArtifactID: named, sweepRun: sweepRun, since: since).artifact
        else { return (since, nil) }
        if case .cannotTell = since, chosen.directory.lastPathComponent == sweepRun {
            return (since, nil)
        }
        return RecipeSinceSweep.heldToTheScored(
            since, ref.name, sweepRun: sweepRun, artifact: chosen)
    }

    /// The vector the sweep run `sweepRun` scored, and the identity it
    /// carries, for a concept whose recipe builds its direction; else nil.
    ///
    /// The newest of several copies of one recipe is not always the one the
    /// sweep scored: a branch can have moved between them. `since` is what
    /// `RecipeSinceSweep.compare` answered. `.same` makes the sweep's own
    /// vector the study's, also where the two spell the model revision
    /// differently (a sweep on `main`, then the commit it was). `.cannotTell`
    /// prefers it to another copy, and then says the identity it has, not the
    /// study's. Server twin: `promote._the_sweeps_own`.
    private static func theSweepsOwn(
        ref: ExperimentManifest.ConceptRef, required: RecipeIdentity.Components,
        matches: [VectorArtifact], considered: [VectorArtifact],
        sweepRun: String?, since: RecipeSinceSweep.Comparison?
    ) -> (artifact: VectorArtifact, recipeIdentityHash: String)? {
        let same: Bool
        switch since {
        case .same?: same = true
        case .cannotTell?: same = false
        default: return nil
        }
        guard
            let own = considered.first(where: {
                $0.directory.lastPathComponent == sweepRun && $0.name == ref.name
            })
        else { return nil }
        if matches.contains(where: { $0.id == own.id }) {
            return (own, RecipeIdentity.hash(required))
        }
        guard let recorded = RecipeIdentity.candidate(sidecar: own.sidecar).components else {
            return nil
        }
        var (a, b) = (required, recorded)
        a.revision = nil
        b.revision = nil
        guard RecipeIdentity.diffFields(manifest: a, artifact: b).isEmpty else { return nil }
        let hash = RecipeIdentity.hash(recorded)
        guard (own.sidecar.recipeIdentityHash ?? hash) == hash else { return nil }
        if same { return (own, RecipeIdentity.hash(required)) }
        return matches.isEmpty ? nil : (own, hash)
    }

    /// Newest persisted vector artifact matching the experiment's FULL
    /// recipe identity (`RecipeIdentity` — the pinned cross-engine canonical
    /// form covering concept, model, revision, method, stimulus hash,
    /// reading position, neutral projection, norm denominator + corpus hash,
    /// and the complete grand-mean population).
    ///
    /// Match order per candidate: (a) the artifact's stamped
    /// `recipeIdentityHash` when present; else (b) the identity computed
    /// from its sidecar fields when ALL of them are provable; else (c) the
    /// artifact is refused with the exact missing fields named — never a
    /// silent fallback to a partial-field match. Substrate stays OUTSIDE the
    /// identity hash but remains its own criterion, exactly as before: a
    /// foreign-substrate artifact never matches, an unstamped-legacy one may.
    ///
    /// For a concept pinned to an artifact the identity says only that it is
    /// pinned, not to what. Its candidates must also record the pin's own
    /// source (`ofThePinnedSource`), and the copy inside `sweepRun`, the run
    /// the promotion rests on, is preferred to a newer one. For every other
    /// concept that copy is taken as `theSweepsOwn` says, given what the
    /// comparison with the sweep answered (`since`).
    static func matchingVectorArtifact(
        manifest: ExperimentManifest, ref: ExperimentManifest.ConceptRef,
        experimentName: String,
        pinnedArtifactID: String? = nil, sweepRun: String? = nil,
        since: RecipeSinceSweep.Comparison? = nil
    ) throws -> (artifact: VectorArtifact, recipeIdentityHash: String) {
        let required = try RecipeIdentity.required(manifest: manifest, ref: ref)
        let requiredHash = RecipeIdentity.hash(required)

        var matches: [VectorArtifact] = []
        var considered: [VectorArtifact] = []  // every candidate, whatever its identity
        var unprovable: [(id: String, missing: [String])] = []
        // Per-candidate ACTIONABLE refusal detail: (artifact id, the
        // differing canonical fields with both values) — never a bare
        // "different identity" counter (the 2026-07-14 lesson: an opaque
        // refusal hid a one-field revision mismatch).
        var different: [(id: String, fields: String)] = []
        func noteDifferent(
            _ artifact: VectorArtifact, stamped: String?
        ) {
            let candidate = RecipeIdentity.candidate(sidecar: artifact.sidecar)
            let diffs = candidate.components.map {
                RecipeIdentity.diffFields(manifest: required, artifact: $0)
            } ?? []
            if !diffs.isEmpty {
                different.append((artifact.id, diffs.joined(separator: ", ")))
            } else if let stamped, candidate.components != nil {
                // The recorded fields hash to the required identity but the
                // stamp disagrees: a stale/corrupt stamp, and the stamp is
                // authoritative.
                different.append((
                    artifact.id,
                    "stamped recipeIdentityHash \(stamped.prefix(12))… "
                        + "contradicts its own recorded fields — re-extract "
                        + "to restamp"))
            } else {
                different.append((
                    artifact.id,
                    "stamped recipeIdentityHash \(stamped?.prefix(12) ?? "?")… "
                        + "≠ required \(requiredHash.prefix(12))… and the "
                        + "recorded fields cannot be independently read"))
            }
        }
        for artifact in VectorCatalog.scan() {
            let sidecar = artifact.sidecar
            guard sidecar.concept == ref.name,
                sidecar.modelID == manifest.modelID
            else { continue }
            // Keyed on the WORKSPACE's compute substrate, not this engine's
            // constant. A cluster workspace's vectors are extracted on the
            // cluster; treating them as foreign made every artifact in such a
            // workspace invisible to promotion (2026-07-26).
            if let substrate = sidecar.substrate,
                substrate != ExperimentStore.computeSubstrate
            {
                continue
            }
            considered.append(artifact)
            if let stamped = sidecar.recipeIdentityHash {
                if stamped == requiredHash {
                    matches.append(artifact)
                } else {
                    noteDifferent(artifact, stamped: stamped)
                }
                continue
            }
            let candidate = RecipeIdentity.candidate(sidecar: sidecar)
            if let components = candidate.components {
                if RecipeIdentity.hash(components) == requiredHash {
                    matches.append(artifact)
                } else {
                    noteDifferent(artifact, stamped: nil)
                }
            } else {
                unprovable.append((artifact.id, candidate.missingFields))
            }
        }

        if ref.options.method == .pinnedArtifact {
            matches = try Self.ofThePinnedSource(
                ref: ref, matches: matches, experimentName: experimentName,
                named: pinnedArtifactID)
            let own = matches.filter { $0.directory.lastPathComponent == sweepRun }
            if pinnedArtifactID == nil, !own.isEmpty { matches = own }
        }

        // A PINNED artifact is selected by identity, never by recency.
        // Pinning chooses WHICH artifact; it does not waive WHETHER it
        // matches the recipe — a pinned artifact that failed the identity
        // check above is absent from `matches` and refuses below.
        if let pinnedArtifactID {
            let wanted = ArtifactIdentity.canonical(pinnedArtifactID)
            if let pinned = matches.first(
                where: { ArtifactIdentity.canonical($0.id) == wanted })
            {
                return (pinned, requiredHash)
            }
            throw ExperimentError.refusing(
                .artifactPin,
                "promote: the pinned contract names vector artifact "
                    + "'\(pinnedArtifactID)' for '\(ref.name)', but no "
                    + "artifact at that path matches this experiment's recipe "
                    + "identity (\(requiredHash.prefix(12))…) on this "
                    + "substrate — it was moved, re-extracted under different "
                    + "options, or never existed",
                repair: Self.extractThenPromoteRepair(experimentName, ref.name))
        }

        if ref.options.method != .pinnedArtifact,
            let own = theSweepsOwn(
                ref: ref, required: required, matches: matches, considered: considered,
                sweepRun: sweepRun, since: since)
        {
            return own
        }

        // Every match above carries the SAME identity hash, i.e. the same
        // recipe — so "newest wins" here is a freshness tie-break among
        // interchangeable artifacts, never a choice between different
        // recipes (those were counted, not ranked). Run directories are
        // timestamp-named: lexicographic order is creation order.
        if let newest = matches
            .sorted(by: { $0.directory.lastPathComponent < $1.directory.lastPathComponent })
            .last
        {
            return (newest, requiredHash)
        }

        var reason =
            "no extraction artifact for '\(ref.name)' matches this "
            + "experiment's full recipe (identity \(requiredHash.prefix(12))…, "
            + "model \(manifest.modelID), stimulus hash "
            + "\(ref.stimulusSetHash.prefix(12))…) on this substrate"
        var details: [String] = []
        let shown = 5  // keep the refusal readable in artifact-heavy workspaces
        for entry in different.prefix(shown) {
            details.append(
                "candidate '\(entry.id)' carries a DIFFERENT recipe identity "
                    + "(never matched by recency) — \(entry.fields)")
        }
        if different.count > shown {
            details.append(
                "… and \(different.count - shown) more candidate(s) with a "
                    + "different recipe identity")
        }
        for entry in unprovable {
            details.append(
                "artifact '\(entry.id)' cannot prove recipe fields "
                    + "[\(entry.missing.joined(separator: ", "))] — re-extract "
                    + "to stamp the full recipe")
        }
        if !details.isEmpty {
            reason += ": " + details.joined(separator: "; ")
        }
        reason += " — run 'experiment extract \(experimentName)' first"
        throw ExperimentError.refusing(
            .artifactPin, reason,
            repair: Self.extractThenPromoteRepair(experimentName, ref.name))
    }
}
