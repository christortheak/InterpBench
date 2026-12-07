import Foundation

/// The loaded, derived view-state of one run directory for the Results
/// detail pane: records (including ChoiceRecords — A6), report, choice
/// matrix, arm aggregation, agreement, parse failures, completion,
/// classification (P4), analysis artifacts (A3), and the validation report
/// (A13). Loading is bounded: the generations read is capped (complete
/// lines only) and every artifact is optional — a run without one simply
/// has nil there.
extension RunResults {

    /// Byte cap for the generations.jsonl read. Categorical studies are far
    /// smaller than this; a multi-hundred-MB long-text run decodes its head
    /// and says so (`generationsTruncated`).
    public static let generationsByteLimit = 33_554_432
    /// Row cap for the summaries.csv semantic table.
    public static let summariesRowLimit = 300

    public struct SummariesTable: Sendable, Equatable {
        public var header: [String]
        public var rows: [[String]]
        public var truncated: Bool
    }

    public struct Model: Sendable, Equatable {
        public var runDirectory: URL

        // Raw layers.
        public var records: [Record] = []
        public var generationsTruncated = false
        public var skippedRecordLines = 0
        public var report: Report?
        public var summaries: SummariesTable?
        public var validationReport: ValidationReport?
        public var effectSizes: [EffectSizeRow]?
        /// What the effect rows' units were settled against
        /// (`RunResults.resolveUnits`): the analysis's stamped unit, and the
        /// items the run's records pair with the baseline. `effectUnitRecords`
        /// is nil when a stamp settled every row, or no records could be read.
        public var stampedUnit: String?
        public var effectUnitRecords: PairedItems?
        /// `choice-reread.json`: the analysis read every stored choice again
        /// with the current choice parser (`analyze --reread-choices`). Shown
        /// as stored; nil for every analysis that did not re-read.
        public var choiceReread: ChoiceReread.Stamp?
        /// Said when this analysis read an earlier or unfinished snapshot of
        /// its run (`SourceSnapshot`): its effects are not the run's as it
        /// stands. Nil when they are, when nothing says otherwise, or when
        /// the run's records could not be read to compare (`notCompared`).
        public var sourceSnapshotNotice: String?
        public var alienResiduals: [AlienResidualRow]?
        public var promotedMovers: PromotedMovers?
        public var cosineMatrix: CosineMatrix?
        /// Multi-agent panel-effect decomposition (A14) — present only when
        /// the run wrote panel-effects.csv (the server's multi-agent path).
        public var panelEffects: [PanelEffectRow]?
        /// Panel transcripts rebuilt from the per-turn records (C2). Empty on
        /// every non-panel run — built from generations.jsonl, never from
        /// transcript.md, so the measurement artifact stays the one source of
        /// truth.
        public var panelTranscripts: [PanelTranscript.Transcript] = []

        // Derived layers (P3).
        /// True when the run carries a manifest snapshot (`experiment.json`)
        /// — the classification header is only meaningful then (a toy run or
        /// library directory has no evidence status to misread).
        public var hasManifestSnapshot = false
        /// Per-condition intervention summary derived from the manifest
        /// snapshot ("fear L14 α0.8", "matched-norm random control", variant
        /// artifact names) — P3's "conditions and intervention summaries".
        public var conditionInterventions: [String: String] = [:]
        /// The run's snapshot is a study that measures the baseline agent
        /// alone (`ExperimentStore.isBaselineOnlyStudy`): its analysis has no
        /// effects by design, and the page says so rather than leaving the
        /// effects area blank.
        public var isBaselineOnlyStudy = false
        public var choiceMatrix = ChoiceMatrix(conditions: [], items: [])
        public var armSummaries: [ArmSummary] = []
        public var parseFailures: [ParseFailure] = []
        public var agreements: [Agreement] = []
        public var completion = Completion(
            completed: 0, planned: nil, perCondition: [])
        public var categoricalConditions: Set<String> = []
        public var classification = Classification(
            runClass: .draftPilot, epoch: .unknown,
            unpinnedResolvedRevision: nil)
        /// Which outcome leads this run's summary and which rule chose it
        /// (`HeadlineOutcome`): the outcome the study declared when the run
        /// has it, else the first by the default order. Chosen from the
        /// pooled effect rows and, for a local run, the evaluation report
        /// that judged the same source run. The rows themselves are never
        /// reordered — the charts and the header read this to decide what
        /// LEADS.
        public var headline = HeadlineOutcome.Selection.none

        /// The run carries any option-bearing item — in its decoded records
        /// OR stamped in its report's choice metrics — drives the
        /// categorical study view and the metric N/A rule.
        public var isCategorical: Bool { !categoricalConditions.isEmpty }
        public var hasGenerations: Bool { !records.isEmpty }
        public var hasAnalysisArtifacts: Bool {
            effectSizes != nil || alienResiduals != nil || promotedMovers != nil
        }
        /// An analysis of a baseline-only study: present, and without rows
        /// because there is nothing to compare.
        public var isBaselineOnlyAnalysis: Bool {
            isBaselineOnlyStudy && effectSizes?.isEmpty == true
        }

        /// What the page says in place of effects for such an analysis. The
        /// first sentence is the results page's and the export's, byte for
        /// byte (server twin: `results_export.BASELINE_ONLY_EFFECTS`).
        public static let baselineOnlyEffects =
            "Baseline only: this study measures the baseline agent alone, so it "
            + "has no comparison arm and its analysis has no effects. The "
            + "summary for each condition describes the baseline's responses."

        public init(runDirectory: URL) {
            self.runDirectory = runDirectory
        }

        /// The battery column's cell for one condition: the scored accuracy
        /// when the report has one; otherwise what the run's own files say —
        /// "not applicable", with the engines' sentence as help, when the
        /// report or the snapshot records why the battery was not applied,
        /// and "not recorded" when nothing does (an older run, a condition
        /// the battery skipped without a stated reason). Never a bare dash,
        /// which reads the same for every one of those cases.
        public func batteryCell(_ condition: String) -> BatteryCell {
            let summary = report?.conditions[condition]
            if let accuracy = summary?.capabilityBatteryAccuracy {
                let count = summary?.capabilityBatteryItemCount
                return BatteryCell(
                    text: String(format: "%.0f%%", accuracy * 100)
                        + (count.map { " of \($0)" } ?? ""),
                    help: nil)
            }
            let entry =
                report?.capabilityBatteryNotApplied.first { $0.condition == condition }
                ?? classification.batteryNotApplied.first { $0.condition == condition }
            if let entry {
                return BatteryCell(
                    text: "not applicable",
                    help: FreezePolicy.batteryNotAppliedSentence(entry))
            }
            return BatteryCell(
                text: "not recorded",
                help: "No capability battery reading was recorded for \(condition).")
        }
    }

    /// One battery-column cell: the text, and the sentence that explains a
    /// cell with no score (nil on a scored cell).
    public struct BatteryCell: Sendable, Equatable {
        public var text: String
        public var help: String?
    }

    // MARK: - One assembly pipeline (F9)

    /// Bounded raw artifact bytes of ONE run, wherever they came from
    /// (local disk heads or a remote server's bounded reads). Local `load`
    /// and the remote loader both fill this and go through the SAME
    /// `assemble` — the derivation tail (records → matrix → agreements →
    /// completion → effect-size lift → classification) cannot fork again.
    public struct ArtifactBytes: Sendable, Equatable {
        public var generationsText: String?
        public var generationsTruncated = false
        public var reportData: Data?
        public var summariesText: String?
        public var summariesTruncated = false
        public var validationReportData: Data?
        /// A validate run's `validation-evidence.json`. Read for one thing:
        /// the server writes its capability-battery rows here and not into
        /// its validation report, so this is where a server run's rows —
        /// scores, not-applicable rows, and error rows — come from.
        public var validationEvidenceData: Data?
        public var effectSizesText: String?
        public var alienResidualsText: String?
        public var promotedMoversData: Data?
        public var cosineMatrixText: String?
        public var panelEffectsText: String?
        public var snapshotData: Data?
        /// `unit-of-analysis.json`: the unit an analysis stamped for its
        /// pooled rows. Small, and read only to settle the effect rows' unit,
        /// so it takes no part in `isEmpty`.
        public var unitOfAnalysisData: Data?
        /// `choice-reread.json`: small, read only to say the analysis re-read
        /// the run's choices, so it takes no part in `isEmpty`.
        public var choiceRereadData: Data?
        /// The generations head of the run an analysis directory analyzed (it
        /// holds none of its own). Read only to settle the effect rows' unit,
        /// never shown, so it takes no part in `isEmpty`.
        public var analyzedRunGenerationsText: String?
        public var analyzedRunGenerationsTruncated = false
        /// `source-snapshot.json`, and (read locally only) the analyzed run
        /// as it stands: what the snapshot is compared with.
        public var sourceSnapshotData: Data?
        public var analyzedRunName: String?
        public var analyzedRunNow: SourceSnapshot.Description?
        public var analyzedRunContinued = false
        /// The directory's own `config.json`: its `substrate` and
        /// `appVersion` name the engine that wrote the effect table beside
        /// it, which settles how an unstamped row was paired
        /// (`RunResults.enginePairing`). Read only for that, so it takes no
        /// part in `isEmpty`.
        public var configData: Data?
        /// Whether an evaluation report (a judged outcome) exists for this
        /// run's source run. The local loader looks beside the run
        /// (`HeadlineOutcome.evaluationReport`); a remote reading cannot, and
        /// leaves it false. Not an artifact of the run itself, so it takes no
        /// part in `isEmpty`.
        public var hasEvaluationReport = false

        public init() {}

        public var isEmpty: Bool {
            generationsText == nil && reportData == nil && snapshotData == nil
                && summariesText == nil && validationReportData == nil
                && effectSizesText == nil && alienResidualsText == nil
                && promotedMoversData == nil && cosineMatrixText == nil
                && panelEffectsText == nil
        }

        /// The canonical run-file names the semantic model reads — the
        /// remote loader fetches exactly these (head-bounded) and routes
        /// the bytes here by name.
        public static let fileNames: Set<String> = [
            "generations.jsonl", "report.json", "experiment.json",
            "summaries.csv", "validation-report.json",
            "validation-evidence.json", "effect-sizes.csv",
            "alien-residuals.csv", "promoted-movers.json",
            "cosine-matrix.csv", "panel-effects.csv", "unit-of-analysis.json",
            "config.json",
            ChoiceReread.stampFile, SourceSnapshot.stampFile,
        ]

        /// Route one fetched file's bytes to its slot. `truncated` matters
        /// only for the line-oriented artifacts (a truncated JSON simply
        /// fails its decode, which is the honest outcome).
        public mutating func assign(name: String, data: Data, truncated: Bool = false) {
            switch name {
            case "generations.jsonl":
                generationsText = String(decoding: data, as: UTF8.self)
                generationsTruncated = truncated
            case "report.json":
                reportData = data
            case "experiment.json":
                snapshotData = data
            case "summaries.csv":
                summariesText = String(decoding: data, as: UTF8.self)
                summariesTruncated = truncated
            case "validation-report.json":
                validationReportData = data
            case "validation-evidence.json":
                validationEvidenceData = data
            case "effect-sizes.csv":
                effectSizesText = String(decoding: data, as: UTF8.self)
            case "alien-residuals.csv":
                alienResidualsText = String(decoding: data, as: UTF8.self)
            case "promoted-movers.json":
                promotedMoversData = data
            case "cosine-matrix.csv":
                cosineMatrixText = String(decoding: data, as: UTF8.self)
            case "panel-effects.csv":
                panelEffectsText = String(decoding: data, as: UTF8.self)
            case "unit-of-analysis.json":
                unitOfAnalysisData = data
            case "config.json":
                configData = data
            case ChoiceReread.stampFile:
                choiceRereadData = data
            case SourceSnapshot.stampFile:
                sourceSnapshotData = data
            default:
                break
            }
        }
    }

    /// The single parse+derive pipeline behind `load` and `remoteModel`.
    /// Only the classification CONTEXT differs by surface (local runs can
    /// compare against the live workspace manifest; remote browsing cannot)
    /// — everything else is byte-identical by construction.
    ///
    /// `effectUnitRecords` supplies the paired items the effect rows' units
    /// are settled against, and is asked only when a row needs them. A local
    /// run reads its records whole (or, for an analysis, its source run's);
    /// by default they are counted from the generations bytes in hand, which
    /// a remote preview holds only the head of.
    static func assemble(
        runDirectory: URL,
        artifacts: ArtifactBytes,
        effectUnitRecords: (() -> PairedItems?)? = nil,
        classify: (ManifestSnapshotReading?, [Record]) -> Classification
    ) -> Model {
        var model = Model(runDirectory: runDirectory)

        if let text = artifacts.generationsText {
            let parsed = records(fromJSONL: text)
            model.records = parsed.records
            model.skippedRecordLines = parsed.skippedLines
            model.generationsTruncated = artifacts.generationsTruncated
        }

        if let data = artifacts.reportData {
            model.report = report(fromJSON: data)
        }

        if let text = artifacts.summariesText, let table = csv(text) {
            let capped = Array(table.rows.prefix(summariesRowLimit))
            model.summaries = SummariesTable(
                header: table.header,
                rows: capped,
                truncated: artifacts.summariesTruncated
                    || table.rows.count > capped.count)
        }

        // A validate run's structured report (canonical filename first, then
        // the legacy byte-identical report.json copy).
        for data in [artifacts.validationReportData, artifacts.reportData] {
            guard let data, var parsed = validationReport(fromJSON: data)
            else { continue }
            // The server's report carries no battery rows; its evidence file
            // does. Without this a server validate run showed no battery
            // section at all, so a condition the battery could not run for
            // had nowhere to be shown.
            if parsed.capabilityBattery.isEmpty,
                let evidence = artifacts.validationEvidenceData
            {
                parsed.capabilityBattery = batteryRows(fromEvidenceJSON: evidence)
            }
            model.validationReport = parsed
            break
        }

        if let text = artifacts.effectSizesText {
            model.effectSizes = effectSizes(fromCSV: text)
        }
        // Swift study runs also stamp effect sizes inline in report.json.
        if model.effectSizes == nil, let inline = model.report?.effectSizes,
            !inline.isEmpty
        {
            model.effectSizes = inline
        }
        // What one paired difference of each row is: stamped, or settled
        // from the run's records. Never assumed to be an item.
        if let rows = model.effectSizes {
            model.stampedUnit = stampedUnit(
                unitOfAnalysisData: artifacts.unitOfAnalysisData, report: model.report)
            let settled = resolveUnits(
                rows, stampedUnit: model.stampedUnit,
                pairing: enginePairing(configData: artifacts.configData)
            ) {
                if let effectUnitRecords { return effectUnitRecords() }
                if let text = artifacts.generationsText {
                    return pairedRecords(fromJSONL: text, complete: !artifacts.generationsTruncated)
                }
                return artifacts.analyzedRunGenerationsText.map {
                    pairedRecords(fromJSONL: $0, complete: !artifacts.analyzedRunGenerationsTruncated)
                }
            }
            model.effectSizes = settled.rows
            model.effectUnitRecords = settled.pairedItems
        }

        if let data = artifacts.choiceRereadData {
            model.choiceReread = try? JSONDecoder().decode(ChoiceReread.Stamp.self, from: data)
        }
        // Remote pages have only the stamp, so only an unfinished source
        // speaks there; a local page also compares the run as it stands.
        // The notice is a warning, so only a noteworthy verdict fills it: a
        // completed stamp that could not be compared (`notCompared`, every
        // remote page of a completed run) shows no warning, as before, and
        // nothing on the page calls it a match.
        let stamp = artifacts.sourceSnapshotData.flatMap(SourceSnapshot.decode)
        if let run = stamp?.sourceRun ?? artifacts.analyzedRunName {
            let found = SourceSnapshot.verdict(
                stamp: stamp, now: artifacts.analyzedRunNow,
                continued: artifacts.analyzedRunContinued)
            if SourceSnapshot.noteworthy.contains(found.state) {
                model.sourceSnapshotNotice = SourceSnapshot.sentence(found, run: run)
            }
        }
        if let text = artifacts.alienResidualsText {
            model.alienResiduals = alienResiduals(fromCSV: text)
        }
        if let data = artifacts.promotedMoversData {
            model.promotedMovers = promotedMovers(fromJSON: data)
        }
        if let text = artifacts.cosineMatrixText {
            model.cosineMatrix = cosineMatrix(fromCSV: text)
        }
        // A14: the multi-agent panel-effect decomposition — absent-file
        // tolerant like every other artifact (a run without it has nil).
        if let text = artifacts.panelEffectsText {
            model.panelEffects = panelEffects(fromCSV: text)
        }
        model.panelTranscripts = PanelTranscript.transcripts(from: model.records)

        model.choiceMatrix = choiceMatrix(records: model.records)
        model.armSummaries = armAggregation(matrix: model.choiceMatrix)
        model.parseFailures = parseFailures(records: model.records)
        model.agreements = baselineAgreement(
            matrix: model.choiceMatrix, report: model.report)
        model.completion = completion(records: model.records, report: model.report)
        // Records AND report evidence: stamped choice metrics keep the
        // categorical presentation alive when generation rows are missing
        // or truncated away.
        model.categoricalConditions = categoricalConditions(
            records: model.records, report: model.report)

        // F8: snapshot BYTES present drives the header; the strict decode
        // only gates the intervention summaries. Classification receives the
        // tolerant reading so an undecodable snapshot degrades loudly.
        let reading = artifacts.snapshotData.map(manifestSnapshotReading(from:))
        model.hasManifestSnapshot = artifacts.snapshotData != nil
        if let manifest = reading?.strict {
            model.conditionInterventions = interventionSummaries(manifest: manifest)
            model.isBaselineOnlyStudy = ExperimentStore.isBaselineOnlyStudy(manifest)
        }
        model.classification = withSnapshotFacts(
            classify(reading, model.records), reading: reading)
        // What leads the summary. The declared outcome is read tolerantly
        // from the snapshot bytes, so a snapshot the strict decoder cannot
        // read still says which outcome its study declared.
        model.headline = HeadlineOutcome.select(
            declared: HeadlineOutcome.declaredOutcome(
                inSnapshot: artifacts.snapshotData),
            analysisOutcomes: (model.effectSizes ?? []).map(\.metric),
            evaluationOutcomes: artifacts.hasEvaluationReport
                ? [HeadlineOutcome.judged] : [])
        return model
    }

    /// Read + derive everything for one LOCAL run directory. Pure reads —
    /// runs are immutable and this never writes a byte.
    public static func load(runDirectory: URL) -> Model {
        var artifacts = ArtifactBytes()

        if let head = RunBrowser.readHead(
            of: runDirectory.appending(component: "generations.jsonl"),
            maxBytes: generationsByteLimit)
        {
            artifacts.generationsText = head.text
            artifacts.generationsTruncated = head.truncated
        }
        artifacts.reportData = try? Data(
            contentsOf: runDirectory.appending(component: "report.json"))
        if let head = RunBrowser.readHead(
            of: runDirectory.appending(component: "summaries.csv"),
            maxBytes: RunBrowser.jsonPreviewByteLimit)
        {
            artifacts.summariesText = head.text
            artifacts.summariesTruncated = head.truncated
        }
        artifacts.validationReportData = try? Data(
            contentsOf: runDirectory.appending(component: "validation-report.json"))
        artifacts.validationEvidenceData = try? Data(
            contentsOf: runDirectory.appending(component: "validation-evidence.json"))
        artifacts.effectSizesText = RunBrowser.readHead(
            of: runDirectory.appending(component: "effect-sizes.csv"),
            maxBytes: RunBrowser.jsonPreviewByteLimit)?.text
        artifacts.alienResidualsText = RunBrowser.readHead(
            of: runDirectory.appending(component: "alien-residuals.csv"),
            maxBytes: RunBrowser.jsonPreviewByteLimit)?.text
        artifacts.promotedMoversData = try? Data(
            contentsOf: runDirectory.appending(component: "promoted-movers.json"))
        artifacts.cosineMatrixText = RunBrowser.readHead(
            of: runDirectory.appending(component: "cosine-matrix.csv"),
            maxBytes: RunBrowser.jsonPreviewByteLimit)?.text
        artifacts.panelEffectsText = RunBrowser.readHead(
            of: runDirectory.appending(component: "panel-effects.csv"),
            maxBytes: RunBrowser.jsonPreviewByteLimit)?.text
        artifacts.snapshotData = try? Data(
            contentsOf: runDirectory.appending(component: "experiment.json"))
        artifacts.unitOfAnalysisData = try? Data(
            contentsOf: runDirectory.appending(component: "unit-of-analysis.json"))
        artifacts.configData = try? Data(
            contentsOf: runDirectory.appending(component: "config.json"))
        artifacts.choiceRereadData = try? Data(
            contentsOf: runDirectory.appending(component: ChoiceReread.stampFile))
        // An analysis directory: the run it read, as that run stands now.
        // Only an analysis: an evaluation or a style rescore names a source
        // run too, and this stamp is about what an analysis read.
        if FirstStudyChecklist.matched(
            runDirectory.standardizedFileURL.lastPathComponent, FirstStudyChecklist.analysisPattern)
            != nil,
            let source = analyzedRunName(runDirectory),
            source != runDirectory.standardizedFileURL.lastPathComponent
        {
            let sourceDirectory = runDirectory.deletingLastPathComponent().appending(
                component: source)
            artifacts.sourceSnapshotData = try? Data(
                contentsOf: runDirectory.appending(component: SourceSnapshot.stampFile))
            artifacts.analyzedRunName = source
            artifacts.analyzedRunContinued = SourceSnapshot.wasContinued(sourceDirectory)
            // The run's records are read (and hashed) only when there is a
            // stamp to compare them with.
            if artifacts.sourceSnapshotData != nil {
                artifacts.analyzedRunNow = SourceSnapshot.current(runDirectory: sourceDirectory)
            }
        }
        artifacts.hasEvaluationReport =
            HeadlineOutcome.evaluationReport(forRunAt: runDirectory) != nil

        let read = artifacts
        return assemble(
            runDirectory: runDirectory, artifacts: artifacts,
            effectUnitRecords: {
                localPairedItems(runDirectory: runDirectory, artifacts: read)
            }
        ) { reading, records in
            classification(
                reading: reading, runDirectory: runDirectory, records: records)
        }
    }

    /// Build the semantic Results model from bounded bytes fetched from a
    /// remote server. Remote browsing cannot compare the snapshot with a
    /// local live manifest, so frozen runs deliberately classify as epoch
    /// unverified until their evidence bundle is imported.
    public static func remoteModel(runID: String, artifacts: ArtifactBytes) -> Model {
        assemble(
            runDirectory: URL(filePath: "/remote-runs").appending(component: runID),
            artifacts: artifacts
        ) { reading, records in
            var result = classify(
                manifestStatus: reading?.statusRaw,
                freezeForced: reading?.freezeForced,
                hasMatchingValidateEvidence: nil,
                stampedHashMatchesLive: nil,
                manifestRevision: reading?.modelRevision,
                recordRevisions: Set(records.compactMap(\.modelRevision)))
            result.snapshotUnreadable = reading?.isUnreadable ?? false
            return result
        }
    }

    /// Convenience for the common three-artifact case (kept for tests and
    /// callers that predate `ArtifactBytes`).
    public static func remoteModel(
        runID: String,
        generationsText: String?,
        generationsTruncated: Bool,
        reportData: Data?,
        snapshotData: Data?
    ) -> Model {
        var artifacts = ArtifactBytes()
        artifacts.generationsText = generationsText
        artifacts.generationsTruncated = generationsTruncated
        artifacts.reportData = reportData
        artifacts.snapshotData = snapshotData
        return remoteModel(runID: runID, artifacts: artifacts)
    }

    /// One line per manifest condition saying what it injects: slot list in
    /// "concept L<layer> α<alpha>" form (α in residual-norm units by the
    /// manifest's own flag), the control type where declared, and variant
    /// conditions by their artifact. Baseline reads "no intervention".
    public static func interventionSummaries(
        manifest: ExperimentManifest
    ) -> [String: String] {
        var summaries: [String: String] = [
            baselineConditionName: "no intervention"
        ]
        for condition in manifest.conditions {
            var parts: [String] = []
            if condition.controlType == "randomMatchedNorm" {
                parts.append("matched-norm random control")
            } else if let controlType = condition.controlType {
                parts.append("control: \(controlType)")
            }
            let slots = condition.slots.map { slot in
                "\(slot.concept) L\(slot.layer) α\(formatAlpha(slot.alpha))"
            }
            if !slots.isEmpty {
                parts.append(slots.joined(separator: " + "))
            }
            summaries[condition.name] =
                parts.isEmpty ? "no slots" : parts.joined(separator: " · ")
        }
        for variant in manifest.variantConditions {
            summaries[variant.name] =
                "variant \((variant.artifactPath as NSString).lastPathComponent)"
        }
        return summaries
    }

    private static func formatAlpha(_ alpha: Double) -> String {
        alpha == alpha.rounded()
            ? String(Int(alpha))
            : String(format: "%g", alpha)
    }

    // MARK: - Analyze routing (A3)

    /// Where an in-app "Analyze…" for this run must execute. Per-engine
    /// epoch guards mean a run is analyzed on the engine that produced it
    /// (canonicalization differs across engines) — routing is by the run's
    /// substrate stamp, never by which browser it appears in.
    public enum AnalyzeRoute: Sendable, Equatable {
        /// `ExperimentTasks.analyze` in-process (pure CPU, no model load).
        case local(experiment: String)
        /// The server's analyze verb as a durable job
        /// (`POST /api/experiment/{name}/analyze`).
        case server(experiment: String)
        case unavailable(reason: String)
    }

    /// The Swift engine's substrate stamp (a python-hf run must round-trip
    /// to the server that produced it).
    public static let localSubstrate = "swift-mlx"

    public static func analyzeRoute(
        runType: String?,
        substrate: String?,
        experiment: String?,
        serverAvailable: Bool,
        browsingRemote: Bool = false
    ) -> AnalyzeRoute {
        guard runType == "run" else {
            return .unavailable(
                reason: "analyze consumes a completed study run (runType "
                    + "\"run\") — this run is "
                    + (runType.map { "a \($0) run" } ?? "unstamped"))
        }
        guard let experiment, !experiment.isEmpty else {
            return .unavailable(
                reason: "no experiment stamp on this run — analyze resolves "
                    + "the study from the run's config.json")
        }
        if browsingRemote {
            return serverAvailable
                ? .server(experiment: experiment)
                : .unavailable(
                    reason: "not connected to the server that owns this run — "
                        + "connect in Compute first")
        }
        // Local list (includes paired-server runs sharing this workspace).
        if let substrate, substrate != localSubstrate {
            return serverAvailable
                ? .server(experiment: experiment)
                : .unavailable(
                    reason: "this run was produced on \(substrate); the "
                        + "per-engine epoch guard means it must be analyzed "
                        + "there — connect the server in Compute")
        }
        return .local(experiment: experiment)
    }
}
