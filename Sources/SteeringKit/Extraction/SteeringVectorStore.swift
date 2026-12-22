import Foundation
import MLX

/// Provenance sidecar persisted next to every vector file — a vector without
/// its model id, stimulus hash, and norms is not a usable experimental
/// artifact (CLAUDE.md › Steering method).
public struct SteeringVectorSidecar: Codable, Sendable {
    public var schemaVersion: Int?
    public var modelID: String
    public var revision: String?
    /// The commit the model's files were actually read from. `revision` is
    /// the name the load was given, which may be a branch that has since
    /// moved; this is the snapshot that name stood for at the load. **Absent
    /// = not recorded**, never filled in later from what a branch names now.
    /// Outside every identity and digest: two vectors of one recipe may
    /// differ in it, which is what `RecipeSinceSweep` reads it for. Pinned
    /// cross-engine contract: same JSON keys on the server's
    /// `vector_store.SteeringVectorSidecar`.
    public var resolvedRevision: String? = nil
    /// Present only where the tokenizer was read from ANOTHER commit than the
    /// model: the mark that no one commit describes the load. This engine
    /// reads both from one snapshot folder, so only the server writes it.
    public var resolvedTokenizerRevision: String? = nil
    public var concept: String
    public var stimulusSetHash: String
    public var layerCount: Int
    public var hiddenSize: Int
    public var normsPerLayer: [Float]
    public var extractionDate: String
    /// Whether `layerCount` above is the MODEL's depth or only this artifact's
    /// own row count. Reader-derived directions are PARTIAL by construction
    /// (zeros below the reader's layer, then one row), so a workspace that
    /// reads a model's depth off one of them gets the reader's layer plus one
    /// — and then converts absolute sweep layers against a network that does
    /// not exist. Stamped `false` forward by every writer that knows its
    /// artifact is partial; **absent is read by method** — see
    /// `statesModelDepth`, which is the property to ask. Pinned cross-engine
    /// contract: same JSON key on the server's
    /// `vector_store.SteeringVectorSidecar`.
    public var coversModelDepth: Bool?
    /// Direction-finding method ("meanDifference" | "lat"). Optional for
    /// artifacts predating method options.
    public var extractionMethod: String?
    /// Reading position description ("last token" | "mean from token k").
    public var readingPosition: String?
    /// Confound removal applied at extraction ("top-k neutral PCs"), if any.
    public var confoundProjection: String?
    /// Typical residual-stream L2 norm per layer — the denominator for
    /// norm-unit steering strengths.
    public var residualNormPerLayer: [Float]?
    /// Where the norms were measured: "neutral-corpus" (with its hash —
    /// the emotion paper's fixed-dataset convention, comparable across
    /// concepts) or "extraction-stimuli" (legacy/no corpus; α units are
    /// concept-dependent). Nil on artifacts predating the distinction
    /// (those are stimulus-based).
    public var residualNormSource: String?
    /// WHICH AVERAGING RULE produced `residualNormPerLayer` — the denominator
    /// convention (`ResidualNormConvention`: `"perTextMean-v1"` from every
    /// extraction/backfill measurement, `"wholeCorpusMean-v1"` from the
    /// per-position tally). `residualNormSource` says which corpus was
    /// measured; this says how its positions were averaged, and the two
    /// together are what make an α in norm units mean one dose.
    ///
    /// Pinned cross-engine contract: same JSON key and same value string on
    /// the server's `vector_store.SteeringVectorSidecar`. Stamped only by a
    /// FRESH measurement (extraction, or `vectors backfill-norms`) and
    /// propagated verbatim when an artifact's norms are copied. **Absent is
    /// LEGACY and is never retro-filled** — a pre-stamp artifact's rule
    /// genuinely depends on which engine wrote it and whether its corpus was
    /// downsampled, so guessing would be worse than the honest gap. Legacy
    /// artifacts read exactly as they always have; `backfill-norms` is the
    /// researcher's opt-in path to a stamped denominator.
    public var residualNormConvention: String?
    /// WHICH RENDERING the denominator corpus was tokenized under — the third
    /// member of the `residualNorm*` provenance family (source = which corpus,
    /// convention = how its positions were averaged, rendering = how its texts
    /// reached the model). α in norm units only means one dose if the
    /// denominator was measured on the same distribution the vector was read
    /// from, so the denominator always follows the extraction's rendering and
    /// the artifact says which one that was. Values: "raw" | "chatTemplate".
    /// **Absent is LEGACY RAW** — every pre-2026-08-24 artifact was raw, and
    /// no artifact is retro-stamped.
    public var residualNormRendering: String?
    /// HOW the stimulus strings reached the model during extraction — the
    /// declared rendering block. Pinned cross-engine contract: same JSON key
    /// and inner key names on the server's `vector_store`. Additive and
    /// **absent = legacy raw**, never retro-filled: the same discipline
    /// `residualNormConvention` follows.
    public var extractionRendering: ExtractionRendering?
    /// The requested reading position AND what it RESOLVED to, per sequence
    /// shape. `readingPosition` says what was ASKED for; this says where that
    /// landed, so a reader never has to re-derive a template's internals to
    /// know what was read. Stamped only when the label does not already imply
    /// the index (a template-aware role, an explicit offset, or any non-raw
    /// rendering) — so legacy artifacts keep byte-identical sidecars.
    public var readingPositionResolution: ReadingPositionResolutionReport?
    /// Optional method-family recipe. This lets future artifacts distinguish
    /// a CAA contrastive concept from RepE LAT or emotion-grand-mean vectors
    /// even when older fields are still present for compatibility.
    public var recipeMethod: String?
    public var recipeHash: String?
    public var recipeName: String?
    /// Explicit projection mode for new artifacts. Values are descriptive
    /// strings such as "none", "legacy-pooled top-3 neutral PCs", or
    /// "token-bank explained-variance 0.5".
    public var neutralProjection: String?
    public var neutralCorpusHash: String?
    public var readingMinimumTokenCount: Int?
    public var sourceStimulusCount: Int?
    public var includedStimulusCount: Int?
    public var excludedShortStimulusCount: Int?
    public var neutralSourceStimulusCount: Int?
    public var neutralIncludedStimulusCount: Int?
    public var neutralExcludedShortStimulusCount: Int?
    public var comparisonConcepts: [String]?
    public var selectedTopics: [String]?
    public var selectedSplits: [String]?
    // Derived-artifact provenance (e.g. a vector converted from a RepE reader:
    // source "repe-reader-lat", the reader file id + SHA-256, and the honest
    // control-mode label "reading-vector activation addition"). JSON keys
    // match the server's `vector_store.SteeringVectorSidecar`.
    public var source: String?
    public var readerID: String?
    public var readerHash: String?
    public var controlMode: String?
    /// The reader's layer, template pin, contrast construction and sign rule,
    /// copied onto the derived vector so an attached reader-derived concept
    /// can be verified against the instrument it came from without re-opening
    /// the reader file (which may not travel with a bundle). Absent on every
    /// non-reader artifact and on reader-derived vectors written before
    /// 2026-08-27. JSON keys are the cross-engine contract (server twin:
    /// `vector_store.SteeringVectorSidecar`).
    public var readerLayer: Int?
    public var readerTemplateID: String?
    public var readerTemplateHash: String?
    public var readerContrastMode: String?
    public var readerSignConvention: String?
    public var readerEvidenceRoles: RepEReader.EvidenceRoles? = nil
    /// The reader probe's `orientation` at derive time (+1 or −1) — the sign
    /// the TRAIN class means imply. Under `trainMajority` the derived BYTES
    /// have it folded in (a reader with orientation −1 stores a direction
    /// pointing away from the concept, and the conversion negates it); under
    /// `heldOutPairAgreement` the fitted direction already carries the
    /// held-out-chosen sign and ships unflipped. Either way this stamp is what
    /// makes the conversion recoverable from the artifact alone.
    public var readerProbeOrientation: Float?
    /// Whether the TRAIN split would have signed a held-out-signed direction
    /// the other way (`readerProbeOrientation == −1` under
    /// `signConvention: "heldOutPairAgreement"`). Diagnostic, not corrective:
    /// the held-out sign stands, and this records that the two splits did not
    /// agree about it, which is a fact about the direction's stability.
    /// Present (true or false) only when held-out did the signing; absent
    /// under train-majority and on every non-reader artifact. Pinned
    /// cross-engine contract: same JSON key on the server's
    /// `vector_store.SteeringVectorSidecar`.
    public var trainHeldOutSignDisagreement: Bool?
    /// HOW this direction's sign was fixed — `"heldOutPairAgreement"` (the
    /// paper's step 4) or `"trainMajority"` (the reference implementation's
    /// `get_signs`). Stamped by every family whose direction has a sign to
    /// choose, so the difference between "held out decided this" and "the
    /// training labels decided this" is visible on the artifact instead of
    /// being a fact about which code path produced it. Absent = legacy
    /// train-majority.
    public var signConvention: String?
    /// Which engine extracted this vector — a pinned cross-engine contract
    /// (same JSON key on the server's `vector_store.SteeringVectorSidecar`):
    /// `RepEReader.substrate` ("swift-mlx") here, "python-hf-transformers"
    /// on the Python server. Absent = legacy/unknown artifact predating the
    /// stamp. Steering pickers use it to keep each substrate's vectors on
    /// its own engine — activations do not transfer between engines, so an
    /// MLX vector must never steer a server generation (and vice versa).
    public var substrate: String?
    /// Set when this artifact was produced by the residual-norm BACKFILL job:
    /// same vector bytes as the source artifact, with `residualNormPerLayer`
    /// measured after the fact on a pinned neutral corpus. The JSON shape is
    /// a pinned cross-engine contract (server twin writes the same keys):
    /// `{"sourceArtifact": "...", "sourceVectorsHash": "...", "date": "..."}`.
    public var normBackfill: NormBackfillProvenance?
    /// Set when this artifact was produced by POLE MIRRORING: the source
    /// artifact's tensors multiplied by −1 at every layer (a bit-exact sign
    /// flip, never a re-encode), under a NEW concept name. A CAA direction
    /// points from its negative file's pole toward its positive file's pole,
    /// so the negation points at the other pole — a different concept label,
    /// which is why the mint requires one. The JSON shape is a pinned
    /// cross-engine contract (server twin writes the same keys), and follows
    /// `pinnedFrom`'s idiom: `{"path": …, "sha256TensorHash": …,
    /// "sha256SidecarHash": …, "concept": …, "date": …}`.
    public var negatedFrom: NegationProvenance?
    /// Present (and always `true`) on a mirrored artifact, qualifying the
    /// `stimulusSetHash` immediately above it: the mirrored pole's stimuli are
    /// the SAME two files as the source's, with the positive/negative ROLES
    /// swapped. Minting a fresh hash would claim different bytes were read;
    /// carrying the source's hash silently would claim the same recipe. The
    /// hash travels AND this stamp says what changed about its meaning.
    /// Absent on every non-mirrored artifact; never `false`.
    public var polesSwappedFromSource: Bool?
    /// Gemma Scope import convention (pinned cross-engine contract, WS7.2;
    /// same JSON keys on the server's `vector_store.SteeringVectorSidecar`).
    /// Both engines import an SAE feature the way this app always has —
    /// `"analyzed-vector-norm-match"` (`GemmaScopeReportCatalog
    /// .importConvention`): the decoder row is rescaled AT IMPORT to the
    /// analyzed concept vector's L2 norm at the report layer. Absent on a
    /// Gemma-Scope-sourced sidecar = pre-convention import (unknown/legacy
    /// scaling) — surfaced by `artifacts audit`; re-import before evidence
    /// use. All three are additive: old sidecars decode to nil, nil stays
    /// off the wire.
    public var gemmascopeConvention: String?
    /// The decoder row's PRE-transform L2 norm (with `gemmascopeTargetNorm`,
    /// the transform is fully recoverable).
    public var rawDecoderNorm: Float?
    /// The norm the row was rescaled to — the analyzed vector's L2 norm at
    /// the report layer.
    public var gemmascopeTargetNorm: Float?
    /// Grand-mean artifacts only: the FULL comparison population the grand
    /// mean was computed over — every corpus member's concept name mapped to
    /// the SHA-256 of its stories.jsonl as actually read at extraction.
    /// Pinned cross-engine contract (same JSON key on the server's
    /// `vector_store.SteeringVectorSidecar`); additive — absent on paired
    /// methods and on artifacts predating the stamp.
    public var grandMeanPopulation: [String: String]?
    /// Designated-reference artifacts only: the reference stories corpus
    /// actually subtracted — {"name": conceptName, "hash": storiesSha256}.
    /// Same cross-engine additive contract as `grandMeanPopulation` (server
    /// twin: `vector_store.SteeringVectorSidecar.designatedReference`).
    public var designatedReference: [String: String]?
    /// Set when the artifact's `.safetensors` additionally carries the
    /// per-layer NEUTRAL RESIDUAL MEAN (keys `neutral_mean_layer_<i>`)
    /// measured on the extraction's neutral corpus (`neutralCorpusHash`) at
    /// the reading position. The mean enables neutral-mean CENTERING of
    /// ablation directions and the ablation mean-alignment preflight —
    /// extracted concept vectors routinely share a large component with this
    /// mean, and ablating an uncentered direction at λ=1 collapses
    /// generation (2026-08-06 collapse study). Value is the estimator
    /// description (currently always "neutral-corpus"). Pinned cross-engine
    /// additive contract (same JSON key + tensor keys on the server's
    /// `vector_store.SteeringVectorSidecar`); absent on artifacts predating
    /// the stamp or extracted without a neutral corpus.
    public var neutralMeanSource: String?
    /// Canonical full-recipe identity hash (see `RecipeIdentity` /
    /// `recipe_identity.py` for the pinned canonical form). Stamped by the
    /// experiment extraction writers on both engines so promotion can match
    /// artifacts by complete recipe, not a six-field subset. Additive —
    /// absent on legacy artifacts, which must then prove every recipe field
    /// from their other sidecar fields or be refused for promotion.
    public var recipeIdentityHash: String?
    /// SAE-import provenance, carried VERBATIM (server key
    /// `vector_store.SteeringVectorSidecar.gemmascopeSource`, a free dict).
    ///
    /// The same reason `ExperimentManifest.jlensReadout` is opaque here: this
    /// engine cannot MINT the block — direct-feature-ID Gemma Scope import is
    /// a server verb on the science substrate — but it can decode and
    /// re-encode a sidecar that has one. `NormBackfill.backfillNorms` does
    /// exactly that (decode → measure norms → re-encode into a new artifact),
    /// so without a passthrough a backfilled SAE artifact would silently lose
    /// its feature identity: which release, which SAE id, which decoder row,
    /// at which revision. The server's promotion and qualification chains
    /// READ that block (`sae_qualification.py` matches an artifact by its
    /// `gemmascopeSource` identity), so dropping it destroys the citation
    /// rather than merely losing a label. Stored as opaque JSON so the server
    /// can extend the block without this engine learning each key.
    public var gemmascopeSource: SidecarJSON?
    /// OptVec (trained/optimized vector) provenance, carried VERBATIM (server
    /// key `optvec_train._save_artifact`'s `payload["optvec"]`, a free dict).
    ///
    /// Same reason as `gemmascopeSource`: this engine cannot MINT the block —
    /// OptVec training is a server verb on the science substrate — but it
    /// must not DESTROY it. `NormBackfill.backfillNorms` decodes → measures →
    /// re-encodes through this struct, so before this field existed a
    /// Swift-side backfill of an OptVec artifact silently dropped the whole
    /// block, after which `ExperimentStore.attachArtifact` refused the result
    /// ("carries no 'optvec' provenance block"). The server twin avoids it by
    /// copying raw JSON.
    ///
    /// The block carries the §24 stamps that make an OptVec dose checkable
    /// rather than merely trusted: `vectorPackaging`, `alphaNormFactor` /
    /// `alphaAbsolute`, and the residual-norm denominator's provenance. Read
    /// them through `OptVecPackaging` rather than by poking at keys.
    public var optvec: SidecarJSON?
    /// Set when this artifact's residual norms were TAKEN from a stored
    /// residual-norm table (measured once per model, revision, corpus, and
    /// reading position) rather than measured for it: the table's store and
    /// file name, its file hash, its identity, and the run that measured it.
    /// Written only by the server (`norm_table.stamp`); carried VERBATIM
    /// here for the same reason as `gemmascopeSource`: `NormBackfill`
    /// decodes and re-encodes through this struct, and must not drop the
    /// provenance of the norms a record already carries.
    public var normTable: SidecarJSON?
    /// A J-lens token direction MATERIALIZED for a study (server
    /// `vector_materialization`): the lens provenance block copied from the
    /// manifest pin. Server-written only; carried verbatim for the same
    /// reason as `normTable`.
    public var jlensSource: SidecarJSON?

    public struct NormBackfillProvenance: Codable, Sendable, Equatable {
        /// The original artifact id (`<runDir>/<name>` base path).
        public var sourceArtifact: String
        /// SHA-256 hex of the ORIGINAL `.safetensors` bytes — which are also
        /// this artifact's bytes, byte-for-byte (backfill never re-encodes).
        public var sourceVectorsHash: String
        /// ISO8601 UTC timestamp of the backfill measurement.
        public var date: String
        /// Present only on REDENOMINATION: the residualNormSource the new
        /// artifact replaced (e.g. "extraction-stimuli"). Absent on classic
        /// fills of norm-less artifacts (pinned cross-engine JSON shape).
        public var replacedNormSource: String?

        public init(
            sourceArtifact: String, sourceVectorsHash: String, date: String,
            replacedNormSource: String? = nil
        ) {
            self.sourceArtifact = sourceArtifact
            self.sourceVectorsHash = sourceVectorsHash
            self.date = date
            self.replacedNormSource = replacedNormSource
        }
    }

    /// Where a mirrored pole came from. Key names follow `pinnedFrom`'s
    /// (server `vector_store.SteeringVectorSidecar.pinnedFrom`) so one reader
    /// idiom answers "which bytes is this a transform of?" for both stamps.
    public struct NegationProvenance: Codable, Sendable, Equatable {
        /// The source artifact's base path (`<runDir>/<name>`, no extension).
        public var path: String
        /// SHA-256 hex of the SOURCE `.safetensors` bytes. Not this
        /// artifact's: mirroring flips every sign bit, so the two differ —
        /// which is exactly what makes the stamp checkable (negate the named
        /// bytes and you get these bytes back).
        public var sha256TensorHash: String
        /// SHA-256 hex of the source `.json` sidecar bytes.
        public var sha256SidecarHash: String
        /// The SOURCE artifact's concept — the opposite pole's label. The
        /// mirrored artifact's own `concept` is the new one the mint required.
        public var concept: String
        /// ISO8601 UTC timestamp of the mirroring.
        public var date: String

        public init(
            path: String, sha256TensorHash: String, sha256SidecarHash: String,
            concept: String, date: String
        ) {
            self.path = path
            self.sha256TensorHash = sha256TensorHash
            self.sha256SidecarHash = sha256SidecarHash
            self.concept = concept
            self.date = date
        }
    }

    public init(
        modelID: String, revision: String? = nil, concept: String,
        stimulusSetHash: String, vectors: ConceptVectors,
        options: ExtractionOptions? = nil, residualNormPerLayer: [Float]? = nil,
        residualNormSource: String? = nil,
        residualNormConvention: String? = nil,
        residualNormRendering: String? = nil,
        extractionRendering: ExtractionRendering? = nil,
        readingPositionResolution: ReadingPositionResolutionReport? = nil,
        recipeMethod: VectorExtractionRecipe.Method? = nil,
        recipeHash: String? = nil,
        recipeName: String? = nil,
        appliedReadingPosition: ReadingPosition? = nil,
        neutralProjection: String? = nil,
        neutralCorpusHash: String? = nil,
        screening: ExtractionScreening? = nil,
        neutralScreening: ExtractionScreening? = nil,
        comparisonConcepts: [String]? = nil,
        selectedTopics: [String]? = nil,
        selectedSplits: [String]? = nil,
        extractionDate: Date = Date()
    ) {
        self.schemaVersion = 2
        self.modelID = modelID
        self.revision = revision
        self.concept = concept
        self.stimulusSetHash = stimulusSetHash
        self.layerCount = vectors.layerCount
        self.hiddenSize = vectors.hiddenSize
        self.normsPerLayer = (0 ..< vectors.layerCount).map { vectors.norm(at: $0) }
        self.extractionDate = ISO8601DateFormatter().string(from: extractionDate)
        self.extractionMethod = options?.method.rawValue
        self.readingPosition = options?.readingPosition.label ?? appliedReadingPosition?.label
        let legacyProjection = (options?.neutralPCCount).flatMap {
            $0 > 0 ? "top-\($0) neutral PCs" : nil
        }
        self.confoundProjection = legacyProjection
        self.residualNormPerLayer = residualNormPerLayer
        self.residualNormSource = residualNormSource
        // Never invented: a caller that measured norms passes the convention
        // it measured under; one that copies or omits norms passes nil, and
        // the artifact stays honestly unstamped (legacy).
        self.residualNormConvention = residualNormConvention
        // Absent-not-null, exactly like the convention stamp: a raw
        // extraction writes NOTHING, so its sidecar bytes stay identical to
        // what this engine has always written.
        self.residualNormRendering =
            residualNormRendering == ExtractionRendering.Mode.raw.rawValue
            ? nil : residualNormRendering
        self.extractionRendering =
            (extractionRendering ?? options?.extractionRendering)?.stamp
        self.readingPositionResolution = readingPositionResolution
        self.recipeMethod = recipeMethod?.rawValue
        self.recipeHash = recipeHash
        self.recipeName = recipeName
        self.neutralProjection = neutralProjection ?? legacyProjection.map { "legacy-pooled \($0)" }
            ?? "none"
        self.neutralCorpusHash = neutralCorpusHash
        self.readingMinimumTokenCount =
            screening?.minimumTokenCount ?? options?.readingPosition.minimumTokenCount
            ?? appliedReadingPosition?.minimumTokenCount
        self.sourceStimulusCount = screening?.sourceCount
        self.includedStimulusCount = screening?.includedCount
        self.excludedShortStimulusCount = screening?.excludedShortCount
        self.neutralSourceStimulusCount = neutralScreening?.sourceCount
        self.neutralIncludedStimulusCount = neutralScreening?.includedCount
        self.neutralExcludedShortStimulusCount = neutralScreening?.excludedShortCount
        self.comparisonConcepts = comparisonConcepts
        self.selectedTopics = selectedTopics
        self.selectedSplits = selectedSplits
        self.source = nil
        self.readerID = nil
        self.readerHash = nil
        self.controlMode = nil
        self.readerLayer = nil  // stamped by RepEReader.deriveSteeringArtifact
        self.readerTemplateID = nil
        self.readerTemplateHash = nil
        self.readerContrastMode = nil
        self.readerSignConvention = nil
        self.readerProbeOrientation = nil
        self.trainHeldOutSignDisagreement = nil
        // Every paired direction has a sign rule; the extraction paths stamp
        // theirs after construction (the reader's from its artifact, the
        // paired-difference PCA family's train-majority rule at extract time).
        self.signConvention = nil
        self.substrate = nil  // stamped at save (SteeringVectorStore.stamped)
        self.normBackfill = nil
        self.gemmascopeConvention = nil  // stamped by the Gemma Scope importer
        self.rawDecoderNorm = nil
        self.gemmascopeTargetNorm = nil
        self.grandMeanPopulation = nil  // stamped by the experiment writers
        self.neutralMeanSource = nil  // stamped by SteeringVectorStore.save
        self.recipeIdentityHash = nil  // stamped by the experiment writers
        self.gemmascopeSource = nil  // stamped by the server's SAE importer
        self.optvec = nil  // stamped by the server's OptVec trainer
        self.normTable = nil  // stamped by the server from a stored table
        self.jlensSource = nil  // stamped by the server's materialization
        // Full depth: every extraction this initializer serves writes one row
        // per block. The partial families stamp `false` themselves.
        self.coversModelDepth = nil
    }

    /// Extraction methods whose artifacts are PARTIAL by construction — their
    /// `layerCount` is a row count, not a model depth. `repeReaderLAT` writes
    /// zeros below the reader's layer and stops there (the Gemma-Scope import
    /// convention), so a reader fitted at block 13 of a 42-block model writes
    /// `layerCount: 14`.
    public static let partialDepthMethods: Set<String> = ["repeReaderLAT"]

    /// Whether this artifact's `layerCount` is the MODEL's depth.
    ///
    /// Not every steering-vector artifact is one row per block. Reader-derived
    /// directions are partial by construction, and reading a model's depth off
    /// one of them reports the reader's layer plus one — which then converts
    /// absolute sweep layers against a network that does not exist.
    ///
    /// The discriminator is EXPLICIT where the writer knows: `coversModelDepth`
    /// on the sidecar, stamped forward. Absent is read by method, and the two
    /// legacy meanings are different:
    ///
    /// - absent on a reader-derived artifact (`repeReaderLAT`) = PARTIAL. Every
    ///   artifact of that family ever written is partial, so the method is a
    ///   sound witness for the ones written before the stamp existed.
    /// - absent anywhere else = FULL. CAA, LAT, grand-mean,
    ///   designated-reference, OptVec and J-lens artifacts all carry one row
    ///   per block, as do the artifacts old enough to carry no
    ///   `extractionMethod` at all — the family predates the reader entirely.
    ///
    /// Server twin: `catalog.covers_model_depth`.
    public var statesModelDepth: Bool {
        if let coversModelDepth { return coversModelDepth }
        let partial = Self.partialDepthMethods
        return !(partial.contains(extractionMethod ?? "")
            || partial.contains(recipeMethod ?? ""))
    }
}

/// Opaque JSON for sidecar blocks this engine carries but never interprets.
///
/// SteeringKit is concept-agnostic and cannot depend on ExperimentKit (where
/// the equivalent `JSONValue` lives), so the passthrough type is declared
/// here. `Equatable` makes verbatim preservation ASSERTABLE in a test rather
/// than merely intended.
public enum SidecarJSON: Codable, Sendable, Equatable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case object([String: SidecarJSON])
    case array([SidecarJSON])
    case null

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Double.self) {
            self = .number(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode([SidecarJSON].self) {
            self = .array(value)
        } else {
            self = .object(try container.decode([String: SidecarJSON].self))
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let value): try container.encode(value)
        case .number(let value): try container.encode(value)
        case .bool(let value): try container.encode(value)
        case .object(let value): try container.encode(value)
        case .array(let value): try container.encode(value)
        case .null: try container.encodeNil()
        }
    }
}

public enum SteeringVectorStore {

    public struct NonFiniteArtifactError: Error, CustomStringConvertible {
        public let reason: String
        public var description: String { reason }
    }

    /// Refuses artifacts containing NaN/infinite values — a numerical failure
    /// (e.g. fp16 activation overflow) must become an explicit error, never a
    /// poisoned artifact. Pure, so it is unit-testable without MLX; the
    /// server engine enforces the same invariant in `vector_store.save`.
    public static func validateFinite(
        vectors: ConceptVectors, sidecar: SteeringVectorSidecar
    ) throws {
        for (index, vector) in vectors.perLayer.enumerated()
        where !vector.allSatisfy(\.isFinite) {
            throw NonFiniteArtifactError(
                reason: "vector layer_\(index) contains non-finite values — "
                    + "activation overflow? (check model dtype)")
        }
        for (label, values) in [
            ("normsPerLayer", sidecar.normsPerLayer),
            ("residualNormPerLayer", sidecar.residualNormPerLayer),
        ] {
            if let values, !values.allSatisfy(\.isFinite) {
                throw NonFiniteArtifactError(
                    reason: "\(label) contains non-finite values")
            }
        }
    }

    /// Substrate stamping at save time (pure, so it is unit-testable without
    /// MLX): every artifact this engine writes is stamped
    /// `RepEReader.substrate` ("swift-mlx") unless the sidecar already
    /// carries an explicit stamp — an existing stamp is provenance and is
    /// never overwritten.
    public static func stamped(_ sidecar: SteeringVectorSidecar) -> SteeringVectorSidecar {
        var sidecar = sidecar
        if sidecar.substrate == nil {
            sidecar.substrate = RepEReader.substrate
        }
        // The paired-difference-PCA family's sign comes from TRAIN-label
        // majority — it has no held-out split to run the RepE paper's step-4
        // rule on, unlike a reader. Stamping it here (rather than at each of
        // the six sidecar constructors) means the difference between "held-out
        // data decided this direction's sign" and "the training labels did" is
        // readable off any artifact, without a reader having to know which code
        // path wrote it. A sidecar that already carries a convention — a
        // reader-derived vector does — is left alone.
        if sidecar.signConvention == nil,
            sidecar.extractionMethod == ExtractionMethod.pairedDifferencePCA.rawValue
                || sidecar.recipeMethod
                    == VectorExtractionRecipe.Method.pairedDifferencePCA.rawValue
        {
            sidecar.signConvention = "trainMajority"
        }
        return sidecar
    }

    public struct NeutralMeanError: Error, CustomStringConvertible {
        public let reason: String
        public var description: String { reason }
    }

    /// Writes `<name>.safetensors` (keys `layer_<i>`) and `<name>.json`.
    ///
    /// `neutralMeanPerLayer`, when supplied, is stored alongside as
    /// `neutral_mean_layer_<i>` tensors and stamped `neutralMeanSource:
    /// "neutral-corpus"` — additive keys old readers ignore by name (the
    /// same contract the server writes).
    @discardableResult
    public static func save(
        vectors: ConceptVectors, sidecar: SteeringVectorSidecar,
        to directory: URL, name: String,
        neutralMeanPerLayer: [[Float]]? = nil
    ) throws -> (vectors: URL, sidecar: URL) {
        var sidecar = stamped(sidecar)
        try validateFinite(vectors: vectors, sidecar: sidecar)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)

        var arrays = Dictionary(
            uniqueKeysWithValues: vectors.perLayer.enumerated().map { index, vector in
                ("layer_\(index)", MLXArray(vector))
            })
        if let neutralMeanPerLayer {
            guard neutralMeanPerLayer.count == vectors.layerCount else {
                throw NeutralMeanError(
                    reason: "neutral mean has \(neutralMeanPerLayer.count) layers, "
                        + "vectors have \(vectors.layerCount)")
            }
            for (index, mean) in neutralMeanPerLayer.enumerated() {
                guard mean.allSatisfy(\.isFinite) else {
                    throw NeutralMeanError(
                        reason: "neutral_mean_layer_\(index) contains non-finite values")
                }
                arrays["neutral_mean_layer_\(index)"] = MLXArray(mean)
            }
            sidecar.neutralMeanSource = "neutral-corpus"
        }
        let vectorsURL = directory.appending(component: "\(name).safetensors")
        try MLX.save(arrays: arrays, url: vectorsURL)

        let sidecarURL = directory.appending(component: "\(name).json")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(sidecar).write(to: sidecarURL)

        return (vectorsURL, sidecarURL)
    }

    public static func load(
        from directory: URL, name: String
    ) throws -> (vectors: ConceptVectors, sidecar: SteeringVectorSidecar) {
        let sidecarURL = directory.appending(component: "\(name).json")
        let sidecar = try JSONDecoder().decode(
            SteeringVectorSidecar.self, from: Data(contentsOf: sidecarURL))

        // LOAD-TIME denominator-table gate (2026-08-28 audit, F7/F13). Every
        // injection-building path that reads a STORED artifact funnels
        // through this loader, so tying the table's length to the artifact's
        // depth here closes the seam for all of them at once instead of each
        // one meeting a short table at a different layer and reacting
        // differently. Absent/empty passes — that is the born-without state
        // of the OptVec, J-lens and Gemma-Scope-report families, and the
        // per-verb refusals name it. Server twin: `vector_store.load`.
        if let problem = ResidualNormConvention.tableLengthProblem(
            sidecar.residualNormPerLayer, layerCount: sidecar.layerCount,
            artifact: directory.appending(component: name).path)
        {
            throw ResidualNormTableError(reason: problem)
        }

        let vectorsURL = directory.appending(component: "\(name).safetensors")
        let arrays = try MLX.loadArrays(url: vectorsURL)
        let perLayer: [[Float]] = try (0 ..< sidecar.layerCount).map { index in
            guard let array = arrays["layer_\(index)"] else {
                throw StimulusSetError.missingFile(vectorsURL)
            }
            return array.asType(.float32).asArray(Float.self)
        }
        return (ConceptVectors(perLayer: perLayer), sidecar)
    }

    /// The per-layer neutral residual mean stored with an artifact, or nil.
    ///
    /// nil means the artifact predates the neutral-mean stamp or was
    /// extracted without a neutral corpus — callers must then treat the
    /// ablation mean-alignment as UNKNOWN, never as zero.
    public static func loadNeutralMean(
        from directory: URL, name: String
    ) throws -> [[Float]]? {
        let sidecarURL = directory.appending(component: "\(name).json")
        let sidecar = try JSONDecoder().decode(
            SteeringVectorSidecar.self, from: Data(contentsOf: sidecarURL))
        guard sidecar.neutralMeanSource != nil else { return nil }
        let vectorsURL = directory.appending(component: "\(name).safetensors")
        let arrays = try MLX.loadArrays(url: vectorsURL)
        return try (0 ..< sidecar.layerCount).map { index in
            guard let array = arrays["neutral_mean_layer_\(index)"] else {
                throw NeutralMeanError(
                    reason: "artifact '\(vectorsURL.path)' stamps neutralMeanSource "
                        + "but its safetensors is missing neutral_mean_layer_\(index) "
                        + "— corrupt artifact")
            }
            let values = array.asType(.float32).asArray(Float.self)
            guard values.allSatisfy(\.isFinite) else {
                throw NeutralMeanError(
                    reason: "artifact '\(vectorsURL.path)' neutral_mean_layer_\(index) "
                        + "contains non-finite values")
            }
            return values
        }
    }
}
