import Foundation
import SteeringKit
import Testing

@testable import ExperimentKit

/// A reader-derived steering vector, attached (audit finding 2).
///
/// Until 2026-08-27 the one artifact the faithful RepE pipeline produces was
/// the one artifact a study could not cite: `attachArtifact` resolves the
/// sidecar's `extractionMethod` to ask where the concept's held-out data
/// lives, and `"repeReaderLAT"` was not in the `ExtractionMethod` vocabulary,
/// so every attempt died on "which this engine does not know". A researcher
/// could fit a reader, derive its vector, see it in the catalog — and then
/// have no way to put it in an experiment.
///
/// Its data questions have honest answers, and they are not a plain concept's:
/// the stimuli are the READER's dataset (whose SHA-256 is the
/// `stimulusSetHash`), there is no `prompts/concepts/<c>/` pair set, and the
/// held-out evidence is the reader artifact's own accuracy — not a
/// `validation.jsonl`. So `hasSourceConcept` is false and every data-side
/// branch skips rather than inventing.
@Suite struct ReaderDerivedAttachTests {

    /// A reader whose probe is the +x reading direction at layer 1.
    private func reader(orientation: Float = 1) -> RepEReader.Artifact {
        RepEReader.Artifact(
            modelID: "mlx-community/gemma-3-4b-it-4bit", revision: "abc123",
            concept: "candour", layer: 1,
            template: RepEReader.TaskTemplate(
                id: "unnamed-scenario-v1", conceptSlot: false,
                text: "S: {{stimulus}} q", latToken: "final", hash: "th",
                divergence: "unnamed-clean-room"),
            datasetHash: "reader-dataset-hash",
            probe: SteeringVectorMath.ScalarProbe(
                direction: [1, 0, 0], activationCenter: [0, 0, 0],
                projectionCenter: 0, projectionScale: 1,
                orientation: orientation, positiveMean: orientation,
                negativeMean: -orientation),
            differenceCloudExplainedVariance: 0.6,
            trainAccuracy: 1, heldOutAccuracy: 0.9,
            trainPairCount: 8, heldOutPairCount: 4,
            signConvention: .heldOutPairAgreement, signHeldOutAccuracy: 1)
    }

    /// Writes a derived artifact into a run directory, optionally with the
    /// residual norms a backfill would have measured.
    @discardableResult
    private func plantDerived(
        root: URL, orientation: Float = 1, backfilled: Bool = true,
        name: String = "candour-repe-reader"
    ) throws -> (reference: String, sidecar: SteeringVectorSidecar) {
        let artifact = reader(orientation: orientation)
        var (vectors, sidecar) = try RepEReader.deriveSteeringArtifact(
            from: artifact, readerFileName: "reader-candour-layer1.json",
            readerBytes: Data("reader-bytes".utf8))
        if backfilled {
            sidecar.residualNormPerLayer = [7.0, 7.5]
            sidecar.residualNormSource = "neutral-corpus"
        }
        let runDirectory = root.appending(
            components: "runs", "20260827T090000000-derive-reader-vector")
        try FileManager.default.createDirectory(
            at: runDirectory, withIntermediateDirectories: true)
        try Data("fake-tensor".utf8).write(
            to: runDirectory.appending(component: "\(name).safetensors"))
        let stamped = SteeringVectorStore.stamped(sidecar)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(stamped)
            .write(to: runDirectory.appending(component: "\(name).json"))
        _ = vectors
        return ("runs/20260827T090000000-derive-reader-vector/\(name)", stamped)
    }

    /// Every attach refusal for a vector with no measured norms ends in the
    /// one shared repair (`ResidualNormConvention.measureNormsRepair`), for an
    /// OptVec vector and for any other method alike.
    @Test func unmeasuredVectorsOfOtherMethodsNameTheSharedRepair() throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "reader-attach") { root in
            try WorkspaceCompute.declare(.localMLX, root: root)
            _ = try ExperimentStore.create(
                name: "reader-study", description: "",
                modelID: "mlx-community/gemma-3-4b-it-4bit")
            for (method, expected) in [
                ("optvec", "is an OptVec vector with no residualNormSource"),
                ("meanDifference", "records no residualNormSource"),
            ] {
                let name = "candour-\(method.lowercased())"
                let (reference, _) = try plantDerived(
                    root: root, backfilled: false, name: name)
                let sidecarURL = root.appending(path: reference + ".json")
                var object = try #require(
                    JSONSerialization.jsonObject(with: Data(contentsOf: sidecarURL))
                        as? [String: Any])
                object["extractionMethod"] = method
                try JSONSerialization.data(withJSONObject: object)
                    .write(to: sidecarURL)
                do {
                    _ = try ExperimentStore.attachArtifact(
                        "c-\(method.lowercased())", artifact: reference,
                        experimentName: "reader-study")
                    Issue.record("a \(method) vector with no norms attached")
                } catch let error as ExperimentError {
                    #expect(error.reason.contains(expected), "\(error.reason)")
                    #expect(
                        error.reason.hasSuffix(
                            ResidualNormConvention.measureNormsRepair),
                        "\(error.reason)")
                }
            }
        }
    }

    @Test func readerDerivedVectorAttachesAndPinsTheReaderDataset() throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "reader-attach") { root in
            try WorkspaceCompute.declare(.localMLX, root: root)
            _ = try ExperimentStore.create(
                name: "reader-study", description: "",
                modelID: "mlx-community/gemma-3-4b-it-4bit")
            let (reference, sidecar) = try plantDerived(root: root)
            #expect(sidecar.extractionMethod == "repeReaderLAT")

            let manifest = try ExperimentStore.attachArtifact(
                "candour", artifact: reference, experimentName: "reader-study")
            let ref = try #require(manifest.concepts.first { $0.name == "candour" })
            #expect(ref.options.method == .pinnedArtifact)
            #expect(ref.effectiveMethod == .repeReaderLAT)
            // The READER's dataset hash travels verbatim: nothing under
            // prompts/concepts/ is looked up for a reader-derived direction.
            #expect(ref.stimulusSetHash == "reader-dataset-hash")
            // A reader's held-out evidence is on the reader artifact, so the
            // absence of a validation.jsonl is pinned EXPLICITLY, not merely
            // missing.
            #expect(ref.validationHash == nil)
            #expect(ref.validationHashPinnedAbsent)
            let pin = try #require(ref.vectorArtifact)
            #expect(pin.sourceMethod == "repeReaderLAT")
            #expect(pin.residualNormSource == "neutral-corpus")
            // The pin passes verify the moment it is written…
            #expect(ExperimentStore.verify(manifest).isEmpty)
            // …and validate owes it no held-out probe, so it is never counted
            // as vacuous evidence.
            #expect(!ExperimentStore.owesHeldOutProbe(ref))
        }
    }

    @Test func reviewedArtifactHTTPPinsTheExactInspectedFiles() throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "artifact-surface") { root in
            try WorkspaceCompute.declare(.localMLX, root: root)
            _ = try ExperimentStore.create(name: "study", description: "", modelID: "mlx-community/gemma-3-4b-it-4bit")
            let (reference, _) = try plantDerived(root: root)
            let inspected = StudyArtifactHTTP.perform(attach: false,
                body: try JSONSerialization.data(withJSONObject: ["workspaceRoot": root.path, "artifact": reference]), workspaceRoot: root)
            #expect(inspected.status == "200 OK")
            let artifact = try JSONDecoder().decode(StudyArtifactAuthoring.Review.self, from: inspected.body)
            let reviewed = try DraftAuthoringSnapshot(workspaceRoot: root, name: "study")
            let request = try JSONSerialization.data(withJSONObject: ["workspaceRoot": root.path, "name": "study",
                "concept": "candour", "artifact": reference, "artifactSHA256": artifact.artifactSHA256,
                "sidecarSHA256": artifact.sidecarSHA256, "manifestFileSHA256": reviewed.file.sha256])
            let applied = StudyArtifactHTTP.perform(attach: true, body: request, workspaceRoot: root)
            #expect(applied.status == "200 OK")
            #expect(ExperimentStore.verify(try ExperimentStore.load(name: "study")).isEmpty)
            #expect(StudyArtifactHTTP.perform(attach: true, body: request, workspaceRoot: root).status == "412 Precondition Failed")
        }
    }

    @Test(arguments: ["tensor", "sidecar", "study"])
    func reviewedArtifactRefusesChangedBytes(change: String) throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "artifact-stale") { root in
            try WorkspaceCompute.declare(.localMLX, root: root)
            _ = try ExperimentStore.create(name: "study", description: "", modelID: "mlx-community/gemma-3-4b-it-4bit")
            let (reference, _) = try plantDerived(root: root)
            let artifact = try StudyArtifactAuthoring.inspect(reference, workspaceRoot: root)
            let reviewed = try DraftAuthoringSnapshot(workspaceRoot: root, name: "study")
            let file = change == "study" ? ExperimentStore.manifestURL("study")
                : root.appending(path: reference).appendingPathExtension(change == "tensor" ? "safetensors" : "json")
            var bytes = try Data(contentsOf: file)
            bytes.append(32)
            try bytes.write(to: file)
            let before = try Data(contentsOf: ExperimentStore.manifestURL("study"))
            #expect(throws: ExperimentError.self) {
                try StudyArtifactAuthoring.attach("candour", artifact: artifact, reviewed: reviewed)
            }
            #expect(try Data(contentsOf: ExperimentStore.manifestURL("study")) == before)
        }
    }

    @Test func artifactCLIRequiresExactlyTheReviewedStudyAndConcept() throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "artifact-cli") { root in
            try WorkspaceCompute.declare(.localMLX, root: root)
            _ = try ExperimentStore.create(name: "study", description: "", modelID: "mlx-community/gemma-3-4b-it-4bit")
            let (reference, _) = try plantDerived(root: root)
            let inspected = try StudyArtifactCLI.run(ExperimentCLIParser.parse(namespace: "experiment", ["inspect-artifact", reference]),
                workspaceRoot: root, sink: .discarding)
            let artifact = try StudyArtifactAuthoring.inspect(reference, workspaceRoot: root)
            #expect(inspected.payload["artifactSHA256"] == .string(artifact.artifactSHA256))
            let reviewed = try DraftAuthoringSnapshot(workspaceRoot: root, name: "study")
            let flags = ["--artifact", reference, "--artifact-sha256", artifact.artifactSHA256,
                "--sidecar-sha256", artifact.sidecarSHA256, "--manifest-sha256", reviewed.file.sha256]
            for arguments in [["attach-artifact", "study"] + flags,
                              ["attach-artifact", "study", "candour", "stray"] + flags] {
                #expect(throws: ExperimentError.self) {
                    try StudyArtifactCLI.run(ExperimentCLIParser.parse(namespace: "experiment", arguments), workspaceRoot: root, sink: .discarding)
                }
                #expect(try Data(contentsOf: ExperimentStore.manifestURL("study")) == reviewed.file.data)
            }
            let attached = try StudyArtifactCLI.run(ExperimentCLIParser.parse(namespace: "experiment", ["attach-artifact", "study", "candour"] + flags),
                workspaceRoot: root, sink: .discarding)
            #expect(attached.changed)
            #expect(ExperimentStore.verify(try ExperimentStore.load(name: "study")).isEmpty)
        }
    }

    @Test func reviewedArtifactKeepsScientificNormAdmission() throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "artifact-norms") { root in
            try WorkspaceCompute.declare(.localMLX, root: root)
            _ = try ExperimentStore.create(name: "study", description: "", modelID: "mlx-community/gemma-3-4b-it-4bit")
            let (reference, _) = try plantDerived(root: root, backfilled: false)
            let reviewed = try DraftAuthoringSnapshot(workspaceRoot: root, name: "study")
            let artifact = try StudyArtifactAuthoring.inspect(reference, workspaceRoot: root)
            do {
                _ = try StudyArtifactAuthoring.attach("candour", artifact: artifact, reviewed: reviewed)
                Issue.record("unmeasured norms must refuse")
            } catch let error as ExperimentError { #expect(error.reason.contains("residualNormSource")) }
            #expect(try Data(contentsOf: ExperimentStore.manifestURL("study")) == reviewed.file.data)
        }
    }

    @Test func readerDerivedVectorRefusesASourceConcept() throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "reader-attach") { root in
            try WorkspaceCompute.declare(.localMLX, root: root)
            _ = try ExperimentStore.create(
                name: "reader-study", description: "",
                modelID: "mlx-community/gemma-3-4b-it-4bit")
            let (reference, _) = try plantDerived(root: root)
            do {
                _ = try ExperimentStore.attachArtifact(
                    "candour", artifact: reference, sourceConcept: "honesty",
                    experimentName: "reader-study")
                Issue.record("a reader-derived direction has no source concept")
            } catch let error as ExperimentError {
                #expect(error.reason.contains("no source concept"))
                #expect(error.reason.contains("fitted RepE reader"))
                #expect(error.reason.contains("held-out accuracy"))
            }
        }
    }

    /// Not a defect of the artifact but a missing LIFECYCLE STEP, and the
    /// refusal names the verb that supplies it — cross-engine twin literal
    /// with `experiment_store.reader_derived_norm_backfill_refusal`.
    @Test func unbackfilledReaderVectorNamesTheBackfill() throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "reader-attach") { root in
            try WorkspaceCompute.declare(.localMLX, root: root)
            _ = try ExperimentStore.create(
                name: "reader-study", description: "",
                modelID: "mlx-community/gemma-3-4b-it-4bit")
            let (reference, _) = try plantDerived(root: root, backfilled: false)
            do {
                _ = try ExperimentStore.attachArtifact(
                    "candour", artifact: reference, experimentName: "reader-study")
                Issue.record("an un-backfilled reader vector has no denominator")
            } catch let error as ExperimentError {
                #expect(
                    error.reason
                        == "vector artifact '\(reference)' is a RepE-reader-derived "
                            + "direction with no residualNormSource — a reader "
                            + "measures a task template's LAT token, not a neutral "
                            + "corpus, so its reading direction is BORN without a "
                            + "denominator. Measure its residual norms on the "
                            + "pinned neutral corpus first and attach the NEW "
                            + "artifact: α in norm units is meaningless until the "
                            + "denominator is measured. "
                            + ResidualNormConvention.measureNormsRepair)
            }
        }
    }

    /// The sign rule is visible on the ATTACHED artifact, not only in the
    /// conversion. This reader was signed by HELD-OUT pair agreement, so its
    /// fitted direction ships unflipped even though the train class means read
    /// the other way — and that disagreement is stamped rather than discarded
    /// (review round 6, finding 1).
    @Test func attachedVectorCarriesTheHeldOutSignAndTheDisagreement() throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "reader-attach") { root in
            try WorkspaceCompute.declare(.localMLX, root: root)
            _ = try ExperimentStore.create(
                name: "reader-study", description: "",
                modelID: "mlx-community/gemma-3-4b-it-4bit")
            let (_, sidecar) = try plantDerived(root: root, orientation: -1)
            #expect(sidecar.readerProbeOrientation == -1)
            #expect(sidecar.trainHeldOutSignDisagreement == true)
            #expect(sidecar.readerLayer == 1)
            #expect(sidecar.readerTemplateID == "unnamed-scenario-v1")
            #expect(sidecar.readerSignConvention == "heldOutPairAgreement")
            #expect(sidecar.signConvention == "heldOutPairAgreement")
            #expect(sidecar.readerContrastMode == "supervisedContent")
        }
    }

    @Test func anAgreeingReaderStampsTheAgreement() throws {
        try ExperimentRootOverrideLock.withTempRoot(prefix: "reader-attach") { root in
            try WorkspaceCompute.declare(.localMLX, root: root)
            _ = try ExperimentStore.create(
                name: "reader-study", description: "",
                modelID: "mlx-community/gemma-3-4b-it-4bit")
            let (_, sidecar) = try plantDerived(root: root, orientation: 1)
            #expect(sidecar.trainHeldOutSignDisagreement == false)
        }
    }
}
