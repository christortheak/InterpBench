import Foundation
import SteeringKit

/// A condition's steering slot against the layers its vector will have,
/// before the run.
///
/// A study condition that steers on a slot of its own (no agent) names a
/// layer. The run refuses one the vector does not have
/// (`ExperimentTasks.injections(for:extractions:)`), but that used to be the
/// first place it was met: when the run reached that condition, after the
/// conditions before it had been measured. This says the same sentence
/// earlier, in three places:
///
/// - where the slot is WRITTEN (`ExperimentStore.upsertCondition`, and the
///   Playground's capture);
/// - at `verify` on a draft, so `freeze` refuses it, and for a study frozen
///   before the rule at submission and at run start, before the queue and
///   the model load (`refusal`), with a `refusedWhenRun` note on its
///   `verify` (`frozenAdvisory`);
/// - at run start once the run HAS its vectors and before the first
///   condition is measured (`refuseAgainstVectors`), which is exact.
///
/// The first two need the vector's depth before there is a vector, and it
/// is known only sometimes:
///
/// - a concept pinned to a vector file has exactly that file's layers, read
///   from its sidecar;
/// - a concept the run derives again has the model's depth, which is known
///   when the vectors this workspace already holds for that model agree on
///   one (`SweepPanelModel.cachedLayerCount`, the lookup `set-sweep-grid`
///   uses);
/// - anything else decides nothing here: no vectors for the model yet,
///   vectors that disagree, a method whose vectors are partial by
///   construction, or a concept that is not attached. The run-start check
///   still catches it.
///
/// An ablating slot covers every layer and is not judged by its layer, and
/// a study whose declared type keeps its concept conditions inert has no
/// slot that runs. Server twin: `condition_slot_layers`, same sentences.
public enum ConditionSlotLayers {
    /// One slot outside its vector: the sentence, and where the depth was
    /// read, said in the repair so a wrong depth can be traced to its files.
    public struct Finding: Sendable, Equatable {
        public let sentence: String
        public let source: String
    }

    static let pinnedSource = "the vector file its concept is pinned to"

    static func workspaceSource(_ modelID: String) -> String {
        "the vectors this workspace holds for \(modelID)"
    }

    /// The layer count the pinned artifact's sidecar states, or nil.
    private static func pinnedDepth(
        _ pin: ExperimentManifest.ConceptRef.VectorArtifactPin, workspaceRoot: URL
    ) -> Int? {
        guard !pin.path.isEmpty else { return nil }
        let url = workspaceRoot.appending(path: pin.path).appendingPathExtension("json")
        // A missing or unreadable pin is verify's own violation.
        guard let data = try? Data(contentsOf: url),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let number = object["layerCount"] as? NSNumber,
            CFGetTypeID(number) != CFBooleanGetTypeID(),
            let count = object["layerCount"] as? Int, count > 0
        else { return nil }
        return count
    }

    /// Every steering slot of `manifest`'s conditions (or of `conditions`)
    /// at a layer its vector will not have. Empty when nothing is known to
    /// be outside. The workspace is scanned at most once, and only when a
    /// slot needs the model's depth. A pinned file is read under
    /// `workspaceRoot`; the model's depth comes from the active workspace's
    /// vector catalog, which is the same workspace at every call site.
    public static func findings(
        _ manifest: ExperimentManifest, workspaceRoot: URL = ExperimentStore.workspaceRoot,
        conditions: [ExperimentManifest.Condition]? = nil
    ) -> [Finding] {
        // Only conditions a run executes (`ExperimentTasks.runImpl`): a
        // study with agent arms runs its baseline and its agents, and
        // carries its conditions without running them.
        guard manifest.variantConditions.isEmpty,
            ExperimentStore.conceptMachineryOperative(manifest)
        else { return [] }
        var modelDepth: Int??
        func depth(of concept: String) -> (Int, String)? {
            guard let ref = manifest.concepts.first(where: { $0.name == concept }) else {
                return nil
            }
            if ref.options.method == .pinnedArtifact {
                guard let pin = ref.vectorArtifact,
                    let count = pinnedDepth(pin, workspaceRoot: workspaceRoot)
                else { return nil }
                return (count, pinnedSource)
            }
            if SteeringVectorSidecar.partialDepthMethods.contains(ref.options.method.rawValue) {
                return nil
            }
            if modelDepth == nil {
                modelDepth = .some(
                    manifest.modelID.isEmpty
                        ? nil
                        : SweepPanelModel.cachedLayerCount(
                            modelID: manifest.modelID,
                            // An empty revision is no revision, as on the
                            // server.
                            revision: manifest.modelRevision.flatMap {
                                $0.isEmpty ? nil : $0
                            }))
            }
            guard let known = modelDepth ?? nil, known > 0 else { return nil }
            return (known, workspaceSource(manifest.modelID))
        }
        var found: [Finding] = []
        for condition in conditions ?? manifest.conditions {
            for slot in condition.slots where slot.effectiveMode != .ablate {
                guard let (count, source) = depth(of: slot.concept),
                    let problem = slot.steeringLayerProblem(layerCount: count)
                else { continue }
                found.append(
                    Finding(
                        sentence: "condition '\(condition.name)': \(problem)", source: source))
            }
        }
        return found
    }

    /// The sentences alone, for `verify` on a draft.
    public static func problems(
        _ manifest: ExperimentManifest, workspaceRoot: URL = ExperimentStore.workspaceRoot
    ) -> [String] {
        findings(manifest, workspaceRoot: workspaceRoot).map(\.sentence)
    }

    /// What to do about `found`.
    public static func repair(
        _ name: String, found: [Finding], frozen: Bool
    ) -> String {
        let program = ExperimentCLIHelp.program
        var sources: [String] = []
        for finding in found where !sources.contains(finding.source) {
            sources.append(finding.source)
        }
        let readFrom = "the layers are read from " + sources.joined(separator: " and ")
        let target = frozen ? "\(name)-v2" : name
        let again =
            "\(program) experiment declare-condition \(target) <condition> "
            + "--slots <concept>:<layer>:<alpha> --alpha-units norm|raw"
        if frozen {
            return "duplicate the study, declare the condition again in the copy "
                + "with a layer its vector has, then validate and freeze the copy: "
                + "\(program) experiment duplicate \(name) \(target), then \(again) "
                + "(\(readFrom))"
        }
        return "declare the condition again with a layer its vector has (the "
            + "same name replaces it): \(again) (\(readFrom))"
    }

    /// The refusal a step that runs the study gives on its conditions'
    /// slots, or nil: at submission and at run start, before the queue and
    /// the model load. Server twin: `condition_slot_layers.refusal`.
    public static func refusal(
        _ manifest: ExperimentManifest, workspaceRoot: URL = ExperimentStore.workspaceRoot
    ) -> ExperimentError? {
        let found = findings(manifest, workspaceRoot: workspaceRoot)
        guard !found.isEmpty else { return nil }
        return .refusing(
            .studyDeclaration, found.map(\.sentence).joined(separator: "; "),
            repair: repair(manifest.name, found: found, frozen: manifest.status != .draft))
    }

    /// What `verify` says of a frozen study with such a slot: it still
    /// verifies, so its runs stay readable, and the reader learns here that
    /// running it needs a corrected duplicate (advisory `refusedWhenRun`).
    /// Server twin: `condition_slot_layers.frozen_advisory`.
    public static func frozenAdvisory(
        _ manifest: ExperimentManifest, workspaceRoot: URL = ExperimentStore.workspaceRoot
    ) -> String? {
        guard manifest.status != .draft else { return nil }
        let found = findings(manifest, workspaceRoot: workspaceRoot)
        guard !found.isEmpty else { return nil }
        return "this study will be refused when its run is submitted or started, because "
            + found.map(\.sentence).joined(separator: "; ") + ". To run it: "
            + repair(manifest.name, found: found, frozen: true)
    }

    /// Refuse to write `condition` into `manifest` when it steers at a layer
    /// its vector will not have. Server twin:
    /// `condition_slot_layers.refuse_declared`.
    static func refuseDeclared(
        _ condition: ExperimentManifest.Condition, in manifest: ExperimentManifest,
        workspaceRoot: URL = ExperimentStore.workspaceRoot
    ) throws {
        let found = findings(manifest, workspaceRoot: workspaceRoot, conditions: [condition])
        guard !found.isEmpty else { return }
        throw ExperimentError.refusing(
            .studyDeclaration, found.map(\.sentence).joined(separator: "; "),
            repair: repair(manifest.name, found: found, frozen: false))
    }

    /// Run start, once the run has its vectors and before the first
    /// condition is measured: every steering slot against the vector it will
    /// steer with. Exact, where the checks above go by a depth read from
    /// files. Throws what the condition itself would throw when the run
    /// reached it. A slot whose concept has no vector is left to the refusal
    /// that names that. `layerCount` answers a concept's vector depth, or
    /// nil when the run has no vector for it.
    static func refuseAgainstVectors(
        _ conditions: [ExperimentManifest.Condition], layerCount: (String) -> Int?
    ) throws {
        for condition in conditions {
            for slot in condition.slots {
                guard let count = layerCount(slot.concept),
                    let problem = slot.steeringLayerProblem(layerCount: count)
                else { continue }
                throw ExperimentError(
                    reason: "condition '\(condition.name)': \(problem); "
                        + ExperimentManifest.Condition.Slot.steeringLayerRepair)
            }
        }
    }
}
