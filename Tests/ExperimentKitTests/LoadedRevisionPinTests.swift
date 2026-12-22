import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import ExperimentKit
@testable import SteeringKit

/// An empty model pin takes the commit the container was loaded from, not
/// what the cache's branch names by then (server twin: the loader's own
/// `revision`, in `test_a_moved_branch_is_not_the_model_a_sweep_measured`).
@Suite(.serialized) struct LoadedRevisionPinTests {
    private func container(_ folder: String) -> ModelContainer {
        ModelContainer(
            context: ModelContext(
                configuration: ModelConfiguration(directory: URL(filePath: folder)),
                model: NoModel(), processor: StandInUserInputProcessor(),
                tokenizer: NoTokenizer()))
    }

    @Test func anEmptyPinTakesTheCommitThatWasLoaded() async throws {
        let root = FileManager.default.temporaryDirectory
            .appending(component: "loaded-revision-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        ExperimentRootOverrideLock.acquire()
        ExperimentStore.rootOverride = root
        defer {
            ExperimentStore.rootOverride = nil
            ExperimentRootOverrideLock.release()
        }
        let loaded = String(repeating: "c3", count: 20)
        let model = container("/hub/models--org--m/snapshots/\(loaded)")
        var study = try ExperimentStore.create(name: "s", description: "", modelID: "org/m")
        #expect(study.modelRevision == nil)
        try await ExperimentTasks.pinLoadedRevision(of: model, into: &study)
        #expect(study.modelRevision == loaded)
        #expect(try ExperimentStore.load(name: "s").modelRevision == loaded)

        // A revision the study names is left as it is.
        study = try ExperimentStore.setModelRevision("main", experimentName: "s")
        try await ExperimentTasks.pinLoadedRevision(of: model, into: &study)
        #expect(try ExperimentStore.load(name: "s").modelRevision == "main")

        // A load from no snapshot folder says nothing, and this cache holds
        // no such model either.
        study = try ExperimentStore.setModelRevision("", experimentName: "s")
        study.modelID = "org/no-such-model"
        try await ExperimentTasks.pinLoadedRevision(of: container("/models/m"), into: &study)
        #expect(study.modelRevision == nil)
    }
}

/// A container needs a model and a tokenizer; neither is asked anything here.
private final class NoModel: Module, LanguageModel {
    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        .tokens(input.text)
    }
    func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
}

private struct NoTokenizer: Tokenizer {
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}
