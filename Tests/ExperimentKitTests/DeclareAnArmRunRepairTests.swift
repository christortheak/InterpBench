import Foundation
import SteeringKit
import Testing

@testable import ExperimentKit

/// The run's own refusal of a concept study with no measured arm prints a
/// `declare-condition` command. `declare-condition --slots` requires
/// `--alpha-units`, and the printed command left it out (until 2026-12-08),
/// so typing it as printed was refused as malformed. Here the run is
/// refused, and its repair is typed as printed and declares the arm.
///
/// Its own suite because this refusal is raised after the run has set up
/// the GPU runtime; `HeadlessAuthoringTests` holds the same check for the
/// commands that are printed without one.
@Suite(.serialized) struct DeclareAnArmRunRepairTests {

    func withTempRoot<T>(_ body: (URL) async throws -> T) async throws -> T {
        ExperimentRootOverrideLock.acquire()
        let temp = FileManager.default.temporaryDirectory
            .appending(component: "declare-arm-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(
            at: temp, withIntermediateDirectories: true)
        // The run reads its task prompts under the workspace root, the
        // study under the store's.
        WorkspaceRoot.programmaticOverride = temp
        ExperimentStore.rootOverride = temp
        defer {
            ExperimentStore.rootOverride = nil
            WorkspaceRoot.programmaticOverride = nil
            try? FileManager.default.removeItem(at: temp)
            ExperimentRootOverrideLock.release()
        }
        return try await body(temp)
    }

    @discardableResult
    func invoke(_ args: [String]) async -> ExperimentCLIOutcome {
        await ExperimentCLIRunner(sink: .discarding)
            .run(namespace: "experiment", args)
    }

    @Test func theRunsRepairForAStudyWithNoArmIsAcceptedAsPrinted() async throws {
        try await withTempRoot { root in
            #expect(
                await invoke(["create", "study", "--model", HeadlessAuthoringTests.model])
                    .exitCode == 0)
            let concepts = root.appending(components: "prompts", "concepts")
            try FileManager.default.createDirectory(
                at: concepts, withIntermediateDirectories: true)
            try FileManager.default.copyItem(
                at: CodeResources.compiledCheckoutPath.appending(
                    components: "prompts", "concepts", "french"),
                to: concepts.appending(component: "french"))
            #expect(await invoke(["attach", "study", "french"]).exitCode == 0)
            let prompts = root.appending(components: "prompts", "cases", "items.jsonl")
            try FileManager.default.createDirectory(
                at: prompts.deletingLastPathComponent(), withIntermediateDirectories: true)
            try HeadlessAuthoringTests.taskPrompts.write(
                to: prompts, atomically: true, encoding: .utf8)
            #expect(
                await invoke(["pin-prompts", "study", "prompts/cases/items.jsonl"])
                    .exitCode == 0)

            var repair = ""
            do {
                _ = try await ExperimentTasks.run(experimentName: "study")
                Issue.record("a study with no measured arm ran")
            } catch let error as ExperimentError {
                #expect(error.lifecycleRefusal?.gate == .inertConditions)
                repair = error.lifecycleRefusal?.repairAction ?? ""
            }
            #expect(
                repair.contains("--slots <concept>:<layer>:<alpha> --alpha-units norm|raw"),
                "\(repair)")
            let arguments = try #require(
                HeadlessAuthoringTests.typed(repair, study: "study"))
            let declared = await invoke(arguments)
            #expect(declared.envelope.exitCode == 0, "\(arguments) -> \(declared.envelope)")
            let authored = try ExperimentStore.load(name: "study")
            #expect(authored.conditions.contains { $0.name == "arm" })
        }
    }
}
