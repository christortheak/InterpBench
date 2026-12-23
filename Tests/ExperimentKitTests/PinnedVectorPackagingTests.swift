import Foundation
import SteeringKit
import Testing

@testable import ExperimentKit

/// A study whose concept is a pinned vector artifact packages, checks, and
/// freezes on what it really reads: the two vector files, and the source
/// concept's data only where the source method has any. Through 0.9.27 the Mac
/// asked for the concept's `stories.jsonl` instead and never packed the
/// vector.
@Suite(.serialized) struct PinnedVectorPackagingTests {

    private func fixture(_ name: String) throws -> [String: Any] {
        let url = CodeResources.compiledCheckoutPath.appending(
            components: "Tests", "Fixtures", "cross-engine", name)
        return try #require(
            try JSONSerialization.jsonObject(with: Data(contentsOf: url))
                as? [String: Any])
    }

    /// Both workspace seams: the store resolves against one, the file inputs
    /// a study names against the other.
    private func withTempWorkspace<T>(_ body: (URL) async throws -> T) async throws -> T {
        ExperimentRootOverrideLock.acquire()
        let temp = FileManager.default.temporaryDirectory
            .appending(component: "pinned-vector-\(UUID().uuidString)")
            .resolvingSymlinksInPath()
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
        ExperimentStore.rootOverride = temp
        WorkspaceRoot.programmaticOverride = temp
        defer {
            ExperimentStore.rootOverride = nil
            WorkspaceRoot.programmaticOverride = nil
            try? FileManager.default.removeItem(at: temp)
            ExperimentRootOverrideLock.release()
        }
        return try await body(temp)
    }

    private func write(_ root: URL, _ relative: String, _ text: String) throws {
        let url = root.appending(path: relative)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: url)
    }

    /// The report's draft: one lens direction attached, a sweep grid, and a
    /// logprobShift rule with a choice-prompts file.
    private func lensStudy(in root: URL) throws -> (ExperimentManifest, String) {
        let fixture = try fixture("jlens-attach.json")
        let artifact = try #require(fixture["artifact"] as? String)
        let encoded = try #require(fixture["tensorBase64"] as? String)
        let tensor = try #require(Data(base64Encoded: encoded))
        let cases = try #require(fixture["cases"] as? [[String: Any]])
        let sidecar = try #require(cases[0]["sidecarText"] as? String)
        try write(root, artifact + ".json", sidecar)
        try tensor.write(to: root.appending(path: artifact + ".safetensors"))
        try WorkspaceCompute.declare(.cluster, root: root)
        let model = try #require(fixture["modelID"] as? String)
        let revision = try #require(fixture["revision"] as? String)
        _ = try ExperimentStore.create(
            name: "lens-sweep", description: "", modelID: model, modelRevision: revision)
        var manifest = try ExperimentStore.attachArtifact(
            "unlike", artifact: artifact, experimentName: "lens-sweep")
        try write(root, "prompts/dev/dev.jsonl", "{\"id\":\"d1\",\"prompt\":\"hello\"}\n")
        try write(
            root, "prompts/dev/choice.jsonl",
            "{\"id\":\"c1\",\"prompt\":\"pick\",\"options\":[\"A\",\"B\"],\"target\":\"A\"}\n")
        try write(
            root, "prompts/batteries/sweep.jsonl", "{\"prompt\":\"1+1=\",\"answer\":\"2\"}\n")
        manifest.sweep = .init(
            layerFractions: [0.25, 0.5], alphas: [0.02, 0.04],
            devPromptsFile: "prompts/dev/dev.jsonl",
            batteryFile: "prompts/batteries/sweep.jsonl",
            selection: .init(
                objective: .init(
                    metric: "logprobShift",
                    choicePromptsFile: "prompts/dev/choice.jsonl")))
        try ExperimentStore.save(manifest)
        return (try ExperimentStore.load(name: "lens-sweep"), artifact)
    }

    private func packedFiles(_ bundle: URL) throws -> Set<String> {
        let process = Process()
        process.executableURL = URL(filePath: "/usr/bin/tar")
        process.arguments = ["-tzf", bundle.path]
        let pipe = Pipe()
        process.standardOutput = pipe
        try process.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        try #require(process.terminationStatus == 0)
        return Set(
            String(decoding: data, as: UTF8.self).split(separator: "\n").map(String.init)
                .filter { !$0.hasSuffix("/") }
                .map { $0.hasPrefix("./") ? String($0.dropFirst(2)) : $0 })
    }

    /// The reported failure (22 December 2026): verify is clean and the
    /// packager stops on a stories.jsonl a lens direction cannot have.
    @Test func aLensSweepStudyPackagesItsVectorAndNoStimuli() async throws {
        try await withTempWorkspace { root in
            let (manifest, artifact) = try lensStudy(in: root)
            #expect(ExperimentStore.verify(manifest).isEmpty)
            let packed = try packedFiles(try RunBundlePackager.packageExperiment(manifest))
            #expect(
                packed == [
                    "steerlab-bundle.json", "experiments/lens-sweep/experiment.json",
                    artifact + ".safetensors", artifact + ".json",
                    "prompts/dev/dev.jsonl", "prompts/dev/choice.jsonl",
                    "prompts/batteries/sweep.jsonl",
                ])
        }
    }

    // MARK: One list on both engines

    private func manifest(_ entry: [String: Any]) throws -> ExperimentManifest {
        try JSONDecoder().decode(
            ExperimentManifest.self,
            from: JSONSerialization.data(
                withJSONObject: try #require(entry["manifest"] as? [String: Any])))
    }

    @Test func everyKindOfConceptListsWhatThePythonEngineLists() async throws {
        let fixture = try fixture("pinned-vector-inputs.json")
        let cases = try #require(fixture["cases"] as? [[String: Any]])
        #expect(cases.count == 10)
        try await withTempWorkspace { root in
            for entry in cases {
                let label = entry["label"] as? String ?? "?"
                let expected = try #require(entry["entries"] as? [NSDictionary])
                let listed = ExperimentStore.pinnedInputEntries(try manifest(entry))
                    .filter { $0.label.hasPrefix("concept '") }
                    .map { item -> NSDictionary in
                        [
                            "path": String(item.url.path.dropFirst(root.path.count + 1)),
                            "label": item.label, "required": item.required,
                        ]
                    }
                #expect(listed == expected, "\(label)")
            }
        }
    }

    @Test func theAttachSentenceIsThePythonEngines() async throws {
        let fixture = try fixture("pinned-vector-inputs.json")
        let cases = try #require(fixture["advisories"] as? [[String: Any]])
        #expect(cases.count == 4)
        for entry in cases {
            #expect(
                ExperimentStore.conceptNotUsedAdvisory(
                    try manifest(entry),
                    concepts: try #require(entry["concepts"] as? [String]))
                    == entry["advisory"] as? String,
                "\(entry["label"] ?? "?")")
        }
    }

    // MARK: Packaging refusals

    private func refusal(_ body: () throws -> Void) throws -> LifecycleRefusal {
        do {
            try body()
        } catch let error as ExperimentError {
            return try #require(error.lifecycleRefusal, "\(error.reason) carries no gate")
        }
        throw ExperimentError(reason: "nothing was refused")
    }

    @Test(arguments: ["safetensors", "json"])
    func aMissingVectorFileIsATypedRefusalThatNamesIt(suffix: String) async throws {
        try await withTempWorkspace { root in
            let (_, artifact) = try lensStudy(in: root)
            try FileManager.default.removeItem(
                at: root.appending(path: "\(artifact).\(suffix)"))
            let outcome = await ExperimentCLIRunner(sink: .discarding).run(
                namespace: "remote",
                ["package", "lens-sweep", "--url", "http://127.0.0.1:9", "--json"])
            #expect(outcome.envelope.exitCode == 65)
            let error = try #require(outcome.envelope.error)
            #expect(error.code == "artifactPin")
            #expect(error.reason.contains("\(artifact).\(suffix)"))
            #expect(error.reason.contains("concept 'unlike' pinned vector artifact"))
            let repair = error.repairAction
            #expect(repair.hasPrefix("steerlab-cli cluster import --site <site> && "
                + "steerlab-cli experiment verify lens-sweep"))
            // The commands the repair prints exist, with the flag it prints.
            #expect(
                try ClusterCLIParser.parse(["import", "--site", "example"]).verb == .importRuns)
            #expect(ExperimentCLIParser.spec(namespace: "experiment", verb: "verify") != nil)
            #expect(
                ExperimentCLIParser.spec(namespace: "experiment", verb: "attach-artifact") != nil)
        }
    }

    @Test func anotherMissingInputAndOneOutsideTheWorkspaceAreTypedToo() async throws {
        try await withTempWorkspace { root in
            var (manifest, _) = try lensStudy(in: root)
            try FileManager.default.removeItem(at: root.appending(path: "prompts/dev/dev.jsonl"))
            let missing = try refusal { _ = try RunBundlePackager.packageExperiment(manifest) }
            #expect(missing.gate == .missingPrerequisite)
            #expect(missing.reason.contains("sweep dev prompts at"))
            #expect(missing.repairAction.contains("put the file back at that path"))

            let outside = FileManager.default.temporaryDirectory
                .appending(component: "outside-\(UUID().uuidString).jsonl")
            try Data("{}\n".utf8).write(to: outside)
            defer { try? FileManager.default.removeItem(at: outside) }
            manifest.sweep?.devPromptsFile = outside.path
            let external = try refusal { _ = try RunBundlePackager.packageExperiment(manifest) }
            #expect(external.gate == .missingPrerequisite)
            #expect(external.reason.contains("outside the workspace"))
            #expect(external.repairAction.contains("copy the file into the workspace"))
        }
    }

    // MARK: Data check

    private func rows(_ manifest: ExperimentManifest, _ root: URL) -> [String: DataRequirement] {
        Dictionary(
            uniqueKeysWithValues: StudyDataReadiness.requirements(
                for: manifest, workspaceRoot: root).map { ($0.id, $0) })
    }

    /// The report's draft: data check asked for stories and a validation set
    /// while verify said ready.
    @Test func dataCheckAsksALensDirectionForItsVectorOnly() async throws {
        try await withTempWorkspace { root in
            let (manifest, artifact) = try lensStudy(in: root)
            try write(root, "prompts/neutral/corpus.jsonl", "{\"text\":\"The sky is blue.\"}\n")
            var found = rows(manifest, root)
            #expect(found["concept:unlike:vector"]?.status == .present)
            #expect(found["concept:unlike:stimuli"] == nil)
            #expect(found["concept:unlike:validation"] == nil)
            #expect(found["concept:unlike:markers"]?.status == .optional)
            // The one thing this draft does lack.
            #expect(
                StudyDataReadiness.summary(Array(found.values)).blockers.map(\.id)
                    == ["taskPrompts"])
            #expect(ExperimentStore.verify(manifest).isEmpty)

            // Both commands see a changed file, and a missing one.
            let sidecar = root.appending(path: artifact + ".json")
            var bytes = try Data(contentsOf: sidecar)
            bytes.append(32)
            try bytes.write(to: sidecar)
            found = rows(manifest, root)
            #expect(found["concept:unlike:vector"]?.status == .invalid)
            #expect(!ExperimentStore.verify(manifest).isEmpty)
            try FileManager.default.removeItem(at: sidecar)
            found = rows(manifest, root)
            #expect(found["concept:unlike:vector"]?.status == .missing)
            #expect(found["concept:unlike:vector"]?.detail.contains(artifact + ".json") == true)
            #expect(!ExperimentStore.verify(manifest).isEmpty)
        }
    }

    @Test func dataCheckReadsADerivedVectorsSourceConcept() async throws {
        let fixture = try fixture("pinned-vector-inputs.json")
        let cases = try #require(fixture["cases"] as? [[String: Any]])
        try await withTempWorkspace { root in
            try write(root, "prompts/concepts/french/positive.jsonl", "{\"text\":\"bonjour\"}\n")
            try write(root, "prompts/concepts/french/negative.jsonl", "{\"text\":\"hello\"}\n")
            try write(
                root, "prompts/concepts/french/validation.jsonl",
                "{\"text\":\"a cafe\",\"expresses\":true}\n")
            let paired = try #require(
                cases.first { $0["label"] as? String == "paired-source-other-name" })
            let found = rows(try manifest(paired), root)
            #expect(found["concept:french-v2:stimuli"]?.status == .present)
            #expect(found["concept:french-v2:stimuli"]?.path.hasPrefix("prompts/concepts/french/") == true)
            #expect(found["concept:french-v2:validation"]?.status == .present)
            #expect(found["concept:french-v2:vector"]?.status == .missing)
            let stories = try #require(
                cases.first { $0["label"] as? String == "grand-mean-source-other-name" })
            #expect(
                rows(try manifest(stories), root)["concept:fear-v2:stimuli"]?.path
                    == "prompts/emotions/fear/stories.jsonl")
        }
    }

    // MARK: Attach

    @Test(arguments: [true, false])
    func attachSaysWhenTheStudyTypeWillNotUseTheVector(comparison: Bool) async throws {
        try await withTempWorkspace { root in
            var (manifest, artifact) = try lensStudy(in: root)
            if comparison {
                manifest.studyType = "agentComparison"
                try ExperimentStore.save(manifest)
            }
            let reviewed = try DraftAuthoringSnapshot(workspaceRoot: root, name: "lens-sweep")
            let review = try StudyArtifactAuthoring.inspect(artifact, workspaceRoot: root)
            let outcome = await ExperimentCLIRunner(sink: .discarding).run(
                namespace: "experiment",
                [
                    "attach-artifact", "lens-sweep", "unlike", "--artifact", artifact,
                    "--artifact-sha256", review.artifactSHA256,
                    "--sidecar-sha256", review.sidecarSHA256,
                    "--manifest-sha256", reviewed.file.sha256,
                ])
            #expect(outcome.exitCode == 0)
            #expect(
                (outcome.envelope.advisories ?? []).map(\.code)
                    == (comparison ? ["conceptNotUsedByStudyType"] : []))

            try write(root, "prompts/concepts/french/positive.jsonl", "{\"text\":\"bonjour\"}\n")
            try write(root, "prompts/concepts/french/negative.jsonl", "{\"text\":\"hello\"}\n")
            let ordinary = await ExperimentCLIRunner(sink: .discarding).run(
                namespace: "experiment", ["attach", "lens-sweep", "french"])
            #expect(ordinary.exitCode == 0)
            #expect(
                (ordinary.envelope.advisories ?? []).map(\.code)
                    == (comparison ? ["conceptNotUsedByStudyType"] : []))
        }
    }

    // MARK: Freeze

    /// Freeze keeps the vector's bytes beside the frozen study, leaves the
    /// pin where it was, and does not ask git about a file under runs/.
    @Test func freezeKeepsACopyOfTheVectorAndTheStudyStillPackages() async throws {
        try await withTempWorkspace { root in
            var (manifest, artifact) = try lensStudy(in: root)
            manifest.sweep = nil
            let tasks = "prompts/tasks/items.jsonl"
            try write(root, tasks, "{\"id\":\"t1\",\"text\":\"decide\"}\n")
            manifest.taskPromptsFile = tasks
            manifest.taskPromptsHash = ExperimentStore.sha256Hex(
                try Data(contentsOf: root.appending(path: tasks)))
            try ExperimentStore.save(manifest)
            #expect(
                !ExperimentStore.pinnedInputPaths(manifest).contains {
                    $0.path.contains("/runs/")
                })
            // Forced: no validate run exists in this temporary workspace.
            let frozen = try ExperimentStore.freeze(name: "lens-sweep", force: true)
            #expect(frozen.concepts.first?.vectorArtifact?.path == artifact)
            for suffix in ["safetensors", "json"] {
                let kept = "experiments/lens-sweep/pinned/vector-unlike.\(suffix)"
                #expect(
                    try Data(contentsOf: root.appending(path: kept))
                        == Data(contentsOf: root.appending(path: "\(artifact).\(suffix)")))
            }
            #expect(ExperimentStore.verify(frozen).isEmpty)
            let packed = try packedFiles(try RunBundlePackager.packageExperiment(frozen))
            #expect(packed.contains(artifact + ".safetensors"))
            #expect(packed.contains("experiments/lens-sweep/pinned/vector-unlike.json"))
        }
    }

    // MARK: The engine takes the Mac's bundle

    /// The bundle this Mac made, given to the Python engine: a dry run of
    /// `--verb sweep` accepts it, and it unpacks into an empty root and into
    /// one that already holds the vector. No model is loaded.
    @Test func thePythonEngineAdmitsTheMacsBundleForASweep() async throws {
        try await withTempWorkspace { root in
            let (manifest, artifact) = try lensStudy(in: root)
            let bundle = try RunBundlePackager.packageExperiment(manifest)
            let server = CodeResources.compiledCheckoutPath.appending(component: "Server")
            let local = server.appending(path: ".venv.nosync/bin/python").path
            let executable = ProcessInfo.processInfo.environment["STEERLAB_TEST_PYTHON"]
                ?? (FileManager.default.isExecutableFile(atPath: local) ? local : "python3")
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
            process.currentDirectoryURL = server
            process.arguments = [
                executable, "-c", """
                    import json, os, sys
                    bundle, target, artifact = sys.argv[1:]
                    os.makedirs(target)
                    os.environ["STEERLAB_ROOT"] = target
                    from steerlab_server.api import submissions
                    from steerlab_server.api.jobs import DurableJobStore, JobManager
                    from steerlab_server.experiment import bundles
                    from steerlab_server.experiment.manifest import Manifest
                    jobs = JobManager(DurableJobStore(target + "-jobs.sqlite"))
                    sent = submissions.submit_run_bundle(
                        bundle, verb="sweep", jobs=jobs, executor="local",
                        target_root=target, dry_run=True)
                    first = bundles.import_bundle(bundle, target_root=target, allow_overwrite=True)
                    again = bundles.import_bundle(bundle, target_root=target, allow_overwrite=True)
                    study = Manifest.load("lens-sweep", target)
                    print(json.dumps({
                        "dryRun": sent.dry_run, "verb": sent.verb,
                        "landed": artifact + ".safetensors" in first["extracted"],
                        "kept": sorted(again["alreadyPresent"]),
                        "violations": study.verify(target)}))
                    """, bundle.path, root.appending(component: "engine").path, artifact,
            ]
            var environment = ProcessInfo.processInfo.environment
            environment["PYTHONPATH"] = server.path
            environment["HF_HUB_OFFLINE"] = "1"
            process.environment = environment
            let output = Pipe()
            let errors = root.appending(component: "stderr.txt")
            FileManager.default.createFile(atPath: errors.path, contents: nil)
            process.standardOutput = output
            process.standardError = try FileHandle(forWritingTo: errors)
            try process.run()
            let data = output.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            let diagnostics = try String(contentsOf: errors, encoding: .utf8)
            try #require(
                process.terminationStatus == 0,
                "\(diagnostics)\nSet TEST_RUNNER_STEERLAB_TEST_PYTHON=<engine python> before xcodebuild.")
            let line = try #require(
                String(decoding: data, as: UTF8.self).split(separator: "\n").last)
            let answer = try #require(
                try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
            #expect(answer["dryRun"] as? Bool == true)
            #expect(answer["verb"] as? String == "sweep")
            #expect(answer["landed"] as? Bool == true)
            #expect(answer["kept"] as? [String] == [artifact + ".json", artifact + ".safetensors"])
            #expect(answer["violations"] as? [String] == [])
        }
    }
}
