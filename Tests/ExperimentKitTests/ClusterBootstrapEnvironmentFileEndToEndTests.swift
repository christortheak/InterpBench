import Foundation
import Testing

@testable import ExperimentKit

/// Public issue #18, end to end: the Mac's operations against the REAL
/// `Server/scripts/bootstrap.sh`, with no cluster and no network.
///
/// Every other test of this contract scripts one side or the other. Here the
/// commands the client composes are run for real — the read of the installed
/// file, the dry run, the push of the render, and the bootstrap itself — by a
/// stand-in for the SSH hop that hands each remote command to a local shell
/// whose HOME is a temporary folder. conda and the environment's interpreter
/// are stand-ins that do nothing, so the steps before the environment file
/// merely succeed; the environment-file step is the real one.
///
/// What it proves is the thing neither half can prove alone: that the digest
/// the plan records is the digest the script checks, that the words the client
/// composes are words the script accepts, and that a site kept by hand moves
/// under its profile by the reviewed route and by no other.
struct ClusterBootstrapEnvironmentFileEndToEndTests {

    // MARK: The stand-in site

    /// The SSH hop, without SSH: the last word of each composed argv is what
    /// the account's login shell would be handed, so that is what is run.
    private struct LocalSiteShell: ClusterShellRunner {
        var home: URL
        var path: String

        func run(_ argv: [String]) async -> ClusterShellResult {
            guard let remote = argv.last else { return ClusterShellResult(exitCode: 127) }
            let process = Process()
            process.executableURL = URL(filePath: "/bin/bash")
            process.arguments = ["-c", remote]
            // No SLURM_JOB_ID and no STEERLAB_*: nothing of this machine's.
            process.environment = ["HOME": home.path, "PATH": path, "USER": "tester"]
            let pipe = Pipe()
            process.standardOutput = pipe
            process.standardError = pipe
            do { try process.run() } catch {
                return ClusterShellResult(exitCode: 127, lines: ["\(error)"])
            }
            let output = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            var lines = String(decoding: output, as: UTF8.self)
                .split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
            if lines.last == "" { lines.removeLast() }
            return ClusterShellResult(exitCode: process.terminationStatus, lines: lines)
        }
    }

    private struct Site {
        var root: URL
        var home: URL
        var profile: ClusterSiteProfile
        var configuration: ClusterProvisioningConfiguration
        var operations: ClusterProvisioningOperations

        var environmentFile: URL { home.appending(component: "steerlab-cluster.env") }
        func installed() throws -> String {
            try String(contentsOf: environmentFile, encoding: .utf8)
        }
        func configuration(replace: Bool) -> ClusterProvisioningConfiguration {
            var configuration = configuration
            configuration.replaceEnvironmentFile = replace
            return configuration
        }
    }

    private static var checkout: URL {
        URL(filePath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func executable(_ url: URL, _ body: String) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try ("#!/bin/sh\n" + body).write(to: url, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755], ofItemAtPath: url.path)
    }

    private func makeSite(extraExports: [ClusterSiteProfile.ExtraExport]? = nil) throws -> Site {
        let root = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-env-e2e-\(UUID().uuidString)")
        let home = root.appending(component: "home")
        try FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
        let prefix = root.appending(component: "envprefix")
        try executable(prefix.appending(components: "bin", "python"), "exit 0\n")
        let fakebin = root.appending(component: "fakebin")
        try executable(fakebin.appending(component: "conda"), "exit 0\n")

        var profile = ClusterSiteProfile(
            name: "End to end",
            transport: .ssh(
                host: "login.example.edu", proxyJump: nil, remotePort: 8080,
                vpnExpected: false),
            topology: .loginDaemon,
            scheduler: .slurm(
                ClusterSiteProfile.SlurmSiteData(
                    partitions: [.init(name: "batch", maxWalltimeHours: 24)],
                    defaultPartition: "batch")),
            constraints: ClusterSiteProfile.SiteConstraints(
                storageRoots: [
                    "workspace": root.appending(component: "ws").path,
                    "hfCache": root.appending(component: "hf").path,
                ]))
        profile.environment.extraExports = extraExports

        var configuration = ClusterProvisioningConfiguration()
        configuration.remoteRepoPath = Self.checkout.path
        configuration.envPrefix = prefix.path
        configuration.bootstrapExecutionTarget = .sshHost
        let shell = LocalSiteShell(home: home, path: "\(fakebin.path):/usr/bin:/bin")
        return Site(
            root: root, home: home, profile: profile, configuration: configuration,
            operations: ClusterProvisioningOperations(
                shell: shell, secrets: NoSecrets()))
    }

    private struct NoSecrets: ClusterSecretStore {
        func token(forKey key: String) -> String? { nil }
        func hasToken(forKey key: String) -> Bool { false }
        func store(_ token: String, forKey key: String) throws {}
        func removeToken(forKey key: String) {}
    }

    private func sha(_ text: String) -> String {
        ClusterSupportPaths.sha256Hex(Data(text.utf8))
    }

    /// Plan, then apply exactly that plan.
    private func planAndApply(
        _ site: Site, replace: Bool = false, profile: ClusterSiteProfile? = nil
    ) async throws -> (plan: ClusterBootstrapPlanOutcome, applied: ClusterBootstrapApplyOutcome) {
        let profile = profile ?? site.profile
        let configuration = site.configuration(replace: replace)
        let plan = await site.operations.bootstrapPlan(
            site: profile, configuration: configuration)
        #expect(plan.outcome.succeeded, "\(plan.outcome.message)\n\(plan.outcome.transcript)")
        let applied = try await site.operations.bootstrapApply(
            site: profile, configuration: configuration,
            reviewedPlanHash: plan.planHash,
            expectedInstalledEnvironment: plan.expectedInstalledEnvironment)
        return (plan, applied)
    }

    // MARK: The walk

    /// A site from first bootstrap to a hand edit to a reviewed replacement.
    @Test func aSiteKeptByHandMovesUnderItsProfileOnlyByTheReviewedRoute() async throws {
        let site = try makeSite()
        defer { try? FileManager.default.removeItem(at: site.root) }
        let render = ClusterEnvironmentRenderer.renderEnvFile(site.profile)

        // 1. First bootstrap: nothing is installed, so the render is.
        let first = try await planAndApply(site)
        #expect(first.plan.environmentFile?.state == .absent)
        #expect(first.plan.environmentFile?.disposition == .install)
        // The script's own dry run agrees with the client's comparison.
        #expect(first.plan.report?.envFileOutcome == "installed")
        #expect(first.plan.report?.envFileInstalledSha256 == "absent")
        #expect(first.applied.outcome.succeeded, "\(first.applied.outcome.transcript)")
        #expect(first.applied.report?.envFileOutcome == "installed")
        #expect(first.applied.environmentFile?.disposition == .installed)
        #expect(first.applied.outcome.message.contains("was installed from the profile's render"))
        #expect(try site.installed() == render)

        // 2. Unchanged: a second run finds the render already there.
        let again = try await planAndApply(site)
        #expect(again.plan.environmentFile?.state == .identical)
        #expect(again.plan.report?.envFileOutcome == "unchanged")
        #expect(again.applied.report?.envFileOutcome == "unchanged")
        #expect(again.applied.report?.steps["envFile"] == "ok")
        #expect(again.applied.environmentFile?.disposition == .unchanged)
        #expect(try site.installed() == render)

        // 3. The site is edited by hand; the profile then gains a storage
        //    role. This is the issue: the profile's change is not in the file.
        let handKept = render
            .replacingOccurrences(of: "export HF_HUB_OFFLINE=1", with: "export HF_HUB_OFFLINE=0")
            + "export STEERLAB_MAX_LOADED_MODELS=2\n"
            + "export EXAMPLE_API_TOKEN=\"never-show-this-value-37\"\n"
        try handKept.write(to: site.environmentFile, atomically: true, encoding: .utf8)
        var changed = site.profile
        changed.constraints.storageRoots["lensLibrary"] =
            site.root.appending(component: "lenses").path
        let changedRender = ClusterEnvironmentRenderer.renderEnvFile(changed)
        #expect(changedRender.contains("STEERLAB_LENS_LIBRARY_ROOT"))

        // A plain plan + apply KEEPS the file, and says so.
        let kept = try await planAndApply(site, profile: changed)
        let keptFile = try #require(kept.plan.environmentFile)
        #expect(keptFile.state == .differs)
        #expect(keptFile.disposition == .keep)
        #expect(keptFile.onlyOnSite.map(\.name) == ["STEERLAB_MAX_LOADED_MODELS", "EXAMPLE_API_TOKEN"])
        #expect(keptFile.onlyInProfile.map(\.name) == ["STEERLAB_LENS_LIBRARY_ROOT"])
        #expect(keptFile.changed.map(\.name) == ["HF_HUB_OFFLINE"])
        #expect(kept.plan.report?.envFileOutcome == "kept")
        #expect(kept.plan.report?.envFileInstalledSha256 == sha(handKept))
        // The real script's dry-run line is true too: it does not say install.
        let scriptLine = try #require(
            kept.plan.outcome.transcript.first { $0.contains("[envFile]") })
        #expect(scriptLine.contains("KEEP"))
        #expect(!kept.plan.outcome.transcript.contains { $0.contains("[envFile]         install") })
        #expect(kept.applied.outcome.succeeded)
        #expect(kept.applied.report?.envFileOutcome == "kept")
        #expect(kept.applied.report?.steps["envFile"] == "skipped")
        #expect(kept.applied.environmentFile?.disposition == .kept)
        #expect(kept.applied.outcome.message.contains("was KEPT"))
        #expect(try site.installed() == handKept, "a plain apply replaces nothing")
        let everything = kept.plan.outcome.transcript.joined(separator: "\n")
            + kept.applied.outcome.transcript.joined(separator: "\n")
            + kept.plan.outcome.message + kept.applied.outcome.message
        #expect(!everything.contains("never-show-this-value-37"))

        // 4. A replacement is planned against the file as it is — and the
        //    file is then edited again. The apply is refused, and nothing ran.
        let replacing = site.configuration(replace: true)
        let stale = await site.operations.bootstrapPlan(
            site: changed, configuration: replacing)
        #expect(stale.outcome.succeeded, "\(stale.outcome.transcript)")
        #expect(stale.environmentFile?.disposition == .replace)
        #expect(stale.expectedInstalledEnvironment == sha(handKept))
        #expect(stale.report?.envFileOutcome == "replaced")
        let editedAgain = handKept + "export LATER_EDIT=1\n"
        try editedAgain.write(to: site.environmentFile, atomically: true, encoding: .utf8)
        do {
            _ = try await site.operations.bootstrapApply(
                site: changed, configuration: replacing, reviewedPlanHash: stale.planHash,
                expectedInstalledEnvironment: stale.expectedInstalledEnvironment)
            Issue.record("a file the plan did not see was replaced")
        } catch let error as ClusterLifecycleError {
            #expect(error.code == "environmentFileChanged")
        }
        #expect(try site.installed() == editedAgain)
        #expect(
            try FileManager.default.contentsOfDirectory(atPath: site.home.path)
                .filter { $0.contains(".previous-") }.isEmpty)

        // 5. Planned again against the file as it now is, the replacement
        //    applies: the render is installed, and the old bytes are kept.
        let replaced = try await planAndApply(site, replace: true, profile: changed)
        #expect(replaced.plan.expectedInstalledEnvironment == sha(editedAgain))
        #expect(replaced.applied.outcome.succeeded, "\(replaced.applied.outcome.transcript)")
        #expect(replaced.applied.report?.envFileOutcome == "replaced")
        #expect(replaced.applied.environmentFile?.disposition == .replaced)
        #expect(try site.installed() == changedRender)
        let previous = site.home.appending(
            component: "steerlab-cluster.env.previous-\(sha(editedAgain).prefix(8))")
        #expect(try String(contentsOf: previous, encoding: .utf8) == editedAgain)
        #expect(replaced.applied.environmentFile?.previousFile == previous.path)
        #expect(replaced.plan.environmentFile?.previousFile == previous.path)
        #expect(replaced.applied.outcome.message.contains(previous.path))

        // 6. And now the site is in step: a read-only comparison says so.
        let observed = await site.operations.observeEnvironmentFile(
            site: changed, configuration: site.configuration,
            envFile: ClusterLifecycleInspector.envFile(for: site.configuration))
        #expect(observed.state == .identical)

        // The replacement plan cannot be spent twice on bytes it never saw:
        // the same hash, with the file edited once more, is refused.
        try (changedRender + "export EDITED_AFTER=1\n").write(
            to: site.environmentFile, atomically: true, encoding: .utf8)
        await #expect(throws: ClusterLifecycleError.self) {
            _ = try await site.operations.bootstrapApply(
                site: changed, configuration: replacing,
                reviewedPlanHash: replaced.plan.planHash,
                expectedInstalledEnvironment: replaced.plan.expectedInstalledEnvironment)
        }
    }

    /// `environment.extraExports`, end to end: the hand-kept variable is
    /// declared in the profile, so the difference no longer lists it, the
    /// replacement keeps it, and the site sources the value the profile states.
    @Test func aHandKeptVariableMovesIntoTheProfileAndSurvivesTheReplacement() async throws {
        let bare = try makeSite()
        defer { try? FileManager.default.removeItem(at: bare.root) }
        let handKept = ClusterEnvironmentRenderer.renderEnvFile(bare.profile)
            + "export STEERLAB_MAX_LOADED_MODELS=2\n"
        try handKept.write(to: bare.environmentFile, atomically: true, encoding: .utf8)

        // Undeclared: the difference names the field that would declare it.
        let before = await bare.operations.observeEnvironmentFile(
            site: bare.profile, configuration: bare.configuration,
            envFile: "~/steerlab-cluster.env")
        #expect(before.onlyOnSite.map(\.name) == ["STEERLAB_MAX_LOADED_MODELS"])
        #expect(before.onlyOnSite.first?.profileField == "environment.extraExports")

        // Declared: no variable differs any more — only the comment above the
        // declared block does — and the advisory says what is left to do.
        var declared = bare.profile
        declared.environment.extraExports = [
            .init(name: "STEERLAB_MAX_LOADED_MODELS", value: "2")
        ]
        let after = await bare.operations.observeEnvironmentFile(
            site: declared, configuration: bare.configuration,
            envFile: "~/steerlab-cluster.env")
        #expect(after.state == .differs)
        #expect(after.differingVariableNames.isEmpty)
        #expect(
            after.advisory(code: .environmentFileDrift, siteID: "s")?
                .contains("Every variable agrees") == true)

        // The replacement then loses nothing.
        let replaced = try await planAndApply(bare, replace: true, profile: declared)
        #expect(replaced.applied.outcome.succeeded, "\(replaced.applied.outcome.transcript)")
        #expect(replaced.applied.environmentFile?.disposition == .replaced)
        #expect(try bare.installed() == ClusterEnvironmentRenderer.renderEnvFile(declared))
        let sourced = await LocalSiteShell(home: bare.home, path: "/usr/bin:/bin").run([
            ". \"$HOME/steerlab-cluster.env\" && printf '%s' \"$STEERLAB_MAX_LOADED_MODELS\""
        ])
        #expect(sourced.exitCode == 0)
        #expect(sourced.lines.last == "2")
    }
}
