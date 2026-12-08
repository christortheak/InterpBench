import CryptoKit
import Foundation
import Testing

@testable import ExperimentKit

/// Refresh Engine: after an app update the materialized engine was copied by
/// the earlier build. It is OFFERED (never part of the setup plan), and it
/// replaces the engine's sources while keeping the installed packages.
struct LocalEngineTreeRefreshTests {

    // MARK: - When it is offered

    private func observation(_ source: LocalEngineObservation.SourceState, app: String? = "new12345")
        -> LocalEngineObservation
    {
        LocalEngineObservation(source: source, appRevision: app)
    }

    @Test func anEngineCopiedByAnotherBuildIsOfferedARefresh() {
        let stale = observation(.engineRoot(path: "/fixture/Engine", stampRevision: "old99999"))
        #expect(
            LocalEngineDecisions.refreshOffer(stale)
                == .refreshEngine(destination: "/fixture/Engine", from: "old99999", to: "new12345"))
        // And a step of the plan: the app's own engine follows the app, so a
        // start brings it to this build first.
        #expect(
            LocalEngineDecisions.engineSourceState(stale).actions
                == [.refreshEngine(destination: "/fixture/Engine", from: "old99999", to: "new12345")])

        // A tree with no stamp was not copied by a release of this app (a
        // release stamps every copy), so replacing it is offered and never
        // a step: the button is the only way it happens.
        let unstamped = observation(.engineRoot(path: "/fixture/Engine", stampRevision: nil))
        #expect(
            LocalEngineDecisions.refreshOffer(unstamped)
                == .refreshEngine(destination: "/fixture/Engine", from: nil, to: "new12345"))
        let state = LocalEngineDecisions.engineSourceState(unstamped)
        #expect(state.actions.isEmpty)
        #expect(state.advisory?.contains("no engine stamp") == true)
        #expect(state.advisory?.contains("Refresh Engine") == true)
    }

    /// The one case that waits: a running engine's files cannot be replaced
    /// under it, and stopping it is the person's decision. It stays an
    /// advisory that says what happens next.
    @Test func aRunningEngineIsNotRefreshedUnderItself() {
        var running = observation(.engineRoot(path: "/fixture/Engine", stampRevision: "old99999"))
        running.serverAnswering = true
        let state = LocalEngineDecisions.engineSourceState(running)
        #expect(state.actions.isEmpty)
        #expect(state.advisory?.contains("old99999") == true)
        #expect(state.advisory?.contains("new12345") == true)
        #expect(state.advisory?.contains("the next time it starts") == true)
        #expect(state.advisory?.contains("Restart Engine") == true)

        var unstamped = observation(.engineRoot(path: "/fixture/Engine", stampRevision: nil))
        unstamped.serverAnswering = true
        let unknown = LocalEngineDecisions.engineSourceState(unstamped)
        #expect(unknown.actions.isEmpty)
        #expect(unknown.advisory?.contains("no engine stamp") == true)

        // An engine that does not answer can be running all the same: still
        // loading, stalled, or started by hand on another port. One of its
        // processes being alive is enough to wait, and to refuse the buttons.
        var silent = observation(.engineRoot(path: "/fixture/Engine", stampRevision: "old99999"))
        silent.engineProcessRunning = true
        #expect(silent.engineInUse)
        let waiting = LocalEngineDecisions.engineSourceState(silent)
        #expect(waiting.actions.isEmpty)
        // Nothing answers, so nothing here says to stop or restart an
        // engine: it names the process, and that an engine started now runs
        // the earlier build.
        #expect(waiting.advisory?.contains("a process started from this engine's Python") == true)
        #expect(waiting.advisory?.contains("runs the earlier build") == true)
        #expect(waiting.advisory?.contains("choose Restart Engine") == false)
        let refusal = LocalEngineDecisions.refusalWhileEngineAnswers(
            silent, actionName: "Refresh Engine", replacing: "its files")
        #expect(refusal?.contains("a process started from this engine's Python") == true)
        #expect(refusal?.contains("wait for it to end") == true)
        #expect(refusal?.contains("stop the local engine first") == false)
        // An engine that answers is still told to stop.
        var answering = silent
        answering.serverAnswering = true
        #expect(
            LocalEngineDecisions.refusalWhileEngineAnswers(
                answering, actionName: "Refresh Engine", replacing: "its files")?
                .contains("stop the local engine first") == true)
        #expect(
            LocalEngineDecisions.engineSourceState(answering).advisory?
                .contains("choose Restart Engine") == true)
        #expect(
            LocalEngineDecisions.refusalWhileEngineAnswers(
                observation(.engineRoot(path: "/fixture/Engine", stampRevision: "old99999")),
                actionName: "Refresh Engine", replacing: "its files") == nil)
    }

    /// What counts as the engine's own process: a command line that starts
    /// with the Python inside the engine root's environment, which is how
    /// the setup starts it.
    @Test func anEngineProcessIsKnownByThePythonItWasStartedFrom() {
        let server = "/fixture/Engine/Server"
        let python = server + "/.venv.nosync/bin/python"
        func found(_ lines: [String]) -> Bool {
            LocalEngineDecisions.commandLinesNameEnginePython(lines, serverDirectory: server)
        }
        #expect(found([python + " -m steerlab_server.cli serve --port 8080 --root /w"]))
        #expect(found(["/sbin/launchd", python + "3.12 -m steerlab_server.cli serve --port 9000"]))
        // Another tree's Python, a checkout's, and a path that only mentions
        // the engine are not the engine.
        #expect(!found(["/code/Server/.venv.nosync/bin/python -m steerlab_server.cli serve"]))
        #expect(!found(["/fixture/Engine2/Server/.venv.nosync/bin/python -m x"]))
        #expect(!found(["/usr/bin/tail -f " + python]))
        #expect(!found([]))
        #expect(!LocalEngineDecisions.commandLinesNameEnginePython([python], serverDirectory: ""))

        // One folder, two spellings: a process shows `/tmp/…` for an engine
        // whose path was given as `/private/tmp/…`, and the other way round.
        let short = "/tmp/lab/Engine/Server/.venv.nosync/bin/python -m steerlab_server.cli serve"
        let long = "/private" + short
        #expect(
            LocalEngineDecisions.commandLinesNameEnginePython(
                [short], serverDirectory: "/private/tmp/lab/Engine/Server"))
        #expect(
            LocalEngineDecisions.commandLinesNameEnginePython(
                [long], serverDirectory: "/tmp/lab/Engine/Server"))
        #expect(
            !LocalEngineDecisions.commandLinesNameEnginePython(
                [short], serverDirectory: "/private/tmp/lab/Engine2/Server"))
    }

    @Test func nothingIsOfferedWhenThereIsNothingToRefresh() {
        #expect(
            LocalEngineDecisions.refreshOffer(
                observation(.engineRoot(path: "/fixture/Engine", stampRevision: "new12345"))) == nil)
        #expect(LocalEngineDecisions.refreshOffer(observation(.checkout(path: "/code"))) == nil)
        #expect(
            LocalEngineDecisions.refreshOffer(
                observation(.materializable(destination: "/fixture/Engine", payload: "/p"))) == nil)
        // A dev bundle with no revision of its own cannot tell.
        #expect(
            LocalEngineDecisions.refreshOffer(
                observation(.engineRoot(path: "/fixture/Engine", stampRevision: "old99999"), app: nil))
                == nil)
    }

    // MARK: - What the first launch after an update reads

    @Test func theFirstLaunchAfterAnUpdateReadsTheEngineStamp() throws {
        let fm = FileManager.default
        let engine = fm.temporaryDirectory.appending(component: "steerlab-engine-\(UUID().uuidString)")
        let home = fm.temporaryDirectory.appending(component: "steerlab-home-\(UUID().uuidString)")
        try fm.createDirectory(at: engine.appending(path: "Server/steerlab_server"), withIntermediateDirectories: true)
        try fm.createDirectory(at: home, withIntermediateDirectories: true)
        defer {
            try? fm.removeItem(at: engine)
            try? fm.removeItem(at: home)
        }
        ExperimentRootOverrideLock.acquire()
        CodeResources.modeOverrideForTesting = .release
        CodeResources.engineRootOverrideForTesting = engine
        CodeResources.executableHomesOverrideForTesting = [home]
        defer {
            CodeResources.modeOverrideForTesting = nil
            CodeResources.engineRootOverrideForTesting = nil
            CodeResources.executableHomesOverrideForTesting = nil
            ExperimentRootOverrideLock.release()
        }
        func stamp(_ revision: String?) throws {
            let stamp = CodeResources.EngineStamp(
                sourceRevision: revision, appVersion: "0.9.9", materializedAt: "2026-10-17T00:00:00Z",
                fileCount: 1)
            try JSONEncoder().encode(stamp).write(
                to: engine.appending(component: CodeResources.EngineStamp.fileName))
        }
        try stamp("old99999")
        #expect(LocalEngineDecisions.materializedEngineIsFromAnotherBuild(appRevision: "new12345"))
        try stamp("new12345")
        #expect(!LocalEngineDecisions.materializedEngineIsFromAnotherBuild(appRevision: "new12345"))
        // No revision of its own (a dev bundle): it cannot tell, so it is quiet.
        try stamp("old99999")
        #expect(!LocalEngineDecisions.materializedEngineIsFromAnotherBuild(appRevision: nil))

        // What an update may promise about the engine: only one this app
        // brings along. A stamped engine with a `Server` of its own is; one
        // with no stamp, or whose `Server` is a link, is not, so the Install
        // Update sheet says nothing of it and records no approval for it.
        #expect(LocalEngineDecisions.engineThisAppFollows()?.root.path
            == engine.standardizedFileURL.path)
        #expect(UpdateInstallContextReader.managedEngineRoot() != nil)
        try stamp(nil)
        #expect(LocalEngineDecisions.engineThisAppFollows() == nil)
        #expect(UpdateInstallContextReader.managedEngineRoot() == nil)
        try stamp("old99999")
        let elsewhere = fm.temporaryDirectory.appending(
            component: "steerlab-elsewhere-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: elsewhere) }
        try fm.moveItem(at: engine.appending(component: "Server"), to: elsewhere)
        try fm.createSymbolicLink(
            at: engine.appending(component: "Server"), withDestinationURL: elsewhere)
        #expect(LocalEngineDecisions.engineThisAppFollows() == nil)
        #expect(UpdateInstallContextReader.managedEngineRoot() == nil)
    }

    /// The same first launch also asks whether Reinstall Packages will follow
    /// Refresh Engine: the venv's lock stamp against the lock THIS build ships
    /// in its payload, read without starting anything.
    @Test func theFirstLaunchAfterAnUpdateComparesTheInstalledLockWithTheShippedOne() throws {
        let fm = FileManager.default
        let engine = fm.temporaryDirectory.appending(component: "steerlab-engine-\(UUID().uuidString)")
        let home = fm.temporaryDirectory.appending(component: "steerlab-home-\(UUID().uuidString)")
        let bundle = fm.temporaryDirectory.appending(component: "steerlab-bundle-\(UUID().uuidString)")
        let venv = engine.appending(components: "Server", ".venv.nosync")
        try fm.createDirectory(at: engine.appending(path: "Server/steerlab_server"), withIntermediateDirectories: true)
        try fm.createDirectory(at: venv, withIntermediateDirectories: true)
        try fm.createDirectory(at: home, withIntermediateDirectories: true)
        try fm.createDirectory(at: bundle.appending(component: "ServerPayload"), withIntermediateDirectories: true)
        defer {
            try? fm.removeItem(at: engine)
            try? fm.removeItem(at: home)
            try? fm.removeItem(at: bundle)
        }
        let shippedLock = Data("torch==9.9.9\n".utf8)
        try shippedLock.write(
            to: bundle.appending(components: "ServerPayload", LocalEngineLayout.lockFileName))
        let shippedSHA = SHA256.hash(data: shippedLock).map { String(format: "%02x", $0) }.joined()

        ExperimentRootOverrideLock.acquire()
        CodeResources.modeOverrideForTesting = .release
        CodeResources.bundleOverrideForTesting = bundle
        CodeResources.engineRootOverrideForTesting = engine
        CodeResources.executableHomesOverrideForTesting = [home]
        defer {
            CodeResources.modeOverrideForTesting = nil
            CodeResources.bundleOverrideForTesting = nil
            CodeResources.engineRootOverrideForTesting = nil
            CodeResources.executableHomesOverrideForTesting = nil
            ExperimentRootOverrideLock.release()
        }
        #expect(LocalEngineLayout.payloadLockSHA256() == shippedSHA)
        func moved(app: String? = "new12345") -> Bool {
            LocalEngineDecisions.materializedEnvironmentLockMoved(appRevision: app)
        }
        func installedFrom(_ sha: String) throws {
            let stamp = LocalEngineLockStamp(
                lockFile: LocalEngineLayout.lockFileName, lockSHA256: sha,
                installedAt: "2026-10-17T00:00:00Z")
            try JSONEncoder().encode(stamp).write(
                to: venv.appending(component: LocalEngineLayout.lockStampFileName))
        }

        // A stamp but no interpreter: there is no environment to reinstall.
        try installedFrom("0ld10ck")
        #expect(!moved())
        let python = venv.appending(components: "bin", "python")
        try fm.createDirectory(at: python.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("#!/bin/sh\n".utf8).write(to: python)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: python.path)

        // No stamp: the developer case is never "moved", whatever ships.
        try fm.removeItem(at: venv.appending(component: LocalEngineLayout.lockStampFileName))
        #expect(!moved())
        try installedFrom("0ld10ck")
        #expect(moved())
        try installedFrom(shippedSHA)
        #expect(!moved())
        // A build that ships no lock, or has no revision of its own (so it
        // offers no Refresh Engine to bring its lock across), stays quiet.
        try installedFrom("0ld10ck")
        #expect(
            !LocalEngineDecisions.materializedEnvironmentLockMoved(
                appRevision: "new12345", payloadLockSHA256: nil))
        #expect(!moved(app: nil))
    }

    // MARK: - The file work

    private struct Tree {
        let root: URL
        var server: URL { root.appending(components: "Engine", "Server") }
        var payload: URL { root.appending(component: "ServerPayload") }

        init() throws {
            root = FileManager.default.temporaryDirectory
                .appending(component: "steerlab-engine-refresh-\(UUID().uuidString)")
            let fm = FileManager.default
            // The engine as an earlier build left it, with its environment.
            try fm.createDirectory(
                at: server.appending(components: "steerlab_server", "removed_module"),
                withIntermediateDirectories: true)
            try Data("old".utf8).write(to: server.appending(components: "steerlab_server", "__init__.py"))
            try fm.createDirectory(
                at: server.appending(components: ".venv.nosync", "bin"), withIntermediateDirectories: true)
            try Data("python".utf8).write(to: server.appending(components: ".venv.nosync", "bin", "python"))
            try fm.createDirectory(
                at: server.appending(component: "steerlab_server.egg-info"), withIntermediateDirectories: true)
            // This build's payload.
            try fm.createDirectory(
                at: payload.appending(components: "steerlab_server", "new_module"),
                withIntermediateDirectories: true)
            try Data("new".utf8).write(to: payload.appending(components: "steerlab_server", "__init__.py"))
            try Data("x".utf8).write(to: payload.appending(components: "steerlab_server", "new_module", "a.py"))
            try Data("lock".utf8).write(to: payload.appending(component: "requirements-macos-arm64.lock"))
        }

        func remove() { try? FileManager.default.removeItem(at: root) }

        func read(_ parts: String...) throws -> String {
            var url = server
            for part in parts { url = url.appending(component: part) }
            return try String(contentsOf: url, encoding: .utf8)
        }
    }

    @Test func aRefreshReplacesTheSourcesAndKeepsTheInstalledPackages() throws {
        let tree = try Tree()
        defer { tree.remove() }
        let copied = try LocalEngineTreeRefresh.replaceSources(in: tree.server, from: tree.payload)
        #expect(copied == 3)
        #expect(try tree.read("steerlab_server", "__init__.py") == "new")
        #expect(try tree.read("steerlab_server", "new_module", "a.py") == "x")
        #expect(try tree.read(".venv.nosync", "bin", "python") == "python")
        let fm = FileManager.default
        #expect(fm.fileExists(atPath: tree.server.appending(component: "steerlab_server.egg-info").path))
        #expect(!fm.fileExists(atPath: tree.server.appending(components: "steerlab_server", "removed_module").path))
        // No staging folders are left beside it.
        let siblings = try fm.contentsOfDirectory(atPath: tree.server.deletingLastPathComponent().path)
        #expect(siblings == ["Server"])
    }

    /// Fails the final rename (the new tree into place).
    private final class FailingFinalMove: FileManager, @unchecked Sendable {
        override func moveItem(at srcURL: URL, to dstURL: URL) throws {
            if srcURL.lastPathComponent.hasPrefix("Server.incoming-"), dstURL.lastPathComponent == "Server" {
                throw CocoaError(.fileWriteNoPermission)
            }
            try super.moveItem(at: srcURL, to: dstURL)
        }
    }

    @Test func aFailedRefreshLeavesTheOriginalTreeAsItWas() throws {
        let tree = try Tree()
        defer { tree.remove() }
        #expect(throws: (any Error).self) {
            try LocalEngineTreeRefresh.replaceSources(
                in: tree.server, from: tree.payload, fileManager: FailingFinalMove())
        }
        #expect(try tree.read("steerlab_server", "__init__.py") == "old")
        #expect(try tree.read(".venv.nosync", "bin", "python") == "python")
        let fm = FileManager.default
        #expect(fm.fileExists(atPath: tree.server.appending(components: "steerlab_server", "removed_module").path))
        #expect(fm.fileExists(atPath: tree.server.appending(component: "steerlab_server.egg-info").path))
        let siblings = try fm.contentsOfDirectory(atPath: tree.server.deletingLastPathComponent().path)
        #expect(siblings == ["Server"])
    }
}
