import Foundation
import Testing

@testable import ExperimentKit

// =============================================================================
// `cluster controller logs --json` carries the lines (public issue #20).
//
// The text output printed the tail of the controller's log. With `--json` the
// envelope had the command, the log's path, the job, and "tailed 8 line(s)",
// and not the lines: an agent got a path on a machine it cannot read and a
// count. These tests hold that the lines are in the envelope, that a failure
// to read says why, and that following, which cannot be one document, is
// refused by name with the command to run instead.
// =============================================================================

struct ClusterControllerLogsTests {

    private static let site = ClusterJSONHarness.siteID

    @Test func theEnvelopeCarriesTheLinesBesideThePathAndTheCount() async throws {
        let harness = try ClusterJSONHarness.make("logs-lines")
        try harness.recordControllerJob("4242")
        let log = [
            "controller-job: serving on node-17:8080",
            "INFO:     Uvicorn running on http://0.0.0.0:8080",
            "",
            "INFO:     10.0.0.4 - \"GET /api/capabilities HTTP/1.1\" 200 OK",
        ]
        await harness.shell.on(controllerLogNeedle, exit: 0, lines: controllerLogAnswer(log))

        let emitted = EmittedLines()
        let outcome = await harness.runner.run(
            harness.invocation(.controllerLogs, json: true)) { emitted.record($0) }
        #expect(outcome.exitCode == 0)

        let document = try ClusterJSONHarness.document(outcome.envelope)
        // The lines, as an array, in the order the log has them, a blank
        // line included.
        #expect(document["logLines"] as? [String] == log)
        #expect(document["logLineCount"] as? Int == 4)
        // Four lines came back where 201 were asked for: this is the whole log.
        #expect(document["logTruncated"] as? Bool == false)
        #expect((document["logPath"] as? String)?.hasSuffix("steerlab-serverd.4242.out") == true)
        #expect(document["schedulerJobID"] as? String == "4242")
        #expect(document["message"] as? String
            == "tailed 4 line(s) of controller job 4242; its error file is empty")
        // One line more than is carried is asked for, which is how the verb
        // knows whether there are earlier lines.
        #expect((document["command"] as? [String])?.last?.contains("tail -n 201 ") == true)

        // The same lines are still what the text output prints, through the
        // sink the binary gives the runner.
        #expect(emitted.lines == log)
        // The summary does not print them a second time.
        let text = ClusterCLIRenderer.humanText(outcome.envelope)
        #expect(!text.contains("Uvicorn running"))
        #expect(text.contains("  log: "))
    }

    @Test func aLogLongerThanTheTailSaysSoAndDropsTheOldestLine() async throws {
        let harness = try ClusterJSONHarness.make("logs-longer")
        try harness.recordControllerJob()
        // The log holds more than 200 lines, so all 201 that were asked for
        // came back.
        let log = (1...201).map { "line \($0)" }
        await harness.shell.on(controllerLogNeedle, exit: 0, lines: controllerLogAnswer(log))
        let emitted = EmittedLines()
        let outcome = await harness.runner.run(
            harness.invocation(.controllerLogs, json: true)) { emitted.record($0) }
        // The last 200 are carried; the extra line, the oldest, is dropped.
        #expect(outcome.envelope.logLines == Array(log.dropFirst()))
        #expect(outcome.envelope.logLineCount == 200)
        #expect(outcome.envelope.logTruncated == true)
        #expect(outcome.envelope.message
            == "tailed 200 line(s) of controller job 4242 (the last 200; earlier "
            + "lines are in the file at logPath); its error file is empty")
        // The text output prints the lines the envelope carries, and no other.
        #expect(emitted.lines == Array(log.dropFirst()))
        let calls = await harness.shell.joinedCalls()
        #expect(calls.contains { $0.contains("tail -n 201 ") })
        #expect(!calls.contains { $0.contains("tail -n 200 ") })
    }

    @Test func aLogOfExactlyTheTailsLengthDoesNotClaimEarlierLines() async throws {
        // 200 lines came back where 201 were asked for, so the log holds 200
        // and no more. The message used to say "earlier lines are in the
        // file at logPath" of any full tail, which for this log was not so.
        let harness = try ClusterJSONHarness.make("logs-exact")
        try harness.recordControllerJob()
        let log = (1...200).map { "line \($0)" }
        await harness.shell.on(controllerLogNeedle, exit: 0, lines: controllerLogAnswer(log))
        let emitted = EmittedLines()
        let outcome = await harness.runner.run(
            harness.invocation(.controllerLogs, json: true)) { emitted.record($0) }
        #expect(outcome.envelope.logLines == log)
        #expect(outcome.envelope.logLineCount == 200)
        #expect(outcome.envelope.logTruncated == false)
        #expect(outcome.envelope.message
            == "tailed 200 line(s) of controller job 4242; its error file is empty")
        #expect(emitted.lines == log)
    }

    @Test func anEmptyLogIsAnEmptyArrayNotAMissingOne() async throws {
        let harness = try ClusterJSONHarness.make("logs-empty")
        try harness.recordControllerJob()
        await harness.shell.on(controllerLogNeedle, exit: 0, lines: controllerLogAnswer([]))
        let outcome = await harness.runner.run(harness.invocation(.controllerLogs, json: true))
        let document = try ClusterJSONHarness.document(outcome.envelope)
        #expect(document["logLines"] as? [String] == [])
        #expect(document["logLineCount"] as? Int == 0)
        #expect(document["logTruncated"] as? Bool == false)
    }

    @Test func aLogThatCannotBeReadSaysWhyAndCarriesNoLines() async throws {
        let harness = try ClusterJSONHarness.make("logs-missing")
        try harness.recordControllerJob()
        await harness.shell.on(
            controllerLogNeedle, exit: 1,
            lines: controllerLogAnswer([
                "tail: cannot open 'steerlab-serverd.4242.out' for reading: "
                    + "No such file or directory"
            ]))
        let outcome = await harness.runner.run(harness.invocation(.controllerLogs, json: true))
        #expect(outcome.exitCode == 13)
        let document = try ClusterJSONHarness.document(outcome.envelope)
        #expect(document["state"] as? String == "degraded")
        #expect(document["message"] as? String
            == "could not read the controller log (exit 1): tail: cannot open "
            + "'steerlab-serverd.4242.out' for reading: No such file or directory")
        // What `tail` printed is not the log.
        #expect(document["logLines"] == nil)
        #expect(document["logLineCount"] == nil)
        #expect(document["logTruncated"] == nil)
        #expect(document["retryAfterSeconds"] as? Int == 15)
    }

    // MARK: The error file
    //
    // The controller job writes its log to one file and its error stream to
    // another beside it. What stops a job at startup (an environment file
    // that is not found, a token that is not exported, a shell error, a
    // server that does not start) is written to the error stream, so for a
    // job that ended before serving the log holds a line or none, and the
    // cause is in the other file. Every answer about such a job sends the
    // reader to this verb, which used to read the log alone.

    @Test func theErrorFileIsReadAfterTheLogAndCarriedBesideIt() async throws {
        let harness = try ClusterJSONHarness.make("logs-error-file")
        try harness.recordControllerJob("4242")
        let log = ["controller-job: server exited with status 64"]
        let errors = [
            "controller-job: environment file /scratch/me/ws/steerlab-env.sh not found",
            "",
            "controller-job: refusing to start",
        ]
        await harness.shell.on(controllerLogNeedle, exit: 0, lines: controllerLogAnswer(log))
        await harness.shell.on(
            controllerErrorFileNeedle, exit: 0, lines: controllerLogAnswer(errors))

        let emitted = EmittedLines()
        let outcome = await harness.runner.run(
            harness.invocation(.controllerLogs, json: true)) { emitted.record($0) }
        #expect(outcome.exitCode == 0)
        let document = try ClusterJSONHarness.document(outcome.envelope)
        #expect(document["state"] as? String == "ready")
        #expect(document["logLines"] as? [String] == log)
        #expect(document["errorLogLines"] as? [String] == errors)
        #expect(document["errorLogLineCount"] as? Int == 3)
        #expect(document["errorLogTruncated"] as? Bool == false)
        let logPath = try #require(document["logPath"] as? String)
        let errorPath = try #require(document["errorLogPath"] as? String)
        // The same file name with the other ending, in the same folder.
        #expect(logPath.hasSuffix("/runs/steerlab-serverd.4242.out"))
        #expect(errorPath == String(logPath.dropLast("out".count)) + "err")
        #expect(document["message"] as? String
            == "tailed 1 line(s) of controller job 4242, and 3 line(s) of its error file")

        // Two reads, the log first, each of one line more than is carried,
        // and each of its own file.
        let tails = await harness.shell.joinedCalls().filter { $0.contains("tail -n ") }
        #expect(tails.count == 2)
        #expect(tails.first?.contains("steerlab-serverd.4242.out") == true)
        #expect(tails.last?.contains("steerlab-serverd.4242.err") == true)
        #expect(tails.allSatisfy { $0.contains("tail -n 201 ") })
        // The envelope's command is the log's, as it was.
        #expect((document["command"] as? [String])?.last?
            .contains("steerlab-serverd.4242.out") == true)

        // The text output prints the log, then the error file under a line
        // that names it.
        #expect(emitted.lines == log + ["==> \(errorPath) <=="] + errors)
        let text = ClusterCLIRenderer.humanText(outcome.envelope)
        #expect(text.contains("  log: \(logPath)"))
        #expect(text.contains("  error log: \(errorPath)"))
        #expect(!text.contains("refusing to start"))
    }

    @Test func anEmptyErrorFileIsSaidAndPrintsNoHeading() async throws {
        let harness = try ClusterJSONHarness.make("logs-error-empty")
        try harness.recordControllerJob()
        await harness.shell.on(
            controllerLogNeedle, exit: 0, lines: controllerLogAnswer(["serving"]))
        await harness.shell.on(
            controllerErrorFileNeedle, exit: 0, lines: controllerLogAnswer([]))
        let emitted = EmittedLines()
        let outcome = await harness.runner.run(
            harness.invocation(.controllerLogs, json: true)) { emitted.record($0) }
        #expect(outcome.exitCode == 0)
        let document = try ClusterJSONHarness.document(outcome.envelope)
        // An empty array and a count of zero: the file was read.
        #expect(document["errorLogLines"] as? [String] == [])
        #expect(document["errorLogLineCount"] as? Int == 0)
        #expect(document["errorLogTruncated"] as? Bool == false)
        #expect(document["message"] as? String
            == "tailed 1 line(s) of controller job 4242; its error file is empty")
        #expect(emitted.lines == ["serving"])
    }

    @Test func anErrorFileLongerThanTheTailSaysSoAndDropsTheOldestLine() async throws {
        let harness = try ClusterJSONHarness.make("logs-error-longer")
        try harness.recordControllerJob()
        let errors = (1...201).map { "error \($0)" }
        await harness.shell.on(controllerLogNeedle, exit: 0, lines: controllerLogAnswer([]))
        await harness.shell.on(
            controllerErrorFileNeedle, exit: 0, lines: controllerLogAnswer(errors))
        let emitted = EmittedLines()
        let outcome = await harness.runner.run(
            harness.invocation(.controllerLogs, json: true)) { emitted.record($0) }
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.logLines == [])
        #expect(outcome.envelope.logTruncated == false)
        #expect(outcome.envelope.errorLogLines == Array(errors.dropFirst()))
        #expect(outcome.envelope.errorLogLineCount == 200)
        #expect(outcome.envelope.errorLogTruncated == true)
        #expect(outcome.envelope.message
            == "tailed 0 line(s) of controller job 4242, and 200 line(s) of its error "
            + "file (the last 200; earlier lines are in the file at errorLogPath)")
        let errorPath = try #require(outcome.envelope.errorLogPath)
        #expect(emitted.lines == ["==> \(errorPath) <=="] + Array(errors.dropFirst()))

        // Exactly 200 lines claim no earlier ones.
        let exact = try ClusterJSONHarness.make("logs-error-exact")
        try exact.recordControllerJob()
        await exact.shell.on(controllerLogNeedle, exit: 0, lines: controllerLogAnswer([]))
        await exact.shell.on(
            controllerErrorFileNeedle, exit: 0,
            lines: controllerLogAnswer(Array(errors.dropFirst())))
        let whole = await exact.runner.run(exact.invocation(.controllerLogs, json: true))
        #expect(whole.envelope.errorLogLineCount == 200)
        #expect(whole.envelope.errorLogTruncated == false)
        #expect(whole.envelope.message
            == "tailed 0 line(s) of controller job 4242, and 200 line(s) of its error "
            + "file")
    }

    @Test func anErrorFileThatCannotBeReadLeavesTheAnswerShortWithTheLogsLines() async throws {
        let harness = try ClusterJSONHarness.make("logs-error-unread")
        try harness.recordControllerJob()
        await harness.shell.on(
            controllerLogNeedle, exit: 0, lines: controllerLogAnswer(["one", "two"]))
        await harness.shell.on(
            controllerErrorFileNeedle, exit: 1,
            lines: controllerLogAnswer([
                "tail: cannot open 'steerlab-serverd.4242.err' for reading: "
                    + "No such file or directory"
            ]))
        let emitted = EmittedLines()
        let outcome = await harness.runner.run(
            harness.invocation(.controllerLogs, json: true)) { emitted.record($0) }
        // Half of what was asked for is not the answer: `degraded`, with an
        // interval, and the lines that were read.
        #expect(outcome.exitCode == 13)
        let document = try ClusterJSONHarness.document(outcome.envelope)
        #expect(document["state"] as? String == "degraded")
        #expect(document["retryAfterSeconds"] as? Int == 15)
        #expect(document["logLines"] as? [String] == ["one", "two"])
        #expect(document["logLineCount"] as? Int == 2)
        // What `tail` printed is not the error file.
        #expect(document["errorLogLines"] == nil)
        #expect(document["errorLogLineCount"] == nil)
        #expect(document["errorLogTruncated"] == nil)
        // Where it is, all the same.
        #expect((document["errorLogPath"] as? String)?
            .hasSuffix("steerlab-serverd.4242.err") == true)
        #expect(document["message"] as? String
            == "tailed 2 line(s) of controller job 4242; its error file could not be "
            + "read (exit 1): tail: cannot open 'steerlab-serverd.4242.err' for "
            + "reading: No such file or directory")
        #expect(emitted.lines == ["one", "two"])

        // An answer for the error file in which the markers did not come
        // back is not the file either, whatever the exit code.
        let unmarked = try ClusterJSONHarness.make("logs-error-unmarked")
        try unmarked.recordControllerJob()
        await unmarked.shell.on(
            controllerLogNeedle, exit: 0, lines: controllerLogAnswer(["one"]))
        await unmarked.shell.on(
            controllerErrorFileNeedle, exit: 0, lines: ["something else answered"])
        let other = await unmarked.runner.run(unmarked.invocation(.controllerLogs, json: true))
        #expect(other.exitCode == 13)
        #expect(other.envelope.errorLogLines == nil)
        #expect(other.envelope.message
            == "tailed 1 line(s) of controller job 4242; its error file could not be "
            + "read (exit 0): something else answered")
    }

    @Test func aLogThatCannotBeReadAsksForNoErrorFileAndStillNamesIt() async throws {
        let harness = try ClusterJSONHarness.make("logs-error-not-asked")
        try harness.recordControllerJob()
        await harness.shell.on(
            controllerLogNeedle, exit: 1,
            lines: controllerLogAnswer([
                "tail: cannot open 'steerlab-serverd.4242.out' for reading: "
                    + "No such file or directory"
            ]))
        let outcome = await harness.runner.run(harness.invocation(.controllerLogs, json: true))
        #expect(outcome.exitCode == 13)
        // The message is the log's, as it was.
        #expect(outcome.envelope.message
            == "could not read the controller log (exit 1): tail: cannot open "
            + "'steerlab-serverd.4242.out' for reading: No such file or directory")
        #expect(outcome.envelope.errorLogLines == nil)
        #expect(outcome.envelope.errorLogPath?.hasSuffix("steerlab-serverd.4242.err") == true)
        let calls = await harness.shell.joinedCalls()
        #expect(!calls.contains { $0.contains("steerlab-serverd.4242.err") })
    }

    @Test func aLogThatIsFollowedIsFollowedAlone() async throws {
        let harness = try ClusterJSONHarness.make("logs-error-follow")
        try harness.recordControllerJob()
        let outcome = await harness.runner.run(
            harness.invocation(.controllerLogs, follow: true)) { _ in }
        #expect(outcome.exitCode == 0)
        #expect(harness.streamer.streamCount == 1)
        // Nothing of the error file: it was not read, and a path with no
        // lines beside it would read as a file that was.
        #expect(outcome.envelope.errorLogPath == nil)
        #expect(outcome.envelope.errorLogLines == nil)
        #expect(await harness.shell.joinedCalls().isEmpty)
    }

    @Test func theErrorFilesPathAndLinesAreRedactedAsTheLogsAre() throws {
        var envelope = ClusterCLIEnvelope(
            verb: "cluster controller logs", state: .ready, message: "tailed")
        envelope.logPath = "/home/someone/ws/runs/steerlab-serverd.7.out"
        envelope.logLines = ["read /home/someone/ws/token"]
        envelope.errorLogPath = "/home/someone/ws/runs/steerlab-serverd.7.err"
        envelope.errorLogLines = ["no such file /home/someone/ws/steerlab-env.sh"]
        let redacted = envelope.redacted()
        #expect(redacted.logPath?.contains("someone") == false)
        #expect(redacted.errorLogPath?.contains("someone") == false)
        #expect(redacted.errorLogPath?.hasSuffix("/runs/steerlab-serverd.7.err") == true)
        #expect(redacted.errorLogLines?.allSatisfy { !$0.contains("someone") } == true)
        #expect(redacted.errorLogLines?.first?.hasSuffix("/ws/steerlab-env.sh") == true)
    }

    // MARK: A line outside the log is not a line of the log
    //
    // `ssh` can print a line of its own beside the log's: a host key notice
    // before it, a closed connection after it. Such a line was counted as a
    // line of the log, so the count was one too many, and a log of exactly
    // 200 lines was said to hold earlier ones and lost its first line. The
    // log is now read between two markers, and each of its lines carries a
    // prefix: a line on the other stream can arrive between the markers
    // too, and a line is the log's only where it has the prefix.

    /// A stray line sits between the markers: a login script's line on the
    /// other stream, which the runner merges in by arrival. It has no
    /// prefix, so it is neither carried nor counted, wherever it lands.
    @Test func aStrayLineBetweenTheMarkersIsNotALineOfTheLog() async throws {
        let stray = "module: loading site defaults"
        let log = (1...200).map { "line \($0)" }
        let marked = controllerLogAnswer(log)
        // After the begin marker, in the middle of the log, and before the
        // end marker.
        for position in [2, 100, marked.count - 1] {
            let harness = try ClusterJSONHarness.make("logs-stray-\(position)")
            try harness.recordControllerJob()
            var answer = marked
            answer.insert(stray, at: position)
            await harness.shell.on(controllerLogNeedle, exit: 0, lines: answer)
            let emitted = EmittedLines()
            let outcome = await harness.runner.run(
                harness.invocation(.controllerLogs, json: true)) { emitted.record($0) }
            #expect(outcome.exitCode == 0)
            #expect(outcome.envelope.logLines == log)
            #expect(outcome.envelope.logLineCount == 200)
            // Exactly 200 lines: the stray one does not make it 201.
            #expect(outcome.envelope.logTruncated == false)
            #expect(emitted.lines == log)
        }
        // A stray line that is all there is between the markers: an empty log.
        let harness = try ClusterJSONHarness.make("logs-stray-only")
        try harness.recordControllerJob()
        await harness.shell.on(
            controllerLogNeedle, exit: 0,
            lines: ["", ClusterCLIRunner.logBeginMarker, stray, ClusterCLIRunner.logEndMarker])
        let outcome = await harness.runner.run(harness.invocation(.controllerLogs, json: true))
        #expect(outcome.envelope.logLines == [])
        #expect(outcome.envelope.logLineCount == 0)
    }

    @Test func aLineSshPrintsBesideTheLogIsNotCountedOrCarried() async throws {
        let notice = "Warning: Permanently added 'login.example.edu' (ED25519) to the "
            + "list of known hosts."
        let closed = "Connection to login.example.edu closed."

        // Exactly 200 lines, and one line from ssh on each side.
        let exact = try ClusterJSONHarness.make("logs-ssh-line-exact")
        try exact.recordControllerJob()
        let log = (1...200).map { "line \($0)" }
        await exact.shell.on(
            controllerLogNeedle, exit: 0, lines: [notice] + controllerLogAnswer(log) + [closed])
        let emitted = EmittedLines()
        let whole = await exact.runner.run(
            exact.invocation(.controllerLogs, json: true)) { emitted.record($0) }
        #expect(whole.exitCode == 0)
        #expect(whole.envelope.logLines == log)
        #expect(whole.envelope.logLineCount == 200)
        #expect(whole.envelope.logTruncated == false)
        #expect(whole.envelope.message
            == "tailed 200 line(s) of controller job 4242; its error file is empty")
        // The text output prints the log's lines, and not what ssh said.
        #expect(emitted.lines == log)

        // 201 lines came back between the markers: the log does hold earlier
        // lines, and the oldest of these is dropped. The lines from ssh
        // change neither.
        let longer = try ClusterJSONHarness.make("logs-ssh-line-longer")
        try longer.recordControllerJob()
        let more = (1...201).map { "line \($0)" }
        await longer.shell.on(
            controllerLogNeedle, exit: 0, lines: [notice] + controllerLogAnswer(more) + [closed])
        let cut = await longer.runner.run(longer.invocation(.controllerLogs, json: true))
        #expect(cut.envelope.logLines == Array(more.dropFirst()))
        #expect(cut.envelope.logLineCount == 200)
        #expect(cut.envelope.logTruncated == true)

        // A short log with a line from ssh: the count is the log's.
        let short = try ClusterJSONHarness.make("logs-ssh-line-short")
        try short.recordControllerJob()
        await short.shell.on(
            controllerLogNeedle, exit: 0, lines: [notice] + controllerLogAnswer(["one", "two"]))
        let few = await short.runner.run(short.invocation(.controllerLogs, json: true))
        #expect(few.envelope.logLines == ["one", "two"])
        #expect(few.envelope.logLineCount == 2)
    }

    @Test func aCommandThatNeverRanSaysWhatSshSaidAndCarriesNoLines() async throws {
        // No markers: the command did not run on the site. What came back is
        // what ssh said, and it is never taken for the log.
        let harness = try ClusterJSONHarness.make("logs-no-session")
        try harness.recordControllerJob()
        await harness.shell.on(
            controllerLogNeedle, exit: 255,
            lines: ["ssh: connect to host login.example.edu port 22: Operation timed out"])
        let outcome = await harness.runner.run(harness.invocation(.controllerLogs, json: true))
        #expect(outcome.exitCode == 13)
        #expect(outcome.envelope.message
            == "could not read the controller log (exit 255): ssh: connect to host "
            + "login.example.edu port 22: Operation timed out")
        #expect(outcome.envelope.logLines == nil)
        #expect(outcome.envelope.logLineCount == nil)

        // The same answer with exit 0 is still not a log: there are no
        // markers to read it between.
        let unmarked = try ClusterJSONHarness.make("logs-no-markers")
        try unmarked.recordControllerJob()
        await unmarked.shell.on(controllerLogNeedle, exit: 0, lines: ["something else answered"])
        let strange = await unmarked.runner.run(
            unmarked.invocation(.controllerLogs, json: true))
        #expect(strange.exitCode == 13)
        #expect(strange.envelope.logLines == nil)
        #expect(strange.envelope.message
            == "could not read the controller log (exit 0): something else answered")
    }

    /// The marked command, run by a real shell against real files: the
    /// markers are on lines of their own, the log's lines are between them,
    /// each with the prefix, whether or not the log ends with a newline, and
    /// the exit code is `tail`'s. Every shell this Mac has is tried: the
    /// command is plain POSIX `sh`.
    @Test(arguments: ["/bin/sh", "/bin/bash", "/bin/dash", "/bin/ksh", "/bin/zsh"])
    func theMarkedCommandPrintsTheLogBetweenItsMarkers(shell: String) throws {
        guard FileManager.default.isExecutableFile(atPath: shell) else { return }
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-controller-log-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        func read(_ text: String?, lines: Int = 201) throws -> (exit: Int32, output: [String]) {
            let file = directory.appending(component: "a log \(UUID().uuidString).out")
            if let text { try Data(text.utf8).write(to: file) }
            let process = Process()
            process.executableURL = URL(filePath: shell)
            process.arguments = [
                "-c", ClusterCLIRunner.markedTailCommand(path: file.path, lines: lines),
            ]
            process.environment = ["PATH": "/usr/bin:/bin"]
            let pipe = Pipe()
            process.standardOutput = pipe
            process.standardError = pipe
            try process.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            var output = String(decoding: data, as: UTF8.self)
                .split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
            if output.last == "" { output.removeLast() }
            return (process.terminationStatus, output)
        }

        // One line, so that it can ride as one quoted word.
        #expect(!ClusterCLIRunner.markedTailCommand(path: "/x/y.out", lines: 201).contains("\n"))

        let ended = try read("first\n\nthird\n")
        #expect(ended.exit == 0)
        #expect(ClusterCLIRunner.logLines(betweenMarkersIn: ended.output) == ["first", "", "third"])
        // No newline at the end: the last line is still the log's.
        let unended = try read("first\nlast")
        #expect(ClusterCLIRunner.logLines(betweenMarkersIn: unended.output) == ["first", "last"])
        // A last line that is blank is kept, and so are several.
        let blankLast = try read("first\n\n")
        #expect(ClusterCLIRunner.logLines(betweenMarkersIn: blankLast.output) == ["first", ""])
        let blanks = try read("first\n\n\n\n")
        #expect(
            ClusterCLIRunner.logLines(betweenMarkersIn: blanks.output) == ["first", "", "", ""])
        // The count is exact: 201 lines of a longer log, and no more.
        let long = try read((1...300).map { "line \($0)\n" }.joined())
        #expect(
            ClusterCLIRunner.logLines(betweenMarkersIn: long.output)
                == (100...300).map { "line \($0)" })
        // An empty log has no lines.
        let empty = try read("")
        #expect(empty.exit == 0)
        #expect(ClusterCLIRunner.logLines(betweenMarkersIn: empty.output) == [])
        // Only the last lines that were asked for.
        let tail = try read("1\n2\n3\n4\n", lines: 2)
        #expect(ClusterCLIRunner.logLines(betweenMarkersIn: tail.output) == ["3", "4"])
        // A log that holds a marker's own text, or the prefix's, is read
        // whole and as it is.
        let tricky = try read(
            "a\n\(ClusterCLIRunner.logEndMarker)\n\(ClusterCLIRunner.logLinePrefix)b\n"
                + "\(ClusterCLIRunner.logBeginMarker)\n")
        #expect(
            ClusterCLIRunner.logLines(betweenMarkersIn: tricky.output)
                == [
                    "a", ClusterCLIRunner.logEndMarker, ClusterCLIRunner.logLinePrefix + "b",
                    ClusterCLIRunner.logBeginMarker,
                ])
        // A file that is not there: `tail`'s own exit code, and what it said
        // between the markers, as a line with the prefix.
        let missing = try read(nil)
        #expect(missing.exit == 1)
        let said = try #require(ClusterCLIRunner.logLines(betweenMarkersIn: missing.output))
        #expect(said.count == 1)
        #expect(said.first?.contains("No such file") == true)
        // What the test double answers is what the real command prints.
        #expect(ended.output == controllerLogAnswer(["first", "", "third"]))
        #expect(empty.output == controllerLogAnswer([]))
        #expect(unended.output == controllerLogAnswer(["first", "last"], endsWithNewline: false))

        // A stray line on the other stream, written while the command runs
        // (as a login script's would be): whatever the order of arrival, it
        // has no prefix and is not the log's.
        let file = directory.appending(component: "strays.out")
        try Data("one\ntwo\n".utf8).write(to: file)
        let process = Process()
        process.executableURL = URL(filePath: shell)
        process.arguments = [
            "-c",
            "echo 'a line from a login script' >&2; "
                + ClusterCLIRunner.markedTailCommand(path: file.path, lines: 201),
        ]
        process.environment = ["PATH": "/usr/bin:/bin"]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        try process.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        let lines = String(decoding: data, as: UTF8.self)
            .split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        #expect(lines.contains("a line from a login script"))
        #expect(ClusterCLIRunner.logLines(betweenMarkersIn: lines) == ["one", "two"])
    }

    /// The command ends with `tail`'s own status, which the shell that runs
    /// `tail` writes down. Where that shell ended before it wrote one, the
    /// status is not known, and the command does not end as a success: it
    /// ends with 1, and an empty log is not taken for the log. Here a `tail`
    /// that ends the shell that ran it stands in the path before the real
    /// one.
    @Test(arguments: ["/bin/sh", "/bin/bash", "/bin/dash", "/bin/ksh", "/bin/zsh"])
    func aStatusThatWasNeverWrittenIsNotASuccess(shell: String) throws {
        guard FileManager.default.isExecutableFile(atPath: shell) else { return }
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-controller-log-status-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let log = directory.appending(component: "serverd.out")
        try Data("one\ntwo\n".utf8).write(to: log)
        let ending = directory.appending(component: "tail")
        try Data("#!/bin/sh\nkill -KILL $PPID\n".utf8).write(to: ending)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755], ofItemAtPath: ending.path)

        func run(path: String) throws -> (exit: Int32, lines: [String]) {
            let process = Process()
            process.executableURL = URL(filePath: shell)
            process.arguments = [
                "-c", ClusterCLIRunner.markedTailCommand(path: log.path, lines: 201),
            ]
            process.environment = ["PATH": path]
            let pipe = Pipe()
            process.standardOutput = pipe
            process.standardError = pipe
            try process.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            return (
                process.terminationStatus,
                String(decoding: data, as: UTF8.self)
                    .split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
            )
        }

        let unknown = try run(path: "\(directory.path):/usr/bin:/bin")
        #expect(unknown.exit == 1)
        // Both markers are there, and nothing between them is the log's.
        #expect(unknown.lines.contains(ClusterCLIRunner.logBeginMarker))
        #expect(unknown.lines.contains(ClusterCLIRunner.logEndMarker))
        #expect(ClusterCLIRunner.logLines(betweenMarkersIn: unknown.lines) == [])
        // The real `tail`, from the same folder and with the same command.
        let known = try run(path: "/usr/bin:/bin")
        #expect(known.exit == 0)
        #expect(ClusterCLIRunner.logLines(betweenMarkersIn: known.lines) == ["one", "two"])
    }

    /// The log's path is one word for the shell on the site, made by the
    /// path helper: a workspace root that begins `~/` and holds a space is
    /// found, read once or followed. It used to be quoted whole, tilde and
    /// all, and the log was not found.
    @Test func aLogUnderAHomeFolderWhoseNameHoldsASpaceIsFound() throws {
        let home = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-log-home-\(UUID().uuidString)")
        let runs = home.appending(components: "my runs", "runs")
        try FileManager.default.createDirectory(at: runs, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: home) }
        try Data("up\nlistening\n".utf8).write(
            to: runs.appending(component: "steerlab-serverd.4242.out"))
        let path = "~/my runs/runs/steerlab-serverd.4242.out"

        let command = ClusterCLIRunner.markedTailCommand(path: path, lines: 201)
        #expect(command.contains(#"tail -n 201 "$HOME"/'my runs/runs/steerlab-serverd.4242.out'"#))
        let process = Process()
        process.executableURL = URL(filePath: "/bin/sh")
        process.arguments = ["-c", command]
        process.environment = ["PATH": "/usr/bin:/bin", "HOME": home.path]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        try process.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        #expect(process.terminationStatus == 0)
        let lines = String(decoding: data, as: UTF8.self)
            .split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        #expect(ClusterCLIRunner.logLines(betweenMarkersIn: lines) == ["up", "listening"])

        // Followed: the same word for the path.
        #expect(
            ClusterCLIRunner.followCommand(path: path, lines: 200)
                == #"exec tail -n 200 -f "$HOME"/'my runs/runs/steerlab-serverd.4242.out'"#)
        // A path with nothing to quote is written as it was.
        #expect(
            ClusterCLIRunner.followCommand(path: "/scratch/me/ws/runs/x.out", lines: 200)
                == "exec tail -n 200 -f /scratch/me/ws/runs/x.out")
    }

    /// Through the live runner, which is what splits a command's output into
    /// lines. It used to look for the Character `"\n"`, and Swift reads a
    /// carriage return and a newline together as one Character. A log whose
    /// lines end CR LF came back as one line, with the prefix's text inside
    /// it. A log whose last byte is a carriage return (a progress line with
    /// no newline yet) took the end marker into its last line, and the
    /// answer was "could not read the controller log (exit 0)". A line now
    /// ends at the newline itself, and one carriage return before it is
    /// dropped.
    @Test func aLogWithCarriageReturnsIsReadLineByLineThroughTheLiveRunner() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-controller-log-cr-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        func run(_ command: String) async throws -> (exit: Int32, lines: [String]) {
            let buffer = ProvisionLineBuffer()
            let code = try await SystemProvisionRunner().run(["/bin/sh", "-c", command]) {
                buffer.append($0)
            }
            return (code, buffer.snapshot())
        }
        func read(_ text: String) async throws -> [String]? {
            let file = directory.appending(component: "log \(UUID().uuidString).out")
            try Data(text.utf8).write(to: file)
            let answer = try await run(
                ClusterCLIRunner.markedTailCommand(path: file.path, lines: 201))
            #expect(answer.exit == 0)
            return ClusterCLIRunner.logLines(betweenMarkersIn: answer.lines)
        }

        // Lines that end CR LF: each is a line, without its carriage return.
        #expect(
            try await read("first\r\nsecond\r\n\r\nfourth\r\n")
                == ["first", "second", "", "fourth"])
        // A last byte that is a carriage return: the end marker is still a
        // line of its own, and the log is read.
        #expect(try await read("first\nloading 50%\r") == ["first", "loading 50%"])
        #expect(try await read("loading 50%\r") == ["loading 50%"])
        // A carriage return inside a line is the line's own, and only one is
        // dropped before a newline.
        #expect(try await read("10%\r20%\r30%\ndone\n") == ["10%\r20%\r30%", "done"])
        #expect(try await read("twice\r\r\n") == ["twice\r"])
        // A log with plain newlines is read as it was.
        #expect(try await read("first\n\nthird\n") == ["first", "", "third"])

        // The runner itself, on both streams, and across what a command
        // prints in pieces: a carriage return in one piece and its newline
        // in the next are still one line's end.
        let both = try await run(
            #"printf 'out one\r\nout two\r\n'; printf 'err one\r\n' >&2; "#
                + #"printf 'split\r'; sleep 0.2; printf '\nlast'"#)
        #expect(both.exit == 0)
        #expect(both.lines.sorted() == ["err one", "last", "out one", "out two", "split"])
        #expect(both.lines.allSatisfy { !$0.contains("\r") && !$0.contains("\n") })
    }

    @Test func withNoRecordedJobThereIsNothingToRead() async throws {
        let harness = try ClusterJSONHarness.make("logs-no-job")
        let outcome = await harness.runner.run(harness.invocation(.controllerLogs, json: true))
        #expect(outcome.envelope.nextAction?.verb == "cluster controller adopt")
        #expect(outcome.envelope.logLines == nil)
    }

    // MARK: --follow

    @Test func followingInTextModeStreamsAndIsNotCopiedIntoTheEnvelope() async throws {
        let harness = try ClusterJSONHarness.make("logs-follow")
        try harness.recordControllerJob()
        let emitted = EmittedLines()
        let outcome = await harness.runner.run(
            harness.invocation(.controllerLogs, follow: true)) { emitted.record($0) }
        #expect(harness.streamer.streamCount == 1)
        #expect(emitted.lines == ["first line", "second line"])
        #expect(outcome.exitCode == 0)
        // The lines arrived as they landed; the summary is a summary.
        #expect(outcome.envelope.logLines == nil)
    }

    @Test func followingWithJSONIsRefusedByNameWithTheCommandToRunInstead() throws {
        let error = try #require(
            { () -> ClusterCLIError? in
                do {
                    _ = try ClusterCLIParser.parse([
                        "controller", "logs", "--site", Self.site, "--follow", "--json",
                    ])
                    return nil
                } catch { return error as? ClusterCLIError }
            }())
        #expect(error == .followWithJSON(siteReference: Self.site))
        #expect(error.code == "followWithJSON")
        #expect(error.exitCode == 64)
        #expect(error.reason
            == "cluster controller logs --follow prints lines until it is "
            + "interrupted, so it cannot answer with the one JSON document that "
            + "--json promises")
        #expect(error.repairAction
            == "drop --follow: `steerlab-cli cluster controller logs --site "
            + "\(Self.site) --json` returns the last 200 lines in logLines, and can "
            + "be run again to read newer ones; or drop --json to follow the log "
            + "in a terminal")

        // Each flag alone still parses, in either order.
        #expect(try ClusterCLIParser.parse(
            ["controller", "logs", "--site", Self.site, "--follow"]).follow)
        #expect(try ClusterCLIParser.parse(
            ["controller", "logs", "--json", "--site", Self.site]).json)
        // And the flag's own help says so.
        #expect(ClusterCLIVerb.controllerLogs.helpText.contains("Not with --json."))
    }

    @Test func theRunnerRefusesThePairTooAndOpensNoStream() async throws {
        // A caller that builds the invocation itself, not through the parser.
        let harness = try ClusterJSONHarness.make("logs-follow-json")
        try harness.recordControllerJob()
        let outcome = await harness.runner.run(
            harness.invocation(.controllerLogs, json: true, follow: true))
        #expect(outcome.exitCode == 64)
        #expect(outcome.envelope.state == "blocked")
        #expect(outcome.envelope.error?.code == "followWithJSON")
        #expect(outcome.envelope.verb == "cluster controller logs")
        #expect(harness.streamer.streamCount == 0)
        #expect(await harness.shell.joinedCalls().isEmpty)
    }
}
