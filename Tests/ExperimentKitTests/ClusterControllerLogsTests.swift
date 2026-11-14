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
        await harness.shell.on("tail", exit: 0, lines: log)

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
        #expect(document["message"] as? String == "tailed 4 line(s) of controller job 4242")
        // One line more than is carried is asked for, which is how the verb
        // knows whether there are earlier lines.
        #expect((document["command"] as? [String])?.last?.hasPrefix("tail -n 201 ") == true)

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
        await harness.shell.on("tail", exit: 0, lines: log)
        let emitted = EmittedLines()
        let outcome = await harness.runner.run(
            harness.invocation(.controllerLogs, json: true)) { emitted.record($0) }
        // The last 200 are carried; the extra line, the oldest, is dropped.
        #expect(outcome.envelope.logLines == Array(log.dropFirst()))
        #expect(outcome.envelope.logLineCount == 200)
        #expect(outcome.envelope.logTruncated == true)
        #expect(outcome.envelope.message
            == "tailed 200 line(s) of controller job 4242 (the last 200; earlier "
            + "lines are in the file at logPath)")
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
        await harness.shell.on("tail", exit: 0, lines: log)
        let emitted = EmittedLines()
        let outcome = await harness.runner.run(
            harness.invocation(.controllerLogs, json: true)) { emitted.record($0) }
        #expect(outcome.envelope.logLines == log)
        #expect(outcome.envelope.logLineCount == 200)
        #expect(outcome.envelope.logTruncated == false)
        #expect(outcome.envelope.message == "tailed 200 line(s) of controller job 4242")
        #expect(emitted.lines == log)
    }

    @Test func anEmptyLogIsAnEmptyArrayNotAMissingOne() async throws {
        let harness = try ClusterJSONHarness.make("logs-empty")
        try harness.recordControllerJob()
        await harness.shell.on("tail", exit: 0, lines: [])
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
            "tail", exit: 1,
            lines: ["tail: cannot open 'steerlab-serverd.4242.out' for reading: No such file or directory"])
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
