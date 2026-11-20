import Foundation
import Testing

@testable import ExperimentKit

// =============================================================================
// `cluster validate` names its warnings (public issue #19).
//
// The verb answered "profile validate passed with 5 warning(s)", the layer
// `profileValidation: warn (5)`, and an empty `advisories`. The engine had
// named each warning, and the client kept the count. These tests hold that
// every warning and every failure reaches the envelope with the engine's
// check name, what it found, and the engine's repair — in `cluster validate`
// and wherever else the layer is reported — and that the text output prints
// each one.
//
// The engine's side is `Server/tests/test_profile_validate_repairs.py`, which
// also writes the fixture these tests read.
// =============================================================================

/// What the engine printed for a cluster site that declares almost nothing:
/// `Tests/Fixtures/cross-engine/profile-validate-report.json`, a golden the
/// Python suite produces and compares.
private struct EngineReportFixture {
    /// `steerlab-server profile validate --json`, line for line.
    var printed: [String]
    /// The same report as the engine's text form prints it.
    var textLines: [String]

    static func load() throws -> EngineReportFixture {
        let url = CodeResources.compiledCheckoutPath.appending(
            components: "Tests", "Fixtures", "cross-engine",
            "profile-validate-report.json")
        let object = try #require(
            try JSONSerialization.jsonObject(with: Data(contentsOf: url))
                as? [String: Any])
        return EngineReportFixture(
            printed: try #require(object["printed"] as? [String]),
            textLines: try #require(object["textLines"] as? [String]))
    }
}

/// A report a test writes by hand, as the engine prints one: with the
/// report's own top-level keys (`validate_profile`), which is how the client
/// tells a report from some other object that has a `checks` key.
private func printedReport(_ checks: [[String: String]]) throws -> [String] {
    let failures = checks.filter { $0["status"] == "fail" }.count
    let warnings = checks.filter { $0["status"] == "warn" }.count
    let data = try JSONSerialization.data(
        withJSONObject: [
            "checks": checks, "failures": failures, "ok": failures == 0,
            "profile": ["profile": "cluster"], "warnings": warnings,
        ] as [String: Any],
        options: [.prettyPrinted, .sortedKeys])
    return String(decoding: data, as: UTF8.self)
        .split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
}

private let route =
    "To change a field of the site profile: on the Mac, run `steerlab-cli cluster "
    + "sites export --site <id> --out <file>`, edit the file, and apply it."

/// Two warnings: one whose repair is a change to a profile field (and so ends
/// with the route), and one that is complete without it.
private func twoWarnings() throws -> [String] {
    try printedReport([
        ["name": "profile", "status": "ok", "message": "cluster/local/slurm"],
        [
            "name": "quotaCommand", "status": "warn",
            "message": "no constraints.storage.quotaCommand",
            "repair": "Set `constraints.storage.quotaCommand` in the site profile. "
                + route,
            "repairRoute": route,
        ],
        [
            "name": "auth", "status": "warn",
            "message": "cluster profile should use token or external auth",
            "repair": "Set STEERLAB_AUTH_MODE to `token` where this engine is "
                + "started.",
        ],
    ])
}

// MARK: - Reading the engine's report

struct ProfileValidateReportTests {

    @Test func theReportIsFoundAmongALoginShellsLines() throws {
        let fixture = try EngineReportFixture.load()
        // A login shell says things before and after the command's output.
        let lines =
            ["Loading module Miniforge3", "", "Last login: yesterday"]
            + fixture.printed + ["logout"]
        let found = try #require(ProfileValidateReport.find(inLines: lines))
        #expect(found.lines == 3..<(3 + fixture.printed.count))

        let findings = found.report.findings
        #expect(findings.filter { $0.severity == .failure }.map(\.code)
            == ["metadataRoot", "runRoot"])
        #expect(findings.filter { $0.severity == .warning }.count == 14)
        // Every check that did not pass came with the engine's repair.
        #expect(findings.allSatisfy { $0.repairAction?.isEmpty == false })

        // The engine's check name is the code, and a check about a path says
        // which.
        let metadata = try #require(findings.first { $0.code == "metadataRoot" })
        #expect(metadata.message == "/steerlab-fixture-site/metadata does not exist")
        #expect(metadata.path == "/steerlab-fixture-site/metadata")
        #expect(metadata.repairAction?.contains("`constraints.storageRoots.metadata`") == true)

        // A repair that changes a profile field ends with the shared route,
        // and the part before it is the part that differs.
        let quota = try #require(findings.first { $0.code == "quotaCommand" })
        let route = try #require(quota.repairRoute)
        #expect(quota.repairAction?.hasSuffix(route) == true)
        #expect(quota.repairBeforeRoute?.hasPrefix("Set `constraints.storage.quotaCommand`") == true)
        #expect(quota.repairBeforeRoute?.contains(route) == false)
        // One that is not a profile change is whole without it.
        let auth = try #require(findings.first { $0.code == "auth" })
        #expect(auth.repairRoute == nil)
        #expect(auth.repairBeforeRoute == auth.repairAction)
    }

    @Test func theReportReadsBackAsTheEnginesOwnTextForm() throws {
        // The transcript shows the engine's text lines, not the indented
        // document: these are the lines `steerlab-server profile validate`
        // prints for the same report, byte for byte.
        let fixture = try EngineReportFixture.load()
        let found = try #require(ProfileValidateReport.find(inLines: fixture.printed))
        #expect(found.report.textLines == fixture.textLines)
        // The route is said once, after the checks.
        let routes = Set(found.report.findings.compactMap(\.routeToPrintOnce))
        #expect(routes.count == 1)
        for route in routes {
            #expect(fixture.textLines.filter { $0 == route }.count == 1)
        }
    }

    @Test func aDocumentOnOneLineIsReadToo() throws {
        let line =
            #"{"checks":[{"name":"transfer","status":"warn","message":"unset","repair":"Leave it."}],"#
            + #""failures":0,"ok":true,"profile":{"profile":"cluster"},"warnings":1}"#
        let found = try #require(
            ProfileValidateReport.find(inLines: ["banner", line, "bye"]))
        #expect(found.lines == 1..<2)
        #expect(found.report.findings.map(\.code) == ["transfer"])
        #expect(found.report.findings.first?.repairAction == "Leave it.")
    }

    @Test func outputThatHoldsNoReportIsNotMistakenForOne() {
        #expect(ProfileValidateReport.find(inLines: []) == nil)
        #expect(ProfileValidateReport.find(inLines: ["{", "not json", "}"]) == nil)
        #expect(
            ProfileValidateReport.find(inLines: [
                "OK   profile: cluster/local/slurm", "0 failure(s), 0 warning(s)",
            ]) == nil)
        // A JSON object that is not a validation report is not one either.
        #expect(ProfileValidateReport.find(inLines: [#"{"ok": true}"#]) == nil)
        // Nor is one that merely has a `checks` key, on one line or on
        // several: the report has its own top-level keys, of their own kinds.
        for other in [
            #"{"checks": [], "status": "ok"}"#,
            #"{"checks": [], "ok": true}"#,
            #"{"checks": [], "failures": 0, "ok": true, "warnings": 0}"#,
            #"{"checks": [], "failures": "0", "ok": true, "profile": {}, "warnings": 0}"#,
            #"{"checks": [], "failures": 0, "ok": true, "profile": "cluster", "warnings": 0}"#,
        ] {
            #expect(ProfileValidateReport.find(inLines: [other]) == nil, "\(other)")
        }
        #expect(
            ProfileValidateReport.find(inLines: [
                "{", #"  "checks": [],"#, #"  "status": "ok""#, "}",
            ]) == nil)
    }

    /// **Final review 7.** A banner that prints some other JSON object with
    /// a `checks` key, before the report or after it, is not taken for the
    /// report. It used to be, and a report with two failures read as a pass.
    @Test func aBannersObjectWithAChecksKeyIsNotTakenForTheReport() async throws {
        let fixture = try EngineReportFixture.load()
        let banner = ["{", #"  "checks": [],"#, #"  "status": "ok""#, "}"]
        let oneLine = [#"{"checks": [], "status": "ok"}"#]
        for (before, after) in [
            (banner, [String]()), ([], banner), (banner, banner), (oneLine, []), ([], oneLine),
        ] {
            let lines = before + fixture.printed + after
            let found = try #require(ProfileValidateReport.find(inLines: lines))
            #expect(found.lines == before.count..<(before.count + fixture.printed.count))
            #expect(found.report.findings.count == 16)
            let reading = ProfileValidationReading(outputLines: lines)
            #expect(reading.source == .report)
            #expect(reading.findings.filter { $0.severity == .failure }.map(\.code)
                == ["metadataRoot", "runRoot"])
        }
    }

    /// **Final review 7.** The LAST run that decodes is the report: what a
    /// login profile prints comes before what the command prints.
    @Test func theLastReportInTheOutputIsTheOneThatIsRead() throws {
        let earlier = try printedReport([
            ["name": "profile", "status": "ok", "message": "from a banner"]
        ])
        let later = try printedReport([
            ["name": "runRoot", "status": "fail", "message": "unset"]
        ])
        let found = try #require(ProfileValidateReport.find(inLines: earlier + later))
        #expect(found.lines == earlier.count..<(earlier.count + later.count))
        #expect(found.report.findings.map(\.code) == ["runRoot"])
        // On one line too, and across the two forms.
        let single =
            #"{"checks":[{"name":"auth","status":"warn","message":"m"}],"failures":0,"#
            + #""ok":true,"profile":{},"warnings":1}"#
        #expect(
            ProfileValidateReport.find(inLines: earlier + [single])?.report.findings.map(\.code)
                == ["auth"])
        #expect(
            ProfileValidateReport.find(inLines: [single] + later)?.report.findings.map(\.code)
                == ["runRoot"])
    }

    /// **Second review 8.** The byte cap is counted once for a real report.
    /// A report has one inner line that is `}` before its last line, and
    /// with the nearest end tried first the report was handed to the decoder
    /// twice, so a report over half the cap was unreadable. The end at the
    /// start's own indentation is tried first now: a report alone in the
    /// output is read up to the cap, and one over the cap is not found,
    /// which is unreadable and never a pass.
    @Test func aReportUpToTheByteCapIsRead() throws {
        func report(checks: Int) throws -> [String] {
            let message = String(repeating: "a long finding ", count: 700)   // 10.5 KB
            return try printedReport(
                (0..<checks).map { index in
                    ["name": "check\(index)", "status": "warn", "message": message]
                })
        }
        func size(_ lines: [String]) -> Int { lines.reduce(0) { $0 + $1.utf8.count + 1 } }
        let cap = ProfileValidateReport.decodedByteLimit

        // Well over half the cap, which is where a report stopped being read.
        let large = try report(checks: 560)
        #expect(size(large) > cap * 2 / 3 && size(large) < cap, "\(size(large))")
        let found = try #require(ProfileValidateReport.find(inLines: large))
        #expect(found.lines == 0..<large.count)
        #expect(found.report.findings.count == 560)
        // With a banner before it and a parting line after it, too.
        let among = ["Welcome", "{", "motd"] + large + ["logout"]
        #expect(ProfileValidateReport.find(inLines: among)?.lines == 3..<(3 + large.count))

        // Over the cap: not found, so the reading is not a read report.
        let over = try report(checks: 800)
        #expect(size(over) > cap, "\(size(over))")
        #expect(ProfileValidateReport.find(inLines: over) == nil)
        #expect(!ProfileValidationReading(outputLines: over).wasRead)
    }

    /// **Second review 8.** A line of the text form that ends in a carriage
    /// return is still that line: the count line is the count line, and a
    /// finding's message does not carry the carriage return. A shell that
    /// was given a terminal ends every line with one.
    @Test func theTextFormIsReadWhenItsLinesEndInACarriageReturn() {
        #expect(ProfileValidationReading.isCountLine("0 failure(s), 1 warning(s)\r"))
        #expect(ProfileValidationReading.isCountLine("  2 failure(s), 14 warning(s) \r"))
        #expect(!ProfileValidationReading.isCountLine("0 failure(s), 1 warning(s)\r extra"))
        let reading = ProfileValidationReading(outputLines: [
            "OK   profile: cluster/login/slurm\r",
            "WARN bind: binds 0.0.0.0 (non-loopback) for the daemon-in-a-job topology\r",
            "0 failure(s), 1 warning(s)\r",
        ])
        #expect(reading.source == .textLines)
        #expect(reading.wasRead)
        #expect(reading.findings == [
            ClusterProfileValidationFinding(
                code: "bind", severity: .warning,
                message: "binds 0.0.0.0 (non-loopback) for the daemon-in-a-job topology")
        ])
        // A check line that is one word and a carriage return is that word.
        #expect(ProfileValidateLine.classify("OK\r").kind == .ok)
        #expect(ProfileValidateLine.classify("FAIL\r").kind == .fail)
        #expect(ProfileValidateLine.classify("OKAY\r").kind == .other)
        // The machine form with a carriage return on every line is read, as
        // it was.
        let printed = (try? EngineReportFixture.load().printed) ?? []
        #expect(!printed.isEmpty)
        #expect(
            ProfileValidateReport.find(inLines: printed.map { $0 + "\r" })?.report.findings.count
                == 16)
    }

    /// **Final review 7.** The search is bounded. A banner of thousands of
    /// pretty-printed brace lines used to cost eight seconds at 4,000 lines
    /// and a minute at 8,000. The report after such a banner is still found,
    /// and where there is no report to find the search ends, with nothing
    /// found, inside its cap.
    @Test func aLongBannerOfBraceLinesCostsAFractionOfASecond() throws {
        var banner: [String] = []
        for index in 0..<2_000 {
            banner += ["{", "  \"entry\": \(index),", "  \"checks\": \"none\"", "}"]
        }
        #expect(banner.count == 8_000)
        let fixture = try EngineReportFixture.load()
        let clock = ContinuousClock()

        var found: ProfileValidateReport.Located?
        let withReport = clock.measure {
            found = ProfileValidateReport.find(inLines: banner + fixture.printed)
        }
        #expect(found?.lines == banner.count..<(banner.count + fixture.printed.count))
        #expect(found?.report.findings.count == 16)
        #expect(withReport < .seconds(2), "took \(withReport)")

        // No report at all, and one that was cut short: every pair straddles
        // a line that names `checks`, so only the caps end the search.
        var nothing: ProfileValidateReport.Located?
        let without = clock.measure {
            nothing = ProfileValidateReport.find(inLines: banner)
        }
        #expect(nothing == nil)
        #expect(without < .seconds(5), "took \(without)")
        let cut = Array(fixture.printed.dropLast(30))
        let withCut = clock.measure {
            nothing = ProfileValidateReport.find(inLines: banner + cut)
        }
        #expect(nothing == nil)
        #expect(withCut < .seconds(5), "took \(withCut)")

        // A report followed by such a banner is past the cap: it is not
        // found, and the validation is then unreadable, which is not a pass.
        let reading = ProfileValidationReading(outputLines: fixture.printed + banner)
        #expect(reading.source == .textLines)
        #expect(!reading.wasRead)
    }

    @Test func aStatusThisClientDoesNotKnowIsReportedNotDropped() throws {
        let lines = try printedReport([
            ["name": "future", "status": "notice", "message": "something new"]
        ])
        let report = try #require(ProfileValidateReport.find(inLines: lines)).report
        #expect(report.findings.map(\.severity) == [.warning])
        #expect(report.textLines.first == "NOTICE future: something new")
    }

    @Test func textLinesAreReadWithTheCheckNameAndNoRepair() {
        let reading = ProfileValidationReading(outputLines: [
            "OK   profile: cluster/login/slurm",
            "WARN slurm:gres: STEERLAB_SLURM_GRES should name a concrete GPU type",
            "     repair: a line a text reader does not attach",
            "FAIL auth: STEERLAB_AUTH_TOKEN is required for token auth",
            "1 failure(s), 1 warning(s)",
        ])
        #expect(reading.source == .textLines)
        #expect(reading.findings == [
            ClusterProfileValidationFinding(
                code: "slurm:gres", severity: .warning,
                message: "STEERLAB_SLURM_GRES should name a concrete GPU type"),
            ClusterProfileValidationFinding(
                code: "auth", severity: .failure,
                message: "STEERLAB_AUTH_TOKEN is required for token auth"),
        ])
        // Nothing is made up for an engine that sent no repair, and the
        // reader is told where the repairs went.
        #expect(reading.findings.allSatisfy { $0.repairAction == nil })
        #expect(reading.missingRepairNote?.contains("text lines") == true)
        #expect(reading.displayLines.count == 5)
    }
}

// MARK: - The validate operation

struct ClusterValidateOperationTests {

    private func site() -> ClusterSiteProfile {
        ClusterSiteProfile(
            name: "Example Cluster",
            transport: .ssh(
                host: "login.example.edu", proxyJump: nil, remotePort: 8080,
                vpnExpected: false),
            topology: .daemonInJob,
            scheduler: .slurm(ClusterSiteProfile.SlurmSiteData()))
    }

    private func validate(
        exit: Int32, lines: [String]
    ) async -> (outcome: ClusterValidateOutcome, calls: [String]) {
        let shell = ScriptedClusterShell()
        await shell.on("profile validate", exit: exit, lines: lines)
        let outcome = await ClusterProvisioningOperations(shell: shell).validate(
            site: site(), envFile: "~/steerlab-cluster.env", prefix: nil)
        return (outcome, await shell.joinedCalls())
    }

    @Test func theMachineReportIsAskedFor() async throws {
        let (_, calls) = await validate(exit: 0, lines: try twoWarnings())
        #expect(calls.count == 1)
        #expect(calls[0].hasSuffix("steerlab-server profile validate --json'"))
    }

    @Test func aPassWithWarningsNamesThemAndCarriesEachRepair() async throws {
        let (result, _) = await validate(exit: 0, lines: try twoWarnings())
        #expect(result.outcome.succeeded)
        // The sentence that used to stop at the number names the checks.
        #expect(result.outcome.message
            == "profile validate passed with 2 warning(s): quotaCommand, auth")
        guard case .warn(let findings) = result.observation else {
            Issue.record("expected .warn, got \(result.observation)")
            return
        }
        #expect(findings.map(\.code) == ["quotaCommand", "auth"])
        #expect(findings[0].repairAction?.hasPrefix("Set `constraints.storage.quotaCommand`") == true)
        #expect(findings[1].repairAction?.hasPrefix("Set STEERLAB_AUTH_MODE") == true)
        #expect(result.observation.summary == "warn (2)")

        // A person reading the transcript, or the wizard's list, sees the
        // engine's text lines with each repair under its check.
        #expect(result.lines.map(\.kind) == [.ok, .warn, .other, .warn, .other, .other, .other])
        #expect(result.outcome.transcript.contains("WARN auth: cluster profile should use token or external auth"))
        #expect(result.outcome.transcript.contains { $0.hasPrefix("     repair: Set STEERLAB_AUTH_MODE") })
        #expect(!result.outcome.transcript.contains("{"))
    }

    @Test func aCleanPassSaysOnlyThat() async throws {
        let (result, _) = await validate(
            exit: 0,
            lines: try printedReport([
                ["name": "profile", "status": "ok", "message": "cluster/local/slurm"]
            ]))
        #expect(result.observation == .pass)
        #expect(result.outcome.message == "profile validate passed")
    }

    @Test func aFailureCarriesItsFailuresFirstThenTheWarnings() async throws {
        let fixture = try EngineReportFixture.load()
        let (result, _) = await validate(exit: 1, lines: fixture.printed)
        #expect(!result.outcome.succeeded)
        #expect(result.outcome.exitCode == 1)
        guard case .fail(let findings) = result.observation else {
            Issue.record("expected .fail, got \(result.observation)")
            return
        }
        #expect(findings.prefix(2).map(\.code) == ["metadataRoot", "runRoot"])
        #expect(findings.count == 16)
        // The layer counts what the state is about: the failures.
        #expect(result.observation.summary == "fail (2)")
        #expect(result.outcome.message
            == "FAIL metadataRoot: /steerlab-fixture-site/metadata does not exist"
            + " · FAIL runRoot: cluster profile should set STEERLAB_RUN_ROOT")
    }

    @Test func anEngineThatSendsNoRepairsGetsNoneMadeUp() async throws {
        let (result, _) = await validate(
            exit: 0,
            lines: try printedReport([
                ["name": "transfer", "status": "warn", "message": "unset"]
            ]))
        #expect(result.observation.findings.map(\.repairAction) == [nil])
        #expect(result.outcome.message
            == "profile validate passed with 1 warning(s): transfer (the engine on "
            + "this site names no repairs; a current engine does)")
    }

    @Test func anEngineWithoutTheMachineFormIsReadFromItsTextLines() async {
        let (result, _) = await validate(
            exit: 0,
            lines: [
                "OK   profile: cluster/login/slurm",
                "WARN bind: binds 0.0.0.0 (non-loopback) for the daemon-in-a-job topology",
                "0 failure(s), 1 warning(s)",
            ])
        #expect(result.observation == .warn(findings: [
            ClusterProfileValidationFinding(
                code: "bind", severity: .warning,
                message: "binds 0.0.0.0 (non-loopback) for the daemon-in-a-job topology")
        ]))
        #expect(result.outcome.message
            == "profile validate passed with 1 warning(s): bind (read from the "
            + "engine's text lines, which carry no repairs)")
        #expect(result.lines.map(\.kind) == [.ok, .warn, .other])
    }

    @Test func aValidationThatNeverReportedSaysWhatTheCommandPrinted() async throws {
        let (result, _) = await validate(
            exit: 127, lines: ["bash: steerlab-server: command not found"])
        #expect(!result.outcome.succeeded)
        // It says what is known: that the output could not be read. It used
        // to say "reported no failed check", which was a claim about a report
        // nobody had read.
        #expect(result.outcome.message
            == "profile validate exited 127, and its output could not be read as "
            + "a report (its output ended: bash: steerlab-server: command not found)")
        #expect(!result.outcome.message.contains("no failed check"))
        let finding = try #require(result.observation.findings.first)
        #expect(finding.code == "profileValidateDidNotReport")
        #expect(finding.severity == .failure)
        // This one is the client's own finding, so the client words the repair.
        #expect(finding.repairAction?.contains("cluster status --site <id>") == true)
        // And the repair's last resort is the command this client ran, in its
        // text form, to be run on the site.
        #expect(finding.repairAction?.contains(
            "run `. ~/steerlab-cluster.env && "
                + "${STEERLAB_PREFIX:+$STEERLAB_PREFIX/bin/}steerlab-server profile validate`")
            == true)
        #expect(result.observation.summary == "fail (1)")
        // The wizard's list and the transcript carry the finding and its
        // repair under the shell's own lines.
        #expect(result.lines.map(\.kind) == [.other, .fail, .other])
        #expect(result.outcome.transcript.suffix(2).first?
            .hasPrefix("FAIL profileValidateDidNotReport: profile validate exited 127") == true)
        #expect(result.outcome.transcript.last?.hasPrefix("     repair: Run `steerlab-cli") == true)
    }

    @Test func aCommandThatPrintedNothingSaysSo() async throws {
        let (result, _) = await validate(exit: 1, lines: [])
        #expect(result.outcome.message == "profile validate exited 1, and it printed nothing")
        #expect(result.observation.findings.map(\.code) == ["profileValidateDidNotReport"])
    }

    /// Exit 255 is ssh's own: the command did not fail on the site, the
    /// session was lost. The finding says so, after what it said before, in
    /// the message, in the finding, and in the transcript.
    @Test func aValidationWhoseSessionWasLostSaysSo() async throws {
        let (silent, _) = await validate(exit: 255, lines: [])
        #expect(
            silent.outcome.message
                == "profile validate exited 255, and it printed nothing. The SSH session "
                + "to the site was lost, most likely: 255 is the exit code ssh gives for a failure of its own.")
        #expect(silent.observation.findings.map(\.code) == ["profileValidateDidNotReport"])
        #expect(silent.observation.findings.first?.message == silent.outcome.message)

        let (spoken, _) = await validate(
            exit: 255, lines: ["ssh: connect to host login.example.edu port 22: timed out"])
        #expect(
            spoken.outcome.message
                == "profile validate exited 255, and its output could not be read as a "
                + "report (its output ended: ssh: connect to host login.example.edu port "
                + "22: timed out). The SSH session to the site was lost, most likely: 255 is the exit "
                + "code ssh gives for a failure of its own.")
        #expect(spoken.outcome.exitCode == 255)
        #expect(
            spoken.outcome.transcript.contains {
                $0.hasPrefix("FAIL profileValidateDidNotReport:")
                    && $0.hasSuffix("ssh gives for a failure of its own.")
            })

        // Any other exit code says nothing about the session.
        let (other, _) = await validate(exit: 127, lines: ["bash: command not found"])
        #expect(!other.outcome.message.contains("SSH session"))
    }

    // MARK: Output that cannot be read is never a pass
    //
    // The report is found by its braces among a login shell's lines. Four
    // things used to defeat that, and with exit 0 the answer was `pass`, no
    // warnings, for an engine that had named fourteen. Each of the four is
    // now read; and where a report truly cannot be read, the answer is that
    // it could not be, never that the validation passed.

    /// The fixture's report with something a login shell did to it.
    private func disturbed(
        _ change: (inout [String]) -> Void
    ) throws -> [String] {
        var lines = try EngineReportFixture.load().printed
        change(&lines)
        return lines
    }

    @Test func aBannerLineThatIsABraceBeforeTheReportDoesNotHideIt() async throws {
        let lines = try disturbed { $0.insert(contentsOf: ["Welcome", "{", "motd"], at: 0) }
        let found = try #require(ProfileValidateReport.find(inLines: lines))
        #expect(found.lines == 3..<lines.count)
        #expect(found.interleaved.isEmpty)
        #expect(found.report.findings.count == 16)
        let (result, _) = await validate(exit: 1, lines: lines)
        #expect(result.observation.summary == "fail (2)")
        #expect(result.observation.findings.count == 16)
        // What the shell printed stays in the transcript, in its place.
        #expect(Array(result.outcome.transcript[1...3]) == ["Welcome", "{", "motd"])
    }

    @Test func aLineThatIsABraceAfterTheReportDoesNotHideIt() async throws {
        let lines = try disturbed { $0 += ["}", "logout"] }
        let found = try #require(ProfileValidateReport.find(inLines: lines))
        #expect(found.lines == 0..<(lines.count - 2))
        #expect(found.interleaved.isEmpty)
        let (result, _) = await validate(exit: 1, lines: lines)
        #expect(result.observation.findings.count == 16)
        #expect(Array(result.outcome.transcript.suffix(2)) == ["}", "logout"])
    }

    @Test func aLineLandingAmongTheReportsLinesIsSetAsideAndTheReportRead() async throws {
        // Another stream's line arrives in the middle of the document, as a
        // module message on standard error does.
        let lines = try disturbed {
            $0.insert("Lmod has detected the following error", at: 40)
            $0.insert("{", at: 0)
            $0.append("}")
        }
        let found = try #require(ProfileValidateReport.find(inLines: lines))
        // The document's own braces, not the banner's.
        #expect(found.lines == 1..<(lines.count - 1))
        #expect(found.interleaved == ["Lmod has detected the following error"])
        #expect(found.report.findings.count == 16)

        let (result, _) = await validate(exit: 1, lines: lines)
        #expect(result.observation.summary == "fail (2)")
        #expect(result.observation.findings.count == 16)
        // The stray line is still shown, before the report's own lines.
        #expect(Array(result.outcome.transcript[1...3]) == [
            "{", "Lmod has detected the following error", "OK   profile: cluster/local/slurm",
        ])
    }

    @Test func aReportCutShortIsUnreadableAndNeverAPass() async throws {
        let lines = try disturbed { $0.removeLast(30) }
        #expect(ProfileValidateReport.find(inLines: lines) == nil)

        // With exit 0 this used to answer `pass`, with no warnings.
        let (result, _) = await validate(exit: 0, lines: lines)
        #expect(result.observation != .pass)
        guard case .warn(let findings) = result.observation else {
            Issue.record("expected the client's own warning, got \(result.observation)")
            return
        }
        let finding = try #require(findings.first)
        #expect(findings.count == 1)
        #expect(finding.code == "profileValidateUnreadable")
        #expect(finding.severity == .warning)
        #expect(finding.message.hasPrefix(
            "profile validate exited 0, so no check failed, but its output could "
                + "not be read as a report (its output ended: "))
        #expect(finding.message.hasSuffix(
            "), so its warnings, if it had any, are not known"))
        // The lines it quotes are a report's, and one such line is a whole
        // repair, well over a thousand characters. Each is cut, so that the
        // finding can still be read (the message is also in `advisories`).
        #expect(lines.suffix(3).contains { $0.count > 1000 })
        #expect(finding.message.count < 600)
        #expect(finding.message.contains("… | "))
        #expect(!result.outcome.message.contains("passed"))
        #expect(result.outcome.message == finding.message)
        #expect(finding.repairAction?.hasPrefix(
            "Run `steerlab-cli cluster validate --site <id>` again.") == true)
        #expect(finding.repairAction?.hasSuffix(
            "In a shell there, run `. ~/steerlab-cluster.env && "
                + "${STEERLAB_PREFIX:+$STEERLAB_PREFIX/bin/}steerlab-server profile validate`.")
            == true)
        #expect(result.observation.summary == "warn (1)")

        // With an error, the same output is a failure, and it says that the
        // report could not be read, not that no check failed.
        let (failed, _) = await validate(exit: 1, lines: lines)
        #expect(failed.observation.findings.map(\.code) == ["profileValidateDidNotReport"])
        #expect(failed.outcome.message.hasPrefix(
            "profile validate exited 1, and its output could not be read as a report"))
        #expect(!failed.outcome.message.contains("no failed check"))
    }

    @Test func aReportSomethingWasWrittenIntoIsUnreadableAndNeverAPass() async throws {
        // An indented line among the document's lines cannot be told from
        // the document's own, so this one stays unreadable.
        let lines = try disturbed { $0.insert("    ** indented notice **", at: 40) }
        #expect(ProfileValidateReport.find(inLines: lines) == nil)
        let (result, _) = await validate(exit: 0, lines: lines)
        #expect(result.observation.findings.map(\.code) == ["profileValidateUnreadable"])
        #expect(result.observation != .pass)
    }

    @Test func outputWithNoCheckLineAtAllIsNeverAPass() async throws {
        for lines in [[], ["Last login: yesterday"], ["{", "not a report", "}"]] {
            let (result, _) = await validate(exit: 0, lines: lines)
            #expect(result.observation != .pass)
            #expect(result.observation.findings.map(\.code) == ["profileValidateUnreadable"])
        }
        // A check line alone is not the engine's text form read whole: any
        // line that begins `OK` reads as one. The text form ends with its
        // count line, and with it the same line is a pass.
        for lines in [
            ["OK   profile: cluster/local/slurm"], ["OK ready"],
            ["OK   profile: cluster/local/slurm", "WARN auth: token or external auth"],
        ] {
            let (alone, _) = await validate(exit: 0, lines: lines)
            #expect(alone.observation != .pass, "\(lines)")
            #expect(
                alone.observation.findings.map(\.code) == ["profileValidateUnreadable"],
                "\(lines)")
            #expect(!alone.outcome.message.contains("passed"))
        }
        let (read, _) = await validate(
            exit: 0,
            lines: ["OK   profile: cluster/local/slurm", "0 failure(s), 0 warning(s)"])
        #expect(read.observation == .pass)
        #expect(read.outcome.message == "profile validate passed")
    }

    /// **Final review 7.** `OK ready` from a login banner above a report
    /// that was cut short, with exit 0, was "profile validate passed". It is
    /// unreadable, which is a warning and not a pass. The same banner above
    /// a whole report changes nothing, and an older engine's text form, which
    /// ends with its count line, is still read under it.
    @Test func aBannersOKLineAboveACutReportIsNotAPass() async throws {
        let cut = try disturbed { $0.removeLast(30) }
        let (result, _) = await validate(exit: 0, lines: ["OK ready"] + cut)
        #expect(result.observation != .pass)
        #expect(result.observation.findings.map(\.code) == ["profileValidateUnreadable"])
        #expect(result.observation.summary == "warn (1)")
        #expect(!result.outcome.message.contains("passed"))
        #expect(result.outcome.message.hasPrefix(
            "profile validate exited 0, so no check failed, but its output could not "
                + "be read as a report"))

        // Above a whole report: the report is the answer.
        let whole = try EngineReportFixture.load().printed
        let (failed, _) = await validate(exit: 1, lines: ["OK ready"] + whole)
        #expect(failed.observation.summary == "fail (2)")
        #expect(failed.observation.findings.count == 16)

        // Above an older engine's text form: read, to its count line.
        let (older, _) = await validate(
            exit: 0,
            lines: [
                "OK ready",
                "OK   profile: cluster/login/slurm",
                "WARN bind: binds 0.0.0.0 (non-loopback) for the daemon-in-a-job topology",
                "0 failure(s), 1 warning(s)",
            ])
        #expect(older.observation.findings.map(\.code) == ["bind"])
        #expect(older.outcome.message.hasPrefix("profile validate passed with 1 warning(s): bind"))

        // A text form cut short after a FAIL line is a failure, with or
        // without its count line, whatever the exit code.
        for exit in [Int32(0), 1] {
            let (cutText, _) = await validate(
                exit: exit,
                lines: [
                    "OK   profile: cluster/login/slurm",
                    "FAIL runRoot: cluster profile should set STEERLAB_RUN_ROOT",
                ])
            #expect(!cutText.outcome.succeeded, "exit \(exit)")
            #expect(cutText.observation.summary == "fail (1)", "exit \(exit)")
            #expect(cutText.observation.findings.first?.code == "runRoot", "exit \(exit)")
        }
        #expect(ProfileValidationReading.isCountLine("2 failure(s), 14 warning(s)"))
        #expect(ProfileValidationReading.isCountLine("  0 failure(s), 0 warning(s) "))
        #expect(!ProfileValidationReading.isCountLine("0 failures, 0 warnings"))
        #expect(!ProfileValidationReading.isCountLine("OK 0 failure(s), 0 warning(s)"))
    }

    /// **Final review 7.** A banner that prints some other object with a
    /// `checks` key above the report, with a wrapper that swallows the exit
    /// code: the report's two failures still fail the validation.
    @Test func aBannersObjectAboveTheReportDoesNotTurnFailuresIntoAPass() async throws {
        let lines =
            ["{", #"  "checks": [],"#, #"  "status": "ok""#, "}"]
            + (try EngineReportFixture.load().printed)
        let (result, _) = await validate(exit: 0, lines: lines)
        #expect(!result.outcome.succeeded)
        #expect(result.observation.summary == "fail (2)")
        #expect(result.observation.findings.prefix(2).map(\.code) == ["metadataRoot", "runRoot"])
        // The banner's lines stay in the transcript, in their place.
        #expect(Array(result.outcome.transcript[1...4]) == Array(lines.prefix(4)))
    }

    @Test func aReportThatListsAFailureFailsWhateverTheExitCode() async throws {
        // The report is the engine's word on its checks. A wrapper that
        // swallowed the exit code must not turn two failures into a pass.
        let (result, _) = await validate(exit: 0, lines: try EngineReportFixture.load().printed)
        #expect(!result.outcome.succeeded)
        #expect(result.observation.summary == "fail (2)")
        #expect(result.observation.findings.prefix(2).map(\.code) == ["metadataRoot", "runRoot"])
        #expect(result.outcome.message.hasPrefix("FAIL metadataRoot:"))
    }

    @Test func anErrorBesideAReportWithNoFailureIsItsOwnFinding() async throws {
        // The report passed (two warnings) and the command still ended with
        // an error. No check is blamed, and it is not a pass.
        let (result, _) = await validate(exit: 3, lines: try twoWarnings() + ["logout failed"])
        #expect(!result.outcome.succeeded)
        #expect(result.outcome.exitCode == 3)
        guard case .fail(let findings) = result.observation else {
            Issue.record("expected .fail, got \(result.observation)")
            return
        }
        #expect(findings.map(\.code)
            == ["profileValidateExitedNonzero", "quotaCommand", "auth"])
        #expect(findings[0].message.hasPrefix(
            "profile validate exited 3, although the report it printed lists no "
                + "failed check; its output ended: "))
        #expect(findings[0].message.hasSuffix("| logout failed"))
        #expect(findings[0].repairAction?.contains("profile validate; echo $?`") == true)
        #expect(result.observation.summary == "fail (1)")
    }

    // MARK: The site is named wherever a person reads a command

    @Test func theSiteIsNamedInTheLinesAndTheTranscriptNotOnlyTheFindings() async throws {
        let shell = ScriptedClusterShell()
        await shell.on(
            "profile validate", exit: 1, lines: try EngineReportFixture.load().printed)
        let outcome = await ClusterProvisioningOperations(shell: shell).validate(
            site: site(), envFile: "~/steerlab-cluster.env", prefix: nil,
            siteID: "example-cluster")
        // The engine can only write `<id>`. A person reading the wizard's
        // list or an operation's transcript used to be shown that.
        let shown = outcome.lines.map(\.text) + outcome.outcome.transcript
        #expect(!shown.contains { $0.contains("--site <id>") })
        #expect(shown.contains {
            $0.contains("`steerlab-cli cluster sites export --site example-cluster --out <file>`")
        })
        #expect(outcome.observation.findings.allSatisfy {
            $0.repairAction?.contains("<id>") == false
        })
        // Without an id nothing is invented: the placeholder stays.
        let unnamed = await ClusterProvisioningOperations(shell: shell).validate(
            site: site(), envFile: "~/steerlab-cluster.env", prefix: nil)
        #expect(unnamed.outcome.transcript.contains { $0.contains("--site <id>") })
    }

    @Test func theClientsOwnFindingNamesTheSiteToo() async throws {
        let shell = ScriptedClusterShell()
        await shell.on("profile validate", exit: 127, lines: ["command not found"])
        let outcome = await ClusterProvisioningOperations(shell: shell).validate(
            site: site(), envFile: "~/steerlab-cluster.env", prefix: nil,
            siteID: "example-cluster")
        #expect(outcome.outcome.transcript.last?.contains(
            "`steerlab-cli cluster status --site example-cluster`") == true)
        #expect(outcome.lines.last?.text.contains("--site <id>") == false)
    }

    // MARK: An engine that names no repairs, on the failure path too

    @Test func aFailureFromAnEngineThatNamesNoRepairsSaysWhyNoneIsOffered() async throws {
        let (result, _) = await validate(
            exit: 1,
            lines: [
                "OK   profile: cluster/login/slurm",
                "FAIL runRoot: cluster profile should set STEERLAB_RUN_ROOT",
                "1 failure(s), 0 warning(s)",
            ])
        #expect(result.outcome.message
            == "FAIL runRoot: cluster profile should set STEERLAB_RUN_ROOT (read from "
            + "the engine's text lines, which carry no repairs)")
        let (report, _) = await validate(
            exit: 1,
            lines: try printedReport([
                ["name": "runRoot", "status": "fail", "message": "unset"]
            ]))
        #expect(report.outcome.message
            == "FAIL runRoot: unset (the engine on this site names no repairs; a "
            + "current engine does)")
    }

    @Test func directTransportHasNothingToValidateRemotely() async {
        let shell = ScriptedClusterShell()
        let direct = ClusterSiteProfile(
            name: "Workstation",
            transport: .direct(baseURL: URL(string: "http://127.0.0.1:8080")!),
            topology: .externalServer)
        let outcome = await ClusterProvisioningOperations(shell: shell).validate(
            site: direct, envFile: "~/steerlab-cluster.env", prefix: nil)
        #expect(outcome.observation == .notApplicable)
        #expect(outcome.observation.findings.isEmpty)
        #expect(await shell.joinedCalls().isEmpty)
    }
}

// MARK: - The envelope

struct ClusterValidateEnvelopeTests {

    private static let site = ClusterJSONHarness.siteID

    @Test func validateNamesEveryWarningWithItsRepair() async throws {
        let harness = try ClusterJSONHarness.make("validate-warnings")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(exit: 0, lines: try twoWarnings())

        let outcome = await harness.runner.run(harness.invocation(.validate, json: true))
        #expect(outcome.exitCode == 0)
        let document = try ClusterJSONHarness.document(outcome.envelope)
        #expect(document["state"] as? String == "ready")
        #expect(document["message"] as? String
            == "profile validate passed with 2 warning(s): quotaCommand, auth")
        let layers = try #require(document["layers"] as? [[String: String]])
        #expect(layers == [["layer": "profileValidation", "state": "warn (2)"]])
        // A validation reads the site: it changed nothing, and says so.
        #expect(document["changed"] as? Bool == false)

        // The fields: a code to match on, what was found, and the repair,
        // with this site's id where the engine could only write `<id>`.
        let details = try #require(document["advisoryDetails"] as? [[String: String]])
        #expect(details.count == 2)
        #expect(details[0] == [
            "layer": "profileValidation", "code": "quotaCommand", "severity": "warning",
            "message": "no constraints.storage.quotaCommand",
            "repairAction": "Set `constraints.storage.quotaCommand` in the site "
                + "profile. To change a field of the site profile: on the Mac, run "
                + "`steerlab-cli cluster sites export --site \(Self.site) --out <file>`, "
                + "edit the file, and apply it.",
        ])
        #expect(details[1]["code"] == "auth")
        #expect(details[1]["repairAction"]?.hasPrefix("Set STEERLAB_AUTH_MODE") == true)

        // The sentences: one for each finding, then the shared route once.
        let advisories = try #require(document["advisories"] as? [String])
        #expect(advisories.count == 3)
        #expect(advisories[0]
            == "profile validation warning, quotaCommand: no "
            + "constraints.storage.quotaCommand — repair: Set "
            + "`constraints.storage.quotaCommand` in the site profile.")
        #expect(advisories[1].hasPrefix(
            "profile validation warning, auth: cluster profile should use token"))
        #expect(advisories[2].hasPrefix("To change a field of the site profile:"))
        #expect(advisories[2].contains("--site \(Self.site) "))

        // And the text output prints each of them.
        let text = ClusterCLIRenderer.humanText(outcome.envelope)
        for advisory in advisories {
            #expect(text.contains("  ADVISORY: \(advisory)\n"))
        }
        #expect(text.components(separatedBy: "To change a field of the site profile:").count == 2)
    }

    @Test func aCleanValidationCarriesNoAdvisory() async throws {
        let harness = try ClusterJSONHarness.make("validate-clean")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(
            exit: 0,
            lines: try printedReport([
                ["name": "profile", "status": "ok", "message": "cluster/local/slurm"]
            ]))
        let outcome = await harness.runner.run(harness.invocation(.validate))
        let document = try ClusterJSONHarness.document(outcome.envelope)
        #expect(document["advisories"] == nil)
        #expect(document["advisoryDetails"] == nil)
        #expect(!ClusterCLIRenderer.humanText(outcome.envelope).contains("ADVISORY"))
    }

    @Test func aFailedValidationNamesEachFailureAndPointsAtItsRepair() async throws {
        let harness = try ClusterJSONHarness.make("validate-failed")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(
            exit: 1, lines: try EngineReportFixture.load().printed)

        let outcome = await harness.runner.run(harness.invocation(.validate))
        #expect(outcome.exitCode == 70)
        #expect(outcome.envelope.state == "failed")
        #expect(outcome.envelope.error?.code == "validateFailed")
        // The repair is the failures' own, which the same document carries.
        #expect(outcome.envelope.error?.repairAction
            == "carry out the repair of each failure listed in advisoryDetails "
            + "(printed as ADVISORY lines without --json), then run `steerlab-cli "
            + "cluster validate --site \(Self.site)` again")
        let details = try #require(outcome.envelope.advisoryDetails)
        #expect(details.count == 16)
        #expect(details.filter { $0.severity == "failure" }.map(\.code)
            == ["metadataRoot", "runRoot"])
        #expect(details.allSatisfy { $0.repairAction != nil && $0.layer == "profileValidation" })
        #expect(details.first?.path == "/steerlab-fixture-site/metadata")
        #expect(outcome.envelope.layers?.first?.state == "fail (2)")
    }

    @Test func aValidationThatNeverRanPointsAtItsOwnRepairAndSaysWhy() async throws {
        let harness = try ClusterJSONHarness.make("validate-unread")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(
            exit: 127, lines: ["bash: steerlab-server: command not found"])
        let outcome = await harness.runner.run(harness.invocation(.validate))
        #expect(outcome.exitCode == 70)
        #expect(outcome.envelope.state == "failed")
        // Why: what the command printed, in the error and in the finding.
        #expect(outcome.envelope.error?.code == "validateFailed")
        #expect(outcome.envelope.error?.reason
            == "profile validate exited 127, and its output could not be read as "
            + "a report (its output ended: bash: steerlab-server: command not found)")
        let details = try #require(outcome.envelope.advisoryDetails)
        #expect(details.map(\.code) == ["profileValidateDidNotReport"])
        #expect(details[0].message == outcome.envelope.error?.reason)
        // The repair: the finding is the client's own and carries one, so the
        // error points at it, as it does for an engine's failure. (The
        // general "inspect the failing layer with `cluster status`" is kept
        // only for a failure that has no repair of its own.)
        #expect(details[0].repairAction?.hasPrefix(
            "Run `steerlab-cli cluster status --site \(Self.site)` and repair the "
                + "first layer it reports as not ready") == true)
        #expect(details[0].repairAction?.contains("<id>") == false)
        #expect(outcome.envelope.error?.repairAction
            == "carry out the repair of each failure listed in advisoryDetails "
            + "(printed as ADVISORY lines without --json), then run `steerlab-cli "
            + "cluster validate --site \(Self.site)` again")
    }

    @Test func aFailureWithNoRepairOfItsOwnKeepsTheGeneralRepairAndSaysWhy() async throws {
        // An engine older than repairs: the failure has none, the error keeps
        // the general repair, and both the message and the advisories say
        // why no repair is offered.
        let harness = try ClusterJSONHarness.make("validate-old-engine")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(
            exit: 1,
            lines: [
                "OK   profile: cluster/login/slurm",
                "FAIL runRoot: cluster profile should set STEERLAB_RUN_ROOT",
                "1 failure(s), 0 warning(s)",
            ])
        let outcome = await harness.runner.run(harness.invocation(.validate))
        #expect(outcome.exitCode == 70)
        #expect(outcome.envelope.error?.repairAction
            == "inspect the failing layer with `cluster status --site \(Self.site)`")
        #expect(outcome.envelope.message.hasSuffix(
            "(read from the engine's text lines, which carry no repairs)"))
        #expect(outcome.envelope.advisoryDetails?.map(\.repairAction) == [nil])
        #expect(outcome.envelope.advisories == [
            "profile validation failure, runRoot: cluster profile should set "
                + "STEERLAB_RUN_ROOT",
            "These profile-validation findings carry no repair: the engine on this "
                + "site names none, and a current engine names one for each.",
        ])
    }

    @Test func aValidationThatCouldNotBeReadIsNotReportedAsAPass() async throws {
        // Exit 0 and a report cut short. The answer used to be `ready`, layer
        // `pass`, and no advisory, for an engine that had named 14 warnings.
        let harness = try ClusterJSONHarness.make("validate-cut-short")
        await harness.scriptSiteUpToValidation()
        var lines = try EngineReportFixture.load().printed
        lines.removeLast(30)
        await harness.scriptValidation(exit: 0, lines: lines)

        let outcome = await harness.runner.run(harness.invocation(.validate, json: true))
        let document = try ClusterJSONHarness.document(outcome.envelope)
        let layers = try #require(document["layers"] as? [[String: String]])
        #expect(layers == [["layer": "profileValidation", "state": "warn (1)"]])
        #expect((document["message"] as? String)?.hasPrefix(
            "profile validate exited 0, so no check failed, but its output could "
                + "not be read as a report") == true)
        #expect((document["message"] as? String)?.contains("passed") == false)
        let details = try #require(document["advisoryDetails"] as? [[String: String]])
        #expect(details.map { $0["code"] } == ["profileValidateUnreadable"])
        #expect(details[0]["severity"] == "warning")
        #expect(details[0]["repairAction"]?.hasPrefix(
            "Run `steerlab-cli cluster validate --site \(Self.site)` again.") == true)
        // No failure was found, so nothing downstream is held up by it.
        #expect(outcome.exitCode == 0)
        #expect(document["state"] as? String == "ready")
    }

    @Test func statusWithRefreshAndDiagnoseNameTheWarningsToo() async throws {
        let harness = try ClusterJSONHarness.make("status-refresh")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(exit: 0, lines: try twoWarnings())

        // Without --refresh the validation is not run, and nothing is named.
        let plain = await harness.runner.run(harness.invocation(.status))
        #expect(plain.envelope.layers?.first { $0.layer == "profileValidation" }?.state
            == "notRun")
        #expect(plain.envelope.advisoryDetails == nil)

        for invocation in [
            harness.invocation(.status, refresh: true), harness.invocation(.diagnose),
        ] {
            let outcome = await harness.runner.run(invocation)
            #expect(outcome.envelope.layers?.first { $0.layer == "profileValidation" }?.state
                == "warn (2)")
            #expect(outcome.envelope.advisoryDetails?.map(\.code) == ["quotaCommand", "auth"])
            #expect(outcome.envelope.advisories?.contains {
                $0.hasPrefix("profile validation warning, quotaCommand:")
            } == true)
        }
    }

    @Test func diagnoseRedactsThePathsAFindingQuotes() async throws {
        let harness = try ClusterJSONHarness.make("diagnose-redact")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(
            exit: 0,
            lines: try printedReport([
                [
                    "name": "assetRoot", "status": "warn",
                    "message": "/home/someone/assets does not exist",
                    "path": "/home/someone/assets",
                    "repair": "Create the folder (`mkdir -p /home/someone/assets`).",
                ]
            ]))
        let outcome = await harness.runner.run(harness.invocation(.diagnose, redact: true))
        let text = try outcome.envelope.jsonText()
        #expect(!text.contains("someone"))
        // Still a finding with a code and a repair, and the path it is about
        // is replaced whole, wherever the finding quotes it.
        let detail = try #require(outcome.envelope.advisoryDetails?.first)
        #expect(detail.code == "assetRoot")
        #expect(detail.path == "<assetRoot path>")
        #expect(detail.message == "<assetRoot path> does not exist")
        // The backtick, the parenthesis, and the full stop after the path
        // are still there: the name used to take all three.
        #expect(detail.repairAction == "Create the folder (`mkdir -p <assetRoot path>`).")
        #expect(outcome.envelope.advisories?.contains(
            "profile validation warning, assetRoot: <assetRoot path> does not "
                + "exist — repair: Create the folder (`mkdir -p <assetRoot path>`).")
            == true)
    }

    @Test func diagnoseRedactsAPathUnderARootTheGeneralRuleDoesNotKnow() async throws {
        // A site's storage is usually under `/project` or a parallel
        // filesystem's mount, not under `/home`, `/Users`, `/scratch`, or
        // `/work`. A finding about it kept the account name in the message,
        // the repair, the path, and the advisory sentence. The bootstrap
        // prefix is under such a root here too (the harness's own is under
        // `/home`, which the general rule covers), so nothing in this test
        // is redacted by the general rule.
        let harness = try ClusterJSONHarness.make("diagnose-redact-project")
        await harness.scriptSiteUpToValidation()
        let prefix = "/project/lab/someone/envs/steerlab"
        await harness.shell.on("STEERLAB_PREFIX", exit: 0, lines: [prefix])
        await harness.scriptValidation(
            exit: 1,
            lines: try printedReport([
                [
                    "name": "runRoot", "status": "fail",
                    "message": "/project/lab-someone/steerlab/runs does not exist",
                    "path": "/project/lab-someone/steerlab/runs",
                    "repair": "Create the folder where this engine runs (`mkdir -p "
                        + "/project/lab-someone/steerlab/runs`). If the path itself "
                        + "is wrong, correct `constraints.storageRoots.run` in the "
                        + "site profile.",
                ],
                [
                    "name": "metadataLocking", "status": "fail",
                    "message": "/lustre/lab/someone/meta does not support POSIX "
                        + "record locking (No locks available) and this site "
                        + "declares that it must",
                    "path": "/lustre/lab/someone/meta",
                    "repair": "Set `constraints.storageRoots.metadata` in the site "
                        + "profile to a folder on a filesystem that grants POSIX "
                        + "record locks.",
                ],
            ]))
        let outcome = await harness.runner.run(harness.invocation(.diagnose, redact: true))
        let text = try outcome.envelope.jsonText()
        #expect(!text.contains("someone"))
        #expect(!text.contains("/project/lab-"))
        #expect(!text.contains("/lustre/"))
        let details = try #require(outcome.envelope.advisoryDetails)
        #expect(details.map(\.path) == ["<runRoot path>", "<metadataLocking path>"])
        #expect(details[0].message == "<runRoot path> does not exist")
        #expect(details[0].repairAction
            == "Create the folder where this engine runs (`mkdir -p <runRoot path>`). "
            + "If the path itself is wrong, correct `constraints.storageRoots.run` in "
            + "the site profile.")
        #expect(details[1].message.hasPrefix(
            "<metadataLocking path> does not support POSIX record locking"))
        #expect(outcome.envelope.advisories?.contains {
            $0.hasPrefix("profile validation failure, runRoot: <runRoot path> does not exist")
        } == true)
        // Without --redact the report is as the engine wrote it.
        let plain = await harness.runner.run(harness.invocation(.diagnose))
        #expect(plain.envelope.advisoryDetails?.first?.path
            == "/project/lab-someone/steerlab/runs")

        // The validation's OWN sentences quote the command it ran, and so
        // the bootstrap prefix: with output that is not a report, and with a
        // command that failed without one. Neither names the account.
        for (exit, code) in [(Int32(0), "profileValidateUnreadable"), (127, "profileValidateDidNotReport")] {
            await harness.scriptValidation(exit: exit, lines: ["Welcome to the example cluster"])
            let shown = await harness.runner.run(harness.invocation(.diagnose))
            #expect(try shown.envelope.jsonText().contains(
                "\(prefix)/bin/steerlab-server profile validate"), "\(code)")
            let redacted = await harness.runner.run(
                harness.invocation(.diagnose, redact: true))
            let document = try redacted.envelope.jsonText()
            #expect(redacted.envelope.advisoryDetails?.map(\.code) == [code])
            #expect(!document.contains("someone"), "\(code)")
            #expect(document.contains(
                "<bootstrap prefix>/bin/steerlab-server profile validate"), "\(code)")
        }
    }

    @Test func ensureNamesTheWarningsOfTheValidationItRan() async throws {
        let harness = try ClusterJSONHarness.make("ensure-warnings")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(exit: 0, lines: try twoWarnings())

        let outcome = await harness.runner.run(
            harness.invocation(.ensure, target: .validated))
        #expect(outcome.exitCode == 0)
        #expect(outcome.envelope.state == "ready")
        #expect(outcome.envelope.layers?.first { $0.layer == "profileValidation" }?.state
            == "warn (2)")
        #expect(outcome.envelope.advisoryDetails?.map(\.code) == ["quotaCommand", "auth"])
        // The plan step names the checks as well as counting them.
        #expect(outcome.envelope.plan?.first { $0.step == "validate" }?.reason
            == "the remote profile validated with 2 warning(s) (quotaCommand, auth) "
            + "— not blocking")
    }

    @Test func theOperationRecordsTranscriptNamesTheSite() async throws {
        // What `ensure` ran is kept as an operation record, and a person
        // reads its transcript afterwards. It showed `--site <id>`.
        let harness = try ClusterJSONHarness.make("ensure-transcript")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(
            exit: 1, lines: try EngineReportFixture.load().printed)
        _ = await harness.runner.run(harness.invocation(.ensure, target: .validated))
        let record = try #require(harness.operationStore.records(forSite: Self.site).first)
        let validation = record.transcript.filter {
            $0.contains("steerlab-cli cluster ")
        }
        #expect(!validation.isEmpty)
        #expect(!record.transcript.contains { $0.contains("--site <id>") })
        #expect(validation.contains {
            $0.contains("`steerlab-cli cluster sites export --site \(Self.site) --out <file>`")
        })
    }

    /// A validation that ran and failed is a failure of `ensure`, as it is
    /// of `cluster validate`: `failed`, exit 70, the code `validateFailed`,
    /// the validation's own message, and a repair that points at the
    /// failures' own repairs, which the answer carries beside it.
    ///
    /// It used to answer `planned`, exit 0, with the next action `cluster
    /// ensure`. Before 0.9.25 it also said that the profile "has not been
    /// validated … yet", beside `notRun`.
    @Test func ensureCarriesAFailedValidationIntoItsResult() async throws {
        let harness = try ClusterJSONHarness.make("ensure-failed")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(
            exit: 1, lines: try EngineReportFixture.load().printed)

        let outcome = await harness.runner.run(
            harness.invocation(.ensure, target: .validated))
        #expect(outcome.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(outcome.exitCode == 70)
        #expect(outcome.envelope.step == "validate")
        #expect(outcome.envelope.nextAction == nil)
        #expect(outcome.envelope.retryAfterSeconds == nil)
        #expect(outcome.envelope.layers?.first { $0.layer == "profileValidation" }?.state
            == "fail (2)")
        // The validation's own message: the one `cluster validate` gives.
        let alone = try ClusterJSONHarness.make("validate-failed-alone")
        await alone.scriptSiteUpToValidation()
        await alone.scriptValidation(exit: 1, lines: try EngineReportFixture.load().printed)
        let validated = await alone.runner.run(alone.invocation(.validate))
        #expect(outcome.envelope.message == validated.envelope.message)
        #expect(outcome.envelope.message.hasPrefix("FAIL metadataRoot:"))
        #expect(!outcome.envelope.message.contains("last validated with failures"))
        #expect(!outcome.envelope.message.contains("has not been validated"))
        // The same code as `cluster validate`, and a repair that points at
        // the failures' own repairs and ends with the command to repeat.
        let error = try #require(outcome.envelope.error)
        #expect(error.code == "validateFailed")
        #expect(error.code == validated.envelope.error?.code)
        #expect(error.reason == outcome.envelope.message)
        #expect(
            error.repairAction
                == "Carry out the repair of each failure listed in advisoryDetails "
                + "(printed as ADVISORY lines without --json). Then run `steerlab-cli "
                + "cluster ensure --site example-cluster --target validated` again, with "
                + "any other option this invocation was given, which runs the validation "
                + "again. A repeat before the cause is corrected fails the same way.")
        let details = try #require(outcome.envelope.advisoryDetails)
        #expect(details.filter { $0.severity == "failure" }.map(\.code)
            == ["metadataRoot", "runRoot"])
        #expect(details.allSatisfy { $0.repairAction != nil })
        // Every sentence `cluster validate` gives about the findings is here.
        let sentences = try #require(outcome.envelope.advisories)
        for sentence in try #require(validated.envelope.advisories) {
            #expect(sentences.contains(sentence))
        }
        // One validation, not a second to find out what the first said.
        let calls = await harness.shell.joinedCalls()
        #expect(calls.filter { $0.contains("profile validate") }.count == 1)
        // The record keeps the code and the repair.
        let record = try #require(
            harness.operationStore.records(forSite: Self.site)
                .first { $0.operationID == outcome.envelope.operationID })
        #expect(record.state == .failed)
        #expect(record.failureCode == "validateFailed")
        #expect(record.repairAction == error.repairAction)
        // The document and the text carry the error and its repair.
        let document = try ClusterJSONHarness.document(outcome.envelope)
        #expect(document["state"] as? String == "failed")
        #expect((document["error"] as? [String: Any])?["code"] as? String == "validateFailed")
        #expect(document["nextAction"] == nil)
        let text = ClusterCLIRenderer.humanText(outcome.envelope)
        #expect(text.contains("  error [validateFailed]: FAIL metadataRoot:"))
        #expect(text.contains("  repair: Carry out the repair of each failure"))
    }

    /// `cluster connect` is the same coordinator with no permission, and a
    /// failed validation ends it the same way. Its repair names `connect`
    /// as the command to repeat.
    @Test func connectCarriesAFailedValidationTheSameWay() async throws {
        let harness = try ClusterJSONHarness.make("connect-failed-validation")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(
            exit: 1, lines: try EngineReportFixture.load().printed)

        let outcome = await harness.runner.run(harness.invocation(.connect))
        #expect(outcome.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(outcome.exitCode == 70)
        #expect(outcome.envelope.step == "validate")
        #expect(outcome.envelope.nextAction == nil)
        let error = try #require(outcome.envelope.error)
        #expect(error.code == "validateFailed")
        #expect(
            error.repairAction
                == "Carry out the repair of each failure listed in advisoryDetails "
                + "(printed as ADVISORY lines without --json). Then run `steerlab-cli "
                + "cluster connect --site example-cluster` again, with any other option "
                + "this invocation was given, which runs the validation again. A repeat "
                + "before the cause is corrected fails the same way.")
        #expect(
            try ClusterCLIParser.parse(["connect", "--site", "example-cluster"]).verb
                == .connect)
    }

    /// A validation that passed is not a failure, whatever it warned about:
    /// the engine's warnings, and the client's own warning for a report it
    /// could not read.
    @Test func aValidationThatPassedWithWarningsIsNotAFailureUnderEnsure() async throws {
        let unreadable = try ClusterJSONHarness.make("ensure-unreadable-report")
        await unreadable.scriptSiteUpToValidation()
        await unreadable.scriptValidation(exit: 0, lines: ["a banner and no report"])
        let unread = await unreadable.runner.run(
            unreadable.invocation(.ensure, target: .validated))
        #expect(unread.envelope.state == ClusterLifecycleState.ready.rawValue)
        #expect(unread.exitCode == 0)
        #expect(unread.envelope.error == nil)
        #expect(unread.envelope.advisoryDetails?.map(\.code) == ["profileValidateUnreadable"])
        #expect(unread.envelope.advisoryDetails?.map(\.severity) == ["warning"])

        let warned = try ClusterJSONHarness.make("ensure-warned")
        await warned.scriptSiteUpToValidation()
        await warned.scriptValidation(
            exit: 0,
            lines: [
                "OK   profile: cluster/login/slurm",
                "WARN transfer: no transfer method is declared",
                "0 failure(s), 1 warning(s)",
            ])
        let passed = await warned.runner.run(warned.invocation(.ensure, target: .validated))
        #expect(passed.envelope.state == ClusterLifecycleState.ready.rawValue)
        #expect(passed.exitCode == 0)
        #expect(passed.envelope.error == nil)
        #expect(passed.envelope.advisoryDetails?.map(\.code) == ["transfer"])
    }

    /// The client's own failure for a command that did not report, with
    /// ssh's own exit code: the session was lost, the message says so, and
    /// the repair is about the session and not about the failed checks.
    @Test func ensureWhoseValidationLostItsSessionSaysSoAndRepairsTheSession() async throws {
        let harness = try ClusterJSONHarness.make("ensure-validation-session")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(
            exit: 255, lines: ["ssh: connect to host login.example.edu port 22: timed out"])

        let outcome = await harness.runner.run(
            harness.invocation(.ensure, target: .validated))
        #expect(outcome.envelope.state == ClusterLifecycleState.failed.rawValue)
        #expect(outcome.exitCode == 70)
        #expect(
            outcome.envelope.message
                == "profile validate exited 255, and its output could not be read as a "
                + "report (its output ended: ssh: connect to host login.example.edu port "
                + "22: timed out). The SSH session to the site was lost, most likely: 255 is the exit "
                + "code ssh gives for a failure of its own.")
        let error = try #require(outcome.envelope.error)
        #expect(error.code == "validateFailed")
        #expect(
            error.repairAction
                == "The SSH session to the site was most likely lost, and then there is "
                + "nothing to correct on the site or in the site profile. Check the "
                + "session with `steerlab-cli cluster auth status --site "
                + "example-cluster`, and where it is not alive authenticate again with "
                + "`steerlab-cli cluster auth open --site example-cluster`. Where it is "
                + "alive, the command itself ended with 255, and the message says how "
                + "its output ended. Then run `steerlab-cli cluster ensure "
                + "--site example-cluster --target validated` again, with any other "
                + "option this invocation was given, which runs the validation again. A "
                + "repeat while the session is not alive stops at the authentication "
                + "step.")
    }

    @Test func aPlanOrAnyLifecycleResultThatCarriesTheLayerNamesItsFindings() throws {
        // `cluster plan` executes nothing, so in a fresh process its layer is
        // `notRun`. Wherever a lifecycle result does carry a validation, the
        // one projection every lifecycle verb uses names what it found.
        let finding = ClusterProfileValidationFinding(
            code: "slurm:gres", severity: .warning,
            message: "STEERLAB_SLURM_GRES should name a concrete GPU type",
            repairAction: "Set `scheduler.slurm.defaultGres` in the site profile.")
        let observed = ClusterObservedState(
            siteID: Self.site, siteName: "Example Cluster",
            profileValidation: .warn(findings: [finding]))
        let plan = ClusterLifecyclePlanner.plan(
            site: ClusterSiteProfile.exampleCluster, observed: observed,
            target: .validated, permissions: [])
        let result = ClusterLifecycleResult(
            operationID: "cluster-1", siteID: Self.site, siteName: "Example Cluster",
            target: .validated, state: .planned, changed: false, message: "m",
            tokenAvailable: false, observed: observed, plan: plan)
        for verb in [ClusterCLIVerb.plan, .ensure, .connect] {
            let envelope = ClusterCLIEnvelope.lifecycle(verb: verb, result: result)
            #expect(envelope.advisoryDetails == [
                ClusterCLIEnvelope.Advisory(
                    layer: "profileValidation", code: "slurm:gres", severity: "warning",
                    message: "STEERLAB_SLURM_GRES should name a concrete GPU type",
                    repairAction: "Set `scheduler.slurm.defaultGres` in the site profile.",
                    path: nil)
            ])
            #expect(envelope.advisories == [
                "profile validation warning, slurm:gres: STEERLAB_SLURM_GRES should "
                    + "name a concrete GPU type — repair: Set "
                    + "`scheduler.slurm.defaultGres` in the site profile."
            ])
        }
    }
}

// MARK: - Redaction

struct ClusterRedactionTests {

    @Test func aNameEndsWhereAPathComponentEndsInASentence() {
        // Each of these used to lose the punctuation after the name.
        let cases: [(String, String)] = [
            ("(`mkdir -p /scratch/someone`). If the path",
             "(`mkdir -p /scratch/<user>`). If the path"),
            ("see /home/someone, then /work/someone; or /Users/someone: done",
             "see /home/<user>, then /work/<user>; or /Users/<user>: done"),
            ("the folder is /scratch/someone.", "the folder is /scratch/<user>."),
            ("\"/home/someone\" and '/home/someone'", "\"/home/<user>\" and '/home/<user>'"),
            // What already worked still does.
            ("/home/someone/steerlab/runs", "/home/<user>/steerlab/runs"),
            ("cd /scratch/first.last/x", "cd /scratch/<user>/x"),
            ("/home/someone", "/home/<user>"),
            ("no path here", "no path here"),
        ]
        for (text, expected) in cases {
            #expect(ClusterCLIRedaction.redact(text) == expected)
            // Redacting what is already redacted changes nothing.
            #expect(ClusterCLIRedaction.redact(expected) == expected)
        }
    }

    @Test func theSitesDeclaredStorageRootsAreReplacedWhole() {
        let paths = ClusterCLIRedaction.sitePaths(
            storageRoots: [
                "workspace": "/project/lab-someone/steerlab",
                "run": "/project/lab-someone/steerlab/runs/",
                "metadata": "$HOME/steerlab-meta",       // not written out: skipped
                "nodeCache": "/",                        // nothing to name
                "asset": "/scratch/someone/assets",
                "hfCache": "/home/someone",              // a root and a name: skipped
            ],
            findings: [
                (code: "runRoot", path: "/project/lab-someone/steerlab/runs"),
                (code: "lensLibraryRoot", path: "/gpfs/lab/someone/lenses"),
            ])
        // Longest first, so a folder inside a root is replaced before it. A
        // finding whose path is a declared root takes the root's name.
        #expect(paths.map(\.placeholder) == [
            "<storageRoots.run>", "<storageRoots.workspace>", "<lensLibraryRoot path>",
            "<storageRoots.asset>",
        ])
        let redact: (String) -> String = { ClusterCLIRedaction.redact($0, sitePaths: paths) }
        #expect(redact("wrote /project/lab-someone/steerlab/runs/r1/meta.json")
            == "wrote <storageRoots.run>/r1/meta.json")
        #expect(redact("(`ls /project/lab-someone/steerlab`).")
            == "(`ls <storageRoots.workspace>`).")
        #expect(redact("/gpfs/lab/someone/lenses is not a folder")
            == "<lensLibraryRoot path> is not a folder")
        #expect(redact("assets in /scratch/someone/assets.")
            == "assets in <storageRoots.asset>.")
        // A path that only begins like a root is another path, and is left
        // to the general rule.
        #expect(redact("/project/lab-someone/steerlab2/x")
            == "/project/lab-someone/steerlab2/x")
        #expect(redact("/scratch/someone/assets-old") == "/scratch/<user>/assets-old")
        // The general rule still runs on everything else in the string.
        #expect(redact("ssh someone@login and /home/someone/x beside "
            + "/project/lab-someone/steerlab")
            == "ssh <user>@login and /home/<user>/x beside <storageRoots.workspace>")
    }

    /// **Final review 2.** A component that begins with `$` is a variable,
    /// not an account name: it is left as written, and the brace of
    /// `${USER}` is not taken for the end of a name.
    @Test func aVariableInAPathIsNotTakenForAnAccountName() {
        let cases: [(String, String)] = [
            ("/scratch/${USER}/y", "/scratch/${USER}/y"),
            ("cd /scratch/$USER/x; ls /home/$LOGNAME", "cd /scratch/$USER/x; ls /home/$LOGNAME"),
            ("export TMP=\"/work/${USER}\"", "export TMP=\"/work/${USER}\""),
            // A name beside a variable is still a name.
            ("/scratch/someone/${USER}", "/scratch/<user>/${USER}"),
            ("/scratch/${USER}/y and /scratch/someone/y",
             "/scratch/${USER}/y and /scratch/<user>/y"),
        ]
        for (text, expected) in cases {
            #expect(ClusterCLIRedaction.redact(text) == expected)
            #expect(ClusterCLIRedaction.redact(expected) == expected)
        }
    }

    /// **Final review 2.** The review's inputs, on an envelope built by hand:
    /// values and paths that are under none of the four general roots (and
    /// one where the account is the second folder under one). Every value of
    /// the environment-file block is one placeholder; the link's target, the
    /// previous file, the file's own path, and the bootstrap prefix are
    /// replaced whole, in the block and in every sentence. What makes the
    /// report diagnosable is as it was.
    @Test func aRedactedEnvelopeNamesNoAccountInItsEnvironmentFileBlock() throws {
        let previous = "/users/someone/steerlab-cluster.env.previous-0123abcd"
        let target = "/gpfs/group/someone/dotfiles/steerlab.env"
        let prefix = "/project/lab/someone/envs/steerlab"
        let path = "/lustre/lab/someone/steerlab-cluster.env"
        var envelope = ClusterCLIEnvelope(
            verb: "cluster bootstrap apply", state: .failed,
            message: "the environment file \(path) was replaced; the old file is kept as "
                + "\(previous).")
        let file = ClusterEnvironmentFileReport(
            state: .differs, disposition: .replaced, path: path,
            installedSHA256: String(repeating: "a", count: 64),
            renderSHA256: String(repeating: "b", count: 64),
            onlyOnSite: [
                .init(
                    name: "EXAMPLE_HF", value: #""/work/lab/someone/hf""#, masked: false,
                    profileField: "environment.extraExports"),
                .init(
                    name: "EXAMPLE_CACHE", value: "/project/lab/someone/hf-cache",
                    masked: false, profileField: "environment.extraExports"),
                .init(
                    name: "EXAMPLE_QUOTA", value: #""lfs quota -u someone /lustre""#,
                    masked: false, profileField: "environment.extraExports"),
                .init(
                    name: "EXAMPLE_API_TOKEN",
                    value: ClusterEnvironmentFileReport.maskedValue, masked: true,
                    profileField: nil),
            ],
            onlyInProfile: [
                .init(
                    name: "STEERLAB_ARCHIVE_ROOT", value: #""/lustre/lab/someone/archive""#,
                    masked: false, profileField: "constraints.storageRoots.archive")
            ],
            changed: [
                .init(
                    name: "STEERLAB_ROOT", siteValue: #""/lustre/lab/someone/ws-old""#,
                    profileValue: #""/lustre/lab/someone/ws""#, masked: false,
                    profileField: "constraints.storageRoots.workspace")
            ],
            uncomparedLineCount: 2, cause: nil, previousFile: previous, linkTarget: target)
        envelope.environmentFile = file
        envelope.advisories = [
            "The path is a symbolic link to \(target), so the file is kept by something else.",
            "In a shell there, run `. \(path) && \(prefix)/bin/steerlab-server profile "
                + "validate`.",
        ]
        envelope.error = .init(
            code: "bootstrapApplyFailed", reason: "the old file is kept as \(previous)",
            repairAction: "copy \(previous) back over \(path)")

        let redacted = envelope.redacted(
            storageRoots: ["workspace": "/lustre/lab/someone/ws"], bootstrapPrefix: prefix)
        let text = try redacted.jsonText()
        #expect(!text.contains("someone"), "the account name is in the redacted report")
        for placeholder in ["/work/<user>", "/project/", "/gpfs/", "/users/", "quota"] {
            #expect(!text.contains(placeholder), "\(placeholder)")
        }

        let block = try #require(redacted.environmentFile)
        #expect(block.onlyOnSite.map(\.value) == Array(repeating: "<redacted>", count: 4))
        #expect(block.onlyInProfile.map(\.value) == ["<redacted>"])
        #expect(block.changed.map(\.siteValue) == ["<redacted>"])
        #expect(block.changed.map(\.profileValue) == ["<redacted>"])
        #expect(block.previousFile == "<environmentFile.previousFile>")
        #expect(block.linkTarget == "<environmentFile.linkTarget>")
        #expect(block.path == "<environmentFile.path>")
        // Names, fields, the masked flag, digests, counts, state, and
        // disposition are as they were.
        #expect(block.onlyOnSite.map(\.name) == file.onlyOnSite.map(\.name))
        #expect(block.onlyOnSite.map(\.masked) == file.onlyOnSite.map(\.masked))
        #expect(block.onlyOnSite.map(\.profileField) == file.onlyOnSite.map(\.profileField))
        #expect(block.onlyInProfile.map(\.profileField) == file.onlyInProfile.map(\.profileField))
        #expect(block.changed.map(\.name) == ["STEERLAB_ROOT"])
        #expect(block.changed.map(\.profileField) == file.changed.map(\.profileField))
        #expect(block.installedSHA256 == file.installedSHA256)
        #expect(block.renderSHA256 == file.renderSHA256)
        #expect(block.uncomparedLineCount == 2)
        #expect(block.state == .differs)
        #expect(block.disposition == .replaced)

        // The sentences that quoted those paths name what each was.
        #expect(redacted.message
            == "the environment file <environmentFile.path> was replaced; the old file is "
            + "kept as <environmentFile.previousFile>.")
        #expect(redacted.advisories == [
            "The path is a symbolic link to <environmentFile.linkTarget>, so the file is "
                + "kept by something else.",
            "In a shell there, run `. <environmentFile.path> && <bootstrap prefix>/bin/"
                + "steerlab-server profile validate`.",
        ])
        #expect(redacted.error?.repairAction
            == "copy <environmentFile.previousFile> back over <environmentFile.path>")

        // A path that is none of those, and is under none of the four
        // general roots, is not found: the limit the reference states.
        var other = ClusterCLIEnvelope(
            verb: "cluster diagnose", state: .ready,
            message: "see /gpfs/group/someone/notes.txt")
        other = other.redacted(storageRoots: ["workspace": "/lustre/lab/someone/ws"])
        #expect(other.message == "see /gpfs/group/someone/notes.txt")
    }

    @Test func aRedactedEnvelopeCarriesNoAccountNameInItsLogLines() {
        var envelope = ClusterCLIEnvelope(
            verb: "cluster controller logs", state: .ready,
            message: "tailed 3 line(s) of controller job 41")
        envelope.logPath = "/project/lab-someone/steerlab/runs/controller-41.out"
        envelope.logLines = [
            "serving /project/lab-someone/steerlab on 0.0.0.0:8080",
            "token file /home/someone/.steerlab-token (mode 0600)",
            "submitted by someone@login01 from (`/scratch/someone/tmp`)",
        ]
        envelope.logLineCount = 3
        envelope.logTruncated = false
        let redacted = envelope.redacted(storageRoots: [
            "workspace": "/project/lab-someone/steerlab",
            "run": "/project/lab-someone/steerlab/runs",
        ])
        #expect(redacted.logLines == [
            "serving <storageRoots.workspace> on 0.0.0.0:8080",
            "token file /home/<user>/.steerlab-token (mode 0600)",
            "submitted by <user>@login01 from (`/scratch/<user>/tmp`)",
        ])
        #expect(redacted.logPath == "<storageRoots.run>/controller-41.out")
        // Counts and flags are not text, and are as they were.
        #expect(redacted.logLineCount == 3)
        #expect(redacted.logTruncated == false)
        // With no roots given, the general rule alone still redacts the lines.
        #expect(envelope.redacted().logLines?[1]
            == "token file /home/<user>/.steerlab-token (mode 0600)")
    }
}

// MARK: - The GPU repair, carried out on an exported profile

struct ClusterGPURepairTests {

    @Test func deletingTheTwoOlderKeysLeavesThemAgreeingWithGPUs() throws {
        // What `cluster sites export` writes for a site that declares no GPU.
        let record = ClusterSiteRecord(
            id: "example-cluster", displayName: "Example Cluster",
            profile: ClusterSiteProfile.exampleCluster)
        let exported = try ClusterSiteSanitizer.encodedExport(for: record)
        var document = try #require(
            try JSONSerialization.jsonObject(with: exported) as? [String: Any])
        var scheduler = try #require(document["scheduler"] as? [String: Any])
        var slurm = try #require(scheduler["slurm"] as? [String: Any])
        // The engine's repair says an exported profile carries all three.
        #expect(slurm["gpus"] != nil)
        #expect(slurm["gpuTypes"] != nil)
        #expect(slurm["gpuVRAMGB"] != nil)

        let declared: [[String: Any]] = [
            ["name": "A100", "vramGB": 80], ["name": "L4", "vramGB": 24], ["name": "T4"],
        ]
        func decoded() throws -> ClusterSiteProfile.SlurmSiteData {
            scheduler["slurm"] = slurm
            document["scheduler"] = scheduler
            let profile = try ClusterSiteProfile.decode(
                from: JSONSerialization.data(withJSONObject: document))
            guard case .slurm(let data) = profile.scheduler else {
                throw CocoaError(.coderInvalidValue)
            }
            return data
        }

        // "List the types in `gpus`" alone, on an exported file whose older
        // keys are empty: the older pair stays as it was written.
        slurm["gpus"] = declared
        slurm["gpuTypes"] = [String]()
        slurm["gpuVRAMGB"] = [String: Int]()
        let stale = try decoded()
        #expect(stale.gpus.map(\.name) == ["A100", "L4", "T4"])
        #expect(stale.gpuTypes.isEmpty && stale.gpuVRAMGB.isEmpty)

        // As the repair says: the two keys deleted. They are filled from
        // `gpus`, and the three agree.
        slurm.removeValue(forKey: "gpuTypes")
        slurm.removeValue(forKey: "gpuVRAMGB")
        let repaired = try decoded()
        #expect(repaired.gpus.map(\.name) == ["A100", "L4", "T4"])
        #expect(repaired.gpuTypes == ["A100", "L4", "T4"])
        #expect(repaired.gpuVRAMGB == ["A100": 80, "L4": 24])
        let vocabulary = ClusterEnvironmentRenderer.resolvedEnvironment(
            try ClusterSiteProfile.decode(
                from: JSONSerialization.data(withJSONObject: document)))
        #expect(vocabulary["STEERLAB_SLURM_GPU_TYPES"] == "A100,L4,T4")
        #expect(vocabulary["STEERLAB_SLURM_GPU_VRAM"] == "A100:80,L4:24")
    }
}
