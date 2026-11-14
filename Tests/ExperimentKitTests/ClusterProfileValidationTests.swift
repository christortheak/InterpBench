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

/// A report a test writes by hand, as the engine prints one.
private func printedReport(_ checks: [[String: String]]) throws -> [String] {
    let data = try JSONSerialization.data(
        withJSONObject: ["checks": checks, "ok": true],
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
            "repair": "Nothing needs changing when this engine is started by the "
                + "controller job.",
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
        #expect(findings.filter { $0.severity == .warning }.count == 15)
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
            #"{"checks":[{"name":"transfer","status":"warn","message":"unset","repair":"Leave it."}],"ok":true}"#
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
        #expect(findings[1].repairAction?.hasPrefix("Nothing needs changing") == true)
        #expect(result.observation.summary == "warn (2)")

        // A person reading the transcript, or the wizard's list, sees the
        // engine's text lines with each repair under its check.
        #expect(result.lines.map(\.kind) == [.ok, .warn, .other, .warn, .other, .other, .other])
        #expect(result.outcome.transcript.contains("WARN auth: cluster profile should use token or external auth"))
        #expect(result.outcome.transcript.contains { $0.hasPrefix("     repair: Nothing needs changing") })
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
        #expect(findings.count == 17)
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
        #expect(result.outcome.message
            == "profile validate exited 127 and reported no failed check; its "
            + "output ended: bash: steerlab-server: command not found")
        let finding = try #require(result.observation.findings.first)
        #expect(finding.code == "profileValidateDidNotReport")
        #expect(finding.severity == .failure)
        // This one is the client's own finding, so the client words the repair.
        #expect(finding.repairAction?.contains("cluster status --site <id>") == true)
        #expect(result.observation.summary == "fail (1)")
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
        #expect(details[1]["repairAction"]?.hasPrefix("Nothing needs changing") == true)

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
        #expect(details.count == 17)
        #expect(details.filter { $0.severity == "failure" }.map(\.code)
            == ["metadataRoot", "runRoot"])
        #expect(details.allSatisfy { $0.repairAction != nil && $0.layer == "profileValidation" })
        #expect(details.first?.path == "/steerlab-fixture-site/metadata")
        #expect(outcome.envelope.layers?.first?.state == "fail (2)")
    }

    @Test func aValidationThatNeverRanKeepsTheGeneralRepairAndSaysWhy() async throws {
        let harness = try ClusterJSONHarness.make("validate-unread")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(
            exit: 127, lines: ["bash: steerlab-server: command not found"])
        let outcome = await harness.runner.run(harness.invocation(.validate))
        #expect(outcome.exitCode == 70)
        let detail = try #require(outcome.envelope.advisoryDetails?.first)
        #expect(detail.code == "profileValidateDidNotReport")
        #expect(detail.message.contains("command not found"))
        #expect(detail.repairAction?.contains("cluster status --site \(Self.site)") == true)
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
        #expect(!text.contains("/home/someone/"))
        #expect(text.contains("/home/<user>/assets does not exist"))
        // Still a finding with a code and a repair.
        let detail = try #require(outcome.envelope.advisoryDetails?.first)
        #expect(detail.code == "assetRoot")
        #expect(detail.path == "/home/<user>/assets")
        #expect(detail.repairAction == "Create the folder (`mkdir -p /home/<user>/assets`).")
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

    @Test func ensureCarriesAFailedValidationIntoItsResult() async throws {
        // The step ran and failed, and the result used to say that the
        // profile "has not been validated … yet", beside `notRun`.
        let harness = try ClusterJSONHarness.make("ensure-failed")
        await harness.scriptSiteUpToValidation()
        await harness.scriptValidation(
            exit: 1, lines: try EngineReportFixture.load().printed)

        let outcome = await harness.runner.run(
            harness.invocation(.ensure, target: .validated))
        #expect(outcome.envelope.layers?.first { $0.layer == "profileValidation" }?.state
            == "fail (2)")
        #expect(outcome.envelope.message.contains("last validated with failures"))
        #expect(outcome.envelope.message.contains("FAIL metadataRoot:"))
        #expect(!outcome.envelope.message.contains("has not been validated"))
        let details = try #require(outcome.envelope.advisoryDetails)
        #expect(details.filter { $0.severity == "failure" }.map(\.code)
            == ["metadataRoot", "runRoot"])
        #expect(details.allSatisfy { $0.repairAction != nil })
        // One validation, not a second to find out what the first said.
        let calls = await harness.shell.joinedCalls()
        #expect(calls.filter { $0.contains("profile validate") }.count == 1)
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
