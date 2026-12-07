import Foundation
import Testing

@testable import ExperimentKit

/// Records every argv and replays canned answers by index — enough to prove a
/// refusal happened BEFORE any command ran.
private actor RecordingShell: ClusterShellRunner {
    private var queued: [ClusterShellResult]
    private var calls: [[String]] = []
    /// The site's installed environment file, as successive answers to the
    /// read `bootstrapPlan` / `bootstrapApply` make of it (public issue #18).
    /// Answered OUT OF BAND — not from the queue, and not counted among the
    /// commands — so a test scripts and counts the commands it is about. The
    /// last answer repeats; the default is "no file installed".
    private var installedFiles: [ClusterShellResult] = [
        ClusterShellResult(exitCode: 0, lines: ["STEERLAB_ENV_FILE_STATE=absent"])
    ]
    private var reads: [[String]] = []
    private var privateReads = 0

    init(_ queued: [ClusterShellResult] = []) { self.queued = queued }

    /// What the read finds, in order: each element is the file's text, or nil
    /// for "no file installed". The last one repeats.
    func installEnvironmentFiles(_ texts: [String?]) {
        installedFiles = texts.map { Self.readAnswer($0) }
    }

    /// The path is a symbolic link to `target`; `text` is what it points at
    /// (nil: the target is not there).
    func installEnvironmentFileLink(to target: String, text: String?) {
        installedFiles = [Self.readAnswer(text, linkTarget: target)]
    }

    /// The read answers with exactly these lines.
    func answerEnvironmentFileRead(lines: [String]) {
        installedFiles = [ClusterShellResult(exitCode: 0, lines: lines)]
    }

    /// The read fails outright (exit `code`, no answer).
    func failEnvironmentFileRead(exit code: Int32) {
        installedFiles = [ClusterShellResult(exitCode: code)]
    }

    static func readAnswer(_ text: String?, linkTarget: String? = nil) -> ClusterShellResult {
        ClusterShellResult(
            exitCode: 0, lines: environmentFileReadAnswer(text, linkTarget: linkTarget))
    }

    private func answerRead(_ argv: [String]) -> ClusterShellResult {
        reads.append(argv)
        return installedFiles.count > 1 ? installedFiles.removeFirst() : installedFiles[0]
    }

    func run(_ argv: [String]) async -> ClusterShellResult {
        if argv.last?.contains("STEERLAB_ENV_FILE_STATE") == true { return answerRead(argv) }
        calls.append(argv)
        guard !queued.isEmpty else { return ClusterShellResult(exitCode: 1) }
        return queued.removeFirst()
    }

    /// The read must come through HERE: the installed file's lines are never
    /// teed into a transcript. A read arriving through `run` is still
    /// answered (above), and `privateReadCount` then shows the difference.
    func runPrivately(_ argv: [String]) async -> ClusterShellResult {
        if argv.last?.contains("STEERLAB_ENV_FILE_STATE") == true {
            privateReads += 1
            return answerRead(argv)
        }
        return await run(argv)
    }

    func recordedCalls() -> [[String]] { calls }
    func callCount() -> Int { calls.count }
    func environmentFileReads() -> [[String]] { reads }
    func privateReadCount() -> Int { privateReads }
}

private final class RecordingSecretStore: ClusterSecretStore, @unchecked Sendable {
    // @unchecked Sendable: mutated only from the serialized test body and the
    // single operation under test; never escapes the test.
    private var storage: [String: String] = [:]
    func token(forKey key: String) -> String? { storage[key] }
    func hasToken(forKey key: String) -> Bool { storage[key] != nil }
    func store(_ token: String, forKey key: String) throws { storage[key] = token }
    func removeToken(forKey key: String) { storage[key] = nil }
    var snapshot: [String: String] { storage }
}

/// An in-memory stand-in for the durable bootstrap journal, so the
/// submit → persist → poll ORDER is assertable without touching disk.
///
/// @unchecked Sendable: mutated only from the serialized test body and the
/// single operation under test; never escapes the test.
private final class FakeBootstrapJournal: ClusterBootstrapJobJournal, @unchecked Sendable {
    var pending: ClusterPendingBootstrapJob?
    var recorded: [ClusterPendingBootstrapJob] = []
    var finished: [(jobID: String, succeeded: Bool, message: String)] = []
    var saveError: (any Error)?

    func pendingBootstrapJob(forSite siteID: String) -> ClusterPendingBootstrapJob? {
        pending?.siteID == siteID ? pending : nil
    }

    func recordPendingBootstrapJob(_ job: ClusterPendingBootstrapJob) throws {
        if let saveError { throw saveError }
        recorded.append(job)
        pending = job
    }

    func finishPendingBootstrapJob(
        forSite siteID: String, jobID: String, succeeded: Bool, message: String
    ) {
        finished.append((jobID: jobID, succeeded: succeeded, message: message))
        if pending?.jobID == jobID { pending = nil }
    }
}

/// The extracted, headless provisioning operations (Phase B). These are the
/// same steps the wizard runs, now callable with no UI — so the contracts that
/// used to live inside an `@Observable @MainActor` step machine are testable
/// on their own.
struct ClusterProvisioningOperationsTests {

    private func site() -> ClusterSiteProfile {
        ClusterSiteProfile(
            name: "Test Cluster",
            transport: .ssh(
                host: "login.test", proxyJump: nil, remotePort: 8080, vpnExpected: false),
            topology: .daemonInJob,
            scheduler: .slurm(
                ClusterSiteProfile.SlurmSiteData(
                    partitions: [.init(name: "batch", maxWalltimeHours: 168)],
                    defaultPartition: "batch")),
            constraints: ClusterSiteProfile.SiteConstraints(
                storageRoots: ["workspace": "/scratch/me/ws", "hfCache": "/work/lab/hf"]))
    }

    /// The default configuration for this site — materializing, per WP5 Step 7.
    private func configuration() -> ClusterProvisioningConfiguration {
        var configuration = ClusterProvisioningConfiguration()
        configuration.localPayloadPath = "/tmp/payload"
        configuration.bootstrapExecutionTarget = .slurmBatch
        configuration.bootstrapJobPartition = "batch"
        return configuration
    }

    /// The same configuration with materialization OFF — WP5 Step 7's manual,
    /// no-profile path, where `bootstrap.sh` writes its own fallback env file.
    ///
    /// The submit → persist → poll cases below use it deliberately: they assert
    /// the SCHEDULER machinery against an exactly-queued shell, and the
    /// environment push is one more call in that queue. Materialization has its
    /// own cases (including one that proves the DEFAULT pushes), so pinning
    /// these to the legacy argv keeps each test about one thing.
    private func legacyConfiguration() -> ClusterProvisioningConfiguration {
        var configuration = configuration()
        configuration.materializeEnvironmentFile = false
        return configuration
    }

    // MARK: The dry-run-before-real gate (§7.9), now durable

    @Test func bootstrapApplyRefusesAMismatchedPlanHashBeforeRunningAnything() async throws {
        let shell = RecordingShell()
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore())
        await #expect(throws: ClusterLifecycleError.self) {
            _ = try await operations.bootstrapApply(
                site: site(), configuration: configuration(),
                reviewedPlanHash: String(repeating: "f", count: 64))
        }
        // The refusal is BEFORE the command — nothing reached the cluster.
        #expect(await shell.callCount() == 0)

        do {
            _ = try await operations.bootstrapApply(
                site: site(), configuration: configuration(),
                reviewedPlanHash: String(repeating: "f", count: 64))
            Issue.record("a stale plan must refuse")
        } catch let error as ClusterLifecycleError {
            #expect(error.code == "bootstrapPlanMismatch")
            #expect(error.errorDescription?.contains("re-run the dry run") == true)
        }
    }

    @Test func bootstrapApplyRefusesWhenNoPlanWasEverReviewed() async throws {
        let shell = RecordingShell()
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore())
        do {
            _ = try await operations.bootstrapApply(
                site: site(), configuration: configuration(), reviewedPlanHash: nil)
            Issue.record("an unreviewed plan must refuse")
        } catch let error as ClusterLifecycleError {
            #expect(error.code == "bootstrapPlanMissing")
        }
        #expect(await shell.callCount() == 0)
    }

    @Test func theReviewedPlanHashRunsAndAnySettingsChangeInvalidatesIt() async throws {
        let shell = RecordingShell([
            submitResult(jobID: "7788"),
            completedResult(jobID: "7788", exitCode: 0),
        ])
        let operations = pollingOperations(shell: shell)
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: legacyConfiguration()))
        let applied = try await operations.bootstrapApply(
            site: site(), configuration: legacyConfiguration(), reviewedPlanHash: hash)
        #expect(applied.outcome.succeeded)
        #expect(applied.jobID == "7788")
        // Submit and status are separate short commands — never one long one.
        #expect(await shell.callCount() == 2)

        // Every input the plan depends on moves the hash.
        var changedResources = legacyConfiguration()
        changedResources.bootstrapJobMemory = "24G"
        #expect(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: changedResources) != hash)
        var changedRoot = legacyConfiguration()
        changedRoot.remoteRepoPath = "~/elsewhere"
        #expect(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: changedRoot) != hash)
        var editedSite = site()
        editedSite.constraints.storageRoots["workspace"] = "/scratch/other"
        #expect(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: editedSite, configuration: legacyConfiguration()) != hash)
        // …and a profile edit the command does not mention still invalidates
        // it, because the site's own hash is part of the plan hash.
        var renotedSite = site()
        renotedSite.notes = "a note the bootstrap command never sees"
        #expect(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: renotedSite, configuration: legacyConfiguration()) != hash)
    }

    // MARK: Bootstrap submit → persist → poll (review finding 5)

    /// The helper's submit-mode output.
    private func submitResult(
        jobID: String, statusFile: String? = "/scratch/me/ws/b.status",
        adopted: Bool = false
    ) -> ClusterShellResult {
        var lines = ["bootstrap-job: submitted Slurm job \(jobID)"]
        if adopted { lines.append("STEERLAB_BOOTSTRAP_ADOPT=\(jobID)") }
        lines.append("STEERLAB_BOOTSTRAP_JOB_ID=\(jobID)")
        if let statusFile { lines.append("STEERLAB_BOOTSTRAP_STATUS_FILE=\(statusFile)") }
        return ClusterShellResult(exitCode: 0, lines: lines)
    }

    private func statusResult(_ verdict: String, jobID: String) -> ClusterShellResult {
        ClusterShellResult(
            exitCode: 0, lines: ["STEERLAB_BOOTSTRAP_STATUS=\(verdict) job=\(jobID)"])
    }

    /// A terminal status, with the job log the helper forwards behind it.
    private func completedResult(jobID: String, exitCode: Int) -> ClusterShellResult {
        let verdict = exitCode == 0 ? "completed-ok" : "completed-code-\(exitCode)"
        let step = exitCode == 0 ? "ok" : "failed"
        return ClusterShellResult(
            exitCode: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=\(verdict) job=\(jobID) exit=\(exitCode)",
                "installing…",
                #"{"ok":"# + (exitCode == 0 ? "true" : "false")
                    + #","steps":{"condaDetect":"\#(step)"},"envFile":"/e","prefix":"/p"}"#,
            ])
    }

    /// Operations that poll with no delay and a small budget, so a test can
    /// exercise the loop without waiting on a real cadence.
    private func pollingOperations(
        shell: RecordingShell, pollLimit: Int = 6
    ) -> ClusterProvisioningOperations {
        ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore(),
            bootstrapPollDelay: .zero, bootstrapPollLimit: pollLimit)
    }

    @Test func aSubmittedBootstrapJobIsPersistedBeforeItIsEverPolled() async throws {
        // The defect this closes: the old apply held one SSH session open from
        // sbatch to completion, so a sleeping Mac between the two lost every
        // record of a job that had really been queued.
        let shell = RecordingShell([
            submitResult(jobID: "9001"),
            statusResult("pending", jobID: "9001"),
            statusResult("running", jobID: "9001"),
            completedResult(jobID: "9001", exitCode: 0),
        ])
        let journal = FakeBootstrapJournal()
        let operations = pollingOperations(shell: shell)
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: legacyConfiguration()))
        let applied = try await operations.bootstrapApply(
            site: site(), configuration: legacyConfiguration(), reviewedPlanHash: hash,
            journal: journal, siteID: "site-1")

        #expect(applied.outcome.succeeded)
        #expect(applied.jobID == "9001")
        #expect(applied.statusFile == "/scratch/me/ws/b.status")
        #expect(applied.verdict == .completed(exitCode: 0))
        #expect(applied.stillPending == false)
        // Persisted with the job id AND its status file, before any poll.
        let recorded = try #require(journal.recorded.first)
        #expect(recorded.jobID == "9001")
        #expect(recorded.statusFile == "/scratch/me/ws/b.status")
        #expect(recorded.planHash == hash)
        #expect(journal.finished.first?.jobID == "9001")
        #expect(journal.finished.first?.succeeded == true)

        // One submit, then N independent status probes — no held connection.
        let calls = await shell.recordedCalls()
        #expect(calls.count == 4)
        #expect(calls[0].joined(separator: " ").contains("submit-bootstrap-job.sh"))
        for probe in calls.dropFirst() {
            let text = probe.joined(separator: " ")
            #expect(text.contains("--status"))
            #expect(text.contains("--job-id 9001"))
            #expect(text.contains("--status-file /scratch/me/ws/b.status"))
        }
    }

    @Test func aPendingRecordIsResumedInsteadOfSubmittingASecondJob() async throws {
        // The retry-after-sleep path: the journal already names a job, so the
        // FIRST command this makes is a status probe, not an sbatch.
        let shell = RecordingShell([completedResult(jobID: "4242", exitCode: 0)])
        let journal = FakeBootstrapJournal()
        journal.pending = ClusterPendingBootstrapJob(
            siteID: "site-1", jobID: "4242", statusFile: "/scratch/me/ws/old.status")
        let operations = pollingOperations(shell: shell)
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: legacyConfiguration()))
        let applied = try await operations.bootstrapApply(
            site: site(), configuration: legacyConfiguration(), reviewedPlanHash: hash,
            journal: journal, siteID: "site-1")

        #expect(applied.outcome.succeeded)
        #expect(applied.jobID == "4242")
        #expect(applied.adopted)
        #expect(journal.recorded.isEmpty)   // nothing new was submitted
        let calls = await shell.recordedCalls()
        #expect(calls.count == 1)
        #expect(calls[0].joined(separator: " ").contains("--status"))
        #expect(!calls[0].joined(separator: " ").contains("--bootstrap-script"))
        #expect(applied.outcome.transcript.contains {
            $0.contains("resuming job 4242")
        })
    }

    @Test func theHelpersOwnAdoptMarkerIsCarriedIntoTheOutcome() async throws {
        // Even with no local record (the wizard's path), the cluster-side
        // breadcrumb refuses to queue a second bootstrap and says so.
        let shell = RecordingShell([
            submitResult(jobID: "5150", adopted: true),
            completedResult(jobID: "5150", exitCode: 0),
        ])
        let operations = pollingOperations(shell: shell)
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: legacyConfiguration()))
        let applied = try await operations.bootstrapApply(
            site: site(), configuration: legacyConfiguration(), reviewedPlanHash: hash)
        #expect(applied.adopted)
        #expect(applied.jobID == "5150")
        #expect(applied.outcome.transcript.contains { $0.contains("adopted, not resubmitted") })
    }

    @Test func anUnfinishedJobStaysPendingAndAdoptableRatherThanFailing() async throws {
        let shell = RecordingShell([
            submitResult(jobID: "777"),
            statusResult("pending", jobID: "777"),
            statusResult("pending", jobID: "777"),
        ])
        let journal = FakeBootstrapJournal()
        let operations = pollingOperations(shell: shell, pollLimit: 2)
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: legacyConfiguration()))
        let applied = try await operations.bootstrapApply(
            site: site(), configuration: legacyConfiguration(), reviewedPlanHash: hash,
            journal: journal, siteID: "site-1")

        #expect(applied.stillPending)
        #expect(applied.jobID == "777")
        // NOT reported as bootstrapped…
        #expect(!applied.outcome.succeeded)
        // …and NOT closed out, so the next invocation resumes this job.
        #expect(journal.finished.isEmpty)
        #expect(journal.recorded.count == 1)
        #expect(applied.outcome.message.contains("resumes following this job"))
    }

    @Test func aVanishedJobFailsAndAFailedProbeNeverDoes() async throws {
        // A job that left the queue with no status record is a real failure…
        let vanished = RecordingShell([
            submitResult(jobID: "31"),
            ClusterShellResult(
                exitCode: 0, lines: ["STEERLAB_BOOTSTRAP_STATUS=vanished job=31"]),
        ])
        let journal = FakeBootstrapJournal()
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: legacyConfiguration()))
        let gone = try await pollingOperations(shell: vanished).bootstrapApply(
            site: site(), configuration: legacyConfiguration(), reviewedPlanHash: hash,
            journal: journal, siteID: "site-1")
        #expect(!gone.outcome.succeeded)
        #expect(!gone.stillPending)
        #expect(gone.verdict == .vanished(state: nil))
        #expect(journal.finished.first?.succeeded == false)

        // …but an unreadable probe is not: an unproven death never licenses a
        // resubmit, so the job stays pending and adoptable.
        let unreadable = RecordingShell([
            submitResult(jobID: "32"),
            ClusterShellResult(exitCode: 255, lines: ["ssh: connection closed"]),
            ClusterShellResult(exitCode: 255, lines: ["ssh: connection closed"]),
        ])
        let secondJournal = FakeBootstrapJournal()
        let stuck = try await pollingOperations(shell: unreadable, pollLimit: 2)
            .bootstrapApply(
                site: site(), configuration: legacyConfiguration(), reviewedPlanHash: hash,
                journal: secondJournal, siteID: "site-1")
        #expect(stuck.stillPending)
        #expect(secondJournal.finished.isEmpty)
    }

    @Test func aFailedBootstrapJobNamesTheStepFromTheForwardedLog() async throws {
        let shell = RecordingShell([
            submitResult(jobID: "88"),
            completedResult(jobID: "88", exitCode: 3),
        ])
        let journal = FakeBootstrapJournal()
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: legacyConfiguration()))
        let applied = try await pollingOperations(shell: shell).bootstrapApply(
            site: site(), configuration: legacyConfiguration(), reviewedPlanHash: hash,
            journal: journal, siteID: "site-1")
        #expect(!applied.outcome.succeeded)
        #expect(applied.verdict == .completed(exitCode: 3))
        // The status probe forwards the job log, so the report still parses.
        #expect(applied.report?.ok == false)
        #expect(applied.outcome.message.contains("condaDetect"))
        #expect(journal.finished.first?.succeeded == false)
    }

    @Test func aSubmissionThatReportsNoJobIdIsAFailure() async throws {
        let shell = RecordingShell([
            ClusterShellResult(exitCode: 0, lines: ["bootstrap-job: nothing to say"])
        ])
        let journal = FakeBootstrapJournal()
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: legacyConfiguration()))
        let applied = try await pollingOperations(shell: shell).bootstrapApply(
            site: site(), configuration: legacyConfiguration(), reviewedPlanHash: hash,
            journal: journal, siteID: "site-1")
        #expect(!applied.outcome.succeeded)
        #expect(applied.jobID == nil)
        #expect(journal.recorded.isEmpty)
        #expect(await shell.callCount() == 1)   // never polled a job we do not have
    }

    // MARK: Parsing the helper's two machine-readable contracts

    @Test func theSubmitMarkersParseIntoASubmission() {
        let parsed = ClusterBootstrapSubmission.parse(lines: [
            "bootstrap-job: submitted Slurm job 4242",
            "STEERLAB_BOOTSTRAP_JOB_ID=4242",
            "STEERLAB_BOOTSTRAP_STATUS_FILE=/scratch/ws/b.status",
            "STEERLAB_BOOTSTRAP_LOG=/scratch/ws/b.log",
        ])
        #expect(parsed == ClusterBootstrapSubmission(
            jobID: "4242", statusFile: "/scratch/ws/b.status", adopted: false))

        let adopted = ClusterBootstrapSubmission.parse(lines: [
            "STEERLAB_BOOTSTRAP_ADOPT=99",
            "STEERLAB_BOOTSTRAP_JOB_ID=99",
        ])
        #expect(adopted?.adopted == true)
        #expect(adopted?.statusFile == nil)

        // No marker, no job: never invent one from prose.
        #expect(ClusterBootstrapSubmission.parse(lines: ["submitted job 4242"]) == nil)
        #expect(ClusterBootstrapSubmission.parse(
            lines: ["STEERLAB_BOOTSTRAP_JOB_ID="]) == nil)
    }

    @Test func everyStatusVerdictParsesAndOnlyTerminalOnesEndThePoll() {
        func parse(_ line: String) -> ClusterBootstrapJobVerdict? {
            ClusterBootstrapJobVerdict.parse(lines: ["noise", line, ])
        }
        #expect(parse("STEERLAB_BOOTSTRAP_STATUS=pending job=7 state=PENDING")
            == .pending(state: "PENDING"))
        #expect(parse("STEERLAB_BOOTSTRAP_STATUS=running job=7 state=RUNNING")
            == .running(state: "RUNNING"))
        #expect(parse("STEERLAB_BOOTSTRAP_STATUS=completed-ok job=7 exit=0")
            == .completed(exitCode: 0))
        #expect(parse("STEERLAB_BOOTSTRAP_STATUS=completed-code-12 job=7 exit=12")
            == .completed(exitCode: 12))
        #expect(parse("STEERLAB_BOOTSTRAP_STATUS=vanished job=7") == .vanished(state: nil))
        guard case .unknown = parse("STEERLAB_BOOTSTRAP_STATUS=unknown job=7") else {
            Issue.record("an unreadable state must parse as unknown")
            return
        }
        #expect(parse("bootstrap-job: still waiting") == nil)
        #expect(parse("STEERLAB_BOOTSTRAP_STATUS=completed-code-x job=7") == nil)

        // The verdict LINE outranks the forwarded log that follows it.
        #expect(ClusterBootstrapJobVerdict.parse(lines: [
            "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=7 exit=0",
            #"{"ok":true,"steps":{}}"#,
        ]) == .completed(exitCode: 0))

        #expect(ClusterBootstrapJobVerdict.completed(exitCode: 0).isTerminal)
        #expect(ClusterBootstrapJobVerdict.vanished(state: nil).isTerminal)
        #expect(!ClusterBootstrapJobVerdict.pending(state: nil).isTerminal)
        #expect(!ClusterBootstrapJobVerdict.running(state: nil).isTerminal)
        // An unreadable status must NOT end the poll — it is not a verdict.
        #expect(!ClusterBootstrapJobVerdict.unknown(reason: "ssh died").isTerminal)
    }

    @Test func theStatusProbeIsShortLivedAndRefusesUnsafeInputs() throws {
        let argv = try #require(
            ClusterProvisioner.bootstrapJobStatusArgv(
                site: site(), remoteRepoPath: "~/steerlab", squeueCommand: "squeue",
                jobID: "4242", statusFile: "/scratch/me/ws/b.status"))
        let text = argv.joined(separator: " ")
        #expect(text.contains("submit-bootstrap-job.sh --status"))
        #expect(text.contains("--job-workspace /scratch/me/ws"))
        #expect(text.contains("--job-id 4242"))
        #expect(!text.contains("--wait"))

        // A job id is DATA off a disk record — it never becomes shell words.
        #expect(
            ClusterProvisioner.bootstrapJobStatusArgv(
                site: site(), remoteRepoPath: "~/steerlab", squeueCommand: "squeue",
                jobID: "4242; rm -rf /", statusFile: nil) == nil)
        #expect(
            ClusterProvisioner.bootstrapJobStatusArgv(
                site: site(), remoteRepoPath: "~/steerlab",
                squeueCommand: "squeue; touch /tmp/x", jobID: "1", statusFile: nil) == nil)
        // No workspace, no job to read a status from.
        var noWorkspace = site()
        noWorkspace.constraints.storageRoots["workspace"] = ""
        #expect(
            ClusterProvisioner.bootstrapJobStatusArgv(
                site: noWorkspace, remoteRepoPath: "~/steerlab", squeueCommand: "squeue",
                jobID: "1", statusFile: nil) == nil)
    }

    @Test func theSubmitCommandNeverWaitsAndTheDryRunNeverForcesANewJob() throws {
        let submit = try #require(
            ClusterProvisioningOperations.bootstrapArgv(
                site: site(), configuration: configuration(), dryRun: false))
            .joined(separator: " ")
        #expect(!submit.contains("--wait"))
        #expect(!submit.contains("--force-new"))

        let forced = try #require(
            ClusterProvisioningOperations.bootstrapArgv(
                site: site(), configuration: configuration(), dryRun: false,
                forceNewJob: true))
            .joined(separator: " ")
        #expect(forced.contains("--force-new"))

        // The reviewed plan must not depend on a recovery decision.
        let plan = try #require(
            ClusterProvisioningOperations.bootstrapArgv(
                site: site(), configuration: configuration(), dryRun: true,
                forceNewJob: true))
            .joined(separator: " ")
        #expect(!plan.contains("--force-new"))
        #expect(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: configuration())
                == ClusterProvisioningOperations.bootstrapPlanHash(
                    site: site(), configuration: configuration()))
    }

    // MARK: WP5 Steps 6–7 — environment materialization (the default path)

    /// Materialization stated explicitly. Identical to `configuration()` since
    /// Step 7 made it the default; kept so the cases below name what they test.
    private func materializing() -> ClusterProvisioningConfiguration {
        var configuration = configuration()
        configuration.materializeEnvironmentFile = true
        return configuration
    }

    /// **WP5 Step 7 — the profile is the authority by default.** A caller that
    /// composes nothing special materializes: the argv carries the render's
    /// path and digest, so what the cluster sources is the site profile's
    /// environment rather than `bootstrap.sh`'s built-in constants.
    ///
    /// Opting out reproduces the pre-WP5 argv exactly — same words, same plan
    /// hash literal — which is what keeps `--no-materialize-env` an escape
    /// hatch rather than a third behaviour.
    @Test func materializationIsOnByDefaultAndTheLegacyPathIsExplicit() throws {
        #expect(ClusterProvisioningConfiguration().materializeEnvironmentFile == true)
        #expect(configuration().materializeEnvironmentFile == true)
        #expect(configuration() == materializing())
        #expect(
            ClusterProvisioningOperations.renderedEnvironment(
                site: site(), configuration: configuration()) != nil)
        for dryRun in [true, false] {
            let argv = try #require(
                ClusterProvisioningOperations.bootstrapArgv(
                    site: site(), configuration: configuration(), dryRun: dryRun))
                .joined(separator: " ")
            #expect(argv.contains("--env-file-from ~/.steerlab/rendered-cluster.env"))
            #expect(
                argv.contains(
                    "--env-file-sha256 \(ClusterEnvironmentRenderer.envFileDigest(site()))"))
        }

        // The opt-out: no rendered environment, and not a word about one.
        #expect(legacyConfiguration().materializeEnvironmentFile == false)
        #expect(
            ClusterProvisioningOperations.renderedEnvironment(
                site: site(), configuration: legacyConfiguration()) == nil)
        for dryRun in [true, false] {
            let argv = try #require(
                ClusterProvisioningOperations.bootstrapArgv(
                    site: site(), configuration: legacyConfiguration(), dryRun: dryRun))
                .joined(separator: " ")
            #expect(!argv.contains("--env-file-from"))
            #expect(!argv.contains("--env-file-sha256"))
        }
        // Both hashes are literals, so a regression cannot be masked by
        // recomputing "what it is now" on both sides. The second is the value
        // this project has approved since long before WP5.
        //
        // The FIRST moved at WP5 step 10 (was
        // c1fe221bb1ecdf3d8138addb8a7dff81124244081140cb9f8192d9dd16715eee):
        // the rendered environment now states the site's login-node policy, and
        // the environment's digest rides in this argv. That is the firewall
        // working as designed — a plan approved before the environment changed
        // must be re-planned and re-approved, not silently reused. The legacy
        // (non-materializing) hash below is unchanged, which is the proof that
        // only the rendered environment moved.
        #expect(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: configuration())
                == "b25de7f311582371d13c8be980e2f87d50f243bceea7c83a5e8243da01e3d689")
        #expect(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: legacyConfiguration())
                == "4e1921dd2191197a055d796f25f0f9ad6b5cca54fe0ecb6a91ed9fb9a17eb155")
    }

    /// Opting in appends exactly two words, and the digest they carry is the
    /// digest of the rendered environment — which is what puts the environment
    /// inside the reviewed plan hash (audit §3.3, §6.4).
    @Test func materializationPutsTheRenderedEnvironmentInsideThePlanHash() throws {
        let plan = try #require(
            ClusterProvisioningOperations.renderedEnvironment(
                site: site(), configuration: materializing()))
        #expect(plan.remotePath == "~/.steerlab/rendered-cluster.env")
        #expect(plan.text == ClusterEnvironmentRenderer.renderEnvFile(site()))
        #expect(plan.sha256 == ClusterEnvironmentRenderer.envFileDigest(site()))

        let argv = try #require(
            ClusterProvisioningOperations.bootstrapArgv(
                site: site(), configuration: materializing(), dryRun: true))
        let words = argv.joined(separator: " ")
        #expect(words.contains("--env-file-from ~/.steerlab/rendered-cluster.env"))
        #expect(words.contains("--env-file-sha256 \(plan.sha256)"))

        // Different plan, different approval — in both directions.
        let materialized = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: materializing()))
        #expect(
            materialized
                != ClusterProvisioningOperations.bootstrapPlanHash(
                    site: site(), configuration: legacyConfiguration()))
        // An environment-only profile edit — one the legacy argv never
        // mentions — now invalidates the plan, because the digest moved.
        var edited = site()
        edited.environment.modules = ["Miniforge3"]
        #expect(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: edited, configuration: materializing()) != materialized)
    }

    /// The push is one short command, it runs AFTER the plan-hash gate and
    /// BEFORE anything is submitted, and it carries the whole file — the
    /// cluster never reconstructs it.
    @Test func theRenderedEnvironmentIsPushedBeforeAnythingIsSubmitted() async throws {
        let shell = RecordingShell([
            ClusterShellResult(exitCode: 0),
            submitResult(jobID: "3141"),
            completedResult(jobID: "3141", exitCode: 0),
        ])
        let operations = pollingOperations(shell: shell)
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: materializing()))
        let applied = try await operations.bootstrapApply(
            site: site(), configuration: materializing(), reviewedPlanHash: hash)
        #expect(applied.outcome.succeeded)

        let calls = await shell.recordedCalls()
        #expect(calls.count == 3)
        let push = calls[0].joined(separator: " ")
        #expect(push.contains("~/.steerlab/rendered-cluster.env"))
        #expect(push.contains("export STEERLAB_SERVER_PROFILE=cluster"))
        #expect(push.contains("mv "))
        // …and only then the submit.
        #expect(calls[1].joined(separator: " ").contains("submit-bootstrap-job.sh"))
        // The transcript names the digest rather than dumping the heredoc.
        let digest = ClusterEnvironmentRenderer.envFileDigest(site())
        #expect(applied.outcome.transcript.contains { $0.contains(digest) })
        #expect(applied.outcome.transcript.first?.contains("export ") != true)
    }

    /// A push that fails submits nothing. Half-materializing a site — new argv,
    /// old env file — is the failure mode the digest check exists to prevent,
    /// and it must never be reachable in the first place.
    @Test func aFailedEnvironmentPushSubmitsNothing() async throws {
        let shell = RecordingShell([
            ClusterShellResult(exitCode: 1, lines: ["permission denied"])
        ])
        let operations = pollingOperations(shell: shell)
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: materializing()))
        let applied = try await operations.bootstrapApply(
            site: site(), configuration: materializing(), reviewedPlanHash: hash)
        #expect(!applied.outcome.succeeded)
        #expect(applied.jobID == nil)
        #expect(applied.outcome.message.contains("nothing was submitted"))
        #expect(await shell.callCount() == 1)
    }

    /// **WP5 Step 7 — the opt-out is never silent.** A plan that lets
    /// `bootstrap.sh` write its own fallback env file is a plan whose site
    /// profile does not reach the cluster, so the transcript a human reviews
    /// has to say that before the hash is approved. The materializing plan
    /// names the digest instead, and neither transcript disturbs the report
    /// line the plan parser reads.
    @Test func aPlanThatWillNotMaterializeSaysSoBeforeItIsApproved() async throws {
        let reportLine = #"{"ok":true,"steps":{"envFile":"planned"},"envFile":"/e","prefix":"/p"}"#
        let legacy = await ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 0, lines: [reportLine])]),
            secrets: RecordingSecretStore()
        ).bootstrapPlan(site: site(), configuration: legacyConfiguration())
        #expect(legacy.outcome.succeeded)
        #expect(legacy.report?.ok == true)
        let warning = try #require(legacy.outcome.transcript.first)
        #expect(warning.contains("WARNING"))
        #expect(warning.contains("materialization is OFF"))
        #expect(warning.contains("--no-materialize-env"))

        let materialized = await ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 0, lines: [reportLine])]),
            secrets: RecordingSecretStore()
        ).bootstrapPlan(site: site(), configuration: materializing())
        let preamble = try #require(materialized.outcome.transcript.first)
        #expect(!preamble.contains("WARNING"))
        #expect(preamble.contains(ClusterEnvironmentRenderer.envFileDigest(site())))
    }

    /// An unreviewed plan still refuses before ANY command — the push must not
    /// have moved the gate.
    @Test func materializationDoesNotPushBeforeThePlanHashGate() async throws {
        let shell = RecordingShell()
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore())
        await #expect(throws: ClusterLifecycleError.self) {
            _ = try await operations.bootstrapApply(
                site: self.site(), configuration: self.materializing(),
                reviewedPlanHash: nil)
        }
        #expect(await shell.callCount() == 0)
    }

    // MARK: The installed environment file (public issue #18)
    //
    // `cluster bootstrap apply` kept an existing environment file and reported
    // "bootstrap ok", while the plan printed "install … verbatim": a profile
    // change never reached the server and nothing said so. These pin the
    // contract that replaced it — a plan that compares, a replacement that is
    // reviewed, and an apply that says what became of the file.

    /// A file of the kind the issue was filed from: kept by hand, with a
    /// variable the profile does not declare, one it declares differently, a
    /// value under a secret-like name, and a line that is not an export.
    private static let handKeptEnvironment = """
        # written at first setup, then kept by hand
        export STEERLAB_SERVER_PROFILE=cluster
        export HF_HOME="/work/lab/models"
        export STEERLAB_MAX_LOADED_MODELS=2
        export EXAMPLE_API_TOKEN="never-show-this-value-91"
        module load CUDA/12.8

        """

    /// The value in that file that must never leave the comparison.
    private static let handKeptSecret = "never-show-this-value-91"

    private static func digest(_ text: String) -> String {
        ClusterSupportPaths.sha256Hex(Data(text.utf8))
    }

    /// Materializing, on the SSH host: the bootstrap is ONE command, so an
    /// apply's queue is the push and the run and nothing else.
    private func onSSHHost(replace: Bool = false) -> ClusterProvisioningConfiguration {
        var configuration = materializing()
        configuration.bootstrapExecutionTarget = .sshHost
        configuration.replaceEnvironmentFile = replace
        return configuration
    }

    /// `bootstrap.sh`'s report line, with the environment-file keys a current
    /// script adds (nil: a script that predates them).
    private func reportLine(
        step: String, outcome: String?, installed: String? = nil, previous: String? = nil,
        ok: Bool = true
    ) -> String {
        var line = #"{"ok":\#(ok),"steps":{"condaDetect":"ok","envFile":"\#(step)"},"#
            + #""envFile":"/home/me/steerlab-cluster.env","prefix":"/p""#
        if let outcome { line += #","envFileOutcome":"\#(outcome)""# }
        if let installed { line += #","envFileInstalledSha256":"\#(installed)""# }
        if let previous { line += #","envFilePrevious":"\#(previous)""# }
        return line + "}"
    }

    private func planned(
        installed: String?, replace: Bool = false, dryRun: [String]? = nil
    ) async -> (ClusterBootstrapPlanOutcome, RecordingShell) {
        let installedDigest = installed.map(Self.digest) ?? "absent"
        let renderDigest = ClusterEnvironmentRenderer.envFileDigest(site())
        let outcome = installed == nil
            ? "installed"
            : installedDigest == renderDigest ? "unchanged" : replace ? "replaced" : "kept"
        let shell = RecordingShell([
            ClusterShellResult(
                exitCode: 0,
                lines: dryRun ?? [
                    "bootstrap.sh plan (dry run — nothing executed):",
                    reportLine(
                        step: outcome == "kept" ? "skipped" : "planned", outcome: outcome,
                        installed: installedDigest),
                ])
        ])
        await shell.installEnvironmentFiles([installed])
        let plan = await ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore()
        ).bootstrapPlan(site: site(), configuration: onSSHHost(replace: replace))
        return (plan, shell)
    }

    /// **A1.** With no file installed, the plan installs the render — as it
    /// always has — and says that this is why.
    @Test func aPlanForASiteWithNoEnvironmentFileInstallsTheRender() async throws {
        let (plan, shell) = await planned(installed: nil)
        #expect(plan.outcome.succeeded)
        let file = try #require(plan.environmentFile)
        #expect(file.state == .absent)
        #expect(file.disposition == .install)
        #expect(file.renderSHA256 == ClusterEnvironmentRenderer.envFileDigest(site()))
        #expect(
            plan.outcome.message
                == "bootstrap plan ready for review — no environment file is installed at "
                + "~/steerlab-cluster.env yet, so the profile's render will be installed")
        // The plan's own hash is the one a keep-plan has always had: nothing
        // about the installed file is in it.
        #expect(plan.expectedInstalledEnvironment == nil)
        #expect(
            plan.planHash
                == ClusterProvisioningOperations.bootstrapPlanHash(
                    site: site(), configuration: onSSHHost()))
        // One read of the installed file, made PRIVATELY, then the dry run.
        #expect(await shell.environmentFileReads().count == 1)
        #expect(await shell.privateReadCount() == 1)
        #expect(await shell.callCount() == 1)
        // …and it is a read of THIS site's environment file, by exactly the
        // read command: the whole remote word is the one composed for the
        // default path, so a read of any other path fails here.
        let read = try #require(await shell.environmentFileReads().first)
        #expect(
            read
                == ClusterProvisioner.sshRemoteArgv(
                    site: site(),
                    remoteWords: [
                        "bash", "-lc",
                        ClusterEnvironmentFileComparison.readCommand(
                            envFile: "~/steerlab-cluster.env"),
                    ]))
        #expect(
            ClusterEnvironmentFileComparison.readCommand(envFile: "~/steerlab-cluster.env")
                .hasPrefix("f=~/steerlab-cluster.env; "))
    }

    /// The source test and the read name the SAME file. A path that begins
    /// `~/` and holds a space is one word the remote shell expands as the
    /// person meant it, in both — so a file that sources is never reported
    /// as one that "is installed and does not source".
    @Test func theSourceTestAndTheReadFindTheSamePath() async throws {
        #expect(
            ClusterEnvironmentFileComparison.remotePathWord("~/site files/lab.env")
                == #""$HOME"/'site files/lab.env'"#)
        #expect(
            ClusterEnvironmentFileComparison.remotePathWord("~/it's/lab.env")
                == #""$HOME"/'it'\''s/lab.env'"#)
        // What was always passed bare still is: the default path, an
        // absolute path, and one that names $HOME itself.
        for path in ["~/steerlab-cluster.env", "/work/lab/site.env", "$HOME/site.env"] {
            #expect(ClusterEnvironmentFileComparison.remotePathWord(path) == path)
        }
        let shell = RecordingShell([ClusterShellResult(exitCode: 0, lines: ["/p"])])
        let observed = await operations(shell).observeBootstrap(
            site: site(), configuration: onSSHHost(), envFile: "~/site files/lab.env")
        #expect(observed == .valid(envFile: "~/site files/lab.env", prefix: "/p"))
        let sourced = try #require(await shell.recordedCalls().first?.last)
        #expect(sourced.contains("$HOME"))
        #expect(sourced.contains("site files/lab.env"))
        #expect(!sourced.contains("~/site files"), "a quoted tilde is not the home folder")
    }

    /// The read is made of the path the plan is FOR. With `--env-file`, that
    /// is the path it names — in the plan, and again in the apply's check —
    /// and never the default.
    @Test func theInstalledFileIsReadAtThePathThePlanIsFor() async throws {
        var configuration = onSSHHost(replace: true)
        configuration.bootstrapEnvFile = "~/site files/lab.env"
        let expected = ClusterProvisioner.sshRemoteArgv(
            site: site(),
            remoteWords: [
                "bash", "-lc",
                ClusterEnvironmentFileComparison.readCommand(envFile: "~/site files/lab.env"),
            ])
        let digest = Self.digest(Self.handKeptEnvironment)
        let shell = RecordingShell([
            ClusterShellResult(
                exitCode: 0,
                lines: [
                    reportLine(step: "planned", outcome: "replaced", installed: digest)
                ])
        ])
        await shell.installEnvironmentFiles([Self.handKeptEnvironment])
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore())
        let plan = await operations.bootstrapPlan(site: site(), configuration: configuration)
        #expect(plan.environmentFile?.path == "~/site files/lab.env")
        #expect(await shell.environmentFileReads() == [expected])
        #expect(expected.last?.contains("site files/lab.env") == true)
        #expect(expected.last?.contains("steerlab-cluster.env") == false)

        _ = try? await operations.bootstrapApply(
            site: site(), configuration: configuration, reviewedPlanHash: plan.planHash,
            expectedInstalledEnvironment: plan.expectedInstalledEnvironment)
        #expect(await shell.environmentFileReads().first == expected)
        #expect(await shell.environmentFileReads().allSatisfy { $0 == expected })
        #expect(await shell.environmentFileReads().count >= 2)
    }

    /// **A1.** A file that IS the render: nothing to install, and the plan
    /// says `identical` rather than `install`.
    @Test func aPlanForAnIdenticalEnvironmentFileSaysNothingWillBeInstalled() async throws {
        let render = ClusterEnvironmentRenderer.renderEnvFile(site())
        let (plan, _) = await planned(installed: render)
        #expect(plan.outcome.succeeded)
        let file = try #require(plan.environmentFile)
        #expect(file.state == .identical)
        #expect(file.disposition == .unchanged)
        #expect(file.installedSHA256 == file.renderSHA256)
        #expect(
            plan.outcome.message
                == "bootstrap plan ready for review — the environment file "
                + "~/steerlab-cluster.env is identical to the profile's render, so nothing "
                + "will be installed")
        #expect(!plan.outcome.transcript.contains { $0.contains("will be KEPT") })
    }

    /// **A1, A2.** The defect itself. A file that differs is KEPT, and the
    /// plan says so and shows the difference — it never says `install` — while
    /// its hash stays the keep-plan's.
    @Test func aPlanForADifferingEnvironmentFileSaysItWillBeKeptAndShowsTheDifference()
        async throws
    {
        let (plan, shell) = await planned(installed: Self.handKeptEnvironment)
        #expect(plan.outcome.succeeded)
        let file = try #require(plan.environmentFile)
        #expect(file.state == .differs)
        #expect(file.disposition == .keep)
        #expect(file.installedSHA256 == Self.digest(Self.handKeptEnvironment))
        #expect(file.onlyOnSite.map(\.name) == ["STEERLAB_MAX_LOADED_MODELS", "EXAMPLE_API_TOKEN"])
        // The token's name is a secret's: the profile does not carry it, and
        // nothing says to declare it.
        #expect(file.onlyOnSite.map(\.profileField) == ["environment.extraExports", nil])
        #expect(file.changed.map(\.name) == ["HF_HOME"])
        #expect(file.changed.first?.profileField == "constraints.storageRoots.hfCache")
        #expect(file.changed.first?.siteValue == #""/work/lab/models""#)
        #expect(file.changed.first?.profileValue == #""/work/lab/hf""#)
        #expect(file.uncomparedLineCount == 1)

        #expect(plan.outcome.message.contains("will be KEPT"))
        #expect(plan.outcome.message.contains("--replace-env-file"))
        #expect(!plan.outcome.message.contains("will be installed"))
        let transcript = plan.outcome.transcript
        #expect(transcript.contains { $0.hasPrefix("bootstrap: the environment file") })
        #expect(transcript.contains {
            $0 == "bootstrap:    STEERLAB_MAX_LOADED_MODELS=2 — declare it in "
                + "environment.extraExports"
        })
        #expect(transcript.contains {
            $0.contains("HF_HOME: site \"/work/lab/models\", profile \"/work/lab/hf\"")
        })
        #expect(transcript.contains { $0.contains("EXAMPLE_API_TOKEN=<masked>") })
        #expect(transcript.contains { $0.contains("1 line(s) of the installed file") })

        // Kept, so nothing about replacing is composed or hashed.
        let dryRun = try #require(await shell.recordedCalls().first?.last)
        #expect(!dryRun.contains("--replace-env-file"))
        #expect(!dryRun.contains("--expect-installed-env-sha256"))
        #expect(plan.expectedInstalledEnvironment == nil)
        #expect(
            plan.planHash
                == ClusterProvisioningOperations.bootstrapPlanHash(
                    site: site(), configuration: onSSHHost()))
    }

    /// **A2.** The installed file's text is held only long enough to compare.
    /// A value under a secret-like name is in nothing the plan returns, and no
    /// line of the file is — not the comment, not the `module load`.
    @Test func noLineOfTheInstalledFileAndNoMaskedValueLeavesAPlan() async throws {
        for replace in [false, true] {
            let (plan, _) = await planned(installed: Self.handKeptEnvironment, replace: replace)
            #expect(plan.outcome.succeeded)
            let encoder = JSONEncoder()
            var everything = plan.outcome.message
                + plan.outcome.transcript.joined(separator: "\n")
            everything += String(
                decoding: try encoder.encode(try #require(plan.environmentFile)), as: UTF8.self)
            #expect(!everything.contains(Self.handKeptSecret))
            #expect(!everything.contains("written at first setup"))
            #expect(!everything.contains("module load"))
            // The NAME is shown, and so are the other values.
            #expect(everything.contains("EXAMPLE_API_TOKEN"))
            #expect(everything.contains("/work/lab/models"))
        }
    }

    /// **A3.** `--replace-env-file` plans a replacement: both flags are in the
    /// composed command with the installed file's digest, the hash covers them
    /// (so it is not the keep-plan's, and it moves when the installed file
    /// does), and the plan says where the old file will be kept.
    @Test func aReplacementPlanCarriesTheInstalledDigestInsideItsHash() async throws {
        let installedDigest = Self.digest(Self.handKeptEnvironment)
        let (plan, shell) = await planned(installed: Self.handKeptEnvironment, replace: true)
        #expect(plan.outcome.succeeded)
        let file = try #require(plan.environmentFile)
        #expect(file.state == .differs)
        #expect(file.disposition == .replace)
        #expect(
            file.previousFile
                == "/home/me/steerlab-cluster.env.previous-\(installedDigest.prefix(8))")
        #expect(plan.outcome.message.contains("will be REPLACED"))
        #expect(plan.outcome.message.contains("the old file will be kept as"))
        #expect(!plan.outcome.message.contains("KEPT,"))

        let dryRun = try #require(await shell.recordedCalls().first?.last)
        #expect(
            dryRun.contains(
                "--replace-env-file --expect-installed-env-sha256 \(installedDigest)"))
        #expect(plan.expectedInstalledEnvironment == installedDigest)

        let hash = try #require(plan.planHash)
        #expect(
            hash
                == ClusterProvisioningOperations.bootstrapPlanHash(
                    site: site(), configuration: onSSHHost(replace: true),
                    expectedInstalledEnvironment: installedDigest))
        // Not the keep-plan's hash …
        #expect(
            hash
                != ClusterProvisioningOperations.bootstrapPlanHash(
                    site: site(), configuration: onSSHHost()))
        // … and a different installed file is a different plan.
        let (other, _) = await planned(
            installed: Self.handKeptEnvironment + "export LATER=1\n", replace: true)
        #expect(other.planHash != nil)
        #expect(other.planHash != hash)
        // A keep-plan's hash does not depend on the installed file at all.
        #expect(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: onSSHHost(),
                expectedInstalledEnvironment: installedDigest)
                == ClusterProvisioningOperations.bootstrapPlanHash(
                    site: site(), configuration: onSSHHost()))

        // With no file installed there is nothing to replace: the plan says
        // `absent`, and the hash covers that too.
        let (absent, absentShell) = await planned(installed: nil, replace: true)
        #expect(absent.environmentFile?.disposition == .install)
        #expect(absent.expectedInstalledEnvironment == "absent")
        let absentDryRun = try #require(await absentShell.recordedCalls().first?.last)
        #expect(
            absentDryRun.contains("--replace-env-file --expect-installed-env-sha256 absent"))
    }

    /// **A3.** A replacement that cannot be planned is refused before the dry
    /// run: with no render to replace the file with, and with a file that
    /// could not be read. No plan hash comes back, so nothing can be applied.
    @Test func aReplacementThatCannotBePlannedIsRefusedWithNoPlanHash() async throws {
        let shell = RecordingShell()
        var withoutRender = onSSHHost(replace: true)
        withoutRender.materializeEnvironmentFile = false
        let noRender = await ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore()
        ).bootstrapPlan(site: site(), configuration: withoutRender)
        #expect(!noRender.outcome.succeeded)
        #expect(noRender.planHash == nil)
        #expect(noRender.outcome.failureCode == "environmentFileReplaceNeedsRender")
        #expect(noRender.outcome.exitCode == 64)
        #expect(noRender.outcome.repairAction == "plan again without --no-materialize-env")
        #expect(await shell.callCount() == 0)
        #expect(await shell.environmentFileReads().isEmpty)

        let unreadable = RecordingShell()
        await unreadable.failEnvironmentFileRead(exit: 255)
        let noRead = await ClusterProvisioningOperations(
            shell: unreadable, secrets: RecordingSecretStore()
        ).bootstrapPlan(site: site(), configuration: onSSHHost(replace: true))
        #expect(!noRead.outcome.succeeded)
        #expect(noRead.planHash == nil)
        #expect(noRead.outcome.failureCode == "environmentFileUnreadable")
        #expect(noRead.outcome.message.contains("the SSH connection failed"))
        #expect(noRead.environmentFile?.state == .unknown)
        #expect(await unreadable.callCount() == 0)   // the dry run never ran

        // The same unreadable file under a plan that KEEPS it is not refused:
        // the plan says the comparison could not be made, and that an
        // existing file is kept.
        let kept = RecordingShell([
            ClusterShellResult(
                exitCode: 0, lines: [reportLine(step: "planned", outcome: nil)])
        ])
        await kept.failEnvironmentFileRead(exit: 255)
        let keepPlan = await ClusterProvisioningOperations(
            shell: kept, secrets: RecordingSecretStore()
        ).bootstrapPlan(site: site(), configuration: onSSHHost())
        #expect(keepPlan.outcome.succeeded)
        #expect(keepPlan.environmentFile?.state == .unknown)
        #expect(keepPlan.outcome.message.contains("could not be compared"))
        #expect(keepPlan.outcome.message.contains("it will be kept"))
    }

    /// The script and the comparison must be talking about the same file. If
    /// the script found another digest, the difference shown is not the plan.
    @Test func aPlanIsRefusedWhenTheScriptSawADifferentFile() async throws {
        let (plan, _) = await planned(
            installed: Self.handKeptEnvironment, replace: true,
            dryRun: [
                reportLine(
                    step: "failed", outcome: "changed",
                    installed: String(repeating: "c", count: 64), ok: false)
            ])
        #expect(!plan.outcome.succeeded)
        #expect(plan.planHash == nil)
        #expect(plan.outcome.failureCode == "environmentFileChanged")
        #expect(plan.outcome.message.contains("is not the file that was compared"))
        #expect(plan.outcome.repairAction?.hasPrefix("plan again") == true)
    }

    /// A site whose deployed script predates the environment-file report still
    /// gets a true plan: the comparison is the client's, and the script's
    /// stale `[envFile] install` line is called out above it. Asked to plan a
    /// replacement, such a script does not know the flag, and the refusal
    /// names the repair.
    @Test func aPlanIsTrueEvenWhenTheDeployedScriptPredatesTheReport() async throws {
        let (plan, _) = await planned(
            installed: Self.handKeptEnvironment,
            dryRun: [
                "  [envFile]         install /home/me/steerlab-cluster.env from …",
                #"{"ok":true,"steps":{"envFile":"planned"},"envFile":"/e","prefix":"/p"}"#,
            ])
        #expect(plan.outcome.succeeded)
        #expect(plan.environmentFile?.disposition == .keep)
        #expect(plan.outcome.message.contains("will be KEPT"))
        let note = try #require(plan.outcome.transcript.first { $0.contains("NOTE") })
        #expect(note.contains("predates the environment-file report"))
        #expect(note.contains("cluster push"))
        // The note is ABOVE the script's line, so it is read first.
        let noteIndex = try #require(plan.outcome.transcript.firstIndex(of: note))
        let staleIndex = try #require(
            plan.outcome.transcript.firstIndex { $0.contains("[envFile]         install") })
        #expect(noteIndex < staleIndex)

        let (outdated, _) = await planned(
            installed: Self.handKeptEnvironment, replace: true,
            dryRun: ["bootstrap.sh: unknown flag: --replace-env-file", "usage: bootstrap.sh"])
        // (`planned` scripts the dry run as exit 0; the missing report is what
        // fails it, as a real exit 64 would.)
        #expect(!outdated.outcome.succeeded)
        #expect(outdated.planHash == nil)
        #expect(outdated.outcome.failureCode == "bootstrapScriptOutdated")
        #expect(outdated.outcome.repairAction?.contains("cluster push") == true)
    }

    /// **A4.** An apply never says just "bootstrap ok". Each of the four
    /// outcomes the script reports becomes a sentence about the file, and a
    /// file that was kept and differs is read once more so the result can name
    /// what differs — while staying a success.
    @Test func anApplySaysWhatBecameOfTheEnvironmentFile() async throws {
        func applied(
            _ line: String, installed: String?, replace: Bool = false
        ) async throws -> (ClusterBootstrapApplyOutcome, RecordingShell) {
            let shell = RecordingShell([
                ClusterShellResult(exitCode: 0),                       // the push
                ClusterShellResult(exitCode: 0, lines: ["…", line]),   // the run
            ])
            await shell.installEnvironmentFiles([installed])
            let configuration = onSSHHost(replace: replace)
            let expected = replace ? (installed.map(Self.digest) ?? "absent") : nil
            let hash = try #require(
                ClusterProvisioningOperations.bootstrapPlanHash(
                    site: site(), configuration: configuration,
                    expectedInstalledEnvironment: expected))
            let outcome = try await ClusterProvisioningOperations(
                shell: shell, secrets: RecordingSecretStore()
            ).bootstrapApply(
                site: site(), configuration: configuration, reviewedPlanHash: hash,
                expectedInstalledEnvironment: expected)
            return (outcome, shell)
        }
        let render = ClusterEnvironmentRenderer.renderEnvFile(site())

        let (installed, installedShell) = try await applied(
            reportLine(step: "ok", outcome: "installed", installed: "absent"), installed: nil)
        #expect(installed.outcome.succeeded)
        #expect(installed.environmentFile?.disposition == .installed)
        #expect(
            installed.outcome.message
                == "bootstrap ok — env /p; the environment file ~/steerlab-cluster.env was "
                + "installed from the profile's render")
        // A keep-plan reads nothing before it applies, and an install needs no
        // reading afterwards either.
        #expect(await installedShell.environmentFileReads().isEmpty)

        let (unchanged, _) = try await applied(
            reportLine(step: "ok", outcome: "unchanged"), installed: render)
        #expect(unchanged.outcome.succeeded)
        #expect(unchanged.environmentFile?.disposition == .unchanged)
        #expect(unchanged.outcome.message.hasSuffix("and was left as it is"))

        let (kept, keptShell) = try await applied(
            reportLine(step: "skipped", outcome: "kept"), installed: Self.handKeptEnvironment)
        #expect(kept.outcome.succeeded, "a kept file is not a failure")
        let keptFile = try #require(kept.environmentFile)
        #expect(keptFile.state == .differs)
        #expect(keptFile.disposition == .kept)
        #expect(kept.outcome.message.hasPrefix("bootstrap ok — env /p; the environment file"))
        #expect(kept.outcome.message.contains("was KEPT"))
        #expect(kept.outcome.message.contains("so the profile's values are not in it"))
        #expect(kept.outcome.message.contains("STEERLAB_MAX_LOADED_MODELS"))
        #expect(kept.outcome.message.contains("HF_HOME"))
        #expect(!kept.outcome.message.contains(Self.handKeptSecret))
        #expect(!kept.outcome.transcript.joined().contains(Self.handKeptSecret))
        // The same difference text the plan shows, where the output is shown.
        #expect(kept.outcome.transcript.contains {
            $0.contains("HF_HOME: site \"/work/lab/models\", profile \"/work/lab/hf\"")
        })
        #expect(await keptShell.environmentFileReads().count == 1)   // read to name them
        #expect(await keptShell.privateReadCount() == 1)
        let advisory = try #require(
            keptFile.advisory(code: .environmentFileKept, siteID: "test-cluster"))
        #expect(advisory.hasPrefix("environmentFileKept: "))
        #expect(advisory.contains("STEERLAB_MAX_LOADED_MODELS"))
        #expect(advisory.contains("declare the site's variables in the profile"))
        #expect(
            advisory.contains(
                "steerlab-cli cluster bootstrap plan --site test-cluster --replace-env-file"))

        let previous = "/home/me/steerlab-cluster.env.previous-1a2b3c4d"
        let (replaced, replacedShell) = try await applied(
            reportLine(step: "ok", outcome: "replaced", previous: previous),
            installed: Self.handKeptEnvironment, replace: true)
        #expect(replaced.outcome.succeeded)
        #expect(replaced.environmentFile?.disposition == .replaced)
        #expect(replaced.environmentFile?.previousFile == previous)
        #expect(
            replaced.outcome.message.contains(
                "was replaced with the profile's render; the old file is kept as \(previous)"))
        // "Replaced" is about the FILE. A controller that is already running
        // has not read it, and the message says so rather than implying it has.
        #expect(
            replaced.outcome.message.hasSuffix(
                "a controller that is already running keeps the environment it started "
                    + "with, and the new file takes effect when one next starts"))
        // Both flags reached the real command, with the reviewed digest.
        let run = try #require(await replacedShell.recordedCalls().last?.last)
        #expect(
            run.contains(
                "--replace-env-file --expect-installed-env-sha256 "
                    + Self.digest(Self.handKeptEnvironment)))
        #expect(!run.contains("--dry-run"))

        // A script that predates the report says only "skipped": the client
        // reads the file itself and reaches the same answer.
        let (older, _) = try await applied(
            #"{"ok":true,"steps":{"envFile":"skipped"},"envFile":"/e","prefix":"/p"}"#,
            installed: Self.handKeptEnvironment)
        #expect(older.outcome.succeeded)
        #expect(older.environmentFile?.disposition == .kept)
        #expect(older.outcome.message.contains("was KEPT"))
        let (olderSame, _) = try await applied(
            #"{"ok":true,"steps":{"envFile":"skipped"},"envFile":"/e","prefix":"/p"}"#,
            installed: render)
        #expect(olderSame.environmentFile?.disposition == .unchanged)
        #expect(!olderSame.outcome.message.contains("KEPT"))
    }

    /// A job whose own report could not be read back (a log that is gone) has
    /// still succeeded. What it did to the file is not known, but what the
    /// file IS can be read — so even then the result is not just "bootstrap
    /// ok", and a file that differs after a successful run is named as kept.
    @Test func anApplyWhoseReportIsGoneStillSaysWhatTheEnvironmentFileIs() async throws {
        func applied(_ installed: String?) async throws -> ClusterBootstrapApplyOutcome {
            let shell = RecordingShell([
                ClusterShellResult(exitCode: 0),   // the push
                submitResult(jobID: "31"),
                ClusterShellResult(
                    exitCode: 0,
                    lines: ["STEERLAB_BOOTSTRAP_STATUS=completed-ok job=31 exit=0"]),
            ])
            await shell.installEnvironmentFiles([installed])
            let hash = try #require(
                ClusterProvisioningOperations.bootstrapPlanHash(
                    site: site(), configuration: materializing()))
            return try await pollingOperations(shell: shell).bootstrapApply(
                site: site(), configuration: materializing(), reviewedPlanHash: hash)
        }
        let kept = try await applied(Self.handKeptEnvironment)
        #expect(kept.outcome.succeeded)
        #expect(kept.report == nil)
        #expect(kept.outcome.message.contains("the job's own report could not be read back"))
        #expect(kept.outcome.message.contains("was KEPT"))
        #expect(kept.outcome.message.contains("STEERLAB_MAX_LOADED_MODELS"))
        #expect(kept.environmentFile?.disposition == .kept)
        #expect(!kept.outcome.message.contains(Self.handKeptSecret))

        let same = try await applied(ClusterEnvironmentRenderer.renderEnvFile(site()))
        #expect(same.outcome.succeeded)
        #expect(
            same.outcome.message.hasSuffix(
                "; the environment file ~/steerlab-cluster.env is identical to the "
                    + "profile's render"))
        #expect(same.environmentFile?.state == .identical)
        #expect(same.environmentFile?.disposition == nil)
    }

    /// **A3 — the first of the two checks.** The client reads the file again
    /// before it applies. If it is no longer the file the plan saw, the apply
    /// is refused by name and NOTHING has run: no push, no submit.
    @Test func aReplacementIsRefusedWhenTheInstalledFileIsNotTheOneThePlanSaw()
        async throws
    {
        let planned = Self.digest(Self.handKeptEnvironment)
        let configuration = onSSHHost(replace: true)
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: configuration,
                expectedInstalledEnvironment: planned))

        let edited = Self.handKeptEnvironment + "export EDITED_SINCE=1\n"
        let shell = RecordingShell()
        await shell.installEnvironmentFiles([edited])
        do {
            _ = try await ClusterProvisioningOperations(
                shell: shell, secrets: RecordingSecretStore()
            ).bootstrapApply(
                site: site(), configuration: configuration, reviewedPlanHash: hash,
                expectedInstalledEnvironment: planned)
            Issue.record("a file the plan did not see must not be replaced")
        } catch let error as ClusterLifecycleError {
            #expect(error.code == "environmentFileChanged")
            #expect(
                error
                    == .environmentFileChanged(
                        path: "~/steerlab-cluster.env", planned: planned,
                        found: Self.digest(edited)))
            let reason = try #require(error.errorDescription)
            #expect(reason.contains("is not the file the reviewed plan saw"))
            #expect(reason.contains("sha256 \(planned.prefix(12))"))
            #expect(reason.contains("nothing was changed"))
            #expect(ClusterCLIRunner.repairAction(for: error).hasPrefix("plan again"))
        }
        #expect(await shell.callCount() == 0, "nothing was pushed and nothing ran")
        #expect(await shell.environmentFileReads().count == 1)

        // A file that could not be read again is not known to be the reviewed
        // one either.
        let unreadable = RecordingShell()
        await unreadable.failEnvironmentFileRead(exit: 255)
        await #expect(throws: ClusterLifecycleError.self) {
            _ = try await ClusterProvisioningOperations(
                shell: unreadable, secrets: RecordingSecretStore()
            ).bootstrapApply(
                site: self.site(), configuration: configuration, reviewedPlanHash: hash,
                expectedInstalledEnvironment: planned)
        }
        #expect(await unreadable.callCount() == 0)

        // Nothing that would be OVERWRITTEN unseen: a file that has gone, or
        // has become the render, replaces nothing, so the apply proceeds.
        for now in [nil, ClusterEnvironmentRenderer.renderEnvFile(site())] {
            let proceeding = RecordingShell([
                ClusterShellResult(exitCode: 0),
                ClusterShellResult(
                    exitCode: 0,
                    lines: [
                        reportLine(
                            step: "ok", outcome: now == nil ? "installed" : "unchanged")
                    ]),
            ])
            await proceeding.installEnvironmentFiles([now])
            let outcome = try await ClusterProvisioningOperations(
                shell: proceeding, secrets: RecordingSecretStore()
            ).bootstrapApply(
                site: site(), configuration: configuration, reviewedPlanHash: hash,
                expectedInstalledEnvironment: planned)
            #expect(outcome.outcome.succeeded)
            #expect(await proceeding.callCount() == 2)
        }
    }

    /// **A3.** "There is no option that replaces without the reviewed
    /// difference": a replacement configuration does not pass the gate with a
    /// keep-plan's hash, nor with no digest, nor with another file's digest.
    @Test func noHashButTheReplacementPlansOwnAppliesAReplacement() async throws {
        let shell = RecordingShell()
        await shell.installEnvironmentFiles([Self.handKeptEnvironment])
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore())
        let planned = Self.digest(Self.handKeptEnvironment)
        let keepHash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: onSSHHost()))
        let replaceHash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: onSSHHost(replace: true),
                expectedInstalledEnvironment: planned))

        func refusal(
            hash: String, replace: Bool, expected: String?
        ) async -> String {
            do {
                _ = try await operations.bootstrapApply(
                    site: site(), configuration: onSSHHost(replace: replace),
                    reviewedPlanHash: hash, expectedInstalledEnvironment: expected)
                return "(applied)"
            } catch let error as ClusterLifecycleError {
                return error.code
            } catch {
                return "(other)"
            }
        }
        // A keep-plan's hash cannot be spent on a replacement …
        #expect(
            await refusal(hash: keepHash, replace: true, expected: planned)
                == "bootstrapPlanMismatch")
        // … a replacement's hash cannot be spent with no digest, or another's …
        #expect(
            await refusal(hash: replaceHash, replace: true, expected: nil)
                == "bootstrapPlanMismatch")
        #expect(
            await refusal(
                hash: replaceHash, replace: true, expected: String(repeating: "0", count: 64))
                == "bootstrapPlanMismatch")
        // … and a replacement's hash does not unlock a plain apply either.
        #expect(
            await refusal(hash: replaceHash, replace: false, expected: nil)
                == "bootstrapPlanMismatch")
        // A digest-less replacement has a hash of its own that no plan is ever
        // issued for; presenting it is still refused, before anything runs.
        let digestless = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: onSSHHost(replace: true)))
        #expect(
            await refusal(hash: digestless, replace: true, expected: nil)
                == "bootstrapPlanMissing")
        #expect(await shell.callCount() == 0)
    }

    /// **A3 — the second check, reported.** The script hashes the file again
    /// immediately before replacing. When it refuses, the apply fails by the
    /// same name, with the same repair, whatever else the run reported.
    @Test func aReplacementTheScriptRefusesFailsByName() async throws {
        let planned = Self.digest(Self.handKeptEnvironment)
        let configuration = onSSHHost(replace: true)
        let shell = RecordingShell([
            ClusterShellResult(exitCode: 0),
            ClusterShellResult(
                exitCode: 1,
                lines: [
                    "bootstrap.sh: STEP FAILED [envFile]: environmentFileChanged — …",
                    reportLine(
                        step: "failed", outcome: "changed",
                        installed: String(repeating: "d", count: 64), ok: false),
                ]),
        ])
        await shell.installEnvironmentFiles([Self.handKeptEnvironment])
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: configuration,
                expectedInstalledEnvironment: planned))
        let applied = try await ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore()
        ).bootstrapApply(
            site: site(), configuration: configuration, reviewedPlanHash: hash,
            expectedInstalledEnvironment: planned)
        #expect(!applied.outcome.succeeded)
        #expect(applied.outcome.failureCode == "environmentFileChanged")
        #expect(
            applied.outcome.repairAction == ClusterLifecycleError.environmentFileChangedRepair)
        #expect(applied.outcome.message.contains("is not the file the reviewed plan saw"))
        #expect(applied.outcome.message.contains("sha256 dddddddddddd"))
    }

    // MARK: The fix round (review findings 2, 5, 6, 7, 9, 11, 15)

    private func operations(_ shell: RecordingShell) -> ClusterProvisioningOperations {
        ClusterProvisioningOperations(shell: shell, secrets: RecordingSecretStore())
    }

    /// **AF7.** A symbolic link is never replaced: the file is kept by
    /// something else. A plan that would put a file of its own in the link's
    /// place is refused by name BEFORE the dry run, saying where the link
    /// points; a plan that keeps the file says that it is a link.
    @Test func aPlanNeverReplacesASymbolicLinkAndAKeepPlanSaysItIsOne() async throws {
        let replace = RecordingShell()
        await replace.installEnvironmentFileLink(
            to: "/shared/lab/site.env", text: Self.handKeptEnvironment)
        let refused = await operations(replace).bootstrapPlan(
            site: site(), configuration: onSSHHost(replace: true))
        #expect(refused.planHash == nil)
        #expect(refused.outcome.failureCode == "environmentFileIsLink")
        #expect(refused.outcome.exitCode == 64)
        #expect(
            refused.outcome.message
                == "the environment file ~/steerlab-cluster.env is a symbolic link to "
                + "/shared/lab/site.env, so the file is kept by something else and is "
                + "never replaced from here; nothing was planned")
        #expect(refused.outcome.repairAction?.contains("remove the link yourself") == true)
        #expect(refused.environmentFile?.linkTarget == "/shared/lab/site.env")
        #expect(await replace.callCount() == 0, "refused before the dry run")

        // A link whose target is gone: installing would replace the link.
        let dangling = RecordingShell()
        await dangling.installEnvironmentFileLink(to: "/gone/site.env", text: nil)
        let gone = await operations(dangling).bootstrapPlan(
            site: site(), configuration: onSSHHost())
        #expect(gone.planHash == nil)
        #expect(gone.outcome.failureCode == "environmentFileIsLink")
        #expect(await dangling.callCount() == 0)

        // Kept: the plan is issued, and says it is a link — and does not
        // offer a replacement that would be refused.
        let digest = Self.digest(Self.handKeptEnvironment)
        let keep = RecordingShell([
            ClusterShellResult(
                exitCode: 0,
                lines: [
                    #"{"ok":true,"steps":{"envFile":"skipped"},"envFile":"/home/me/x.env","#
                        + #""prefix":"/p","envFileOutcome":"kept","#
                        + #""envFileInstalledSha256":"\#(digest)","#
                        + #""envFileLinkTarget":"/shared/lab/site.env"}"#
                ])
        ])
        await keep.installEnvironmentFileLink(
            to: "/shared/lab/site.env", text: Self.handKeptEnvironment)
        let kept = await operations(keep).bootstrapPlan(
            site: site(), configuration: onSSHHost())
        #expect(kept.planHash != nil)
        #expect(kept.environmentFile?.disposition == .keep)
        #expect(
            kept.outcome.message.contains(
                "~/steerlab-cluster.env (a symbolic link to /shared/lab/site.env) differs"))
        #expect(kept.outcome.message.contains("a symbolic link is never replaced"))
        #expect(!kept.outcome.message.contains("--replace-env-file"))
        let advisory = try #require(
            kept.environmentFile?.advisory(code: .environmentFileDrift, siteID: "s"))
        #expect(advisory.contains("is never replaced from here"))
        #expect(advisory.contains("remove the link yourself"))
        #expect(!advisory.contains("--replace-env-file"))
    }

    /// **AF7, AF8.** What the SCRIPT refuses at the env-file step is named,
    /// each with its own code, sentence, and repair — in a plan's dry run and
    /// in an apply — and `unverifiable` is not "is not the file the plan saw".
    @Test func eachRefusalOfTheEnvironmentFileStepHasItsOwnName() async throws {
        let planned = Self.digest(Self.handKeptEnvironment)
        let cases: [(outcome: String, code: String, says: String, repair: String)] = [
            ("isLink", "environmentFileIsLink", "is a symbolic link to /shared/x.env",
             "remove the link yourself"),
            ("isDirectory", "environmentFileIsDirectory", "is a directory, not a file",
             "move the directory aside"),
            ("unreadable", "environmentFileUnreadable", "cannot read it",
             "make the file readable"),
            ("unverifiable", "environmentFileUnverifiable", "no sha256 tool",
             "make sha256sum, shasum, or openssl available"),
            ("changed", "environmentFileChanged", "is not the file the reviewed plan saw",
             "plan again"),
        ]
        for refusal in cases {
            let line =
                #"{"ok":false,"steps":{"condaDetect":"ok","envFile":"failed"},"#
                + #""envFile":"/home/me/steerlab-cluster.env","prefix":"/p","#
                + #""envFileOutcome":"\#(refusal.outcome)","#
                + #""envFileInstalledSha256":"\#(refusal.outcome == "changed" ? String(repeating: "d", count: 64) : "unreadable")","#
                + #""envFileLinkTarget":"/shared/x.env"}"#
            // The apply: the push, then the run that refuses at the step.
            let configuration = onSSHHost(replace: true)
            let shell = RecordingShell([
                ClusterShellResult(exitCode: 0), ClusterShellResult(exitCode: 1, lines: [line]),
            ])
            await shell.installEnvironmentFiles([Self.handKeptEnvironment])
            let hash = try #require(
                ClusterProvisioningOperations.bootstrapPlanHash(
                    site: site(), configuration: configuration,
                    expectedInstalledEnvironment: planned))
            let applied = try await operations(shell).bootstrapApply(
                site: site(), configuration: configuration, reviewedPlanHash: hash,
                expectedInstalledEnvironment: planned)
            #expect(!applied.outcome.succeeded, "\(refusal.outcome)")
            #expect(applied.outcome.failureCode == refusal.code, "\(refusal.outcome)")
            #expect(applied.outcome.message.contains(refusal.says), "\(refusal.outcome)")
            #expect(
                applied.outcome.repairAction?.contains(refusal.repair) == true,
                "\(refusal.outcome)")
            // At the apply, conda and pip have run: the FILE is as it was.
            #expect(applied.outcome.message.hasSuffix("the file is as it was"))
            #expect(!applied.outcome.message.contains("nothing was changed"))
            if refusal.outcome != "changed" {
                #expect(!applied.outcome.message.contains("the reviewed plan saw (it is now"))
            }

            // The plan: the same name, from the dry run, and no plan hash.
            guard refusal.outcome != "changed" else { continue }
            let dry = RecordingShell([ClusterShellResult(exitCode: 1, lines: [line])])
            await dry.installEnvironmentFiles([Self.handKeptEnvironment])
            let plan = await operations(dry).bootstrapPlan(
                site: site(), configuration: onSSHHost())
            #expect(plan.planHash == nil, "\(refusal.outcome)")
            #expect(plan.outcome.failureCode == refusal.code, "\(refusal.outcome)")
            #expect(plan.outcome.message.hasSuffix("nothing was planned"))
        }
    }

    /// **AF8.** Why the file could not be read decides the repair: it is not
    /// always "check the SSH session".
    @Test func theRepairForAFileThatCannotBeReadFollowsFromTheCause() async throws {
        let present = environmentFileReadAnswer(Self.handKeptEnvironment)
        let cases: [(lines: [String], exit: Int32, code: String, repair: String)] = [
            ([], 255, "environmentFileUnreadable", "check the SSH session"),
            (["STEERLAB_ENV_FILE_STATE=unreadable"], 0, "environmentFileUnreadable",
             "make the file readable by this account"),
            (["STEERLAB_ENV_FILE_STATE=directory"], 0, "environmentFileIsDirectory",
             "move the directory aside"),
            (present.map {
                $0.hasPrefix("STEERLAB_ENV_FILE_SHA256=") ? "STEERLAB_ENV_FILE_SHA256=" : $0
             }, 0, "environmentFileUnverifiable", "make sha256sum, shasum, or openssl available"),
            (Array(present.dropLast()), 0, "environmentFileUnreadable",
             "login profile prints nothing"),
        ]
        for refusal in cases {
            let shell = RecordingShell()
            if refusal.lines.isEmpty {
                await shell.failEnvironmentFileRead(exit: refusal.exit)
            } else {
                await shell.answerEnvironmentFileRead(lines: refusal.lines)
            }
            let plan = await operations(shell).bootstrapPlan(
                site: site(), configuration: onSSHHost(replace: true))
            #expect(plan.planHash == nil)
            #expect(plan.outcome.failureCode == refusal.code, "\(refusal.code)")
            #expect(
                plan.outcome.repairAction?.contains(refusal.repair) == true,
                "\(refusal.code): \(plan.outcome.repairAction ?? "")")
            #expect(await shell.callCount() == 0)
        }
    }

    /// **AF9.** The plan and the script agree, or there is no plan. A
    /// replacement plan is issued only when the dry run's own report says
    /// `replaced`; a script that accepts the flag and reports nothing, or
    /// reports something else, gets no plan hash.
    @Test func aPlanIsIssuedOnlyWhenTheScriptsOwnDryRunAgreesWithIt() async throws {
        let digest = Self.digest(Self.handKeptEnvironment)
        // A wrapper that accepts `--replace-env-file` and ignores it: its dry
        // run says the file will be kept.
        let (disagrees, _) = await planned(
            installed: Self.handKeptEnvironment, replace: true,
            dryRun: [reportLine(step: "skipped", outcome: "kept", installed: digest)])
        #expect(disagrees.planHash == nil)
        #expect(disagrees.outcome.failureCode == "bootstrapPlanDisagrees")
        #expect(disagrees.outcome.exitCode == 64)
        #expect(
            disagrees.outcome.message
                == "this plan says the environment file ~/steerlab-cluster.env will be "
                + "replaced, and the bootstrap script's own dry run says it will be kept "
                + "— the two must agree, so nothing was planned")
        #expect(disagrees.outcome.repairAction?.contains("cluster push --site <id>") == true)

        // …and one that reports nothing about the file at all.
        let (silent, _) = await planned(
            installed: Self.handKeptEnvironment, replace: true,
            dryRun: [reportLine(step: "planned", outcome: nil)])
        #expect(silent.planHash == nil)
        #expect(silent.outcome.failureCode == "bootstrapScriptOutdated")

        // A keep-plan against a script that says it would install: refused.
        let (keepDisagrees, _) = await planned(
            installed: Self.handKeptEnvironment,
            dryRun: [reportLine(step: "planned", outcome: "installed", installed: digest)])
        #expect(keepDisagrees.planHash == nil)
        #expect(keepDisagrees.outcome.failureCode == "bootstrapPlanDisagrees")

        // Agreeing, both are issued.
        let (replacing, _) = await planned(installed: Self.handKeptEnvironment, replace: true)
        #expect(replacing.planHash != nil)
        let (keeping, _) = await planned(installed: Self.handKeptEnvironment)
        #expect(keeping.planHash != nil)
    }

    /// **AF9.** With materialization off the file is not read from here, so
    /// what will become of it is taken from the dry run's own report — and
    /// the plan does not say "write" for a file the script will keep.
    @Test func withMaterializationOffThePlanTakesTheDispositionFromTheDryRun() async throws {
        var configuration = legacyConfiguration()
        configuration.bootstrapExecutionTarget = .sshHost
        func plan(_ outcome: String?) async -> ClusterBootstrapPlanOutcome {
            let shell = RecordingShell([
                ClusterShellResult(
                    exitCode: 0,
                    lines: [reportLine(step: outcome == "kept" ? "skipped" : "planned",
                                       outcome: outcome)])
            ])
            await shell.installEnvironmentFiles([Self.handKeptEnvironment])
            let plan = await operations(shell).bootstrapPlan(
                site: site(), configuration: configuration)
            #expect(await shell.environmentFileReads().isEmpty, "not read with no render")
            return plan
        }
        let kept = await plan("kept")
        #expect(kept.planHash != nil)
        #expect(kept.environmentFile?.state == .notCompared)
        #expect(kept.environmentFile?.disposition == .keep)
        let warning = try #require(kept.outcome.transcript.first)
        #expect(warning.contains("an environment file is already installed, so it will be KEPT"))
        #expect(warning.contains("bootstrap.sh writes nothing"))
        #expect(!kept.outcome.transcript.contains { $0.contains("will write its own") })
        #expect(
            kept.outcome.message
                == "bootstrap plan ready for review — an environment file is already "
                + "installed at ~/steerlab-cluster.env and will be KEPT as it is; it is not "
                + "compared with the profile (environment materialization is off, so there "
                + "is no render to compare it with)")

        let installed = await plan("installed")
        #expect(installed.environmentFile?.disposition == .install)
        #expect(
            installed.outcome.transcript.first?.contains(
                "bootstrap.sh will write its own built-in fallback env file") == true)
        #expect(installed.outcome.message.contains("will write one from its built-in fallback"))

        // An older script that says nothing: neither claim is made.
        let silent = await plan(nil)
        #expect(silent.environmentFile?.disposition == nil)
        #expect(silent.outcome.message == "bootstrap plan ready for review")
        #expect(
            silent.outcome.transcript.first?.contains(
                "where none is installed, and keeps one that is") == true)
    }

    /// **AF9.** The render is checked with `bash -n` on the Mac when the
    /// plan is made. A render that would not source is refused at the plan,
    /// with its own code and before any command runs — not at the apply's
    /// fifth step, after conda and pip.
    @Test func aRenderThatWouldNotSourceIsRefusedAtThePlan() async throws {
        var broken = site()
        broken.environment.extraExports = [.init(name: "EXAMPLE_LAB_STAMP", value: "$(date")]
        #expect(ClusterSiteProfile.extraExportRefusal(broken.environment.extraExports ?? []) == nil)
        let shell = RecordingShell()
        await shell.installEnvironmentFiles([Self.handKeptEnvironment])
        let plan = await operations(shell).bootstrapPlan(
            site: broken, configuration: onSSHHost())
        #expect(plan.planHash == nil)
        #expect(plan.outcome.failureCode == "environmentRenderInvalid")
        #expect(plan.outcome.exitCode == 64)
        #expect(plan.outcome.message.hasPrefix(
            "the profile's rendered environment file is not valid shell, so the site "
                + "could not source it ("))
        #expect(plan.outcome.message.hasSuffix(") — nothing was planned"))
        #expect(plan.outcome.repairAction?.contains("environment.extraExports") == true)
        #expect(await shell.callCount() == 0)
        #expect(await shell.environmentFileReads().isEmpty)

        // The check itself: what bash refuses is named, and what it accepts
        // is not — every committed render among them.
        #expect(ClusterProvisioningOperations.shellSyntaxProblem(inRender: "export A=\"$(\"\n") != nil)
        #expect(ClusterProvisioningOperations.shellSyntaxProblem(inRender: "export A='x\n") != nil)
        #expect(
            ClusterProvisioningOperations.shellSyntaxProblem(
                inRender: ClusterEnvironmentRenderer.renderEnvFile(site())) == nil)
        var declared = site()
        declared.environment.extraExports = [
            .init(name: "EXAMPLE_LAB_STAMP", value: "$(date +%s) ${HOME:-x} `id -un`"),
            .init(name: "EXAMPLE_LAB_QUOTE", value: "it's \"quoted\" (and bracketed)"),
            .init(name: "EXAMPLE_LAB_LITERAL", value: "$(not run) it's", literal: true),
        ]
        #expect(
            ClusterProvisioningOperations.shellSyntaxProblem(
                inRender: ClusterEnvironmentRenderer.renderEnvFile(declared)) == nil)
    }

    /// **Final review 14.** `bash -n` stops reading at the first line it
    /// cannot parse and exits. A render larger than the pipe's buffer was
    /// then written to a pipe nobody reads, which raised SIGPIPE and ended
    /// this process. The write now fails quietly, and what bash said is
    /// still the answer. (With the signal back, this test does not fail: the
    /// whole test process ends on signal 13.)
    @Test func aLargeRenderWhoseFirstLineDoesNotParseDoesNotEndTheProcess() {
        /// What this process does on SIGPIPE, as a number that can be compared.
        func disposition() -> Int {
            var current = sigaction()
            sigaction(SIGPIPE, nil, &current)
            return unsafeBitCast(current.__sigaction_u.__sa_handler, to: Int.self)
        }
        let before = disposition()
        let line = "export EXAMPLE_LAB_VALUE=\"a value that is long enough to fill a pipe\"\n"
        let render = ")\n" + String(repeating: line, count: 40_000)
        #expect(render.utf8.count > 2_000_000, "well past any pipe buffer")
        let problem = ClusterProvisioningOperations.shellSyntaxProblem(inRender: render)
        #expect(problem?.contains("syntax error near unexpected token") == true)
        #expect(problem?.hasPrefix("line 1: ") == true)
        // A large render that parses is read to its end and has no problem.
        #expect(
            ClusterProvisioningOperations.shellSyntaxProblem(
                inRender: String(repeating: line, count: 40_000)) == nil)
        // The signal's disposition for the process is as it was: only the
        // one descriptor was changed.
        #expect(disposition() == before)
    }

    /// **AF6.** A bootstrap job recorded for ANOTHER plan is not followed as
    /// if it were this one's: refused before anything runs, by name, with the
    /// job and the plan it belongs to. A job recorded for THIS plan is
    /// followed as before.
    @Test func aJobSubmittedForAnotherPlanIsNotFollowedAsThisOne() async throws {
        let configuration = materializing()
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: configuration))
        let shell = RecordingShell()
        let journal = FakeBootstrapJournal()
        journal.pending = ClusterPendingBootstrapJob(
            siteID: "site-1", jobID: "4242", statusFile: "/s", planHash: "another-plan-hash")
        do {
            _ = try await pollingOperations(shell: shell).bootstrapApply(
                site: site(), configuration: configuration, reviewedPlanHash: hash,
                journal: journal, siteID: "site-1")
            Issue.record("a job of another plan was followed")
        } catch let error as ClusterLifecycleError {
            #expect(error.code == "bootstrapJobForAnotherPlan")
            #expect(
                error
                    == .bootstrapJobForAnotherPlan(
                        siteID: "site-1", jobID: "4242", jobPlanHash: "another-plan-hash"))
            #expect(error.errorDescription?.contains("bootstrap job 4242") == true)
            #expect(error.errorDescription?.hasSuffix("nothing was run") == true)
            let repair = ClusterCLIRunner.repairAction(for: error)
            #expect(repair.contains("--site site-1 --plan-hash another-plan-hash"))
            #expect(repair.contains("`scancel 4242`"))
        }
        #expect(await shell.callCount() == 0)
        #expect(await shell.environmentFileReads().isEmpty)
        #expect(journal.finished.isEmpty)

        // The same job under its own plan's hash is followed: one status
        // probe, and no push (a resume pushes nothing).
        journal.pending?.planHash = hash
        let own = RecordingShell([completedResult(jobID: "4242", exitCode: 0)])
        let applied = try await pollingOperations(shell: own).bootstrapApply(
            site: site(), configuration: configuration, reviewedPlanHash: hash,
            journal: journal, siteID: "site-1")
        #expect(applied.outcome.succeeded)
        #expect(!applied.adoptedFromSite)
        #expect(!applied.followedEarlierPlan)
        #expect(!applied.outcome.message.contains("ADOPTED"))
        #expect(await own.callCount() == 1)
    }

    /// **Second review 3.** A resume pushes nothing, whichever job it
    /// follows: its own plan's, or one adopted from the site (a record with
    /// no plan hash). The job was handed a render's digest when it was
    /// submitted and checks the staged file against it, so the current
    /// render pushed under an adopted job makes that job fail its own
    /// check. And what an adopted job installed is not called this profile's
    /// render unless its report names the current render: a report that
    /// names none used to be read as `identical`.
    @Test func aResumePushesNothingAndAnAdoptedJobIsNotDescribedAsThisPlans() async throws {
        let configuration = materializing()
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: configuration))
        func finished(_ jobID: String, render: String? = nil) -> ClusterShellResult {
            ClusterShellResult(
                exitCode: 0,
                lines: [
                    "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=\(jobID) exit=0",
                    #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                        + #""envFileOutcome":"installed""#
                        + (render.map { #","envFileRenderSha256":"\#($0)""# } ?? "") + "}",
                ])
        }
        func pushes(_ shell: RecordingShell) async -> Int {
            await shell.recordedCalls().filter {
                $0.joined(separator: " ").contains("STEERLAB_RENDERED_ENV_EOF")
            }.count
        }
        let current = ClusterEnvironmentRenderer.envFileDigest(site())

        // Its own plan's job, still pending on this Mac's record.
        let own = FakeBootstrapJournal()
        own.pending = ClusterPendingBootstrapJob(
            siteID: "site-1", jobID: "4242", statusFile: "/s", planHash: hash)
        let ownShell = RecordingShell([finished("4242")])
        let resumed = try await pollingOperations(shell: ownShell).bootstrapApply(
            site: site(), configuration: configuration, reviewedPlanHash: hash,
            journal: own, siteID: "site-1")
        #expect(resumed.outcome.succeeded)
        #expect(await ownShell.callCount() == 1)
        #expect(await pushes(ownShell) == 0)
        // This plan submitted it, so a report that names no render stands
        // for this plan's render.
        #expect(resumed.environmentFile?.state == .identical)
        #expect(resumed.outcome.message.contains("was installed from the profile's render"))

        // A job adopted from the site, recorded under no plan.
        let adopted = FakeBootstrapJournal()
        adopted.pending = ClusterPendingBootstrapJob(
            siteID: "site-1", jobID: "5150", statusFile: "/s")
        let adoptedShell = RecordingShell([finished("5150")])
        let followed = try await pollingOperations(shell: adoptedShell).bootstrapApply(
            site: site(), configuration: configuration, reviewedPlanHash: hash,
            journal: adopted, siteID: "site-1")
        #expect(followed.outcome.succeeded)
        #expect(followed.adoptedFromSite)
        #expect(await adoptedShell.callCount() == 1)
        #expect(await pushes(adoptedShell) == 0)
        #expect(followed.environmentFile?.state == .unknown)
        #expect(followed.environmentFile?.disposition == .installed)
        #expect(
            followed.outcome.message.contains(
                "was installed by that run — but the run is not known to have been "
                    + "submitted for this plan, and it does not say which render it was "
                    + "handed, so the file is not known to be this profile's current "
                    + "render"))
        #expect(!followed.outcome.message.contains("was installed from the profile's render"))

        // The same adopted job, with a report that names the current render:
        // then the file IS this profile's render, and is said to be.
        adopted.pending = ClusterPendingBootstrapJob(
            siteID: "site-1", jobID: "5150", statusFile: "/s")
        let named = try await pollingOperations(
            shell: RecordingShell([finished("5150", render: current)])
        ).bootstrapApply(
            site: site(), configuration: configuration, reviewedPlanHash: hash,
            journal: adopted, siteID: "site-1")
        #expect(named.environmentFile?.state == .identical)

        // A job the HELPER adopted at the submit (no record here): the push
        // came first, since nothing said a job was in flight, and the job is
        // still not described as this plan's.
        let atSubmit = RecordingShell([
            ClusterShellResult(exitCode: 0),
            submitResult(jobID: "5151", adopted: true),
            finished("5151"),
        ])
        let helperAdopted = try await pollingOperations(shell: atSubmit).bootstrapApply(
            site: site(), configuration: configuration, reviewedPlanHash: hash,
            journal: FakeBootstrapJournal(), siteID: "site-1")
        #expect(helperAdopted.adoptedFromSite)
        #expect(await pushes(atSubmit) == 1)
        #expect(helperAdopted.environmentFile?.state == .unknown)

        // A job this apply submits itself: pushed once, and its own.
        let fresh = RecordingShell([
            ClusterShellResult(exitCode: 0), submitResult(jobID: "5152"), finished("5152"),
        ])
        let submitted = try await pollingOperations(shell: fresh).bootstrapApply(
            site: site(), configuration: configuration, reviewedPlanHash: hash,
            journal: FakeBootstrapJournal(), siteID: "site-1")
        #expect(await pushes(fresh) == 1)
        #expect(submitted.environmentFile?.state == .identical)
    }

    /// **Final review 1.** A pending job outlives the plan it was submitted
    /// for. After one field of the profile changes, the current plan is
    /// another one: applying it is refused with a repair that names the
    /// pending job's own hash, that hash follows the job and closes the
    /// record (one status probe: nothing is pushed, submitted, or read), and
    /// the current plan then applies. What the followed job installed is not
    /// called this profile's render.
    @Test func aPendingJobIsFollowedUnderItsOwnPlanAfterTheProfileChanges() async throws {
        let configuration = materializing()
        let original = site()
        var edited = original
        edited.constraints.storageRoots["hfCache"] = "/work/lab/another-hf"
        let earlier = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: original, configuration: configuration))
        let current = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: edited, configuration: configuration))
        #expect(earlier != current)
        let earlierRender = ClusterEnvironmentRenderer.envFileDigest(original)
        #expect(earlierRender != ClusterEnvironmentRenderer.envFileDigest(edited))

        let journal = FakeBootstrapJournal()
        journal.pending = ClusterPendingBootstrapJob(
            siteID: "site-1", jobID: "4242", statusFile: "/s", planHash: earlier)

        // The current plan: refused, and the repair names the job's own hash.
        let untouched = RecordingShell()
        do {
            _ = try await pollingOperations(shell: untouched).bootstrapApply(
                site: edited, configuration: configuration, reviewedPlanHash: current,
                journal: journal, siteID: "site-1")
            Issue.record("a job of another plan was followed as this plan's")
        } catch let error as ClusterLifecycleError {
            #expect(
                error
                    == .bootstrapJobForAnotherPlan(
                        siteID: "site-1", jobID: "4242", jobPlanHash: earlier))
            #expect(
                ClusterCLIRunner.repairAction(for: error).contains(
                    "`steerlab-cli cluster bootstrap apply --site site-1 --plan-hash "
                        + "\(earlier)` resumes job 4242"))
        }
        #expect(await untouched.callCount() == 0)
        #expect(journal.finished.isEmpty)

        // The job's own hash: followed, although it is no longer the current
        // plan's. The one command is the status probe.
        let following = RecordingShell([
            ClusterShellResult(
                exitCode: 0,
                lines: [
                    "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                    #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                        + #""envFileOutcome":"installed","#
                        + #""envFileRenderSha256":"\#(earlierRender)"}"#,
                ])
        ])
        let followed = try await pollingOperations(shell: following).bootstrapApply(
            site: edited, configuration: configuration, reviewedPlanHash: earlier,
            journal: journal, siteID: "site-1")
        #expect(followed.outcome.succeeded)
        #expect(followed.jobID == "4242")
        #expect(!followed.stillPending)
        #expect(!followed.adoptedFromSite)
        let calls = await following.recordedCalls().map { $0.joined(separator: " ") }
        #expect(calls.count == 1)
        #expect(calls.first?.contains("--status") == true)
        #expect(!calls.contains { $0.contains("STEERLAB_RENDERED_ENV_EOF") })
        #expect(!calls.contains { $0.contains("--bootstrap-script") })
        #expect(await following.environmentFileReads().isEmpty)
        #expect(journal.finished.map(\.jobID) == ["4242"])
        #expect(journal.pending == nil, "the record is closed")
        #expect(journal.recorded.isEmpty, "nothing was submitted")
        // The result is that job's, and says so.
        #expect(
            followed.outcome.message.contains(
                "job 4242 was submitted for the reviewed plan \(earlier.prefix(12)), and "
                    + "that is not the plan this site's profile and settings give now"))
        #expect(followed.environmentFile?.state == .unknown)
        #expect(followed.environmentFile?.disposition == .installed)
        #expect(
            followed.outcome.message.contains(
                "was installed by that run — but the run installed a render that is not "
                    + "this profile's current one"))
        #expect(!followed.outcome.message.contains("was installed from the profile's render"))
        #expect(journal.finished.first?.message == followed.outcome.message)

        // With the record closed, the current plan applies: push, submit, poll.
        let proceeding = RecordingShell([
            ClusterShellResult(exitCode: 0),
            submitResult(jobID: "4300"),
            completedResult(jobID: "4300", exitCode: 0),
        ])
        let applied = try await pollingOperations(shell: proceeding).bootstrapApply(
            site: edited, configuration: configuration, reviewedPlanHash: current,
            journal: journal, siteID: "site-1")
        #expect(applied.outcome.succeeded)
        #expect(applied.jobID == "4300")
        #expect(journal.recorded.map(\.planHash) == [current])
        #expect(!applied.outcome.message.contains("was submitted for the reviewed plan"))
    }

    /// **Final review 1.** The rule is about the pending job's OWN hash and
    /// nothing wider. A job still in the queue stays pending under it, with
    /// the same note. A report that names no render is not taken for the
    /// current one. A hash that is neither the job's nor the current plan's
    /// is the mismatch it always was, and so is a stale hash against a job
    /// that was adopted from the site (recorded under no plan).
    @Test func onlyThePendingJobsOwnHashFollowsItPastTheCurrentPlanGate() async throws {
        let configuration = materializing()
        let original = site()
        var edited = original
        edited.constraints.storageRoots["hfCache"] = "/work/lab/another-hf"
        let earlier = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: original, configuration: configuration))
        let journal = FakeBootstrapJournal()
        journal.pending = ClusterPendingBootstrapJob(
            siteID: "site-1", jobID: "4242", statusFile: "/s", planHash: earlier)

        // Still queued: pending, the record stays open, and the note is there.
        let queued = RecordingShell([statusResult("pending", jobID: "4242")])
        let waiting = try await pollingOperations(shell: queued, pollLimit: 1).bootstrapApply(
            site: edited, configuration: configuration, reviewedPlanHash: earlier,
            journal: journal, siteID: "site-1")
        #expect(waiting.stillPending)
        #expect(journal.finished.isEmpty)
        #expect(waiting.outcome.message.contains("resumes following this job"))
        #expect(waiting.outcome.message.contains("was submitted for the reviewed plan"))
        #expect(await queued.callCount() == 1)

        // Neither the job's hash nor the current plan's: a mismatch, as ever.
        let stranger = RecordingShell()
        do {
            _ = try await pollingOperations(shell: stranger).bootstrapApply(
                site: edited, configuration: configuration,
                reviewedPlanHash: String(repeating: "f", count: 64),
                journal: journal, siteID: "site-1")
            Issue.record("a hash that is no plan was accepted")
        } catch let error as ClusterLifecycleError {
            #expect(error.code == "bootstrapPlanMismatch")
        }
        #expect(await stranger.callCount() == 0)

        // A report from a script that names no render: the job was handed the
        // EARLIER plan's render, so the file is not called the current one.
        let silent = RecordingShell([
            ClusterShellResult(
                exitCode: 0,
                lines: [
                    "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                    reportLine(step: "ok", outcome: "installed"),
                ])
        ])
        let followed = try await pollingOperations(shell: silent).bootstrapApply(
            site: edited, configuration: configuration, reviewedPlanHash: earlier,
            journal: journal, siteID: "site-1")
        #expect(followed.outcome.succeeded)
        #expect(followed.environmentFile?.state == .unknown)
        #expect(
            followed.outcome.message.contains(
                "was installed by that run — but the run is not known to have been "
                    + "submitted for this plan, and it does not say which render it was "
                    + "handed"))
        #expect(!followed.outcome.message.contains("was installed from the profile's render"))

        // An adopted job has no plan of its own to be followed under: a stale
        // hash is refused before anything runs, as it is today.
        let adopted = FakeBootstrapJournal()
        adopted.pending = ClusterPendingBootstrapJob(
            siteID: "site-1", jobID: "5150", statusFile: "/s")
        let idle = RecordingShell()
        do {
            _ = try await pollingOperations(shell: idle).bootstrapApply(
                site: edited, configuration: configuration, reviewedPlanHash: earlier,
                journal: adopted, siteID: "site-1")
            Issue.record("a stale hash followed an adopted job")
        } catch let error as ClusterLifecycleError {
            #expect(error.code == "bootstrapPlanMismatch")
        }
        #expect(await idle.callCount() == 0)
        #expect(adopted.finished.isEmpty)
    }

    /// **AF6.** A job the SITE had in flight that this Mac has no record of
    /// is followed — and every sentence about it says it was adopted and was
    /// submitted earlier, so what is said about the environment file is read
    /// as that job's run. It is recorded under no plan, so a later apply says
    /// the same and never reports it as its own.
    @Test func anAdoptedJobIsSaidToBeAdoptedAndIsRecordedUnderNoPlan() async throws {
        let configuration = materializing()
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: configuration))
        let done = ClusterShellResult(
            exitCode: 0,
            lines: [
                "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=5150 exit=0",
                reportLine(step: "skipped", outcome: "kept"),
            ])
        let shell = RecordingShell([
            ClusterShellResult(exitCode: 0),   // the push
            submitResult(jobID: "5150", adopted: true),
            statusResult("pending", jobID: "5150"),
        ])
        await shell.installEnvironmentFiles([Self.handKeptEnvironment])
        let journal = FakeBootstrapJournal()
        let waiting = try await pollingOperations(shell: shell, pollLimit: 1).bootstrapApply(
            site: site(), configuration: configuration, reviewedPlanHash: hash,
            journal: journal, siteID: "site-1")
        #expect(waiting.stillPending)
        #expect(waiting.adoptedFromSite)
        #expect(waiting.outcome.message.contains("job 5150 was ADOPTED"))
        #expect(waiting.outcome.message.contains("submitted earlier"))
        #expect(journal.recorded.map(\.planHash) == [nil], "recorded under no plan")

        // A later apply resumes it, and still says whose result this is. A
        // resume pushes nothing, so the one command is the status probe.
        let later = RecordingShell([done])
        await later.installEnvironmentFiles([Self.handKeptEnvironment])
        let applied = try await pollingOperations(shell: later).bootstrapApply(
            site: site(), configuration: configuration, reviewedPlanHash: hash,
            journal: journal, siteID: "site-1")
        #expect(applied.outcome.succeeded)
        #expect(applied.adoptedFromSite)
        #expect(applied.outcome.message.hasPrefix("bootstrap ok — job 5150 — env /p (job 5150 was ADOPTED"))
        #expect(
            applied.outcome.message.contains(
                "what is said about the environment file describes that job's run"))
        #expect(applied.outcome.message.contains("was KEPT"))
        #expect(journal.finished.first?.message == applied.outcome.message)
    }

    /// **AF6.** What an adopted job installed is the render IT was handed,
    /// and nothing here says that is this profile's current render.
    @Test func whatAnAdoptedJobInstalledIsNotCalledThisProfilesRender() async throws {
        let configuration = materializing()
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: configuration))
        let other = String(repeating: "e", count: 64)
        let shell = RecordingShell([
            ClusterShellResult(exitCode: 0),
            submitResult(jobID: "5151", adopted: true),
            ClusterShellResult(
                exitCode: 0,
                lines: [
                    "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=5151 exit=0",
                    #"{"ok":true,"steps":{"envFile":"ok"},"envFile":"/e","prefix":"/p","#
                        + #""envFileOutcome":"installed","envFileRenderSha256":"\#(other)"}"#,
                ]),
        ])
        let applied = try await pollingOperations(shell: shell).bootstrapApply(
            site: site(), configuration: configuration, reviewedPlanHash: hash,
            journal: FakeBootstrapJournal(), siteID: "site-1")
        #expect(applied.outcome.succeeded)
        #expect(applied.environmentFile?.state == .unknown)
        #expect(applied.environmentFile?.installedSHA256 == other)
        #expect(
            applied.outcome.message.contains(
                "was installed by that run — but the run installed a render that is not "
                    + "this profile's current one (sha256 eeeeeeeeeeee"))
        #expect(!applied.outcome.message.contains("was installed from the profile's render"))
    }

    /// **AF12.** `absent` is what a failed source test reports. With the
    /// environment-file read in hand, a file that exists and does not source
    /// is `invalid`, saying exactly that — and the planner then says that an
    /// apply keeps it and what to do, not "apply the reviewed plan".
    @Test func aFailedSourceTestOnAnInstalledFileIsInvalidNotAbsent() {
        let differs = ClusterEnvironmentFileReport(
            state: .differs, path: "~/e", onlyOnSite: [
                .init(name: "A", value: "1", masked: false, profileField: "environment.extraExports")
            ])
        let identical = ClusterEnvironmentFileReport(state: .identical, path: "~/e")
        let reason = "an environment file is installed at ~/e and does not source cleanly"
        #expect(ClusterBootstrapObservation.absent.reconciled(with: differs) == .invalid(reason: reason))
        #expect(
            ClusterBootstrapObservation.absent.reconciled(with: identical)
                == .invalid(reason: reason))
        for file in [
            ClusterEnvironmentFileReport(state: .absent, path: "~/e"),
            ClusterEnvironmentFileReport(state: .unknown, path: "~/e", detail: "x"),
            ClusterEnvironmentFileReport(state: .notCompared, path: "~/e"),
        ] {
            #expect(ClusterBootstrapObservation.absent.reconciled(with: file) == .absent)
        }
        let valid = ClusterBootstrapObservation.valid(envFile: "~/e", prefix: nil)
        #expect(valid.reconciled(with: differs) == valid)
        #expect(
            ClusterBootstrapObservation.unknown(reason: "r").reconciled(with: differs)
                == .unknown(reason: "r"))

        #expect(
            differs.doesNotSourceRepair(siteID: "s")
                == "an apply keeps the file as it is, so either correct it on the site, or "
                + "replace it with the profile's render through `steerlab-cli cluster "
                + "bootstrap plan --site s --replace-env-file` and the plan it prints")
        #expect(identical.doesNotSourceRepair(siteID: "s")?.contains("changes nothing") == true)
        #expect(
            ClusterEnvironmentFileReport(state: .absent, path: "~/e")
                .doesNotSourceRepair(siteID: "s") == nil)
    }

    /// On a Slurm site the apply is submit, then poll. A job that is already
    /// submitted is FOLLOWED: its own run may have replaced the file by now,
    /// which is the plan having worked, so the file is not re-checked — and
    /// the sentence about the file reaches the durable journal too.
    @Test func aResumedReplacementIsFollowedNotReCheckedAndTheJournalSaysWhatHappened()
        async throws
    {
        let planned = Self.digest(Self.handKeptEnvironment)
        var configuration = materializing()
        configuration.replaceEnvironmentFile = true
        let previous = "/home/me/steerlab-cluster.env.previous-\(planned.prefix(8))"
        // The one command is the status probe: a resume pushes nothing.
        let shell = RecordingShell([
            ClusterShellResult(
                exitCode: 0,
                lines: [
                    "STEERLAB_BOOTSTRAP_STATUS=completed-ok job=4242 exit=0",
                    reportLine(step: "ok", outcome: "replaced", previous: previous),
                ]),
        ])
        // The file is already the render: the job replaced it.
        await shell.installEnvironmentFiles([ClusterEnvironmentRenderer.renderEnvFile(site())])
        let hash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: configuration,
                expectedInstalledEnvironment: planned))
        // The record names the plan the job was submitted for, as every
        // record this client writes for its own job does. (One with no plan
        // hash is a job adopted from the site, and what such a job replaced
        // the file with is not called this profile's render.)
        let journal = FakeBootstrapJournal()
        journal.pending = ClusterPendingBootstrapJob(
            siteID: "site-1", jobID: "4242", statusFile: "/scratch/me/ws/b.status",
            planHash: hash)
        let applied = try await pollingOperations(shell: shell).bootstrapApply(
            site: site(), configuration: configuration, reviewedPlanHash: hash,
            expectedInstalledEnvironment: planned, journal: journal, siteID: "site-1")
        #expect(applied.outcome.succeeded)
        #expect(applied.adopted)
        #expect(!applied.adoptedFromSite)
        #expect(applied.environmentFile?.disposition == .replaced)
        #expect(await shell.environmentFileReads().isEmpty, "a resumed job is not re-checked")
        #expect(await shell.callCount() == 1, "and nothing is pushed under it")
        let finished = try #require(journal.finished.first)
        #expect(finished.succeeded)
        #expect(finished.message == applied.outcome.message)
        #expect(finished.message.contains("was replaced with the profile's render"))

        // A NEW submission is checked: the same call with nothing pending and
        // an edited file is refused before the push.
        let fresh = RecordingShell()
        await fresh.installEnvironmentFiles([Self.handKeptEnvironment + "export X=1\n"])
        await #expect(throws: ClusterLifecycleError.self) {
            _ = try await self.pollingOperations(shell: fresh).bootstrapApply(
                site: self.site(), configuration: configuration, reviewedPlanHash: hash,
                expectedInstalledEnvironment: planned,
                journal: FakeBootstrapJournal(), siteID: "site-1")
        }
        #expect(await fresh.callCount() == 0)
    }

    /// The comparison a read-only verb makes: total, and never a guess.
    @Test func theEnvironmentFileObservationCoversEveryState() async throws {
        func observed(
            _ shell: RecordingShell, _ configuration: ClusterProvisioningConfiguration,
            site: ClusterSiteProfile? = nil
        ) async -> ClusterEnvironmentFileReport {
            await ClusterProvisioningOperations(shell: shell, secrets: RecordingSecretStore())
                .observeEnvironmentFile(
                    site: site ?? self.site(), configuration: configuration,
                    envFile: "~/steerlab-cluster.env")
        }
        let absent = RecordingShell()
        #expect(await observed(absent, materializing()).state == .absent)

        let same = RecordingShell()
        await same.installEnvironmentFiles([ClusterEnvironmentRenderer.renderEnvFile(site())])
        #expect(await observed(same, materializing()).state == .identical)

        let drifted = RecordingShell()
        await drifted.installEnvironmentFiles([Self.handKeptEnvironment])
        let report = await observed(drifted, materializing())
        #expect(report.state == .differs)
        #expect(report.disposition == nil, "a read-only verb does nothing to the file")
        #expect(report.summary.hasPrefix("warn (differs from the profile's render: "))

        let unreachable = RecordingShell()
        await unreachable.failEnvironmentFileRead(exit: 255)
        let unknown = await observed(unreachable, materializing())
        #expect(unknown.state == .unknown)
        #expect(unknown.detail == "the SSH connection failed, so ~/steerlab-cluster.env was not read")

        // With materialization off there is no render to compare with — and
        // so nothing is read at all.
        let unread = RecordingShell()
        let notCompared = await observed(unread, legacyConfiguration())
        #expect(notCompared.state == .notCompared)
        #expect(await unread.environmentFileReads().isEmpty)

        // Direct transport: the file is on the box.
        let direct = ClusterSiteProfile(
            name: "Box",
            transport: .direct(baseURL: ClusterSiteProfile.localhostBaseURL(port: 8080)),
            topology: .externalServer)
        #expect(
            await observed(RecordingShell(), materializing(), site: direct).state
                == .notApplicable)
    }

    /// The live tee is what a wizard's on-screen transcript is fed from. A
    /// private run feeds it nothing; an ordinary run feeds it every line.
    @Test func aPrivateRunIsNeverTeedIntoALiveTranscript() async throws {
        struct EchoRunner: ProvisionCommandRunner {
            func run(
                _ argv: [String], onLine: @escaping @Sendable (String) -> Void
            ) async throws -> Int32 {
                onLine("export EXAMPLE_API_TOKEN=\"never-show-this-value-91\"")
                return 0
            }
        }
        let teed = ProvisionLineBuffer()
        let shell = ProvisionShellRunner(EchoRunner()) { line in teed.append(line) }

        let quiet = await shell.runPrivately(["read"])
        #expect(quiet.lines == ["export EXAMPLE_API_TOKEN=\"never-show-this-value-91\""])
        #expect(teed.snapshot().isEmpty, "the caller gets the lines; the tee gets none")

        let loud = await shell.run(["anything-else"])
        #expect(loud.lines.count == 1)
        #expect(teed.snapshot().count == 1)
    }

    // MARK: Deployment identity (§7.8)

    @Test func aDevelopmentCheckoutIsIdentifiedHonestlyRatherThanAssumedCurrent()
        async throws
    {
        let shell = RecordingShell([ClusterShellResult(exitCode: 0, lines: ["{}"])])
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore())
        var configuration = configuration()
        configuration.localPayloadPath = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-dev-checkout-\(UUID().uuidString)").path
        let observation = await operations.observePayload(
            site: site(), configuration: configuration)
        guard case .unknown(let reason) = observation else {
            Issue.record("a manifest-less payload has no provable identity, got \(observation)")
            return
        }
        #expect(reason.contains("development checkout"))
    }

    @Test func aMatchingDeploymentManifestReadsCurrentAndAMismatchReadsStale()
        async throws
    {
        let payload = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-payload-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: payload, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: payload) }
        let bytes = #"{"schemaVersion":1,"files":[]}"#
        try Data(bytes.utf8).write(
            to: payload.appending(
                component: ClusterProvisioner.deploymentManifestFileName))
        var configuration = configuration()
        configuration.localPayloadPath = payload.path

        let matching = ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 0, lines: [bytes])]),
            secrets: RecordingSecretStore())
        #expect(
            await matching.observePayload(site: site(), configuration: configuration)
                == .current(
                    deploymentHash: ClusterSupportPaths.sha256Hex(Data(bytes.utf8))))

        let drifted = ClusterProvisioningOperations(
            shell: RecordingShell([
                ClusterShellResult(exitCode: 0, lines: [#"{"schemaVersion":1,"files":["x"]}"#])
            ]),
            secrets: RecordingSecretStore())
        guard case .stale = await drifted.observePayload(
            site: site(), configuration: configuration)
        else {
            Issue.record("a different deployed manifest must read stale")
            return
        }

        let absent = ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 1)]),
            secrets: RecordingSecretStore())
        #expect(
            await absent.observePayload(site: site(), configuration: configuration)
                == .absent)
    }

    /// `payload: current` must NAME the two identities it compares. The bare
    /// word reads as "my checkout is deployed", which is the one thing it never
    /// means — `cluster push` ships the app bundle's payload, not a checkout.
    @Test func aPayloadObservationNamesBothIdentities() async throws {
        let payload = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-payload-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: payload, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: payload) }
        let manifest = ResourceManifest(
            appVersion: "0.9.1", serverVersion: "0.9.1", protocolVersion: 1,
            sourceRevision: "aa11bb22", files: [:])
        try manifest.write(
            to: payload.appending(
                component: ClusterProvisioner.deploymentManifestFileName))
        let bytes = String(decoding: try manifest.canonicalJSON(), as: UTF8.self)
        var configuration = configuration()
        configuration.localPayloadPath = payload.path

        let matching = ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 0, lines: [bytes])]),
            secrets: RecordingSecretStore())
        let current = await matching.observePayload(
            site: site(), configuration: configuration)
        #expect(
            current
                == .current(
                    deploymentHash: ClusterSupportPaths.sha256Hex(Data(bytes.utf8)),
                    localIdentity: "aa11bb22"))
        #expect(current.summary.contains("local aa11bb22"))
        #expect(current.summary.contains("deployed aa11bb22"))

        var other = manifest
        other.sourceRevision = "cc33dd44"
        let otherBytes = String(decoding: try other.canonicalJSON(), as: UTF8.self)
        let drifted = ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 0, lines: [otherBytes])]),
            secrets: RecordingSecretStore())
        guard case .stale(let reason) = await drifted.observePayload(
            site: site(), configuration: configuration)
        else {
            Issue.record("a different deployed revision must read stale")
            return
        }
        #expect(reason.contains("deployed cc33dd44"))
        #expect(reason.contains("aa11bb22"))
    }

    // MARK: The staleness gate compares against INTENT (field report §2.1)

    /// A payload dir with a manifest naming `revision`, and a package subtree
    /// so the push has something to stamp. NOT a git checkout — which is the
    /// shape `scripts/make-server-payload.sh` produces and `cluster push
    /// --payload <dir>` deploys.
    private func generatedPayload(revision: String) throws -> URL {
        let payload = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-payload-\(UUID().uuidString)")
        let package = payload.appending(path: "Server/steerlab_server")
        try FileManager.default.createDirectory(
            at: package, withIntermediateDirectories: true)
        try Data("# engine\n".utf8).write(to: package.appending(component: "__init__.py"))
        let manifest = try ResourceManifest.generate(
            over: payload, serverVersion: "0.9.1", protocolVersion: 1,
            sourceRevision: revision)
        try manifest.write(
            to: payload.appending(
                component: ClusterProvisioner.deploymentManifestFileName))
        return payload
    }

    private func deployedManifestText(revision: String) throws -> String {
        let manifest = ResourceManifest(
            appVersion: "0.9.1", serverVersion: "0.9.1", protocolVersion: 1,
            sourceRevision: revision, files: [:])
        return String(decoding: try manifest.canonicalJSON(), as: UTF8.self)
    }

    /// The field report's highest-priority defect. The engine deployed by the
    /// documented route is NEWER than the app bundle's payload; comparing
    /// against the bundle alone called that stale and offered `--allow-push`,
    /// which would have replaced the deployed engine with an older one.
    /// Compared against what this machine actually pushed, it is current.
    @Test func aDeployedPayloadThisMachinePushedIsCurrentEvenWhenTheBundleDiffers()
        async throws
    {
        let payload = try generatedPayload(revision: "5686c2ee")
        defer { try? FileManager.default.removeItem(at: payload) }
        var configuration = configuration()
        configuration.localPayloadPath = payload.path
        let deployed = try deployedManifestText(revision: "e9a93c9a")

        let operations = ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 0, lines: [deployed])]),
            secrets: RecordingSecretStore())
        let observation = await operations.observePayload(
            site: site(), configuration: configuration,
            intent: .init(payloadRevision: "e9a93c9a"))
        guard case .current = observation else {
            Issue.record("a push this machine made must read current: \(observation)")
            return
        }
        // All three identities, so a reader can see WHY two different
        // revisions are nonetheless current.
        #expect(observation.summary.contains("deployed e9a93c9a"))
        #expect(observation.summary.contains("last pushed"))
        #expect(observation.summary.contains("5686c2ee"))
    }

    /// With no recorded push, the app-bundle comparison is still the fallback
    /// — and its message names the CONSEQUENCE instead of a bare mismatch.
    @Test func aStaleMessageNamesWhatPushingWouldReplace() async throws {
        let payload = try generatedPayload(revision: "5686c2ee")
        defer { try? FileManager.default.removeItem(at: payload) }
        var configuration = configuration()
        configuration.localPayloadPath = payload.path
        let deployed = try deployedManifestText(revision: "ff99aa88")

        let never = ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 0, lines: [deployed])]),
            secrets: RecordingSecretStore())
        guard case .stale(let reason) = await never.observePayload(
            site: site(), configuration: configuration)
        else {
            Issue.record("a site this machine never pushed to falls back to the bundle")
            return
        }
        #expect(reason.contains("deployed ff99aa88"))
        #expect(reason.contains("5686c2ee"))
        #expect(reason.contains("REPLACE"))
        #expect(!reason.contains("does not match the local payload"))

        // Deployed matches NEITHER the bundle nor the last push: still stale,
        // and the message names the push that did not produce it.
        let third = ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 0, lines: [deployed])]),
            secrets: RecordingSecretStore())
        guard case .stale(let both) = await third.observePayload(
            site: site(), configuration: configuration,
            intent: .init(payloadRevision: "e9a93c9a"))
        else {
            Issue.record("an engine matching neither identity is stale")
            return
        }
        #expect(both.contains("last pushed (e9a93c9a)"))
        #expect(both.contains("REPLACE"))
    }

    /// §2.2: a `--payload` push stamps the build identity from the payload's
    /// own manifest when there is no git checkout to ask — the stamp §8
    /// advertises happens on the route the contract documents, and the same
    /// identity comes back for the caller to record as deploy intent.
    @Test func aGeneratedPayloadStampsItsManifestRevision() async throws {
        let payload = try generatedPayload(revision: "e9a93c9a")
        defer { try? FileManager.default.removeItem(at: payload) }
        var configuration = configuration()
        configuration.localPayloadPath = payload.path

        let operations = ClusterProvisioningOperations(
            shell: RecordingShell([
                ClusterShellResult(exitCode: 0),  // rsync
                ClusterShellResult(exitCode: 1),  // git rev-parse: not a checkout
                ClusterShellResult(exitCode: 0),  // the BUILD_COMMIT stamp
            ]),
            secrets: RecordingSecretStore())
        let outcome = await operations.push(site: site(), configuration: configuration)
        #expect(outcome.succeeded)
        #expect(outcome.message.contains("BUILD_COMMIT stamped e9a93c9a"))
        #expect(outcome.message.contains("does not restart"))
        #expect(!outcome.message.contains("no identity to stamp"))
        #expect(outcome.deployed?.payloadRevision == "e9a93c9a")
        #expect(outcome.deployed?.buildStamp == "e9a93c9a")
    }

    /// The dev (no-manifest) comparison reads the deployed `BUILD_COMMIT`, so
    /// its intent is the stamp the last push wrote — same rule, other path.
    @Test func aDeployedBuildStampThisMachineWroteIsCurrent() async throws {
        let payload = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-dev-\(UUID().uuidString)")
        let package = payload.appending(path: "Server/steerlab_server")
        try FileManager.default.createDirectory(
            at: package, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: payload) }
        var configuration = configuration()
        configuration.localPayloadPath = payload.path

        // No deployed manifest to read, then git rev-parse + status for the
        // local checkout, then the deployed BUILD_COMMIT stamp.
        let operations = ClusterProvisioningOperations(
            shell: RecordingShell([
                ClusterShellResult(exitCode: 1),
                ClusterShellResult(exitCode: 0, lines: ["5686c2ee"]),
                ClusterShellResult(exitCode: 0, lines: []),
                ClusterShellResult(exitCode: 0, lines: ["e9a93c9a"]),
            ]),
            secrets: RecordingSecretStore())
        let observation = await operations.observePayload(
            site: site(), configuration: configuration,
            intent: .init(buildStamp: "e9a93c9a"))
        guard case .current = observation else {
            Issue.record("a stamp this machine wrote must read current, got \(observation)")
            return
        }
        #expect(observation.summary.contains("e9a93c9a"))
    }

    // MARK: The forward-lag advisory (2026-08-27 field incident)

    /// "current" (deployed == last pushed) is the §8.1 anti-rollback answer
    /// and stands — but when the bundle has moved on since that push, the
    /// detail must say the consequence out loud. Six GPU sweeps once ran on
    /// stale selection logic while this line read clean all day.
    @Test func aCurrentButLaggingEngineWarnsThatServerChangesAreNotRunning()
        async throws
    {
        let payload = try generatedPayload(revision: "818bab84")
        defer { try? FileManager.default.removeItem(at: payload) }
        var configuration = configuration()
        configuration.localPayloadPath = payload.path
        let deployed = try deployedManifestText(revision: "64786651")

        let operations = ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 0, lines: [deployed])]),
            secrets: RecordingSecretStore())
        let observation = await operations.observePayload(
            site: site(), configuration: configuration,
            intent: .init(payloadRevision: "64786651"))
        guard case .current = observation else {
            Issue.record("the advisory must not change the state: \(observation)")
            return
        }
        #expect(observation.summary.contains("NOT running"))
        #expect(observation.summary.contains("push a fresh payload"))
        // Never a rollback offer: the skew gate's REPLACE vocabulary stays
        // out of the advisory entirely.
        #expect(!observation.summary.contains("REPLACE"))
    }

    /// The same revision repackaged (identical `sourceRevision`, different
    /// manifest bytes) is current WITHOUT the warning — no lag to warn about.
    @Test func aRepackagedSameRevisionCarriesNoLagWarning() async throws {
        let payload = try generatedPayload(revision: "818bab84")
        defer { try? FileManager.default.removeItem(at: payload) }
        var configuration = configuration()
        configuration.localPayloadPath = payload.path
        let deployed = try deployedManifestText(revision: "818bab84")

        let operations = ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 0, lines: [deployed])]),
            secrets: RecordingSecretStore())
        let observation = await operations.observePayload(
            site: site(), configuration: configuration,
            intent: .init(payloadRevision: "818bab84"))
        guard case .current = observation else {
            Issue.record("the same revision must read current: \(observation)")
            return
        }
        #expect(!observation.summary.contains("NOT running"))
    }

    /// The dev (BUILD_COMMIT) path carries the same warning: a stamp this
    /// machine wrote is current, and the checkout having moved on is said.
    @Test func aDevPathLaggingEngineWarnsToo() async throws {
        let payload = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-dev-\(UUID().uuidString)")
        let package = payload.appending(path: "Server/steerlab_server")
        try FileManager.default.createDirectory(
            at: package, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: payload) }
        var configuration = configuration()
        configuration.localPayloadPath = payload.path

        // No deployed manifest, local git identity 818bab84 (clean), then a
        // deployed BUILD_COMMIT this machine wrote earlier.
        let operations = ClusterProvisioningOperations(
            shell: RecordingShell([
                ClusterShellResult(exitCode: 1),
                ClusterShellResult(exitCode: 0, lines: ["818bab84"]),
                ClusterShellResult(exitCode: 0, lines: []),
                ClusterShellResult(exitCode: 0, lines: ["64786651"]),
            ]),
            secrets: RecordingSecretStore())
        let observation = await operations.observePayload(
            site: site(), configuration: configuration,
            intent: .init(buildStamp: "64786651"))
        guard case .current = observation else {
            Issue.record("a stamp this machine wrote must stay current: \(observation)")
            return
        }
        #expect(observation.summary.contains("NOT running"))
    }

    /// The submit-time twin: computed from the deploy-intent record and the
    /// bundle payload's manifest alone — no SSH — and never invented.
    @Test func theSubmitTimeLagAdvisoryComparesIntentAgainstTheBundle() async throws {
        let payload = try generatedPayload(revision: "818bab84")
        defer { try? FileManager.default.removeItem(at: payload) }
        // A manifest-bearing payload never reaches the git probe, so the shell
        // is never called — and an empty RecordingShell fails every call,
        // which proves it.
        let operations = ClusterProvisioningOperations(
            shell: RecordingShell(), secrets: RecordingSecretStore())

        let lagging = await operations.engineLagAdvisory(
            intent: .init(payloadRevision: "64786651"),
            bundlePayloadRoot: payload.path)
        #expect(lagging?.contains("64786651") == true)
        #expect(lagging?.contains("818bab84") == true)
        #expect(lagging?.contains("NOT running") == true)

        // Agreement, an empty record, and an unreadable bundle payload all
        // stay silent — plain inequality between two KNOWN identities is the
        // only thing the advisory claims.
        #expect(
            await operations.engineLagAdvisory(
                intent: .init(payloadRevision: "818bab84"),
                bundlePayloadRoot: payload.path) == nil)
        #expect(
            await operations.engineLagAdvisory(
                intent: .init(), bundlePayloadRoot: payload.path) == nil)
        #expect(
            await operations.engineLagAdvisory(
                intent: .init(payloadRevision: "64786651"),
                bundlePayloadRoot: "/nonexistent-payload") == nil)
    }

    /// Review round 10, finding 4 — the class of the 2026-08-27 stale-engine
    /// incident. `defaultLocalRepoPath()` resolves to the CHECKOUT in
    /// developer mode, a checkout carries no deployment manifest, and the
    /// advisory's identity lookup read only the manifest — so on the payload
    /// shape the incident actually had, the advisory was structurally silent.
    /// It now falls back to the same git stamp the STATUS path uses.
    @Test func theSubmitTimeLagAdvisorySeesADevCheckout() async throws {
        // A checkout-shaped payload root: a python package, no manifest.
        let payload = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-checkout-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: payload.appending(path: "Server/steerlab_server"),
            withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: payload) }

        // `devPayloadStamp` = rev-parse, then a scoped status for dirtiness.
        func stampingShell(_ sha: String) -> RecordingShell {
            RecordingShell([
                ClusterShellResult(exitCode: 0, lines: [sha]),
                ClusterShellResult(exitCode: 0, lines: []),
            ])
        }

        // MISMATCH: the stamp this checkout would push is not what was pushed.
        let lagging = await ClusterProvisioningOperations(
            shell: stampingShell("818bab84"), secrets: RecordingSecretStore()
        ).engineLagAdvisory(
            intent: .init(buildStamp: "64786651"),
            bundlePayloadRoot: payload.path)
        #expect(lagging?.contains("64786651") == true)
        #expect(lagging?.contains("818bab84") == true)
        #expect(lagging?.contains("NOT running") == true)

        // MATCH: the deployed stamp IS this checkout's — silent.
        #expect(
            await ClusterProvisioningOperations(
                shell: stampingShell("64786651"), secrets: RecordingSecretStore()
            ).engineLagAdvisory(
                intent: .init(buildStamp: "64786651"),
                bundlePayloadRoot: payload.path) == nil)

        // NEITHER a manifest NOR a git stamp: unknown stays nil. An advisory
        // is never invented — the empty shell fails the rev-parse.
        #expect(
            await ClusterProvisioningOperations(
                shell: RecordingShell(), secrets: RecordingSecretStore()
            ).engineLagAdvisory(
                intent: .init(buildStamp: "64786651"),
                bundlePayloadRoot: payload.path) == nil)
    }

    /// The CLI wiring: `remote submit-bundle --site` reads the per-machine
    /// runtime record for that site; no site (a `--url` invocation) and a
    /// site this machine never pushed to are silent.
    @Test func theSubmitVerbLagWarningReadsTheSiteRuntimeRecord() async throws {
        let payload = try generatedPayload(revision: "818bab84")
        defer { try? FileManager.default.removeItem(at: payload) }
        let storeFile = FileManager.default.temporaryDirectory
            .appending(component: "steerlab-runtime-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: storeFile) }
        let runtime = ClusterSiteRuntimeStore(fileURL: storeFile)
        try runtime.recordPush(
            siteID: "lab", payloadRevision: "64786651", buildStamp: "64786651")

        let warning = await ExperimentCLIRunner.engineLagWarning(
            forSite: "lab", runtime: runtime, bundlePayloadRoot: payload.path,
            shell: RecordingShell())
        #expect(warning?.contains("64786651") == true)
        #expect(warning?.contains("NOT running") == true)
        #expect(
            await ExperimentCLIRunner.engineLagWarning(
                forSite: nil, runtime: runtime,
                bundlePayloadRoot: payload.path,
                shell: RecordingShell()) == nil)
        #expect(
            await ExperimentCLIRunner.engineLagWarning(
                forSite: "never-pushed", runtime: runtime,
                bundlePayloadRoot: payload.path,
                shell: RecordingShell()) == nil)
    }

    // MARK: Controller reconciliation (the doctrine, at the operation level)

    @Test func aFailedSchedulerQueryIsUnknownAndNeverAbsent() async throws {
        // ssh itself failed: the probe is unavailable.
        let unavailable = ClusterProvisioningOperations(
            shell: RecordingShell([
                ClusterShellResult(exitCode: 255, lines: ["ssh: connect: timed out"])
            ]),
            secrets: RecordingSecretStore())
        let unknown = await unavailable.observeController(
            site: site(), configuration: configuration(), recordedJobID: "4242",
            history: nil, daemonHostPresent: true, now: Date())
        guard case .unknown = unknown else {
            Issue.record("a failed probe must not claim the job is gone, got \(unknown)")
            return
        }

        // squeue ANSWERED that the job is not queued: that is real evidence.
        let answered = ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 0, lines: [])]),
            secrets: RecordingSecretStore())
        #expect(
            await answered.observeController(
                site: site(), configuration: configuration(), recordedJobID: "4242",
                history: nil, daemonHostPresent: false, now: Date()) == .absent)
    }

    // MARK: A controller job that ended before serving

    /// The scheduler's answer about the recorded job, read beside what this
    /// Mac's records say of the job's life. Only a job that was never seen
    /// serving, that was not stopped here, and that ended on its own (or
    /// left the queue before its time limit could have passed) is read as
    /// ended before serving. Every other answer is left as the scheduler
    /// gave it.
    @Test func aRecordedJobThatEndedBeforeServingIsReadAsOne() {
        typealias Operations = ClusterProvisioningOperations
        let now = Date(timeIntervalSince1970: 1_000_000)
        let day: TimeInterval = 24 * 60 * 60
        func history(
            seenServing: Bool = false, stoppedHere: Bool = false,
            age: TimeInterval = 60, jobID: String = "77", seenEnded: String? = nil,
            inFull: Bool = true
        ) -> ClusterControllerHistory {
            ClusterControllerHistory(
                jobID: jobID, recordedAt: now.addingTimeInterval(-age),
                wasSeenServing: seenServing, wasStoppedHere: stoppedHere,
                lastSeenEndState: seenEnded, isRecordedInFull: inFull)
        }
        func read(
            _ scheduler: ClusterControllerObservation, _ history: ClusterControllerHistory?,
            limit: TimeInterval? = day
        ) -> ClusterControllerObservation {
            Operations.reconciledController(
                scheduler, recordedJobID: "77", history: history, timeLimit: limit,
                now: now)
        }
        func ended(_ state: String) -> ClusterControllerObservation {
            .failed(jobID: "77", state: state)
        }

        // The job ended on its own, and was never seen serving.
        for state in ["FAILED", "OUT_OF_MEMORY", "COMPLETED"] {
            #expect(
                read(ended(state), history())
                    == .endedBeforeServing(jobID: "77", state: state))
        }
        // The scheduler, a node, or a person ended it: nothing about the job
        // says that a new one would end the same way.
        for state in ["TIMEOUT", "CANCELLED", "PREEMPTED", "NODE_FAIL", "BOOT_FAIL", "DEADLINE"] {
            #expect(read(ended(state), history()) == ended(state))
        }
        // It was seen serving.
        #expect(read(ended("FAILED"), history(seenServing: true)) == ended("FAILED"))
        #expect(read(.absent, history(seenServing: true)) == .absent)
        #expect(
            read(.absent, history(seenServing: true, seenEnded: "FAILED")) == .absent)
        // It was stopped from this Mac, and the queue does not show it or
        // shows it cancelled. A stop does not excuse what the queue shows: a
        // job that `scancel` ended reads `CANCELLED`, and one the queue
        // shows as failed, failed.
        #expect(read(.absent, history(stoppedHere: true)) == .absent)
        #expect(read(ended("CANCELLED"), history(stoppedHere: true)) == ended("CANCELLED"))
        #expect(
            read(ended("FAILED"), history(stoppedHere: true))
                == .endedBeforeServing(jobID: "77", state: "FAILED"))
        // Nothing is recorded of its life, what is recorded is another
        // job's, or the scheduler's answer is about another job.
        #expect(read(ended("FAILED"), nil) == ended("FAILED"))
        #expect(read(.absent, nil) == .absent)
        #expect(read(ended("FAILED"), history(jobID: "76")) == ended("FAILED"))
        #expect(read(.absent, history(jobID: "76")) == .absent)
        #expect(
            read(.failed(jobID: "76", state: "FAILED"), history())
                == .failed(jobID: "76", state: "FAILED"))
        // The record that first named it was written by a build that did
        // not record a job's life: it is left as the scheduler says it.
        #expect(read(ended("FAILED"), history(inFull: false)) == ended("FAILED"))
        #expect(read(.absent, history(inFull: false)) == .absent)
        #expect(read(.absent, history(seenEnded: "FAILED", inFull: false)) == .absent)

        // The queue has forgotten the job, and an invocation saw how it
        // ended. It is the job it was then: one that ended on its own is
        // withheld over, whatever its age and with a stop recorded, and one
        // that something else ended is not.
        for state in ["FAILED", "OUT_OF_MEMORY", "COMPLETED"] {
            for seen in [
                history(seenEnded: state), history(age: 30 * day, seenEnded: state),
                history(stoppedHere: true, seenEnded: state),
            ] {
                #expect(read(.absent, seen) == .endedBeforeServing(jobID: "77", state: state))
            }
        }
        for state in ["TIMEOUT", "CANCELLED", "PREEMPTED", "NODE_FAIL"] {
            #expect(read(.absent, history(seenEnded: state)) == .absent)
        }
        // What the queue shows now outranks what was seen before.
        #expect(read(ended("CANCELLED"), history(seenEnded: "FAILED")) == ended("CANCELLED"))
        #expect(
            Operations.reconciledController(
                .absent, recordedJobID: nil, history: history(), timeLimit: day, now: now)
                == .absent)

        // The queue does not show it. Before its time limit can have passed,
        // it ended before serving. From the limit on, it may have run to it.
        #expect(
            read(.absent, history(age: day - 1))
                == .endedBeforeServing(jobID: "77", state: nil))
        #expect(read(.absent, history(age: day)) == .absent)
        #expect(read(.absent, history(age: 30 * day)) == .absent)
        // A limit that is not known is not taken to have passed, nor is one
        // that is no length of time (Slurm reads zero as no limit), nor one
        // counted from a record dated after now.
        for limit in [nil, 0, -1] as [TimeInterval?] {
            #expect(
                read(.absent, history(age: 30 * day), limit: limit)
                    == .endedBeforeServing(jobID: "77", state: nil))
        }
        #expect(
            read(.absent, history(age: -60))
                == .endedBeforeServing(jobID: "77", state: nil))
        // A job that ended on its own is not excused by its age: the
        // scheduler says how it ended.
        #expect(
            read(ended("FAILED"), history(age: 30 * day))
                == .endedBeforeServing(jobID: "77", state: "FAILED"))

        // A job that is queued or running, and an answer that says nothing
        // of the job, are left as they are.
        for scheduler in [
            ClusterControllerObservation.pending(jobID: "77", reason: "Priority"),
            .running(jobID: "77"), .unknown(reason: "the probe failed"), .notApplicable,
        ] {
            #expect(read(scheduler, history()) == scheduler)
        }
    }

    /// The operation reads the queue and then the history, with the site's
    /// own controller time limit (24 hours here, under a 168-hour cap).
    @Test func theControllerObservationReadsTheHistoryBesideTheQueue() async throws {
        let now = Date(timeIntervalSince1970: 1_000_000)
        func operations(_ lines: [String]) -> ClusterProvisioningOperations {
            ClusterProvisioningOperations(
                shell: RecordingShell([ClusterShellResult(exitCode: 0, lines: lines)]),
                secrets: RecordingSecretStore())
        }
        let young = ClusterControllerHistory(
            jobID: "4242", recordedAt: now.addingTimeInterval(-3_600))
        let old = ClusterControllerHistory(
            jobID: "4242", recordedAt: now.addingTimeInterval(-24 * 3_600))

        #expect(
            await operations(["FAILED|NonZeroExitCode"]).observeController(
                site: site(), configuration: configuration(), recordedJobID: "4242",
                history: young, daemonHostPresent: false, now: now)
                == .endedBeforeServing(jobID: "4242", state: "FAILED"))
        #expect(
            await operations([]).observeController(
                site: site(), configuration: configuration(), recordedJobID: "4242",
                history: young, daemonHostPresent: false, now: now)
                == .endedBeforeServing(jobID: "4242", state: nil))
        #expect(
            await operations([]).observeController(
                site: site(), configuration: configuration(), recordedJobID: "4242",
                history: old, daemonHostPresent: false, now: now) == .absent)
        #expect(
            await operations(["RUNNING|None"]).observeController(
                site: site(), configuration: configuration(), recordedJobID: "4242",
                history: young, daemonHostPresent: true, now: now)
                == .running(jobID: "4242"))
    }

    // MARK: A job ended from outside, soon after it started

    /// The run time is asked for one kind of job only: one the records name,
    /// recorded in full, never seen serving, not stopped from this Mac, and
    /// ended by something outside the job. A job that ended on its own is
    /// already withheld by its state alone, and a job that is still there
    /// has not ended.
    @Test func theRunTimeIsAskedOnlyOfAJobEndedFromOutsideThatNeverServed() {
        typealias Operations = ClusterProvisioningOperations
        let now = Date(timeIntervalSince1970: 1_000_000)
        func history(
            seenServing: Bool = false, stoppedHere: Bool = false, jobID: String = "77",
            seenEnded: String? = nil, inFull: Bool = true
        ) -> ClusterControllerHistory {
            ClusterControllerHistory(
                jobID: jobID, recordedAt: now.addingTimeInterval(-60),
                wasSeenServing: seenServing, wasStoppedHere: stoppedHere,
                lastSeenEndState: seenEnded, isRecordedInFull: inFull)
        }
        func decides(
            _ scheduler: ClusterControllerObservation, _ history: ClusterControllerHistory?,
            recorded: String? = "77"
        ) -> String? {
            Operations.jobWhoseRunTimeDecides(
                scheduler, recordedJobID: recorded, history: history
            ).map { "\($0.jobID) \($0.state)" }
        }
        let fromOutside = Operations.endStates.subtracting(Operations.endedOnItsOwnStates)
        #expect(
            fromOutside
                == ["BOOT_FAIL", "CANCELLED", "DEADLINE", "NODE_FAIL", "PREEMPTED", "TIMEOUT"])
        for state in fromOutside.sorted() {
            // The queue shows the job ended.
            #expect(decides(.failed(jobID: "77", state: state), history()) == "77 \(state)")
            // The queue has forgotten it, and an earlier look saw how it ended.
            #expect(decides(.absent, history(seenEnded: state)) == "77 \(state)")
            // What says that the run time decides nothing.
            let ended = ClusterControllerObservation.failed(jobID: "77", state: state)
            #expect(decides(ended, history(seenServing: true)) == nil, "\(state)")
            #expect(decides(ended, history(stoppedHere: true)) == nil, "\(state)")
            #expect(decides(ended, history(inFull: false)) == nil, "\(state)")
            #expect(decides(ended, nil) == nil, "\(state)")
            #expect(decides(ended, history(), recorded: nil) == nil, "\(state)")
            #expect(decides(ended, history(jobID: "78")) == nil, "\(state)")
            #expect(decides(.failed(jobID: "78", state: state), history()) == nil, "\(state)")
        }
        for state in Operations.endedOnItsOwnStates.sorted() {
            #expect(decides(.failed(jobID: "77", state: state), history()) == nil, "\(state)")
            #expect(decides(.absent, history(seenEnded: state)) == nil, "\(state)")
        }
        // Not in the queue, and nothing recorded of how it ended.
        #expect(decides(.absent, history()) == nil)
        for there: ClusterControllerObservation in [
            .pending(jobID: "77", reason: "Resources"), .running(jobID: "77"),
            .present(jobID: "77", state: "SUSPENDED"),
            .endedBeforeServing(jobID: "77", state: "FAILED"),
            .unknown(reason: "the queue could not be read"), .notApplicable,
        ] {
            #expect(decides(there, history(seenEnded: "CANCELLED")) == nil, "\(there)")
        }
    }

    /// Under five minutes is a job that was ended at startup: it is read as
    /// ended before serving, under the scheduler's own word. Five minutes or
    /// more, and a run time that could not be read, change nothing.
    @Test func aJobThatRanForUnderFiveMinutesIsReadAsEndedBeforeServing() {
        typealias Operations = ClusterProvisioningOperations
        #expect(Operations.shortRunFloor == 300)
        let cancelled = ClusterControllerObservation.failed(jobID: "77", state: "CANCELLED")
        func read(
            _ reading: ClusterControllerRunTime.Reading,
            _ reconciled: ClusterControllerObservation? = nil
        ) -> ClusterControllerObservation {
            Operations.heldBackOverAShortRun(
                reconciled ?? cancelled,
                runTime: ClusterControllerRunTime(
                    jobID: "77", endState: "CANCELLED", reading: reading))
        }
        for seconds in [0, 1, 40, 299] {
            #expect(
                read(.seconds(seconds)) == .endedBeforeServing(jobID: "77", state: "CANCELLED"),
                "\(seconds)")
            // The queue has forgotten the job: the word is the one an
            // earlier look saw.
            #expect(
                read(.seconds(seconds), .absent)
                    == .endedBeforeServing(jobID: "77", state: "CANCELLED"), "\(seconds)")
        }
        for seconds in [300, 301, 86_400] {
            #expect(read(.seconds(seconds)) == cancelled, "\(seconds)")
            #expect(read(.seconds(seconds), .absent) == .absent, "\(seconds)")
        }
        // An answer that was not given is not taken for a short run. Nor is
        // one that is waited for: the planner makes the wait of that.
        #expect(read(.unreadable(reason: "the accounting command exited 1")) == cancelled)
        #expect(read(.unreadable(reason: "no row"), .absent) == .absent)
        #expect(read(.awaited(reason: "no row")) == cancelled)
        #expect(read(.awaited(reason: "no row"), .absent) == .absent)
    }

    /// The accounting is asked for the job's own row and no step's, by the
    /// command the site profile declares.
    @Test func theRunTimeIsAskedOfTheSitesAccountingForTheJobAlone() {
        typealias Operations = ClusterProvisioningOperations
        let argv = Operations.controllerRunTimeArgv(site: site(), jobID: "4242")
        #expect(argv?.last == "sacct -n -X -P -j 4242 -o JobID,State,ElapsedRaw")
        #expect(argv?.contains("login.test") == true)
        func asked(_ command: String) -> String? {
            var renamed = site()
            guard case .slurm(var slurm) = renamed.scheduler else { return nil }
            slurm.commands.accounting = command
            renamed.scheduler = .slurm(slurm)
            return Operations.controllerRunTimeArgv(site: renamed, jobID: "4242")?.last
        }
        // The site's own name for the command is the one that is run, and a
        // path is a name.
        #expect(asked("sacct-wrap") == "sacct-wrap -n -X -P -j 4242 -o JobID,State,ElapsedRaw")
        #expect(asked("/opt/slurm/bin/sacct")?.hasPrefix("/opt/slurm/bin/sacct -n ") == true)
        // A profile that leaves the command empty gets the built-in name.
        #expect(asked("")?.hasPrefix("sacct -n ") == true)
        #expect(asked("  ")?.hasPrefix("sacct -n ") == true)
        // A command that is more than one executable name is not run. Nor is
        // one that begins with `-`, which `ssh` on this Mac would read as an
        // option of its own, or one that names a folder.
        for notOne in [
            "sacct; rm -rf x", "sacct -D", "-sacct", "--help", "$(sacct)", "sacct\nls", ".",
            "bin/..",
        ] {
            #expect(asked(notOne) == nil, "\(notOne)")
        }
        // A job id that is not a number is not asked about.
        for notANumber in ["", "42 ; ls", "4242_1", "4242.batch", "-1", "٤٢"] {
            #expect(
                Operations.controllerRunTimeArgv(site: site(), jobID: notANumber) == nil,
                "\(notANumber)")
        }
    }

    /// Only a row that names the job is read, and only a row whose state is
    /// an end gives a run time. No row, and a row that does not show the job
    /// as ended, are an accounting that is behind the queue. Rows that do
    /// not agree, a row with no whole number of seconds, and a command that
    /// failed are each an answer that could not be read.
    @Test func theAccountingsAnswerIsReadOnlyFromTheJobsOwnRow() {
        typealias Operations = ClusterProvisioningOperations
        typealias Reading = ClusterControllerRunTime.Reading
        func read(_ lines: [String], exit: Int32 = 0) -> Reading {
            Operations.parseControllerRunTime(exitCode: exit, lines: lines, jobID: "4242")
        }
        #expect(read(["4242|CANCELLED|40"]) == .seconds(40))
        #expect(read(["4242|TIMEOUT|86400"]) == .seconds(86_400))
        #expect(read(["4242|NODE_FAIL|0"]) == .seconds(0))
        #expect(read([" 4242 | PREEMPTED | 3600 "]) == .seconds(3_600))
        // The accounting says who cancelled a job, after the word.
        #expect(read(["4242|CANCELLED by 1000|40"]) == .seconds(40))
        #expect(read(["4242|cancelled by 1000|40"]) == .seconds(40))
        // What a login script prints, another job's row, and a step's row are
        // passed over.
        #expect(
            read([
                "Welcome to the cluster", "4241|FAILED|7", "4242.batch|CANCELLED|39",
                "4242|CANCELLED|40", "",
            ]) == .seconds(40))
        // The same row twice is one answer.
        #expect(read(["4242|CANCELLED|40", "4242|CANCELLED by 1000|40"]) == .seconds(40))

        // Behind the queue: no row for the job. An array task's row, a
        // heterogeneous job's, and a step's are not the job's own row, and
        // neither is a row with fewer fields, or more.
        let noRow = Reading.awaited(reason: "the accounting gives no row for the job")
        #expect(read([]) == noRow)
        #expect(read(["Welcome to the cluster"]) == noRow)
        #expect(
            read(["4242_1|CANCELLED|40", "4242+0|CANCELLED|40", "4242.0|CANCELLED|40"])
                == noRow)
        #expect(read(["4242|40", "4242|CANCELLED|40|x", "4242"]) == noRow)
        // Behind the queue: a row that does not show the job as ended. A
        // pending row gives zero for a job that ran, and a running one a
        // figure that still grows, so neither is read as the run time.
        for state in ["PENDING", "RUNNING", "COMPLETING", "REQUEUED", "SUSPENDED"] {
            #expect(
                read(["4242|\(state)|12"])
                    == .awaited(reason: "the accounting shows the job as \(state)"),
                "\(state)")
        }
        #expect(
            read(["4242||12"])
                == .awaited(reason: "the accounting's row for the job gives no state"))
        // The same row twice is one answer here as well: a job that the
        // accounting lists twice as pending is waited for, and not read as
        // rows that disagree, after which a new job could follow at once.
        #expect(
            read(["4242|PENDING|0", "4242|PENDING|0"])
                == .awaited(reason: "the accounting shows the job as PENDING"))
        #expect(
            read(["4242|RUNNING|12", " 4242 | running by 1000 | 12 "])
                == .awaited(reason: "the accounting shows the job as RUNNING"))

        // An answer that could not be read.
        func unreadable(_ reading: Reading) -> String? {
            if case .unreadable(let reason) = reading { return reason }
            return nil
        }
        for notSeconds in ["", "soon", "-5", "4.5", "00:00:40"] {
            #expect(
                unreadable(read(["4242|CANCELLED|\(notSeconds)"]))
                    == "the accounting's row for the job gives no whole number of seconds",
                "\(notSeconds)")
        }
        let disagree = "the accounting gave more than one row for the job, and they do "
            + "not agree"
        #expect(unreadable(read(["4242|CANCELLED|40", "4242|CANCELLED|41"])) == disagree)
        #expect(unreadable(read(["4242|PENDING|0", "4242|PENDING|5"])) == disagree)
        #expect(unreadable(read(["4242|PENDING|0", "4242|RUNNING|0"])) == disagree)
        #expect(
            unreadable(read(["4242|CANCELLED|soon", "4242|CANCELLED|soon"]))
                == "the accounting's row for the job gives no whole number of seconds")
        #expect(unreadable(read(["4242|CANCELLED|40", "4242|RUNNING|41"])) == disagree)
        #expect(unreadable(read(["4242|CANCELLED|40", "4242|CANCELLED|"])) == disagree)
        #expect(unreadable(read(["4242|PENDING|0", "4242|RUNNING|4"])) == disagree)
        #expect(
            unreadable(read(["4242|CANCELLED|40"], exit: 1))
                == "the accounting command exited 1")
    }

    /// An accounting that is behind the queue is waited for, for as long as
    /// the site says its accounting can be behind, counted from when an
    /// invocation first recorded the job as ended. After that the answer is
    /// one that could not be read. Every other reading is left as it was.
    @Test func anAccountingThatIsBehindIsWaitedForOnlyForTheSitesGrace() {
        typealias Operations = ClusterProvisioningOperations
        typealias Reading = ClusterControllerRunTime.Reading
        let now = Date(timeIntervalSince1970: 10_000)
        let behind = Reading.awaited(reason: "the accounting gives no row for the job")
        func settled(
            _ reading: Reading, seenEndedAgo: TimeInterval?, grace: TimeInterval = 600
        ) -> Reading {
            Operations.settled(
                reading, endFirstSeenAt: seenEndedAgo.map { now.addingTimeInterval(-$0) },
                grace: grace, now: now)
        }
        // No invocation has recorded the end yet: the wait starts now.
        #expect(settled(behind, seenEndedAgo: nil) == behind)
        for ago: TimeInterval in [0, 1, 599] {
            #expect(settled(behind, seenEndedAgo: ago) == behind, "\(ago)")
        }
        // A record dated after now (a clock that was set back) is not a
        // wait that has passed.
        #expect(settled(behind, seenEndedAgo: -30) == behind)
        for ago in [600, 86_400] {
            #expect(
                settled(behind, seenEndedAgo: TimeInterval(ago))
                    == .unreadable(
                        reason: "the accounting gives no row for the job, \(ago) seconds "
                            + "after these records first showed the job as ended"),
                "\(ago)")
        }
        // A site that gives its accounting no grace is not waited for.
        for ago: TimeInterval? in [nil, 0, 30] {
            #expect(
                settled(behind, seenEndedAgo: ago, grace: 0)
                    == .unreadable(
                        reason: "the accounting gives no row for the job, and the site "
                            + "profile gives its accounting no time to be behind the "
                            + "queue"))
        }
        // What was read, and what could not be, are left as they were.
        for reading: Reading in [
            .seconds(40), .seconds(0),
            .unreadable(reason: "the accounting command exited 1"),
        ] {
            #expect(settled(reading, seenEndedAgo: 86_400) == reading)
            #expect(settled(reading, seenEndedAgo: nil, grace: 0) == reading)
        }

        // The grace is the site's own figure, and none where the figure is
        // below zero.
        #expect(Operations.accountingGrace(site()) == 600)
        var changed = site()
        guard case .slurm(var slurm) = changed.scheduler else {
            Issue.record("the test site is a Slurm site")
            return
        }
        slurm.accountingVisibilityGraceSeconds = 90
        changed.scheduler = .slurm(slurm)
        #expect(Operations.accountingGrace(changed) == 90)
        slurm.accountingVisibilityGraceSeconds = -5
        changed.scheduler = .slurm(slurm)
        #expect(Operations.accountingGrace(changed) == 0)
    }

    /// The operation reads the queue, and asks the accounting only where the
    /// run time decides. The reading comes back beside the job.
    @Test func theControllerObservationAsksTheAccountingOnlyWhereItDecides() async throws {
        let now = Date(timeIntervalSince1970: 1_000_000)
        let young = ClusterControllerHistory(
            jobID: "4242", recordedAt: now.addingTimeInterval(-3_600))
        func observe(
            _ answers: [ClusterShellResult], history: ClusterControllerHistory? = young,
            asking: Bool = true
        ) async -> (
            controller: ClusterControllerObservation, runTime: ClusterControllerRunTime?,
            calls: [[String]]
        ) {
            let shell = RecordingShell(answers)
            let operations = ClusterProvisioningOperations(
                shell: shell, secrets: RecordingSecretStore())
            let read = await operations.observeControllerAndReason(
                site: site(), configuration: configuration(), recordedJobID: "4242",
                history: history, daemonHostPresent: false, now: now,
                askingTheAccounting: asking)
            return (read.controller, read.runTime, await shell.recordedCalls())
        }
        func queue(_ line: String) -> ClusterShellResult {
            ClusterShellResult(exitCode: 0, lines: [line])
        }
        let forgotten = ClusterShellResult(exitCode: 0, lines: [])
        func accounting(_ lines: [String], exit: Int32 = 0) -> ClusterShellResult {
            ClusterShellResult(exitCode: exit, lines: lines)
        }
        let cancelled = ClusterControllerObservation.failed(jobID: "4242", state: "CANCELLED")
        let atStartup = ClusterControllerObservation.endedBeforeServing(
            jobID: "4242", state: "CANCELLED")

        // Cancelled after forty seconds: ended before serving.
        let short = await observe([
            queue("CANCELLED|None"), accounting(["4242|CANCELLED by 1000|40"]),
        ])
        #expect(short.controller == atStartup)
        #expect(
            short.runTime
                == ClusterControllerRunTime(
                    jobID: "4242", endState: "CANCELLED", reading: .seconds(40)))
        #expect(short.calls.count == 2)
        #expect(short.calls[1].last == "sacct -n -X -P -j 4242 -o JobID,State,ElapsedRaw")

        // Timed out after a day: as the scheduler gave it.
        let long = await observe([
            queue("TIMEOUT|TimeLimit"), accounting(["4242|TIMEOUT|86400"]),
        ])
        #expect(long.controller == .failed(jobID: "4242", state: "TIMEOUT"))
        #expect(long.runTime?.seconds == 86_400)

        // The accounting does not answer: as the scheduler gave it, and the
        // reading says that it was not read.
        let unread = await observe([queue("NODE_FAIL|None"), accounting([], exit: 1)])
        #expect(unread.controller == .failed(jobID: "4242", state: "NODE_FAIL"))
        #expect(
            unread.runTime?.reading
                == .unreadable(reason: "the accounting command exited 1"))

        // The accounting is behind the queue: as the scheduler gave it, and
        // the reading says that the answer is waited for. No invocation has
        // recorded the end, so the wait starts now.
        let behind = await observe([queue("CANCELLED|None"), accounting([])])
        #expect(behind.controller == cancelled)
        #expect(
            behind.runTime?.reading
                == .awaited(reason: "the accounting gives no row for the job"))
        // An invocation recorded the end ten minutes ago, which is the
        // site's grace: the answer is no longer waited for.
        var seenEnded = young
        seenEnded.lastSeenEndState = "CANCELLED"
        seenEnded.endFirstSeenAt = now.addingTimeInterval(-600)
        let late = await observe(
            [queue("CANCELLED|None"), accounting(["4242|RUNNING|12"])], history: seenEnded)
        #expect(late.controller == cancelled)
        #expect(
            late.runTime?.reading
                == .unreadable(
                    reason: "the accounting shows the job as RUNNING, 600 seconds after "
                        + "these records first showed the job as ended"))
        seenEnded.endFirstSeenAt = now.addingTimeInterval(-599)
        let notYet = await observe(
            [forgotten, accounting(["4242|RUNNING|12"])], history: seenEnded)
        #expect(notYet.controller == .absent)
        #expect(notYet.runTime?.isAwaited == true)

        // A run time that an invocation recorded is the job's, and is not
        // asked for again: with the queue showing the job, and after it has
        // forgotten it.
        var recorded = seenEnded
        recorded.recordedRunSeconds = 40
        for answer in [queue("CANCELLED|None"), forgotten] {
            let again = await observe([answer], history: recorded)
            #expect(again.controller == atStartup)
            #expect(again.runTime?.seconds == 40)
            #expect(again.calls.count == 1)
        }
        recorded.recordedRunSeconds = 7_200
        let ranLong = await observe([forgotten], history: recorded)
        #expect(ranLong.controller == .absent)
        #expect(ranLong.runTime?.seconds == 7_200)
        #expect(ranLong.calls.count == 1)

        // A verb that does nothing with the run time does not ask for it. A
        // recorded one is used all the same.
        let unasked = await observe([queue("CANCELLED|None")], asking: false)
        #expect(unasked.controller == cancelled)
        #expect(unasked.runTime == nil)
        #expect(unasked.calls.count == 1)
        recorded.recordedRunSeconds = 40
        let known = await observe([queue("CANCELLED|None")], history: recorded, asking: false)
        #expect(known.controller == atStartup)
        #expect(known.calls.count == 1)

        // A job that ended on its own is withheld by its state, and one that
        // runs has not ended: the accounting is not asked.
        let failed = await observe([queue("FAILED|NonZeroExitCode")])
        #expect(failed.controller == .endedBeforeServing(jobID: "4242", state: "FAILED"))
        #expect(failed.runTime == nil)
        #expect(failed.calls.count == 1)
        let running = await observe([queue("RUNNING|None")])
        #expect(running.runTime == nil)
        #expect(running.calls.count == 1)
        // A job that was seen serving, or stopped from this Mac, is not
        // asked about either.
        for history in [
            ClusterControllerHistory(
                jobID: "4242", recordedAt: young.recordedAt, wasSeenServing: true),
            ClusterControllerHistory(
                jobID: "4242", recordedAt: young.recordedAt, wasStoppedHere: true),
        ] {
            let read = await observe([queue("CANCELLED|None")], history: history)
            #expect(read.controller == cancelled)
            #expect(read.runTime == nil)
            #expect(read.calls.count == 1)
        }
    }

    // MARK: Controller jobs in a row that were never seen serving

    @Test func theControllersInARowThatWereNeverSeenServingAreCounted() {
        typealias Operations = ClusterProvisioningOperations
        let recordedAt = Date(timeIntervalSince1970: 1_000)
        func job(
            _ id: String, served: Bool = false, stopped: Bool = false, inFull: Bool = true
        ) -> ClusterControllerHistory {
            ClusterControllerHistory(
                jobID: id, recordedAt: recordedAt, wasSeenServing: served,
                wasStoppedHere: stopped, isRecordedInFull: inFull)
        }
        func count(
            _ jobs: [ClusterControllerHistory], _ newest: ClusterControllerObservation,
            servingNow: Bool = false
        ) -> Int? {
            Operations.controllersNotSeenServingInARow(
                jobs, newest: newest, servingNow: servingNow)
        }
        let ended = ClusterControllerObservation.endedBeforeServing(jobID: "5", state: "FAILED")

        // No controller job on this site, or none recorded.
        #expect(count([job("5")], .notApplicable) == nil)
        #expect(count([], .absent) == nil)

        // The newest ended, and none before it served.
        #expect(count([job("5")], ended) == 1)
        #expect(count([job("5"), job("4"), job("3")], ended) == 3)
        #expect(count([job("5"), job("4")], .failed(jobID: "5", state: "CANCELLED")) == 2)
        #expect(count([job("5"), job("4")], .absent) == 2)
        // A job that was seen serving ends the row.
        #expect(count([job("5"), job("4"), job("3", served: true), job("2")], ended) == 2)
        #expect(count([job("5", served: true), job("4")], .absent) == 0)
        // So does one about whose life nothing is recorded.
        #expect(count([job("5"), job("4", inFull: false), job("3")], ended) == 1)
        #expect(count([job("5", inFull: false), job("4")], ended) == 0)
        // A job a person stopped from this Mac is passed over.
        #expect(count([job("5"), job("4", stopped: true), job("3")], ended) == 2)
        #expect(count([job("5", stopped: true), job("4")], .absent) == 1)

        // The newest is not counted while it is queued, running, still in
        // the queue, or unread. The ones before it are.
        for there: ClusterControllerObservation in [
            .pending(jobID: "5", reason: "Resources"), .running(jobID: "5"),
            .present(jobID: "5", state: "SUSPENDED"),
            .unknown(reason: "the queue could not be read"),
        ] {
            #expect(count([job("5"), job("4"), job("3")], there) == 2, "\(there)")
            #expect(count([job("5")], there) == 0, "\(there)")
        }
        // A job that is serving now ends the row at once, though the records
        // do not say so yet: they are written after the look.
        #expect(count([job("5"), job("4"), job("3")], .running(jobID: "5"), servingNow: true) == 0)
        // Serving is the job's: a server that answers beside a job that
        // ended is not that job serving.
        #expect(count([job("5"), job("4")], ended, servingNow: true) == 2)
    }

    /// What is said beside the reading of the newest job: the count at two
    /// or more, a run time that is waited for, and one that could not be
    /// read. None of them stops anything: the reading of the job does.
    @Test func theControllerFindingsAreRaisedAsAdvisories() {
        func findings(
            _ count: Int?, _ runTime: ClusterControllerRunTime? = nil
        ) -> [ClusterControllerAdvisory] {
            ClusterObservedState.controllerAdvisories(
                siteID: "test-cluster", notSeenServingInARow: count, runTime: runTime)
        }
        #expect(ClusterObservedState.controllersNotSeenServingAdvisoryFloor == 2)
        #expect(findings(nil).isEmpty)
        #expect(findings(0).isEmpty)
        #expect(findings(1).isEmpty)
        let two = findings(2)
        #expect(two.map(\.code) == ["controllersNotSeenServing"])
        #expect(
            two[0].message.hasPrefix(
                "the last 2 controller jobs this Mac recorded for the site were never "
                    + "seen serving."))
        #expect(
            two[0].message
                == "the last 2 controller jobs this Mac recorded for the site were never "
                + "seen serving. Each one that ran spent an allocation. A job is seen "
                + "serving only by `cluster ensure` or `cluster connect` run on this Mac "
                + "as far as the server, or by `cluster controller adopt` of a job that "
                + "serves, so a job that served while none of them was run is counted "
                + "here")
        #expect(
            two[0].repairAction
                == "Before a controller is started again and again, a person reads what "
                + "the last ones wrote: `steerlab-cli cluster controller logs --site "
                + "test-cluster` reads the newest job these records name, and `--job-id "
                + "<id>` an earlier one.")
        #expect(
            two[0].sentence
                == "controllersNotSeenServing: \(two[0].message). \(two[0].repairAction)")
        #expect(findings(7)[0].message.hasPrefix("the last 7 controller jobs"))

        // A run time that was read raises nothing, short or long.
        let read = ClusterControllerRunTime(
            jobID: "4242", endState: "CANCELLED", reading: .seconds(40))
        #expect(findings(1, read).isEmpty)
        let unread = ClusterControllerRunTime(
            jobID: "4242", endState: "CANCELLED",
            reading: .unreadable(reason: "the accounting command exited 1"))
        let one = findings(1, unread)
        #expect(one.map(\.code) == ["controllerRunTimeUnread"])
        #expect(
            one[0].message
                == "controller job 4242 ended as CANCELLED and was never seen serving, "
                + "and how long it ran could not be read from the site's accounting (the "
                + "accounting command exited 1). So it is not known whether it was ended "
                + "at startup, and it is read as a job that a new one may follow")
        #expect(findings(3, unread).map(\.code)
            == ["controllersNotSeenServing", "controllerRunTimeUnread"])
        // One that the accounting does not show yet is a wait, and says what
        // a repeat does.
        let awaited = ClusterControllerRunTime(
            jobID: "4242", endState: "CANCELLED",
            reading: .awaited(reason: "the accounting gives no row for the job"))
        let waiting = findings(1, awaited)
        #expect(waiting.map(\.code) == ["controllerRunTimeAwaited"])
        #expect(
            waiting[0].message
                == "controller job 4242 ended as CANCELLED and was never seen serving, "
                + "and the site's accounting does not show yet how long it ran (the "
                + "accounting gives no row for the job). How long it ran decides whether "
                + "a new job may follow it, so `cluster ensure` and `cluster connect` "
                + "submit none yet")
        #expect(
            waiting[0].repairAction
                == "Repeat `steerlab-cli cluster ensure --site test-cluster`: it asks "
                + "the accounting again. The wait is counted from the first `ensure`, "
                + "`connect`, or `controller stop` that recorded the job as ended, so a "
                + "verb that only reads does not end it. `steerlab-cli cluster "
                + "controller start --site test-cluster`, which a person types, starts "
                + "a controller without waiting.")

        // The observation carries them among its advisories.
        var observed = ClusterObservedState(siteID: "test-cluster", siteName: "Test Cluster")
        #expect(observed.controllerAdvisories.isEmpty)
        observed.controllersNotSeenServingInARow = 3
        observed.controllerRunTime = unread
        #expect(observed.controllerAdvisories == findings(3, unread))
        for finding in findings(3, unread) {
            #expect(observed.advisories.contains(finding.sentence))
        }
    }

    @Test func aSlurmTimeIsReadInEachOfItsSixForms() {
        // minutes; minutes:seconds; hours:minutes:seconds; days-hours;
        // days-hours:minutes; days-hours:minutes:seconds.
        let forms: [(String, TimeInterval)] = [
            ("90", 5_400), ("90:30", 5_430), ("24:00:00", 86_400), ("2-12", 216_000),
            ("2-12:30", 217_800), ("1-00:00:05", 86_405), (" 01:00:00 ", 3_600),
        ]
        for (text, seconds) in forms {
            #expect(SiteEditorModel.walltimeSeconds(text) == seconds, "\(text)")
        }
        // Digits that are not ASCII are not a Slurm time: the value is not
        // read with those parts left out.
        for notATime in [
            "", "soon", "1-", "-12", "1:2:3:4", "1-2:3:4:5", "12h", "٢٤:00:00", "١-00:00:00",
            "01:٣٠:00",
        ] {
            #expect(SiteEditorModel.walltimeSeconds(notATime) == nil, "\(notATime)")
        }
        // Zero is a value, and Slurm reads it as no limit. What is made of
        // it is the reader's to say (`reconciledController`).
        #expect(SiteEditorModel.walltimeSeconds("0") == 0)
        #expect(SiteEditorModel.walltimeSeconds("00:00:00") == 0)
    }

    /// What one reading of the queue says of a job, for a stop: there to
    /// end, already ending, ended (and how), not shown, or not read. Only
    /// the scheduler's words for an end count as one, and the three that
    /// mean the job ended on its own are among them.
    @Test func aQueueReadingForAStopTellsAJobThatIsThereFromOneThatEnded() {
        typealias Operations = ClusterProvisioningOperations
        // `REVOKED` is a federated job's copy that a sibling cluster took
        // over: the job's work has not ended.
        for state in ["PENDING", "CONFIGURING", "RUNNING", "SUSPENDED", "STOPPED",
            "REQUEUED", "REQUEUE_HOLD", "RESIZING", "SIGNALING", "REVOKED"]
        {
            #expect(
                Operations.queueReading(.state(state, reason: "None")) == .live(state: state),
                "\(state)")
        }
        // A burst buffer's stage-out starts when the job completes, so the
        // job's run is over, as it is for one that is completing.
        for state in ["COMPLETING", "STAGE_OUT"] {
            #expect(
                Operations.queueReading(.state(state, reason: "None"))
                    == .ending(state: state),
                "\(state)")
        }
        for state in ["BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
            "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "TIMEOUT"]
        {
            #expect(
                Operations.queueReading(.state(state, reason: "None")) == .ended(state: state),
                "\(state)")
        }
        #expect(Operations.queueReading(.absent) == .absent)
        #expect(Operations.queueReading(.unavailable) == .unread)
        #expect(Operations.queueReading(.unreadable(line: "Welcome")) == .unread)
        #expect(
            Operations.queueReading(
                .conflicting(first: "COMPLETED|None", second: "RUNNING|None")) == .unread)
        #expect(Operations.endStates.count == 9)
        #expect(Operations.endedOnItsOwnStates.isSubset(of: Operations.endStates))
        #expect(Operations.endStates.isDisjoint(with: Operations.endingStates))
        #expect(!Operations.endStates.contains("REVOKED"))
    }

    /// The queue's reason word as an answer carries it: `None`, which is
    /// the queue's word for no reason, and an empty column are not carried.
    @Test func theQueuesWordForNoReasonIsNotCarried() {
        typealias Operations = ClusterProvisioningOperations
        #expect(Operations.carriedReason("NonZeroExitCode") == "NonZeroExitCode")
        #expect(Operations.carriedReason(" TimeLimit ") == "TimeLimit")
        #expect(Operations.carriedReason("None") == nil)
        #expect(Operations.carriedReason("none") == nil)
        #expect(Operations.carriedReason("") == nil)
        #expect(Operations.carriedReason("  ") == nil)
        // A reason of several words is carried whole.
        #expect(
            Operations.carriedReason("ReqNodeNotAvail, Reserved for maintenance")
                == "ReqNodeNotAvail, Reserved for maintenance")
    }

    /// Which readings are left unjudged for a job that was recorded less
    /// than a minute ago: only a queue that does not show the job, and only
    /// where nothing recorded says how the job ended or that it was stopped.
    @Test func onlyAQueueThatDoesNotShowANewJobIsLeftUnjudged() {
        typealias Operations = ClusterProvisioningOperations
        let recordedAt = Date(timeIntervalSince1970: 1_000)
        let now = recordedAt.addingTimeInterval(20)
        let fresh = ClusterControllerHistory(jobID: "7", recordedAt: recordedAt)
        func isUnknown(_ observation: ClusterControllerObservation) -> Bool {
            if case .unknown = observation { return true }
            return false
        }
        #expect(isUnknown(Operations.leavingANewJobUnjudged(.absent, history: fresh, now: now)))
        #expect(
            isUnknown(
                Operations.leavingANewJobUnjudged(
                    .endedBeforeServing(jobID: "7", state: nil), history: fresh, now: now)))
        // What the queue shows of the job is what it is.
        for shown: ClusterControllerObservation in [
            .pending(jobID: "7", reason: "Resources"), .running(jobID: "7"),
            .present(jobID: "7", state: "SUSPENDED"), .failed(jobID: "7", state: "TIMEOUT"),
            .endedBeforeServing(jobID: "7", state: "FAILED"), .notApplicable,
        ] {
            #expect(
                Operations.leavingANewJobUnjudged(shown, history: fresh, now: now) == shown)
        }
        // At the minute, and after it, the queue is believed.
        let atTheMinute = recordedAt.addingTimeInterval(Operations.newJobQueueGrace)
        #expect(
            Operations.leavingANewJobUnjudged(.absent, history: fresh, now: atTheMinute)
                == .absent)
        // A job that was stopped here, or seen ended, is not waited for, and
        // neither is one the records do not name.
        var stopped = fresh
        stopped.wasStoppedHere = true
        #expect(Operations.leavingANewJobUnjudged(.absent, history: stopped, now: now) == .absent)
        var ended = fresh
        ended.lastSeenEndState = "CANCELLED"
        #expect(Operations.leavingANewJobUnjudged(.absent, history: ended, now: now) == .absent)
        #expect(Operations.leavingANewJobUnjudged(.absent, history: nil, now: now) == .absent)
        // A record dated after the reading is not counted from.
        #expect(
            Operations.leavingANewJobUnjudged(
                .absent, history: fresh, now: recordedAt.addingTimeInterval(-5)) == .absent)
    }

    /// A site with no controller job has no queue to read for one, and the
    /// reading runs no command. One that has a controller job runs one.
    @Test func aSiteWithNoControllerJobHasNoQueueReading() async {
        let shell = RecordingShell([ClusterShellResult(exitCode: 0, lines: ["RUNNING|None"])])
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore())
        var other = site()
        other.topology = .loginDaemon
        #expect(
            await operations.controllerQueueReading(
                site: other, configuration: configuration(), jobID: "4242")
                == .notApplicable)
        #expect(await shell.callCount() == 0)
        #expect(
            await operations.controllerQueueReading(
                site: site(), configuration: configuration(), jobID: "4242")
                == .live(state: "RUNNING"))
        #expect(await shell.callCount() == 1)
    }

    /// The limit is the `--time` the controller's header is rendered with.
    @Test func theControllerTimeLimitIsTheOneItsHeaderCarries() {
        func profile(
            cap: Int?, declared: String? = nil, extras: [String] = []
        ) -> ClusterSiteProfile {
            ClusterSiteProfile(
                name: "Test Cluster",
                transport: .ssh(
                    host: "login.test", proxyJump: nil, remotePort: 8080,
                    vpnExpected: false),
                topology: .daemonInJob,
                scheduler: .slurm(
                    ClusterSiteProfile.SlurmSiteData(
                        partitions: [.init(name: "batch", maxWalltimeHours: cap)],
                        defaultPartition: "batch",
                        controllerJob: .init(walltime: declared, extraSbatch: extras))))
        }
        func header(_ profile: ClusterSiteProfile) -> String? {
            ClusterEnvironmentRenderer.renderSchedulerHeaders(profile, jobClass: .controller)
                .first { $0.hasPrefix("#SBATCH --time=") }
        }
        /// The limit with these extra options for the controller's class,
        /// under a profile whose header carries twenty-four hours.
        func limit(_ extras: [String]) -> TimeInterval? {
            ClusterEnvironmentRenderer.controllerTimeLimit(profile(cap: 168, extras: extras))
        }
        // Twenty-four hours under a longer cap, the cap where it is shorter,
        // and the profile's own value where it declares one.
        #expect(ClusterEnvironmentRenderer.controllerTimeLimit(profile(cap: 168)) == 86_400)
        #expect(header(profile(cap: 168)) == "#SBATCH --time=24:00:00")
        #expect(ClusterEnvironmentRenderer.controllerTimeLimit(profile(cap: 12)) == 43_200)
        #expect(header(profile(cap: 12)) == "#SBATCH --time=12:00:00")
        let declared = profile(cap: 168, declared: "3-00:00:00")
        #expect(ClusterEnvironmentRenderer.controllerTimeLimit(declared) == 259_200)
        #expect(header(declared) == "#SBATCH --time=3-00:00:00")
        // A value that is not a Slurm time gives no limit.
        #expect(
            ClusterEnvironmentRenderer.controllerTimeLimit(
                profile(cap: 168, declared: "a long while")) == nil)

        // The class's own extra options come after the header's `--time` in
        // the script, and `sbatch` takes the last value. A `--time` among
        // them is the job's limit, in each form `sbatch` reads.
        let lines = ClusterEnvironmentRenderer.renderSchedulerHeaders(
            profile(cap: 168, extras: ["--time=2:00:00"]), jobClass: .controller)
        #expect(
            lines.filter { $0.contains("--time") }
                == ["#SBATCH --time=24:00:00", "#SBATCH --time=2:00:00"])
        #expect(limit(["--time=2:00:00"]) == 7_200)
        #expect(limit(["--exclusive", "-t 90"]) == 5_400)
        #expect(limit(["--time 1-0"]) == 86_400)
        #expect(limit(["-t30"]) == 1_800)
        #expect(limit(["--mem=4G --time=\"3:00:00\""]) == 10_800)
        // The last one counts, within a line and across lines.
        #expect(limit(["--time=1:00:00 -t 10", "--time=45"]) == 2_700)
        // Another option whose name begins the same way is not the limit,
        // and neither is an option with no value.
        #expect(limit(["--time-min=10"]) == 86_400)
        #expect(limit(["--exclusive", "--time"]) == 86_400)
        #expect(limit([]) == 86_400)
        // A value that is not a length of time (no limit at all, say) gives
        // no limit, and the header's is not used in its place.
        #expect(limit(["--time=UNLIMITED"]) == nil)
        #expect(limit(["--time=0"]) == 0)
    }

    @Test func hostRecordClassificationNeverTrustsAStaleFile() {
        typealias Operations = ClusterProvisioningOperations
        #expect(
            Operations.classifyDaemonHost(host: nil, controller: .running(jobID: "1"))
                == .absent)
        #expect(
            Operations.classifyDaemonHost(host: "c4-12", controller: .running(jobID: "1"))
                == .current(host: "c4-12"))
        for controller: ClusterControllerObservation in [
            .absent, .pending(jobID: "1", reason: "Resources"),
            .present(jobID: "1", state: "SUSPENDED"),
            .failed(jobID: "1", state: "TIMEOUT"), .unknown(reason: "probe failed"),
            .endedBeforeServing(jobID: "1", state: "FAILED"),
            .endedBeforeServing(jobID: "1", state: nil),
        ] {
            guard case .stale = Operations.classifyDaemonHost(
                host: "c4-12", controller: controller)
            else {
                Issue.record("host record must be stale for controller \(controller)")
                continue
            }
        }
    }

    // MARK: Token import

    @Test func theImportedTokenGoesToTheSecretStoreAndNowhereElse() async throws {
        let secret = "sk-do-not-leak-1234567890"
        let secrets = RecordingSecretStore()
        let shell = RecordingShell([ClusterShellResult(exitCode: 0, lines: [secret])])
        let operations = ClusterProvisioningOperations(shell: shell, secrets: secrets)
        let outcome = await operations.importRemoteToken(
            site: site(), tokenKey: "login.test:8080")
        #expect(outcome == .imported)
        #expect(secrets.snapshot["login.test:8080"] == secret)
        // The value is in NO argv (argv is visible to `ps` on both hosts) and
        // in no returned description.
        for argv in await shell.recordedCalls() {
            #expect(!argv.joined(separator: " ").contains(secret))
        }
        #expect(!"\(outcome)".contains(secret))

        // An already-present token is not re-read at all.
        let second = await operations.importRemoteToken(
            site: site(), tokenKey: "login.test:8080")
        #expect(second == .alreadyPresent)
        #expect(await shell.callCount() == 1)
    }

    @Test func anUnreadableTokenReportsWhyWithoutInventingOne() async throws {
        let secrets = RecordingSecretStore()
        let operations = ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 1)]), secrets: secrets)
        let outcome = await operations.importRemoteToken(
            site: site(), tokenKey: "login.test:8080")
        guard case .unavailable(let reason) = outcome else {
            Issue.record("expected .unavailable, got \(outcome)")
            return
        }
        #expect(reason.contains("~/.steerlab-token"))
        #expect(secrets.snapshot.isEmpty)
    }

    // MARK: Configuration problems

    @Test func anUnusableSiteIsRefusedBeforeAnyProbe() {
        var blankHost = site()
        blankHost.transport = .ssh(
            host: "  ", proxyJump: nil, remotePort: 8080, vpnExpected: false)
        let problems = ClusterLifecycleInspector.configurationProblems(
            site: blankHost, configuration: configuration())
        #expect(problems.contains { $0.contains("no SSH host") })

        var noScheduler = site()
        noScheduler.scheduler = .none
        #expect(
            ClusterLifecycleInspector.configurationProblems(
                site: noScheduler, configuration: configuration())
                .contains { $0.contains("no Slurm scheduler") })

        // The healthy site has nothing to complain about.
        #expect(
            ClusterLifecycleInspector.configurationProblems(
                site: site(), configuration: configuration()).isEmpty)
    }

    // MARK: ControlMaster — `-O check` alone is not proof of life

    @Test func aZombieMasterThatPassesCheckButRunsNothingReadsUnresponsive() async {
        // Observed live 2026-08-12: a master that survives a network change
        // answers `-O check` from its local socket while every real command
        // fails. First answer: the check. Second: the `true` probe.
        let shell = RecordingShell([
            ClusterShellResult(exitCode: 0),
            ClusterShellResult(exitCode: 255, lines: ["Connection timed out"]),
        ])
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore())
        #expect(await operations.checkControlMaster(site: site()) == .unresponsive)
        // The second command was a REAL one through the master, cheap and
        // bounded, not another `-O` control query.
        let calls = await shell.recordedCalls()
        #expect(calls.count == 2)
        #expect(Array(calls[1].suffix(2)) == ["login.test", "true"])
        #expect(calls[1].contains("ConnectTimeout=5"))
    }

    @Test func aMasterThatChecksAndRunsCommandsReadsAlive() async {
        let shell = RecordingShell([
            ClusterShellResult(exitCode: 0),
            ClusterShellResult(exitCode: 0),
        ])
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore())
        #expect(await operations.checkControlMaster(site: site()) == .alive)

        // A failed `-O check` never reaches the command probe: one call only,
        // and the wedged-socket classification is preserved.
        let wedged = RecordingShell([
            ClusterShellResult(
                exitCode: 255, lines: ["Control socket connect: refused"])
        ])
        let wedgedOperations = ClusterProvisioningOperations(
            shell: wedged, secrets: RecordingSecretStore())
        #expect(
            await wedgedOperations.checkControlMaster(site: site()) == .unresponsive)
        #expect(await wedged.callCount() == 1)
    }

    // MARK: Forward identity (§7.7)

    @Test func forwardIdentityIsSiteRemoteTargetAndPortTogether() {
        let identity = SSHClusterTunnelController.forwardIdentity(
            site: site(), targetHost: "c4-12", localPort: 8712)
        #expect(identity == "ssh://login.test/c4-12:8080->127.0.0.1:8712")
        // A different node, remote port, or local port is a DIFFERENT forward.
        #expect(
            SSHClusterTunnelController.forwardIdentity(
                site: site(), targetHost: "c4-13", localPort: 8712) != identity)
        #expect(
            SSHClusterTunnelController.forwardIdentity(
                site: site(), targetHost: "c4-12", localPort: 8713) != identity)
        #expect(
            SSHClusterTunnelController.forwardIdentity(
                site: .gpuWorkstation, targetHost: "c4-12", localPort: 8712) == nil)
    }

    // MARK: The deploy repairs the rendered controller script (§1, 2026-08-20)

    /// The gap the field report named: `cluster push` rsyncs the controller-job
    /// TEMPLATE and leaves last week's RENDERED child of it in the metadata
    /// root, where the operator's standing `sbatch` ritual finds it. A deploy
    /// is a flow that may write, so it repairs rather than reporting.
    @Test func pushReRendersAStaleControllerScriptAgainstTheTemplateItJustShipped() async {
        let digest = String(repeating: "a", count: 64)
        let shell = RecordingShell([
            ClusterShellResult(exitCode: 0),                       // rsync
            ClusterShellResult(                                    // staleness probe
                exitCode: 0,
                lines: [
                    "rendered-exists: yes",
                    "rendered-stamp: sha256=\(String(repeating: "b", count: 64)) "
                        + "renderedAt=2026-08-17T04:00:00Z",
                    "rendered-chain: template-\(String(repeating: "b", count: 64))",
                    "template-sha256: \(digest)",
                ]),
            ClusterShellResult(exitCode: 0, lines: ["/home/me/envs/steerlab"]),  // prefix
            ClusterShellResult(                                    // the re-render
                exitCode: 0,
                lines: ["template=controller-job.sbatch.template sha256=\(digest)"]),
        ])
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore())
        let outcome = await operations.push(
            site: site(), configuration: configuration())
        #expect(outcome.succeeded)
        #expect(outcome.message.contains("re-rendered"))
        #expect(outcome.message.contains("bbbbbbbbbbbb"))
        let calls = await shell.recordedCalls()
        #expect(calls.count == 4)
        // The LAST call is the render, and it submits nothing: a deploy must
        // never queue a controller as a side effect.
        let render = calls.last?.last ?? ""
        #expect(render.contains("> ~/.steerlab/controller-job.sbatch"))
        #expect(!render.contains("&& sbatch "))
    }

    @Test func pushLeavesACurrentControllerScriptAlone() async {
        let digest = String(repeating: "c", count: 64)
        let shell = RecordingShell([
            ClusterShellResult(exitCode: 0),
            ClusterShellResult(
                exitCode: 0,
                lines: [
                    "rendered-exists: yes",
                    "rendered-stamp: sha256=\(digest) renderedAt=2026-08-20T09:00:00Z",
                    "rendered-chain: template-\(digest)",
                    "template-sha256: \(digest)",
                ]),
        ])
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore())
        let outcome = await operations.push(
            site: site(), configuration: configuration())
        #expect(outcome.succeeded)
        #expect(!outcome.message.contains("re-rendered"))
        #expect(await shell.callCount() == 2)
    }

    /// An unreadable probe never triggers a blind re-render, and never fails
    /// the deploy — but it does say the exact command, because silence is the
    /// failure mode this whole change exists to end.
    @Test func pushWarnsRatherThanGuessingWhenTheScriptCannotBeChecked() async {
        let shell = RecordingShell([
            ClusterShellResult(exitCode: 0),
            ClusterShellResult(exitCode: 255),
        ])
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore())
        let outcome = await operations.push(
            site: site(), configuration: configuration())
        #expect(outcome.succeeded)
        #expect(outcome.message.contains("could not be checked"))
        #expect(outcome.message.contains("--render-only"))
        #expect(await shell.callCount() == 2)
    }

    /// A login-daemon site has no controller script at all — the deploy must
    /// not grow a remote round-trip for a topology that cannot use it.
    @Test func pushProbesNothingExtraOnALoginDaemonSite() async {
        var loginSite = site()
        loginSite.topology = .loginDaemon
        let shell = RecordingShell([ClusterShellResult(exitCode: 0)])
        let operations = ClusterProvisioningOperations(
            shell: shell, secrets: RecordingSecretStore())
        let outcome = await operations.push(
            site: loginSite, configuration: configuration())
        #expect(outcome.succeeded)
        #expect(await shell.callCount() == 1)
    }

    // MARK: A failed command's message says what the command said
    //
    // "rsync exited 23", with a question about the ControlMaster, gives an
    // exit code and a guess, and leaves out the one thing rsync said for
    // itself.
    // Each of these messages keeps its words and adds the last line of the
    // command's output that says anything. Where the exit code is ssh's own
    // (255), it also says that the session was lost.

    @Test func theWordsOfAFailedCommandAreTheLastLineItPrinted() {
        // Trimmed, the last line that says anything, and nil for none.
        #expect(ClusterCommandWords.lastLine(of: ["first", "  second  ", "", "   "]) == "second")
        #expect(ClusterCommandWords.lastLine(of: []) == nil)
        #expect(ClusterCommandWords.lastLine(of: ["", "  "]) == nil)
        // A long line is cut to a length a person can read.
        let long = String(repeating: "x", count: 300)
        #expect(
            ClusterCommandWords.lastLine(of: [long])
                == String(repeating: "x", count: 240) + "…")
        // A sentence is added after a full stop, and one is supplied where
        // the message has none.
        #expect(ClusterCommandWords.appending("B.", to: "a, is it?") == "a, is it? B.")
        #expect(ClusterCommandWords.appending("B.", to: "a (exit 1)") == "a (exit 1). B.")
        #expect(ClusterCommandWords.appending("B.", to: "a.") == "a. B.")
        // Nothing printed: the message is as it was.
        #expect(
            ClusterCommandWords.describing("x exited 2", exitCode: 2, lines: ["", " "])
                == "x exited 2")
        // Only 255 is ssh's own.
        #expect(ClusterCommandWords.sessionWasLost(255))
        #expect(!ClusterCommandWords.sessionWasLost(1))
        #expect(!ClusterCommandWords.sessionWasLost(0))
        #expect(
            ClusterCommandWords.describing("x exited 255", exitCode: 255, lines: [])
                == "x exited 255. The SSH session to the site was lost, most likely: 255 is the exit "
                + "code ssh gives for a failure of its own.")
    }

    /// A line with the shape of a credential is not quoted: a message goes
    /// into an envelope, a record, and a log. That it was left out is said.
    @Test func aLastLineThatLooksLikeACredentialIsNotQuoted() {
        let withURL = ClusterCommandWords.describing(
            "bootstrap exited 1", exitCode: 1,
            lines: [
                "ERROR: no matching distribution",
                "Looking in indexes: https://someone:hunter2hunter2@pypi.example.edu/simple",
            ])
        #expect(
            withURL
                == "bootstrap exited 1. Its last line of output is not quoted, because "
                + "it has the shape of a credential.")
        #expect(!withURL.contains("hunter2"))
        let withAssignment = ClusterCommandWords.describing(
            "bootstrap exited 1", exitCode: 1, lines: ["export HF_TOKEN=abc123"])
        #expect(!withAssignment.contains("abc123"))
        #expect(withAssignment.hasSuffix("it has the shape of a credential."))
        // The test is made on the whole line, before it is cut to the length
        // a message quotes: a token the cut would divide is not quoted in part.
        let token = String(repeating: "0123456789abcdef", count: 4)
        let long = String(repeating: "x ", count: 112) + token
        #expect(long.count > ClusterCommandWords.quotedLineLimit)
        let divided = ClusterCommandWords.describing(
            "bootstrap exited 1", exitCode: 1, lines: [long])
        #expect(!divided.contains("0123456789abcdef"))
        #expect(divided.hasSuffix("it has the shape of a credential."))
        // A long line with nothing of that shape is still quoted, cut.
        let plain = String(repeating: "word ", count: 80)
        let quoted = ClusterCommandWords.describing(
            "bootstrap exited 1", exitCode: 1, lines: [plain])
        #expect(quoted.hasPrefix("bootstrap exited 1. Its output ended: word word"))
        #expect(quoted.hasSuffix("…"))
    }

    @Test func aFailedPushSaysWhatRsyncSaid() async {
        func push(_ result: ClusterShellResult) async -> ClusterOperationOutcome {
            await ClusterProvisioningOperations(
                shell: RecordingShell([result]), secrets: RecordingSecretStore()
            ).push(site: site(), configuration: configuration())
        }
        let refused = await push(
            ClusterShellResult(
                exitCode: 23,
                lines: [
                    "rsync: [receiver] mkdir \"/scratch/me/steerlab\" failed: "
                        + "Permission denied (13)",
                    "rsync error: error in file IO (code 11) at main.c(791) [Receiver=3.2.7]",
                    "",
                ]))
        #expect(!refused.succeeded)
        #expect(refused.exitCode == 23)
        #expect(refused.failureCode == nil)
        #expect(
            refused.message
                == "rsync exited 23 — is the ControlMaster still alive? Its output ended: "
                + "rsync error: error in file IO (code 11) at main.c(791) [Receiver=3.2.7]")

        // Nothing printed: the words are as they were.
        let silent = await push(ClusterShellResult(exitCode: 12))
        #expect(silent.message == "rsync exited 12 — is the ControlMaster still alive?")

        // ssh's own exit code: the session was lost, and that is said.
        let lost = await push(
            ClusterShellResult(
                exitCode: 255,
                lines: ["rsync error: unexplained error (code 255) at io.c(232) [sender=3.2.7]"]))
        #expect(lost.exitCode == 255)
        #expect(
            lost.message
                == "rsync exited 255 — is the ControlMaster still alive? The SSH session "
                + "to the site was lost, most likely: 255 is the exit code ssh gives for a failure of its own. Its output ended: rsync "
                + "error: unexplained error (code 255) at io.c(232) [sender=3.2.7]")
    }

    @Test func aFailedControllerCommandSaysWhatTheSchedulerSaid() async {
        // The submission.
        let start = await ClusterProvisioningOperations(
            shell: RecordingShell([
                ClusterShellResult(
                    exitCode: 1,
                    lines: [
                        "sbatch: error: invalid partition specified: batch",
                        "sbatch: error: Batch job submission failed: Invalid partition "
                            + "name specified",
                    ])
            ]),
            secrets: RecordingSecretStore()
        ).controllerStart(
            site: site(), configuration: configuration(),
            envFile: "~/steerlab-cluster.env", prefix: nil)
        #expect(!start.outcome.succeeded)
        #expect(start.jobID == nil)
        #expect(start.outcome.failureCode == nil)
        #expect(
            start.outcome.message
                == "sbatch did not report a job id (exit 1) — check "
                + "partition/walltime/account for this site. Its output ended: sbatch: "
                + "error: Batch job submission failed: Invalid partition name specified")

        // A submission that exited 0 and printed no job id says what it did print.
        let quiet = await ClusterProvisioningOperations(
            shell: RecordingShell([
                ClusterShellResult(exitCode: 0, lines: ["Submitted to the debug queue"])
            ]),
            secrets: RecordingSecretStore()
        ).controllerStart(
            site: site(), configuration: configuration(),
            envFile: "~/steerlab-cluster.env", prefix: nil)
        #expect(
            quiet.outcome.message
                == "sbatch did not report a job id (exit 0) — check "
                + "partition/walltime/account for this site. Its output ended: Submitted "
                + "to the debug queue")

        // The cancellation.
        let stop = await ClusterProvisioningOperations(
            shell: RecordingShell([
                ClusterShellResult(
                    exitCode: 1,
                    lines: ["scancel: error: Kill job error on job id 4242: Invalid job id specified"])
            ]),
            secrets: RecordingSecretStore()
        ).controllerStop(site: site(), jobID: "4242")
        #expect(!stop.succeeded)
        #expect(stop.exitCode == 1)
        #expect(
            stop.message
                == "scancel exited 1 — the job may already be gone. Its output ended: "
                + "scancel: error: Kill job error on job id 4242: Invalid job id specified")

        // The render alone.
        let render = await ClusterProvisioningOperations(
            shell: RecordingShell([
                ClusterShellResult(
                    exitCode: 1,
                    lines: ["tail: cannot open 'controller-job.sbatch.template' for reading"])
            ]),
            secrets: RecordingSecretStore()
        ).controllerRender(
            site: site(), configuration: configuration(),
            envFile: "~/steerlab-cluster.env", prefix: nil)
        #expect(!render.succeeded)
        #expect(
            render.message
                == "the controller script could not be re-rendered (exit 1) — is the "
                + "template deployed and the ControlMaster alive? Its output ended: tail: "
                + "cannot open 'controller-job.sbatch.template' for reading")

        // ssh's own exit code, on each.
        let lostStop = await ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 255)]),
            secrets: RecordingSecretStore()
        ).controllerStop(site: site(), jobID: "4242")
        #expect(
            lostStop.message
                == "scancel exited 255 — the job may already be gone. The SSH session to "
                + "the site was lost, most likely: 255 is the exit code ssh gives for a failure of its own.")
    }

    @Test func aFailedDryRunSaysHowItsOutputEnded() async {
        // No report at all: the last line is what the shell said.
        let unreported = await ClusterProvisioningOperations(
            shell: RecordingShell([
                ClusterShellResult(
                    exitCode: 127,
                    lines: ["bash: Server/scripts/bootstrap.sh: No such file or directory", ""])
            ]),
            secrets: RecordingSecretStore()
        ).bootstrapPlan(site: site(), configuration: materializing())
        #expect(!unreported.outcome.succeeded)
        #expect(unreported.planHash == nil)
        #expect(unreported.outcome.failureCode == nil)
        #expect(
            unreported.outcome.message
                == "dry run produced no machine-readable plan (exit 127). Its output "
                + "ended: bash: Server/scripts/bootstrap.sh: No such file or directory")

        // A report and an error: the script's report line is parsed, and is
        // not what is quoted.
        let reported = await ClusterProvisioningOperations(
            shell: RecordingShell([
                ClusterShellResult(
                    exitCode: 1,
                    lines: [
                        "bootstrap.sh plan (dry run — nothing executed):",
                        "[condaDetect] no conda on the login shell's PATH",
                        #"{"ok":false,"steps":{"condaDetect":"failed"},"envFile":"/e","prefix":"/p"}"#,
                    ])
            ]),
            secrets: RecordingSecretStore()
        ).bootstrapPlan(site: site(), configuration: materializing())
        #expect(!reported.outcome.succeeded)
        #expect(
            reported.outcome.message
                == "dry run exited 1. Its output ended: [condaDetect] no conda on the "
                + "login shell's PATH")
    }

    @Test func aFailedBootstrapCommandSaysHowItsOutputEnded() async throws {
        // On the SSH host: the push of the render, then the run, which ends
        // without a report.
        let hostShell = RecordingShell([
            ClusterShellResult(exitCode: 0),
            ClusterShellResult(
                exitCode: 2, lines: ["bootstrap.sh: line 40: conda: command not found"]),
        ])
        let hostHash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: onSSHHost()))
        let onHost = try await pollingOperations(shell: hostShell).bootstrapApply(
            site: site(), configuration: onSSHHost(), reviewedPlanHash: hostHash)
        #expect(!onHost.outcome.succeeded)
        #expect(onHost.outcome.exitCode == 2)
        #expect(
            onHost.outcome.message
                == "bootstrap exited 2. Its output ended: bootstrap.sh: line 40: conda: "
                + "command not found")

        // A run that names the step that failed says that, and no more.
        let namedShell = RecordingShell([
            ClusterShellResult(exitCode: 0),
            ClusterShellResult(
                exitCode: 1,
                lines: [
                    "pip: no matching distribution",
                    #"{"ok":false,"steps":{"pipInstall":"failed"},"envFile":"/e","prefix":"/p"}"#,
                ]),
        ])
        let named = try await pollingOperations(shell: namedShell).bootstrapApply(
            site: site(), configuration: onSSHHost(), reviewedPlanHash: hostHash)
        #expect(named.outcome.message == "bootstrap step(s) failed: pipInstall")

        // The submission of a scheduler job.
        let submitShell = RecordingShell([
            ClusterShellResult(
                exitCode: 1, lines: ["sbatch: error: invalid partition specified: batch"])
        ])
        let jobHash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: legacyConfiguration()))
        let submitted = try await pollingOperations(shell: submitShell).bootstrapApply(
            site: site(), configuration: legacyConfiguration(), reviewedPlanHash: jobHash)
        #expect(!submitted.outcome.succeeded)
        #expect(submitted.jobID == nil)
        #expect(
            submitted.outcome.message
                == "bootstrap submission exited 1. Its output ended: sbatch: error: "
                + "invalid partition specified: batch")

        // The push of the rendered environment file.
        let pushShell = RecordingShell([
            ClusterShellResult(exitCode: 1, lines: ["bash: line 1: cannot create: Permission denied"])
        ])
        let renderHash = try #require(
            ClusterProvisioningOperations.bootstrapPlanHash(
                site: site(), configuration: materializing()))
        let unpushed = try await pollingOperations(shell: pushShell).bootstrapApply(
            site: site(), configuration: materializing(), reviewedPlanHash: renderHash)
        #expect(!unpushed.outcome.succeeded)
        #expect(unpushed.outcome.message.hasPrefix("could not push the rendered environment to "))
        #expect(
            unpushed.outcome.message.hasSuffix(
                "(exit 1) — nothing was submitted. Its output ended: bash: line 1: cannot "
                    + "create: Permission denied"))

        // A session lost at the submission: ssh's own exit code.
        let lostShell = RecordingShell([ClusterShellResult(exitCode: 255)])
        let lost = try await pollingOperations(shell: lostShell).bootstrapApply(
            site: site(), configuration: legacyConfiguration(), reviewedPlanHash: jobHash)
        #expect(lost.outcome.exitCode == 255)
        #expect(
            lost.outcome.message
                == "bootstrap submission exited 255. The SSH session to the site was "
                + "lost, most likely: 255 is the exit code ssh gives for a failure of its own.")
    }

    /// A token that was read and that the secret store did not take is not a
    /// token that is not there yet: the two have different outcomes, and
    /// neither carries the token or a line of the command's output.
    @Test func aTokenThatWasReadAndNotStoredIsNotOneThatIsNotThereYet() async {
        final class RefusingStore: ClusterSecretStore, @unchecked Sendable {
            struct Locked: LocalizedError {
                var errorDescription: String? { "the keychain is locked" }
            }
            func token(forKey key: String) -> String? { nil }
            func hasToken(forKey key: String) -> Bool { false }
            func store(_ token: String, forKey key: String) throws { throw Locked() }
            func removeToken(forKey key: String) {}
        }
        let secret = "sk-OPERATIONS-SECRET-never-quote-31"
        let notStored = await ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 0, lines: [secret])]),
            secrets: RefusingStore()
        ).importRemoteToken(site: site(), tokenKey: "login.test:8080")
        #expect(
            notStored
                == .notStored(
                    reason: "the token could not be saved to the Keychain (the keychain "
                        + "is locked)"))
        #expect(!notStored.succeeded)

        // The read failed, and what the command printed is not quoted: it
        // could be the token.
        let unread = await ClusterProvisioningOperations(
            shell: RecordingShell([ClusterShellResult(exitCode: 1, lines: [secret])]),
            secrets: RecordingSecretStore()
        ).importRemoteToken(site: site(), tokenKey: "login.test:8080")
        #expect(
            unread
                == .unavailable(
                    reason: "could not read ~/.steerlab-token — complete authentication, "
                        + "then retry"))
    }

}
