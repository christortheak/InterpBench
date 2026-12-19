"""Every answer ``steerlab run`` gives says what became of the job.

A held merge ended the command with exit 11 and ``changed: false``, after
the study had been packaged, uploaded, and submitted (external review
2026-12-18, R7). An agent that reads ``changed`` to decide whether a repeat
is safe was told the command had done nothing.

``changed`` now covers what the command did here and on the runner: it is
true once any stage that writes has finished, and when a submission's
answer was lost. ``result.wrote`` names those stages. ``result.submission``
says what became of the job, and is what a caller decides a repeat from:
``submitted``, ``alreadySubmitted``, ``notSubmitted``, ``refused``, or
``unknown``. Only ``notSubmitted`` says a repeat creates the first job, so
it is never said of a submission the runner was sent.

The fake runner is ``test_run_orchestration``'s.
"""
import json

import pytest

from steerlab_server import client_cli
from steerlab_server.client import runner as runner_api

import test_a_held_merge_ends_the_run_on_a_question_not_a_failure as hold
import test_run_orchestration as machine
from test_a_held_merge_ends_the_run_on_a_question_not_a_failure import (  # noqa: F401
    waiting)
from test_run_orchestration import (  # noqa: F401 - fixtures used by name
    _isolated_environment, evidence_archive, script, workspace)

STUDY, RUNNER_URL, JOB = machine.STUDY_NAME, machine.RUNNER_URL, hold.JOB


def test_a_hold_after_a_submission_says_the_job_was_submitted(workspace, waiting, capsys):
    code, document, _ = machine._run(hold.SPLIT, capsys, root=workspace)
    assert code == 11 and document["error"]["code"] == "mergeNeedsAcceptance"
    assert document["changed"] is True
    assert document["result"]["submission"] == {"state": "submitted", "jobId": JOB}
    assert document["result"]["wrote"] == ["package", "upload", "submit"]
    assert len(waiting.submits) == 1


def test_the_preview_of_a_held_merge_changes_nothing(workspace, waiting, capsys):
    """The read-only command the hold points to."""
    code = client_cli.main(["--root", workspace, "runner", "merge", JOB,
                            "--runner", RUNNER_URL, "--json"])
    document = json.loads(capsys.readouterr().out)
    assert code == 11 and document["state"] == "needsApproval"
    assert document["changed"] is False
    assert waiting.accepts == [] and waiting.submits == []


def test_a_refusal_before_anything_was_written_changed_nothing(workspace, script, capsys):
    from steerlab_server.experiment import experiment_store as store
    store.create("draft-study", model_id="org/tiny", revision="0" * 40, root=workspace)
    code, document, _ = machine._run(["draft-study", "--runner", RUNNER_URL], capsys,
                                     root=workspace)
    assert code != 0 and document["result"]["failedStage"] == "load"
    assert document["changed"] is False
    assert document["result"]["submission"] == {"state": "notSubmitted"}
    assert document["result"]["wrote"] == []
    assert script.submits == []


def test_a_refusal_after_packaging_says_what_was_written_and_that_no_job_exists(
        workspace, script, capsys):
    """The bundle is in the workspace; the runner was handed nothing."""
    script.scheduler_mode = "local"
    code, document, _ = machine._run(
        [STUDY, "--runner", RUNNER_URL, "--executor", "slurm"], capsys, root=workspace)
    assert code == 65 and document["error"]["code"] == client_cli.RUNNER_CANNOT_EXECUTE_CODE
    assert document["result"]["submission"] == {"state": "notSubmitted"}
    assert document["result"]["wrote"] == ["package"] and document["changed"] is True
    assert script.submits == []


def test_a_refused_upload_left_no_job(workspace, script, capsys):
    script.upload_error = runner_api.RunnerRefusal(
        "the runner received different bytes than were sent",
        code="uploadDigestMismatch", repair_action="upload again",
        detail={"reportedSha256": "f" * 64, "localSha256": "a" * 64})
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL], capsys, root=workspace)
    assert code != 0 and document["result"]["failedStage"] == "upload"
    assert document["result"]["submission"] == {"state": "notSubmitted"}
    assert document["result"]["wrote"] == ["package"]
    assert script.submits == []


def test_a_lost_answer_to_the_submission_is_not_no_job(workspace, script, capsys):
    """The request was sent and nothing came back: a job may exist. Never
    ``notSubmitted``, and never ``changed: false``."""
    script.scheduler_mode = "slurm"
    script.submit_error = runner_api.SubmitOutcomeUnknown(
        "ReadTimeout reaching /api/studies/submit-bundle",
        repair_action="look", detail={"repeatIsSafe": False})
    code, document, _ = machine._run(
        [STUDY, "--runner", RUNNER_URL, "--parallel", "4", "--executor", "slurm",
         "--no-evidence"], capsys, root=workspace)
    assert code == 12 and document["error"]["code"] == client_cli.SUBMIT_OUTCOME_UNKNOWN_CODE
    assert document["result"]["submission"] == {"state": "unknown"}
    assert document["changed"] is True
    assert document["result"]["wrote"] == ["package", "upload"]


def test_a_submission_that_was_never_sent_left_no_job(workspace, script, capsys):
    unreachable = runner_api.RunnerUnreachable(
        "ConnectError reaching /api/studies/submit-bundle",
        repair_action="check that a runner is serving it")
    unreachable.request_sent = False
    script.submit_error = unreachable
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL], capsys, root=workspace)
    assert code == 70 and document["error"]["code"] == "runnerUnreachable"
    assert document["result"]["submission"] == {"state": "notSubmitted"}
    # The study was uploaded, so the command did change something.
    assert document["result"]["wrote"] == ["package", "upload"] and document["changed"] is True


def test_a_failed_remote_job_was_still_submitted(workspace, waiting, capsys):
    waiting.merge_held = None
    waiting.job_status, waiting.job_error = "failed", "RuntimeError: no"
    code, document, _ = machine._run(hold.SPLIT, capsys, root=workspace)
    assert code == 70 and document["error"]["code"] == client_cli.REMOTE_JOB_FAILED_CODE
    assert document["changed"] is True
    assert document["result"]["submission"] == {"state": "submitted", "jobId": JOB}


def test_a_finished_run_and_a_detached_one_say_the_same(workspace, script, capsys,
                                                       evidence_archive):
    script.evidence = machine._evidence_reference(evidence_archive)
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL], capsys, root=workspace)
    assert code == 0 and document["changed"] is True
    assert document["result"]["submission"] == {"state": "submitted", "jobId": JOB}
    assert document["result"]["wrote"][:3] == ["package", "upload", "submit"]
    assert "import" in document["result"]["wrote"]
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL, "--no-wait"], capsys,
                                     root=workspace)
    assert code == 12 and document["changed"] is True
    assert document["result"]["submission"] == {"state": "submitted", "jobId": JOB}
    assert document["result"]["wrote"] == ["package", "upload", "submit"]


def test_a_repeat_the_runner_answers_with_the_earlier_job_created_none(
        workspace, script, capsys, monkeypatch):
    """The runner recognised the command and answered with the job the first
    one created. This command uploaded a bundle and created no job."""
    first = machine.FakeRunner.submit_uploaded_bundle

    def again(self, **kwargs):
        return {**first(self, **kwargs), "alreadySubmitted": True,
                "alreadySubmittedNote": "this is the job the first command created"}

    monkeypatch.setattr(machine.FakeRunner, "submit_uploaded_bundle", again)
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL, "--no-wait"], capsys,
                                     root=workspace)
    assert code == 12, document
    assert document["result"]["submission"] == {"state": "alreadySubmitted", "jobId": JOB}
    assert document["result"]["wrote"] == ["package", "upload"]


def test_a_job_the_runner_created_before_a_refusal_is_not_no_job(workspace, script, capsys):
    """The adapter refuses a submission whose command lacks the re-read
    AFTER the runner accepted it, and names the job. A second review found
    this answered `notSubmitted`, which reads "a repeat creates the first"."""
    from steerlab_server.experiment import choice_reread
    script.submit_error = runner_api.RunnerRefusal(
        choice_reread.remote_not_confirmed_reason(RUNNER_URL, JOB),
        code=choice_reread.NOT_CONFIRMED_CODE, repair_action=choice_reread.remote_repair(),
        detail={"jobId": JOB})
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL], capsys, root=workspace)
    assert code != 0 and document["error"]["code"] == choice_reread.NOT_CONFIRMED_CODE
    assert document["result"]["failedStage"] == "submit"
    assert document["result"]["submission"] == {"state": "submitted", "jobId": JOB}
    assert document["result"]["wrote"] == ["package", "upload", "submit"]
    assert document["changed"] is True


@pytest.mark.parametrize("status", [400, 409, 500])
def test_an_error_answer_to_the_submission_is_refused_and_never_not_submitted(
        workspace, script, capsys, status):
    """The request was sent and the runner answered with an error that names
    no job. That is what is known, and it is said under its own name."""
    script.submit_error = runner_api.RunnerHTTPError(
        status, "the runner declined", url=RUNNER_URL + "/api/studies/submit-bundle",
        repair_action="read the runner's answer", code="runnerRefused",
        state="failed" if status >= 500 else "refused")
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL], capsys, root=workspace)
    assert code != 0 and document["result"]["failedStage"] == "submit"
    assert document["result"]["submission"] == {"state": "refused", "status": status}
    assert document["result"]["wrote"] == ["package", "upload"]


def test_a_refusal_raised_before_the_request_was_sent_left_no_job(workspace, script, capsys):
    """The adapter's own checks run before the request: nothing was sent."""
    script.submit_error = runner_api.RunnerRefusal(
        "this engine does not carry the instrumentation the study declares",
        code="unsupportedInstrumentation", repair_action="update the engine")
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL], capsys, root=workspace)
    assert code != 0 and document["result"]["failedStage"] == "submit"
    assert document["result"]["submission"] == {"state": "notSubmitted"}


def test_an_interrupt_while_the_submission_is_unanswered_says_a_job_may_exist(
        workspace, script, capsys):
    """On a cluster the runner can take as long to answer as it takes to
    measure the study. An interrupt then left no document at all."""
    script.submit_error = KeyboardInterrupt()
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL], capsys, root=workspace)
    assert code == 12 and document["state"] == "pending"
    assert document["error"]["code"] == client_cli.SUBMIT_OUTCOME_UNKNOWN_CODE
    assert document["result"]["submission"] == {"state": "unknown"}
    assert document["result"]["interrupted"] is True and document["changed"] is True
    assert f"steerlab runner jobs --runner {RUNNER_URL}" in document["error"]["repairAction"]
    assert "MAY have been created" in document["error"]["reason"]
    assert len(script.submits) == 1 and script.cancels == []


@pytest.mark.parametrize("words, exit_code", [
    ([STUDY], None),                                             # no --runner
    (["no-such-study", "--runner", RUNNER_URL], 66),             # a mistyped study
    ([STUDY, "--runner", RUNNER_URL, "--verb", "run", "--reread-choices"], None),
])
def test_a_refusal_before_the_first_stage_says_the_same(workspace, script, capsys, words, exit_code):
    code, document, _ = machine._run(words, capsys, root=workspace)
    assert code != 0 and (exit_code is None or code == exit_code), document
    assert document["changed"] is False
    assert document["result"]["submission"] == {"state": "notSubmitted"}
    assert document["result"]["wrote"] == []
    assert script.submits == []
