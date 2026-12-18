"""A split run whose merge is held ends ``steerlab run`` on a question.

When the parts of a split run did not all run under one environment, the
runner keeps them and holds the merge for the researcher's acceptance. Its
job stops moving (status ``failed``) with what it waits for on the record
(``result.mergeHeld``). ``steerlab run … --parallel 2`` read the status
alone: it called the held merge a failed remote job and exited 70.

Exit 70 says the instrument broke, and an agent that reads it tries again:
a second submission of a study whose every part had already finished. What
happened is that a person's decision is wanted. So the composite now ends
the way ``runner merge <job-id>`` does without its flag: state
``needsApproval``, exit 11, with what differs and which conditions each part
ran, the job, the review, and the runner in the document, the accept command
as the repair, and the read-only preview as the next action. It submits
nothing again and accepts nothing itself.

The fake runner is ``test_run_orchestration``'s, holding a record shaped as
the job manager writes one.
"""
import json
import shlex

import pytest

from steerlab_server import client_cli
from steerlab_server.client import runner as runner_api
from steerlab_server.experiment import sharding

import test_a_printed_runner_command_runs_as_printed as printed
import test_run_orchestration as machine
import test_shards_under_different_environments_are_held_until_accepted as held
from test_run_orchestration import (  # noqa: F401 - fixtures used by name
    _isolated_environment, evidence_archive, script, workspace)

ACCEPT = "--accept-mixed-environment"
STUDY, RUNNER_URL, JOB = machine.STUDY_NAME, machine.RUNNER_URL, "job-0001"
SPLIT = [STUDY, "--runner", RUNNER_URL, "--parallel", "2"]


class HeldRunner(machine.FakeRunner):
    """The fake runner, whose job has stopped on a held merge."""

    def job(self, job_id: str) -> dict:
        record = super().job(job_id)
        waits = self.script.merge_held
        if waits is not None:
            record.update(
                status="failed",
                error="shard merge held for the researcher's acceptance: …",
                result={"experiment": STUDY, "verb": "run",
                        "shardJobs": ["job-0002", "job-0003"],
                        "mergeHeld": waits})
        return record

    def evidence_reference(self, job_id, *, record=None):
        return None if self.script.merge_held is not None else self.script.evidence

    def accept_mixed_merge(self, job_id, review=None):   # pragma: no cover
        self.script.accepts.append((job_id, review))     # asserted absent
        return {"ok": True}


@pytest.fixture
def waiting(script, monkeypatch):
    """The scripted runner with its job held on two cards."""
    script.merge_held = json.loads(json.dumps(
        held.HELD_RECORD["result"]["mergeHeld"]))
    script.accepts = []
    monkeypatch.setattr(runner_api, "RunnerClient",
                        lambda **kwargs: HeldRunner(script, **kwargs))
    return script


def _nothing_else_was_asked(script):
    assert len(script.submits) == 1, "a held merge is never submitted again"
    assert script.accepts == [], "the acceptance is the researcher's to give"
    assert script.cancels == [] and script.downloads == []


def test_a_held_merge_asks_for_the_acceptance_and_exits_11(
        workspace, waiting, capsys):
    review = sharding.review_named(waiting.merge_held)
    code, document, _ = machine._run(SPLIT, capsys, root=workspace)

    assert code == 11, document
    assert document["state"] == "needsApproval"
    assert document["error"]["code"] == "mergeNeedsAcceptance"
    assert document["error"]["code"] != client_cli.REMOTE_JOB_FAILED_CODE

    # What the decision is about: kept in the document, whole.
    result = document["result"]
    assert result["outcome"] == "mergeHeld"
    assert result["mergeHeld"] == waiting.merge_held
    assert result["review"] == review and sharding.is_review(review)
    assert result["job"]["id"] == JOB and result["job"]["status"] == "failed"
    assert result["runner"]["url"] == RUNNER_URL
    assert result["cancelled"] is False and result["accepted"] is False

    # What a preview says, in the answer itself.
    for said in ("card: card A (shard 0), card B (shard 1)",
                 "shard 0 ran baseline (7 records); shard 1 ran fear-a1 (7 records)",
                 "Nothing was accepted", "nothing was submitted again"):
        assert said in document["message"], said

    # The acceptance, for the review this answer shows; and the read-only
    # preview, which changes nothing.
    assert document["error"]["repairAction"] == (
        f"steerlab runner merge {JOB} {ACCEPT} --review {review} "
        f"--runner {RUNNER_URL}")
    assert document["nextAction"]["verb"] == (
        f"steerlab runner merge {JOB} --runner {RUNNER_URL}")
    assert "nothing changes" in document["nextAction"]["detail"]
    # The flag is named for whoever decides; this client never adds it.
    assert document["nextAction"]["missingPermissionFlags"] == [ACCEPT]

    _nothing_else_was_asked(waiting)


def test_the_stage_table_says_the_wait_ended_on_a_hold(workspace, waiting, capsys):
    _code, document, stderr = machine._run(SPLIT, capsys, root=workspace)
    stages = machine._stages(document)
    # All nine rows, in the declared order, as for every other ending.
    assert [row["stage"] for row in document["result"]["stages"]] == list(
        client_cli.RUN_STAGES)
    assert document["result"]["failedStage"] == "wait"
    assert stages["submit"]["state"] == client_cli.STAGE_OK
    assert stages["wait"]["state"] == client_cli.STAGE_REFUSED
    assert stages["wait"]["jobId"] == JOB
    assert stages["wait"]["mergeHeld"] is True
    for later in ("evidence", "import", "provenance"):
        assert stages[later]["state"] == client_cli.STAGE_SKIPPED
        assert stages[later]["reason"] == "merge held"
    assert "held for your acceptance" in stderr
    assert machine._workspace_runs(workspace) == {
        name for name in machine._workspace_runs(workspace) if "bundle-" in name}


def test_the_answer_names_how_the_evidence_comes_home_once_accepted(
        workspace, waiting, capsys):
    _code, document, _ = machine._run(SPLIT, capsys, root=workspace)
    follow_ups = document["result"]["followUps"]
    assert follow_ups[0] == f"steerlab runner status {JOB} --runner {RUNNER_URL}"
    assert follow_ups[1].startswith(f"steerlab runner evidence {JOB} --out ")
    assert follow_ups[2].startswith("steerlab bundle import ")
    assert follow_ups[0] in document["nextAction"]["detail"]


def test_a_held_merge_is_said_in_words_without_json(workspace, waiting, capsys):
    code = client_cli.main(["--root", workspace, "run", *SPLIT])
    captured = capsys.readouterr()
    assert code == 11
    assert "held for your acceptance" in captured.err
    assert f"steerlab runner merge {JOB} {ACCEPT} --review " in captured.err
    _nothing_else_was_asked(waiting)


def test_running_the_same_command_again_asks_again_and_accepts_nothing(
        workspace, waiting, capsys):
    """An agent that repeats the command is answered the same way each time."""
    for _ in range(2):
        code, document, _ = machine._run(SPLIT, capsys, root=workspace)
        assert code == 11 and document["state"] == "needsApproval"
    assert waiting.accepts == [] and waiting.cancels == []


def test_a_review_of_another_form_gets_the_flag_alone(workspace, waiting, capsys):
    """Another engine's record: the printed command is one that can be run."""
    waiting.merge_held["review"] = "v2:abc"
    code, document, _ = machine._run(SPLIT, capsys, root=workspace)
    assert code == 11 and document["result"]["review"] == "v2:abc"
    assert document["error"]["repairAction"] == (
        f"steerlab runner merge {JOB} {ACCEPT} --runner {RUNNER_URL}")


@pytest.mark.parametrize("waits", ["held", 7, [], True])
def test_a_job_that_failed_is_still_a_failure(workspace, waiting, capsys, waits):
    """Only a record that says what the merge waits on is a hold. A failed
    job with anything else there failed."""
    waiting.merge_held = None
    waiting.job_status, waiting.job_error = "failed", "RuntimeError: no"
    original = HeldRunner.job

    def job(self, job_id):
        record = original(self, job_id)
        record["result"]["mergeHeld"] = waits
        return record

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(HeldRunner, "job", job)
        code, document, _ = machine._run(SPLIT, capsys, root=workspace)
    assert code == 70 and document["state"] == "failed"
    assert document["error"]["code"] == client_cli.REMOTE_JOB_FAILED_CODE


@pytest.mark.parametrize("leftover", [None, {"review": "ab" * 32}])
def test_a_job_that_succeeded_is_not_asked_about(workspace, waiting, capsys,
                                                 evidence_archive, leftover):
    """A record that succeeded is a result, whatever else it carries."""
    waiting.merge_held = None
    waiting.evidence = machine._evidence_reference(evidence_archive)
    original = HeldRunner.job

    def job(self, job_id):
        record = original(self, job_id)
        if leftover is not None:
            record["result"]["mergeHeld"] = leftover
        return record

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(HeldRunner, "job", job)
        code, document, _ = machine._run(SPLIT, capsys, root=workspace)
    assert code == 0 and document["result"]["imported"] is True


def test_a_job_id_that_is_not_one_shell_word_is_quoted_in_what_is_printed(
        workspace, waiting, capsys, monkeypatch):
    """The id is the runner's to give. Whatever it gives, a printed command
    is the words this client meant and no others."""
    odd = "job 1; touch elsewhere"
    submit = HeldRunner.submit_uploaded_bundle
    monkeypatch.setattr(
        HeldRunner, "submit_uploaded_bundle",
        lambda self, **kwargs: {**submit(self, **kwargs), "jobId": odd})
    code, document, _ = machine._run(SPLIT, capsys, root=workspace)
    assert code == 11
    for command in (document["error"]["repairAction"],
                    document["nextAction"]["verb"],
                    *document["result"]["followUps"][:2]):
        words = shlex.split(command.replace("<file.tar.gz>", "file.tar.gz"))
        assert words[:2] == ["steerlab", "runner"] and words[3] == odd, command
        assert "touch" not in words


# --- the commands it prints can be run as printed -----------------------------------------

def test_the_commands_a_held_run_prints_carry_how_it_reached_the_runner(
        workspace, waiting, capsys, monkeypatch, connection):
    """``--request-timeout`` is this verb's spelling of what the runner verbs
    call ``--timeout``; its own ``--timeout`` is how long it watches, and is
    not a connection option."""
    code, document, stderr = machine._run(
        [*SPLIT, "--token-file", connection["token_file"],
         "--ca-bundle", connection["ca_bundle"],
         "--request-timeout", connection["timeout"], "--timeout", "900"],
        capsys, root=workspace)
    assert code == 11, document
    text = json.dumps(document) + stderr
    assert printed.TOKEN not in text
    assert "--timeout 900" not in text

    approval = document["error"]["repairAction"]
    preview = document["nextAction"]["verb"]
    watch = document["result"]["followUps"][0]
    for command in (approval, preview, *document["result"]["followUps"][:2]):
        words = shlex.split(command)
        for flag, value in (("--runner", RUNNER_URL),
                            ("--token-file", connection["token_file"]),
                            ("--ca-bundle", connection["ca_bundle"]),
                            ("--timeout", connection["timeout"])):
            assert words.count(flag) == 1, (flag, command)
            assert words[words.index(flag) + 1] == value, (flag, command)

    # Each of them, run as printed against a runner that wants the token.
    record = {"id": JOB, "kind": "study-submit-bundle", "status": "failed",
              "executor": "slurm", "error": "held",
              "result": {"mergeHeld": waiting.merge_held}}
    runner = printed.Runner(record)
    with monkeypatch.context() as replay:
        printed.install(replay, runner)
        code, shown, _ = printed.run_printed(preview, capsys)
        assert code == 11 and shown["error"]["repairAction"] == approval
        code, done, _ = printed.run_printed(approval, capsys)
        assert code == 0 and done["nextAction"]["verb"] == watch
        code, _watched, _ = printed.run_printed(watch, capsys)
        assert code == 0
    assert runner.turned_away == 0
    assert runner.accepted == [{
        "acceptMixedEnvironment": True,
        "review": sharding.review_named(waiting.merge_held)}]
    assert all(built["verify"] == connection["ca_bundle"]
               and built["timeout"] == 7.5 for built in runner.built)
    # The composite itself accepted nothing: the acceptance above is the
    # printed command, run by the test as a person would.
    assert waiting.accepts == []


connection = printed.connection
