"""A success answer to a submission that names no job is not "no job".

A third review (2026-12-18, C5) sent the real adapter a success object that
held only ``ok: true``. The composite ``run`` went on "as job None" and said
``result.submission.state: notSubmitted``, which is documented as "no
request to create a job was sent, so a repeat creates the first". The
request was sent and was answered as a success: whether a job exists is
exactly what is not known. An empty id, a null one, and a number behaved the
same or were taken as they came.

The adapter now takes a submission's answer only when it names its job with
a non-empty string, and answers every other success as it answers a lost
one: ``submitOutcomeUnknown``, pending, with the repair to look first.
"""
from __future__ import annotations

import http.server
import json
import threading

import httpx
import pytest

import test_run_orchestration as machine
import test_submission_client_waits as waits
from steerlab_server import client_cli
from steerlab_server.client import runner as runner_api

from test_run_orchestration import (  # noqa: F401 - fixtures used by name
    evidence_archive, script, workspace)

RUNNER_URL = machine.RUNNER_URL
STUDY = machine.STUDY_NAME

#: Success bodies that name no usable job: nothing, empty, blank, null, and
#: a number (an id is a string everywhere it is used afterwards).
NO_JOB = [{"ok": True}, {"ok": True, "jobId": ""}, {"ok": True, "jobId": "   "},
          {"ok": True, "jobId": None}, {"ok": True, "jobId": 17}]


def _adapter(answer, posts):
    def reply(request):
        if request.method == "GET":
            return httpx.Response(200, json={"instrumentation": []})
        posts.append(json.loads(request.content))
        return httpx.Response(200, json=answer)

    client = runner_api.RunnerClient(
        base_url="http://127.0.0.1:9",
        http_client=httpx.Client(transport=httpx.MockTransport(reply)))
    client.inspect_remote_bundle = lambda path: {
        "runtimeRequirements": [], "bundleSha256": "a" * 64}
    return client


@pytest.mark.parametrize("answer", NO_JOB, ids=lambda a: json.dumps(a))
def test_a_success_that_names_no_job_is_an_unknown_outcome(answer):
    posts: list = []
    client = _adapter(answer, posts)
    with pytest.raises(runner_api.SubmitOutcomeUnknown) as raised:
        client.submit_uploaded_bundle(remote_path="staged/bundle.tar.gz", verb="run")
    assert len(posts) == 1                      # sent once, never retried
    assert "names no job" in raised.value.reason
    assert "runner jobs" in raised.value.repair_action
    assert raised.value.state == "pending"


def test_a_success_that_names_its_job_is_taken():
    posts: list = []
    client = _adapter({"ok": True, "jobId": "job-0001", "verb": "run"}, posts)
    answer = client.submit_uploaded_bundle(remote_path="staged/bundle.tar.gz", verb="run")
    assert answer["jobId"] == "job-0001" and len(posts) == 1


@pytest.mark.parametrize("answer", NO_JOB, ids=lambda a: json.dumps(a))
def test_run_never_calls_an_answered_submission_not_submitted(
        workspace, script, capsys, monkeypatch, answer):
    """The composite command, with a runner whose answer reaches it as it
    came. Nothing is printed "as job None", no command is offered with an id
    that is not one, and the state is the one that says to look first."""
    monkeypatch.setattr(machine.FakeRunner, "submit_uploaded_bundle",
                        lambda self, **kwargs: (self.script.submits.append(dict(kwargs)),
                                                dict(answer))[1])
    code, document, err = machine._run([STUDY, "--runner", RUNNER_URL, "--no-wait"], capsys,
                                       root=workspace)
    assert code == 12 and document["state"] == "pending", document
    assert document["error"]["code"] == client_cli.SUBMIT_OUTCOME_UNKNOWN_CODE
    assert document["result"]["submission"] == {"state": "unknown"}
    assert document["result"]["failedStage"] == "submit"
    assert document["changed"] is True
    assert len(script.submits) == 1
    # The words are the ones for an answer that came, not for one that was lost.
    assert "was answered as a success" in document["error"]["reason"]
    assert "names no job" in document["error"]["reason"]
    assert "never answered" not in document["error"]["reason"]
    assert "answered without naming the job" in document["error"]["repairAction"]
    assert "still preparing" not in document["error"]["repairAction"]
    text = json.dumps(document) + err
    assert "job None" not in text and "jobs None" not in text and "job 17" not in text
    assert f"steerlab runner jobs --runner {RUNNER_URL}" in document["error"]["repairAction"]


class _AnswersWithoutAJob(waits._SlowRunner):
    """A loopback runner that answers a submission ``ok`` and names no job."""

    def do_POST(self):
        if self.path != "/api/studies/submit-bundle":
            return super().do_POST()
        length = int(self.headers.get("Content-Length") or 0)
        type(self).bodies.append(json.loads(self.rfile.read(length) or b"{}"))
        self._answer({"ok": True})


@pytest.fixture
def runner_without_a_job():
    handler = type("Handler", (_AnswersWithoutAJob,), {"bodies": []})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield handler, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_runner_submit_answers_the_same_over_a_socket(runner_without_a_job, monkeypatch,
                                                      capsys, tmp_path):
    """The plain ``runner submit`` verb, through the real adapter and a real
    socket: one request, the unknown outcome, and words for an answer that
    came. It has no ``result.submission``: that block is ``run``'s."""
    handler, url = runner_without_a_job
    monkeypatch.delenv(client_cli.RUNNER_TOKEN_ENV, raising=False)
    monkeypatch.setattr(runner_api.RunnerClient, "info",
                        lambda self: {"service": "steerlab-server", "engineVersion": "test",
                                      "root": "/srv", "capabilities": {}})
    workspace = tmp_path / "ws"
    workspace.mkdir()
    code = client_cli.main(
        ["runner", "submit", "--runner", url, "--bundle-path", "/runs/b.tar.gz",
         "--bundle-sha", "d" * 64, "--verb", "run", "--executor", "slurm",
         "--root", str(workspace), "--json"])
    document = json.loads(capsys.readouterr().out)
    assert code == 12 and document["state"] == "pending", document
    assert document["error"]["code"] == client_cli.SUBMIT_OUTCOME_UNKNOWN_CODE
    assert document["result"]["answeredWithoutJob"] is True
    assert len(handler.bodies) == 1
    assert "was answered as a success" in document["error"]["reason"]
    assert "answered without naming the job" in document["error"]["repairAction"]
    assert "still preparing" not in document["error"]["repairAction"]


def test_an_odd_id_is_still_the_runners_to_give(workspace, script, capsys, monkeypatch):
    """Only "no id at all" is no job. An id with spaces around it is taken,
    and every command printed with it carries it as one shell word."""
    import shlex
    odd = " job-9 "
    monkeypatch.setattr(machine.FakeRunner, "submit_uploaded_bundle",
                        lambda self, **kwargs: (self.script.submits.append(dict(kwargs)),
                                                {"ok": True, "jobId": odd})[1])
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL, "--no-wait"], capsys,
                                     root=workspace)
    assert document["result"]["submission"] == {"state": "submitted", "jobId": odd}, document
    about_the_job = [command for command in document["result"]["followUps"]
                     if "job-9" in command]
    assert about_the_job
    for command in about_the_job:
        assert odd in shlex.split(command.replace("<file.tar.gz>", "file.tar.gz")), command
