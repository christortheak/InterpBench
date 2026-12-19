"""A finished job whose evidence is not ready is said to be exactly that.

A third review (2026-12-18, C2): the engine came to know that a run's
archive was incomplete, wrote that on the job's record, and nothing read it.
The Python client fetched the archive the record still named and reported a
verified, ready, succeeded run.

The engine's record now carries ``evidenceReadiness`` beside the
``evidenceBundle`` it speaks for (``experiment.evidence_readiness``), and
names an archive only when a verified one is ready. This is the client's
half. A record that says the evidence is not ready is never read as "the job
packaged none", never has an archive fetched for it (not even one an engine
left named), and is answered with the record's own reason and repair.
``retrying`` is ``pending``: the server tries again on its own. Every other
state, one this client does not know included, is a refusal a person acts
on. No answer tells anyone to submit the study again.
"""
from __future__ import annotations

import http.server
import json
import os
import threading

import pytest

import test_run_orchestration as machine
import test_submission_client_waits as waits
from steerlab_server import client_cli
from steerlab_server.client import runner as runner_api

from test_run_orchestration import (  # noqa: F401 - fixtures used by name
    evidence_archive, script, workspace)
from test_a_printed_runner_command_runs_as_printed import connection  # noqa: F401

RUNNER_URL = machine.RUNNER_URL
STUDY = machine.STUDY_NAME
RUN = "/remote/runs/20260707T000000000-exp-demo-run"
OLD = {"bundlePath": f"{RUN}/20260707T000000000-exp-demo-run.evidence-bundle.tar.gz",
       "bundleSha256": "ab" * 32}


def _account(state, **more):
    """A record's account, in the shape the engine writes it."""
    said = {"schema": 1, "state": state, "runId": os.path.basename(RUN), "runDirectory": RUN,
            "checkedAt": 1797000000.0,
            "reason": "the archive does not hold rep-weights.json as the run has it",
            "reasons": ["the archive does not hold rep-weights.json as the run has it"],
            "affectedFiles": ["rep-weights.json"],
            "repair": {"action": "inspectFiles",
                       "message": "Compare the files named with the run, then package it on the server.",
                       "command": f"steerlab-server bundle evidence {RUN}"},
            "withheld": [{**OLD, "why": "it does not hold the run as repaired", "since": 1797000000.0}]}
    if state == "retrying":
        said["repair"] = {"action": "wait", "command": None,
                          "message": "SteerLab tries again on its own. Nothing needs to be submitted again."}
        said["retry"] = {"automatic": True, "attempts": 1, "lastAttemptAt": 1797000000.0,
                         "nextAttemptAfter": 1797000060.0}
    said.update(more)
    return said


NOT_READY = ["retrying", "incomplete", "unconfirmed", "aStateFromALaterEngine"]
PLACES = [(), ("runResult",), ("result",)]


def _record(said, place=(), *, stale=False, status="succeeded"):
    """A job's record with ``said`` in one of the three places a record keeps
    its archive reference. ``stale``: an engine left the old reference on."""
    result: dict = {"experiment": STUDY, "verb": "run", "runDirectory": RUN}
    inner = result
    for key in place:
        inner = inner.setdefault(key, {})
    if said is not None:
        inner["evidenceReadiness"] = said
    if stale or said is None or said.get("state") == "ready":
        inner["evidenceBundle"] = dict(OLD)
    return {"id": "job-0001", "kind": "study-submit-bundle", "status": status, "result": result,
            "error": None, "logTail": [], "executor": "slurm", "createdAt": 0.0, "finishedAt": 1.0}


# --- the adapter -------------------------------------------------------------

@pytest.mark.parametrize("place", PLACES, ids=lambda p: ".".join(p) or "result")
@pytest.mark.parametrize("state", NOT_READY)
@pytest.mark.parametrize("stale", [False, True], ids=["noReference", "referenceLeftOn"])
def test_a_record_that_is_not_ready_names_no_archive(state, place, stale):
    record = _record(_account(state), place, stale=stale)
    assert runner_api.evidence_not_ready(record)["state"] == state
    client = runner_api.RunnerClient(base_url="http://127.0.0.1:9")
    assert client.evidence_reference("job-0001", record=record) is None


@pytest.mark.parametrize("place", PLACES, ids=lambda p: ".".join(p) or "result")
@pytest.mark.parametrize("said", [None, {"schema": 1, "state": "ready", **OLD}],
                         ids=["notExamined", "ready"])
def test_a_record_that_is_ready_or_not_examined_reads_as_it_always_did(said, place):
    record = _record(said, place)
    assert runner_api.evidence_not_ready(record) is None
    client = runner_api.RunnerClient(base_url="http://127.0.0.1:9")
    assert client.evidence_reference("job-0001", record=record) == OLD


@pytest.mark.parametrize("record", [None, {}, {"result": None}, {"result": "text"},
                                    {"result": {"evidenceReadiness": "ready"}}])
def test_a_record_with_no_account_is_not_an_error(record):
    assert runner_api.evidence_not_ready(record) is None


# --- `steerlab run` ----------------------------------------------------------

def _run_against(monkeypatch, script, record, *, stale_reference=False):
    script.job_status = record["status"]
    script.evidence = dict(OLD) if stale_reference else None
    monkeypatch.setattr(machine.FakeRunner, "job",
                        lambda self, job_id: (self.script.job_polls.append(job_id), record)[1])


@pytest.mark.parametrize("stale", [False, True], ids=["noReference", "referenceLeftOn"])
@pytest.mark.parametrize("state", ["incomplete", "unconfirmed", "aStateFromALaterEngine"])
def test_run_refuses_evidence_that_is_not_ready_with_the_records_own_words(
        workspace, script, capsys, monkeypatch, state, stale):
    said = _account(state)
    _run_against(monkeypatch, script, _record(said, ("runResult",), stale=stale), stale_reference=stale)
    code, document, err = machine._run([STUDY, "--runner", RUNNER_URL], capsys, root=workspace)
    assert code == 65 and document["state"] == "refused", document
    assert document["error"]["code"] == client_cli.EVIDENCE_NOT_READY_CODE == "evidenceNotReady"
    result = document["result"]
    assert result["outcome"] == "evidenceNotReady" and result["failedStage"] == "evidence"
    assert result["imported"] is False and script.downloads == []
    # The job is there, and is said to be: only its evidence is not.
    assert result["submission"] == {"state": "submitted", "jobId": "job-0001"}
    assert result["job"]["status"] == "succeeded"
    told = result["evidenceReadiness"]
    assert told["state"] == state and told["reason"] == said["reason"]
    assert told["affectedFiles"] == ["rep-weights.json"] and told["repair"] == said["repair"]
    assert told["withheld"] == said["withheld"]
    assert result["followUps"][1] in document["error"]["repairAction"]
    assert said["reason"] in document["error"]["reason"]
    assert "packaged no evidence" not in document["error"]["reason"]
    repair = document["error"]["repairAction"]
    assert said["repair"]["message"] in repair and said["repair"]["command"] in repair
    # A command is followed by nothing that would be copied along with it.
    assert said["repair"]["command"] + " ;" in repair and repair.endswith(RUNNER_URL)
    assert f"steerlab runner evidence job-0001 --out <file.tar.gz> --runner {RUNNER_URL}" in repair
    text = (json.dumps(document) + err).lower()
    assert "submit the study again" not in text and "resubmit" not in text


def test_run_is_pending_on_evidence_the_runner_will_try_to_write_again(
        workspace, script, capsys, monkeypatch):
    said = _account("retrying")
    _run_against(monkeypatch, script, _record(said, stale=True), stale_reference=True)
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL], capsys, root=workspace)
    assert code == 12 and document["state"] == "pending", document
    assert document["error"]["code"] == client_cli.EVIDENCE_NOT_READY_CODE
    assert document["result"]["evidenceReadiness"]["retry"] == said["retry"]
    assert document["result"]["submission"] == {"state": "submitted", "jobId": "job-0001"}
    assert script.downloads == []
    repair = document["error"]["repairAction"]
    assert said["repair"]["message"] in repair
    assert f"steerlab runner evidence job-0001 --out <file.tar.gz> --runner {RUNNER_URL}" in repair
    assert "None" not in repair
    # What retrying means, and when: not "it is being written now".
    assert "tries again on its own, no sooner than 2026-" in repair


def test_a_failed_job_whose_evidence_is_not_ready_is_still_a_failed_job(
        workspace, script, capsys, monkeypatch):
    """The run's own failure leads. The evidence's state is beside it, and
    is not "it packaged no evidence"."""
    said = _account("incomplete")
    _run_against(monkeypatch, script, _record(said, status="failed", stale=True),
                 stale_reference=True)
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL], capsys, root=workspace)
    assert code == 70 and document["error"]["code"] == client_cli.REMOTE_JOB_FAILED_CODE, document
    assert document["result"]["evidenceReadiness"]["state"] == "incomplete"
    assert "packaged no evidence" not in document["error"]["reason"]
    assert said["reason"] in document["error"]["reason"]
    assert said["repair"]["message"] in document["error"]["repairAction"]
    assert script.downloads == []


def test_the_fetch_command_reaches_the_runner_as_the_run_did(
        workspace, script, capsys, monkeypatch, connection):
    """A printed command is one that can be run: the token file, the CA
    bundle, and the request budget the command was given travel with it."""
    import shlex
    _run_against(monkeypatch, script, _record(_account("incomplete")))
    code, document, _ = machine._run(
        [STUDY, "--runner", RUNNER_URL, "--token-file", connection["token_file"],
         "--ca-bundle", connection["ca_bundle"], "--request-timeout", connection["timeout"]],
        capsys, root=workspace)
    assert code == 65, document
    repair = document["error"]["repairAction"]
    fetch = shlex.split(repair[repair.index("steerlab runner evidence"):])
    assert fetch[:6] == ["steerlab", "runner", "evidence", "job-0001", "--out", "<file.tar.gz>"]
    for word in connection["words"]:
        assert word in fetch, (word, fetch)


def test_a_malformed_account_is_still_an_answer(workspace, script, capsys, monkeypatch):
    """Not ready is not ready, whatever else the account holds."""
    said = _account("incomplete", withheld=3, repair="see the log", reason=None)
    _run_against(monkeypatch, script, _record(said))
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL], capsys, root=workspace)
    assert code == 65 and document["error"]["code"] == client_cli.EVIDENCE_NOT_READY_CODE, document
    assert document["result"]["evidenceReadiness"]["withheld"] == []
    assert "gives no reason" in document["error"]["reason"]


# --- a ready account names its own archive -----------------------------------------

NEW = {"bundlePath": f"{RUN}/20260707T000000000-exp-demo-run.repaired-1.evidence-bundle.tar.gz",
       "bundleSha256": "cd" * 32}


@pytest.mark.parametrize("result", [
    # ready below, an older reference on top
    {"evidenceBundle": dict(OLD), "result": {"evidenceBundle": dict(NEW),
                                             "evidenceReadiness": {"state": "ready", **NEW}}},
    # ready on top, the only reference is another archive
    {"evidenceReadiness": {"state": "ready", **NEW}, "runResult": {"evidenceBundle": dict(OLD)}},
    # ready beside a reference to another archive
    {"evidenceReadiness": {"state": "ready", **NEW}, "evidenceBundle": dict(OLD)},
], ids=["readyBelow", "referenceElsewhere", "referenceDiffers"])
def test_a_ready_account_is_read_for_the_archive_it_names(result):
    client = runner_api.RunnerClient(base_url="http://127.0.0.1:9")
    reference = client.evidence_reference("job-0001", record={"result": result})
    assert (reference["bundlePath"], reference["bundleSha256"]) == (NEW["bundlePath"], NEW["bundleSha256"])


# --- `steerlab runner evidence`, over a socket ---------------------------------

class _NotReadyRunner(waits._SlowRunner):
    record: dict = {}
    downloads: list = []

    def do_GET(self):
        if self.path == "/api/jobs/job-0001":
            return self._answer(type(self).record)
        if self.path.startswith("/api/bundles/download"):
            type(self).downloads.append(self.path)
            return self.send_error(404)
        return super().do_GET()


@pytest.fixture
def not_ready_runner(monkeypatch):
    handler = type("Handler", (_NotReadyRunner,), {"record": {}, "downloads": [], "bodies": []})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.delenv(client_cli.RUNNER_TOKEN_ENV, raising=False)
    monkeypatch.setattr(runner_api.RunnerClient, "info",
                        lambda self: {"service": "steerlab-server", "engineVersion": "test",
                                      "root": "/srv", "capabilities": {}})
    try:
        yield handler, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("stale", [False, True], ids=["noReference", "referenceLeftOn"])
@pytest.mark.parametrize("state, code, envelope", [("retrying", 12, "pending"), ("incomplete", 65, "refused"),
                                                   ("unconfirmed", 65, "refused"),
                                                   ("aStateFromALaterEngine", 65, "refused")])
def test_runner_evidence_says_why_there_is_nothing_to_fetch(
        not_ready_runner, capsys, tmp_path, state, code, envelope, stale):
    handler, url = not_ready_runner
    said = _account(state)
    handler.record = _record(said, ("result",), stale=stale)
    destination = tmp_path / "home.tar.gz"
    exit_code = client_cli.main(["runner", "evidence", "job-0001", "--runner", url,
                                 "--out", str(destination), "--root", str(tmp_path), "--json"])
    document = json.loads(capsys.readouterr().out)
    assert exit_code == code and document["state"] == envelope, document
    assert document["error"]["code"] == client_cli.EVIDENCE_NOT_READY_CODE
    assert document["error"]["code"] != client_cli.NO_EVIDENCE_CODE
    assert said["reason"] in document["error"]["reason"]
    assert said["repair"]["message"] in document["error"]["repairAction"]
    assert "packageEvidence" not in document["error"]["repairAction"]
    assert document["result"]["evidenceReadiness"]["state"] == state
    assert document["result"]["status"] == "succeeded"
    assert handler.downloads == [] and not destination.exists()
    # The command it names is this command, as it was given.
    assert (f"steerlab runner evidence job-0001 --out <file.tar.gz> --runner {url}"
            in document["error"]["repairAction"])


# --- one reading with the engine and the app -----------------------------------------

def _shared_cases():
    path = os.path.join(os.path.dirname(__file__), "..", "..", "Tests", "ExperimentKitTests",
                        "Fixtures", "evidence-readiness", "what-a-record-says.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["cases"]


@pytest.mark.parametrize("case", _shared_cases(), ids=lambda case: case["case"])
def test_the_client_reads_the_shared_cases_as_the_engine_does(case):
    """The adapter transcribes the key and the places; it imports nothing of
    the engine's. These are the cases the engine's tests and the app's are
    held to, read here through both."""
    from steerlab_server.experiment import evidence_readiness as engine
    record = {"id": "job-0001", "status": "succeeded", "result": case["result"]}
    assert runner_api.evidence_readiness(record) == engine.of(case["result"])
    assert runner_api.evidence_not_ready(record) == engine.not_ready(case["result"])
    assert (runner_api.evidence_readiness(record) or {}).get("state") == case["state"]
    client = runner_api.RunnerClient(base_url="http://127.0.0.1:9")
    reference = client.evidence_reference("job-0001", record=record)
    # A reader offers the archive where the record names one, does not say
    # it is not ready, and does not name one path under two digests.
    assert (reference is not None) == (case["offersItsArchive"] and not case["conflict"])
    # Which archive: the path and the digest are read together (review D5).
    chosen = (None if reference is None else
              {"bundlePath": reference["bundlePath"], "bundleSha256": reference.get("bundleSha256")})
    assert chosen == case["selects"]
    assert (runner_api.evidence_conflict(record) is not None) == case["conflict"]
    assert runner_api.EVIDENCE_READINESS_KEY == engine.KEY
    assert runner_api.EVIDENCE_READY_STATE == engine.READY
    assert runner_api.EVIDENCE_RETRYING_STATE == engine.RETRYING


# --- one path under two digests is said, and nothing is fetched (review D5) ----------

OTHER = "cd" * 32


def _two_digests():
    """A record that names one archive path under two digests, with nothing
    to say which bytes are the run's evidence."""
    return {"id": "job-0001", "kind": "experiment:run", "status": "succeeded",
            "result": {"experiment": STUDY, "verb": "run", "runDirectory": RUN,
                       "evidenceBundle": dict(OLD),
                       "runResult": {"runDirectory": RUN,
                                     "evidenceBundle": {**OLD, "bundleSha256": OTHER}}}}


def test_a_conflict_names_the_path_and_both_digests():
    conflict = runner_api.evidence_conflict(_two_digests())
    assert conflict == {"bundlePath": OLD["bundlePath"],
                        "bundleSha256": [OLD["bundleSha256"], OTHER]}
    client = runner_api.RunnerClient(base_url="http://127.0.0.1:9")
    assert client.evidence_reference("job-0001", record=_two_digests()) is None


def test_runner_evidence_refuses_one_path_under_two_digests(not_ready_runner, capsys, tmp_path):
    handler, url = not_ready_runner
    handler.record = _two_digests()
    destination = tmp_path / "home.tar.gz"
    exit_code = client_cli.main(["runner", "evidence", "job-0001", "--runner", url,
                                 "--out", str(destination), "--root", str(tmp_path), "--json"])
    document = json.loads(capsys.readouterr().out)
    assert exit_code == 65 and document["state"] == "refused", document
    assert document["error"]["code"] == client_cli.EVIDENCE_CONFLICT_CODE
    assert OLD["bundleSha256"][:12] in document["error"]["reason"]
    assert OTHER[:12] in document["error"]["reason"]
    assert document["result"]["evidenceConflict"] == {
        "bundlePath": OLD["bundlePath"], "bundleSha256": [OLD["bundleSha256"], OTHER]}
    assert f"steerlab-server bundle evidence {RUN}" in document["error"]["repairAction"]
    assert "submit" not in document["error"]["repairAction"].lower()
    assert handler.downloads == [] and not destination.exists()


def test_run_refuses_one_path_under_two_digests(workspace, script, capsys, monkeypatch):
    """The composite run fetches nothing for it either, and says the run
    itself succeeded."""
    _run_against(monkeypatch, script, _two_digests())
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL], capsys, root=workspace)
    assert code == 65 and document["state"] == "refused", document
    assert document["error"]["code"] == client_cli.EVIDENCE_CONFLICT_CODE
    assert document["result"]["imported"] is False
    assert document["result"]["evidenceConflict"]["bundleSha256"] == [OLD["bundleSha256"], OTHER]
    assert document["result"]["submission"] == {"state": "submitted", "jobId": "job-0001"}
    assert script.downloads == []


@pytest.mark.parametrize("result, expected", [
    # a path that is not a string names no archive
    ({"evidenceBundle": {"bundlePath": 123, "bundleSha256": "ab" * 32}}, None),
    ({"evidenceBundle": {"bundlePath": "", "bundleSha256": "ab" * 32}}, None),
    # an account whose path is not a string does not choose the archive
    ({"evidenceReadiness": {"state": "ready", "bundlePath": True, "bundleSha256": "cd" * 32},
      "evidenceBundle": dict(OLD)}, (OLD["bundlePath"], OLD["bundleSha256"])),
    # a digest that is not a string is not a digest, and is not handed on
    ({"evidenceBundle": {"bundlePath": OLD["bundlePath"], "bundleSha256": 7}},
     (OLD["bundlePath"], None)),
    ({"evidenceBundle": {"bundlePath": OLD["bundlePath"], "bundleSha256": ""}},
     (OLD["bundlePath"], None)),
    # digests that differ only in case are one digest
    ({"evidenceBundle": dict(OLD),
      "runResult": {"evidenceBundle": {**OLD, "bundleSha256": OLD["bundleSha256"].upper()}}},
     (OLD["bundlePath"], OLD["bundleSha256"])),
], ids=["pathNotAString", "pathEmpty", "accountPathNotAString", "digestNotAString", "digestEmpty",
        "digestCase"])
def test_a_path_or_a_digest_is_a_string_as_the_app_takes_it(result, expected):
    """The app's reader takes a path or a digest only as a non-empty string.
    This one took anything truthy, so the two parted on a malformed record,
    and a number for a digest reached the download as one (an independent
    review of this change, 2026-12-19)."""
    client = runner_api.RunnerClient(base_url="http://127.0.0.1:9")
    record = {"id": "job-0001", "status": "succeeded", "result": result}
    reference = client.evidence_reference("job-0001", record=record)
    chosen = None if reference is None else (reference["bundlePath"], reference["bundleSha256"])
    assert chosen == expected
    assert runner_api.evidence_conflict(record) is None


def test_a_failed_job_with_one_path_under_two_digests_is_still_a_failed_job(
        workspace, script, capsys, monkeypatch):
    """The run's own failure leads, and nothing is fetched for it."""
    record = _two_digests()
    record["status"] = "failed"
    _run_against(monkeypatch, script, record)
    code, document, _ = machine._run([STUDY, "--runner", RUNNER_URL], capsys, root=workspace)
    assert code == 70 and document["error"]["code"] == client_cli.REMOTE_JOB_FAILED_CODE, document
    assert document["result"]["evidenceConflict"]["bundleSha256"] == [OLD["bundleSha256"], OTHER]
    assert "one archive under two digests" in document["error"]["reason"]
    assert "packaged no evidence" not in document["error"]["reason"]
    assert script.downloads == []
