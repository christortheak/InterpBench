"""What a record says about the archive it offers comes home with it.

A ready record can still say something a researcher should know about the
archive it offers: the server's run directory no longer holds what the
verified archive holds (``discrepancy``); the archive is a later one that
lacks or changes files an earlier verified archive held
(``departsFromVerified``); a person accepted the run as it stands
(``acceptedAsItStands``); the archive at the recorded path replaced the one
the record named and could not be compared with it
(``replacementNotCompared``); or an archive the record named earlier is no
longer on the server (``unavailableEvidenceBundles``). None of it stops an
import.

``steerlab run`` imported such an archive, exited 0, and said none of it:
not on either stream, not in its document, and not in the provenance it
wrote beside the run (an independent review, 2026-12-19, E5). The import
still goes ahead. What the record says is said on stderr, under
``evidenceAdvisory`` in the document, and in the provenance stamp, where it
is still there when the workspace is opened again.
"""
from __future__ import annotations

import json
import os

import pytest

import test_run_orchestration as machine
from steerlab_server import client_cli
from steerlab_server.client import runner as runner_api

from test_run_orchestration import (  # noqa: F401 - fixtures used by name
    evidence_archive, script, workspace)
from test_evidence_that_is_not_ready_is_said_so import _shared_cases

import test_a_later_archive_that_departs_from_what_was_verified_says_so as departs

STUDY = machine.STUDY_NAME
RUNNER_URL = machine.RUNNER_URL


def _advising_cases():
    return [case for case in _shared_cases() if case.get("advisory")]


def _record(result, status="succeeded"):
    return {"id": "job-0001", "kind": "study-submit-bundle", "status": status,
            "result": result, "error": None, "logTail": [], "executor": "local",
            "createdAt": 0.0, "finishedAt": 1.0}


def _answered_with(monkeypatch, script, record):
    script.job_status = record["status"]
    monkeypatch.setattr(machine.FakeRunner, "job",
                        lambda self, job_id: (self.script.job_polls.append(job_id),
                                              record)[1])
    # The archive the record offers, by the adapter's own rule.
    monkeypatch.setattr(machine.FakeRunner, "evidence_reference",
                        lambda self, job_id, record=None:
                        runner_api._evidence_choice(record)[0])


def _provenance(run_directory):
    with open(os.path.join(run_directory, client_cli.PROVENANCE_FILENAME),
              encoding="utf-8") as handle:
        return json.load(handle)


# --- one reading, shared with the app -------------------------------------------------

@pytest.mark.parametrize("case", _shared_cases(), ids=lambda case: case["case"])
def test_the_client_reads_what_a_record_advises_as_the_app_does(case):
    record = _record(case["result"])
    said = runner_api.evidence_advisory(record)
    expected = case.get("advisory")
    if not expected:
        assert said is None, said
        return
    assert said["kinds"] == expected["kinds"]
    assert said["files"] == expected["files"]
    assert len(said["messages"]) >= 1
    counts = expected.get("counts")
    if counts is not None:
        departure = said["departsFromVerified"]
        assert {"missing": departure["missingCount"],
                "changed": departure["changedCount"]} == counts
        # The counts are said in words, beside the files the record lists.
        sentence = next(one for one in said["messages"] if "earlier verified" in one)
        assert f"{counts['missing']} missing" in sentence
        assert f"{counts['changed']} changed" in sentence
        assert "more" in sentence
    for name in expected["files"]:
        assert any(name in sentence for sentence in said["messages"]), name


def test_three_things_are_told_apart_in_words():
    by_kind: dict = {}
    for case in _advising_cases():
        # The first case of each kind is the one that says it alone.
        by_kind.setdefault(case["advisory"]["kinds"][0], runner_api.evidence_advisory(
            _record(case["result"])))
    assert "no longer matches" in by_kind["discrepancy"]["messages"][0]
    assert "archive the record names as the run's evidence" in by_kind["discrepancy"]["messages"][0]
    assert "differs from an earlier verified archive" in \
        by_kind["departsFromVerified"]["messages"][0]
    assert "person accepted" in by_kind["acceptedAsItStands"]["messages"][0]
    assert "without being compared" in by_kind["replacementNotCompared"]["messages"][0]
    assert "no longer on the server" in \
        by_kind["unavailableEvidenceBundles"]["messages"][0]


# --- the composite run ----------------------------------------------------------------

@pytest.mark.parametrize("case", _advising_cases(), ids=lambda case: case["case"])
def test_run_imports_and_says_what_the_record_advises(
        workspace, script, evidence_archive, capsys, monkeypatch, case):
    _answered_with(monkeypatch, script, _record(case["result"]))
    code, document, stderr = machine._run([STUDY, "--runner", RUNNER_URL], capsys,
                                          root=workspace)
    # An advisory, never a refusal.
    assert code == 0 and document["state"] == "ready", document
    result = document["result"]
    assert result["imported"] is True and result["outcome"] == "succeeded"
    advisory = result["evidenceAdvisory"]
    assert advisory["kinds"] == case["advisory"]["kinds"]
    assert advisory["files"] == case["advisory"]["files"]
    for sentence in advisory["messages"]:
        assert f"run[import]: about this evidence: {sentence}" in stderr
    # Kept with the run, and there when the workspace is opened again.
    stamp = _provenance(result["importedRunDirectory"])
    assert stamp["evidenceAdvisory"] == advisory
    machine._quiet_client(["--root", workspace, "experiment", "list"])
    assert _provenance(result["importedRunDirectory"])["evidenceAdvisory"] == advisory


def test_run_with_nothing_to_advise_says_nothing_more(
        workspace, script, evidence_archive, capsys, monkeypatch):
    [plain] = [case for case in _shared_cases()
               if case["case"] == "ready, beside the archive it speaks for"]
    _answered_with(monkeypatch, script, _record(plain["result"]))
    code, document, stderr = machine._run([STUDY, "--runner", RUNNER_URL], capsys,
                                          root=workspace)
    assert code == 0 and document["result"]["imported"] is True
    assert "evidenceAdvisory" not in document["result"]
    assert "about this evidence" not in stderr
    assert "evidenceAdvisory" not in _provenance(
        document["result"]["importedRunDirectory"])


def test_the_reviewed_case_a_later_archive_lacking_a_verified_file(
        tmp_path, workspace, script, capsys, monkeypatch):
    """The review's trace, with the engine's own record: a verified file
    was removed, the job packaged itself again, and the engine said so on
    the record. The client imports that archive and says which file."""
    engine = tmp_path / "engine"
    engine.mkdir()
    _root, records, path, job_id, run, jobs, decided = departs._decided(
        engine, monkeypatch)
    departs._damage(run, "removed")
    newest = departs._the_job_packages_itself_again(jobs, records, path, job_id, run)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    result = jobs.get(job_id).result
    assert result["evidenceReadiness"]["departsFromVerified"]["missing"] == [
        "added-later.json"]
    script.archive_source = newest["bundlePath"]
    _answered_with(monkeypatch, script, _record(result))

    code, document, stderr = machine._run([STUDY, "--runner", RUNNER_URL], capsys,
                                          root=workspace)
    assert code == 0 and document["result"]["imported"] is True, document
    advisory = document["result"]["evidenceAdvisory"]
    assert advisory["kinds"][0] == "departsFromVerified"
    assert advisory["departsFromVerified"]["missing"] == ["added-later.json"]
    assert advisory["departsFromVerified"]["earlier"]["bundleSha256"] == \
        decided["bundleSha256"]
    assert "added-later.json" in stderr
    assert _provenance(document["result"]["importedRunDirectory"])[
        "evidenceAdvisory"] == advisory


# --- `steerlab runner evidence` --------------------------------------------------------

def test_runner_evidence_says_it_with_the_download(tmp_path, capsys, monkeypatch):
    [case] = [one for one in _advising_cases()
              if one["advisory"]["kinds"] == ["departsFromVerified"]]
    record = _record(case["result"])
    archive = tmp_path / "home.tar.gz"
    monkeypatch.setattr(runner_api.RunnerClient, "job", lambda self, job_id: record)
    monkeypatch.setattr(
        runner_api.RunnerClient, "download_bundle",
        lambda self, **kwargs: (archive.write_bytes(b"bytes"), {
            "path": str(archive), "sha256": "00" * 32, "bytes": 5,
            "remotePath": kwargs["remote_path"]})[1])
    monkeypatch.delenv(client_cli.RUNNER_TOKEN_ENV, raising=False)
    code = client_cli.main(["runner", "evidence", "job-0001", "--runner", RUNNER_URL,
                            "--out", str(archive), "--root", str(tmp_path), "--json"])
    captured = capsys.readouterr()
    document = json.loads(captured.out)
    assert code == 0, document
    assert document["result"]["evidenceAdvisory"]["files"] == case["advisory"]["files"]
    assert "added-later.json" in captured.err
