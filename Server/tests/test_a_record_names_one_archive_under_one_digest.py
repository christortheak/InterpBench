"""A record names an archive under one digest, in every place it names it.

A job's record can name its archive in three places, and its readiness
account repeats the pair. Both clients refuse a record that names ONE path
under TWO digests with nothing to say which, and the repair they print is
``steerlab-server bundle evidence <run-dir>``. That repair did nothing for
such a record: the command compared the first place's reference with the
archive it answered, by path, found the record "in line", and asked the
controller for nothing. A job that did not succeed was never looked at at
all, and its partial archive is the one file of this kind that IS written
again under the same path (a fourth review of the controller, 2026-12-19,
D5, and a reading of the readers' fixes for it).

Now a record is in line only when every place that names an archive, and
the readiness account, name the one pair that is the run's evidence; the
controller brings the record of a job that did not succeed to the bytes
that are on disk, and keeps the pair that is gone as history; and a
controller that starts finds such records by itself.
"""
import copy
import json
import os

import pytest

from steerlab_server.client import runner as runner_api
from steerlab_server.experiment import bundles

import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_a_repaired_runs_archive_is_the_repaired_run as archives
from test_a_repaired_merge_holds_everything_a_merge_writes import _controller
from test_sharding import fake_slurm  # noqa: F401 - fixture

STALE = "cd" * 32
PLACES = ("", "runResult", "result")


def _command(tmp_path, monkeypatch, capsys, *words):
    """``steerlab-server bundle evidence <words>``: exit code, what it
    printed, and what it said beside it."""
    from steerlab_server import cli
    monkeypatch.setenv("STEERLAB_JOBS_DB", str(tmp_path / "jobs.sqlite"))
    capsys.readouterr()
    code = cli.main(["bundle", "evidence", *words])
    told = capsys.readouterr()
    return code, told.out, told.err


def _named(result):
    """Every (path, digest) a record's result names as its archive, by
    where: the three places, and each place's readiness account."""
    found = {}
    for where in PLACES:
        place = result if not where else result.get(where)
        if not isinstance(place, dict):
            continue
        reference = place.get("evidenceBundle")
        if isinstance(reference, dict):
            found[where or "root"] = (reference.get("bundlePath"),
                                      reference.get("bundleSha256"))
        said = place.get("evidenceReadiness")
        if isinstance(said, dict) and said.get("bundlePath"):
            found[(where or "root") + ".readiness"] = (
                said.get("bundlePath"), said.get("bundleSha256"))
    return found


def _as_a_client_reads(job):
    """The record as either client reads it, by the readers' own rule where
    this checkout carries it (``client.runner``): no conflict, and the
    digest it would fetch under."""
    record = {"id": job.id, "status": job.status, "result": job.result}
    conflict = getattr(runner_api, "evidence_conflict", None)
    choice = getattr(runner_api, "_evidence_choice", None)
    if conflict is None or choice is None:
        return None
    assert conflict(record) is None
    reference, _conflict = choice(record)
    return reference


def _conflicted(tmp_path, monkeypatch, stale_at, *, status="succeeded"):
    """A finished split run whose record names its archive, intact on disk,
    under two digests: the real one, and another at ``stale_at``."""
    root, _shards, parent_id, merged, whole, evidence = archives._succeeded(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    if stale_at == "readiness":
        # A record the controller has examined, whose account then names
        # the path under another digest.
        jobs.store.request_evidence_check(merged)
        jobs.run_merge_pass()
    parent = jobs.get(parent_id)
    result = copy.deepcopy(parent.result)
    stale = {**evidence, "bundleSha256": STALE}
    if stale_at == "runResult":
        result["runResult"] = {"runDirectory": merged, "evidenceBundle": stale}
    elif stale_at == "root":
        result["runResult"] = {"runDirectory": merged,
                               "evidenceBundle": dict(evidence)}
        result["evidenceBundle"] = stale
    else:
        assert result["evidenceReadiness"]["bundleSha256"] == evidence["bundleSha256"]
        result["evidenceReadiness"]["bundleSha256"] = STALE
    parent.result = result
    parent.status = status
    jobs.store.update(parent)
    assert len(set(_named(result).values())) == 2
    return root, parent_id, merged, whole, evidence


@pytest.mark.parametrize("stale_at", ["runResult", "root", "readiness"])
def test_the_command_brings_a_record_that_names_one_path_under_two_digests_into_line(
        tmp_path, monkeypatch, capsys, stale_at):
    root, parent_id, merged, whole, evidence = _conflicted(
        tmp_path, monkeypatch, stale_at)
    kept = archives._kept(evidence["bundlePath"])

    code, out, _said = _command(tmp_path, monkeypatch, capsys, merged)
    assert code == 0
    answered = json.loads(out)
    assert (answered["bundlePath"], answered["bundleSha256"], answered["reused"]) == (
        evidence["bundlePath"], evidence["bundleSha256"], True)
    # A controller that starts afterwards answers what the command asked.
    jobs = _controller(tmp_path)
    jobs.run_merge_pass()

    job = jobs.get(parent_id)
    named = _named(job.result)
    assert set(named.values()) == {
        (evidence["bundlePath"], evidence["bundleSha256"])}, named
    assert "root" in named and "root.readiness" in named
    assert job.result["evidenceReadiness"]["state"] == "ready"
    assert STALE not in json.dumps(
        {key: value for key, value in job.result.items()
         if key != "unavailableEvidenceBundles"})
    # The archive is the one that was there, and it is the whole run.
    assert archives._kept(evidence["bundlePath"]) == kept
    assert archives._archives(merged) == [os.path.basename(evidence["bundlePath"])]
    reference = _as_a_client_reads(job)
    if reference is not None:
        assert reference["bundleSha256"] == bundles.sha256_file(
            evidence["bundlePath"])
    assert archives._imported(
        tmp_path, job.result["evidenceBundle"], os.path.basename(merged)) == whole
    # And once in line, the command asks for nothing more.
    code, _out, _said = _command(tmp_path, monkeypatch, capsys, merged)
    assert code == 0
    assert _controller(tmp_path).store.evidence_check_requests() == []


@pytest.mark.parametrize("stale_at", ["runResult", "root"])
def test_a_controller_that_starts_finds_such_a_record_by_itself(
        tmp_path, monkeypatch, stale_at):
    """Nobody has to run the command first: after a controller's first
    pass no record names one path under two digests, so no listing can
    offer an archive that a record names that way."""
    root, parent_id, merged, whole, evidence = _conflicted(
        tmp_path, monkeypatch, stale_at)
    jobs = _controller(tmp_path)
    jobs.run_merge_pass()
    job = jobs.get(parent_id)
    assert set(_named(job.result).values()) == {
        (evidence["bundlePath"], evidence["bundleSha256"])}
    _as_a_client_reads(job)


def _failed_with_a_partial(tmp_path, monkeypatch, *, running=False):
    """A job that failed twice in one run: its partial archive was written
    again under the same path, and the record names the path under the
    digest of the first writing in one place and of the second in another."""
    root, _shards, run, _whole = repaired._merged_study(tmp_path, monkeypatch)
    first = bundles.package_evidence(run, failure={"error": "the first failure"})
    with open(os.path.join(run, "late.txt"), "w", encoding="utf-8") as handle:
        handle.write("written before the second failure")
    second = bundles.package_evidence(run, failure={"error": "the second failure"})
    assert first["bundlePath"] == second["bundlePath"]
    assert first["bundleSha256"] != second["bundleSha256"]
    assert ".partial." in os.path.basename(second["bundlePath"])
    job = _controller(tmp_path).record_external(
        "study-run", status="running" if running else "failed", executor="local",
        result={"evidenceBundle": first,
                "runResult": {"runDirectory": run, "evidenceBundle": second}})
    return root, job.id, run, first, second


def test_a_failed_jobs_record_is_brought_to_the_partial_archive_that_is_on_disk(
        tmp_path, monkeypatch, capsys):
    root, job_id, run, first, second = _failed_with_a_partial(tmp_path, monkeypatch)
    kept = archives._kept(second["bundlePath"])

    code, out, said = _command(tmp_path, monkeypatch, capsys, run)
    assert code == 0
    # The command does not answer as though this record were now in line
    # with the archive it printed: it says which record, and what happens.
    assert job_id in said and "did not succeed" in said
    assert "on disk" in said
    jobs = _controller(tmp_path)
    jobs.run_merge_pass()

    job = jobs.get(job_id)
    assert job.status == "failed"
    assert set(_named(job.result).values()) == {
        (second["bundlePath"], second["bundleSha256"])}
    # A failure's partial archive is nobody's ready evidence, and the
    # archive the command made of the run's files is not this job's.
    assert "evidenceReadiness" not in job.result
    assert archives._kept(second["bundlePath"]) == kept
    # The pair that is gone is history, and is said to be gone.
    [gone] = job.result["unavailableEvidenceBundles"]
    assert (gone["bundlePath"], gone["bundleSha256"]) == (
        first["bundlePath"], first["bundleSha256"])
    assert gone["why"] and gone["since"]
    _as_a_client_reads(job)
    # Asked again, nothing more is asked of the controller.
    _code, _out, said = _command(tmp_path, monkeypatch, capsys, run)
    assert "did not succeed" not in said
    assert _controller(tmp_path).store.evidence_check_requests() == []


def test_a_failed_jobs_record_is_found_by_a_controller_that_starts(
        tmp_path, monkeypatch):
    root, job_id, run, first, second = _failed_with_a_partial(tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    jobs.run_merge_pass()
    job = jobs.get(job_id)
    assert set(_named(job.result).values()) == {
        (second["bundlePath"], second["bundleSha256"])}
    assert job.status == "failed" and "evidenceReadiness" not in job.result


def test_two_digests_for_a_partial_archive_that_is_gone_are_both_history(
        tmp_path, monkeypatch, capsys):
    """Nothing on the server says which bytes the path held, and neither
    can be fetched: the record names no archive, and keeps both pairs."""
    root, job_id, run, first, second = _failed_with_a_partial(tmp_path, monkeypatch)
    os.unlink(second["bundlePath"])
    jobs = _controller(tmp_path)
    jobs.run_merge_pass()
    job = jobs.get(job_id)
    assert _named(job.result) == {}
    assert sorted(one["bundleSha256"]
                  for one in job.result["unavailableEvidenceBundles"]) == sorted(
        [first["bundleSha256"], second["bundleSha256"]])
    _as_a_client_reads(job)


def test_a_failed_jobs_record_that_names_what_is_on_disk_is_left_alone(
        tmp_path, monkeypatch, capsys):
    root, job_id, run, first, second = _failed_with_a_partial(tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    job = jobs.get(job_id)
    job.result = {"evidenceBundle": dict(second),
                  "runResult": {"runDirectory": run, "evidenceBundle": dict(second)}}
    jobs.store.update(job)
    before = copy.deepcopy(job.result)

    code, _out, said = _command(tmp_path, monkeypatch, capsys, run)
    assert code == 0 and "did not succeed" not in said
    jobs = _controller(tmp_path)
    assert jobs.store.evidence_check_requests() == []
    jobs.run_merge_pass()
    assert jobs.get(job_id).result == before


def test_a_job_that_is_still_running_keeps_its_own_record(
        tmp_path, monkeypatch, capsys):
    """A job that has not ended writes its own record when it does: what
    it names meanwhile is not the controller's to bring anywhere."""
    root, job_id, run, first, second = _failed_with_a_partial(
        tmp_path, monkeypatch, running=True)
    before = copy.deepcopy(_controller(tmp_path).get(job_id).result)
    _code, _out, said = _command(tmp_path, monkeypatch, capsys, run)
    assert "did not succeed" not in said
    jobs = _controller(tmp_path)
    jobs._apply_evidence_check_requests()
    assert jobs.get(job_id).result == before
