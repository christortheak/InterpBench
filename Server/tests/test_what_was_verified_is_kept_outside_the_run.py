"""What was verified as a run's evidence is kept, outside the run.

Every path that decides which archive is a run's evidence used to compare
an archive with the run directory as it is now, and nothing durable said
what had been verified before (a fourth review of the controller,
2026-12-19, D1 to D3 and D5). The job store now keeps the member names and
hashes last established for each run (``DurableJobStore.evidence_baseline``),
and every path goes by them (``experiment.evidence_decision``).

Here: where that account is kept and what a record says of it; what is
done where nothing was kept and the archive a record names cannot be
consulted; what becomes of a request an earlier release left in the
store; and what a pipeline's ledger has to name for a completed stage.
"""
import json
import os
import sqlite3

import pytest

from steerlab_server.experiment import bundles, evidence_publication

import test_a_persons_word_is_for_one_receipt as word
import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_one_publication_rule_for_a_runs_archive as rule
import test_sharding as fanout
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    WEIGHTS, _controller, _tree)


def _a_run_one_record_names(tmp_path, monkeypatch):
    """A finished run that was never split, with the archive its job made
    of it on its record: nothing but that archive says what the run held."""
    root, _shards, run, whole = repaired._merged_study(tmp_path, monkeypatch)
    first = bundles.package_evidence(run)
    job = _controller(tmp_path).record_external(
        "study-run", status="succeeded", executor="local",
        result={"runDirectory": run, "evidenceBundle": first})
    return root, job.id, run, whole, first


def _members(archive):
    _meta, carried = bundles.read_evidence_archive(archive["bundlePath"])
    return {name: digest for name, digest in carried.items()
            if name.startswith("runs/")}


def test_what_an_archive_holds_is_kept_in_the_store_and_summed_on_the_record(
        tmp_path, monkeypatch):
    from steerlab_server.experiment import evidence_decision
    root, job_id, run, whole, first = _a_run_one_record_names(tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    assert jobs.store.evidence_baseline(run) is None
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()

    kept = jobs.store.evidence_baseline(run)
    assert kept.members == _members(first) and kept.basis == "archive"
    assert (kept.bundle_path, kept.bundle_sha256) == (
        first["bundlePath"], first["bundleSha256"])
    said = jobs.get(job_id).result["evidenceReadiness"]
    assert said["state"] == "ready"
    assert said["verified"]["basis"] == "archive"
    assert said["verified"]["members"] == len(kept.members)
    assert said["verified"]["manifestSha256"] == evidence_decision.manifest_sha256(
        kept.members)
    # Outside the run: nothing was written into it, and the record carries
    # a summary, not the list.
    assert archives._archives(run) == [os.path.basename(first["bundlePath"])]
    assert {name: held for name, held in _tree(run).items()
            if name != os.path.basename(first["bundlePath"])} == whole
    assert "members" not in json.dumps(
        {key: value for key, value in said.items() if key != "verified"})
    # A controller that starts later goes by the same account.
    assert _controller(tmp_path).store.evidence_baseline(run).members == kept.members


def test_a_torn_archive_with_nothing_else_on_record_is_not_made_again_from_the_run(
        tmp_path, monkeypatch, capsys):
    """The record names an archive, its bytes cannot be read, and nothing
    else says what the run held. The directory as it is now is then no
    comparison: an archive of it would call files verified that nobody
    verified. It used to be made, and named ready."""
    root, job_id, run, whole, first = _a_run_one_record_names(tmp_path, monkeypatch)
    torn = fanout._read(first["bundlePath"])
    with open(first["bundlePath"], "wb") as handle:
        handle.write(torn[:len(torn) // 2])
    with open(os.path.join(run, WEIGHTS), "wb") as handle:
        handle.write(b"not what the run wrote")
    before = archives._archives(run)

    jobs = _controller(tmp_path)
    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(run)})
    # Behaviour first: no archive of the changed run is answered or made.
    assert answer.status_code == 409, answer.json()
    assert archives._archives(run) == before
    said = answer.json()["evidenceReadiness"]
    assert said["state"] == "unconfirmed"
    assert said["repair"]["command"].endswith("--as-it-stands")
    record = jobs.get(job_id).result
    assert "evidenceBundle" not in record
    assert record["evidenceReadiness"]["state"] == "unconfirmed"
    again = _controller(tmp_path)
    again.run_merge_pass()
    assert "evidenceBundle" not in again.get(job_id).result
    assert archives._archives(run) == before

    # The way on is a person's word, for the archive they are given.
    approved = word._a_persons_word(tmp_path, monkeypatch, capsys, run)
    after = _controller(tmp_path)
    after.run_merge_pass()
    record = after.get(job_id).result
    assert (record["evidenceBundle"]["bundlePath"],
            record["evidenceBundle"]["bundleSha256"]) == (
        approved["bundlePath"], approved["bundleSha256"])
    took = record["evidenceReadiness"]["acceptedAsItStands"]
    assert (took["bundlePath"], took["bundleSha256"]) == (
        approved["bundlePath"], approved["bundleSha256"])


def test_a_request_an_earlier_release_left_is_a_word_for_no_archive(
        tmp_path, monkeypatch):
    """Before this release a request was a directory and a flag. One left
    in the store with the flag set names no archive, so it is nobody's
    word for any: it is answered as a plain check, and a run its parts
    contradict stays unconfirmed. It used to have the directory packaged
    as it was found, and that archive named ready on the person's word."""
    root, parent_id, merged, evidence = word._an_unconfirmed_run(tmp_path, monkeypatch)
    before = archives._archives(merged)
    with sqlite3.connect(str(tmp_path / "jobs.sqlite")) as connection:
        connection.execute(
            "INSERT INTO evidence_check_requests (run_directory, requested_at, "
            "as_it_stands) VALUES (?, ?, 1)", (os.path.realpath(merged), 7.0))

    jobs = _controller(tmp_path)
    jobs.run_merge_pass()
    record = jobs.get(parent_id).result
    assert "evidenceBundle" not in record
    assert archives._archives(merged) == before
    assert record["evidenceReadiness"]["state"] == "unconfirmed"
    assert "acceptedAsItStands" not in record["evidenceReadiness"]
    assert jobs.store.evidence_check_requests() == []
    with sqlite3.connect(str(tmp_path / "jobs.sqlite")) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM evidence_check_requests").fetchone() == (0,)


def test_each_request_is_kept_with_the_archive_it_is_about(tmp_path, monkeypatch):
    jobs = _controller(tmp_path)
    run = str(tmp_path / "runs" / "a-run")
    jobs.store.request_evidence_check(run)
    jobs.store.request_evidence_check(run, as_it_stands=True, receipt={
        "bundlePath": "/somewhere/a-run.evidence-bundle.tar.gz",
        "bundleSha256": "ab" * 32, "runID": "a-run"})
    jobs.store.request_evidence_check(run)
    plain, worded, later = jobs.store.evidence_check_requests()
    assert [one["asItStands"] for one in (plain, worded, later)] == [
        False, True, False]
    assert (worded["bundlePath"], worded["bundleSha256"], worded["runID"]) == (
        "/somewhere/a-run.evidence-bundle.tar.gz", "ab" * 32, "a-run")
    assert plain["bundlePath"] is None and later["bundleSha256"] is None
    jobs.store.clear_evidence_check(worded["id"])
    assert [one["id"] for one in jobs.store.evidence_check_requests()] == [
        plain["id"], later["id"]]


# --- what a ledger names for a completed stage -------------------------------------------

def _ledger_with(pipeline, stage, entry):
    path = os.path.join(pipeline, "pipeline.json")
    with open(path, encoding="utf-8") as handle:
        ledger = json.load(handle)
    ledger["stages"] = [*ledger["stages"], stage]
    ledger["stageResults"][stage] = entry
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(ledger, handle, indent=2, sort_keys=True)
    return ledger


@pytest.mark.parametrize("entry", ["no directory named", "an empty directory"])
def test_a_completed_stage_that_writes_a_run_names_one_that_holds_something(
        tmp_path, monkeypatch, entry):
    """A stage the ledger calls completed, with no run directory or an
    empty one, used to pass: an archive without the stage's whole output
    was made and called complete."""
    parent, merged, pipeline, whole = archives._run_only_pipeline(
        tmp_path, monkeypatch)
    said = {"status": "completed"}
    if entry == "an empty directory":
        later = os.path.join(os.path.dirname(merged), "an-analysis-with-nothing-in-it")
        os.makedirs(later)
        with open(os.path.join(pipeline, "pipeline.json"), encoding="utf-8") as handle:
            named = json.load(handle)["stageResults"]["run"]["runDirectory"]
        said["runDirectory"] = named.replace(os.path.basename(merged),
                                             os.path.basename(later))
    _ledger_with(pipeline, "analyze", said)
    before = archives._archives(pipeline)
    with pytest.raises(evidence_publication.EvidenceNotPublished) as refused:
        evidence_publication.publish(pipeline, must_be_complete=True)
    assert archives._archives(pipeline) == before
    assert "pipeline.json" in refused.value.affected_files
    assert any("analyze" in reason for reason in refused.value.reasons)


def test_a_stage_that_mints_agents_is_not_held_to_a_run_directory(
        tmp_path, monkeypatch):
    """Promotion writes agents, which the ledger names one by one, and no
    run of its own: it is left alone."""
    parent, merged, pipeline, whole = archives._run_only_pipeline(
        tmp_path, monkeypatch)
    _ledger_with(pipeline, "promote", {"status": "completed", "concepts": {}})
    evidence, reused = evidence_publication.publish(pipeline, must_be_complete=True)
    assert reused is False and os.path.isfile(evidence["bundlePath"])
