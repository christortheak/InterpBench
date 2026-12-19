"""What a record's own archive says of a run is not lost to a decision that
could not be made, or to a digest that changed.

An independent reading of the one decision about a run's evidence
(2026-12-19) found two ways an archive of a damaged run still became the
run's evidence, both outside the first tests:

* A decision that failed before anything was on record (a read error, a
  store that was locked) left the record ``retrying`` with its archive
  withheld. A withheld archive seeded nothing, so the retry went by the
  directory as it was by then: a file lost in between was missing from a
  new archive that the record called ready.
* A record from before there was an account, whose archive at its path
  had another digest than recorded (compressed again in place), seeded
  nothing either: the archive was readable, held the run, and was passed
  over, and the damaged directory was packaged beside it.

In both, the archive the record named is the earlier word about what the
run held, and it stands against the directory. Also here: a store that
cannot take the account does not fail a run that merged; advice never
names a command that would be refused; and a pair that is no longer to be
had is listed as that, wherever the run's evidence is now.
"""
import os
import sqlite3

import pytest

from steerlab_server.experiment import bundles, evidence_decision

import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_a_retry_is_held_to_what_was_verified_not_to_todays_directory as retried
import test_a_verified_archive_is_not_superseded_by_a_run_that_lost_files as lost
import test_an_archive_is_its_path_and_its_digest as identity
import test_one_publication_rule_for_a_runs_archive as rule
import test_sharding as fanout
import test_what_was_verified_is_kept_outside_the_run as kept
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    NAME, WEIGHTS, _controller)
from test_sharding import fake_slurm  # noqa: F401 - fixture


def _one_read_fails(monkeypatch):
    """The first reading of a run's files fails, as a filesystem that
    stalls does; every later one is as it is."""
    read, calls = evidence_decision.directory_members, []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise OSError(5, "Input/output error")
        return read(*args, **kwargs)
    monkeypatch.setattr(evidence_decision, "directory_members", flaky)


def _holds(reference, run_id):
    _meta, carried = bundles.read_evidence_archive(reference["bundlePath"])
    prefix = f"runs/{run_id}/"
    return sorted(name[len(prefix):] for name in carried if name.startswith(prefix))


def test_a_file_lost_while_a_decision_is_retried_is_not_dropped_from_the_evidence(
        tmp_path, monkeypatch):
    root, job_id, run, whole, first = kept._a_run_one_record_names(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    _one_read_fails(monkeypatch)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    said = jobs.get(job_id).result["evidenceReadiness"]
    assert said["state"] == "retrying"
    assert [lost._pair(one) for one in said["withheld"]] == [lost._pair(first)]

    victim = sorted(name for name in whole if name != "report.json")[0]
    os.unlink(os.path.join(run, victim))
    again = retried._restarted(tmp_path)
    again.run_merge_pass()

    job = again.get(job_id)
    said = job.result["evidenceReadiness"]
    assert said["state"] == "ready"
    # The archive the job made, which holds the file, is the run's
    # evidence; nothing was made of the directory without it.
    assert lost._pair(job.result["evidenceBundle"]) == lost._pair(first)
    assert victim in said["discrepancy"]["affectedFiles"]
    assert archives._archives(run) == [os.path.basename(first["bundlePath"])]
    assert archives._imported(
        tmp_path, job.result["evidenceBundle"], os.path.basename(run)) == whole


@pytest.mark.parametrize("damaged", [True, False])
def test_a_table_lost_while_a_pipelines_first_decision_is_retried_stays_in_the_evidence(
        tmp_path, monkeypatch, damaged):
    jobs, parent_id, merged, pipeline, whole, made = rule._a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="whole")
    later = lost._analysis(merged)
    # As a merge leaves it before the chain ends: only what the parts
    # proved of the merged run is on record.
    jobs.store.forget_evidence_baseline(pipeline)
    jobs._establish_from_parts(pipeline, merged)
    _one_read_fails(monkeypatch)
    jobs._reconcile_shard_parents()
    assert jobs.get(parent_id).result["evidenceReadiness"]["state"] == "retrying"
    if damaged:
        lost._table_removed(pipeline, later)
    again = retried._restarted(tmp_path)
    again.run_merge_pass()

    job = again.get(parent_id)
    said = job.result["evidenceReadiness"]
    assert said["state"] == "ready"
    assert lost._pair(job.result["evidenceBundle"]) == lost._pair(made)
    assert bool(said.get("discrepancy")) == damaged
    assert lost.TABLE in _holds(job.result["evidenceBundle"], os.path.basename(later))
    assert archives._archives(pipeline) == [os.path.basename(made["bundlePath"])]


@pytest.mark.parametrize("damage", ["removed", "changed"])
def test_an_archive_compressed_again_in_place_still_speaks_for_a_run_with_no_account(
        tmp_path, monkeypatch, damage):
    jobs, root, parent_id, merged, whole, named, _earlier = identity._a_recorded_run(
        tmp_path, monkeypatch, identity.RUNS[0])
    on_disk = identity._recompressed_in_place(tmp_path, named["bundlePath"])
    assert on_disk != named["bundleSha256"]
    path = os.path.join(merged, WEIGHTS)
    if damage == "removed":
        os.unlink(path)
    else:
        with open(path, "wb") as handle:
            handle.write(b"other bytes")

    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(merged)})
    assert answer.status_code == 200, answer.json()
    body = answer.json()
    # The archive that is there, under the digest it has: it holds the
    # weights the run wrote, and nothing was made of the damaged run.
    assert (body["bundlePath"], body["bundleSha256"], body["reused"]) == (
        named["bundlePath"], on_disk, True)
    assert WEIGHTS in body["discrepancy"]["affectedFiles"]
    assert archives._archives(merged) == [os.path.basename(named["bundlePath"])]
    assert retried._archives_holding(merged, WEIGHTS, whole[WEIGHTS]) == [
        os.path.basename(named["bundlePath"])]

    jobs._reconcile_shard_parents()
    record = jobs.get(parent_id).result
    offered = record.get("evidenceBundle")
    # Whatever the controller then decides with the parts, the record
    # never offers an archive that lacks the weights or holds the others.
    assert archives._archives(merged) == [os.path.basename(named["bundlePath"])]
    if offered is not None:
        assert lost._pair(offered) == (named["bundlePath"], on_disk)
        assert archives._imported(
            tmp_path, offered, os.path.basename(merged))[WEIGHTS] == whole[WEIGHTS]
        # The pair the record gave before is history, and is not called
        # superseded: no file has that digest.
        assert [lost._pair(one) for one in record["unavailableEvidenceBundles"]] == [
            lost._pair(named)]
        assert not record.get("supersededEvidenceBundles")


def test_the_parts_are_still_consulted_after_a_request_was_answered(
        tmp_path, monkeypatch):
    """A request answers before the controller has held a split run to
    its parts. What it puts on record does not stand in for that: the
    weights the run lost are put back from the parts by the check."""
    jobs, root, parent_id, merged, whole, named, _earlier = identity._a_recorded_run(
        tmp_path, monkeypatch, identity.RUNS[0])
    from steerlab_server.api.jobs import package_evidence_on_demand
    answered, _bring = package_evidence_on_demand(
        merged, jobs.list(), store=jobs.store)
    assert lost._pair(answered) == lost._pair(named)
    os.unlink(os.path.join(merged, WEIGHTS))
    jobs.store.request_evidence_check(merged)
    jobs.run_merge_pass()
    record = jobs.get(parent_id).result
    assert record["evidenceReadiness"]["state"] == "ready"
    assert "discrepancy" not in record["evidenceReadiness"]
    assert fanout._read(os.path.join(merged, WEIGHTS)) == whole[WEIGHTS]
    assert jobs.store.evidence_baseline(merged).basis in ("parts", "archive")


def test_a_pair_that_is_gone_is_not_called_superseded_when_the_evidence_moves_on(
        tmp_path, monkeypatch):
    """The record named a path under a digest the file no longer has, and
    the run then gained a file, so its evidence is a new archive. What is
    superseded is the file that is there, under the digest it has; the
    pair the record gave is not to be had, and is listed as that."""
    jobs, root, parent_id, merged, whole, named, _earlier = identity._a_recorded_run(
        tmp_path, monkeypatch, identity.RUNS[0])
    on_disk = identity._recompressed_in_place(tmp_path, named["bundlePath"])
    with open(os.path.join(merged, "late.txt"), "w", encoding="utf-8") as handle:
        handle.write("late")
    jobs.store.request_evidence_check(merged)
    jobs.run_merge_pass()
    record = jobs.get(parent_id).result
    assert record["evidenceReadiness"]["state"] == "ready"
    assert record["evidenceBundle"]["bundlePath"] != named["bundlePath"]
    assert [lost._pair(one) for one in record["supersededEvidenceBundles"]] == [
        (named["bundlePath"], on_disk)]
    assert [lost._pair(one) for one in record["unavailableEvidenceBundles"]] == [
        lost._pair(named)]
    for one in record["supersededEvidenceBundles"]:
        assert bundles.sha256_file(one["bundlePath"]) == one["bundleSha256"]


@pytest.mark.parametrize("nth", [1, 2])
def test_a_store_that_cannot_take_the_account_does_not_fail_a_run_that_merged(
        tmp_path, monkeypatch, nth):
    root, shards = repaired._study(tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    parent, _children = fanout._record_fanout(
        jobs, tmp_path, NAME, root, shards, status="running",
        package_evidence=True)
    write, calls = jobs.store.set_evidence_baseline, []

    def locked(*args, **kwargs):
        calls.append(1)
        if len(calls) == nth:
            raise sqlite3.OperationalError("database is locked")
        return write(*args, **kwargs)
    monkeypatch.setattr(jobs.store, "set_evidence_baseline", locked)
    jobs._reconcile_shard_parents()
    assert len(calls) >= nth

    stored = _controller(tmp_path).get(parent.id)
    assert stored.status == "succeeded", stored.error
    merged = stored.result["runDirectory"]
    assert stored.result["evidenceReadiness"]["state"] in ("ready", "retrying")
    # Whatever the first pass could not put on record, a later one does.
    monkeypatch.undo()
    again = _controller(tmp_path)
    again.store.request_evidence_check(merged)
    again.run_merge_pass()
    record = again.get(parent.id).result
    assert record["evidenceReadiness"]["state"] == "ready"
    assert again.store.evidence_baseline(merged) is not None
    assert WEIGHTS in _holds(record["evidenceBundle"], os.path.basename(merged))


@pytest.mark.parametrize("nth", [1, 2])
def test_a_store_that_cannot_take_the_account_leaves_no_earlier_one_the_last_word(
        tmp_path, monkeypatch, nth):
    """The same store, with an account of an EARLIER archive in it (an
    independent review, 2026-12-19: the test above starts with none, and
    asserted nothing of what the final archive holds). The run gains a
    file and its evidence is decided again while the store cannot take
    the account: the record comes to name the new archive, and the store
    still holds the account of the one before. The gained file is then
    lost. The earlier account is not the last word against the archive
    the record names: that archive stays the run's evidence, the loss is
    said, and no archive without the file takes its place."""
    jobs, root, parent_id, merged, whole, named, _earlier = identity._a_recorded_run(
        tmp_path, monkeypatch, identity.RUNS[0])
    run_id = os.path.basename(merged)
    from steerlab_server.api.jobs import package_evidence_on_demand
    answered, _bring = package_evidence_on_demand(
        merged, jobs.list(), store=jobs.store)
    assert lost._pair(answered) == lost._pair(named)
    before = jobs.store.evidence_baseline(merged)
    assert before is not None and before.bundle_sha256 == named["bundleSha256"]
    with open(os.path.join(merged, "late.txt"), "w", encoding="utf-8") as handle:
        handle.write("late")

    write, calls = jobs.store.set_evidence_baseline, []

    def locked(*args, **kwargs):
        calls.append(1)
        if len(calls) >= nth:
            raise sqlite3.OperationalError("database is locked")
        return write(*args, **kwargs)
    monkeypatch.setattr(jobs.store, "set_evidence_baseline", locked)
    jobs.store.request_evidence_check(merged)
    jobs.run_merge_pass()
    monkeypatch.undo()
    record = jobs.get(parent_id).result
    # The archive is verified and named whether or not the store took its
    # account: the pass ends ready, on the new archive.
    assert record["evidenceReadiness"]["state"] == "ready", record[
        "evidenceReadiness"]
    later = record["evidenceBundle"]
    assert later["bundlePath"] != named["bundlePath"]
    assert "late.txt" in _holds(later, run_id)

    os.unlink(os.path.join(merged, "late.txt"))
    for _ in range(3):
        again = _controller(tmp_path)
        again.store.request_evidence_check(merged)
        again.run_merge_pass()
        record = again.get(parent_id).result
        assert record["evidenceReadiness"]["state"] == "ready", record[
            "evidenceReadiness"]
        assert lost._pair(record["evidenceBundle"]) == lost._pair(later)
        assert record["evidenceReadiness"]["discrepancy"]["affectedFiles"] == [
            "late.txt"]
        # What the final archive holds: the whole run as it was verified.
        held = _holds(record["evidenceBundle"], run_id)
        assert "late.txt" in held and WEIGHTS in held
        assert sorted(set(held) - {"late.txt"}) == sorted(whole)
        assert archives._archives(merged) == sorted(
            os.path.basename(one["bundlePath"]) for one in (named, later))
        stored = again.store.evidence_baseline(merged)
        assert stored.bundle_sha256 == later["bundleSha256"]


@pytest.mark.parametrize("change", [lost._path_dropped, lost._directory_removed],
                         ids=["path_dropped", "directory_removed"])
def test_a_discrepancy_does_not_advise_a_command_that_is_refused(
        tmp_path, monkeypatch, capsys, change):
    """Where the directory's ledger makes no archive at all, no word can
    have it packaged as it stands: the advice is to put the files back."""
    jobs, parent_id, merged, pipeline, whole, made = rule._a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="whole")
    later = lost._analysis(merged)
    jobs._reconcile_shard_parents()
    change(pipeline, later)
    answer = rule._client(monkeypatch, str(tmp_path), jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(pipeline)})
    assert answer.status_code == 200, answer.json()
    repair = answer.json()["discrepancy"]["repair"]
    code, _out = rule._command(tmp_path, monkeypatch, capsys, pipeline,
                               "--as-it-stands")
    assert code == 65
    assert "--as-it-stands" not in repair["message"]
    assert "--as-it-stands" not in (repair.get("command") or "")
    assert "put the named files back" in repair["message"]


def test_a_discrepancy_over_a_usable_ledger_still_offers_a_persons_word(
        tmp_path, monkeypatch, capsys):
    jobs, parent_id, merged, pipeline, whole, made = rule._a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="whole")
    later = lost._analysis(merged)
    jobs._reconcile_shard_parents()
    lost._table_removed(pipeline, later)
    answer = rule._client(monkeypatch, str(tmp_path), jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(pipeline)})
    repair = answer.json()["discrepancy"]["repair"]
    assert repair["command"].endswith("--as-it-stands")
    code, _out = rule._command(tmp_path, monkeypatch, capsys, pipeline,
                               "--as-it-stands")
    assert code == 0


@pytest.mark.parametrize("change", [lost._path_dropped, lost._directory_emptied],
                         ids=["path_dropped", "directory_emptied"])
def test_an_incomplete_run_is_not_advised_a_word_that_is_refused(
        tmp_path, monkeypatch, capsys, change):
    parent, merged, pipeline, whole, stale, later = rule._stale_pipeline(
        tmp_path, monkeypatch, later_stage=True)
    change(pipeline, later)
    jobs = _controller(tmp_path)
    jobs._reconcile_shard_parents()
    said = jobs.get(parent.id).result["evidenceReadiness"]
    assert said["state"] == "incomplete"
    code, _out = rule._command(tmp_path, monkeypatch, capsys, pipeline,
                               "--as-it-stands")
    assert code == 65
    assert "--as-it-stands" not in said["repair"]["message"]
    assert "--as-it-stands" not in (said["repair"].get("command") or "")


def test_what_is_no_longer_to_be_had_stays_on_the_record_through_a_fold():
    """A record read again from the file its job wrote keeps the list of
    pairs that are gone, and never names one of them as its archive."""
    from steerlab_server.experiment import evidence_readiness
    gone = {"bundlePath": "/elsewhere/a.partial.evidence-bundle.tar.gz",
            "bundleSha256": "ab" * 32, "since": 1.0, "why": "written again"}
    ready = {"state": "ready", "bundlePath": "/elsewhere/a.evidence-bundle.tar.gz",
             "bundleSha256": "ef" * 32, "runDirectory": "/elsewhere"}
    before = {"evidenceReadiness": dict(ready),
              "evidenceBundle": {"bundlePath": ready["bundlePath"],
                                 "bundleSha256": ready["bundleSha256"]},
              "unavailableEvidenceBundles": [dict(gone)]}
    after = {"evidenceBundle": {"bundlePath": ready["bundlePath"],
                                "bundleSha256": ready["bundleSha256"]}}
    evidence_readiness.carry_through_fold(before, after)
    assert after["unavailableEvidenceBundles"] == [gone]
    assert after["evidenceReadiness"]["state"] == "ready"


def test_a_failed_jobs_record_stays_with_the_disk_through_a_fold(tmp_path):
    """The job's own file names its partial archive under the digest of an
    earlier writing. Folded again, the record does not go back to a pair
    it lists as gone: it names the bytes that are on disk."""
    from steerlab_server.experiment import evidence_readiness
    archive = tmp_path / "a-run.partial.evidence-bundle.tar.gz"
    archive.write_bytes(b"the second writing")
    there = bundles.sha256_file(str(archive))
    first = {"bundlePath": str(archive), "bundleSha256": "ab" * 32}
    before = {"evidenceBundle": {**first, "bundleSha256": there},
              "runResult": {"evidenceBundle": {**first, "bundleSha256": there}},
              "unavailableEvidenceBundles": [
                  {**first, "since": 1.0, "why": "written again"}]}
    after = {"evidenceBundle": dict(first),
             "runResult": {"evidenceBundle": {**first, "bundleSha256": there}}}
    evidence_readiness.carry_through_fold(before, after)
    assert after["evidenceBundle"]["bundleSha256"] == there
    assert after["runResult"]["evidenceBundle"]["bundleSha256"] == there
    assert [one["bundleSha256"] for one in after["unavailableEvidenceBundles"]] == [
        "ab" * 32]
    assert "evidenceReadiness" not in after
