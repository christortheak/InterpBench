"""Whether a run's evidence is ready is on its record, apart from how the run ended.

A split run that succeeded stays succeeded. Whether a verified archive of it
is ready to import is a second fact, and it used to be said in a key that
nothing read (``evidenceIncomplete``), beside a reference that still named
the archive made while files were missing. Every reader took that archive:
the Python client answered ready with its digest, and the app imported it.
The note that the archive had been checked also stopped any later attempt,
so a write that failed for want of room became permanent.

The record now carries ``evidenceReadiness``, beside the reference it speaks
for. ``evidenceBundle`` is on the record only when a verified archive is
ready, so a reader that knows nothing of readiness finds no archive, never
an old one. A failure that can pass is tried again, on later passes and
after a restart. One that cannot says which files, and what a person does.
The archive the record used to name is kept as it was, named under
``withheld``, and can still be fetched on purpose.
"""
import errno
import json
import os

import pytest

from steerlab_server.api import housekeeping
from steerlab_server.experiment import bundles, sharding

import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_a_superseded_archive_is_offered_nowhere as offered
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    WEIGHTS, _controller, _lose, _tree, _without_archives)
from test_sharding import fake_slurm  # noqa: F401 - a fixture

STATES = {"ready", "retrying", "incomplete", "unconfirmed"}


def _no_room(*args, **kwargs):
    raise OSError(errno.ENOSPC, "No space left on device")


def _readiness(parent):
    """The record's readiness, held to the contract's shape."""
    result = parent.result
    said = result.get("evidenceReadiness")
    assert isinstance(said, dict), sorted(result)
    assert said["schema"] == 1 and said["state"] in STATES
    assert said["runDirectory"] and said["runId"] == os.path.basename(
        said["runDirectory"])
    assert isinstance(said["checkedAt"], float)
    if said["state"] == "ready":
        # The reference is there, and readiness names the same archive.
        reference = result["evidenceBundle"]
        assert (said["bundlePath"], said["bundleSha256"]) == (
            reference["bundlePath"], reference["bundleSha256"])
        assert "withheld" not in said and "repair" not in said
    else:
        # No reference: a reader that only knows the reference finds none.
        assert "evidenceBundle" not in result
        assert "bundlePath" not in said and "bundleSha256" not in said
        assert said["reason"] and isinstance(said["reasons"], list)
        assert isinstance(said["affectedFiles"], list)
        repair = said["repair"]
        assert repair["action"] and repair["message"]
        assert "command" in repair
        # A study that ran is never to be submitted again for its archive.
        assert "resubmit" not in repair["message"].lower()
        assert "submit" not in (repair["command"] or "")
        assert (said["state"] == "retrying") == ("retry" in said)
    # The key nothing read is gone.
    assert "evidenceIncomplete" not in result
    return said


def _stale_run_that_lost_its_report(tmp_path, monkeypatch):
    root, shards, parent_id, merged, whole, stale = archives._succeeded(
        tmp_path, monkeypatch, packaged_without=[WEIGHTS])
    before = archives._kept(stale["bundlePath"])
    _lose(merged)
    return root, parent_id, merged, whole, stale, before


def _retry_now(monkeypatch, jobs):
    monkeypatch.setattr(type(jobs), "EVIDENCE_RETRY_DELAYS", (0.0,),
                        raising=False)


# --- a failure that can pass ------------------------------------------------------------

def test_an_archive_that_could_not_be_written_is_withheld_and_tried_again(
        tmp_path, monkeypatch):
    """The reviewed case: the repair puts the weights back, the corrected
    archive cannot be written, and the stores is opened twice more. The old
    archive is never the run's evidence again, and the write is retried."""
    root, parent_id, merged, whole, stale, before = _stale_run_that_lost_its_report(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    with monkeypatch.context() as patched:
        patched.setattr(bundles, "package_evidence", _no_room)
        assert jobs._reconcile_shard_parents() == 1
        parent = jobs.get(parent_id)

        # How the run ended is not touched.
        assert parent.status == "succeeded" and parent.error is None
        assert _without_archives(_tree(merged)) == whole
        said = _readiness(parent)
        assert said["state"] == "retrying"
        assert said["runDirectory"] == merged
        assert WEIGHTS in said["affectedFiles"]
        assert any(WEIGHTS in reason for reason in said["reasons"])
        assert said["retry"]["automatic"] is True and said["retry"]["attempts"] == 1
        assert said["retry"]["nextAttemptAfter"] > said["retry"]["lastAttemptAt"]
        [withheld] = said["withheld"]
        assert (withheld["bundlePath"], withheld["bundleSha256"]) == (
            stale["bundlePath"], stale["bundleSha256"])
        # Nothing is noted as checked for good.
        assert "evidenceChecked" not in parent.result["mergeRepaired"]

        # The same controller does not hammer: not before the time it named.
        assert jobs._reconcile_shard_parents() == 0
        # The store opened again, twice, while there is still no room.
        for attempts in (2, 3):
            again = _controller(tmp_path)
            stored = again.get(parent_id)
            assert "evidenceBundle" not in stored.result
            again._reconcile_shard_parents()
            said = _readiness(again.get(parent_id))
            assert said["state"] == "retrying"
            assert said["retry"]["attempts"] == attempts
            assert [one["bundlePath"] for one in said["withheld"]] == [
                stale["bundlePath"]]
    # The old archive is where it was, as it was, the whole time.
    assert archives._kept(stale["bundlePath"]) == before

    # Room again: the next start makes the archive, and the record is ready.
    restored = _controller(tmp_path)
    assert restored._reconcile_shard_parents() == 1
    parent = restored.get(parent_id)
    said = _readiness(parent)
    assert said["state"] == "ready"
    corrected = parent.result["evidenceBundle"]
    assert corrected["bundlePath"] != stale["bundlePath"]
    assert archives._imported(tmp_path, corrected, os.path.basename(merged)) == whole
    # The original is still there for audit, and on record as superseded.
    assert archives._kept(stale["bundlePath"]) == before
    [superseded] = parent.result["supersededEvidenceBundles"]
    assert (superseded["bundlePath"], superseded["bundleSha256"]) == (
        stale["bundlePath"], stale["bundleSha256"])
    assert parent.result["mergeRepaired"]["evidenceChecked"]["outcome"] == "corrected"
    # And that is the end of it.
    assert _controller(tmp_path)._reconcile_shard_parents() == 0


def test_a_retry_waits_for_its_time_in_one_controller_and_then_runs(
        tmp_path, monkeypatch):
    root, parent_id, merged, whole, stale, before = _stale_run_that_lost_its_report(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    calls = []
    real = bundles.package_evidence

    def counted(*args, **kwargs):
        calls.append(args)
        if len(calls) < 3:
            _no_room()
        return real(*args, **kwargs)
    monkeypatch.setattr(bundles, "package_evidence", counted)
    assert jobs._reconcile_shard_parents() == 1
    assert jobs._reconcile_shard_parents() == 0 and len(calls) == 1
    _retry_now(monkeypatch, jobs)
    jobs.get(parent_id).result["evidenceReadiness"]["retry"]["nextAttemptAfter"] = 0.0
    assert jobs._reconcile_shard_parents() == 1 and len(calls) == 2
    assert _readiness(jobs.get(parent_id))["retry"]["attempts"] == 2
    assert jobs._reconcile_shard_parents() == 1 and len(calls) == 3
    assert _readiness(jobs.get(parent_id))["state"] == "ready"
    assert jobs._reconcile_shard_parents() == 0 and len(calls) == 3


def test_the_withheld_archive_can_still_be_fetched_on_purpose(tmp_path, monkeypatch):
    """Diagnosis: the path and digest under ``withheld`` still verify that
    file. It is the archive made without the weights, and says so."""
    root, parent_id, merged, whole, stale, before = _stale_run_that_lost_its_report(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    monkeypatch.setattr(bundles, "package_evidence", _no_room)
    jobs._reconcile_shard_parents()
    [withheld] = _readiness(jobs.get(parent_id))["withheld"]
    assert withheld["why"]
    old = archives._imported(tmp_path, withheld, os.path.basename(merged),
                             into="for-diagnosis")
    assert WEIGHTS not in old and "generations.jsonl" in old


# --- a run that is not what its parts rebuild --------------------------------------------

def test_a_run_its_parts_contradict_has_no_evidence_until_a_person_decides(
        tmp_path, monkeypatch):
    """A conflict against the retained shards: the run was recorded
    succeeded by an earlier repair and holds weights its parts do not
    rebuild. It stays succeeded; nothing of it is offered as evidence."""
    root, shards, parent_id, merged, whole, evidence = archives._succeeded(
        tmp_path, monkeypatch,
        repair_on_record={"added": ["report.json"], "repairedAt": 5.0})
    repaired._alter(merged, WEIGHTS)
    before = repaired._touched(merged)

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)

    assert parent.status == "succeeded" and parent.error is None
    assert repaired._touched(merged) == before
    said = _readiness(parent)
    assert said["state"] == "unconfirmed"
    assert WEIGHTS in said["affectedFiles"]
    [withheld] = said["withheld"]
    assert withheld["bundlePath"] == evidence["bundlePath"]
    assert said["repair"]["action"] == "inspectFiles"
    assert merged in said["repair"]["command"]
    assert "--as-it-stands" in said["repair"]["command"]
    # Decided once: a later start does not open the run again.
    again = _controller(tmp_path)
    assert again._reconcile_shard_parents() == 0
    assert _readiness(again.get(parent_id))["state"] == "unconfirmed"


# --- a record nothing has examined --------------------------------------------------------

def test_a_record_that_was_never_examined_says_nothing_and_keeps_its_reference(
        tmp_path, monkeypatch):
    root, shards, parent_id, merged, whole, evidence = archives._succeeded(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 0
    result = jobs.get(parent_id).result
    assert result["evidenceBundle"] == evidence
    assert "evidenceReadiness" not in result


def test_a_kept_and_a_corrected_archive_are_both_said_ready(tmp_path, monkeypatch):
    root, shards, parent_id, merged, whole, evidence = archives._succeeded(
        tmp_path, monkeypatch)
    _lose(merged)
    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    said = _readiness(jobs.get(parent_id))
    assert said["state"] == "ready" and said["bundlePath"] == evidence["bundlePath"]


# --- the listings -------------------------------------------------------------------------

def _withheld_run(tmp_path, monkeypatch):
    root, parent_id, merged, whole, stale, before = _stale_run_that_lost_its_report(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    with monkeypatch.context() as patched:
        patched.setattr(bundles, "package_evidence", _no_room)
        jobs._reconcile_shard_parents()
    return jobs, root, parent_id, merged, whole, stale


def test_housekeeping_does_not_offer_a_withheld_archive(tmp_path, monkeypatch):
    jobs, root, parent_id, merged, whole, stale = _withheld_run(tmp_path, monkeypatch)
    roots = offered._roots(root)
    there = os.path.realpath(merged)
    assert [one for one in housekeeping.scan_evidence_bundles(jobs=jobs, roots=roots)
            if os.path.dirname(one["path"]) == there] == []
    [one] = housekeeping.scan_withheld_evidence_bundles(jobs=jobs, roots=roots)
    assert one["path"] == os.path.realpath(stale["bundlePath"])
    assert one["jobId"] == parent_id and one["runId"] == os.path.basename(merged)
    assert one["state"] == "retrying" and one["reason"]

    # Ready again: the corrected one is offered, the old one is superseded.
    _controller(tmp_path)._reconcile_shard_parents()
    after = _controller(tmp_path)
    [ready] = [one for one in housekeeping.scan_evidence_bundles(
        jobs=after, roots=roots) if os.path.dirname(one["path"]) == there]
    assert ready["path"] == os.path.realpath(
        after.get(parent_id).result["evidenceBundle"]["bundlePath"])
    assert housekeeping.scan_withheld_evidence_bundles(jobs=after, roots=roots) == []


def test_a_server_runs_listing_shows_no_archive_while_it_is_withheld(
        tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from steerlab_server.api.app import app, state
    jobs, root, parent_id, merged, whole, stale = _withheld_run(tmp_path, monkeypatch)
    monkeypatch.setenv("STEERLAB_ROOT", root)
    monkeypatch.setattr(state, "_jobs", jobs)
    run = os.path.basename(merged)
    old = os.path.basename(stale["bundlePath"])

    [listed] = [one for one in TestClient(app).get("/api/runs").json()["runs"]
                if one["id"] == run]
    assert listed["evidenceBundle"] is None
    # The released app takes the first archive it sees in ``files``.
    assert old not in listed["files"]
    assert old not in [entry["name"] for entry in listed["fileEntries"]]
    assert listed["withheldFiles"] == [old]
    assert listed["evidenceReadiness"]["state"] == "retrying"
    assert listed["evidenceReadiness"]["repair"]["message"]
    assert "report.json" in listed["files"]
    # Still fetched by its name, on purpose.
    fetched = TestClient(app).get(f"/api/runs/{run}/file", params={"name": old})
    assert fetched.status_code == 200

    _controller(tmp_path)._reconcile_shard_parents()
    after = _controller(tmp_path)
    monkeypatch.setattr(state, "_jobs", after)
    [listed] = [one for one in TestClient(app).get("/api/runs").json()["runs"]
                if one["id"] == run]
    new = os.path.basename(after.get(parent_id).result["evidenceBundle"]["bundlePath"])
    assert listed["evidenceBundle"] == new
    assert listed["files"].index(new) < listed["files"].index(old)
    assert "withheldFiles" not in listed or listed["withheldFiles"] == []


def test_a_run_no_record_speaks_for_is_listed_as_before(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from steerlab_server.api.app import app, state
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    evidence = bundles.package_evidence(merged)
    monkeypatch.setenv("STEERLAB_ROOT", root)
    monkeypatch.setattr(state, "_jobs", _controller(tmp_path))
    [listed] = [one for one in TestClient(app).get("/api/runs").json()["runs"]
                if one["id"] == os.path.basename(merged)]
    assert listed["evidenceBundle"] == os.path.basename(evidence["bundlePath"])
    assert "evidenceReadiness" not in listed
    assert sharding  # the listing needs no sharding state


# --- an archive owed from the merge itself -----------------------------------------------

def test_an_archive_that_cannot_be_written_at_the_merge_is_owed_not_a_failed_run(
        tmp_path, monkeypatch):
    """The merge finished and its archive could not be written. The run is
    what its parts made, so it reads succeeded; the archive is owed, said
    on the record, and written by a later pass. It used to be failed for
    good over a full disk."""
    root, shards = repaired._study(tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    parent, _children = repaired.fanout._record_fanout(
        jobs, tmp_path, repaired.NAME, root, shards, status="running",
        package_evidence=True)
    with monkeypatch.context() as patched:
        patched.setattr(bundles, "package_evidence", _no_room)
        jobs._reconcile_shard_parents()
        parent = jobs.get(parent.id)
        assert parent.status == "succeeded" and parent.error is None
        said = _readiness(parent)
        assert said["state"] == "retrying" and said["withheld"] == []
        merged = parent.result["runDirectory"]
        assert not [entry for entry in os.listdir(merged)
                    if entry.endswith(".evidence-bundle.tar.gz")]

    again = _controller(tmp_path)
    again._reconcile_shard_parents()
    parent = again.get(parent.id)
    said = _readiness(parent)
    assert said["state"] == "ready"
    evidence = parent.result["evidenceBundle"]
    assert evidence["bundleSha256"] == bundles.sha256_file(evidence["bundlePath"])
    assert "supersededEvidenceBundles" not in parent.result


# --- what an independent review of this change found (2026-12-18) -----------------------

def _run_only_pipeline_owed_its_archive(tmp_path, monkeypatch):
    """A split pipeline whose only stage is the run: the controller makes
    its archive at the merge, and that write fails."""
    jobs, parent, _records = repaired.fanout._pipeline_parent_fixture(
        tmp_path, monkeypatch, "runonly", ["run"])
    with monkeypatch.context() as patched:
        patched.setattr(bundles, "package_evidence", _no_room)
        jobs._reconcile_shard_parents()
    parent = jobs.get(parent.id)
    assert parent.status == "succeeded"
    assert _readiness(parent)["state"] == "retrying"
    return jobs, parent.id


def test_a_run_only_pipelines_owed_archive_is_tried_again(
        tmp_path, monkeypatch, fake_slurm):
    """It used to be skipped for good: a pipeline's archive was taken to be
    its continuation's, and this pipeline has no continuation. The record
    said "the server tries again on its own", and nothing ever did."""
    jobs, parent_id = _run_only_pipeline_owed_its_archive(tmp_path, monkeypatch)
    # Not before the time the record names, and nothing is written meanwhile.
    assert jobs._reconcile_shard_parents() == 0

    again = _controller(tmp_path)
    again._reconcile_shard_parents()
    parent = again.get(parent_id)
    assert _readiness(parent)["state"] == "ready"
    evidence = parent.result["evidenceBundle"]
    assert evidence["bundleSha256"] == bundles.sha256_file(evidence["bundlePath"])


def test_a_run_only_pipelines_record_follows_an_archive_a_person_made(
        tmp_path, monkeypatch, fake_slurm):
    from steerlab_server.api.jobs import package_evidence_on_demand
    jobs, parent_id = _run_only_pipeline_owed_its_archive(tmp_path, monkeypatch)
    said = jobs.get(parent_id).result["evidenceReadiness"]
    made, bring = package_evidence_on_demand(said["runDirectory"], jobs.list())
    assert bring is True and made["reused"] is False
    jobs.evidence_published(said["runDirectory"])
    parent = jobs.get(parent_id)
    assert _readiness(parent)["state"] == "ready"
    assert parent.result["evidenceBundle"]["bundlePath"] == made["bundlePath"]


def test_a_run_that_is_no_longer_on_the_server_is_not_retried_for_ever(
        tmp_path, monkeypatch, fake_slurm):
    """An archive is owed and the run directory is gone (a scratch purge).
    That does not pass by waiting: the record says the evidence is
    incomplete and why, and the hourly retry ends."""
    import shutil
    jobs, parent_id = _run_only_pipeline_owed_its_archive(tmp_path, monkeypatch)
    directory = jobs.get(parent_id).result["evidenceReadiness"]["runDirectory"]
    shutil.rmtree(directory)
    again = _controller(tmp_path)
    again._reconcile_shard_parents()
    said = _readiness(again.get(parent_id))
    assert said["state"] == "incomplete"
    assert "not on this server" in said["reason"]


def test_a_check_that_could_not_be_made_is_asked_for_again(
        tmp_path, monkeypatch, fake_slurm):
    """A person packaged the run; bringing the record into line failed once
    (the store was busy). The request used to be cleared all the same, and
    the record stayed not ready with an archive beside it."""
    from steerlab_server.api.jobs import package_evidence_on_demand
    jobs, parent_id = _run_only_pipeline_owed_its_archive(tmp_path, monkeypatch)
    directory = jobs.get(parent_id).result["evidenceReadiness"]["runDirectory"]
    made, _bring = package_evidence_on_demand(directory, jobs.list())
    jobs.store.request_evidence_check(directory)
    real = jobs._settle_evidence
    failing = [True]

    def settle(job, **kwargs):
        if failing:
            failing.pop()
            raise RuntimeError("database is locked")
        return real(job, **kwargs)
    jobs._settle_evidence = settle
    jobs._evidence_tried.add(parent_id)
    jobs._apply_evidence_check_requests()
    assert _readiness(jobs.get(parent_id))["state"] == "retrying"
    jobs._apply_evidence_check_requests()
    parent = jobs.get(parent_id)
    assert _readiness(parent)["state"] == "ready"
    assert parent.result["evidenceBundle"]["bundlePath"] == made["bundlePath"]
    assert jobs.store.evidence_check_requests() == []


def _a_local_study_that_names_its_archive_twice(tmp_path, monkeypatch):
    """A study run on the server itself: its record names the archive in
    its child's result, and the submission lifts the same reference to the
    root (``submissions._lift_child_evidence``). The run then gains a file."""
    from steerlab_server.api import submissions
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    first = bundles.package_evidence(merged)
    result = {"runResult": {"runDirectory": merged, "evidenceBundle": first}}
    submissions._lift_child_evidence(result)
    assert result["evidenceBundle"]["bundlePath"] == first["bundlePath"]
    jobs = _controller(tmp_path)
    job = jobs.record_external("study-submit", status="succeeded",
                               executor="local", result=result)
    with open(os.path.join(merged, "added-later.json"), "w") as handle:
        handle.write("{}")
    return _controller(tmp_path), job.id, merged, first


def _named_anywhere(result):
    return [place["evidenceBundle"]["bundlePath"] for place in (
        result, result.get("runResult"), result.get("result"))
        if isinstance(place, dict) and "evidenceBundle" in place]


def test_an_archive_named_in_two_places_is_withheld_in_both(
        tmp_path, monkeypatch):
    """A released reader looks in all three places of a record. The
    reference was taken off the one place the decision was written to, and
    the same archive was still named one level down."""
    jobs, job_id, merged, first = _a_local_study_that_names_its_archive_twice(
        tmp_path, monkeypatch)
    with monkeypatch.context() as patched:
        patched.setattr(bundles, "package_evidence", _no_room)
        assert jobs._settle_evidence(jobs.get(job_id))
    stored = _controller(tmp_path).get(job_id).result
    assert stored["evidenceReadiness"]["state"] == "retrying"
    assert _named_anywhere(stored) == []
    assert [one["bundlePath"] for one in stored["evidenceReadiness"][
        "withheld"]] == [first["bundlePath"]]


def test_a_corrected_archive_is_the_one_named_in_every_place(
        tmp_path, monkeypatch):
    jobs, job_id, merged, first = _a_local_study_that_names_its_archive_twice(
        tmp_path, monkeypatch)
    assert jobs._settle_evidence(jobs.get(job_id))
    stored = _controller(tmp_path).get(job_id).result
    assert stored["evidenceReadiness"]["state"] == "ready"
    now = stored["evidenceReadiness"]["bundlePath"]
    assert now != first["bundlePath"]
    assert _named_anywhere(stored) == [now, now]


# --- the cases the app's reader is held to --------------------------------------------

def test_the_readers_agree_on_what_a_record_says():
    """One set of cases for the engine's reader and the app's
    (``EvidenceReadinessTests``): the state, whether it is ready, and
    whether the archive the record names may be offered."""
    from steerlab_server.experiment import evidence_readiness
    path = os.path.join(
        os.path.dirname(__file__), "..", "..", "Tests", "ExperimentKitTests",
        "Fixtures", "evidence-readiness", "what-a-record-says.json")
    with open(path, encoding="utf-8") as handle:
        cases = json.load(handle)["cases"]
    assert len(cases) >= 7
    for case in cases:
        said = evidence_readiness.of(case["result"])
        assert (said or {}).get("state") == case["state"], case["case"]
        ready = None if said is None else evidence_readiness.is_ready(said)
        assert ready == case["ready"], case["case"]
        named = any(isinstance(place.get("evidenceBundle"), dict)
                    for place in evidence_readiness.places(case["result"]))
        offers = named and evidence_readiness.not_ready(case["result"]) is None
        assert offers == case["offersItsArchive"], case["case"]


# --- what a third review, of those fixes, found (2026-12-18) ----------------------------

def _a_job_with_a_record_file(tmp_path, monkeypatch, *, lifted=False):
    """An ordinary cluster job that succeeded: its record was folded from
    the file its own script wrote, which names the archive the job made.
    ``lifted``: the file names the archive one level down as well."""
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    first = bundles.package_evidence(merged)
    records = tmp_path / "records"
    records.mkdir()
    jobs = _controller(tmp_path)
    job = jobs.record_external(
        "study-submit-bundle", status="running", executor="slurm",
        executor_job_id="55",
        requested_resources={"recordsDirectory": str(records)},
        result={"recordsDirectory": str(records)})
    result = {"runDirectory": merged, "evidenceBundle": first}
    if lifted:
        result["runResult"] = {"runDirectory": merged,
                               "evidenceBundle": dict(first)}
    path = records / f"{job.id}.json"
    path.write_text(json.dumps({
        "id": job.id, "status": "succeeded", "executor": "slurm",
        "executorJobID": "55", "finishedAt": 5.0, "result": result}))
    assert jobs.reconcile(str(records)) == 1
    assert jobs.get(job.id).status == "succeeded"
    with open(os.path.join(merged, "added-later.json"), "w") as handle:
        handle.write("{}")
    return root, str(records), str(path), job.id, merged, first


def _offered(jobs, root):
    return [os.path.basename(one["path"]) for one in
            housekeeping.scan_evidence_bundles(jobs=jobs, roots=offered._roots(root))]


@pytest.mark.parametrize("lifted", [False, True])
def test_a_corrected_reference_is_still_the_records_after_its_file_is_folded_again(
        tmp_path, monkeypatch, lifted):
    """The record names a corrected archive and lists the first as
    superseded. A new controller folds the job's record file again (any
    job ending in the same records directory does that), and the result
    the script wrote, which names the first archive, used to replace the
    decision whole."""
    root, records, _path, job_id, merged, first = _a_job_with_a_record_file(
        tmp_path, monkeypatch, lifted=lifted)
    jobs = _controller(tmp_path)
    jobs.store.request_evidence_check(merged)
    jobs._reconcile_shard_parents()
    before = jobs.get(job_id).result
    assert before["evidenceReadiness"]["state"] == "ready"
    corrected = before["evidenceBundle"]
    assert corrected["bundlePath"] != first["bundlePath"]

    jobs = _controller(tmp_path)
    assert jobs.reconcile(records) == 1
    after = jobs.get(job_id).result
    assert after["evidenceBundle"] == corrected
    assert after["evidenceReadiness"] == before["evidenceReadiness"]
    assert [one["bundlePath"] for one in after["supersededEvidenceBundles"]] == [
        first["bundlePath"]]
    if lifted:
        assert after["runResult"]["evidenceBundle"] == corrected
    assert _offered(jobs, root) == [os.path.basename(corrected["bundlePath"])]


@pytest.mark.parametrize("lifted", [False, True])
def test_a_withheld_archive_is_not_named_again_when_the_record_file_is_folded(
        tmp_path, monkeypatch, lifted):
    """The record says retrying and names no archive. A forced fold of
    its record file used to put the rejected archive back as
    ``evidenceBundle`` and drop the readiness, so nothing tried again."""
    root, records, _path, job_id, merged, first = _a_job_with_a_record_file(
        tmp_path, monkeypatch, lifted=lifted)
    jobs = _controller(tmp_path)
    with monkeypatch.context() as patched:
        patched.setattr(bundles, "package_evidence", _no_room)
        jobs.store.request_evidence_check(merged)
        jobs._reconcile_shard_parents()
    before = jobs.get(job_id).result
    assert before["evidenceReadiness"]["state"] == "retrying"
    assert _offered(jobs, root) == []

    assert jobs.reconcile(records, force=True) == 1
    after = jobs.get(job_id).result
    assert "evidenceBundle" not in after
    assert "evidenceBundle" not in (after.get("runResult") or {})
    assert after["evidenceReadiness"] == before["evidenceReadiness"]
    assert _offered(jobs, root) == []

    # And the retry still happens, now that there is room.
    jobs = _controller(tmp_path)
    jobs.reconcile(records)
    jobs._reconcile_shard_parents()
    result = jobs.get(job_id).result
    assert result["evidenceReadiness"]["state"] == "ready"
    assert result["evidenceBundle"]["bundlePath"] != first["bundlePath"]


def test_an_archive_the_job_made_since_is_the_records_and_supersedes_the_rest(
        tmp_path, monkeypatch):
    """The other way round: the job's file is written again and names an
    archive the decision never saw (the job ran on and packaged itself
    again). That is news, not an old reference: the record names it,
    nothing has examined it yet, and what the record named before stays
    listed as superseded."""
    root, records, path, job_id, merged, first = _a_job_with_a_record_file(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    jobs.store.request_evidence_check(merged)
    jobs._reconcile_shard_parents()
    corrected = jobs.get(job_id).result["evidenceBundle"]

    with open(os.path.join(merged, "added-later-still.json"), "w") as handle:
        handle.write("{}")
    newest = bundles.package_evidence(merged)
    assert newest["bundlePath"] not in (first["bundlePath"], corrected["bundlePath"])
    with open(path, encoding="utf-8") as handle:
        written = json.load(handle)
    written["result"]["evidenceBundle"] = newest
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(written, handle)
    assert jobs.reconcile(records) == 1
    after = jobs.get(job_id).result
    assert after["evidenceBundle"]["bundlePath"] == newest["bundlePath"]
    assert "evidenceReadiness" not in after
    assert sorted(one["bundlePath"] for one in after["supersededEvidenceBundles"]) == sorted(
        [first["bundlePath"], corrected["bundlePath"]])
    assert _offered(jobs, root) == [os.path.basename(newest["bundlePath"])]


def test_what_was_said_of_one_archive_is_not_said_of_another():
    """A correction, and a person's word for a run as it stands, are said
    of one archive. A later check that finds that archive still holds
    keeps them; a record that goes on to name another archive does not
    carry them to it."""
    from steerlab_server.experiment import evidence_readiness
    first = {"bundlePath": "/runs/r/r.repaired-1.evidence-bundle.tar.gz",
             "bundleSha256": "a" * 64}
    other = {"bundlePath": "/runs/r/r.repaired-2.evidence-bundle.tar.gz",
             "bundleSha256": "b" * 64}
    word = {"correction": {"supersedes": ["/runs/r/r.evidence-bundle.tar.gz"],
                           "message": "corrected"},
            "acceptedAsItStands": {"at": 5.0}}
    place = {}
    evidence_readiness.set_ready(place, "/runs/r", dict(first), **word)

    again = evidence_readiness.set_ready(place, "/runs/r", dict(first))
    assert {key: again[key] for key in word} == word

    rewritten = evidence_readiness.set_ready(
        dict(place), "/runs/r", {**first, "bundleSha256": "c" * 64})
    assert not set(word) & set(rewritten)

    moved = evidence_readiness.set_ready(place, "/runs/r", dict(other))
    assert not set(word) & set(moved)
    assert moved["bundlePath"] == other["bundlePath"]


@pytest.mark.parametrize("on_disk", ["what the file names", "what the decision names"])
def test_a_fold_of_one_path_under_two_digests_goes_by_the_bytes_that_are_there(
        tmp_path, on_disk):
    """The job's file and the decision name the same path with different
    digests (an archive written over in place, as release 0.9.26 did on
    demand). Whichever names the bytes that are there is the newer word:
    the file's reference stands only when it does, and is then not also
    listed as superseded."""
    import hashlib
    from steerlab_server.experiment import evidence_readiness
    path = str(tmp_path / "r.repaired-1.evidence-bundle.tar.gz")
    with open(path, "wb") as handle:
        handle.write(b"the bytes that are there")
    there = hashlib.sha256(b"the bytes that are there").hexdigest()
    gone = "b" * 64
    files, decisions = ((there, gone) if on_disk == "what the file names"
                        else (gone, there))
    older = {"bundlePath": str(tmp_path / "r.evidence-bundle.tar.gz"),
             "bundleSha256": "a" * 64}
    before = {"runDirectory": str(tmp_path),
              "supersededEvidenceBundles": [dict(older)]}
    decided = evidence_readiness.set_ready(before, str(tmp_path), {
        "bundlePath": path, "bundleSha256": decisions})
    after = {"runDirectory": str(tmp_path),
             "evidenceBundle": {"bundlePath": path, "bundleSha256": files}}
    evidence_readiness.carry_through_fold(before, after)
    assert after["supersededEvidenceBundles"] == [older]
    if on_disk == "what the file names":
        assert after["evidenceBundle"]["bundleSha256"] == there
        assert "evidenceReadiness" not in after
    else:
        assert after["evidenceBundle"]["bundleSha256"] == there
        assert after["evidenceReadiness"] == decided


def test_an_archive_written_over_in_place_keeps_its_decision_through_a_restart(
        tmp_path, monkeypatch):
    """Through the real fold. The job's file names the archive with the
    digest it had; an earlier release then wrote the run's archive over
    that name. The check names the path with the digest on disk, ready. A
    new controller folds the unchanged file, and used to put the old
    digest back with no readiness, at every restart."""
    root, records, _path, job_id, merged, first = _a_job_with_a_record_file(
        tmp_path, monkeypatch)
    bundles.package_evidence(merged, output_path=first["bundlePath"])
    on_disk = bundles.sha256_file(first["bundlePath"])
    assert on_disk != first["bundleSha256"]
    jobs = _controller(tmp_path)
    jobs.store.request_evidence_check(merged)
    jobs._reconcile_shard_parents()
    decided = jobs.get(job_id).result
    assert decided["evidenceReadiness"]["state"] == "ready"
    assert decided["evidenceBundle"]["bundleSha256"] == on_disk

    jobs = _controller(tmp_path)
    assert jobs.reconcile(records) == 1
    after = jobs.get(job_id).result
    assert after["evidenceBundle"] == decided["evidenceBundle"]
    assert after["evidenceReadiness"] == decided["evidenceReadiness"]


@pytest.mark.parametrize("written", [None, [], "text", 7])
def test_a_record_file_with_no_result_takes_no_decision_away(
        tmp_path, monkeypatch, written):
    """The file's ``result`` is null, or not an object at all. The fold
    used to replace the record's result with it, decision and all, and a
    string raised out of the pass that polls the scheduler."""
    root, records, path, job_id, merged, first = _a_job_with_a_record_file(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    with monkeypatch.context() as patched:
        patched.setattr(bundles, "package_evidence", _no_room)
        jobs.store.request_evidence_check(merged)
        jobs._reconcile_shard_parents()
    before = jobs.get(job_id).result
    assert before["evidenceReadiness"]["state"] == "retrying"
    with open(path, encoding="utf-8") as handle:
        on_file = json.load(handle)
    on_file["result"] = written
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(on_file, handle)
    jobs.reconcile(records)
    after = jobs.get(job_id).result
    assert after["evidenceReadiness"] == before["evidenceReadiness"]
    assert "evidenceBundle" not in after and _offered(jobs, root) == []


def test_a_decision_one_level_down_is_carried_to_a_file_that_is_flat():
    from steerlab_server.experiment import evidence_readiness
    named = {"bundlePath": "/runs/r/r.evidence-bundle.tar.gz", "bundleSha256": "a" * 64}
    inner = {"runDirectory": "/runs/r", "evidenceBundle": dict(named)}
    said = evidence_readiness.set_not_ready(
        inner, "incomplete", "/runs/r", reason="the ledger is cut short",
        reasons=["the ledger is cut short"], affected_files=["pipeline.json"],
        repair={"action": "inspectFiles", "message": "put it back"})
    after = {"runDirectory": "/runs/r", "evidenceBundle": dict(named)}
    evidence_readiness.carry_through_fold({"runResult": inner}, after)
    assert after["evidenceReadiness"] == said and "evidenceBundle" not in after
