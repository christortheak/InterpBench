"""A judge an earlier release submitted is held to its own record too.

The merge of a run's judgments waits for each worker's own record, which
names the digest of the judgments the worker wrote, and holds the file to
it. Slots that release 0.9.26 or earlier wrote (the job, the model, and the
output alone), and workers this release found and named (``adopted``), were
left out of that: they were merged on the scheduler's word, without waiting
for the record and without reading one that was already on disk, and the
log said those workers "recorded no digest". They did record one. What the
earlier release lacked was the controller's check. So a verdict changed
after the worker finished reached the merge for exactly the runs that are
in flight when a site upgrades (a second independent review, 2026-12-19).

Every worker's record is waited for and read. Where it names a digest the
file is held to it. Judgments are merged without a digest only where a
record that ARRIVED names none, or where the worker's job names no
directory a record is written to, and the run's record and its log say
which.
"""
import json
import os

import pytest

import test_a_continuation_is_submitted_once as once
import test_a_judge_worker_is_recorded_before_the_scheduler_is_asked as slots
import test_a_judges_own_record_is_waited_for_before_the_merge as waited
from test_a_continuation_is_submitted_once import settled  # noqa: F401 - a fixture
from test_sharding import fake_slurm  # noqa: F401 - a fixture


def _as_an_earlier_release_named_them(jobs, parent_id):
    """The slots as release 0.9.26 wrote them."""
    parent = jobs.get(parent_id)
    rr = dict(parent.requested_resources)
    fanout = dict(rr["judgeFanout"])
    fanout["workers"] = [{"jobId": slot["jobId"], "model": slot["model"],
                          "artifactPath": slot["artifactPath"]}
                         for slot in fanout["workers"]]
    rr["judgeFanout"] = fanout
    parent.requested_resources = rr
    jobs.store.update(parent)


def _refused_on_the_digest(jobs, parent_id, worker):
    parent = jobs.get(parent_id)
    assert parent.status == "failed", (parent.status, parent.error)
    assert "judge fan-out merge refused" in parent.error
    assert worker.id in parent.error and "recorded" in parent.error
    assert waited._fanout(jobs, parent_id)["merged"] is False
    assert not waited._fanout(jobs, parent_id).get("completionRun")
    assert not waited._later_stages(jobs)


def test_a_changed_verdict_is_not_merged_while_the_record_is_awaited(
        tmp_path, monkeypatch, fake_slurm):
    scheduler, jobs, parent_id, workers, results = waited._done_at_the_scheduler(
        tmp_path, monkeypatch)
    _as_an_earlier_release_named_them(jobs, parent_id)
    waited._a_verdict_is_changed(workers[0])

    jobs = waited._pass(tmp_path, scheduler)
    waited._not_merged_and_waiting(jobs, scheduler, parent_id, workers)
    assert sorted(slot["jobId"] for slot in waited._fanout(jobs, parent_id)["workers"]
                  if slot.get("awaitingRecord")) == sorted(w.id for w in workers)

    # The records arrive, with the digest the earlier release's worker
    # wrote: the changed file is refused, and nothing was merged.
    for worker, result in zip(workers, results):
        waited._shows(worker, result)
    jobs = waited._pass(tmp_path, scheduler)
    _refused_on_the_digest(jobs, parent_id, workers[0])


def test_a_record_that_is_on_disk_is_read_before_the_merge(
        tmp_path, monkeypatch, fake_slurm):
    """The record is beside the run with the true digest, and has not been
    folded onto the job yet. It was not read: the changed file was merged,
    and the log said the worker had recorded no digest."""
    scheduler, jobs, parent_id, workers, results = waited._done_at_the_scheduler(
        tmp_path, monkeypatch)
    _as_an_earlier_release_named_them(jobs, parent_id)
    waited._a_verdict_is_changed(workers[0])
    for worker, result in zip(workers, results):
        waited._shows(worker, result)
        assert json.load(open(waited._record_path(worker), encoding="utf-8"))[
            "result"]["artifactSha256"]

    jobs = waited._pass(tmp_path, scheduler)
    _refused_on_the_digest(jobs, parent_id, workers[0])
    assert "recorded no digest" not in waited._log(jobs, parent_id)


def test_judgments_as_written_are_merged_by_the_digest_their_record_names(
        tmp_path, monkeypatch, fake_slurm):
    scheduler, jobs, parent_id, workers, results = waited._done_at_the_scheduler(
        tmp_path, monkeypatch)
    _as_an_earlier_release_named_them(jobs, parent_id)
    for worker, result in zip(workers, results):
        waited._shows(worker, result)
    jobs = waited._pass(tmp_path, scheduler)
    fanout = waited._fanout(jobs, parent_id)
    assert fanout["merged"] is True, jobs.get(parent_id).error
    # Held to a digest, so nothing is said to have been taken without one.
    assert "mergedWithoutWorkerDigest" not in fanout
    assert "without a digest" not in waited._log(jobs, parent_id)
    assert len(waited._later_stages(jobs)) == 1


def test_only_a_record_that_arrived_and_names_none_is_merged_without_a_digest(
        tmp_path, monkeypatch, fake_slurm):
    scheduler, jobs, parent_id, workers, results = waited._done_at_the_scheduler(
        tmp_path, monkeypatch)
    _as_an_earlier_release_named_them(jobs, parent_id)
    # One record names its digest, and the other arrived and names none.
    waited._shows(workers[0], results[0])
    waited._shows(workers[1], {key: value for key, value in results[1].items()
                               if key != "artifactSha256"})
    jobs = waited._pass(tmp_path, scheduler)
    fanout = waited._fanout(jobs, parent_id)
    assert fanout["merged"] is True, jobs.get(parent_id).error
    assert fanout["mergedWithoutWorkerDigest"] == [workers[1].id]
    said = waited._log(jobs, parent_id)
    assert "names no digest" in said and workers[1].id in said
    assert "recorded no digest" not in said


def _adopted(tmp_path, monkeypatch, *, records):
    """Two workers an older controller submitted and never named, which
    this release finds and names. ``records``: their jobs say where the
    worker's own record is written, as a submission through the scheduler
    always did."""
    scheduler = waited._Scheduler()
    jobs, parent_id, root, request = slots._judging(tmp_path, monkeypatch, scheduler)
    for index, model in enumerate(slots.MODELS):
        entry = slots._resolved(request, model)
        job = slots._left_by_an_older_controller(
            tmp_path, jobs, parent_id, request, model, slurm_id=7000 + index,
            revision=entry.get("revision"))
        rr = dict(job.requested_resources)
        if records:
            rr["recordsDirectory"] = str(tmp_path / "records")
        rr["judgeWorker"] = {**rr["judgeWorker"], "dtype": entry.get("dtype"),
                             "judges": entry.get("judges")}
        job.requested_resources = rr
        jobs.store.update(job)
    jobs._reconcile_shard_parents()
    assert all(slot.get("adopted")
               for slot in waited._fanout(jobs, parent_id)["workers"])
    workers = slots._workers(jobs)
    results = [waited._writes(root, request, worker) for worker in workers]
    scheduler.completed = {worker.executor_job_id for worker in workers}
    jobs.poll_slurm()
    return scheduler, jobs, parent_id, workers, results


def test_a_worker_that_was_found_and_named_is_held_to_its_record_too(
        tmp_path, monkeypatch, fake_slurm):
    scheduler, jobs, parent_id, workers, results = _adopted(
        tmp_path, monkeypatch, records=True)
    waited._a_verdict_is_changed(workers[0])
    jobs = waited._pass(tmp_path, scheduler)
    parent = jobs.get(parent_id)
    assert waited._fanout(jobs, parent_id)["merged"] is False
    assert parent.status == "running" and parent.error is None
    assert not waited._later_stages(jobs)

    for worker, result in zip(workers, results):
        waited._shows(worker, result)
    jobs = waited._pass(tmp_path, scheduler)
    _refused_on_the_digest(jobs, parent_id, workers[0])


def test_a_worker_whose_job_names_no_place_for_a_record_is_merged_and_said_so(
        tmp_path, monkeypatch, fake_slurm):
    """There is no record to wait for where the job names no directory one
    is written to: that is said, and it is not said that the worker
    recorded no digest."""
    scheduler, jobs, parent_id, workers, _results = _adopted(
        tmp_path, monkeypatch, records=False)
    jobs = waited._pass(tmp_path, scheduler)
    fanout = waited._fanout(jobs, parent_id)
    assert fanout["merged"] is True, jobs.get(parent_id).error
    assert sorted(fanout["mergedWithoutWorkerDigest"]) == sorted(
        worker.id for worker in workers)
    said = waited._log(jobs, parent_id)
    assert "no directory" in said
    assert "recorded no digest" not in said


@pytest.mark.parametrize("result", [{}, "done"], ids=["empty", "a string"])
def test_a_record_that_is_there_and_says_nothing_is_not_called_missing(
        tmp_path, monkeypatch, fake_slurm, result):
    """A worker of this release whose record is at its path and carries no
    result: the run waited with the words that the record "cannot be read
    yet", at a path where it is."""
    scheduler, jobs, parent_id, workers, results = waited._done_at_the_scheduler(
        tmp_path, monkeypatch)
    waited._shows(workers[0], result)
    waited._shows(workers[1], results[1])
    jobs = waited._pass(tmp_path, scheduler)
    waited._not_merged_and_waiting(jobs, scheduler, parent_id, workers)
    said = [line for line in jobs.get(parent_id).all_logs()
            if workers[0].id in line][-1]
    assert "cannot be read yet" not in said
    assert "is there" in said and "names no digest" in said
    [slot] = [slot for slot in waited._fanout(jobs, parent_id)["workers"]
              if slot.get("awaitingRecord")]
    assert slot["jobId"] == workers[0].id
    assert slot["awaitingRecord"]["recordPath"] == waited._record_path(workers[0])
    assert slot["awaitingRecord"]["present"] is True

    # The worker's own record put there: the run goes on by itself.
    waited._shows(workers[0], results[0])
    jobs = waited._pass(tmp_path, scheduler)
    assert waited._fanout(jobs, parent_id)["merged"] is True


@pytest.mark.parametrize("named", ["an earlier release", "found and named"])
def test_a_record_that_lands_between_two_looks_is_not_taken_for_one_that_names_nothing(
        tmp_path, monkeypatch, fake_slurm, named):
    """The controller read the worker's record to fold it, and then asked
    again whether a record was there. A record that landed in between
    (a worker's record is written in place, so a reader can find it empty
    and then whole) was absent at the first look and there at the second:
    it "arrived and named no digest", and the changed judgments were
    merged while the record on disk named the digest they do not have."""
    if named == "found and named":
        scheduler, jobs, parent_id, workers, results = _adopted(
            tmp_path, monkeypatch, records=True)
    else:
        scheduler, jobs, parent_id, workers, results = waited._done_at_the_scheduler(
            tmp_path, monkeypatch)
        _as_an_earlier_release_named_them(jobs, parent_id)
    waited._a_verdict_is_changed(workers[0])
    for worker in workers:
        if os.path.exists(waited._record_path(worker)):
            os.unlink(waited._record_path(worker))

    jobs = once._controller(tmp_path, scheduler)
    jobs.poll_slurm()
    fold = jobs.reconcile

    def then_it_lands(records_dir, **kwargs):
        done = fold(records_dir, **kwargs)
        only = kwargs.get("only") or set()
        for worker, result in zip(workers, results):
            if f"{worker.id}.json" in only and not os.path.exists(
                    waited._record_path(worker)):
                waited._shows(worker, result)
        return done
    monkeypatch.setattr(jobs, "reconcile", then_it_lands)
    jobs.run_merge_pass()
    monkeypatch.undo()
    fanout = waited._fanout(jobs, parent_id)
    assert all(os.path.exists(waited._record_path(worker)) for worker in workers)
    assert fanout["merged"] is False
    assert not fanout.get("mergedWithoutWorkerDigest")
    assert jobs.get(parent_id).status == "running"

    # The next look folds the record that is there, and holds the file to it.
    jobs = waited._pass(tmp_path, scheduler)
    _refused_on_the_digest(jobs, parent_id, workers[0])


@pytest.mark.parametrize("at_the_path", ["another job's record", "a record cut short",
                                         "a record of a worker that failed"])
def test_only_this_workers_whole_record_counts_as_arrived(
        tmp_path, monkeypatch, fake_slurm, at_the_path):
    """What stands for "the record arrived" is a whole record of this
    worker that says it succeeded. Anything else at the path is waited
    past, and nothing is merged without a digest on the strength of it."""
    scheduler, jobs, parent_id, workers, results = waited._done_at_the_scheduler(
        tmp_path, monkeypatch)
    _as_an_earlier_release_named_them(jobs, parent_id)
    waited._a_verdict_is_changed(workers[0])
    waited._shows(workers[1], results[1])
    path = waited._record_path(workers[0])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    whole = {"schemaVersion": 1, "id": workers[0].id, "kind": "judge-worker",
             "status": "succeeded", "executor": "slurm", "result": {}, "error": None}
    with open(path, "w", encoding="utf-8") as handle:
        if at_the_path == "another job's record":
            json.dump({**whole, "id": "someone-elses"}, handle)
        elif at_the_path == "a record cut short":
            handle.write(json.dumps(whole)[:-20])
        else:
            json.dump({**whole, "status": "running"}, handle)
    jobs = waited._pass(tmp_path, scheduler)
    fanout = waited._fanout(jobs, parent_id)
    assert fanout["merged"] is False
    assert not fanout.get("mergedWithoutWorkerDigest")
