"""A judge's own record is waited for before its judgments are merged.

A judge worker writes its judgments to a file, and then a record that
names the digest of the bytes it wrote. The merge holds each file to that
digest. The scheduler, though, says a job is done by itself, and the merge
went by that: where the scheduler said COMPLETED before the worker's record
could be read (a shared filesystem that shows a file late, a record that
was lost), there was no digest to hold the file to, and it was merged as it
stood. A verdict changed in that file after the worker finished reached the
merge, the run went on to its remaining stages, and neither job carried a
digest (a fourth review of the controller, 2026-12-19, D4).

The merge now waits for the record of every worker this release submitted.
The run says what it waits for and where that record should be, on its log
and on the worker's slot, and after ``JUDGE_RECORD_OVERDUE_SECONDS`` says
that the record is overdue and how a person can go on. It stays a run that
is not finished: a scheduler that is slow to show a file is not a failed
study, and nothing is submitted again. A record that arrives is read on the
next pass, by whichever controller is running: one that matches merges the
run, once, and one that does not match refuses the merge.

A worker that release 0.9.26 or earlier submitted is waited for in the same
way (``test_a_judge_an_earlier_release_submitted_is_held_to_its_own_record``).
Where its record arrives and names no digest, its judgments are merged as
that release merged them, and the run's record says they were taken without
one.
"""
import json
import os
import time

import pytest

from steerlab_server.experiment import tasks

import test_a_continuation_is_submitted_once as once
import test_a_judge_worker_is_recorded_before_the_scheduler_is_asked as slots
import test_judge_fanout as judging
from test_a_continuation_is_submitted_once import settled  # noqa: F401 - a fixture
from test_sharding import fake_slurm  # noqa: F401 - a fixture


class _Scheduler(slots._Scheduler):
    """Says the jobs in ``completed`` have completed, and that every other
    job it is asked about is running."""

    def __init__(self):
        super().__init__()
        self.completed: set[str] = set()

    def poll_state(self, slurm_job_id):
        return "succeeded" if str(slurm_job_id) in self.completed else "running"


def _writes(root, request, worker):
    """The worker runs (a fake judge model) and writes its judgments. Its
    result is returned and goes on no record: that is ``_shows``."""
    spec = worker.requested_resources["judgeWorker"]
    model = spec["model"]
    result = tasks.judge_worker(
        "ev", request["evaluateRun"], model, revision=spec.get("revision"),
        out_path=spec["artifactPath"], root=root, log=lambda *_: None,
        generate_fn=lambda prompt, m=model: judging._verdict_text(m, prompt))
    result.pop("rows", None)
    return result


def _record_path(worker):
    return os.path.join(worker.requested_resources["recordsDirectory"],
                        f"{worker.id}.json")


def _shows(worker, result, *, status="succeeded"):
    """The record file the worker's own process writes when it ends, where
    the controller reads it."""
    path = _record_path(worker)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"schemaVersion": 1, "id": worker.id, "kind": "judge-worker",
                   "status": status, "executor": "slurm",
                   "executorJobID": worker.executor_job_id,
                   "finishedAt": time.time(), "result": result, "error": None,
                   "logs": []}, handle, indent=2, sort_keys=True)


def _a_verdict_is_changed(worker):
    """One verdict another way, in both places a row says it: nothing in
    the file disagrees with itself, and it names the same model, judges,
    packets, and run."""
    path = worker.requested_resources["judgeWorker"]["artifactPath"]
    artifact = json.load(open(path, encoding="utf-8"))
    row = artifact["rows"][0]
    other = "B" if row["winner"] != "B" else "A"
    row["winner"] = other
    if isinstance(row.get("judgment"), dict):
        row["judgment"]["winner"] = other
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(artifact, indent=2, sort_keys=True))


def _done_at_the_scheduler(tmp_path, monkeypatch):
    """Two judges wrote their judgments, and the scheduler says both jobs
    completed. Neither worker's own record can be read yet."""
    scheduler = _Scheduler()
    jobs, parent_id, root, request = slots._judging(tmp_path, monkeypatch,
                                                    scheduler)
    jobs._reconcile_shard_parents()
    workers = slots._workers(jobs)
    results = [_writes(root, request, worker) for worker in workers]
    scheduler.completed = {worker.executor_job_id for worker in workers}
    jobs.poll_slurm()
    assert [jobs.get(worker.id).status for worker in workers] == [
        "succeeded", "succeeded"]
    assert not any("artifactSha256" in (jobs.get(worker.id).result or {})
                   for worker in workers)
    return scheduler, jobs, parent_id, workers, results


def _pass(tmp_path, scheduler):
    """A new controller over the same store, and its merge pass."""
    jobs = once._controller(tmp_path, scheduler)
    jobs.poll_slurm()
    jobs.run_merge_pass()
    return jobs


def _log(jobs, parent_id):
    return "\n".join(jobs.get(parent_id).all_logs())


def _later_stages(jobs):
    """The continuation that runs what is left after the judging: submitted
    only once the judgments are merged. (The one that generated, and
    stopped at the judging step, is there from the start.)"""
    return [job for job in once._continuations(jobs)
            if job.status != "succeeded"]


def _fanout(jobs, parent_id):
    return jobs.get(parent_id).requested_resources["judgeFanout"]


def _judges_accepted(scheduler):
    return [name for name, _script in scheduler.accepted
            if str(name).startswith("sljw-")]


def _not_merged_and_waiting(jobs, scheduler, parent_id, workers, *, links=0):
    parent = jobs.get(parent_id)
    assert parent.requested_resources["judgeFanout"]["merged"] is False
    assert parent.status == "running", (parent.status, parent.error)
    assert parent.error is None
    # Nothing was submitted: no judge again, and no remaining stages.
    assert len(scheduler.accepted) == len(workers), scheduler.accepted
    assert not _later_stages(jobs)
    assert len(slots._workers(jobs)) == len(workers) + links


@pytest.mark.parametrize("changed", [False, True],
                         ids=["judgments as written", "a verdict changed"])
def test_judgments_are_not_merged_on_the_schedulers_word_alone(
        tmp_path, monkeypatch, fake_slurm, changed):
    scheduler, jobs, parent_id, workers, results = _done_at_the_scheduler(
        tmp_path, monkeypatch)
    if changed:
        _a_verdict_is_changed(workers[0])

    jobs.run_merge_pass()
    _not_merged_and_waiting(jobs, scheduler, parent_id, workers)
    # It says what it waits for, and where: on the log, and on each slot.
    said = _log(jobs, parent_id)
    for worker in workers:
        assert worker.id in said and _record_path(worker) in said
    assert "own record" in said
    for slot in _fanout(jobs, parent_id)["workers"]:
        waiting = slot["awaitingRecord"]
        assert waiting["recordPath"].endswith(f"{slot['jobId']}.json")
        assert waiting["since"] and not waiting.get("overdue")

    # Across restarts it waits, says it once, and keeps the time it began.
    began = [slot["awaitingRecord"]["since"]
             for slot in _fanout(jobs, parent_id)["workers"]]
    lines = len(_log(jobs, parent_id).splitlines())
    for _ in range(3):
        jobs = _pass(tmp_path, scheduler)
        _not_merged_and_waiting(jobs, scheduler, parent_id, workers)
    assert [slot["awaitingRecord"]["since"]
            for slot in _fanout(jobs, parent_id)["workers"]] == began
    assert len(_log(jobs, parent_id).splitlines()) <= lines + 3  # one line a controller

    # The records can be read at last, each with the digest of what its
    # worker wrote.
    for worker, result in zip(workers, results):
        _shows(worker, result)
    jobs = _pass(tmp_path, scheduler)
    parent = jobs.get(parent_id)
    if changed:
        assert parent.status == "failed"
        assert "judge fan-out merge refused" in parent.error
        assert workers[0].id in parent.error and "recorded" in parent.error
        assert _fanout(jobs, parent_id)["merged"] is False
        assert not _later_stages(jobs)
        assert len(scheduler.accepted) == len(workers)
        assert not _fanout(jobs, parent_id).get("completionRun")
    else:
        assert _fanout(jobs, parent_id)["merged"] is True, parent.error
        assert parent.status == "running"
        assert len(_later_stages(jobs)) == 1
        assert not any(slot.get("awaitingRecord")
                       for slot in _fanout(jobs, parent_id)["workers"])
        assert not _fanout(jobs, parent_id).get("mergedWithoutWorkerDigest")
    # And it stays so: merged once, or never.
    for _ in range(2):
        jobs = _pass(tmp_path, scheduler)
    assert len(_later_stages(jobs)) == (0 if changed else 1)
    assert len(_judges_accepted(scheduler)) == len(workers)
    assert len(scheduler.accepted) == len(workers) + (0 if changed else 1)


def test_one_record_is_not_enough_for_two_judges(tmp_path, monkeypatch, fake_slurm):
    scheduler, jobs, parent_id, workers, results = _done_at_the_scheduler(
        tmp_path, monkeypatch)
    _shows(workers[0], results[0])
    jobs = _pass(tmp_path, scheduler)
    _not_merged_and_waiting(jobs, scheduler, parent_id, workers)
    first, second = sorted(_fanout(jobs, parent_id)["workers"],
                           key=lambda slot: slot["model"])
    assert not first.get("awaitingRecord")
    assert second["awaitingRecord"]["recordPath"] == _record_path(workers[1])

    _shows(workers[1], results[1])
    jobs = _pass(tmp_path, scheduler)
    assert _fanout(jobs, parent_id)["merged"] is True, jobs.get(parent_id).error


def test_a_record_that_does_not_come_is_said_to_be_overdue_and_still_waited_for(
        tmp_path, monkeypatch, fake_slurm):
    from steerlab_server.api.jobs import JobManager
    scheduler, jobs, parent_id, workers, results = _done_at_the_scheduler(
        tmp_path, monkeypatch)
    jobs.run_merge_pass()
    assert "overdue" not in _log(jobs, parent_id)

    real = time.time
    monkeypatch.setattr(
        time, "time",
        lambda: real() + JobManager.JUDGE_RECORD_OVERDUE_SECONDS + 60)
    jobs = _pass(tmp_path, scheduler)
    _not_merged_and_waiting(jobs, scheduler, parent_id, workers)
    said = _log(jobs, parent_id)
    assert "overdue" in said
    # What a person can do, in the same words: put the record back, or
    # stop the run.
    assert _record_path(workers[0]) in said and "cancel" in said
    assert all(slot["awaitingRecord"]["overdue"] is True
               for slot in _fanout(jobs, parent_id)["workers"])
    lines = len(_log(jobs, parent_id).splitlines())
    for _ in range(2):
        jobs = _pass(tmp_path, scheduler)
    assert len(_log(jobs, parent_id).splitlines()) <= lines + 2

    # Even then, a record that is put back merges the run.
    for worker, result in zip(workers, results):
        _shows(worker, result)
    jobs = _pass(tmp_path, scheduler)
    assert _fanout(jobs, parent_id)["merged"] is True, jobs.get(parent_id).error
    assert len(_later_stages(jobs)) == 1


def test_a_cancel_ends_a_run_that_waits_for_a_record(tmp_path, monkeypatch, fake_slurm):
    scheduler, jobs, parent_id, workers, results = _done_at_the_scheduler(
        tmp_path, monkeypatch)
    jobs.run_merge_pass()
    _not_merged_and_waiting(jobs, scheduler, parent_id, workers)
    jobs.cancel(parent_id)
    jobs = _pass(tmp_path, scheduler)
    assert jobs.get(parent_id).status == "cancelled"
    for worker, result in zip(workers, results):
        _shows(worker, result)
    for _ in range(2):
        jobs = _pass(tmp_path, scheduler)
    assert jobs.get(parent_id).status == "cancelled"
    assert _fanout(jobs, parent_id)["merged"] is False
    assert not _later_stages(jobs)


def test_a_record_that_names_no_digest_is_not_this_releases(
        tmp_path, monkeypatch, fake_slurm):
    """A worker this release submitted records the digest of what it wrote.
    A record under its id that names none says nothing the file can be held
    to."""
    scheduler, jobs, parent_id, workers, results = _done_at_the_scheduler(
        tmp_path, monkeypatch)
    for worker, result in zip(workers, results):
        _shows(worker, {key: value for key, value in result.items()
                        if key != "artifactSha256"})
    jobs = _pass(tmp_path, scheduler)
    parent = jobs.get(parent_id)
    assert parent.status == "failed"
    assert "judge fan-out merge refused" in parent.error
    assert "digest" in parent.error
    assert _fanout(jobs, parent_id)["merged"] is False
    assert not _later_stages(jobs)


def test_the_record_that_counts_is_the_one_of_the_link_that_succeeded(
        tmp_path, monkeypatch, fake_slurm):
    """A worker that was resubmitted: its chain's first job ended without
    success, and the job that followed it finished. The scheduler's word
    for that second job is waited on in the same way, and the record it
    writes (under the chain's first id, as the same script does) is the
    one the file is held to."""
    scheduler = _Scheduler()
    jobs, parent_id, root, request = slots._judging(tmp_path, monkeypatch,
                                                    scheduler)
    jobs._reconcile_shard_parents()
    workers = slots._workers(jobs)
    results = [_writes(root, request, worker) for worker in workers]
    first = workers[0]
    following = jobs.record_external(
        first.kind, status="succeeded", executor="slurm",
        executor_job_id="9100",
        requested_resources=dict(first.requested_resources),
        result={"recordsDirectory":
                first.requested_resources["recordsDirectory"],
                "parentJob": parent_id})
    first.status = "failed"
    first.result = {**(first.result or {}), "resubmittedAs": following.id}
    jobs.store.update(first)
    _shows(workers[1], results[1])
    scheduler.completed = {workers[1].executor_job_id}

    jobs = _pass(tmp_path, scheduler)
    _not_merged_and_waiting(jobs, scheduler, parent_id, workers, links=1)
    waiting = [slot for slot in _fanout(jobs, parent_id)["workers"]
               if slot.get("awaitingRecord")]
    assert [slot["jobId"] for slot in waiting] == [first.id]

    _a_verdict_is_changed(first)
    _shows(first, results[0])
    jobs = _pass(tmp_path, scheduler)
    parent = jobs.get(parent_id)
    assert parent.status == "failed", parent.status
    assert "recorded" in parent.error
    assert _fanout(jobs, parent_id)["merged"] is False


@pytest.mark.parametrize("record", ["shown without a digest", "not shown"])
def test_judges_an_earlier_release_submitted_are_merged_and_said_to_have_no_digest(
        tmp_path, monkeypatch, fake_slurm, record):
    """Release 0.9.26 named a worker by its job, its model, and its output
    alone. Where the record of such a worker arrives and names no digest,
    the run it left judging is merged as that release would have merged
    it. The run's record names the workers whose judgments were taken
    without a digest, and its log says so. A record that has not arrived
    is waited for first, like any other (changed 2026-12-19: it used to be
    merged on the scheduler's word)."""
    scheduler, jobs, parent_id, workers, results = _done_at_the_scheduler(
        tmp_path, monkeypatch)
    parent = jobs.get(parent_id)
    rr = dict(parent.requested_resources)
    fanout = dict(rr["judgeFanout"])
    fanout["workers"] = [{"jobId": slot["jobId"], "model": slot["model"],
                          "artifactPath": slot["artifactPath"]}
                         for slot in fanout["workers"]]
    rr["judgeFanout"] = fanout
    parent.requested_resources = rr
    jobs.store.update(parent)
    def shown():
        for worker, result in zip(workers, results):
            _shows(worker, {key: value for key, value in result.items()
                            if key != "artifactSha256"})
    if record == "shown without a digest":
        shown()
    jobs = _pass(tmp_path, scheduler)
    if record == "not shown":
        _not_merged_and_waiting(jobs, scheduler, parent_id, workers)
        shown()
        jobs = _pass(tmp_path, scheduler)
    parent = jobs.get(parent_id)
    assert _fanout(jobs, parent_id)["merged"] is True, parent.error
    assert sorted(_fanout(jobs, parent_id)["mergedWithoutWorkerDigest"]) == sorted(
        worker.id for worker in workers)
    assert "without a digest" in _log(jobs, parent_id)
    assert len(_judges_accepted(scheduler)) == len(workers)
