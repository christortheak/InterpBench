"""A judge worker is on record before the scheduler is asked for it.

A pipeline that stops at its judging step gets one worker job per judge
model. Each worker used to be given a fresh random id inside the loop that
submitted it, and the run's record named its workers once, after the last
one. So a controller that stopped anywhere in between came back to a run
that named no worker and submitted them all again; a cancel that arrived
while the first was on its way was read by nobody; a reply the scheduler
never gave was followed by another submission. Two judges were given three
and four allocations, and the duplicates wrote the same file.

A worker is now a slot of its run: which run, which judging step, which
packets, and which model as it was resolved. The slots are written on the
run's record before the first hand-over, each with the id its job will have
and the name it is submitted under, and each is finished by whichever
controller finds it, by the rules a pipeline continuation is finished by
(``test_a_continuation_is_submitted_once``,
``test_a_cancel_reaches_a_continuation_being_submitted``): the record
first, then the scheduler by name, and a submission only where the
scheduler has no such job. A cancel on record is read on both sides of
every hand-over.

Before the judgments are merged, each artifact is held to its worker: the
model and the judges it was written for, the run and the packets it
judged, and the digest its worker recorded.
"""
import json
import os

import pytest

from steerlab_server.experiment import tasks

import test_a_cancel_reaches_a_continuation_being_submitted as cancels
import test_a_continuation_is_submitted_once as once
import test_judge_fanout as judging
from test_a_continuation_is_submitted_once import _Stopped
from test_a_continuation_is_submitted_once import settled  # noqa: F401 - a fixture
from test_sharding import fake_slurm  # noqa: F401 - a fixture

MODELS = ["org/m", "other/judge-12b"]


class _Scheduler(cancels._Scheduler):
    """``stop_at`` ends the controller around the n-th submission from now
    (``(n, "before")`` the scheduler has it, or ``(n, "after")``)."""

    def __init__(self):
        super().__init__()
        self.stop_at = None

    def submit(self, bundle, **kwargs):
        if self.stop_at is not None:
            count, when = self.stop_at
            if count == 1:
                self.stop_at, self.stop = None, when
            else:
                self.stop_at = (count - 1, when)
        return super().submit(bundle, **kwargs)


def _judging(tmp_path, monkeypatch, scheduler):
    root, pipe_dir, request = judging._fanout_setup(tmp_path, monkeypatch)
    jobs = once._controller(tmp_path, scheduler)
    parent, _generation = judging._fanout_parent(tmp_path, root, jobs, request,
                                                 pipe_dir)
    return jobs, parent.id, root, request


def _workers(jobs):
    return sorted((job for job in jobs.list() if job.kind == "study-judge-worker"),
                  key=lambda job: job.requested_resources["judgeWorker"]["model"])


def _passes(tmp_path, scheduler, count=3):
    """Controllers over the same store, one after another."""
    for _ in range(count):
        jobs = once._controller(tmp_path, scheduler)
        jobs._reconcile_shard_parents()
        jobs._retry_incomplete_cleanups()
        jobs._reconcile_shard_parents()
    return jobs


def _one_allocation_each(jobs, scheduler, parent_id):
    """Two judges, exactly two accepted allocations, each on record once and
    each with a script, a record, and an output of its own."""
    assert len(scheduler.accepted) == len(MODELS), scheduler.accepted
    workers = _workers(jobs)
    assert [w.requested_resources["judgeWorker"]["model"] for w in workers] == MODELS
    parent = jobs.get(parent_id)
    listed = parent.requested_resources["judgeFanout"]["workers"]
    assert sorted(entry["jobId"] for entry in listed) == sorted(w.id for w in workers)
    assert sorted(entry["model"] for entry in listed) == MODELS
    scripts = [w.requested_resources["scriptPath"] for w in workers]
    outputs = [w.requested_resources["judgeWorker"]["artifactPath"] for w in workers]
    assert len(set(scripts)) == len(set(outputs)) == len(MODELS)
    assert sorted(script for _name, script in scheduler.accepted) == sorted(scripts)
    assert sorted(w.executor_job_id for w in workers) == ["9001", "9002"]
    assert parent.status in ("submitted", "running"), (parent.status, parent.error)
    return workers


# --- a controller that stops ------------------------------------------------------------

def _stop_after_a_worker_is_stored(jobs, which):
    real = jobs.record_external
    seen = []

    def record(kind, **kwargs):
        job = real(kind, **kwargs)
        if kind == "study-judge-worker":
            seen.append(job.id)
            if len(seen) == which:
                raise _Stopped()
        return job
    jobs.record_external = record


def _stop_after_the_runs_record_is_written(jobs, parent_id, which):
    """The controller stops once the run's record has been written for the
    ``which``-th time in this pass."""
    real = jobs.store.update
    seen = []

    def update(job):
        real(job)
        if job.id == parent_id:
            seen.append(1)
            if len(seen) == which:
                raise _Stopped()
    jobs.store.update = update


STOPS = (
    [f"{when} the scheduler has worker {n}" for n in (1, 2)
     for when in ("before", "after")]
    + [f"after worker {n} is stored" for n in (1, 2)]
    # A pass over two judges writes the run's record five times: the
    # slots, then "being handed over" and "named" for each judge.
    + [f"after the run's record is written, time {n}" for n in range(1, 6)])


@pytest.mark.parametrize("stops", STOPS)
def test_two_judges_are_given_two_allocations_wherever_the_controller_stops(
        tmp_path, monkeypatch, fake_slurm, stops):
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    words = stops.split()
    if "scheduler" in stops:
        scheduler.stop_at = (int(words[-1]), words[0])
    elif "stored" in stops:
        _stop_after_a_worker_is_stored(jobs, int(words[2]))
    else:
        _stop_after_the_runs_record_is_written(jobs, parent_id, int(words[-1]))

    try:
        jobs._reconcile_shard_parents()
        stopped = False
    except _Stopped:
        stopped = True
    # Every stop is reached: none of these cases passes by not stopping.
    assert stopped

    jobs = _passes(tmp_path, scheduler)
    _one_allocation_each(jobs, scheduler, parent_id)
    assert scheduler.asked_to_stop == []


def test_the_slots_are_on_record_before_the_first_hand_over(
        tmp_path, monkeypatch, fake_slurm):
    scheduler = _Scheduler()
    jobs, parent_id, _root, request = _judging(tmp_path, monkeypatch, scheduler)
    scheduler.stop_at = (1, "before")
    with pytest.raises(_Stopped):
        jobs._reconcile_shard_parents()

    stored = once._controller(tmp_path, scheduler).get(parent_id)
    fanout = stored.requested_resources["judgeFanout"]
    assert fanout["merged"] is False
    assert fanout["packetsSha256"] == request["packetsSha256"]
    assert [slot["model"] for slot in fanout["workers"]] == MODELS
    ids = [slot["jobId"] for slot in fanout["workers"]]
    names = [slot["submissionName"] for slot in fanout["workers"]]
    assert len(set(ids)) == len(set(names)) == 2
    outputs = [slot["artifactPath"] for slot in fanout["workers"]]
    assert len(set(outputs)) == 2
    assert scheduler.accepted == [] and _workers(jobs) == []


def test_a_reply_the_scheduler_never_gave_is_not_followed_by_another_submission(
        tmp_path, monkeypatch, fake_slurm):
    """The scheduler takes the first worker and its reply is lost."""
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    scheduler.silent = "taken"
    jobs._reconcile_shard_parents()

    jobs = _passes(tmp_path, scheduler)
    workers = _one_allocation_each(jobs, scheduler, parent_id)
    # The job the scheduler took was found by the name it was submitted
    # under, and is on record under the id its script writes its record as.
    assert scheduler.searches
    names = {entry["jobId"]: entry["submissionName"] for entry in
             jobs.get(parent_id).requested_resources["judgeFanout"]["workers"]}
    assert {name for name, _script in scheduler.accepted} == set(names.values())
    for worker in workers:
        assert worker.requested_resources["submissionToken"] == names[worker.id]


def test_a_worker_the_scheduler_cannot_yet_speak_for_is_waited_for(
        tmp_path, monkeypatch, fake_slurm):
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    scheduler.silent = "taken"
    scheduler.cannot_say = True
    jobs._reconcile_shard_parents()
    for _ in range(3):
        jobs = once._controller(tmp_path, scheduler)
        jobs._reconcile_shard_parents()
    # The other judge went ahead; the one whose reply was lost is neither
    # submitted again nor given up.
    assert len(scheduler.accepted) == 2, scheduler.accepted
    assert len(_workers(jobs)) == 1
    assert jobs.get(parent_id).status in ("submitted", "running")

    scheduler.cannot_say = False
    jobs = _passes(tmp_path, scheduler)
    _one_allocation_each(jobs, scheduler, parent_id)


def test_a_refused_worker_fails_its_run_and_is_not_submitted_again(
        tmp_path, monkeypatch, fake_slurm):
    """A refusal is an answer: nothing landed. The run says so, and the
    worker the scheduler did take is not left unnamed."""
    from steerlab_server.api import executors
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    real = scheduler.submit
    calls = []

    def submit(bundle, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise executors.SchedulerSubmitError(
                "sbatch: error: invalid account", returncode=1)
        return real(bundle, **kwargs)
    scheduler.submit = submit
    jobs._reconcile_shard_parents()
    for _ in range(3):
        jobs = once._controller(tmp_path, scheduler)
        jobs._reconcile_shard_parents()
    assert len(calls) == 2 and len(scheduler.accepted) == 1
    parent = jobs.get(parent_id)
    [worker] = _workers(jobs)
    listed = parent.requested_resources["judgeFanout"]["workers"]
    assert worker.id in [entry["jobId"] for entry in listed]
    refused = [entry for entry in listed if entry.get("refused")]
    assert len(refused) == 1 and "invalid account" in refused[0]["refused"]
    # The worker that was taken finishes; the run then fails, with the
    # scheduler's words.
    worker.status = "succeeded"
    jobs.store.update(worker)
    jobs = _passes(tmp_path, scheduler, count=1)
    parent = jobs.get(parent_id)
    assert parent.status == "failed"
    assert "invalid account" in parent.error
    assert len(scheduler.accepted) == 1


# --- a cancel ---------------------------------------------------------------------------

def _stopped_for_good(tmp_path, scheduler, parent_id, *, taken):
    jobs = _passes(tmp_path, scheduler)
    assert len(scheduler.accepted) == taken, scheduler.accepted
    parent = jobs.get(parent_id)
    assert parent.status == "cancelled", (parent.status, parent.error)
    assert "cleanupIncomplete" not in (parent.result or {})
    workers = _workers(jobs)
    assert len(workers) == taken
    for worker in workers:
        assert worker.status == "cancelled"
    assert sorted(scheduler.stopped) == sorted(
        worker.executor_job_id for worker in workers)
    return jobs


def test_a_cancel_given_while_the_scheduler_takes_the_first_judge_stops_it(
        tmp_path, monkeypatch, fake_slurm):
    """The reviewed case, by HTTP: the cancel arrives once the scheduler has
    the first judge and before its id is back. It was answered ``ok``, the
    second judge was submitted anyway, and no stop was ever sent."""
    serve = cancels._route(tmp_path, monkeypatch)
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    answers = []
    scheduler.while_submitting = lambda: answers.append(
        serve(jobs).post(f"/api/jobs/{parent_id}/cancel"))

    jobs._reconcile_shard_parents()

    [answer] = answers
    # Neither "cancelled" nor "the stop failed": there was no job to name.
    assert answer.status_code == 202, answer.json()
    said = answer.json()
    assert said["pending"] is True and said["jobId"] == parent_id
    assert "judge" in said["message"] and "None" not in answer.text
    # No second judge, and the first is stopped by the pass that linked it.
    assert len(scheduler.accepted) == 1, scheduler.accepted
    assert scheduler.asked_to_stop == ["9001"]
    _stopped_for_good(tmp_path, scheduler, parent_id, taken=1)


@pytest.mark.parametrize("stops", ["after the scheduler has it",
                                   "after it is stored"])
def test_a_controller_that_stops_under_a_cancel_leaves_a_judge_that_is_stopped(
        tmp_path, monkeypatch, fake_slurm, stops):
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    if stops == "after the scheduler has it":
        # The scheduler has the first judge, its id never came back, and
        # the cancel is put on record while no controller runs.
        scheduler.stop_at = (1, "after")
    else:
        scheduler.while_submitting = lambda: jobs.store.mark_cancel_requested(
            parent_id)
        _stop_after_a_worker_is_stored(jobs, 1)
    with pytest.raises(_Stopped):
        jobs._reconcile_shard_parents()
    assert jobs.store.mark_cancel_requested(parent_id)
    assert scheduler.asked_to_stop == [] and len(scheduler.accepted) == 1

    _stopped_for_good(tmp_path, scheduler, parent_id, taken=1)


def test_a_judges_stop_the_scheduler_does_not_confirm_is_asked_again(
        tmp_path, monkeypatch, fake_slurm):
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    scheduler.while_submitting = lambda: jobs.store.mark_cancel_requested(parent_id)
    scheduler.unconfirmed = 1
    jobs._reconcile_shard_parents()
    assert scheduler.asked_to_stop == ["9001"] and scheduler.stopped == []

    _stopped_for_good(tmp_path, scheduler, parent_id, taken=1)
    assert scheduler.asked_to_stop == ["9001", "9001"]


def test_a_cancel_given_before_any_judge_is_handed_over_submits_none(
        tmp_path, monkeypatch, fake_slurm):
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    # The slots are written; the cancel arrives before the first hand-over.
    scheduler.stop_at = (1, "before")
    with pytest.raises(_Stopped):
        jobs._reconcile_shard_parents()
    jobs = once._controller(tmp_path, scheduler)
    jobs.cancel(parent_id)

    _stopped_for_good(tmp_path, scheduler, parent_id, taken=0)


def test_a_cancel_reaches_a_judge_whose_reply_was_lost(
        tmp_path, monkeypatch, fake_slurm):
    """The scheduler took the first judge and never said so, and a cancel
    is given before anyone knows: the job is found by its name, linked, and
    stopped; the second judge is not submitted."""
    serve = cancels._route(tmp_path, monkeypatch)
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    scheduler.stop_at = (1, "after")
    with pytest.raises(_Stopped):
        jobs._reconcile_shard_parents()

    jobs = once._controller(tmp_path, scheduler)
    answer = serve(jobs).post(f"/api/jobs/{parent_id}/cancel")
    assert answer.status_code == 202, answer.json()
    assert scheduler.asked_to_stop == []

    _stopped_for_good(tmp_path, scheduler, parent_id, taken=1)


# --- an artifact is held to its worker before the merge ----------------------------------

def _judge(jobs, root, request, worker, *, as_model=None):
    """The worker runs (a fake judge model) and its record is folded onto
    its job, as the reconciler folds it."""
    spec = worker.requested_resources["judgeWorker"]
    model = as_model or spec["model"]
    result = tasks.judge_worker(
        "ev", request["evaluateRun"], model, revision=spec.get("revision"),
        out_path=spec["artifactPath"], root=root, log=lambda *_: None,
        generate_fn=lambda prompt, m=model: judging._verdict_text(m, prompt))
    result.pop("rows", None)
    worker.status = "succeeded"
    worker.result = result
    jobs.store.update(worker)
    return result


def _judged(tmp_path, monkeypatch):
    scheduler = _Scheduler()
    jobs, parent_id, root, request = _judging(tmp_path, monkeypatch, scheduler)
    jobs._reconcile_shard_parents()
    return scheduler, jobs, parent_id, root, request


def test_artifacts_that_are_their_workers_are_merged(
        tmp_path, monkeypatch, fake_slurm):
    scheduler, jobs, parent_id, root, request = _judged(tmp_path, monkeypatch)
    for worker in _workers(jobs):
        _judge(jobs, root, request, worker)
    jobs = _passes(tmp_path, scheduler, count=1)
    parent = jobs.get(parent_id)
    assert parent.requested_resources["judgeFanout"]["merged"] is True, parent.error
    assert parent.status == "running"


def test_an_artifact_altered_after_its_worker_recorded_it_is_not_merged(
        tmp_path, monkeypatch, fake_slurm):
    scheduler, jobs, parent_id, root, request = _judged(tmp_path, monkeypatch)
    workers = _workers(jobs)
    for worker in workers:
        _judge(jobs, root, request, worker)
    # The same judgments, written again by something that is not the worker:
    # every row is there, and the bytes are not the ones it recorded.
    path = workers[0].requested_resources["judgeWorker"]["artifactPath"]
    artifact = json.load(open(path, encoding="utf-8"))
    for row in artifact["rows"]:
        row["winner"] = "A"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, sort_keys=True)

    jobs = _passes(tmp_path, scheduler, count=1)
    parent = jobs.get(parent_id)
    assert parent.status == "failed"
    assert "judge fan-out merge refused" in parent.error
    assert workers[0].id in parent.error and "recorded" in parent.error
    assert parent.requested_resources["judgeFanout"]["merged"] is False
    assert os.path.isfile(path)


def test_an_artifact_written_for_another_model_is_not_merged(
        tmp_path, monkeypatch, fake_slurm):
    """Two workers that wrote one file is how a duplicate used to end: the
    file at a worker's path was the other one's. An artifact is its
    worker's only if it says so."""
    scheduler, jobs, parent_id, root, request = _judged(tmp_path, monkeypatch)
    first, second = _workers(jobs)
    _judge(jobs, root, request, first)
    _judge(jobs, root, request, second)
    # The second worker's output, at the first worker's path, recorded by
    # the first as its own.
    theirs = second.requested_resources["judgeWorker"]["artifactPath"]
    mine = first.requested_resources["judgeWorker"]["artifactPath"]
    payload = open(theirs, "rb").read()
    with open(mine, "wb") as handle:
        handle.write(payload)
    first.result = {**first.result, "artifactSha256": second.result["artifactSha256"]}
    jobs.store.update(first)

    jobs = _passes(tmp_path, scheduler, count=1)
    parent = jobs.get(parent_id)
    assert parent.status == "failed"
    assert "judge fan-out merge refused" in parent.error
    assert MODELS[0] in parent.error and MODELS[1] in parent.error
    assert parent.requested_resources["judgeFanout"]["merged"] is False


# --- what an older controller left -------------------------------------------------------

def _left_by_an_older_controller(tmp_path, jobs, parent_id, request, model, *,
                                 slurm_id, revision="abc"):
    """A worker as release 0.9.26 stored it: submitted, its record naming
    its run, and the run's record naming nothing (the workers were named
    once, after the last, and the controller stopped before that)."""
    folder = tmp_path / "sub" / f"old-{slurm_id}"
    folder.mkdir(parents=True)
    script = folder / "run.sbatch"
    script.write_text(
        "#!/bin/sh\npython -m steerlab_server.cli experiment judge-worker ev "
        f"--awaiting-run {request['evaluateRun']} --model {model}\n",
        encoding="utf-8")
    return jobs.record_external(
        "study-judge-worker", status="running", executor="slurm",
        executor_job_id=str(slurm_id),
        requested_resources={
            "parentJob": parent_id, "scriptPath": str(script),
            "judgeWorker": {"model": model, "revision": revision,
                            "dtype": None, "judges": ["judge-1"],
                            "artifactPath": str(folder / "judgments.json")}})


def _resolved(request, model):
    [entry] = [entry for entry in request["judgeModels"]
               if entry["model"] == model]
    return entry


def test_a_worker_an_older_controller_left_unnamed_is_taken_not_submitted_again(
        tmp_path, monkeypatch, fake_slurm):
    scheduler = _Scheduler()
    jobs, parent_id, _root, request = _judging(tmp_path, monkeypatch, scheduler)
    entry = _resolved(request, MODELS[0])
    left = _left_by_an_older_controller(
        tmp_path, jobs, parent_id, request, MODELS[0], slurm_id=77,
        revision=entry.get("revision"))

    jobs = _passes(tmp_path, scheduler)

    # One submission, for the judge that had none.
    assert len(scheduler.accepted) == 1, scheduler.accepted
    workers = _workers(jobs)
    assert [w.requested_resources["judgeWorker"]["model"] for w in workers] == MODELS
    assert workers[0].id == left.id and workers[0].executor_job_id == "77"
    listed = jobs.get(parent_id).requested_resources["judgeFanout"]["workers"]
    assert sorted(slot["jobId"] for slot in listed) == sorted(w.id for w in workers)
    [taken] = [slot for slot in listed if slot["jobId"] == left.id]
    assert taken["artifactPath"] == left.requested_resources["judgeWorker"]["artifactPath"]


def test_two_workers_an_older_controller_left_for_one_judge_stop_the_run_for_a_person(
        tmp_path, monkeypatch, fake_slurm):
    scheduler = _Scheduler()
    jobs, parent_id, _root, request = _judging(tmp_path, monkeypatch, scheduler)
    entry = _resolved(request, MODELS[0])
    left = [_left_by_an_older_controller(
        tmp_path, jobs, parent_id, request, MODELS[0], slurm_id=slurm_id,
        revision=entry.get("revision")) for slurm_id in (77, 78)]

    jobs = _passes(tmp_path, scheduler)

    assert scheduler.accepted == [] and scheduler.asked_to_stop == []
    parent = jobs.get(parent_id)
    assert parent.status == "failed" and parent.error.startswith("judge_review")
    for job in left:
        assert job.id in parent.error and jobs.get(job.id).status == "running"
    assert "Slurm 77" in parent.error and "Slurm 78" in parent.error
    assert "judgeFanout" not in parent.requested_resources


def test_two_models_whose_names_reduce_to_one_have_an_output_each(
        tmp_path, monkeypatch, fake_slurm):
    """The output's name comes from the model's, with every character a
    file name cannot hold replaced: two models can reduce to one name."""
    scheduler = _Scheduler()
    root, pipe_dir, request = judging._fanout_setup(tmp_path, monkeypatch)
    twin = {**_resolved(request, MODELS[0]), "model": "org-m",
            "judges": ["judge-9"]}
    request = {**request, "judgeModels": [
        *request["judgeModels"], twin,
        # And the same judge named twice is one worker.
        dict(_resolved(request, MODELS[1]))]}
    jobs = once._controller(tmp_path, scheduler)
    parent, _generation = judging._fanout_parent(tmp_path, root, jobs, request,
                                                 pipe_dir)
    jobs = _passes(tmp_path, scheduler)

    assert len(scheduler.accepted) == 3, scheduler.accepted
    listed = jobs.get(parent.id).requested_resources["judgeFanout"]["workers"]
    assert sorted(slot["model"] for slot in listed) == sorted([*MODELS, "org-m"])
    assert len({slot["artifactPath"] for slot in listed}) == 3
    assert len({slot["bundleDirectory"] for slot in listed}) == 3
    assert len({slot["jobId"] for slot in listed}) == 3


# --- what an independent review of this change found (2026-12-18) -----------------------

def test_a_cancel_given_while_the_second_judge_is_being_prepared_stops_both(
        tmp_path, monkeypatch, fake_slurm):
    """The first judge is live and named; the pass has read "no cancel" for
    the second and is preparing it. The cancel that arrives then used to
    count only judges already handed over: it stopped the first, marked the
    run cancelled, and the pass submitted the second under a run nobody
    would look at again."""
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    real = jobs._judge_worker_bundle
    prepared, answers = [], []

    def bundle(parent, fanout, slot):
        prepared.append(slot["model"])
        made = real(parent, fanout, slot)
        if len(prepared) == 2:
            answers.append(jobs.cancel(parent_id))
            # Not terminal while a judge may still be handed over: the
            # cancel is on record, and waits for the pass.
            assert jobs.get(parent_id).status != "cancelled"
            assert jobs.cancel_waiting(parent_id)["pending"] is True
        return made
    jobs._judge_worker_bundle = bundle

    jobs._reconcile_shard_parents()

    assert answers == [False]
    # The second judge was prepared and never handed over: the cancel is
    # read again once "being handed over" is on record.
    assert len(scheduler.accepted) == 1, scheduler.accepted
    jobs = _passes(tmp_path, scheduler)
    assert len(scheduler.accepted) == 1, scheduler.accepted
    parent = jobs.get(parent_id)
    assert parent.status == "cancelled", (parent.status, parent.error)
    # Whatever the scheduler was given is stopped; nothing runs on.
    workers = _workers(jobs)
    assert len(workers) == len(scheduler.accepted)
    assert all(worker.status == "cancelled" for worker in workers)
    assert sorted(scheduler.stopped) == sorted(
        worker.executor_job_id for worker in workers)


def test_judges_an_earlier_release_named_are_merged_as_it_named_them(
        tmp_path, monkeypatch, fake_slurm):
    """Release 0.9.26 named a worker by its job, its model, and its output
    alone. A run it left judging is merged by this controller: what the
    run's record does not say about a worker is read from the worker's own
    record, and what neither says is not held against its artifact."""
    scheduler, jobs, parent_id, root, request = _judged(tmp_path, monkeypatch)
    assert any(entry.get("revision") for entry in request["judgeModels"])
    parent = jobs.get(parent_id)
    rr = dict(parent.requested_resources)
    fanout = dict(rr["judgeFanout"])
    fanout["workers"] = [{"jobId": slot["jobId"], "model": slot["model"],
                          "artifactPath": slot["artifactPath"]}
                         for slot in fanout["workers"]]
    rr["judgeFanout"] = fanout
    parent.requested_resources = rr
    jobs.store.update(parent)
    for worker in _workers(jobs):
        _judge(jobs, root, request, worker)

    jobs = _passes(tmp_path, scheduler, count=1)
    parent = jobs.get(parent_id)
    assert parent.requested_resources["judgeFanout"]["merged"] is True, parent.error
    # No judge was submitted again (the third job is the remaining stages).
    assert len([name for name, _script in scheduler.accepted
                if name.startswith("sljw-")]) == len(MODELS)


def _job_limit():
    from steerlab_server.api import executors
    refusal = executors.SchedulerSubmitError(
        "sbatch: error: QOSMaxSubmitJobPerUserLimit\n"
        "sbatch: error: Batch job submission failed: Job violates "
        "accounting/QOS policy (job submit limit, user's size and/or time "
        "limits)", returncode=1)
    assert executors.submit_refusal_kind(str(refusal)) == "jobLimit"
    return refusal


@pytest.mark.parametrize("refusal", ["the job limit", "a maintenance window"])
def test_a_refusal_that_clears_on_its_own_holds_the_judge_and_asks_again(
        tmp_path, monkeypatch, fake_slurm, refusal):
    """The cluster's job limit is reached, or the walltime crosses a
    maintenance window: nothing landed, and the limit frees. The judge is
    held and handed over again, not refused for good; a shard part is held
    on the same answer."""
    monkeypatch.setattr(type(once._controller(tmp_path, _Scheduler())),
                        "JUDGE_HOLD_SECONDS", 0.0, raising=False)
    said = (_job_limit() if refusal == "the job limit" else RuntimeError(
        "requested walltime crosses a configured maintenance window"))
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    real, refusing = scheduler.submit, [True]

    def submit(bundle, **kwargs):
        if refusing[0]:
            raise said
        return real(bundle, **kwargs)
    scheduler.submit = submit

    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status not in ("failed", "cancelled"), parent.error
    slots = parent.requested_resources["judgeFanout"]["workers"]
    assert [jobs._judge_slot_state(slot) for slot in slots] == ["waiting"] * 2
    assert all(slot["held"]["lastRefusal"] for slot in slots)
    assert scheduler.accepted == []

    refusing[0] = False
    jobs = _passes(tmp_path, scheduler)
    _one_allocation_each(jobs, scheduler, parent_id)


def test_a_held_judge_is_not_asked_for_again_before_its_pause(
        tmp_path, monkeypatch, fake_slurm):
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    asked = []

    def submit(bundle, **kwargs):
        asked.append(1)
        raise _job_limit()
    scheduler.submit = submit
    jobs._reconcile_shard_parents()
    jobs._reconcile_shard_parents()
    jobs._reconcile_shard_parents()
    assert len(asked) == len(MODELS)
    # A cancel reaches a held judge: it is withdrawn, and the run ends.
    assert jobs.cancel(parent_id) is False
    jobs = _passes(tmp_path, scheduler)
    parent = jobs.get(parent_id)
    assert parent.status == "cancelled", (parent.status, parent.error)
    assert scheduler.accepted == [] and _workers(jobs) == []


# --- what a second review, of those fixes, found (2026-12-18) ---------------------------

def test_a_run_is_not_ended_while_a_judge_may_be_in_the_scheduler_unnamed(
        tmp_path, monkeypatch, fake_slurm):
    """Judge 1 is named and running; judge 2 was taken and its reply lost.
    A cancel stops judge 1, and the scheduler cannot yet say about judge 2.
    The run used to read cancelled there, was never looked at again, and
    judge 2 ran on, never looked for and never stopped."""
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    real, calls = scheduler.submit, []

    def submit(bundle, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            scheduler.silent = "taken"
        return real(bundle, **kwargs)
    scheduler.submit = submit
    scheduler.cannot_say = True
    jobs._reconcile_shard_parents()
    assert jobs.cancel(parent_id) is False
    jobs._reconcile_shard_parents()
    jobs._retry_incomplete_cleanups()
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status not in ("cancelled", "failed", "succeeded"), parent.status
    assert jobs.cancel_waiting(parent_id)["pending"] is True

    scheduler.cannot_say = False
    jobs = _passes(tmp_path, scheduler)
    assert jobs.get(parent_id).status == "cancelled"
    assert sorted(scheduler.asked_to_stop) == ["9001", "9002"]


def test_a_cancel_waits_for_a_first_judge_whose_reply_was_lost(
        tmp_path, monkeypatch, fake_slurm):
    """The other order: judge 1 taken and unanswered, judge 2 withdrawn by
    the cancel. One withdrawn judge and none named is not a stopped run."""
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    scheduler.stop_at = (1, "after")
    with pytest.raises(_Stopped):
        jobs._reconcile_shard_parents()
    scheduler.cannot_say = True
    jobs = once._controller(tmp_path, scheduler)
    assert jobs.cancel(parent_id) is False
    jobs._reconcile_shard_parents()
    assert jobs.get(parent_id).status != "cancelled"

    scheduler.cannot_say = False
    jobs = _passes(tmp_path, scheduler)
    assert jobs.get(parent_id).status == "cancelled"
    assert scheduler.asked_to_stop == ["9001"] and len(scheduler.accepted) == 1


def test_an_unreachable_scheduler_is_not_a_refusal(tmp_path, monkeypatch, fake_slurm):
    """sbatch could not reach the controller: that is no answer about the
    job. The judge is looked for by name and handed over again, as a shard
    part is; it used to be refused for good."""
    from steerlab_server.api import executors
    said = executors.SchedulerSubmitError(
        "sbatch: error: Batch job submission failed: Unable to contact "
        "slurm controller (connect failure)", returncode=1)
    assert executors.submit_refusal_kind(str(said)) == "retryLater"
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    real, refusing = scheduler.submit, [True]

    def submit(bundle, **kwargs):
        if refusing[0]:
            raise said
        return real(bundle, **kwargs)
    scheduler.submit = submit
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status != "failed", parent.error
    assert "refused" not in [jobs._judge_slot_state(slot) for slot in
                             parent.requested_resources["judgeFanout"]["workers"]]
    refusing[0] = False
    jobs = _passes(tmp_path, scheduler)
    _one_allocation_each(jobs, scheduler, parent_id)


def test_the_general_policy_sentence_holds_a_judge_for_a_day_at_most(
        tmp_path, monkeypatch, fake_slurm):
    """The accounting sentence with no reason code may be the job limit: the
    judge is held on it, and refused only when a day of it has passed."""
    import time as clock
    from steerlab_server.api import executors
    said = executors.SchedulerSubmitError(
        "sbatch: error: Batch job submission failed: Job violates "
        "accounting/QOS policy (job submit limit, user's size and/or time "
        "limits)", returncode=1)
    assert executors.submit_refusal_kind(str(said)) == "policy"
    monkeypatch.setattr(type(once._controller(tmp_path, _Scheduler())),
                        "JUDGE_HOLD_SECONDS", 0.0, raising=False)
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)

    def submit(bundle, **kwargs):
        raise said
    scheduler.submit = submit
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status != "failed", parent.error
    slots = parent.requested_resources["judgeFanout"]["workers"]
    assert [jobs._judge_slot_state(slot) for slot in slots] == ["waiting"] * 2

    now = clock.time()
    monkeypatch.setattr(clock, "time", lambda: now + 90000.0)
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status == "failed"
    assert "accounting/QOS policy" in parent.error


# --- what a third review, of those fixes, found (2026-12-18) ----------------------------

def _states(jobs, parent_id):
    return [jobs._judge_slot_state(slot) for slot in
            jobs.get(parent_id).requested_resources["judgeFanout"]["workers"]]


def _second_reply(scheduler, how):
    """The scheduler's reply to the second submission is lost: ``"taken"``
    (the job is there) or ``"lost"`` (it never was)."""
    real, calls = scheduler.submit, []

    def submit(bundle, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            scheduler.silent = how
        return real(bundle, **kwargs)
    scheduler.submit = submit


@pytest.mark.parametrize("second", ["its reply was lost", "held for the job limit"])
def test_a_fan_out_that_cannot_finish_hands_over_no_further_judge(
        tmp_path, monkeypatch, fake_slurm, second):
    """Judge 1 has failed, so the fan-out cannot complete. Judge 2 was not
    yet a job (its reply lost and the job never taken, or held). When the
    scheduler could say "no such job", or the hold cleared, judge 2 used
    to be submitted fresh, and the run was marked failed in the same pass
    with that judge running under it."""
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    refusing = [second == "held for the job limit"]
    if refusing[0]:
        monkeypatch.setattr(type(jobs), "JUDGE_HOLD_SECONDS", 0.0)
        real, calls = scheduler.submit, []

        def submit(bundle, **kwargs):
            calls.append(1)
            if len(calls) >= 2 and refusing[0]:
                raise _job_limit()
            return real(bundle, **kwargs)
        scheduler.submit = submit
    else:
        _second_reply(scheduler, "lost")
        scheduler.cannot_say = True
    jobs._reconcile_shard_parents()
    assert len(scheduler.accepted) == 1
    [worker] = _workers(jobs)
    worker.status, worker.error = "failed", "the judge model did not load"
    jobs.store.update(worker)

    scheduler.cannot_say = False
    refusing[0] = False
    jobs = _passes(tmp_path, scheduler)

    assert len(scheduler.accepted) == 1, scheduler.accepted
    parent = jobs.get(parent_id)
    assert parent.status == "failed", (parent.status, parent.error)
    assert _states(jobs, parent_id) == ["recorded", "withdrawn"]
    assert worker.id in parent.error and "still running" not in parent.error
    assert "was not submitted" in parent.error or "were not submitted" in parent.error
    assert "a cancel was on record" not in parent.error


def test_a_lost_worker_record_does_not_end_a_run_with_a_judge_unnamed(
        tmp_path, monkeypatch, fake_slurm):
    """A named judge's record is gone while another was taken with its
    reply lost. The run used to be failed there ("lost track"), and the
    unnamed judge was never looked for."""
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    _second_reply(scheduler, "taken")
    scheduler.cannot_say = True
    jobs._reconcile_shard_parents()
    [worker] = _workers(jobs)
    jobs._jobs.pop(worker.id)
    jobs._reconcile_shard_parents()
    assert jobs.get(parent_id).status not in ("failed", "cancelled", "succeeded")
    assert _states(jobs, parent_id) == ["recorded", "handed"]

    scheduler.cannot_say = False
    jobs._reconcile_shard_parents()
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert _states(jobs, parent_id) == ["recorded", "recorded"]
    assert parent.status == "failed" and "lost track" in parent.error
    # The judge that was found is named, so a cancel of the run reaches it.
    [found] = _workers(jobs)
    assert found.executor_job_id == "9002"
    assert found.id in parent.error and "cancel this run" in parent.error


@pytest.mark.parametrize("second", ["held", "unanswered"])
def test_a_judge_still_to_be_named_keeps_a_fan_out_from_merging(
        tmp_path, monkeypatch, fake_slurm, second):
    """Every judge that is a job has succeeded, and one is not a job yet.
    The fan-out is neither merged (one judge short) nor ended."""
    scheduler = _Scheduler()
    jobs, parent_id, root, request = _judging(tmp_path, monkeypatch, scheduler)
    if second == "held":
        real, calls = scheduler.submit, []

        def submit(bundle, **kwargs):
            calls.append(1)
            if len(calls) >= 2:
                raise _job_limit()
            return real(bundle, **kwargs)
        scheduler.submit = submit
    else:
        _second_reply(scheduler, "taken")
        scheduler.cannot_say = True
    jobs._reconcile_shard_parents()
    [worker] = _workers(jobs)
    _judge(jobs, root, request, worker)
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status not in ("failed", "cancelled", "succeeded"), (
        parent.status, parent.error)
    assert parent.requested_resources["judgeFanout"]["merged"] is False
    assert _states(jobs, parent_id) == [
        "recorded", "waiting" if second == "held" else "handed"]


def test_no_such_job_is_not_final_for_a_judge_just_handed_over(
        tmp_path, monkeypatch, fake_slurm, settled):
    """The reply is lost and the scheduler has no job of that name yet.
    Inside the time a job handed over may still appear, nothing is
    submitted again, by this controller or the next."""
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    settled(True)
    scheduler.silent = "lost"
    jobs._reconcile_shard_parents()
    taken = len(scheduler.accepted)
    for _ in range(3):
        jobs = once._controller(tmp_path, scheduler)
        jobs._reconcile_shard_parents()
    assert len(scheduler.accepted) == taken, scheduler.accepted
    assert _states(jobs, parent_id)[0] == "handed"
    assert jobs.get(parent_id).status not in ("failed", "cancelled", "succeeded")

    settled(False)
    jobs = _passes(tmp_path, scheduler)
    _one_allocation_each(jobs, scheduler, parent_id)


def test_a_withdrawn_judge_does_not_end_a_run_whose_other_judge_still_runs(
        tmp_path, monkeypatch, fake_slurm):
    """A cancel withdraws judge 2 while judge 1 runs, and the scheduler
    does not confirm judge 1's stop. The run does not read cancelled until
    it does."""
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    scheduler.while_submitting = lambda: jobs.store.mark_cancel_requested(parent_id)
    scheduler.unconfirmed = 5
    for _ in range(3):
        jobs._reconcile_shard_parents()
        assert _states(jobs, parent_id) == ["recorded", "withdrawn"]
        assert jobs.get(parent_id).status != "cancelled"
    [worker] = _workers(jobs)
    assert worker.status != "cancelled"
    scheduler.unconfirmed = 0
    _stopped_for_good(tmp_path, scheduler, parent_id, taken=1)


def test_an_unreachable_scheduler_does_not_fail_a_run_whose_judges_merged(
        tmp_path, monkeypatch, fake_slurm):
    """Both judges succeeded and their judgments are merged. sbatch cannot
    reach the scheduler for the remaining stages: that is no answer about
    the job. The run used to be failed, "judge fan-out merge refused",
    though the merge was complete."""
    from steerlab_server.api import executors
    scheduler = _Scheduler()
    jobs, parent_id, root, request = _judging(tmp_path, monkeypatch, scheduler)
    jobs._reconcile_shard_parents()
    for worker in _workers(jobs):
        _judge(jobs, root, request, worker)
    real, unreachable = scheduler.submit, [True]

    def submit(bundle, **kwargs):
        if unreachable[0]:
            raise executors.SchedulerSubmitError(
                "sbatch: error: Batch job submission failed: Unable to "
                "contact slurm controller (connect failure)", returncode=1)
        return real(bundle, **kwargs)
    scheduler.submit = submit
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status != "failed", parent.error
    assert parent.requested_resources["judgeFanout"]["merged"] is True
    assert len(scheduler.accepted) == 2

    unreachable[0] = False
    jobs = _passes(tmp_path, scheduler)
    parent = jobs.get(parent_id)
    assert parent.status != "failed", parent.error
    assert len(scheduler.accepted) == 3, scheduler.accepted
    assert parent.requested_resources.get("continuationJob")


def test_a_judge_that_cannot_be_prepared_is_held_and_then_refused(
        tmp_path, monkeypatch, fake_slurm):
    """The judge's script cannot be written (no room). That used to raise
    out of the pass, on every pass, for ever. The judge is held and tried
    again after a pause, and refused when a day of it has passed."""
    import time as clock
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    real, failing = jobs._judge_worker_bundle, [True]

    def bundle(parent, fanout, slot):
        if failing[0]:
            raise OSError(28, "No space left on device")
        return real(parent, fanout, slot)
    monkeypatch.setattr(type(jobs), "_judge_worker_bundle",
                        lambda self, parent, fanout, slot: bundle(parent, fanout, slot))
    for _ in range(4):
        jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status not in ("failed", "cancelled", "succeeded"), parent.error
    assert _states(jobs, parent_id) == ["waiting", "waiting"]
    held = [slot["held"] for slot in
            parent.requested_resources["judgeFanout"]["workers"]]
    # Asked once each, then paused: not once a pass.
    assert [one["attempts"] for one in held] == [1, 1]
    assert all("No space left" in one["lastRefusal"] for one in held)
    assert scheduler.accepted == []

    now = clock.time()
    monkeypatch.setattr(clock, "time", lambda: now + 90000.0)
    jobs._reconcile_shard_parents()
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status == "failed" and "could not be prepared" in parent.error
    assert scheduler.accepted == []


def test_a_judge_that_could_not_be_prepared_is_handed_over_when_it_can_be(
        tmp_path, monkeypatch, fake_slurm):
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    monkeypatch.setattr(type(jobs), "JUDGE_HOLD_SECONDS", 0.0)
    real, failing = type(jobs)._judge_worker_bundle, [True]

    def bundle(self, parent, fanout, slot):
        if failing[0]:
            raise OSError(28, "No space left on device")
        return real(self, parent, fanout, slot)
    monkeypatch.setattr(type(jobs), "_judge_worker_bundle", bundle)
    jobs._reconcile_shard_parents()
    assert scheduler.accepted == []
    failing[0] = False
    jobs = _passes(tmp_path, scheduler)
    _one_allocation_each(jobs, scheduler, parent_id)


# --- what an independent review of the third review's fixes found (2026-12-18) ----------

def test_a_long_wait_for_the_job_limit_is_not_a_day_of_some_other_trouble(
        tmp_path, monkeypatch, fake_slurm):
    """A judge is held for the job limit for more than a day, which is
    allowed. One failure to prepare it, or one general accounting
    sentence, then used to refuse it at once: each kind of hold counted
    its day from the first hold of any kind."""
    import time as clock
    from steerlab_server.api import executors
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    monkeypatch.setattr(type(jobs), "JUDGE_HOLD_SECONDS", 0.0)
    real_submit, calls, saying = scheduler.submit, [], ["limit"]

    def submit(bundle, **kwargs):
        calls.append(1)
        if len(calls) >= 2 and saying[0] == "limit":
            raise _job_limit()
        if len(calls) >= 2 and saying[0] == "policy":
            raise executors.SchedulerSubmitError(
                "sbatch: error: Batch job submission failed: Job violates "
                "accounting/QOS policy (job submit limit, user's size "
                "and/or time limits)", returncode=1)
        return real_submit(bundle, **kwargs)
    scheduler.submit = submit
    jobs._reconcile_shard_parents()
    assert _states(jobs, parent_id) == ["recorded", "waiting"]

    now = clock.time()
    monkeypatch.setattr(clock, "time", lambda: now + 90000.0)
    real_bundle, failing = type(jobs)._judge_worker_bundle, [True]

    def bundle(self, parent, fanout, slot):
        if failing[0]:
            failing[0] = False
            raise OSError(28, "No space left on device")
        return real_bundle(self, parent, fanout, slot)
    monkeypatch.setattr(type(jobs), "_judge_worker_bundle", bundle)
    jobs._reconcile_shard_parents()
    assert _states(jobs, parent_id) == ["recorded", "waiting"]
    assert jobs.get(parent_id).status not in ("failed", "cancelled", "succeeded")

    saying[0] = "policy"
    jobs._reconcile_shard_parents()
    assert _states(jobs, parent_id) == ["recorded", "waiting"]
    assert jobs.get(parent_id).status not in ("failed", "cancelled", "succeeded")

    saying[0] = None
    jobs = _passes(tmp_path, scheduler)
    _one_allocation_each(jobs, scheduler, parent_id)
    # What was said of the wait is not left on a judge that is now a job.
    assert not any(slot.get("held") for slot in
                   jobs.get(parent_id).requested_resources["judgeFanout"]["workers"])


def test_a_judge_that_can_never_be_prepared_is_refused_at_once(
        tmp_path, monkeypatch, fake_slurm):
    """Only what can pass is waited for. A fault in the judge's own
    settings fails the run with its reason, and nothing is submitted."""
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)

    def bundle(self, parent, fanout, slot):
        raise KeyError("partition")
    monkeypatch.setattr(type(jobs), "_judge_worker_bundle", bundle)
    jobs._reconcile_shard_parents()
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status == "failed", parent.status
    assert "could not be prepared" in parent.error and "partition" in parent.error
    assert scheduler.accepted == []


def test_a_judge_withdrawn_because_the_fan_out_could_not_finish_is_never_one_that_succeeded(
        tmp_path, monkeypatch, fake_slurm):
    """Should the other judges then all read succeeded (a failed one
    resumed, say), the fan-out is still one judge short: it fails for that
    reason, and is not sent to a merge that would refuse it for another."""
    scheduler = _Scheduler()
    jobs, parent_id, root, request = _judging(tmp_path, monkeypatch, scheduler)
    real, calls = scheduler.submit, []

    def submit(bundle, **kwargs):
        calls.append(1)
        if len(calls) >= 2:
            raise _job_limit()
        return real(bundle, **kwargs)
    scheduler.submit = submit
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    held = parent.requested_resources["judgeFanout"]["workers"][1]
    jobs._judge_slot_set(parent, held["slot"], withdrawn=True,
                         withdrawnBecause="judge worker x ended without success")
    [worker] = _workers(jobs)
    _judge(jobs, root, request, worker)
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status == "failed", parent.status
    assert "merge refused" not in parent.error
    assert "not submitted" in parent.error and held["model"] in parent.error
    assert parent.requested_resources["judgeFanout"]["merged"] is False


# --- what a reading of those last fixes found (2026-12-19) ------------------------------

def test_each_kind_of_hold_keeps_its_own_day_through_the_others(
        tmp_path, monkeypatch, fake_slurm):
    """The general accounting sentence never clears, and once in a while
    the scheduler says something else. Each change of kind used to start
    the day again, so a day of the first was never read."""
    import time as clock
    from steerlab_server.api import executors
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    monkeypatch.setattr(type(jobs), "JUDGE_HOLD_SECONDS", 0.0)
    saying = ["policy"]

    def submit(bundle, **kwargs):
        if saying[0] == "limit":
            raise _job_limit()
        raise executors.SchedulerSubmitError(
            "sbatch: error: Batch job submission failed: Job violates "
            "accounting/QOS policy (job submit limit, user's size and/or "
            "time limits)", returncode=1)
    scheduler.submit = submit
    start = clock.time()
    jobs._reconcile_shard_parents()
    assert _states(jobs, parent_id) == ["waiting", "waiting"]

    monkeypatch.setattr(clock, "time", lambda: start + 20 * 3600.0)
    saying[0] = "limit"
    jobs._reconcile_shard_parents()
    assert _states(jobs, parent_id) == ["waiting", "waiting"]

    monkeypatch.setattr(clock, "time", lambda: start + 25 * 3600.0)
    saying[0] = "policy"
    jobs._reconcile_shard_parents()
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status == "failed", (parent.status, _states(jobs, parent_id))
    assert "accounting/QOS policy" in parent.error


def test_what_was_said_of_a_wait_is_dropped_however_the_judge_comes_to_be_named(
        tmp_path, monkeypatch, fake_slurm):
    """Held, then handed over with the reply lost, then found by name."""
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    monkeypatch.setattr(type(jobs), "JUDGE_HOLD_SECONDS", 0.0)
    real, calls = scheduler.submit, []

    def submit(bundle, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise _job_limit()
        if len(calls) == 3:
            scheduler.silent = "taken"
        return real(bundle, **kwargs)
    scheduler.submit = submit
    jobs._reconcile_shard_parents()
    assert _states(jobs, parent_id) == ["recorded", "waiting"]
    jobs = _passes(tmp_path, scheduler)
    slots = jobs.get(parent_id).requested_resources["judgeFanout"]["workers"]
    assert _states(jobs, parent_id) == ["recorded", "recorded"]
    assert not any(slot.get("held") for slot in slots)


def test_a_withdrawn_judge_is_told_which_judge_failed(
        tmp_path, monkeypatch, fake_slurm):
    """The reason a judge is not submitted names the judge that ended the
    fan-out, not another judge that was withdrawn for the same reason."""
    scheduler = _Scheduler()
    jobs, parent_id, _root, _request = _judging(tmp_path, monkeypatch, scheduler)
    scheduler.stop_at = (2, "before")
    with pytest.raises(_Stopped):
        jobs._reconcile_shard_parents()
    jobs = once._controller(tmp_path, scheduler)
    parent = jobs.get(parent_id)
    first, second = parent.requested_resources["judgeFanout"]["workers"]
    [worker] = _workers(jobs)
    worker.status = "failed"
    jobs.store.update(worker)
    # As if a third judge, earlier in the list, had been withdrawn for it.
    assert jobs._judge_fanout_cannot_finish(parent).startswith(
        f"judge worker {worker.id}")
    rr = dict(parent.requested_resources)
    fanout = dict(rr["judgeFanout"])
    earlier = {**second, "slot": "earlier", "jobId": "none", "lastSubmitAt": None,
               "withdrawn": True,
               "withdrawnBecause": f"judge worker {worker.id} for model "
                                   f"'{first['model']}' ended without success"}
    fanout["workers"] = [earlier, first, second]
    rr["judgeFanout"] = fanout
    parent.requested_resources = rr
    why = jobs._judge_fanout_cannot_finish(parent)
    assert why.startswith(f"judge worker {worker.id}"), why
    fanout["workers"] = [earlier, second]
    assert jobs._judge_fanout_cannot_finish(parent) == earlier["withdrawnBecause"]
