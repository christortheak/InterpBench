"""An acceptance that arrives late does not move a job back.

A split run whose parts ran under different environments waits for the
researcher's acceptance. Giving it read the job's record, and wrote the whole
record back a moment later. Two acceptances of the same thing could both
read the waiting record; the first went through, the monitor merged the run
and the job succeeded; the second then wrote back what it had read. A plain
run went from succeeded to merging again. A pipeline lost the link to the
continuation it had submitted, and submitted another.

What was reviewed is protected by the review's name, which an acceptance may
carry. What the job has become since is protected here: the record is moved
to ``merging`` only if, in the store, it still waits on that same review,
and the change is made to the record as the store holds it. An acceptance
that finds the job moved on is refused, and changes nothing.

It takes no lock of the monitor's: an acceptance given while a pass is
running goes through at once, and the pass's own recorded acceptance is
then the one that is refused.
"""
import threading

import pytest

from steerlab_server.api.jobs import MergeAcceptRefused
from steerlab_server.experiment import sharding

import test_a_continuation_is_submitted_once as once
import test_a_merged_runs_methods_say_what_its_shards_ran_under as merged
import test_manual_resubmit as routes
import test_sharding as fanout
import test_shards_under_different_environments_are_held_until_accepted as held
from test_sharding import fake_slurm  # noqa: F401 - a fixture


WAIT = 30.0


class _Pause:
    """Stops a chosen acceptance after it has read the waiting record and
    before it writes anything: the moment two acceptances used to overlap
    in. (An acceptance names what it accepts, ``sharding.needs_named``,
    between the two.)"""

    def __init__(self, monkeypatch, *, who):
        self.read = threading.Event()
        self.go = threading.Event()
        self._paused = False
        real = sharding.needs_named

        def needs_named(found):
            if not self._paused and who():
                self._paused = True
                self.read.set()
                assert self.go.wait(WAIT), "the paused acceptance was never let go"
            return real(found)
        monkeypatch.setattr(sharding, "needs_named", needs_named)


def _in_thread(work):
    """Run ``work`` in a thread; ``outcome`` holds what it returned or raised."""
    outcome = {}

    def run():
        try:
            outcome["returned"] = work()
        except BaseException as exc:  # noqa: BLE001 - reported to the test
            outcome["raised"] = exc
    thread = threading.Thread(target=run, name="late-acceptance")
    thread.start()
    return thread, outcome


def _late():
    return threading.current_thread().name == "late-acceptance"


def _reopened(tmp_path, scheduler=None, name="jobs.sqlite"):
    from steerlab_server.api.jobs import DurableJobStore, JobManager
    return JobManager(DurableJobStore(str(tmp_path / name)),
                      capability_provider=lambda: {}, slurm_executor=scheduler)


def _merged_runs(root, name, parent_id):
    return sharding.find_merged_runs_for_job(name, root, parent_id)


# --- a plain split run ----------------------------------------------------------------

def test_a_late_acceptance_of_the_same_review_does_not_move_a_merged_run_back(
        tmp_path, monkeypatch):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    review = parent.result["mergeHeld"]["review"]
    pause = _Pause(monkeypatch, who=_late)
    thread, late = _in_thread(
        lambda: jobs.accept_mixed_merge(parent.id, review=review))
    assert pause.read.wait(WAIT)

    # Another acceptance of the same review goes through, and the run merges.
    assert jobs.accept_mixed_merge(parent.id, review=review)["status"] == "merging"
    assert jobs.run_merge_pass() == 1
    done = jobs.get(parent.id)
    assert done.status == "succeeded"
    run = done.result["runDirectory"]

    pause.go.set()
    thread.join(WAIT)
    assert isinstance(late.get("raised"), MergeAcceptRefused), late
    assert "already merged" in str(late["raised"])
    after = jobs.get(parent.id)
    assert (after.status, after.result["runDirectory"]) == ("succeeded", run)
    assert after.finished_at is not None and after.error is None
    assert "mergeHeld" not in after.result
    assert jobs.run_merge_pass() == 0

    # The store says the same to a controller that opens it afresh.
    again = _reopened(tmp_path)
    kept = again.get(parent.id)
    assert (kept.status, kept.result["runDirectory"]) == ("succeeded", run)
    assert kept.finished_at is not None
    assert again.run_merge_pass() == 0
    root = kept.requested_resources["shardMerge"]["targetRoot"]
    name = kept.requested_resources["shardMerge"]["experiment"]
    assert _merged_runs(root, name, parent.id) == [(run, True)]


def test_a_late_acceptance_does_not_undo_an_acceptance_still_being_merged(
        tmp_path, monkeypatch):
    """The first acceptance is on record and the monitor has not merged yet:
    the late one is refused, and the record keeps the first one's time."""
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    pause = _Pause(monkeypatch, who=_late)
    thread, late = _in_thread(lambda: jobs.accept_mixed_merge(parent.id))
    assert pause.read.wait(WAIT)
    jobs.accept_mixed_merge(parent.id, at=5.0)
    first = dict(jobs.get(parent.id).result["mergeAccepted"])
    pause.go.set()
    thread.join(WAIT)
    assert isinstance(late.get("raised"), MergeAcceptRefused), late
    assert "has already been accepted" in str(late["raised"])
    assert jobs.get(parent.id).result["mergeAccepted"] == first
    assert _reopened(tmp_path).get(parent.id).result["mergeAccepted"] == first
    assert jobs.run_merge_pass() == 1
    assert jobs.get(parent.id).status == "succeeded"


def test_an_acceptance_is_made_to_the_record_the_store_holds(tmp_path, monkeypatch):
    """Whatever the record gained since it was read is kept."""
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    pause = _Pause(monkeypatch, who=_late)
    thread, late = _in_thread(lambda: jobs.accept_mixed_merge(parent.id))
    assert pause.read.wait(WAIT)
    waiting = jobs.get(parent.id)
    waiting.result = {**waiting.result, "noted": "since"}
    waiting.requested_resources = {**waiting.requested_resources, "also": "this"}
    jobs.store.update(waiting)
    pause.go.set()
    thread.join(WAIT)
    assert late.get("returned", {}).get("status") == "merging", late
    for record in (jobs.get(parent.id), _reopened(tmp_path).get(parent.id)):
        assert record.status == "merging"
        assert record.result["noted"] == "since"
        assert record.requested_resources["also"] == "this"
        assert record.requested_resources["shardMerge"]["acceptMixedEnvironment"] is True
        assert "mergeHeld" not in record.result


def test_a_merge_held_again_on_other_values_is_not_accepted_by_the_late_one(
        tmp_path, monkeypatch):
    """The existing check, kept: an acceptance that carries the review it was
    given for does not accept a later hold on something else."""
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    review = parent.result["mergeHeld"]["review"]
    pause = _Pause(monkeypatch, who=_late)
    thread, late = _in_thread(
        lambda: jobs.accept_mixed_merge(parent.id, review=review))
    assert pause.read.wait(WAIT)
    jobs.accept_mixed_merge(parent.id, review=review)
    merged._edit_substrate(held._shards_of(jobs, parent)[1], gpu="card C")
    assert jobs.run_merge_pass() == 1
    again = jobs.get(parent.id).result["mergeHeld"]
    assert again["review"] != review
    pause.go.set()
    thread.join(WAIT)
    assert isinstance(late.get("raised"), MergeAcceptRefused), late
    assert "is not what was reviewed" in str(late["raised"])
    after = jobs.get(parent.id)
    assert after.status == "failed" and after.result["mergeHeld"] == again
    assert "mergeAccepted" not in after.result


# --- a split pipeline -----------------------------------------------------------------

NAME = "latepipe"


def _held_pipeline(tmp_path, monkeypatch, jobs):
    """A run → analyze pipeline whose two parts ran on different cards, its
    merge held on ``jobs``."""
    root = str(tmp_path)
    prompts = fanout._study_fixture(root, NAME)
    raw = fanout.es.load_raw(NAME, root)
    raw["pipeline"] = {"stages": ["run", "analyze"]}
    fanout.es.save_raw(raw, root)
    shards = fanout._run_shards(root, NAME, prompts, monkeypatch, count=2)
    merged._edit_substrate(shards[0], gpu="card A")
    merged._edit_substrate(shards[1], gpu="card B")
    monkeypatch.setenv("STEERLAB_ROOT", root)
    records = tmp_path / "records"
    records.mkdir(exist_ok=True)
    children = [jobs.record_external(
        "study-submit-bundle-shard", status="succeeded", executor="slurm",
        executor_job_id=str(index),
        result={"runDirectory": directory, "shard": {"index": index, "count": 2}})
        for index, directory in enumerate(shards)]
    parent = jobs.record_external(
        "study-submit-bundle", status="running", executor="slurm",
        requested_resources={
            "shardChildren": [child.id for child in children],
            "recordsDirectory": str(records), "walltime": "00:30:00",
            "shardMerge": {"experiment": NAME, "verb": "pipeline",
                           "targetRoot": root, "packageEvidence": False,
                           "bundlePath": str(tmp_path / "bundle.tar.gz"),
                           "dtype": "auto",
                           "submissionDirectory": str(tmp_path / "sub")}})
    assert jobs.run_merge_pass() == 1
    waiting = jobs.get(parent.id)
    assert waiting.result["mergeHeld"]["needsAcceptance"] == ["card"]
    return waiting


def _one_continuation(tmp_path, scheduler, parent_id, store="jobs.sqlite"):
    """One submission and one linked continuation, in this store as a
    controller that opens it afresh reads it, after two more passes."""
    jobs = _reopened(tmp_path, scheduler, store)
    jobs.run_merge_pass()
    jobs.run_merge_pass()
    assert len(scheduler.accepted) == 1, scheduler.accepted
    parent = jobs.get(parent_id)
    assert parent.status == "running", (parent.status, parent.error)
    [continuation] = once._continuations(jobs)
    assert parent.requested_resources["continuationJob"] == continuation.id
    assert continuation.requested_resources["parentJob"] == parent_id
    [(run, complete)] = _merged_runs(str(tmp_path), NAME, parent_id)
    assert complete and parent.result["mergedRunDirectory"] == run
    assert once._directories(str(tmp_path), NAME, "pipeline") == [
        parent.result["pipelineDirectory"].rsplit("/", 1)[-1]]
    assert "mergeHeld" not in parent.result
    return jobs, continuation


def test_a_late_acceptance_does_not_lose_a_pipelines_continuation(
        tmp_path, monkeypatch, fake_slurm):
    scheduler = once._Scheduler()
    jobs = _reopened(tmp_path, scheduler)
    parent = _held_pipeline(tmp_path, monkeypatch, jobs)
    review = parent.result["mergeHeld"]["review"]
    pause = _Pause(monkeypatch, who=_late)
    thread, late = _in_thread(
        lambda: jobs.accept_mixed_merge(parent.id, review=review))
    assert pause.read.wait(WAIT)

    jobs.accept_mixed_merge(parent.id, review=review)
    assert jobs.run_merge_pass() == 1
    running = jobs.get(parent.id)
    assert running.status == "running"
    linked = running.requested_resources["continuationJob"]

    pause.go.set()
    thread.join(WAIT)
    assert isinstance(late.get("raised"), MergeAcceptRefused), late
    after = jobs.get(parent.id)
    assert after.status == "running"
    assert after.requested_resources["continuationJob"] == linked
    jobs.run_merge_pass()
    _again, continuation = _one_continuation(tmp_path, scheduler, parent.id)
    assert continuation.id == linked


# --- over the route -------------------------------------------------------------------

def _route(tmp_path, monkeypatch, scheduler=None):
    client, state = routes._route_client(tmp_path, monkeypatch)
    if scheduler is not None:
        state.jobs._slurm_executor = scheduler
    return client, state


def _post(client, job_id, review):
    return client.post(f"/api/jobs/{job_id}/merge",
                       json={"acceptMixedEnvironment": True, "review": review})


def _warm(client, job_id):
    # The app builds its routes on the first request.
    assert client.post(f"/api/jobs/{job_id}/merge", json={}).status_code == 400


def test_two_acceptances_over_the_route_at_once_are_one_acceptance(
        tmp_path, monkeypatch, fake_slurm):
    from fastapi.testclient import TestClient
    scheduler = once._Scheduler()
    client, state = _route(tmp_path, monkeypatch, scheduler)
    jobs = state.jobs
    parent = _held_pipeline(tmp_path, monkeypatch, jobs)
    review = parent.result["mergeHeld"]["review"]
    _warm(client, parent.id)

    # Both read the waiting record before either writes.
    both_read = threading.Barrier(2)
    real = sharding.needs_named
    waited = []

    def needs_named(found):
        if len(waited) < 2:
            waited.append(threading.current_thread())
            both_read.wait(WAIT)
        return real(found)
    monkeypatch.setattr(sharding, "needs_named", needs_named)
    started = [_in_thread(lambda: _post(TestClient(client.app), parent.id, review))
               for _ in range(2)]
    for thread, _outcome in started:
        thread.join(WAIT)
    answers = [outcome["returned"] for _thread, outcome in started]
    assert sorted(answer.status_code for answer in answers) == [200, 409], [
        answer.json() for answer in answers]
    [refused] = [answer.json() for answer in answers if answer.status_code == 409]
    assert refused["code"] == "mergeAcceptRefused"
    assert "has already been accepted" in refused["detail"]
    monkeypatch.setattr(sharding, "needs_named", real)

    assert jobs.run_merge_pass() == 1
    _one_continuation(tmp_path, scheduler, parent.id, store="route-jobs.sqlite")


def test_a_late_acceptance_over_the_route_is_refused_and_the_links_are_kept(
        tmp_path, monkeypatch, fake_slurm):
    from fastapi.testclient import TestClient
    scheduler = once._Scheduler()
    client, state = _route(tmp_path, monkeypatch, scheduler)
    jobs = state.jobs
    parent = _held_pipeline(tmp_path, monkeypatch, jobs)
    review = parent.result["mergeHeld"]["review"]
    _warm(client, parent.id)
    # The late request's handler runs on the app's own worker thread, and is
    # the only acceptance in flight when it reads.
    pause = _Pause(monkeypatch, who=lambda: True)
    thread, late = _in_thread(lambda: _post(TestClient(client.app), parent.id, review))
    assert pause.read.wait(WAIT)

    assert _post(client, parent.id, review).status_code == 200
    assert jobs.run_merge_pass() == 1
    linked = jobs.get(parent.id).requested_resources["continuationJob"]

    pause.go.set()
    thread.join(WAIT)
    answer = late["returned"]
    assert answer.status_code == 409, answer.json()
    assert answer.json()["code"] == "mergeAcceptRefused"
    after = jobs.get(parent.id)
    assert after.status == "running"
    assert after.requested_resources["continuationJob"] == linked
    jobs.run_merge_pass()
    _again, continuation = _one_continuation(tmp_path, scheduler, parent.id,
                                             store="route-jobs.sqlite")
    assert continuation.id == linked


def test_an_acceptance_over_the_route_that_overlaps_a_recorded_one_is_refused(
        tmp_path, monkeypatch, fake_slurm):
    """One acceptance was recorded for the controller to apply
    (``steerlab-server jobs merge``); the other came over the route and read
    the waiting record before the monitor's pass applied the first."""
    from fastapi.testclient import TestClient
    scheduler = once._Scheduler()
    client, state = _route(tmp_path, monkeypatch, scheduler)
    jobs = state.jobs
    parent = _held_pipeline(tmp_path, monkeypatch, jobs)
    review = parent.result["mergeHeld"]["review"]
    _warm(client, parent.id)
    assert jobs.store.request_merge_acceptance(parent.id, review=review)
    on_the_monitor = threading.current_thread()
    pause = _Pause(monkeypatch,
                   who=lambda: threading.current_thread() is not on_the_monitor)
    thread, late = _in_thread(lambda: _post(TestClient(client.app), parent.id, review))
    assert pause.read.wait(WAIT)

    # The monitor's pass applies the recorded acceptance, merges, and
    # submits the continuation.
    assert jobs.run_merge_pass() == 2
    running = jobs.get(parent.id)
    assert running.status == "running"
    linked = running.requested_resources["continuationJob"]
    assert jobs.store.merge_acceptance_requests() == []

    pause.go.set()
    thread.join(WAIT)
    assert late["returned"].status_code == 409, late["returned"].json()
    after = jobs.get(parent.id)
    assert after.status == "running"
    assert after.requested_resources["continuationJob"] == linked
    jobs.run_merge_pass()
    _again, continuation = _one_continuation(tmp_path, scheduler, parent.id,
                                             store="route-jobs.sqlite")
    assert continuation.id == linked


def test_an_acceptance_over_the_route_does_not_wait_for_the_monitors_pass(
        tmp_path, monkeypatch, fake_slurm):
    """The other order: the monitor's pass has read the waiting record for
    its recorded acceptance, and holds its own lock, when one comes over the
    route. The route's goes through at once; the recorded one is then
    refused, in the job's log; and the pass merges once."""
    scheduler = once._Scheduler()
    client, state = _route(tmp_path, monkeypatch, scheduler)
    jobs = state.jobs
    parent = _held_pipeline(tmp_path, monkeypatch, jobs)
    review = parent.result["mergeHeld"]["review"]
    _warm(client, parent.id)
    assert jobs.store.request_merge_acceptance(parent.id, review=review)
    pause = _Pause(monkeypatch, who=_late)
    # The monitor's pass, on its own thread.
    thread, passed = _in_thread(jobs.run_merge_pass)
    assert pause.read.wait(WAIT)
    assert jobs._merge_lock.locked()

    answered = _in_thread(lambda: _post(client, parent.id, review))
    answered[0].join(WAIT)
    assert not answered[0].is_alive(), "the route waited for the monitor's pass"
    assert answered[1]["returned"].status_code == 200, answered[1]

    pause.go.set()
    thread.join(WAIT)
    assert passed.get("returned") == 1, passed
    running = jobs.get(parent.id)
    assert running.status == "running"
    assert any("a recorded acceptance was not applied" in line
               and "has already been accepted" in line
               for line in running.all_logs())
    assert jobs.store.merge_acceptance_requests() == []
    _one_continuation(tmp_path, scheduler, parent.id, store="route-jobs.sqlite")
