"""A cancel given while a continuation is being submitted is carried out.

A split pipeline's remaining stages are submitted as one more job. While
that job is on its way to the scheduler there is no scheduler job to stop:
a cancel given then is put on the run's record, and is carried out once it
is known what the scheduler did.

It used to be forgotten in two places. The pass that was talking to the
scheduler when the cancel arrived linked the job it had just submitted and
went on: the run stayed running with a cancel on record, and nobody stopped
the job. And the pass that asked the scheduler whether an earlier submission
had landed decided what to do with the answer before it asked: a cancel that
arrived while the scheduler was answering was followed by a fresh
submission.

The cancel on record is now read again after every answer from the
scheduler: before anything is submitted, and after every job is linked. A
linked job whose run has a cancel on record is stopped by whichever
controller finds it so, including one that starts after the first stopped.
A stop the scheduler does not confirm is asked again.

The cancel route says that the cancel is waiting, names the run, and says
where to look; it used to answer with a scheduler job id it did not have.
"""
import pytest

import test_a_continuation_is_submitted_once as once
import test_manual_resubmit as routes
import test_sharding as fanout
from test_a_continuation_is_submitted_once import settled  # noqa: F401 - a fixture
from test_sharding import fake_slurm  # noqa: F401 - a fixture


class _Scheduler(once._Scheduler):
    """A scheduler during whose answers something else can happen.

    ``while_submitting`` runs once the scheduler has taken the next job and
    before it answers; ``while_searching`` runs once a search by name has its
    answer and before it gives it; ``unconfirmed`` is the number of stops it
    does not confirm."""

    def __init__(self):
        super().__init__()
        self.while_submitting = None
        self.while_searching = None
        self.unconfirmed = 0
        self.asked_to_stop: list[str] = []

    def submit(self, bundle, **kwargs):
        answer = super().submit(bundle, **kwargs)
        meanwhile, self.while_submitting = self.while_submitting, None
        if meanwhile is not None:
            meanwhile()
        return answer

    def find_job_by_name(self, name, *, since=None):
        found = super().find_job_by_name(name, since=since)
        meanwhile, self.while_searching = self.while_searching, None
        if meanwhile is not None:
            meanwhile()
        return found

    def cancel(self, slurm_job_id):
        self.asked_to_stop.append(str(slurm_job_id))
        if self.unconfirmed:
            self.unconfirmed -= 1
            return False
        return super().cancel(slurm_job_id)


def _route(tmp_path, monkeypatch):
    """The server's own routes. Made before the study, which names its own
    root; ``serve`` gives it the controller the test drives."""
    client, state = routes._route_client(tmp_path, monkeypatch)
    # The app builds its routes on the first request.
    assert client.post("/api/jobs/no-such-job/cancel").status_code == 404

    def serve(jobs):
        state._jobs = jobs
        return client
    return serve


def _after_the_merge(tmp_path, monkeypatch, scheduler):
    jobs, parent_id, _records = once._split_pipeline(tmp_path, monkeypatch,
                                                     scheduler)
    return jobs, parent_id, 0


def _after_a_judging_step(tmp_path, monkeypatch, scheduler):
    jobs, parent_id, _root, _pipe, workers = once._judged(tmp_path, monkeypatch,
                                                          scheduler)
    return jobs, parent_id, workers


STEPS = {"after the merge": _after_the_merge,
         "after a judging step": _after_a_judging_step}


def _last_continuation(jobs, parent_id):
    """The continuation this step submitted (a judging step has an earlier
    one, which stopped at the judging)."""
    earlier = ((jobs.get(parent_id).requested_resources.get("judgeFanout") or {})
               .get("generationContinuation"))
    return [job for job in once._continuations(jobs) if job.id != earlier]


def _stays_stopped(tmp_path, scheduler, parent_id, *, taken, slurm_id=None):
    """Three controllers over the same store, one after another: the run is
    cancelled, what the scheduler took is stopped, and nothing more is
    submitted."""
    for _ in range(3):
        jobs = once._controller(tmp_path, scheduler)
        jobs._reconcile_shard_parents()
        jobs._retry_incomplete_cleanups()
        jobs._reconcile_shard_parents()
    assert len(scheduler.accepted) == taken, scheduler.accepted
    parent = jobs.get(parent_id)
    assert parent.status == "cancelled", (parent.status, parent.error)
    assert parent.to_dict()["cancellationRequested"] is True
    assert "continuationAttempt" not in (parent.result or {})
    assert "cleanupIncomplete" not in (parent.result or {})
    continuations = _last_continuation(jobs, parent_id)
    if slurm_id is None:
        assert continuations == []
    else:
        [continuation] = continuations
        assert continuation.status == "cancelled"
        assert continuation.executor_job_id == slurm_id
        assert scheduler.stopped == [slurm_id]
    return jobs


# --- the scheduler takes the job, and the cancel arrives before it answers ------------

@pytest.mark.parametrize("step", sorted(STEPS))
def test_a_cancel_given_while_the_scheduler_takes_the_job_stops_that_job(
        tmp_path, monkeypatch, fake_slurm, step):
    serve = _route(tmp_path, monkeypatch)
    scheduler = _Scheduler()
    jobs, parent_id, before = STEPS[step](tmp_path, monkeypatch, scheduler)
    client = serve(jobs)
    answers = []
    scheduler.while_submitting = lambda: answers.append(
        client.post(f"/api/jobs/{parent_id}/cancel"))

    jobs._reconcile_shard_parents()

    # The route: the cancel is waiting, for this run, and here is where to
    # look. No scheduler job is named, because none is known.
    [answer] = answers
    assert answer.status_code == 202, answer.json()
    said = answer.json()
    assert said["pending"] is True and said["jobId"] == parent_id
    assert parent_id in said["message"]
    assert f"/api/jobs/{parent_id}" in said["message"]
    assert "None" not in answer.text

    # The pass that was submitting when it arrived stops what it submitted.
    slurm_id = _Scheduler._id(before)
    assert scheduler.stopped == [slurm_id]
    parent = jobs.get(parent_id)
    assert parent.status == "cancelled", (parent.status, parent.error)
    [continuation] = _last_continuation(jobs, parent_id)
    assert continuation.status == "cancelled"
    assert parent.requested_resources["continuationJob"] == continuation.id
    _stays_stopped(tmp_path, scheduler, parent_id, taken=before + 1,
                   slurm_id=slurm_id)


@pytest.mark.parametrize("step", sorted(STEPS))
def test_a_controller_that_stops_once_the_job_is_linked_leaves_a_job_that_is_stopped(
        tmp_path, monkeypatch, fake_slurm, step):
    """The cancel is on record, the job is linked, and the controller stops
    before it stops the job. The next controller does."""
    scheduler = _Scheduler()
    jobs, parent_id, before = STEPS[step](tmp_path, monkeypatch, scheduler)
    scheduler.while_submitting = lambda: jobs.cancel(parent_id)
    once._stop_after_the_link_is_written(jobs, parent_id)
    with pytest.raises(once._Stopped):
        jobs._reconcile_shard_parents()
    assert scheduler.stopped == [] and len(scheduler.accepted) == before + 1

    stored = once._controller(tmp_path, scheduler).get(parent_id)
    assert stored.status == "running" and stored.cancelled
    assert stored.requested_resources["continuationJob"]
    _stays_stopped(tmp_path, scheduler, parent_id, taken=before + 1,
                   slurm_id=_Scheduler._id(before))


def test_a_stop_the_scheduler_does_not_confirm_is_asked_again(
        tmp_path, monkeypatch, fake_slurm):
    scheduler = _Scheduler()
    jobs, parent_id, _ = _after_the_merge(tmp_path, monkeypatch, scheduler)
    scheduler.while_submitting = lambda: jobs.cancel(parent_id)
    scheduler.unconfirmed = 1

    jobs._reconcile_shard_parents()
    slurm_id = _Scheduler._id(0)
    assert scheduler.asked_to_stop == [slurm_id] and scheduler.stopped == []
    waiting = jobs.get(parent_id)
    [continuation] = once._continuations(jobs)
    # Not cancelled: the job may still be running, and the record says which.
    assert waiting.status == "running" and continuation.status == "submitted"
    assert waiting.result["cleanupIncomplete"]["pendingCancel"] == [continuation.id]
    # Nothing follows a job with a stop outstanding but the stop.
    jobs._reconcile_shard_parents()
    assert scheduler.asked_to_stop == [slurm_id]

    _stays_stopped(tmp_path, scheduler, parent_id, taken=1, slurm_id=slurm_id)
    assert scheduler.asked_to_stop == [slurm_id, slurm_id]


# --- the scheduler is asked about an earlier submission, and the cancel arrives -------

@pytest.mark.parametrize("step", sorted(STEPS))
def test_a_cancel_given_while_the_scheduler_is_asked_is_not_followed_by_a_submission(
        tmp_path, monkeypatch, fake_slurm, step):
    """The submission was never taken, and the time in which it could still
    appear has passed: the next pass would submit it again. The cancel
    arrives while that pass has the scheduler's answer in its hand."""
    serve = _route(tmp_path, monkeypatch)
    scheduler = _Scheduler()
    jobs, parent_id, before = STEPS[step](tmp_path, monkeypatch, scheduler)
    client = serve(jobs)
    scheduler.silent = "lost"
    jobs._reconcile_shard_parents()
    assert len(scheduler.accepted) == before
    assert "continuationAttempt" in jobs.get(parent_id).result

    answers = []
    scheduler.while_searching = lambda: answers.append(
        client.post(f"/api/jobs/{parent_id}/cancel"))
    jobs._reconcile_shard_parents()

    [answer] = answers
    assert answer.status_code == 202 and "None" not in answer.text
    assert len(scheduler.accepted) == before, scheduler.accepted
    assert jobs.get(parent_id).status == "cancelled"
    assert scheduler.asked_to_stop == []
    _stays_stopped(tmp_path, scheduler, parent_id, taken=before)


def test_a_cancel_given_while_the_scheduler_is_asked_stops_a_job_that_is_found(
        tmp_path, monkeypatch, fake_slurm):
    scheduler = _Scheduler()
    jobs, parent_id, _ = _after_the_merge(tmp_path, monkeypatch, scheduler)
    scheduler.silent = "taken"
    scheduler.cannot_say = True
    jobs._reconcile_shard_parents()
    scheduler.cannot_say = False

    scheduler.while_searching = lambda: jobs.cancel(parent_id)
    jobs._reconcile_shard_parents()

    assert scheduler.stopped == [_Scheduler._id(0)]
    _stays_stopped(tmp_path, scheduler, parent_id, taken=1,
                   slurm_id=_Scheduler._id(0))


def test_a_cancel_given_before_the_job_is_handed_over_submits_nothing(
        tmp_path, monkeypatch, fake_slurm):
    """The attempt is on record and the scheduler has not been asked: a
    cancel that arrives in between is seen before the hand-over."""
    scheduler = _Scheduler()
    jobs, parent_id, _ = _after_the_merge(tmp_path, monkeypatch, scheduler)
    real = jobs.store.update

    def update(job):
        real(job)
        if job.id == parent_id and "continuationAttempt" in (job.result or {}):
            jobs.store.update = real
            assert jobs.cancel(parent_id) is False
    jobs.store.update = update

    jobs._reconcile_shard_parents()

    assert scheduler.accepted == []
    assert jobs.get(parent_id).status == "cancelled"
    _stays_stopped(tmp_path, scheduler, parent_id, taken=0)


# --- what the route says --------------------------------------------------------------

def test_the_route_says_a_cancel_is_waiting_while_the_job_may_be_on_its_way(
        tmp_path, monkeypatch, fake_slurm, settled):
    serve = _route(tmp_path, monkeypatch)
    settled(still=True)
    scheduler = _Scheduler()
    jobs, parent_id, _ = _after_the_merge(tmp_path, monkeypatch, scheduler)
    scheduler.silent = "taken"
    scheduler.not_listed_yet = True
    jobs._reconcile_shard_parents()

    answer = serve(jobs).post(f"/api/jobs/{parent_id}/cancel")

    assert answer.status_code == 202, answer.json()
    said = answer.json()
    assert said["ok"] is True and said["pending"] is True
    assert said["jobId"] == parent_id
    for words in ("is waiting", parent_id, f"/api/jobs/{parent_id}",
                  "submits nothing"):
        assert words in said["message"], said["message"]
    assert "None" not in answer.text and "scancel" not in answer.text
    # Asked again, it says the same, and stops nothing it cannot name.
    again = serve(jobs).post(f"/api/jobs/{parent_id}/cancel")
    assert again.status_code == 202 and scheduler.asked_to_stop == []


def test_the_route_names_the_part_whose_stop_is_not_confirmed(
        tmp_path, monkeypatch, fake_slurm):
    """A split run holds no scheduler job of its own. When a part's stop is
    not confirmed, the route names that part's scheduler job."""
    serve = _route(tmp_path, monkeypatch)
    scheduler = _Scheduler()
    jobs = fanout._manager(tmp_path)
    jobs._slurm_executor = scheduler
    parts = [jobs.record_external(
        "study-submit-bundle-shard", status="running", executor="slurm",
        executor_job_id=str(7001 + index)) for index in range(2)]
    parent = jobs.record_external(
        "study-submit-bundle", status="running", executor="slurm",
        requested_resources={"shardChildren": [part.id for part in parts]})
    scheduler.unconfirmed = 1

    answer = serve(jobs).post(f"/api/jobs/{parent.id}/cancel")

    assert answer.status_code == 502
    detail = answer.json()["detail"]
    assert "None" not in detail, detail
    assert "scancel 7001" in detail and "sacct -j 7001" in detail
    assert parts[0].id in detail and parent.id in detail
    assert "7002" not in detail


# --- a cancel given when nothing is in the scheduler, and something is still to go -----
#
# (Found by a reading of these repairs, 2026-12-18.) Between the last part's
# success and the continuation's attempt going on record there is no job to
# stop and no attempt to wait on. The cancel was answered "nothing to stop",
# which was true, and was not kept: the merge then went on to submit the
# pipeline's remaining stages. And a continuation that stopped at the
# judging step, under a cancel that was on record, was followed by its
# judge workers.

import test_judge_fanout as judging  # noqa: E402 - beside the tests that use it


@pytest.mark.parametrize("step", sorted(STEPS))
def test_a_cancel_given_once_every_part_has_finished_submits_nothing_more(
        tmp_path, monkeypatch, fake_slurm, step):
    serve = _route(tmp_path, monkeypatch)
    scheduler = _Scheduler()
    jobs, parent_id, taken = STEPS[step](tmp_path, monkeypatch, scheduler)
    assert len(scheduler.accepted) == taken

    answer = serve(jobs).post(f"/api/jobs/{parent_id}/cancel")
    # Nothing is running, so nothing failed to stop: the cancel is accepted.
    assert answer.status_code == 200, answer.text
    assert answer.json()["ok"] is True
    assert "None" not in answer.text
    assert jobs.get(parent_id).to_dict()["cancellationRequested"] is True
    assert any("remaining stages are not submitted" in line
               for line in jobs.get(parent_id).all_logs())

    jobs = _stays_stopped(tmp_path, scheduler, parent_id, taken=taken)
    assert scheduler.asked_to_stop == []
    if step == "after the merge":
        # The finished parts are still merged: that is not undone.
        merged = jobs.get(parent_id).result["mergedRunDirectory"]
        assert fanout.resume.is_complete(merged)


def test_a_plain_split_run_cancelled_once_its_parts_have_finished_is_still_merged(
        tmp_path, monkeypatch, fake_slurm):
    """A split run with no later stages has nothing to submit: the cancel
    is the no-op it always was, and the run succeeds with its merge."""
    root = str(tmp_path)
    prompts = fanout._study_fixture(root, "plaincancel")
    shard_dirs = fanout._run_shards(root, "plaincancel", prompts, monkeypatch,
                                    count=2)
    scheduler = _Scheduler()
    jobs = once._controller(tmp_path, scheduler)
    parent, _children = fanout._record_fanout(jobs, tmp_path, "plaincancel",
                                              root, shard_dirs)

    assert jobs.cancel(parent.id) is True
    assert jobs.get(parent.id).to_dict()["cancellationRequested"] is False
    jobs._reconcile_shard_parents()
    assert jobs.get(parent.id).status == "succeeded"


def _stopped_at_the_judging_step(tmp_path, monkeypatch, scheduler):
    root, pipe_dir, request = judging._fanout_setup(tmp_path, monkeypatch)
    jobs = once._controller(tmp_path, scheduler)
    parent, generation = judging._fanout_parent(tmp_path, root, jobs, request,
                                                pipe_dir)
    return jobs, parent.id, generation.id


@pytest.mark.parametrize("cancel", ["on record from before", "given now"])
def test_a_continuation_that_stopped_at_the_judging_step_under_a_cancel_gets_no_judges(
        tmp_path, monkeypatch, fake_slurm, cancel):
    """``on record from before``: the cancel was put on record while the
    continuation was on its way, and the controller that linked it stopped
    before it stopped the job, or the stop was never confirmed; the job ran
    to the judging step meanwhile. ``given now``: the cancel arrives after
    the continuation has ended and before the judges are submitted."""
    scheduler = _Scheduler()
    jobs, parent_id, generation = _stopped_at_the_judging_step(
        tmp_path, monkeypatch, scheduler)
    if cancel == "on record from before":
        assert jobs.store.mark_cancel_requested(parent_id)
    else:
        assert jobs.cancel(parent_id) is True

    for _ in range(3):
        jobs = once._controller(tmp_path, scheduler)
        jobs._reconcile_shard_parents()
        jobs._retry_incomplete_cleanups()
    assert scheduler.accepted == [], scheduler.accepted
    parent = jobs.get(parent_id)
    assert parent.status == "cancelled", (parent.status, parent.error)
    assert "judgeFanout" not in parent.requested_resources
    assert any("judging step is not submitted" in line
               for line in parent.all_logs())
    # The stages that ran are kept, and the record still names their job.
    assert parent.requested_resources["continuationJob"] == generation


def test_a_continuation_that_ended_is_not_resubmitted_under_a_cancel(
        tmp_path, monkeypatch, fake_slurm):
    """The controller stopped once the continuation was linked, with a
    cancel on record, and the job ran into its time limit while no
    controller was there. The one that starts does not submit the job
    again to stop it afterwards."""
    scheduler = _Scheduler()
    jobs, parent_id, _taken = _after_the_merge(tmp_path, monkeypatch, scheduler)
    jobs._reconcile_shard_parents()
    [continuation] = once._continuations(jobs)
    assert jobs.store.mark_cancel_requested(parent_id)
    continuation.status = "checkpointed"
    continuation.requested_resources = {**continuation.requested_resources,
                                        "auto_resubmit": True}
    jobs.store.update(continuation)

    jobs = once._controller(tmp_path, scheduler)
    continuation = jobs.get(continuation.id)
    # This controller saw the job reach its time limit.
    jobs._checkpoint_witnessed[continuation.id] = 1.0e12
    notes = []
    monkeypatch.setattr(jobs, "_resubmit_note",
                        lambda job, key, message: notes.append((key, message)))
    assert jobs._maybe_auto_resubmit(continuation) is False
    assert len(scheduler.accepted) == 1, scheduler.accepted
    [(key, message)] = notes
    assert key == "runCancelled" and parent_id in message


def test_a_stop_that_cannot_be_asked_for_does_not_fail_the_run(
        tmp_path, monkeypatch, fake_slurm):
    """The job is linked and running. A cancel that then cannot be carried
    out (the store, or the scheduler's client, raises) is asked for again
    by the next pass: the run is not marked failed over a running job."""
    scheduler = _Scheduler()
    jobs, parent_id, _taken = _after_the_merge(tmp_path, monkeypatch, scheduler)
    real = jobs.cancel

    def cancel(job_id):
        raise RuntimeError("database is locked")
    scheduler.while_submitting = lambda: (
        real(parent_id), setattr(jobs, "cancel", cancel))
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status not in ("failed", "cancelled"), (parent.status,
                                                          parent.error)
    assert scheduler.asked_to_stop == []
    jobs.cancel = real

    [continuation] = once._continuations(jobs)
    _stays_stopped(tmp_path, scheduler, parent_id, taken=1,
                   slurm_id=continuation.executor_job_id)


# --- the route does not call a stop that failed a success ------------------------------

def test_a_cancelled_job_whose_resumed_link_does_not_stop_is_not_answered_ok(
        tmp_path, monkeypatch, fake_slurm):
    """A cancelled job that a person resumed has a running link. Asked to
    cancel again, with a scheduler that does not confirm the stop, the
    route says the stop is unconfirmed, as it always did: the record's own
    "cancelled" is from the first cancel."""
    serve = _route(tmp_path, monkeypatch)
    scheduler = _Scheduler()
    jobs = once._controller(tmp_path, scheduler)
    link = jobs.record_external("study-submit-bundle", status="running",
                                executor="slurm", executor_job_id="802")
    first = jobs.record_external("study-submit-bundle", status="cancelled",
                                 executor="slurm", executor_job_id="801",
                                 result={"resubmittedAs": link.id})
    scheduler.unconfirmed = 1

    answer = serve(jobs).post(f"/api/jobs/{first.id}/cancel")
    assert answer.status_code == 502, answer.text
    assert "None" not in answer.text
    assert jobs.get(link.id).status != "cancelled"
