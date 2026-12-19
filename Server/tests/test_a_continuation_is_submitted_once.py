"""A split pipeline's continuation is submitted once, whenever the controller stops.

After a split run's parts are merged, the controller submits one job for the
pipeline's remaining stages. It used to create the pipeline directory, hand
the job to the scheduler, store the job's record, and only then write the
link on the split run's own record. A controller that stopped anywhere in
between came back knowing nothing of what it had done: it made a second
pipeline directory and submitted a second job, and two jobs then worked on
one study's evidence.

The controller now records what it is about to do before it does it: the
pipeline directory before it is filled, and the attempt (the job's id and
the name it is submitted under) before the scheduler is asked. A controller
that comes back finishes that attempt. It adopts the job's record when one
is stored, asks the scheduler for the submission by name when none is, and
submits again only when the scheduler says it has no such job. While the
scheduler cannot say, nothing is submitted.

"No such job" is believed only some minutes after the job was handed over:
a scheduler too slow to answer a submission is too slow to list it, and a
job it takes late appears late. A cancel asked for while this is unsettled
is carried out when it settles: a job that is found is stopped, and none is
submitted.

The same holds for the continuation that follows a judging step.
"""
import json
import os

import pytest

from steerlab_server.api import executors
from steerlab_server.experiment import resume, sharding

import test_judge_fanout as judging
import test_sharding as fanout
from test_sharding import fake_slurm  # noqa: F401 - a fixture


class _Stopped(BaseException):
    """The controller's process ends here. No handler of the controller's
    runs: a stopped process writes nothing more."""


class _Scheduler:
    """A scheduler that takes submissions and can be asked for one by name.

    ``stop`` ends the controller around the next submission (``"before"`` the
    scheduler has it, or ``"after"``); ``silent`` makes the next submission
    one whose answer never arrives, taken (``"taken"``) or not (``"lost"``);
    ``cannot_say`` makes every search by name fail; ``not_listed_yet``
    makes every search answer that there is no such job, whatever was
    taken."""

    def __init__(self):
        self._real = executors.SlurmExecutor()
        self.accepted: list[tuple[str | None, str]] = []
        self.stop = None
        self.silent = None
        self.cannot_say = False
        self.not_listed_yet = False
        self.searches: list[str] = []
        self.stopped: list[str] = []

    def cancel(self, slurm_job_id):
        self.stopped.append(str(slurm_job_id))
        return True

    def create_bundle(self, *args, **kwargs):
        return self._real.create_bundle(*args, **kwargs)

    def submit(self, bundle, *, job_name=None, dependency=None, walltime=None):
        stop, silent = self.stop, self.silent
        self.stop = self.silent = None
        if stop == "before":
            raise _Stopped()
        if silent != "lost":
            self.accepted.append((job_name, bundle.script_path))
        if stop == "after":
            raise _Stopped()
        if silent:
            raise executors.SchedulerSubmitError(
                "sbatch did not answer",
                returncode=executors.SCHEDULER_TIMEOUT_EXIT)
        return self._id(len(self.accepted) - 1)

    @staticmethod
    def _id(index):
        return str(9001 + index)

    def find_job_by_name(self, name, *, since=None):
        self.searches.append(name)
        if self.cannot_say:
            raise RuntimeError("sacct did not answer")
        assert since is not None, "a search by name needs a time to search from"
        if self.not_listed_yet:
            return None
        for index, (accepted_name, _script) in enumerate(self.accepted):
            if accepted_name is not None and accepted_name == name:
                return self._id(index)
        return None


@pytest.fixture(autouse=True)
def settled(monkeypatch):
    """The time in which a job handed to the scheduler may still appear has
    passed, except in the tests that are about that time: ``wait`` puts it
    back."""
    from steerlab_server.api.jobs import JobManager
    minutes = JobManager.CONTINUATION_SETTLE_SECONDS
    assert minutes >= 600
    monkeypatch.setattr(JobManager, "CONTINUATION_SETTLE_SECONDS", 0.0)

    def wait(still=True):
        monkeypatch.setattr(JobManager, "CONTINUATION_SETTLE_SECONDS",
                            minutes if still else 0.0)
    return wait


def _controller(tmp_path, scheduler):
    """A controller over the same store and the same scheduler: what a
    restarted one is."""
    from steerlab_server.api.jobs import DurableJobStore, JobManager
    return JobManager(DurableJobStore(str(tmp_path / "jobs.sqlite")),
                      capability_provider=lambda: {}, slurm_executor=scheduler)


def _continuations(jobs):
    return [job for job in jobs.list()
            if job.kind == "study-submit-bundle-continuation"]


def _directories(root, name, kind):
    runs = os.path.join(root, "runs")
    return sorted(entry for entry in os.listdir(runs)
                  if not entry.startswith(".")
                  and (entry.endswith(f"-exp-{name}-{kind}")
                       or f"-exp-{name}-{kind}-" in entry))


# --- the continuation after the merge -------------------------------------------------

NAME = "onceonly"


def _split_pipeline(tmp_path, monkeypatch, scheduler):
    """Two finished parts of a run → analyze pipeline, and their split run's
    job, ready for the merge."""
    first, parent, records = fanout._pipeline_parent_fixture(
        tmp_path, monkeypatch, NAME, ["run", "analyze"], package_evidence=False)
    del first
    jobs = _controller(tmp_path, scheduler)
    return jobs, parent.id, records


def _stop_after_the_record_is_stored(jobs):
    """The controller stops once the continuation's record is stored, before
    its split run's record links it."""
    real = jobs.record_external

    def record(kind, **kwargs):
        job = real(kind, **kwargs)
        if kind == "study-submit-bundle-continuation":
            raise _Stopped()
        return job
    jobs.record_external = record


def _stop_after_the_link_is_written(jobs, parent_id):
    """The controller stops once its split run's record links the
    continuation."""
    real = jobs.store.update

    def update(job):
        real(job)
        if job.id == parent_id and (job.requested_resources or {}).get(
                "continuationJob"):
            raise _Stopped()
    jobs.store.update = update


def _one_chain(tmp_path, scheduler, parent_id, records):
    """Reopen the store and reconcile twice: one accepted submission, one
    continuation record, one pipeline directory, one merged run, all linked
    from the split run's record. Returns the reopened controller and the
    continuation."""
    root = str(tmp_path)
    for _ in range(2):
        jobs = _controller(tmp_path, scheduler)
        jobs._reconcile_shard_parents()
        jobs._reconcile_shard_parents()
    assert len(scheduler.accepted) == 1, scheduler.accepted
    parent = jobs.get(parent_id)
    assert parent.status == "running", (parent.status, parent.error)
    [continuation] = _continuations(jobs)
    assert parent.requested_resources["continuationJob"] == continuation.id
    assert continuation.requested_resources["parentJob"] == parent_id
    assert continuation.status == "submitted"
    assert continuation.executor_job_id == _Scheduler._id(0)
    [pipeline] = _directories(root, NAME, "pipeline")
    [(merged, complete)] = sharding.find_merged_runs_for_job(NAME, root, parent_id)
    pipeline_dir = os.path.join(root, "runs", pipeline)
    assert parent.result["pipelineDirectory"] == pipeline_dir
    assert complete and parent.result["mergedRunDirectory"] == merged
    # The job that was submitted is the one the record is about: it resumes
    # the one pipeline directory, and its script writes the one record.
    pointer = resume.read_pointer(resume.pointer_path_for_record(
        os.path.join(records, f"{continuation.id}.json")))
    assert pointer is not None and pointer["runDirectory"] == pipeline_dir
    script = open(scheduler.accepted[0][1], encoding="utf-8").read()
    assert f"{continuation.id}.json" in script
    with open(os.path.join(pipeline_dir, "pipeline.json"), encoding="utf-8") as handle:
        ledger = json.load(handle)
    assert ledger["stageResults"]["run"]["status"] == "completed"
    return jobs, continuation


def _finishes(jobs, parent_id, continuation):
    pipeline_dir = jobs.get(parent_id).result["pipelineDirectory"]
    continuation.status = "succeeded"
    continuation.result = {"runDirectory": pipeline_dir}
    jobs.store.update(continuation)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)
    assert parent.status == "succeeded"
    assert parent.result["runDirectory"] == pipeline_dir
    assert parent.result["continuationJob"] == continuation.id


@pytest.mark.parametrize("stops", [
    "before the scheduler has it", "after the scheduler has it",
    "after the record is stored", "after the link is written"])
def test_a_controller_that_stops_around_the_submission_submits_once(
        tmp_path, monkeypatch, fake_slurm, stops):
    scheduler = _Scheduler()
    jobs, parent_id, records = _split_pipeline(tmp_path, monkeypatch, scheduler)
    if stops == "before the scheduler has it":
        scheduler.stop = "before"
    elif stops == "after the scheduler has it":
        scheduler.stop = "after"
    elif stops == "after the record is stored":
        _stop_after_the_record_is_stored(jobs)
    else:
        _stop_after_the_link_is_written(jobs, parent_id)
    with pytest.raises(_Stopped):
        jobs._reconcile_shard_parents()

    jobs, continuation = _one_chain(tmp_path, scheduler, parent_id, records)
    _finishes(jobs, parent_id, continuation)


def test_a_controller_that_stops_before_the_pipeline_directory_is_filled_fills_that_one(
        tmp_path, monkeypatch, fake_slurm):
    from steerlab_server.experiment import pipeline_ledger
    scheduler = _Scheduler()
    jobs, parent_id, records = _split_pipeline(tmp_path, monkeypatch, scheduler)

    def stopped(*args, **kwargs):
        raise _Stopped()
    with monkeypatch.context() as patched:
        patched.setattr(pipeline_ledger, "write_pipeline_ledger", stopped)
        with pytest.raises(_Stopped):
            jobs._reconcile_shard_parents()
    assert scheduler.accepted == []

    jobs, continuation = _one_chain(tmp_path, scheduler, parent_id, records)
    _finishes(jobs, parent_id, continuation)


@pytest.mark.parametrize("landed", [True, False])
def test_a_submission_the_scheduler_did_not_answer_is_looked_for_before_another(
        tmp_path, monkeypatch, fake_slurm, landed):
    scheduler = _Scheduler()
    jobs, parent_id, records = _split_pipeline(tmp_path, monkeypatch, scheduler)
    scheduler.silent = "taken" if landed else "lost"
    scheduler.cannot_say = True
    jobs._reconcile_shard_parents()
    waiting = jobs.get(parent_id)
    # Not failed, and nothing is linked: whether the job exists is not known.
    assert waiting.status == "merging", (waiting.status, waiting.error)
    assert "continuationJob" not in waiting.requested_resources
    assert _continuations(jobs) == []
    attempt = waiting.result["continuationAttempt"]
    assert attempt["submissionName"] and attempt["childId"]
    assert any("did not answer" in line for line in waiting.all_logs())

    # While the scheduler cannot say, nothing is submitted, by this
    # controller or by the next, and the wait is said once.
    taken = len(scheduler.accepted)
    for _ in range(3):
        jobs._reconcile_shard_parents()
    jobs = _controller(tmp_path, scheduler)
    jobs._reconcile_shard_parents()
    assert len(scheduler.accepted) == taken == (1 if landed else 0)
    assert jobs.get(parent_id).status == "merging"
    assert _continuations(jobs) == []
    assert attempt["submissionName"] in scheduler.searches

    # The scheduler answers: the job that landed is adopted, and one that
    # did not is submitted, once.
    scheduler.cannot_say = False
    jobs, continuation = _one_chain(tmp_path, scheduler, parent_id, records)
    assert continuation.id == attempt["childId"]
    logs = "\n".join(jobs.get(parent_id).all_logs())
    assert ("found already submitted" in logs) is landed
    _finishes(jobs, parent_id, continuation)


def test_a_submission_the_scheduler_refuses_fails_the_run_as_it_did(
        tmp_path, monkeypatch, fake_slurm):
    """A refusal is an answer: nothing landed, and nothing is looked for."""
    scheduler = _Scheduler()
    jobs, parent_id, _records = _split_pipeline(tmp_path, monkeypatch, scheduler)

    def refuse(bundle, **_):
        raise executors.SchedulerSubmitError(
            "sbatch: error: Batch job submission failed: Invalid account",
            returncode=1)
    scheduler.submit = refuse
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status == "failed"
    assert "Invalid account" in parent.error
    assert "continuationAttempt" not in (parent.result or {})
    assert scheduler.searches == []
    # A failed run stays failed.
    again = _controller(tmp_path, scheduler)
    assert again._reconcile_shard_parents() == 0
    assert again.get(parent_id).status == "failed"


# --- a job the scheduler takes late ---------------------------------------------------


@pytest.mark.parametrize("how", ["the scheduler did not answer",
                                 "the controller stopped under it"])
def test_a_job_the_scheduler_does_not_list_yet_is_not_submitted_beside(
        tmp_path, monkeypatch, fake_slurm, settled, how):
    """The scheduler took the job and does not list it yet. Its accounting
    answers "no such job", and that used to be enough to submit another."""
    settled(still=True)
    scheduler = _Scheduler()
    jobs, parent_id, records = _split_pipeline(tmp_path, monkeypatch, scheduler)
    scheduler.not_listed_yet = True
    if how == "the scheduler did not answer":
        scheduler.silent = "taken"
        jobs._reconcile_shard_parents()
    else:
        scheduler.stop = "after"
        with pytest.raises(_Stopped):
            jobs._reconcile_shard_parents()
    assert len(scheduler.accepted) == 1

    for _ in range(2):
        jobs = _controller(tmp_path, scheduler)
        jobs._reconcile_shard_parents()
        jobs._reconcile_shard_parents()
    assert len(scheduler.accepted) == 1
    waiting = jobs.get(parent_id)
    assert waiting.status == "merging"
    assert _continuations(jobs) == []
    said = [line for line in waiting.all_logs() if "too recently" in line]
    assert said and "submits only if" in said[-1]

    # It appears, and is the one.
    scheduler.not_listed_yet = False
    jobs, continuation = _one_chain(tmp_path, scheduler, parent_id, records)
    assert "found already submitted" in "\n".join(jobs.get(parent_id).all_logs())
    _finishes(jobs, parent_id, continuation)


def test_a_job_the_scheduler_never_took_is_submitted_once_the_time_has_passed(
        tmp_path, monkeypatch, fake_slurm, settled):
    settled(still=True)
    scheduler = _Scheduler()
    jobs, parent_id, records = _split_pipeline(tmp_path, monkeypatch, scheduler)
    scheduler.silent = "lost"
    jobs._reconcile_shard_parents()
    for _ in range(3):
        jobs._reconcile_shard_parents()
    assert scheduler.accepted == []
    assert jobs.get(parent_id).status == "merging"

    settled(still=False)
    # The second hand-over is unanswered too, and taken: the wait is counted
    # again from it, and nothing is submitted a third time.
    scheduler.silent = "taken"
    scheduler.not_listed_yet = True
    jobs._reconcile_shard_parents()
    assert len(scheduler.accepted) == 1
    settled(still=True)
    for _ in range(3):
        jobs._reconcile_shard_parents()
    assert len(scheduler.accepted) == 1

    scheduler.not_listed_yet = False
    jobs, continuation = _one_chain(tmp_path, scheduler, parent_id, records)
    _finishes(jobs, parent_id, continuation)


# --- a cancel while it is not known whether the job was taken -------------------------


def _unsettled(tmp_path, monkeypatch, settled, *, taken):
    settled(still=True)
    scheduler = _Scheduler()
    jobs, parent_id, _records = _split_pipeline(tmp_path, monkeypatch, scheduler)
    scheduler.silent = "taken" if taken else "lost"
    scheduler.not_listed_yet = True
    jobs._reconcile_shard_parents()
    assert jobs.get(parent_id).status == "merging"
    return scheduler, jobs, parent_id


def test_a_cancel_while_the_job_may_be_running_does_not_say_nothing_is(
        tmp_path, monkeypatch, fake_slurm, settled):
    """The cancel used to answer that nothing was running, with the job
    perhaps in the scheduler. It is not achieved yet, and says why."""
    scheduler, jobs, parent_id = _unsettled(tmp_path, monkeypatch, settled,
                                            taken=True)

    assert jobs.cancel(parent_id) is False
    parent = jobs.get(parent_id)
    assert parent.status == "merging"
    logs = "\n".join(parent.all_logs())
    assert "nothing is running" not in logs
    assert "asks the scheduler for that job first" in logs
    assert scheduler.stopped == []

    # The job appears, to a controller that has started again: it is linked
    # and stopped with the run, and nothing else is submitted.
    scheduler.not_listed_yet = False
    jobs = _controller(tmp_path, scheduler)
    jobs._reconcile_shard_parents()
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    [continuation] = _continuations(jobs)
    assert scheduler.stopped == [continuation.executor_job_id] == [_Scheduler._id(0)]
    assert parent.status == "cancelled"
    assert parent.requested_resources["continuationJob"] == continuation.id
    assert "continuationAttempt" not in parent.result
    assert len(scheduler.accepted) == 1


def test_a_cancel_when_the_job_was_never_taken_submits_nothing(
        tmp_path, monkeypatch, fake_slurm, settled):
    scheduler, jobs, parent_id = _unsettled(tmp_path, monkeypatch, settled,
                                            taken=False)
    assert jobs.cancel(parent_id) is False

    # Not before the time has passed: the job could still appear.
    jobs = _controller(tmp_path, scheduler)
    jobs._reconcile_shard_parents()
    waiting = jobs.get(parent_id)
    assert waiting.status == "merging"
    assert "marks the run cancelled only if" in "\n".join(waiting.all_logs())

    settled(still=False)
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert parent.status == "cancelled"
    assert "continuationAttempt" not in parent.result
    assert scheduler.accepted == [] and scheduler.stopped == []
    assert _continuations(jobs) == []
    merged = parent.result["mergedRunDirectory"]
    assert resume.is_complete(merged)
    again = _controller(tmp_path, scheduler)
    assert again._reconcile_shard_parents() == 0
    assert again.get(parent_id).status == "cancelled"
    assert scheduler.accepted == []


def test_a_pipeline_directory_left_with_a_cut_stamp_is_stamped_whole(
        tmp_path, monkeypatch, fake_slurm):
    """The controller stopped while it wrote the pipeline directory's stamp.
    The directory is recorded and is used again, and its stamp is written
    again: a stamp is never rewritten where one is, so the cut one is
    removed first."""
    from steerlab_server.experiment import pipeline_ledger
    scheduler = _Scheduler()
    jobs, parent_id, records = _split_pipeline(tmp_path, monkeypatch, scheduler)

    def stopped(*args, **kwargs):
        raise _Stopped()
    with monkeypatch.context() as patched:
        patched.setattr(pipeline_ledger, "write_pipeline_ledger", stopped)
        with pytest.raises(_Stopped):
            jobs._reconcile_shard_parents()
    pipeline_dir = _controller(tmp_path, scheduler).get(
        parent_id).result["pipelineDirectory"]
    with open(os.path.join(pipeline_dir, "config.json"), "w") as handle:
        handle.write('{"runType": "pipe')

    jobs, continuation = _one_chain(tmp_path, scheduler, parent_id, records)
    with open(os.path.join(pipeline_dir, "config.json"), encoding="utf-8") as handle:
        stamp = json.load(handle)
    assert stamp["runType"] == "pipeline" and stamp["jobId"] == parent_id
    _finishes(jobs, parent_id, continuation)


# --- the continuation after a judging step --------------------------------------------

def _judged(tmp_path, monkeypatch, scheduler):
    """A split pipeline whose judge workers have all finished: the next pass
    merges their judgments and submits the last continuation."""
    root, pipe_dir, request = judging._fanout_setup(tmp_path, monkeypatch)
    jobs = _controller(tmp_path, scheduler)
    parent, _generation = judging._fanout_parent(tmp_path, root, jobs, request,
                                                 pipe_dir)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent.id)
    workers = parent.requested_resources["judgeFanout"]["workers"]
    for entry in workers:
        worker = jobs.get(entry["jobId"])
        spec = worker.requested_resources["judgeWorker"]
        judging.tasks.judge_worker(
            "ev", request["evaluateRun"], spec["model"],
            revision=spec.get("revision"), out_path=spec["artifactPath"],
            root=root, log=lambda *_: None,
            generate_fn=lambda p, m=spec["model"]: judging._verdict_text(m, p))
        worker.status = "succeeded"
        jobs.store.update(worker)
    return jobs, parent.id, root, pipe_dir, len(workers)


@pytest.mark.parametrize("stops", [
    "before the scheduler has it", "after the scheduler has it",
    "after the record is stored", "after the link is written"])
def test_the_continuation_after_a_judging_step_is_submitted_once(
        tmp_path, monkeypatch, fake_slurm, stops):
    scheduler = _Scheduler()
    jobs, parent_id, root, pipe_dir, workers = _judged(tmp_path, monkeypatch,
                                                       scheduler)
    assert len(scheduler.accepted) == workers
    if stops == "before the scheduler has it":
        scheduler.stop = "before"
    elif stops == "after the scheduler has it":
        scheduler.stop = "after"
    elif stops == "after the record is stored":
        real = jobs.record_external

        def record(kind, **kwargs):
            job = real(kind, **kwargs)
            if kind == "study-submit-bundle-continuation":
                raise _Stopped()
            return job
        jobs.record_external = record
    else:
        _stop_after_the_link_is_written(jobs, parent_id)
    with pytest.raises(_Stopped):
        jobs._reconcile_shard_parents()

    for _ in range(2):
        jobs = _controller(tmp_path, scheduler)
        jobs._reconcile_shard_parents()
        jobs._reconcile_shard_parents()
    # One submission more than the judge workers', whatever was interrupted.
    assert len(scheduler.accepted) == workers + 1, scheduler.accepted
    parent = jobs.get(parent_id)
    assert parent.status == "running", (parent.status, parent.error)
    fanout_block = parent.requested_resources["judgeFanout"]
    assert fanout_block["merged"] is True
    # The first continuation, which stopped at the judging step, and the
    # last one, which this pass submitted.
    generation = fanout_block["generationContinuation"]
    [last] = [job for job in _continuations(jobs) if job.id != generation]
    assert parent.requested_resources["continuationJob"] == last.id
    assert last.executor_job_id == _Scheduler._id(workers)
    assert last.requested_resources["parentJob"] == parent_id
    # One judged run, in the one pipeline directory.
    completion = fanout_block["completionRun"]
    assert os.path.isfile(os.path.join(completion, "judgments.jsonl"))
    assert _directories(root, "ev", "pipeline") == [os.path.basename(pipe_dir)]
    with open(os.path.join(pipe_dir, "pipeline.json"), encoding="utf-8") as handle:
        assert json.load(handle)["stageResults"]["evaluate"]["status"] == "completed"

    last.status = "succeeded"
    last.result = {"runDirectory": pipe_dir,
                   "evidenceBundle": {"bundlePath": "/x.tar.gz", "bundleSha256": "ee"}}
    jobs.store.update(last)
    assert jobs._reconcile_shard_parents() == 1
    done = jobs.get(parent_id)
    assert done.status == "succeeded"
    assert done.result["continuationJob"] == last.id
    # The archive it named is held to the pipeline first (2026-12-18), and
    # this one is not there: the record does not offer it.
    assert "/x.tar.gz" != (done.result.get("evidenceBundle") or {}).get(
        "bundlePath")
    assert done.result["evidenceReadiness"]["state"] in (
        "ready", "incomplete")
