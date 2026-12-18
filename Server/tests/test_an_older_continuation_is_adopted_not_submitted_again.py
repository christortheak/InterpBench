"""A continuation an older controller submitted is adopted, not submitted again.

Up to release 0.9.26 the controller submitted a split pipeline's remaining
stages, stored that job's record, and only then wrote the link on the split
run's own record. It kept no note of the attempt. A controller of that
release that stopped between the two left a continuation in the scheduler,
its record in the store naming its split run (``parentJob``), and a split
run that knew nothing of it.

The controller that replaced it records an attempt before it submits, and
finishes an attempt it finds. It found none here: the older writer made
none. So it started over, and one run had two continuations.

Before anything is submitted for a split run that has neither an attempt
nor a link, the store is now searched for a continuation that names the run
and belongs to the step being taken. One is linked, and nothing is
submitted. Several stop the run for a person, with the jobs named: which of
them holds the run's evidence is not the controller's to guess. None, and
the step goes on as before.

``fixtures/pre-upgrade-jobs`` holds a job store as the older controller left
it. What that controller could not leave is a trace of a job the scheduler
took before the record was stored: there is nothing in the store to find,
and the release notes say to look at the scheduler before upgrading.
"""
import json
import os
import sqlite3

import pytest

from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import resume, sharding

import test_a_continuation_is_submitted_once as once
import test_sharding as fanout
from test_sharding import fake_slurm  # noqa: F401 - a fixture


SAVED = os.path.join(os.path.dirname(__file__), "fixtures", "pre-upgrade-jobs",
                     "split-pipeline-continuation-stored-not-linked.sql")
# As the saved store names them.
NAME = "upgraded"
PARENT = "ae83455d7327"
PARTS = ["4577cb8791fc", "072d846df158"]
CONTINUATION = "b7ae93b8d0c7"
SLURM_ID = "9001"


def _saved_store(tmp_path, monkeypatch, *, change=None):
    """The saved store, over the files its records name: the study, its two
    finished parts, their merged run, and the pipeline directory the older
    controller seeded and submitted. ``change`` edits the store before any
    controller opens it."""
    root = str(tmp_path)
    prompts = fanout._study_fixture(root, NAME)
    raw = es.load_raw(NAME, root)
    raw["pipeline"] = {"stages": ["run", "analyze"]}
    es.save_raw(raw, root)
    parts = fanout._run_shards(root, NAME, prompts, monkeypatch, count=2)
    monkeypatch.setenv("STEERLAB_ROOT", root)
    records = os.path.join(root, "records")
    os.makedirs(records, exist_ok=True)
    quiet = lambda *_: None  # noqa: E731
    merged = sharding.merge_shard_runs(NAME, parts, root=root, job_id=PARENT,
                                       shard_job_ids=PARTS, log=quiet)
    pipeline, remaining = sharding.seed_pipeline_directory(
        NAME, root, merged, job_id=PARENT, log=quiet)
    assert remaining == ["analyze"]
    resume.write_pointer(
        resume.pointer_path_for_record(os.path.join(records, f"{CONTINUATION}.json")),
        pipeline, verb="pipeline", experiment=NAME)

    with open(SAVED, encoding="utf-8") as handle:
        script = handle.read()
    for token, value in (("@ROOT@", root),
                         ("@SHARD0@", os.path.basename(parts[0])),
                         ("@SHARD1@", os.path.basename(parts[1])),
                         ("@MERGED@", os.path.basename(merged)),
                         ("@PIPELINE@", os.path.basename(pipeline))):
        assert token in script
        script = script.replace(token, value)
    assert "@" not in script.replace("@ROOT", ""), "a token was left in the store"
    conn = sqlite3.connect(str(tmp_path / "jobs.sqlite"))
    conn.executescript(script)
    if change is not None:
        change(conn)
        conn.commit()
    conn.close()
    return root, merged, pipeline


def test_the_saved_store_is_what_the_older_controller_left(tmp_path, monkeypatch):
    """The shape the repair reads, on the record: a continuation that names
    its split run, and a split run that names nothing."""
    _saved_store(tmp_path, monkeypatch)
    conn = sqlite3.connect(str(tmp_path / "jobs.sqlite"))
    rows = {row[0]: row[1:] for row in conn.execute(
        "SELECT id, kind, status, result_json, requested_resources_json FROM jobs")}
    conn.close()
    kind, status, result, resources = rows[PARENT]
    assert (kind, status, result) == ("study-submit-bundle", "merging", None)
    resources = json.loads(resources)
    assert resources["shardChildren"] == PARTS
    assert "continuationJob" not in resources
    kind, status, result, resources = rows[CONTINUATION]
    assert (kind, status) == ("study-submit-bundle-continuation", "submitted")
    assert json.loads(result)["parentJob"] == PARENT
    resources = json.loads(resources)
    assert resources["parentJob"] == PARENT
    assert resources["scriptPath"].endswith("/sub/slurm-continuation/run.sbatch")
    assert "submissionToken" not in resources


def _controllers(tmp_path, scheduler, times=3):
    """Controllers over the same store, one after another, each reconciling
    twice."""
    for _ in range(times):
        jobs = once._controller(tmp_path, scheduler)
        jobs._reconcile_shard_parents()
        jobs._reconcile_shard_parents()
    return jobs


def test_one_continuation_in_the_store_is_linked_and_nothing_is_submitted(
        tmp_path, monkeypatch, fake_slurm):
    root, merged, pipeline = _saved_store(tmp_path, monkeypatch)
    scheduler = once._Scheduler()

    jobs = _controllers(tmp_path, scheduler)

    assert scheduler.accepted == [], scheduler.accepted
    parent = jobs.get(PARENT)
    assert parent.status == "running", (parent.status, parent.error)
    [continuation] = once._continuations(jobs)
    assert continuation.id == CONTINUATION
    assert continuation.executor_job_id == SLURM_ID
    assert parent.requested_resources["continuationJob"] == CONTINUATION
    assert "continuationAttempt" not in parent.result
    # The one pipeline directory, which is the one the job is working in.
    assert parent.result["pipelineDirectory"] == pipeline
    assert parent.result["mergedRunDirectory"] == merged
    assert once._directories(root, NAME, "pipeline") == [os.path.basename(pipeline)]
    assert [found for found, _ in sharding.find_merged_runs_for_job(
        NAME, root, PARENT)] == [merged]
    said = "\n".join(parent.all_logs())
    assert CONTINUATION in said and "nothing was submitted" in said

    # It finishes, and the split run finishes with it.
    continuation.status = "succeeded"
    continuation.result = {"runDirectory": pipeline}
    jobs.store.update(continuation)
    assert jobs._reconcile_shard_parents() == 1
    done = once._controller(tmp_path, scheduler).get(PARENT)
    assert done.status == "succeeded"
    assert done.result["runDirectory"] == pipeline
    assert done.result["continuationJob"] == CONTINUATION


def test_a_continuation_that_has_been_resubmitted_is_one_continuation(
        tmp_path, monkeypatch, fake_slurm):
    """The older continuation checkpointed and was resubmitted: its chain is
    one continuation, and its first record is the one that is linked."""
    def resubmitted(conn):
        row = conn.execute(
            "SELECT kind, status, created_at, result_json, "
            "requested_resources_json FROM jobs WHERE id = ?",
            (CONTINUATION,)).fetchone()
        resources = {**json.loads(row[4]), "resubmitOf": CONTINUATION,
                     "resubmitChain": [CONTINUATION], "resubmitCount": 1}
        conn.execute(
            "INSERT INTO jobs (id, kind, status, created_at, result_json, "
            "requested_resources_json, output_artifacts_json, executor, "
            "executor_job_id, capability_snapshot_json) "
            "VALUES (?, ?, 'running', ?, ?, ?, '[]', 'slurm', '9002', '{}')",
            ("c0ffee000002", row[0], row[2] + 60, row[3], json.dumps(resources)))
        result = {**json.loads(row[3]), "resubmittedAs": "c0ffee000002"}
        conn.execute("UPDATE jobs SET status = 'checkpointed', result_json = ? "
                     "WHERE id = ?", (json.dumps(result), CONTINUATION))
    _saved_store(tmp_path, monkeypatch, change=resubmitted)
    scheduler = once._Scheduler()

    jobs = _controllers(tmp_path, scheduler)

    assert scheduler.accepted == []
    parent = jobs.get(PARENT)
    assert parent.status == "running", (parent.status, parent.error)
    assert parent.requested_resources["continuationJob"] == CONTINUATION


def test_no_continuation_in_the_store_and_one_is_submitted_as_before(
        tmp_path, monkeypatch, fake_slurm):
    """The older controller stopped after the scheduler took the job and
    before it stored the record. Nothing in the store says so: the step is
    taken as a first one, once. (That older job is in the scheduler; the
    release notes say to look there before upgrading.)"""
    def never_stored(conn):
        conn.execute("DELETE FROM jobs WHERE id = ?", (CONTINUATION,))
        conn.execute("DELETE FROM job_logs WHERE job_id = ?", (CONTINUATION,))
    _saved_store(tmp_path, monkeypatch, change=never_stored)
    scheduler = once._Scheduler()

    jobs = _controllers(tmp_path, scheduler)

    assert len(scheduler.accepted) == 1, scheduler.accepted
    parent = jobs.get(PARENT)
    assert parent.status == "running"
    [continuation] = once._continuations(jobs)
    assert continuation.id != CONTINUATION
    assert parent.requested_resources["continuationJob"] == continuation.id


def _a_second_one(conn, job_id="c0ffee000001", slurm_id="9002"):
    row = conn.execute(
        "SELECT kind, status, created_at, result_json, "
        "requested_resources_json FROM jobs WHERE id = ?",
        (CONTINUATION,)).fetchone()
    conn.execute(
        "INSERT INTO jobs (id, kind, status, created_at, result_json, "
        "requested_resources_json, output_artifacts_json, executor, "
        "executor_job_id, capability_snapshot_json) "
        "VALUES (?, ?, ?, ?, ?, ?, '[]', 'slurm', ?, '{}')",
        (job_id, row[0], row[1], row[2] + 5, row[3], row[4], slurm_id))


def test_several_continuations_in_the_store_stop_the_run_for_a_person(
        tmp_path, monkeypatch, fake_slurm):
    """Two records name the run for the same step (an older controller that
    came back before it was replaced made the second). Which job holds the
    run's evidence is not known: nothing is linked, nothing is submitted,
    and the run says which jobs to look at."""
    root, _merged, pipeline = _saved_store(tmp_path, monkeypatch,
                                           change=_a_second_one)
    scheduler = once._Scheduler()

    jobs = _controllers(tmp_path, scheduler)

    assert scheduler.accepted == [] and scheduler.stopped == []
    parent = jobs.get(PARENT)
    assert parent.status == "failed"
    assert "continuationJob" not in parent.requested_resources
    review = parent.result["continuationReview"]
    assert [entry["jobId"] for entry in review["jobs"]] == [
        CONTINUATION, "c0ffee000001"]
    assert [entry["schedulerJobId"] for entry in review["jobs"]] == ["9001", "9002"]
    assert review["jobs"][0]["pipelineDirectory"] == pipeline
    for words in ("continuation_review", CONTINUATION, "c0ffee000001",
                  "sacct -j 9001,9002", "Nothing was submitted",
                  "submit the study again"):
        assert words in parent.error, parent.error
    # Both jobs are left as they were: neither is stopped on a guess.
    assert {job.status for job in once._continuations(jobs)} == {"submitted"}
    assert once._directories(root, NAME, "pipeline") == [os.path.basename(pipeline)]


# --- a run with an earlier judging step -----------------------------------------------

def _older_record(jobs, parent_id, *, subdirectory, slurm_id):
    """A continuation's record as the older controller stored it (the saved
    store shows the shape): the run it belongs to, its script, and no
    submission name."""
    parent = jobs.get(parent_id)
    rr = parent.requested_resources
    stamped = {key: value for key, value in rr.items()
               if key not in ("shardChildren", "shardMerge", "parallelJobs",
                              "judgeFanout")}
    submission = rr["shardMerge"].get("submissionDirectory") or os.path.dirname(
        rr["recordsDirectory"])
    stamped.update({
        "scriptPath": os.path.join(submission, subdirectory, "run.sbatch"),
        "recordsDirectory": rr["recordsDirectory"], "parentJob": parent_id})
    return jobs.record_external(
        "study-submit-bundle-continuation", status="submitted",
        executor="slurm", executor_job_id=slurm_id, requested_resources=stamped,
        result={"recordsDirectory": rr["recordsDirectory"],
                "parentJob": parent_id})


def test_the_older_record_made_here_has_the_saved_stores_shape(
        tmp_path, monkeypatch):
    _saved_store(tmp_path, monkeypatch)
    jobs = once._controller(tmp_path, once._Scheduler())
    saved = jobs.get(CONTINUATION)
    made = _older_record(jobs, PARENT, subdirectory="slurm-continuation",
                         slurm_id="9100")
    assert made.requested_resources == saved.requested_resources
    assert made.result == saved.result


def test_the_continuation_after_a_judging_step_is_adopted_and_not_the_earlier_one(
        tmp_path, monkeypatch, fake_slurm):
    """The run has two generations of continuation: the first stopped at
    the judging step, and the older controller submitted the last after the
    judge merge and stopped before it linked it. The last is linked."""
    scheduler = once._Scheduler()
    jobs, parent_id, root, pipe_dir, workers = once._judged(
        tmp_path, monkeypatch, scheduler)
    generation = jobs.get(parent_id).requested_resources["judgeFanout"][
        "generationContinuation"]
    last = _older_record(jobs, parent_id,
                         subdirectory="slurm-continuation-postjudge",
                         slurm_id="9777")

    jobs = _controllers(tmp_path, scheduler)

    assert len(scheduler.accepted) == workers, scheduler.accepted
    parent = jobs.get(parent_id)
    assert parent.status == "running", (parent.status, parent.error)
    assert parent.requested_resources["continuationJob"] == last.id != generation
    block = parent.requested_resources["judgeFanout"]
    assert block["merged"] is True and block["generationContinuation"] == generation
    assert os.path.isfile(os.path.join(block["completionRun"], "judgments.jsonl"))
    assert once._directories(root, "ev", "pipeline") == [os.path.basename(pipe_dir)]


def test_the_earlier_continuation_is_not_taken_for_the_one_after_the_judging_step(
        tmp_path, monkeypatch, fake_slurm):
    """Only the first continuation names the run. It belongs to the step
    before the judging: the last one is submitted, once."""
    scheduler = once._Scheduler()
    jobs, parent_id, _root, _pipe_dir, workers = once._judged(
        tmp_path, monkeypatch, scheduler)
    generation = jobs.get(parent_id).requested_resources["judgeFanout"][
        "generationContinuation"]
    # As an older controller stored the first one: with its script's path.
    first = jobs.get(generation)
    submission = first.requested_resources.get("recordsDirectory")
    first.requested_resources = {
        **first.requested_resources, "parentJob": parent_id,
        "scriptPath": os.path.join(os.path.dirname(str(submission)),
                                   "slurm-continuation", "run.sbatch")}
    jobs.store.update(first)

    jobs = _controllers(tmp_path, scheduler)

    assert len(scheduler.accepted) == workers + 1, scheduler.accepted
    parent = jobs.get(parent_id)
    assert parent.status == "running", (parent.status, parent.error)
    last = parent.requested_resources["continuationJob"]
    assert last != generation
    assert jobs.get(last).executor_job_id == once._Scheduler._id(workers)


def test_two_continuations_after_a_judging_step_stop_the_run_for_a_person(
        tmp_path, monkeypatch, fake_slurm):
    scheduler = once._Scheduler()
    jobs, parent_id, _root, _pipe_dir, workers = once._judged(
        tmp_path, monkeypatch, scheduler)
    made = [_older_record(jobs, parent_id,
                          subdirectory="slurm-continuation-postjudge",
                          slurm_id=slurm_id) for slurm_id in ("9777", "9778")]

    jobs = _controllers(tmp_path, scheduler)

    assert len(scheduler.accepted) == workers
    parent = jobs.get(parent_id)
    assert parent.status == "failed"
    assert "continuationJob" not in parent.requested_resources
    assert sorted(entry["jobId"] for entry in
                  parent.result["continuationReview"]["jobs"]) == sorted(
        job.id for job in made)
    assert "sacct -j 9777,9778" in parent.error
