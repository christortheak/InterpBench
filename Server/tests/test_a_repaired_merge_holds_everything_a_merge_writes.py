"""A repaired merge holds everything a merge writes, or it is not marked finished.

A merged run that lost its report is finished from its parts: the files it
lacks are rebuilt from the shard partials and added, and the report goes in
last. The repair used to rebuild only the files a merge derives from its
records (the tables and the report). Everything else a merge writes was
neither looked at nor put back: the shared vector weights and their
descriptions, the record of the hardware the parts ran on, the memory
figures, and a panel's transcripts. A run that had lost its report and its
weights was given its report, marked succeeded, and packaged, with the
weights still absent; weights that had been altered were left as they were
under a new report.

A merge and a repair now write from one list. The repair rebuilds all of it
beside the run, holds every file the run already has to what the parts
rebuild, and refuses before it adds anything when one differs. It never
replaces a file. What is missing is added, the report last, and the shard
partials are left as they are.
"""
import json
import os
import shutil

import pytest

from steerlab_server.experiment import bundles, resume, sharding

import test_merged_run_states_what_its_shards_ran_under as ran
import test_sharding as fanout

NAME = "shardwhole"
WEIGHTS = "fear.safetensors"


class _Stopped(BaseException):
    """The controller's process ends here. No handler of the controller's
    runs: a stopped process writes nothing more."""


def _tree(directory):
    """Every file under ``directory``, by its path in it, with its bytes."""
    held = {}
    for dirpath, _dirs, filenames in os.walk(directory):
        for filename in filenames:
            path = os.path.join(dirpath, filename)
            held[os.path.relpath(path, directory)] = fanout._read(path)
    return held


def _touched(directory):
    """Every file under ``directory`` with its bytes and when it was written."""
    return {relative: (payload,
                       os.stat(os.path.join(directory, relative)).st_mtime_ns)
            for relative, payload in _tree(directory).items()}


def _with_an_advisory(monkeypatch):
    """Every part of the study carries an advisory, on any machine.

    A merge writes ``advisories.txt`` only where a part recorded one, and the
    only advisory this study can raise is the one about packages that differ
    from the committed lock. Left to the machine, the file exists where the
    installed packages have drifted and is absent where they match the lock,
    so the tests below that lose the file and expect it back would pass on
    one machine and fail on the next. The difference is stated here instead.
    """
    from steerlab_server import python_environment
    monkeypatch.setattr(
        python_environment, "lock_drift",
        lambda _platform: ["transformers: installed 0.0.1, lock pins 0.0.0 "
                           "(a lock stated by this test)"])


def _study(tmp_path, monkeypatch, count=2):
    _with_an_advisory(monkeypatch)
    root = str(tmp_path)
    prompts = fanout._study_fixture(root, NAME)
    shards = fanout._run_shards(root, NAME, prompts, monkeypatch, count=count)
    return root, shards


def _merged_study(tmp_path, monkeypatch):
    root, shards = _study(tmp_path, monkeypatch)
    merged = sharding.merge_shard_runs(NAME, shards, root=root)
    return root, shards, merged, _tree(merged)


def _lose(merged, *lost):
    for relative in ("report.json", *lost):
        os.unlink(os.path.join(merged, relative))


def _alter(merged, relative):
    path = os.path.join(merged, relative)
    altered = fanout._read(path) + b"\n"
    with open(path, "wb") as handle:
        handle.write(altered)
    return altered


def _controller(tmp_path):
    """A controller over the same store: what a restarted one is."""
    return fanout._manager(tmp_path)


# --- what the repair puts back ----------------------------------------------------


@pytest.mark.parametrize("lost", [
    WEIGHTS,                    # the shared vector weights
    "fear.json",                # their description
    "substrate.json",           # the hardware the parts ran on
    "device-memory.json",       # the memory the parts measured
    "intervention-scope.json",
    "advisories.txt",
    "experiment-hash.txt",
])
def test_a_file_the_merge_wrote_and_the_run_lost_is_put_back(
        tmp_path, monkeypatch, lost):
    root, shards, merged, whole = _merged_study(tmp_path, monkeypatch)
    assert lost in whole
    _lose(merged, lost)
    before = _touched(merged)

    added = sharding.complete_merged_run(NAME, merged, shards, root=root)

    assert added == [lost, "report.json"]
    assert _tree(merged) == whole
    # What was there is as it was: nothing is rewritten.
    now = _touched(merged)
    assert {relative: now[relative] for relative in before} == before
    assert fanout._staging_entries(root) == []


def test_a_panels_lost_transcript_is_put_back(tmp_path, monkeypatch):
    """A transcript sits two directories down, and one whole seat of them may
    be gone with the directories that held it."""
    target, shards = ran._panel_shards(tmp_path, monkeypatch)
    merged = ran._merge(target, shards)
    whole = _tree(merged)
    one = os.path.join("baseline", "replicate-0", "turns.jsonl")
    assert one in whole
    _lose(merged, one)
    shutil.rmtree(os.path.join(merged, "configured"))
    gone = sorted(relative for relative in whole
                  if relative.startswith("configured" + os.sep))
    assert gone

    added = sharding.complete_merged_run("panel", merged, shards,
                                         root=str(target))

    assert added == sorted([one, *gone]) + ["report.json"]
    assert _tree(merged) == whole


# --- the two files held by what they state ----------------------------------------


def _experiment(merged):
    with open(os.path.join(merged, "experiment.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _write_experiment(merged, raw):
    path = os.path.join(merged, "experiment.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(raw, handle)
    return fanout._read(path)


def test_a_lost_copy_of_the_experiment_is_put_back(tmp_path, monkeypatch):
    root, shards, merged, whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged, "experiment.json")

    assert sharding.complete_merged_run(
        NAME, merged, shards, root=root) == ["experiment.json", "report.json"]
    assert _tree(merged) == whole


def test_a_copy_of_the_experiment_with_other_freeze_stamps_is_left_and_finished(
        tmp_path, monkeypatch):
    """The experiment's hash leaves its freeze stamps out, so a copy made
    before the experiment was frozen is the same experiment. It is not held
    to the bytes a repair would write now, and it is not replaced."""
    root, shards, merged, _whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged)
    payload = _write_experiment(
        merged, {**_experiment(merged), "frozenAt": "2026-01-01T00:00:00Z",
                 "frozenBy": "an earlier freeze"})

    assert sharding.complete_merged_run(
        NAME, merged, shards, root=root) == ["report.json"]
    assert fanout._read(os.path.join(merged, "experiment.json")) == payload


@pytest.mark.parametrize("what", ["another experiment", "not an experiment"])
def test_a_copy_of_another_experiment_is_refused(tmp_path, monkeypatch, what):
    root, shards, merged, _whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged, WEIGHTS)
    if what == "another experiment":
        _write_experiment(merged, {**_experiment(merged), "temperature": 1.5})
    else:
        with open(os.path.join(merged, "experiment.json"), "w") as handle:
            handle.write("{")
    before = _touched(merged)

    with pytest.raises(sharding.ShardMergeError) as refused:
        sharding.complete_merged_run(NAME, merged, shards, root=root)

    assert "'experiment.json'" in str(refused.value)
    assert _touched(merged) == before
    assert fanout._staging_entries(root) == []


def test_a_run_without_its_stamp_is_not_given_another(tmp_path, monkeypatch):
    """``config.json`` says when the merge was made and by which build. A
    repair cannot say that, so it writes none: the run is finished as it
    was before, and the log says its stamp was not compared."""
    root, shards, merged, whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged, "config.json", WEIGHTS)
    said = []

    assert sharding.complete_merged_run(
        NAME, merged, shards, root=root,
        log=said.append) == [WEIGHTS, "report.json"]
    assert not os.path.exists(os.path.join(merged, "config.json"))
    assert "has no readable config.json" in said[0]
    assert _tree(merged) == {relative: payload
                             for relative, payload in whole.items()
                             if relative != "config.json"}


# --- what the repair refuses ------------------------------------------------------


@pytest.mark.parametrize("altered", [WEIGHTS, "fear.json", "substrate.json",
                                     "device-memory.json"])
def test_a_file_that_is_not_what_the_parts_rebuild_is_refused_and_left(
        tmp_path, monkeypatch, altered):
    """Weights that were altered are not the run's weights, and a report over
    them would say they are. The file is not replaced: it is what a person
    will want to look at."""
    root, shards, merged, _whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged)
    payload = _alter(merged, altered)
    before = _touched(merged)
    parts = [_touched(shard) for shard in shards]

    with pytest.raises(sharding.ShardMergeError) as refused:
        sharding.complete_merged_run(NAME, merged, shards, root=root)

    assert f"'{altered}'" in str(refused.value)
    assert "differs from the one the shard partials rebuild" in str(refused.value)
    assert not resume.is_complete(merged)
    assert fanout._read(os.path.join(merged, altered)) == payload
    assert _touched(merged) == before
    assert [_touched(shard) for shard in shards] == parts
    assert fanout._staging_entries(root) == []


def test_nothing_is_added_to_a_run_that_holds_a_file_the_parts_contradict(
        tmp_path, monkeypatch):
    """The run is checked whole before anything is put back: a directory that
    is refused is left as it was found."""
    root, shards, merged, _whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged, WEIGHTS)
    _alter(merged, "substrate.json")
    before = _touched(merged)

    with pytest.raises(sharding.ShardMergeError):
        sharding.complete_merged_run(NAME, merged, shards, root=root)

    assert _touched(merged) == before
    assert not os.path.exists(os.path.join(merged, WEIGHTS))


def test_a_panels_altered_transcript_is_refused(tmp_path, monkeypatch):
    target, shards = ran._panel_shards(tmp_path, monkeypatch)
    merged = ran._merge(target, shards)
    one = os.path.join("configured", "replicate-1", "transcript.md")
    _lose(merged)
    _alter(merged, one)
    before = _touched(merged)

    with pytest.raises(sharding.ShardMergeError) as refused:
        sharding.complete_merged_run("panel", merged, shards, root=str(target))

    assert f"'{one}'" in str(refused.value)
    assert _touched(merged) == before


def test_a_directory_where_a_file_belongs_is_refused(tmp_path, monkeypatch):
    root, shards, merged, _whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged, WEIGHTS)
    os.mkdir(os.path.join(merged, WEIGHTS))

    with pytest.raises(sharding.ShardMergeError) as refused:
        sharding.complete_merged_run(NAME, merged, shards, root=root)

    assert f"'{WEIGHTS}'" in str(refused.value)
    assert not resume.is_complete(merged)


# --- the report goes in last, and the parts are kept --------------------------------


def test_the_report_is_the_last_file_put_back(tmp_path, monkeypatch):
    """A repair that stops part-way leaves a run that is still not marked
    finished, and the next one finishes it."""
    root, shards, merged, whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged, WEIGHTS, "substrate.json", "metrics.csv")
    real = sharding._add_never_replace
    order = []

    def stopping(source, target):
        if os.path.basename(target) == "report.json":
            raise _Stopped()
        order.append(os.path.relpath(target, merged))
        return real(source, target)

    monkeypatch.setattr(sharding, "_add_never_replace", stopping)
    with pytest.raises(_Stopped):
        sharding.complete_merged_run(NAME, merged, shards, root=root)
    assert sorted(order) == sorted([WEIGHTS, "substrate.json", "metrics.csv"])
    assert not resume.is_complete(merged)
    held = _tree(merged)
    assert held == {relative: payload for relative, payload in whole.items()
                    if relative != "report.json"}

    monkeypatch.setattr(sharding, "_add_never_replace", real)
    assert sharding.complete_merged_run(
        NAME, merged, shards, root=root) == ["report.json"]
    assert _tree(merged) == whole


def test_the_shard_partials_are_left_as_they_are(tmp_path, monkeypatch):
    root, shards, merged, _whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged, WEIGHTS, "fear.json", "substrate.json")
    parts = [_touched(shard) for shard in shards]

    sharding.complete_merged_run(NAME, merged, shards, root=root)

    assert [_touched(shard) for shard in shards] == parts
    # A file the repair put back is the run's own, not a second name for the
    # part's: a change to one is not a change to the other.
    for shard in shards:
        assert not os.path.samefile(os.path.join(shard, WEIGHTS),
                                    os.path.join(merged, WEIGHTS))


# --- the controller, restarted, through to the archive ------------------------------


def _fanned_out(tmp_path, monkeypatch, *, status):
    """A split run's records and its merged run, the merge stamped with the
    split run's own id as the controller stamps it."""
    root, shards = _study(tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    parent, children = fanout._record_fanout(
        jobs, tmp_path, NAME, root, shards, status=status,
        package_evidence=True)
    merged = sharding.merge_shard_runs(
        NAME, shards, root=root, shard_job_ids=[child.id for child in children],
        job_id=parent.id)
    return root, shards, parent, merged, _tree(merged)


def _archive(tmp_path, parent):
    """The run as its archive alone gives it: imported into a workspace that
    holds nothing else."""
    evidence = parent.result["evidenceBundle"]
    apart = tmp_path / "read-apart"
    apart.mkdir()
    bundles.import_bundle(evidence["bundlePath"], target_root=str(apart),
                          expected_sha256=evidence["bundleSha256"])
    (run,) = os.listdir(apart / "runs")
    return _tree(str(apart / "runs" / run))


def _without_archives(tree):
    return {relative: payload for relative, payload in tree.items()
            if not relative.endswith(".evidence-bundle.tar.gz")}


def test_a_restarted_controller_gives_a_merge_its_report_and_its_weights(
        tmp_path, monkeypatch):
    """The reviewed case. The split run is recorded succeeded, its parts are
    intact, and its merged run has lost the report and the shared weights. A
    controller that starts over it used to restore the report alone and leave
    the run succeeded, and the archive it packaged had no weights."""
    root, shards, parent, merged, whole = _fanned_out(
        tmp_path, monkeypatch, status="succeeded")
    parent.result = {**parent.result, "runDirectory": merged}
    parent.finished_at = 1.0
    parent_id = parent.id
    _controller(tmp_path).store.update(parent)
    _lose(merged, WEIGHTS)

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)

    assert parent.status == "succeeded"
    assert parent.result["mergeRepaired"]["added"] == [WEIGHTS, "report.json"]
    assert _without_archives(_tree(merged)) == whole
    # The archive, read with nothing else beside it, is the whole run.
    assert _archive(tmp_path, parent) == whole
    # And a controller that starts again finds nothing to do.
    again = _controller(tmp_path)
    assert again._reconcile_shard_parents() == 0
    assert _without_archives(_tree(merged)) == whole


def test_a_restarted_controller_does_not_mark_altered_weights_succeeded(
        tmp_path, monkeypatch):
    root, shards, parent, merged, _whole = _fanned_out(
        tmp_path, monkeypatch, status="succeeded")
    parent.result = {**parent.result, "runDirectory": merged}
    parent_id = parent.id
    _controller(tmp_path).store.update(parent)
    _lose(merged)
    payload = _alter(merged, WEIGHTS)

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)

    assert parent.status == "failed"
    assert parent.error.startswith("merge_incomplete: ")
    assert f"'{WEIGHTS}'" in parent.error
    assert "evidenceBundle" not in parent.result
    assert not resume.is_complete(merged)
    assert fanout._read(os.path.join(merged, WEIGHTS)) == payload
    assert not [entry for entry in os.listdir(merged)
                if entry.endswith(".evidence-bundle.tar.gz")]
    # Reopened, it is the same: failed, and nothing packaged.
    reopened = _controller(tmp_path)
    reopened._reconcile_shard_parents()
    assert reopened.get(parent_id).status == "failed"
    assert not resume.is_complete(merged)


def test_a_merge_the_controller_stopped_under_is_finished_with_all_of_it(
        tmp_path, monkeypatch):
    """The controller stopped before it recorded the merge, and the directory
    it left has neither report nor weights. The one that comes back finishes
    that directory, and the run it marks succeeded and packages is whole."""
    root, shards, parent, merged, whole = _fanned_out(
        tmp_path, monkeypatch, status="running")
    parent_id = parent.id
    _lose(merged, WEIGHTS, "substrate.json")

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)

    assert parent.status == "succeeded"
    assert parent.result["runDirectory"] == merged
    assert fanout._visible_merged_dirs(root, NAME) == [os.path.basename(merged)]
    assert parent.result["mergeRepaired"]["added"] == [
        WEIGHTS, "substrate.json", "report.json"]
    assert _without_archives(_tree(merged)) == whole
    assert _archive(tmp_path, parent) == whole


def test_a_merge_the_controller_stopped_under_with_altered_weights_is_set_aside(
        tmp_path, monkeypatch):
    """That directory is left exactly as it is and never marked finished. The
    parts are intact, so the run is merged afresh beside it, and the fresh
    merge is the one recorded and packaged."""
    root, shards, parent, merged, whole = _fanned_out(
        tmp_path, monkeypatch, status="running")
    parent_id = parent.id
    _lose(merged)
    _alter(merged, WEIGHTS)
    before = _touched(merged)

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)

    assert parent.status == "succeeded"
    fresh = parent.result["runDirectory"]
    assert fresh != merged
    assert _touched(merged) == before
    assert not resume.is_complete(merged)
    held = _without_archives(_tree(fresh))
    assert held[WEIGHTS] == whole[WEIGHTS]
    assert sorted(held) == sorted(whole)
    assert sorted(_archive(tmp_path, parent)) == sorted(whole)


# --- a repair that was killed, and the scratch it left ------------------------------
#
# A repair rebuilds the run in a scratch folder beside it. It used to make
# that folder under the run's own name, so the scratch of a repair that was
# killed stood in the way of every repair after it: a run still merging was
# failed by the next pass, and a run recorded succeeded stayed unfinished
# until the scratch was an hour old (external review 2026-12-18, R4).

KILLED = """
import os, signal, sys
from steerlab_server.experiment import run_reporting, sharding

def killed(*args, **kwargs):
    os.kill(os.getpid(), signal.SIGKILL)

# Most of the run is rebuilt in the scratch folder when the report is written.
run_reporting.write_report = killed
name, merged, root, *shards = sys.argv[1:]
sharding.complete_merged_run(name, merged, shards, root=root)
"""


def _killed_under_a_repair(root, shards, merged):
    """A repair of ``merged`` in a process of its own, killed while it
    rebuilds: no handler of its runs, and its scratch is left as a killed
    process leaves it. Returns what it left."""
    import signal
    import subprocess
    import sys
    server = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(sharding.__file__))))
    ended = subprocess.run(
        [sys.executable, "-c", KILLED, NAME, merged, root, *shards],
        cwd=server, capture_output=True, text=True, timeout=300)
    assert ended.returncode == -signal.SIGKILL, (ended.returncode, ended.stderr)
    left = _tree(os.path.join(root, "runs", sharding.MERGE_STAGING_DIRNAME))
    assert any(relative.endswith(os.sep + WEIGHTS) for relative in left), left
    return left


def _left_by_an_older_repair(root, merged):
    """The scratch an older release's repair left when it was killed: a
    folder under the run's own name, with the stamp it had begun."""
    scratch = os.path.join(root, "runs", sharding.MERGE_STAGING_DIRNAME,
                           os.path.basename(merged))
    os.makedirs(scratch)
    with open(os.path.join(scratch, "config.json"), "w") as handle:
        handle.write('{"runType": "experiment-run"}')
    return _tree(os.path.join(root, "runs", sharding.MERGE_STAGING_DIRNAME))


def _recorded(tmp_path, monkeypatch, was):
    """A split run and its merged run, the split run still ``merging`` (its
    controller stopped before it recorded the merge) or recorded
    ``succeeded``."""
    root, shards, parent, merged, whole = _fanned_out(
        tmp_path, monkeypatch,
        status="succeeded" if was == "succeeded" else "running")
    if was == "succeeded":
        parent.result = {**parent.result, "runDirectory": merged}
        parent.finished_at = 1.0
        _controller(tmp_path).store.update(parent)
    return root, shards, parent.id, merged, whole


@pytest.mark.parametrize("was", ["merging", "succeeded"])
@pytest.mark.parametrize("left_by", ["a repair that was killed",
                                     "an older release's repair"])
def test_the_scratch_of_a_repair_that_was_killed_is_not_in_the_way_of_the_next(
        tmp_path, monkeypatch, was, left_by):
    root, shards, parent_id, merged, whole = _recorded(tmp_path, monkeypatch, was)
    _lose(merged, WEIGHTS)
    if left_by == "a repair that was killed":
        left = _killed_under_a_repair(root, shards, merged)
    else:
        left = _left_by_an_older_repair(root, merged)
    assert not resume.is_complete(merged)
    assert not os.path.exists(os.path.join(merged, WEIGHTS))

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)

    assert parent.status == "succeeded", (parent.status, parent.error)
    assert parent.result["runDirectory"] == merged
    assert parent.result["mergeRepaired"]["added"] == [WEIGHTS, "report.json"]
    assert _without_archives(_tree(merged)) == whole
    assert fanout._visible_merged_dirs(root, NAME) == [os.path.basename(merged)]
    assert _archive(tmp_path, parent) == whole
    # The dead repair's scratch is not this repair's: it is left for the
    # sweep, which takes it when it is old enough to be nobody's.
    scratch = os.path.join(root, "runs", sharding.MERGE_STAGING_DIRNAME)
    assert _tree(scratch) == left
    assert sharding.sweep_stale_merge_staging(root, min_age_seconds=0.0)
    assert os.listdir(scratch) == []
    assert _without_archives(_tree(merged)) == whole


def test_two_repairs_of_one_run_do_not_share_a_scratch_folder(
        tmp_path, monkeypatch):
    """A repair's scratch is its own: one that starts while another is at
    work neither fails on the other's folder nor writes into it."""
    root, shards, merged, whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged, WEIGHTS)
    real = sharding._write_evidence
    inner = []

    def while_the_first_rebuilds(name, proven, into, **kwargs):
        real(name, proven, into, **kwargs)
        if not inner:
            inner.append(into)
            # A second repair, start to finish, while the first has rebuilt
            # and not yet added anything.
            inner.append(sharding.complete_merged_run(NAME, merged, shards,
                                                      root=root))
        else:
            inner.append(into)
    monkeypatch.setattr(sharding, "_write_evidence", while_the_first_rebuilds)

    added = sharding.complete_merged_run(NAME, merged, shards, root=root)

    first, second, by_the_second = inner[0], inner[1], inner[2]
    assert os.path.dirname(first) != os.path.dirname(second)
    assert os.path.basename(first) == os.path.basename(second) == os.path.basename(merged)
    assert by_the_second == [WEIGHTS, "report.json"] and added == []
    assert _tree(merged) == whole
    assert fanout._staging_entries(root) == []


# --- a file that arrives while the repair is adding it ------------------------------
#
# The repair checks the run, then adds what it lacks. A file another writer
# puts there in between was met with "it is there" and nothing more: the
# report went in over bytes nobody had compared. And where the filesystem
# has no hard links, the file was put in place by a rename, which replaces.


def _arrives_as_it_is_added(monkeypatch, merged, relative, payload, *,
                            hard_links=True):
    """Another writer's ``relative`` appears in ``merged`` at the moment the
    repair publishes its own: after every check the repair makes first, and
    before whichever call puts the file in place. Without ``hard_links`` the
    filesystem refuses every link, as some do."""
    import errno
    target = os.path.join(merged, relative)
    arrived = []
    real_link, real_rename, real_open = os.link, os.rename, os.open

    def arrive(destination):
        if not arrived and os.path.abspath(destination) == os.path.abspath(target):
            arrived.append(destination)
            with open(target, "wb") as handle:
                handle.write(payload)

    def link(source, destination, **kwargs):
        if not hard_links:
            raise OSError(errno.EPERM, "this filesystem has no hard links")
        arrive(destination)
        return real_link(source, destination, **kwargs)

    def rename(source, destination, **kwargs):
        arrive(destination)
        return real_rename(source, destination, **kwargs)

    def open_(path, flags, *args, **kwargs):
        if flags & os.O_EXCL:
            arrive(path)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(os, "rename", rename)
    monkeypatch.setattr(os, "open", open_)
    return arrived


@pytest.mark.parametrize("hard_links", [True, False])
def test_a_file_that_arrives_with_the_same_bytes_is_left_and_the_run_is_finished(
        tmp_path, monkeypatch, hard_links):
    root, shards, merged, whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged, WEIGHTS, "substrate.json")
    with monkeypatch.context() as patched:
        arrived = _arrives_as_it_is_added(patched, merged, WEIGHTS, whole[WEIGHTS],
                                          hard_links=hard_links)
        added = sharding.complete_merged_run(NAME, merged, shards, root=root)

    assert arrived
    # The other writer's file is not this repair's to count.
    assert added == ["substrate.json", "report.json"]
    assert _tree(merged) == whole
    assert fanout._staging_entries(root) == []


@pytest.mark.parametrize("hard_links", [True, False])
def test_a_file_that_arrives_with_other_bytes_is_left_and_the_report_is_withheld(
        tmp_path, monkeypatch, hard_links):
    root, shards, merged, whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged, WEIGHTS, "substrate.json")
    other = whole[WEIGHTS] + b"\n"
    with monkeypatch.context() as patched:
        arrived = _arrives_as_it_is_added(patched, merged, WEIGHTS, other,
                                          hard_links=hard_links)
        with pytest.raises(sharding.ShardMergeError) as refused:
            sharding.complete_merged_run(NAME, merged, shards, root=root)

    assert arrived
    assert f"'{WEIGHTS}'" in str(refused.value)
    assert "differs from the one the shard partials rebuild" in str(refused.value)
    # Never replaced, and never certified.
    assert fanout._read(os.path.join(merged, WEIGHTS)) == other
    assert not resume.is_complete(merged)
    assert fanout._staging_entries(root) == []


def test_a_filesystem_without_hard_links_is_given_every_file_and_none_twice(
        tmp_path, monkeypatch):
    root, shards, merged, whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged, WEIGHTS, "fear.json", "substrate.json")
    before = _touched(merged)
    with monkeypatch.context() as patched:
        _arrives_as_it_is_added(patched, merged, "no-such-file", b"",
                                hard_links=False)
        added = sharding.complete_merged_run(NAME, merged, shards, root=root)

    assert added == ["fear.json", WEIGHTS, "substrate.json", "report.json"]
    assert _tree(merged) == whole
    now = _touched(merged)
    assert {relative: now[relative] for relative in before} == before


@pytest.mark.parametrize("was", ["merging", "succeeded"])
@pytest.mark.parametrize("arrives", ["the same bytes", "other bytes"])
def test_a_controller_whose_repair_meets_a_late_file_marks_only_a_whole_run_finished(
        tmp_path, monkeypatch, was, arrives):
    root, shards, parent_id, merged, whole = _recorded(tmp_path, monkeypatch, was)
    _lose(merged, WEIGHTS)
    other = whole[WEIGHTS] + (b"" if arrives == "the same bytes" else b"\n")

    jobs = _controller(tmp_path)
    with monkeypatch.context() as patched:
        arrived = _arrives_as_it_is_added(patched, merged, WEIGHTS, other)
        assert jobs._reconcile_shard_parents() == 1
    assert arrived
    parent = jobs.get(parent_id)

    if arrives == "the same bytes":
        assert parent.status == "succeeded", (parent.status, parent.error)
        assert parent.result["runDirectory"] == merged
        assert parent.result["mergeRepaired"]["added"] == ["report.json"]
        assert _archive(tmp_path, parent) == whole
        return
    # Other bytes: that directory is never marked finished, and nothing
    # read from an archive holds the other writer's weights.
    assert fanout._read(os.path.join(merged, WEIGHTS)) == other
    assert not resume.is_complete(merged)
    if was == "succeeded":
        assert parent.status == "failed"
        assert parent.error.startswith("merge_incomplete: ")
        assert f"'{WEIGHTS}'" in parent.error
        assert "evidenceBundle" not in parent.result
    else:
        # The parts are intact, so the run is merged afresh beside it.
        assert parent.status == "succeeded", (parent.status, parent.error)
        assert parent.result["runDirectory"] != merged
        assert _archive(tmp_path, parent)[WEIGHTS] == whole[WEIGHTS]


@pytest.mark.parametrize("arrives", ["the same bytes", "other bytes"])
def test_a_file_that_arrives_as_the_repair_looks_for_it_is_still_compared(
        tmp_path, monkeypatch, arrives):
    """The repair first holds every file the run has to the rebuilt bytes,
    and then adds what the run lacks. A file that arrived between the
    comparison and the look that decides which of the two it is was counted
    as held, and was never compared (found by a reading of this repair,
    2026-12-18)."""
    root, shards, merged, whole = _merged_study(tmp_path, monkeypatch)
    _lose(merged, WEIGHTS)
    target = os.path.join(merged, WEIGHTS)
    late = whole[WEIGHTS] if arrives == "the same bytes" else whole[WEIGHTS] + b"x"
    real = sharding._refuse_unless_as_rebuilt

    def compared(merged_dir, staging, entry):
        real(merged_dir, staging, entry)
        if entry == WEIGHTS and not os.path.lexists(target):
            # Another writer puts it there once the repair has found
            # nothing to compare.
            with open(target, "wb") as handle:
                handle.write(late)
    monkeypatch.setattr(sharding, "_refuse_unless_as_rebuilt", compared)

    if arrives == "the same bytes":
        added = sharding.complete_merged_run(NAME, merged, shards, root=root)
        assert added == ["report.json"]
        assert _tree(merged) == whole
    else:
        with pytest.raises(sharding.ShardMergeError) as refused:
            sharding.complete_merged_run(NAME, merged, shards, root=root)
        assert WEIGHTS in str(refused.value)
        assert not resume.is_complete(merged)
        assert fanout._read(target) == late
