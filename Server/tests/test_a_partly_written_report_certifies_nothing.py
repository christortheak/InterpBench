"""A partly written report certifies nothing.

``report.json`` is the last file a merge or a repair gives a run, and a run
that has it is taken for finished. A repair puts it in with a hard link,
which shows the whole file or none. On a filesystem that refuses hard links
the name is created and the bytes are copied into it, so the name is there,
empty and then partial, for as long as the copy takes. A controller killed
in the middle left a run with a report of twelve bytes; the next one found
"a complete merge", adopted it, marked the split run succeeded, packaged
it, and a clean import held a twelve-byte report.

A report is now taken for a run's only where it was verified. A merge that
finds an earlier directory of its own with a report holds the whole of it
to the shards before adopting it. A repair goes on record before it can
write a report, and a report under a repair that never finished is held to
the shards the same way before the run is taken for finished. One that is
not the run's report is never shown as one: the directory is left exactly
as it is (nothing in ``runs/`` is replaced), a split run still merging is
merged afresh beside it, and one already recorded succeeded is failed with
the reason.

The controller here is a real process, killed with SIGKILL at zero bytes,
midway, and after the whole copy and before anything else.
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest

from steerlab_server.experiment import bundles, resume

import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_sharding as fanout
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    NAME, WEIGHTS, _controller, _lose, _tree, _without_archives)

#: A controller's pass in a process of its own. The hard link is refused
#: for the report alone, and the process kills itself at the named point of
#: the copy that follows: no handler runs, nothing is flushed or cleaned up.
_CONTROLLER = textwrap.dedent("""
    import os, shutil, signal, sys
    sys.path.insert(0, {tests!r})
    import test_sharding as fanout
    from steerlab_server.experiment import sharding

    DIES = {dies!r}
    real_link, real_copy = os.link, shutil.copyfileobj

    def link(source, target, **kwargs):
        if os.path.basename(str(target)) == "report.json":
            raise OSError(1, "Operation not permitted")
        return real_link(source, target, **kwargs)

    def die():
        os.kill(os.getpid(), signal.SIGKILL)

    def copy(staged, landing, length=0):
        # The landing file was opened by descriptor; the staged one by path.
        if str(getattr(staged, "name", "")).endswith("report.json"):
            if DIES == "at zero bytes":
                die()
            if DIES == "midway":
                landing.write(staged.read(12))
                landing.flush()
                os.fsync(landing.fileno())
                die()
            real_copy(staged, landing, length)
            landing.flush()
            os.fsync(landing.fileno())
            die()
        return real_copy(staged, landing, length)

    os.link = link
    sharding.shutil.copyfileobj = copy
    from pathlib import Path
    jobs = fanout._manager(Path({store!r}))
    jobs._reconcile_shard_parents()
    print("the pass ended without being killed")
""")


def _killed_controller(tmp_path, dies):
    script = tmp_path / "controller.py"
    script.write_text(_CONTROLLER.format(
        tests=os.path.dirname(os.path.abspath(__file__)), dies=dies,
        store=str(tmp_path)), encoding="utf-8")
    ended = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        env={**os.environ, "STEERLAB_ROOT": str(tmp_path)}, timeout=120)
    assert ended.returncode == -9, (ended.returncode, ended.stdout, ended.stderr)
    assert "without being killed" not in ended.stdout


def _report(merged):
    return fanout._read(os.path.join(merged, "report.json"))


EXPECTED = {"at zero bytes": 0, "midway": 12}


def _but_the_stamp(tree):
    return {relative: payload for relative, payload in tree.items()
            if relative != "config.json"}


def _left_by_the_kill(merged, whole, dies):
    """What the killed repair left: the report's name, with as much of it
    as had been copied."""
    assert resume.is_complete(merged)
    left = _report(merged)
    if dies == "after the whole copy":
        assert left == whole["report.json"]
    else:
        assert len(left) == EXPECTED[dies] and left != whole["report.json"]
        assert whole["report.json"].startswith(left)
    return left


# --- a split run that is still merging ------------------------------------------------

@pytest.mark.parametrize("dies", ["at zero bytes", "midway", "after the whole copy"])
def test_a_merge_does_not_adopt_a_directory_whose_report_is_not_the_runs(
        tmp_path, monkeypatch, dies):
    """The reviewed case: the split run is still ``running``, an earlier
    merge of it left records and no report, and the controller that
    finishes it in place is killed while the report is copied."""
    root, shards, parent, merged, whole = repaired._fanned_out(
        tmp_path, monkeypatch, status="running")
    _lose(merged)
    _killed_controller(tmp_path, dies)
    left = _left_by_the_kill(merged, whole, dies)
    before = repaired._touched(merged)

    jobs = _controller(tmp_path)
    jobs._reconcile_shard_parents()
    after = jobs.get(parent.id)

    # Nothing in the first directory was replaced or removed.
    now = repaired._touched(merged)
    assert {relative: now[relative] for relative in before} == before
    assert after.status == "succeeded", (after.status, after.error)
    taken = after.result["runDirectory"]
    # The run the record names has the run's report, whole.
    assert _report(taken) == whole["report.json"]
    # Everything a merge writes, the same bytes; its own stamp names the
    # directory it is in and when it was made.
    assert _but_the_stamp(_without_archives(_tree(taken))) == _but_the_stamp(whole)
    if dies == "after the whole copy":
        # The report was whole and is the run's: that directory is adopted.
        assert taken == merged
    else:
        # A torn report is never shown as complete: the directory is left
        # as it is, and the run is merged afresh beside it.
        assert taken != merged and _report(merged) == left
        assert any("left exactly as it is" in line for line in after.all_logs())
    # And the archive a researcher imports holds that report.
    evidence = after.result["evidenceBundle"]
    apart = tmp_path / "read-apart"
    apart.mkdir()
    bundles.import_bundle(evidence["bundlePath"], target_root=str(apart),
                          expected_sha256=evidence["bundleSha256"])
    imported = _tree(str(apart / "runs" / os.path.basename(taken)))
    assert imported["report.json"] == whole["report.json"]
    assert json.loads(imported["report.json"])


def test_a_complete_merge_nobody_recorded_is_still_adopted(tmp_path, monkeypatch):
    """The case adoption is for: the merge finished (its directory was
    renamed into place whole) and the controller stopped before recording
    it. It is held to the shards, found whole, and taken; nothing is merged
    twice."""
    root, shards, parent, merged, whole = repaired._fanned_out(
        tmp_path, monkeypatch, status="running")
    before = repaired._touched(merged)
    jobs = _controller(tmp_path)
    jobs._reconcile_shard_parents()
    after = jobs.get(parent.id)
    assert after.status == "succeeded" and after.result["runDirectory"] == merged
    now = repaired._touched(merged)
    assert {relative: now[relative] for relative in before} == before
    assert [entry for entry in os.listdir(os.path.dirname(merged))
            if entry.endswith("-run") and not entry.startswith(".")] == [
                os.path.basename(merged)]


# --- a split run already recorded succeeded --------------------------------------------

def _succeeded_and_lost_its_report(tmp_path, monkeypatch):
    root, shards, parent, merged, whole = repaired._fanned_out(
        tmp_path, monkeypatch, status="succeeded")
    os.unlink(os.path.join(merged, WEIGHTS))
    stale = bundles.package_evidence(merged)
    parent.result = {**parent.result, "runDirectory": merged,
                     "evidenceBundle": stale}
    parent.finished_at = 1.0
    _controller(tmp_path).store.update(parent)
    _lose(merged)
    return parent, merged, whole, stale


@pytest.mark.parametrize("dies", ["at zero bytes", "midway"])
def test_a_torn_report_under_a_succeeded_run_is_not_taken_for_its_report(
        tmp_path, monkeypatch, dies):
    parent, merged, whole, stale = _succeeded_and_lost_its_report(
        tmp_path, monkeypatch)
    _killed_controller(tmp_path, dies)
    left = _left_by_the_kill(merged, whole, dies)
    # The repair was on record before it could write a report.
    stored = _controller(tmp_path).get(parent.id)
    assert "repairedAt" not in stored.result["mergeRepaired"]

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    after = jobs.get(parent.id)

    # Not shown as complete: the run cannot be finished in place (nothing
    # in it is replaced), and the record says so.
    assert _report(merged) == left
    assert after.status == "failed"
    assert after.error.startswith("merge_incomplete")
    assert "interrupted repair" in after.error
    # No archive was made of it, and none is offered as corrected.
    assert [entry for entry in os.listdir(merged)
            if entry.endswith(".evidence-bundle.tar.gz")] == [
                os.path.basename(stale["bundlePath"])]
    assert "evidenceChecked" not in after.result["mergeRepaired"]
    assert _controller(tmp_path)._reconcile_shard_parents() == 0


def test_a_whole_report_under_an_unfinished_repair_is_verified_and_then_taken(
        tmp_path, monkeypatch):
    parent, merged, whole, stale = _succeeded_and_lost_its_report(
        tmp_path, monkeypatch)
    _killed_controller(tmp_path, "after the whole copy")
    _left_by_the_kill(merged, whole, "after the whole copy")

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    after = jobs.get(parent.id)

    assert after.status == "succeeded" and after.error is None
    assert _without_archives(_tree(merged)) == whole
    stamp = after.result["mergeRepaired"]
    assert stamp["repairedAt"] and stamp["resumedAfterInterruption"] is True
    assert stamp["evidenceChecked"]["outcome"] == "corrected"
    corrected = after.result["evidenceBundle"]
    assert corrected["bundlePath"] != stale["bundlePath"]
    apart = tmp_path / "read-apart"
    apart.mkdir()
    bundles.import_bundle(corrected["bundlePath"], target_root=str(apart),
                          expected_sha256=corrected["bundleSha256"])
    assert _tree(str(apart / "runs" / os.path.basename(merged))) == whole
    assert _controller(tmp_path)._reconcile_shard_parents() == 0
