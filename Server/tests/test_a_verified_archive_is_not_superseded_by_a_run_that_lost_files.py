"""A verified archive is not superseded by a run that lost files.

A completed pipeline had a verified archive that held its analysis table.
The table was then removed from the working directory, or its one effect
changed from 1 to 555, and the ordinary packaging request was made. Every
caller decided "is this archive the run's evidence" by comparing it with
the directory as it was at that moment, so the archive that held the table
looked wrong. A new archive of the damaged directory was published, marked
complete, and named by the record, and the better archive was left behind
as superseded. Both imported cleanly: an importer verifies every byte an
archive lists, and cannot know that a table should also have been listed.
The same happened when the continuation's archive was first taken onto the
split run's record, when the ledger stopped naming a completed stage's
directory, and when a repair made a corrected archive of a pipeline whose
later stage had lost its report (a fourth review of the controller,
2026-12-19, D1).

What was last verified as a run's evidence is now kept, member by member,
outside the run. A directory that no longer holds all of it publishes
nothing. Where an archive on disk still holds all of it, that archive stays
the run's evidence, under the same path and digest, and the record says
which files the directory lost or changed (``discrepancy``). Where none
does, the record names no archive and names the files. A directory that
only gained files (a table its stage wrote late) still gets its corrected
archive.

Each case imports the first receipt and the receipt offered afterwards into
workspaces of their own, by their recorded digests, and compares what
landed: a ready flag and an import that verifies say nothing about a table
that is not listed.
"""
import json
import os
import shutil

import pytest

from steerlab_server.api import housekeeping

import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_a_superseded_archive_is_offered_nowhere as offered
import test_one_publication_rule_for_a_runs_archive as rule
import test_sharding as fanout
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    _controller, _tree)

TABLE = os.path.join("tables", "effects.csv")
CHANGED = b"condition,effect\na,555\n"


def _analysis(merged):
    """The analysis stage's run directory, beside the merged run."""
    stamp = os.path.basename(merged).split("-exp-")[0]
    return os.path.join(os.path.dirname(merged), f"{stamp}-exp-pipewhole-analyze")


def _effect(runs, later):
    """The effect the analysis table reports in a clean import (``runs``,
    by run id), or None where the import has no table."""
    table = runs.get(os.path.basename(later), {}).get(TABLE)
    return None if table is None else table.decode().splitlines()[1].split(",")[1]


def _pair(reference):
    return reference["bundlePath"], reference["bundleSha256"]


def _offer(job):
    """The archive a record offers as its run's evidence, or None."""
    reference = (job.result or {}).get("evidenceBundle")
    return dict(reference) if isinstance(reference, dict) else None


def _offered_from(jobs, root, directory):
    """The archives housekeeping offers out of one run directory, by name."""
    there = os.path.realpath(directory)
    return sorted(os.path.basename(one["path"])
                  for one in housekeeping.scan_evidence_bundles(
                      jobs=jobs, roots=offered._roots(root))
                  if os.path.dirname(one["path"]) == there)


def _listed_archives(monkeypatch, jobs, root, directory):
    """What the run listing says of one run directory's archives: the one
    it names as the evidence, and every archive among its files."""
    listed = rule._listed(rule._client(monkeypatch, root, jobs),
                          os.path.basename(directory))
    return listed["evidenceBundle"], [name for name in listed["files"]
                                      if name.endswith(rule.SUFFIX)]


def _names_the_table(files, later):
    return any(name.endswith(f"{os.path.basename(later)}/tables/effects.csv")
               for name in files)


# --- the damage, as the review did it ---------------------------------------------------

def _edit_ledger(pipeline, change):
    path = os.path.join(pipeline, "pipeline.json")
    with open(path, encoding="utf-8") as handle:
        ledger = json.load(handle)
    change(ledger)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(ledger, handle, indent=2, sort_keys=True)


def _table_removed(pipeline, later):
    os.unlink(os.path.join(later, TABLE))


def _effect_changed(pipeline, later):
    with open(os.path.join(later, TABLE), "wb") as handle:
        handle.write(CHANGED)


def _path_dropped(pipeline, later):
    """The stage still reads completed, and names no directory."""
    _edit_ledger(pipeline, lambda ledger: ledger["stageResults"]["analyze"].pop(
        "runDirectory"))


def _directory_removed(pipeline, later):
    """The ledger still names the stage's directory, which is gone."""
    shutil.rmtree(later)


def _report_removed(pipeline, later):
    os.unlink(os.path.join(later, "report.json"))


def _directory_emptied(pipeline, later):
    for entry in os.listdir(later):
        path = os.path.join(later, entry)
        shutil.rmtree(path) if os.path.isdir(path) else os.unlink(path)


def _stage_dropped(pipeline, later):
    """An otherwise valid ledger that no longer declares the stage."""
    def drop(ledger):
        ledger["stages"].remove("analyze")
        del ledger["stageResults"]["analyze"]
    _edit_ledger(pipeline, drop)


def _as_left(*directories):
    """Every file of the directories that are there, with its bytes."""
    return {one: _tree(one) for one in directories if os.path.isdir(one)}


# --- nothing changed: the control ---------------------------------------------------------

def test_two_requests_for_an_unchanged_pipeline_answer_the_first_receipt(
        tmp_path, monkeypatch):
    jobs, parent_id, merged, pipeline, whole, made = rule._a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="whole")
    later = _analysis(merged)
    jobs._reconcile_shard_parents()
    client = rule._client(monkeypatch, str(tmp_path), jobs)
    answers = []

    def ask():
        answer = client.post("/api/bundles/evidence", json={
            "runDirectory": os.path.basename(pipeline)})
        assert answer.status_code == 200, answer.text
        answers.append(answer.json())
        return answers[-1]
    rule._asked_twice(ask, made, pipeline)

    # Both copies, each imported apart by its own digest, hold the table.
    original = archives._pipeline_import(tmp_path, made, "the-original")
    answered = archives._pipeline_import(tmp_path, answers[-1], "what-was-answered")
    assert _effect(original, later) == _effect(answered, later) == "1"
    assert answered == original
    assert _pair(jobs.get(parent_id).result["evidenceBundle"]) == _pair(made)
    assert archives._archives(pipeline) == [os.path.basename(made["bundlePath"])]


# --- lost or changed before the split run's record takes the archive ---------------------

@pytest.mark.parametrize("change, names_the_ledger", [
    (_table_removed, False),
    (_effect_changed, False),
    (_path_dropped, True),
    (_directory_removed, True),
], ids=["the table is removed", "the effect is changed to 555",
        "the ledger no longer names the stage's directory",
        "the stage's directory is removed"])
def test_a_stage_lost_before_the_record_takes_the_archive_stays_in_the_evidence(
        tmp_path, monkeypatch, change, names_the_ledger):
    """The continuation's own job archived the whole pipeline, table and
    all. Before the split run's record takes that archive, the directory
    loses or changes what the archive holds. The record used to name a new
    archive of the directory as it was then, ready and complete, without
    the table (or without the whole analysis run, or with another effect)."""
    jobs, parent_id, merged, pipeline, whole, made = rule._a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="whole")
    later = _analysis(merged)
    three = sorted(os.path.basename(one) for one in (merged, pipeline, later))
    before = archives._kept(made["bundlePath"])
    change(pipeline, later)
    left = _as_left(merged, later)
    ledger = fanout._read(os.path.join(pipeline, "pipeline.json"))

    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)

    assert parent.status == "succeeded", parent.error
    named = _offer(parent)
    assert named is not None, parent.result.get("evidenceReadiness")
    # The first receipt and the one the record offers, each imported apart.
    original = archives._pipeline_import(tmp_path, made, "the-original")
    now = archives._pipeline_import(tmp_path, named, "what-the-job-offers")
    assert sorted(original) == three and _effect(original, later) == "1"
    assert sorted(now) == three
    assert _effect(now, later) == "1"
    assert now == original
    # It is the continuation's own archive, as it was, and no other is made.
    assert _pair(named) == _pair(made)
    assert archives._archives(pipeline) == [os.path.basename(made["bundlePath"])]
    assert archives._kept(made["bundlePath"]) == before
    assert fanout._staging_entries(str(tmp_path)) == []
    # The record says what the directory no longer holds.
    said = parent.result["evidenceReadiness"]
    assert said["state"] == "ready" and _pair(said) == _pair(made)
    affected = said["discrepancy"]["affectedFiles"]
    assert any(os.path.basename(later) in name for name in affected), affected
    if change in (_table_removed, _effect_changed):
        assert _names_the_table(affected, later), affected
    if names_the_ledger:
        assert "pipeline.json" in affected
    assert "supersededEvidenceBundles" not in parent.result
    # Nothing in the runs was put back, rewritten, or removed by the check.
    assert _as_left(merged, later) == left
    assert fanout._read(os.path.join(pipeline, "pipeline.json")) == ledger
    # The continuation's record is as its job wrote it.
    continuation = jobs.get(parent.requested_resources["continuationJob"])
    assert _pair(continuation.result["evidenceBundle"]) == _pair(made)
    # Every listing offers that one archive.
    root = str(tmp_path)
    assert _offered_from(jobs, root, pipeline) == [
        os.path.basename(made["bundlePath"])]
    assert _listed_archives(monkeypatch, jobs, root, pipeline) == (
        os.path.basename(made["bundlePath"]),
        [os.path.basename(made["bundlePath"])])

    # A controller that starts again decides the same.
    again = _controller(tmp_path)
    again._reconcile_shard_parents()
    record = again.get(parent_id).result
    assert _pair(record["evidenceBundle"]) == _pair(made)
    assert record["evidenceReadiness"]["state"] == "ready"
    assert sorted(record["evidenceReadiness"]["discrepancy"][
        "affectedFiles"]) == sorted(affected)
    assert archives._archives(pipeline) == [os.path.basename(made["bundlePath"])]
    assert _effect(archives._pipeline_import(
        tmp_path, record["evidenceBundle"], "after-a-restart"), later) == "1"


# --- lost or changed after it, and then asked for ----------------------------------------

@pytest.mark.parametrize("by", ["http", "command"])
@pytest.mark.parametrize("change, effect_then", [
    (_table_removed, None), (_effect_changed, "555")],
    ids=["the table is removed", "the effect is changed to 555"])
def test_a_table_removed_or_changed_after_the_archive_was_verified_is_not_in_a_new_one(
        tmp_path, monkeypatch, capsys, change, effect_then, by):
    """The reviewed case. The record names the verified archive; the table
    is then removed, or its effect set to 555, and the ordinary request is
    made. It was answered 200 with a new archive of the directory, the
    record followed it as ready, and the archive with the table (effect 1)
    was listed as superseded."""
    jobs, parent_id, merged, pipeline, whole, made = rule._a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="whole")
    later = _analysis(merged)
    root, name = str(tmp_path), os.path.basename(made["bundlePath"])
    jobs._reconcile_shard_parents()
    assert _pair(jobs.get(parent_id).result["evidenceBundle"]) == _pair(made)
    before = archives._kept(made["bundlePath"])
    change(pipeline, later)
    left = _as_left(pipeline, merged, later)

    if by == "http":
        answer = rule._client(monkeypatch, root, jobs).post(
            "/api/bundles/evidence",
            json={"runDirectory": os.path.basename(pipeline)})
        assert answer.status_code == 200, answer.text
        received = answer.json()
    else:
        code, out = rule._command(tmp_path, monkeypatch, capsys, pipeline)
        assert code == 0, out
        received = json.loads(out)

    # The first receipt and the one answered, each imported apart.
    original = archives._pipeline_import(tmp_path, made, "the-original")
    answered = archives._pipeline_import(tmp_path, received, "what-was-answered")
    assert _effect(original, later) == "1"
    assert _effect(answered, later) == "1", (
        f"the archive answered reports the effect {_effect(answered, later)!r}, "
        f"as the directory does now ({effect_then!r})")
    assert answered == original
    assert _pair(received) == _pair(made) and received["reused"] is True
    assert _names_the_table(received["discrepancy"]["affectedFiles"], later)
    assert archives._archives(pipeline) == [name]

    # A pass, and a controller that starts again: the record names the
    # first archive, and says what the directory lost or changed.
    jobs._reconcile_shard_parents()
    again = _controller(tmp_path)
    again._reconcile_shard_parents()
    record = again.get(parent_id).result
    assert _pair(record["evidenceBundle"]) == _pair(made)
    by_record = archives._pipeline_import(
        tmp_path, record["evidenceBundle"], "by-the-record")
    assert _effect(by_record, later) == "1" and by_record == original
    said = record["evidenceReadiness"]
    assert said["state"] == "ready" and _pair(said) == _pair(made)
    assert _names_the_table(said["discrepancy"]["affectedFiles"], later)
    assert "supersededEvidenceBundles" not in record
    # One archive, as it was, and the only one any listing offers.
    assert archives._archives(pipeline) == [name]
    assert archives._kept(made["bundlePath"]) == before
    assert _offered_from(again, root, pipeline) == [name]
    assert housekeeping.scan_superseded_evidence_bundles(
        roots=offered._roots(root)) == []
    assert _listed_archives(monkeypatch, again, root, pipeline) == (name, [name])
    # The directory is as it was left: the check restores nothing.
    assert _as_left(pipeline, merged, later) == left


# --- a table the stage wrote late is still gained: the positive control -------------------

def test_a_table_written_after_the_archive_was_made_is_gained_by_a_corrected_one(
        tmp_path, monkeypatch):
    """The other direction, which stays as it was: the continuation's
    archive was made before the stage wrote its table. Nothing it holds was
    lost or changed, so a corrected archive is published with the table."""
    jobs, parent_id, merged, pipeline, whole, made = rule._a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="early")
    later = _analysis(merged)
    before = archives._kept(made["bundlePath"])

    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)

    assert parent.status == "succeeded", parent.error
    named = parent.result["evidenceBundle"]
    original = archives._pipeline_import(tmp_path, made, "the-original")
    now = archives._pipeline_import(tmp_path, named, "what-the-job-offers")
    assert _effect(original, later) is None
    assert _effect(now, later) == "1"
    # Everything the first archive held is in the corrected one, unchanged.
    assert sorted(now) == sorted(original)
    for run, files in original.items():
        assert {relative: now[run][relative] for relative in files} == files
    assert named["bundlePath"] != made["bundlePath"]
    said = parent.result["evidenceReadiness"]
    assert said["state"] == "ready" and "discrepancy" not in said
    assert [one["bundlePath"] for one in parent.result[
        "supersededEvidenceBundles"]] == [made["bundlePath"]]
    assert archives._kept(made["bundlePath"]) == before
    assert archives._archives(pipeline) == sorted(
        os.path.basename(one["bundlePath"]) for one in (made, named))

    again = _controller(tmp_path)
    again._reconcile_shard_parents()
    assert _pair(again.get(parent_id).result["evidenceBundle"]) == _pair(named)
    assert len(archives._archives(pipeline)) == 2


# --- a repair's corrected archive, of a pipeline whose later stage lost files -------------

@pytest.mark.parametrize("change, state, names_the_ledger", [
    (_report_removed, "incomplete", False),
    (_directory_emptied, "incomplete", False),
    # A completed stage that names no directory makes no archive on any
    # word: the ledger is put back first, so this is not a person's call.
    (_path_dropped, "incomplete", True),
    (_stage_dropped, "unconfirmed", True),
], ids=["the later report is removed", "the later directory is emptied",
        "the ledger no longer names the later directory",
        "the ledger no longer declares the later stage"])
def test_a_repair_does_not_correct_an_archive_with_one_that_lost_a_later_stage(
        tmp_path, monkeypatch, change, state, names_the_ledger):
    """The record names an archive made while the merged run lacked its
    weights, which does hold the later stage. The later stage then loses
    its report, or everything, or the ledger stops naming it. The repair
    puts the merged run's files back, and used to publish a "corrected"
    archive of what was there: the later report gone, or two directories
    where the first archive imports three, marked complete."""
    parent, merged, pipeline, whole, stale, later = rule._stale_pipeline(
        tmp_path, monkeypatch, later_stage=True)
    three = sorted(os.path.basename(one) for one in (merged, pipeline, later))
    later_id, held = os.path.basename(later), _tree(later)
    before = archives._kept(stale["bundlePath"])
    change(pipeline, later)
    left = _as_left(later)
    ledger = fanout._read(os.path.join(pipeline, "pipeline.json"))

    jobs = _controller(tmp_path)
    jobs._reconcile_shard_parents()
    after = jobs.get(parent.id)

    # How the run ended stands, and the merged run is repaired from its parts.
    assert after.status == "succeeded", after.error
    assert _tree(merged) == whole
    # The first receipt, and whatever the record offers now, imported apart.
    original = archives._pipeline_import(tmp_path, stale, "the-original")
    assert sorted(original) == three and original[later_id] == held
    offer = _offer(after)
    now = None if offer is None else archives._pipeline_import(
        tmp_path, offer, "what-the-job-offers")
    assert now is None or now.get(later_id) == held, (
        f"the record offers an archive of {sorted(now)} whose later stage "
        f"holds {sorted(now.get(later_id, {}))}; the first archive holds "
        f"{sorted(held)} for it")
    # Nothing is offered, and nothing was published.
    assert offer is None
    assert archives._archives(pipeline) == [os.path.basename(stale["bundlePath"])]
    assert archives._kept(stale["bundlePath"]) == before
    assert fanout._staging_entries(str(tmp_path)) == []
    said = after.result["evidenceReadiness"]
    assert said["state"] == state
    assert any(later_id in name for name in said["affectedFiles"]), said[
        "affectedFiles"]
    if names_the_ledger:
        assert "pipeline.json" in said["affectedFiles"]
    assert [one["bundlePath"] for one in said["withheld"]] == [stale["bundlePath"]]
    # The later stage and the ledger are as they were left.
    assert _as_left(later) == left
    assert fanout._read(os.path.join(pipeline, "pipeline.json")) == ledger
    root = str(tmp_path)
    assert _offered_from(jobs, root, pipeline) == []
    assert _listed_archives(monkeypatch, jobs, root, pipeline) == (None, [])

    # A controller that starts again publishes nothing either.
    again = _controller(tmp_path)
    again._reconcile_shard_parents()
    record = again.get(parent.id).result
    assert "evidenceBundle" not in record
    assert record["evidenceReadiness"]["state"] == state
    assert archives._archives(pipeline) == [os.path.basename(stale["bundlePath"])]
    assert _offered_from(again, root, pipeline) == []
