"""Which run of a study is read when none is named.

Review finding (December 2026): two standard requests for a study's newest
completed run read different runs. The run writer
(``paths.make_unique_run_directory``) names a folder ``<stamp>-exp-<study>-run``
and adds ``-2``, ``-3``, … when that name is taken in the same millisecond. An
analysis admitted only the plain name, an export admitted the numbered ones
too, and both sorted the names as text, so ``-run-10`` stood below ``-run-2``.
These tests hold the repair:

* one rule finds a study's runs and orders them, newest first by stamp and
  then by the number as a number (``source_snapshot.newest_first``,
  ``source_snapshot.study_runs``), and the analysis, its fallback, and the
  export all use it, against the hand-authored cross-engine contract (the
  Swift suite reads the same fixture);
* the reviewer's reproduction: with the clock held, two runs of one study are
  made, and a default analysis and a default export read the same one and
  give the same effect;
* the one difference that is kept is declared: a results export admits a
  panel run made by the Mac engine (``…-multi-agent-run``), and an analysis
  with no run named does not;
* with no completed run, an analysis still falls back to the newest run that
  holds records and says so, and an export still refuses and names that run.

All data is synthetic; the selectors, the analysis, and the export are the
real ones. No model runs.
"""

import csv
import datetime
import json
import os
import random

import pytest

from steerlab_server.client import results_export
from steerlab_server.experiment import (paths, run_artifacts, run_status,
                                        source_snapshot, tasks)
from test_results_export import STUDY, _write_run
from test_source_snapshot import FOUR_ITEMS, _records, _study, _word_count_effect

FIXTURE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "Tests", "Fixtures", "cross-engine", "run-selection.json")


def _fixture():
    with open(FIXTURE, encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture
def root(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.delenv("STEERLAB_ROOT", raising=False)
    monkeypatch.delenv("STEERLAB_RUN_ROOT", raising=False)
    return workspace


def _write(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(value if isinstance(value, str) else json.dumps(value))


def _make(root, run):
    """One run folder of a fixture case, in the state the fixture names
    (its ``states`` says what each one holds)."""
    directory = os.path.join(str(root), "runs", run["name"])
    _write(os.path.join(directory, "experiment.json"), {"name": run["study"]})
    if run["state"] == "noRecords":
        return directory
    assert run["state"] in ("completed", "failed"), run["state"]
    _write(os.path.join(directory, "generations.jsonl"), '{"condition": "baseline"}\n')
    _write(os.path.join(directory, "report.json"), {})
    if run["state"] == "failed":
        _write(os.path.join(directory, run_status.STATUS_FILENAME),
               {"status": "failed", "error": "boom"})
    return directory


def _default_analysis_source(root, study):
    chosen = source_snapshot.choose_source(study, str(root), None, log=lambda _: None)
    return os.path.basename(chosen) if chosen else None


# --- the shared contract -------------------------------------------------------


@pytest.mark.parametrize("case", _fixture()["order"], ids=lambda case: case["label"])
def test_the_order_of_a_studys_runs_matches_the_cross_engine_contract(case):
    """Whatever order the folder is listed in, and with the names of other
    stages beside them, which are not runs."""
    study = _fixture()["study"]
    names = list(case["newestFirst"]) + [
        f"20261004T000000000-exp-{study}-analyze",
        f"20261004T000000000-exp-{study}-run-shard1of4",
        "20261004T000000000-exp-other-run-99"]
    for seed in range(5):
        random.Random(seed).shuffle(names)
        assert source_snapshot.newest_first(names, study) == case["newestFirst"]


def test_the_kinds_of_run_each_reader_admits_are_the_ones_the_contract_declares():
    """A panel run made by the Mac engine is exported and is not analyzed by
    default. Both lists are declared in one place, so changing either is a
    decision, never a side effect of a pattern."""
    kinds = _fixture()["kinds"]
    assert source_snapshot.ORDINARY_RUN == kinds["ordinary"] == "run"
    assert source_snapshot.MAC_PANEL_RUN == kinds["macPanel"] == "multi-agent-run"
    assert list(source_snapshot.RUN_KINDS_ANALYZED) == kinds["analyzed"]
    assert list(source_snapshot.RUN_KINDS_EXPORTED) == kinds["exported"]


@pytest.mark.parametrize("case", _fixture()["cases"], ids=lambda case: case["label"])
def test_the_run_each_reader_chooses_matches_the_cross_engine_contract(case, root):
    study = _fixture()["study"]
    _write(os.path.join(str(root), "experiments", study, "experiment.json"), {"name": study})
    for run in case["runs"]:
        _make(root, run)
    expected = case["expected"]

    assert _default_analysis_source(root, study) == expected["analysis"]

    if expected["export"] is not None:
        assert results_export.selected_run(str(root), study)[1] == expected["export"]
        return
    with pytest.raises(results_export.ResultsExportRefusal) as refusal:
        results_export.selected_run(str(root), study)
    assert refusal.value.code == results_export.NO_COMPLETED_RUN_CODE
    named = expected["exportRefusalNames"]
    assert f"{named} is marked failed." in refusal.value.reason
    assert refusal.value.repair_action.endswith(
        f" To export that run as it stands, steerlab results export {study} "
        f"--run runs/{named}.")


@pytest.mark.parametrize("case", _fixture()["cases"], ids=lambda case: case["label"])
def test_every_reader_of_the_newest_run_uses_the_one_rule(case, root):
    """The newest completed run, the newest run with records (the fallback,
    and what an evaluation reads), and the export's list are one discovery
    and one order: each is the first of ``study_runs`` that qualifies."""
    study = _fixture()["study"]
    for run in case["runs"]:
        _make(root, run)
    state = {run["name"]: run["state"] for run in case["runs"]}
    runs_root = os.path.join(str(root), "runs")

    analyzed = source_snapshot.study_runs(study, runs_root)
    completed = [name for name in analyzed if state[name] == "completed"]
    holding = [name for name in analyzed if state[name] != "noRecords"]
    assert source_snapshot.latest_completed_run(study, str(root)) == (
        os.path.join(runs_root, completed[0]) if completed else None)
    assert run_artifacts.latest_run(study, str(root)) == (
        os.path.join(runs_root, holding[0]) if holding else None)

    exported = source_snapshot.study_runs(
        study, runs_root, source_snapshot.RUN_KINDS_EXPORTED)
    done, stopped, unfinished = results_export._study_runs(str(root), study)
    assert done == [name for name in exported if state[name] == "completed"]
    assert [name for name, _ in stopped] == [
        name for name in exported if state[name] == "failed"]
    assert unfinished == [name for name in exported if state[name] == "noRecords"]
    # An analysis admits no kind of run an export does not.
    assert set(analyzed) <= set(exported)


# --- the reviewer's reproduction -----------------------------------------------


def _two_runs_in_one_millisecond(root, monkeypatch):
    """Two run folders of the study made by the real writer with the clock
    held: the plain name, then its numbered sibling."""
    held = datetime.datetime(2026, 10, 4, 0, 0, 0, 0, tzinfo=datetime.timezone.utc)

    class HeldClock(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return held

    with monkeypatch.context() as patched:
        patched.setattr(paths, "datetime", HeldClock)
        first = paths.make_unique_run_directory(f"exp-{STUDY}-run", str(root))
        second = paths.make_unique_run_directory(f"exp-{STUDY}-run", str(root))
    plain = f"20261004T000000000-exp-{STUDY}-run"
    assert (os.path.basename(first), os.path.basename(second)) == (plain, plain + "-2")
    return os.path.basename(first), os.path.basename(second)


def _exported_word_count_effect(exported):
    with open(os.path.join(exported["exportDirectory"], "effects.csv"), encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["outcome"] == "wordCount"]
    assert len(rows) == 1
    return float(rows[0]["estimate"]), int(rows[0]["n_pairs"])


def test_two_runs_made_in_one_millisecond_are_read_as_one_run_by_analysis_and_export(
        root, monkeypatch):
    """Both runs completed, with different records: 3 over four pairs in the
    first, 6 over two pairs in the second. A default analysis and a default
    export read the second, the newer, and state the same effect."""
    manifest, manifest_hash = _study(root)
    first, second = _two_runs_in_one_millisecond(root, monkeypatch)
    _write_run(root, manifest, _records(manifest_hash, FOUR_ITEMS), name=first)
    _write_run(root, manifest, _records(manifest_hash, [("item-1", 6), ("item-2", 6)]),
               name=second)

    analysis = tasks.analyze(STUDY, root=str(root), log=lambda _: None)
    with open(os.path.join(analysis, "source-run.txt"), encoding="utf-8") as handle:
        analyzed = os.path.basename(handle.read().strip())
    exported = results_export.export_results(str(root), STUDY)

    assert analyzed == second
    assert exported["run"] == "runs/" + second
    assert exported["run"] == "runs/" + analyzed
    assert exported["analysis"] == "runs/" + os.path.basename(analysis)
    assert _word_count_effect(analysis) == (6.0, 2)
    assert _exported_word_count_effect(exported) == _word_count_effect(analysis)
    # The results page and the choice check choose the run the same way.
    assert results_export.selected_run(str(root), STUDY)[1] == second


def test_when_only_the_numbered_run_completed_both_readers_read_it(root, monkeypatch):
    """The first folder of the millisecond is a run that stopped without a
    report; its numbered sibling completed."""
    manifest, manifest_hash = _study(root)
    first, second = _two_runs_in_one_millisecond(root, monkeypatch)
    _write_run(root, manifest, _records(manifest_hash, [("item-1", 6), ("item-2", 6)]),
               name=first, complete=False)
    _write_run(root, manifest, _records(manifest_hash, FOUR_ITEMS), name=second)

    said = []
    analysis = tasks.analyze(STUDY, root=str(root), log=said.append)
    assert not [line for line in said if line.startswith("WARNING: source run")]
    assert _word_count_effect(analysis) == (3.0, 4)
    exported = results_export.export_results(str(root), STUDY)
    assert exported["run"] == "runs/" + second
    assert _exported_word_count_effect(exported) == (3.0, 4)


# --- with no completed run, the difference that is kept -------------------------


def test_with_no_completed_run_an_analysis_reads_the_newest_numbered_run_and_an_export_refuses(
        root, monkeypatch):
    """Neither run completed. An analysis falls back to the newest run that
    holds records, by number, and warns; a default export refuses and names
    the command that exports that run as it stands."""
    manifest, manifest_hash = _study(root)
    first, second = _two_runs_in_one_millisecond(root, monkeypatch)
    for name in (first, second):
        directory = _write_run(
            root, manifest, _records(manifest_hash, [("item-1", 6), ("item-2", 6)]), name=name)
        run_status.RunStatus(directory, stage="run", experiment=STUDY).fail(
            RuntimeError("the node went away"))

    said = []
    analysis = tasks.analyze(STUDY, root=str(root), log=said.append)
    with open(os.path.join(analysis, "source-run.txt"), encoding="utf-8") as handle:
        assert os.path.basename(handle.read().strip()) == second
    assert [line for line in said if line.startswith(f"WARNING: source run '{second}'")
            and "marked failed" in line and "no run of" in line]

    with pytest.raises(results_export.ResultsExportRefusal) as refusal:
        results_export.export_results(str(root), STUDY)
    assert refusal.value.code == results_export.NO_COMPLETED_RUN_CODE
    assert refusal.value.reason.endswith(
        "2 runs of it wrote their reports and are not completed runs: the newest, "
        f"{second}, is marked failed.")
    assert refusal.value.repair_action.endswith(
        f" To export that run as it stands, steerlab results export {STUDY} "
        f"--run runs/{second}.")


def test_a_run_folder_that_names_another_study_is_not_read_for_this_one(root):
    """A folder is a study's run by its name and, where its own files name a
    study, by that too (``config.json``'s ``experiment``, else
    ``experiment.json``'s ``name``). One with neither file is taken by its
    name, as before."""
    runs_root = os.path.join(str(root), "runs")
    mine = _make(root, {"name": "20261004T000000000-exp-tone-run", "study": "tone",
                        "state": "completed"})
    other = _make(root, {"name": "20261005T000000000-exp-warm-exp-tone-run",
                         "study": "warm-exp-tone", "state": "completed"})
    assert source_snapshot.run_study(mine) == "tone"
    assert source_snapshot.run_study(other) == "warm-exp-tone"
    assert source_snapshot.study_runs("tone", runs_root) == [os.path.basename(mine)]
    assert source_snapshot.study_runs("warm-exp-tone", runs_root) == [os.path.basename(other)]

    # config.json speaks before experiment.json.
    _write(os.path.join(other, "config.json"), {"experiment": "tone"})
    assert source_snapshot.run_study(other) == "tone"
    assert source_snapshot.study_runs("tone", runs_root) == [
        os.path.basename(other), os.path.basename(mine)]

    # A folder that names no study is read by its name alone.
    bare = os.path.join(runs_root, "20261006T000000000-exp-tone-run")
    _write(os.path.join(bare, "generations.jsonl"), "{}\n")
    assert source_snapshot.run_study(bare) is None
    assert source_snapshot.study_runs("tone", runs_root)[0] == os.path.basename(bare)
    # A file with a run's name is not a run.
    _write(os.path.join(runs_root, "20261007T000000000-exp-tone-run"), "not a folder")
    assert source_snapshot.study_runs("tone", runs_root)[0] == os.path.basename(bare)
