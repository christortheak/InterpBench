"""An agent promoted from a sweep whose baseline was generated again at a
resume says so.

The sweep marks its recommendation (``sweep_baseline.REGENERATED_KEY``); the
promotion goes ahead, and the mark goes with it: on the agent's record, in the
promotion's notes, and in the log.
"""
from __future__ import annotations

import json

import pytest

import recipe_sweep_workspace as w
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import sweep_baseline

import test_a_resumed_judged_sweep_keeps_its_baseline as resumed

KEY, NOTE = sweep_baseline.REGENERATED_KEY, sweep_baseline.REGENERATED_NOTE_KEY


def _saved(out):
    with open(out["path"], encoding="utf-8") as handle:
        return json.load(handle)["promotion"]


@pytest.mark.parametrize("cell", [None, (2, 0.4), (2, 0.6)],
                         ids=["criterion", "by hand", "another cell by hand"])
def test_the_mark_reaches_the_agent(tmp_path, monkeypatch, cell):
    """A real sweep, parked, resumed without its baseline, and marked."""
    root = str(tmp_path)
    resumed._judge_study(root, "u")
    run_dir, _ = resumed._attempt(root, "u", monkeypatch, resumed.PRIZE, park_after=4)
    resumed._damage(run_dir, "no log")
    resumed._attempt(root, "u", monkeypatch, resumed.YES, run_dir=run_dir)
    block = resumed._json(run_dir, "recommendations.json")["fear"]
    assert block[KEY] == {"cellsBefore": 1, "cellsAfter": 2}
    lines = []
    out = promote_mod.promote("u", "fear", root=root, log=lines.append, cell=cell,
                              override_reason="my own" if cell else None)
    promotion = _saved(out)
    assert promotion["promotedBy"] == ("manualOverride" if cell else "criterion")
    assert promotion[KEY] == block[KEY] and promotion[NOTE] == block[NOTE]
    assert out["notes"] == [block[NOTE]]
    assert any(block[NOTE] in line for line in lines)
    # Handing the same agent back says it again.
    again = promote_mod.promote("u", "fear", root=root, log=w.quiet, cell=cell,
                                override_reason="my own" if cell else None)
    assert again["idempotentReuse"] and again["notes"] == [block[NOTE]]


def test_the_mark_is_all_that_joins(tmp_path, monkeypatch):
    """A guard: without the mark the record has neither key, and nothing else
    differs. (That an unmarked agent is the bytes it always was is
    ``test_a_derived_recipes_agent_is_the_same_bytes_as_before``.)"""
    records = {}
    for case in ("swept", "regenerated"):
        root = str(tmp_path / case)
        with monkeypatch.context() as patch:
            w.build(root, case, patch)
            out = promote_mod.promote("s", "fear", root=root, log=w.quiet)
        records[case] = _saved(out)
        assert ("notes" in out) == (case == "regenerated")
    plain, marked = records["swept"], records["regenerated"]
    assert {key for key in marked if key not in plain} == {KEY, NOTE}
    assert set(plain) == set(marked) - {KEY, NOTE}


def test_a_mark_of_another_shape_is_copied_whole(tmp_path, monkeypatch):
    """What the mark holds is the sweep's to say: no key is expected here."""
    root = str(tmp_path)
    w.build(root, "unrecorded", monkeypatch)
    out = promote_mod.promote("s", "fear", root=root, log=w.quiet)
    promotion = _saved(out)
    assert {key: promotion[key] for key in (KEY, NOTE)} == w.UNRECORDED
    assert promotion[KEY]["countIsLowerBound"] is True
    assert out["notes"] == [w.UNRECORDED[NOTE]]
