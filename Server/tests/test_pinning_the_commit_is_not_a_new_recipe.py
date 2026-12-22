"""Pinning the commit a sweep ran on is not a change of recipe.

A study swept at revision ``main`` runs on the commit ``main`` is that day, and
its vector records it. Pinning that commit afterwards, as freeze asks, was
read as another recipe, so promotion and freeze refused the study's own sweep.
The vector the sweep kept now decides (``recipe_since_sweep.compare``); every
spelling is a shared case of ``recipe-since-sweep.json``, and here the real
promotion and freeze are asked.
"""
from __future__ import annotations

import pytest

import recipe_sweep_workspace as w
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment.manifest_errors import ExperimentStoreError

from test_a_held_sweep_recommendation_is_not_used_automatically import (
    _pin_task_prompts, _validated)

COMMIT, OTHER = w.REVISION, "b" * 40


def _pinned_after(tmp_path, monkeypatch, then, now):
    root = str(tmp_path)
    w.patched(monkeypatch)
    w.study(root, "s", then)
    _pin_task_prompts(root, "s")
    run = w.sweep(root, "s")
    w.pin_revision(root, "s", now)
    _validated(root, "s")
    return root, run


def _promote(root):
    return promote_mod.promote("s", "fear", root=root, log=w.quiet)


@pytest.mark.parametrize("then", ["main", COMMIT[:12], None],
                         ids=["branch", "short commit", "not pinned (a guard)"])
def test_the_commit_it_ran_on_is_the_same_recipe(tmp_path, monkeypatch, then):
    root, run = _pinned_after(tmp_path, monkeypatch, then, COMMIT)
    out = _promote(root)
    promotion = out["variant"]["promotion"]
    assert "notes" not in out
    assert promotion["promotedBy"] == "criterion" and promotion["metrics"]
    assert "recipeChangedSinceSweep" not in promotion
    assert w.injected(root, out["path"]) == w.swept_direction(root, run)
    assert not [a for a in es.freeze_advisories(es.load_raw("s", root), root)
                if "recommendation" in a]
    frozen = es.freeze("s", root=root)
    assert frozen["status"] == "frozen" and "freezeForced" not in frozen


@pytest.mark.parametrize("then", ["main", COMMIT], ids=["branch", "commit"])
def test_another_commit_is_another_recipe(tmp_path, monkeypatch, then):
    """A guard for two whole commits; a branch is shown as the commit it was."""
    root, run = _pinned_after(tmp_path, monkeypatch, then, OTHER)
    said = (f"the recipe of 'fear' changed after sweep run '{run}', whose scores were "
            "earned by a different vector: revision (now: bbbbbbbbbbbb…, in the sweep: "
            "aaaaaaaaaaaa…)")
    with pytest.raises(promote_mod.PromoteError) as refused:
        _promote(root)
    assert said in str(refused.value)
    with pytest.raises(ExperimentStoreError) as refused:
        es.freeze("s", root=root)
    assert said in str(refused.value) and refused.value.gates == ("selectionEvidence",)


def test_a_commit_then_a_branch_cannot_be_told(tmp_path, monkeypatch):
    """``main`` names no commit, so nothing here says what it is today: a
    note, and freeze goes on to its other gates. Promotion still finds no
    vector recorded at revision ``main``, as before."""
    root, run = _pinned_after(tmp_path, monkeypatch, COMMIT, "main")
    [note] = [a for a in es.freeze_advisories(es.load_raw("s", root), root)
              if "recommendation" in a]
    assert (f"the study names model revision 'main' and sweep run '{run}' names "
            "'aaaaaaaaaaaa…', and no vector of 'fear' in the run shows whether they are "
            "the same commit") in note
    try:
        es.freeze("s", root=root)
    except ExperimentStoreError as refused:
        assert "selectionEvidence" not in refused.gates
    with pytest.raises(promote_mod.PromoteError,
                       match="no extraction artifact for 'fear' matches"):
        _promote(root)
