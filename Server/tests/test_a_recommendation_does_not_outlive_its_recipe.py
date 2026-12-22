"""A sweep's recommendation does not outlive the recipe that earned it.

After ``attach`` gave a swept concept another method, promotion by the
criterion minted an agent with the old sweep's score and the new vector, and
freeze accepted the old recommended condition (tenth review, P2). Both now
ask one question (``recipe_since_sweep.compare``): is the concept's recipe the
one the sweep measured?

Real vector files, sweeps, and extractions; scripted replies, no model.
"""
from __future__ import annotations

import json
import os
import re

import pytest

import recipe_sweep_workspace as w
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment.manifest_errors import ExperimentStoreError

from test_a_held_sweep_recommendation_is_not_used_automatically import (
    _pin_task_prompts, _validated)
from test_a_judged_deferred_sweep_is_promoted import _parses

LINE = ("the recipe of 'fear' changed after sweep run '{run}', whose scores were earned "
        "by a different vector: extractionMethod (now: lat, in the sweep: meanDifference)")
AGAIN = "steerlab-server experiment sweep s"
BY_HAND = ("steerlab-server experiment promote s fear --cell 2:0.4 --reason "
           '"<why this strength, given the recipe changed>"')


def _swept(tmp_path, monkeypatch):
    root = str(tmp_path)
    w.patched(monkeypatch)
    w.study(root, "s")
    _pin_task_prompts(root, "s")
    return root, w.sweep(root, "s")


@pytest.fixture
def changed(tmp_path, monkeypatch):
    """The reviewer's sequence: sweep, attach with another method, extract."""
    root, run = _swept(tmp_path, monkeypatch)
    w.reattach(root, "s")
    w.extract(root, "s")
    return root, run


def _promote(root, **kwargs):
    return promote_mod.promote("s", "fear", root=root, log=w.quiet, **kwargs)


def _refused(root, **kwargs):
    with pytest.raises(promote_mod.PromoteError) as refused:
        _promote(root, **kwargs)
    assert not [n for n in os.listdir(os.path.join(root, "runs")) if "variant" in n]
    return refused.value


def _freeze_refusal(root):
    with pytest.raises(ExperimentStoreError) as refused:
        es.freeze("s", root=root)
    return refused.value


# --- promotion ----------------------------------------------------------------------


def test_the_criterion_refuses_and_offers_both_choices(changed):
    root, run = changed
    refusal = _refused(root)
    assert refusal.gate == "promotionEvidence"
    assert str(refusal) == (
        "promote: " + LINE.format(run=run) + ". An agent promoted by the criterion would "
        "carry that sweep's scores with a vector the sweep never measured")
    assert refusal.repair_action == (
        f"choose one: (a) sweep again, so the scores are the new vector's: {AGAIN}; or "
        "(b) promote the cell by hand, with your reason, and the agent carries none of "
        f"the old scores: {BY_HAND}")
    _parses(AGAIN)
    _parses(BY_HAND)


def test_no_route_to_the_criterion_disagrees(changed):
    """By name (a guard: the epoch guard always refused), by the sweep run
    argument, and by the newest sweep, for a study with no condition."""
    root, run = changed
    assert _refused(root, pins=promote_mod.PromotionPins(sweep_run=run)).gate \
        == "promotionEpoch"
    assert LINE.format(run=run) in str(_refused(root, sweep_run=run))
    es.remove_condition("s", "fear-recommended", root)
    assert LINE.format(run=run) in str(_refused(root))


@pytest.mark.parametrize("cell", [(2, 0.4), (2, 0.3)])
def test_by_hand_the_agent_carries_no_old_score_and_says_why(changed, cell):
    root, run = changed
    out = _promote(root, cell=cell, override_reason="a first look")
    with open(out["path"], encoding="utf-8") as handle:
        promotion = json.load(handle)["promotion"]
    assert "metrics" not in promotion and "control" not in promotion
    assert promotion["sweepRun"] == run
    assert promotion["recipeChangedSinceSweep"] == LINE.format(run=run)
    assert promotion["promotedBy"] == "manualOverride"
    assert w.injected(root, out["path"]) == [0.0, 1.0]
    assert w.swept_direction(root, run) == [1.0, 0.0]


def test_by_hand_with_the_recipe_unchanged_is_as_before(tmp_path, monkeypatch):
    """A guard: the recommended cell keeps its scores, and no field joins."""
    root, _ = _swept(tmp_path, monkeypatch)
    promotion = _promote(root, cell=(2, 0.4))["variant"]["promotion"]
    assert promotion["metrics"] and "recipeChangedSinceSweep" not in promotion


def test_a_fresh_sweep_restores_the_criterion(changed):
    root, run = changed
    again = w.sweep(root, "s")
    out = _promote(root)
    promotion = out["variant"]["promotion"]
    assert promotion["promotedBy"] == "criterion" and promotion["metrics"]
    assert promotion["sweepRun"] == again != run
    assert w.injected(root, out["path"]) == w.swept_direction(root, again) == [0.0, 1.0]


def test_another_pin_is_another_recipe(tmp_path, monkeypatch):
    root = str(tmp_path)
    w.patched(monkeypatch)
    w.study(root, "seed")
    w.pinned_study(root, "s", w.source(root, "1", [1.0, 0.0]))
    w.sweep(root, "s")
    es.attach_artifact("s", "fear", w.source(root, "2", [0.0, 2.0]), root=root)
    w.extract(root, "s")
    refusal = str(_refused(root))
    assert "vectorArtifact.sha256SidecarHash (now: " in refusal
    assert "vectorArtifact.sha256TensorHash (now: " in refusal


def test_a_record_that_cannot_say_is_a_note(tmp_path, monkeypatch):
    root, run = _swept(tmp_path, monkeypatch)
    path = os.path.join(root, "runs", run, "experiment.json")
    with open(path, encoding="utf-8") as handle:
        snapshot = json.load(handle)
    snapshot["concepts"] = []
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(snapshot, handle)
    out = _promote(root)
    assert out["variant"]["promotion"]["promotedBy"] == "criterion"
    assert out["notes"] == [
        "whether the recipe of 'fear' is still the one the sweep measured is not known: "
        f"the experiment.json of sweep run '{run}' does not describe concept "
        "'fear'"]


def test_attached_again_while_the_sweep_runs(tmp_path, monkeypatch):
    """The sweep finishes and writes its winner over the new recipe; its own
    record still says which recipe it measured."""
    import steerlab_server.experiment.generate as generate_module
    root = str(tmp_path)
    w.patched(monkeypatch)
    w.study(root, "s")
    scripted = generate_module.generate
    waiting = [True]

    def generate(*args, **kwargs):
        if kwargs.get("injections") and waiting:
            waiting.clear()
            w.reattach(root, "s")
        return scripted(*args, **kwargs)

    monkeypatch.setattr(generate_module, "generate", generate)
    run = w.sweep(root, "s")
    assert not waiting
    assert es.load_raw("s", root)["conditions"][0]["selection"]["sweepRun"] == run
    assert LINE.format(run=run) in str(_refused(root))
    _pin_task_prompts(root, "s")
    _validated(root, "s")
    assert _freeze_refusal(root).gates == ("selectionEvidence",)


def test_a_deferred_sweep_is_held_to_its_own_recipe(tmp_path, monkeypatch):
    """Judged, completed, and then attached again. (Attached again before it
    is judged, the completion itself is refused, as it always was.)"""
    import selection_carry_driver as carry
    root = str(tmp_path)
    carry._deferred(root, monkeypatch)
    [condition] = es.load_raw("study", root)["conditions"]
    run = condition["selection"]["sweepRun"]
    assert condition["selection"]["judgmentRun"]
    es.attach("study", ["fear"], method="lat", root=root)
    with pytest.raises(promote_mod.PromoteError, match=re.escape(LINE.format(run=run))):
        promote_mod.promote("study", "fear", root=root, log=w.quiet)
    _validated(root, "study")
    with pytest.raises(ExperimentStoreError) as refused:
        es.freeze("study", root=root)
    assert refused.value.gates == ("selectionEvidence",)


# --- freeze and verify ------------------------------------------------------------------


def test_freeze_refuses_the_old_recommendation(changed):
    root, run = changed
    _validated(root, "s")
    refusal = _freeze_refusal(root)
    assert refusal.gates == ("selectionEvidence",)
    assert str(refusal) == (
        "cannot freeze 's': condition 'fear-recommended' is a sweep's recommendation for "
        "'fear' (L2 α0.4), and it was earned by a different recipe: " + LINE.format(run=run))
    assert refusal.repair_action == (
        "for condition 'fear-recommended', choose one: (a) sweep again, so the "
        f"recommendation is the new vector's: {AGAIN}; or (b) declare the strength as "
        "your own condition under the same name, which replaces the sweep's condition and "
        "its selection: on your authoring client: steerlab-cli experiment "
        "declare-condition s fear-recommended --slots fear:2:0.4 --alpha-units norm  "
        "(Mac command line), or steerlab experiment declare-condition s fear-recommended "
        "--slots fear:2:0.4 --alpha-units norm  (cross-platform client). Then on your "
        "authoring client: steerlab-cli experiment freeze s  (Mac command line), or "
        "steerlab experiment freeze s  (cross-platform client). Freezing with --force "
        "instead records in the frozen study, permanently, that this check was skipped")


def test_a_forced_freeze_records_the_gate_and_a_frozen_study_is_left_alone(changed):
    root, _ = changed
    _validated(root, "s")
    frozen = es.freeze("s", force=True, root=root)
    assert frozen["forcedGatesSkipped"] == ["selectionEvidence"]
    from steerlab_server.experiment import recipe_since_sweep
    assert recipe_since_sweep.draft_findings(es.load_raw("s", root), root) == []


@pytest.mark.parametrize("way", ["sweep again", "declare"])
def test_each_way_forward_freezes(changed, monkeypatch, capsys, way):
    from steerlab_server import client_cli
    root, _ = changed
    if way == "sweep again":
        w.sweep(root, "s")
    else:
        [command] = re.findall(r"or steerlab (experiment declare-condition .*?)  \(",
                               _freeze_refusal(root).repair_action)
        monkeypatch.setenv(client_cli.WORKSPACE_ENV, root)
        assert client_cli.main(command.split()) == 0
        capsys.readouterr()
    _validated(root, "s")
    frozen = es.freeze("s", root=root)
    assert frozen["status"] == "frozen" and "freezeForced" not in frozen


def _verify(root, monkeypatch, capsys):
    """What the client's and the engine's ``verify`` say of the draft's
    sweep, one list each."""
    from steerlab_server import cli, client_cli
    monkeypatch.setenv(client_cli.WORKSPACE_ENV, root)
    monkeypatch.setenv("STEERLAB_ROOT", root)
    said = []
    for main in (client_cli.main, cli.main):
        capsys.readouterr()
        assert main(["experiment", "verify", "s", "--json"]) == 0
        said.append([a for a in json.loads(
            capsys.readouterr().out).get("advisories", [])
                     if a["code"].startswith("sweep")])
    return said


def test_verify_says_freeze_will_refuse_it(changed, monkeypatch, capsys):
    root, run = changed
    for [note] in _verify(root, monkeypatch, capsys):
        assert note["code"] == "sweepRecommendationHeld"
        assert LINE.format(run=run) in note["detail"]
        assert "Freeze refuses it (gate 'selectionEvidence')" in note["detail"]
        assert "experiment declare-condition s fear-recommended" in note["detail"]


def test_a_sweep_that_is_not_here_is_a_note_and_freezes(tmp_path, monkeypatch, capsys):
    root, run = _swept(tmp_path, monkeypatch)
    w.reattach(root, "s")
    _validated(root, "s")
    os.rename(os.path.join(root, "runs", run), os.path.join(root, "elsewhere"))
    note = ("condition 'fear-recommended' is a sweep's recommendation, and whether the "
            "recipe of 'fear' is still the one the sweep measured is not known: "
            f"sweep run '{run}' has no readable experiment.json in this workspace's runs/ "
            "folder. Freeze does not refuse it for this. To check, bring the sweep's "
            "results into runs/ and verify again")
    for [said] in _verify(root, monkeypatch, capsys):
        assert said == {**said, "code": "sweepScoringUnchecked", "detail": note}
    assert note in es.freeze_advisories(es.load_raw("s", root), root)
    assert "freezeForced" not in es.freeze("s", root=root)


# --- what must not trigger it -------------------------------------------------------------


def test_fields_outside_the_recipe_change_nothing(tmp_path, monkeypatch, capsys):
    """A guard: sampling, prompts, and presentation are not the recipe."""
    root, run = _swept(tmp_path, monkeypatch)
    d = es.load_raw("s", root)
    d.update(temperature=0.7, maxTokens=99, systemPrompt="Be brief.",
             experimentDescription="reworded")
    es.save_raw(d, root)
    assert _verify(root, monkeypatch, capsys) == [[], []]
    _validated(root, "s")
    out = _promote(root)
    assert "notes" not in out and out["variant"]["promotion"]["metrics"]
    assert "freezeForced" not in es.freeze("s", root=root)


def test_a_sweep_of_the_last_release_still_promotes(tmp_path):
    """A guard: 0.9.26 swept, in its own process; nothing changed since. Then
    the concept is attached again, and that sweep's own record is enough."""
    root = str(tmp_path / "w")
    os.makedirs(root)
    run = w.released_sweep(root, "s", str(tmp_path / "engine"))
    out = _promote(root)
    assert "notes" not in out
    assert out["variant"]["promotion"]["promotedBy"] == "criterion"
    assert out["variant"]["promotion"]["metrics"]
    es.attach("s", ["fear"], method="lat", root=root)
    with pytest.raises(promote_mod.PromoteError, match=re.escape(LINE.format(run=run))):
        _promote(root)
