"""A sweep recommendation the answer rules hold back is never used
automatically (eighth review, B1).

A reasoning sweep whose grid was scored, in whole or in part, before the
answer rules (an older engine scored whole replies) is never promoted by the
criterion. Its winner used to be written into the draft as a runnable
``<concept>-recommended`` condition all the same, so a study could validate,
freeze without force, and run the cell promotion had declined. One decision
(``promote.answer_rules_decision``) now answers every consumer:

- the sweep does not write a held winner as a condition, and takes out a
  projection an earlier sweep left under that name (a condition a person
  declared stays); recommendations.json, the block, and the grid stay;
- freeze refuses a draft that still runs such a condition (gate
  ``selectionEvidence``, which ``--force`` skips and records), and ``verify``
  says so; where the sweep's run is not in the workspace, a block with a
  marker is still refused and one without is said to be unchecked;
- a frozen study, and a run of one, are never touched;
- a sweep whose result is not held projects exactly as before.

The earlier engine is the released package (``git archive 7934bf50``) run in
a separate process, as in ``test_a_sweep_from_before_the_answer_rules``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import steerlab_server.experiment.generate as _owner_generate
import steerlab_server.experiment.vector_materialization as _owner_vector_materialization
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import sweep_selection as sel
from steerlab_server.experiment import tasks
from steerlab_server.experiment.manifest import Manifest
from steerlab_server.experiment.manifest_errors import ExperimentStoreError

from test_a_sweep_from_before_the_answer_rules import (
    ANSWERED, PRIZE, RELEASED_ENGINE, THINKING_MODEL, _concept_fixture, _continue,
    _earlier_sweep, _engine_at, _json, _study)
from test_a_sweep_from_before_the_answer_rules import _judged as _judged_study

#: The engine this change was made on: a sweep whose result is not held
#: projects exactly as it did there.
BASE_ENGINE = "5f699b53"


@pytest.fixture(scope="module")
def released_engine(tmp_path_factory):
    return _engine_at(tmp_path_factory, RELEASED_ENGINE)


@pytest.fixture(scope="module")
def base_engine(tmp_path_factory):
    return _engine_at(tmp_path_factory, BASE_ENGINE)


def _thinking(root, name):
    """The study's model, and its vector artifacts', renamed to one whose
    template has a thinking switch (``_study(model_id=…)``), so the study's
    reasoning is one a freeze accepts."""
    import glob
    d = es.load_raw(name, root)
    d["modelID"] = THINKING_MODEL
    es.save_raw(d, root)
    for sidecar in glob.glob(os.path.join(root, "runs", "*", "*.json")):
        with open(sidecar, encoding="utf-8") as handle:
            record = json.load(handle)
        if isinstance(record, dict) and "modelID" in record:
            record["modelID"] = THINKING_MODEL
            with open(sidecar, "w", encoding="utf-8") as handle:
                json.dump(record, handle)


def _judged(root, name):
    """The judged study (a paired judge and its rubric) on a thinking model."""
    _judged_study(root, name)
    _thinking(root, name)
    d = es.load_raw(name, root)
    d["judges"][0].update({"revision": "1" * 40, "dtype": "bfloat16"})
    es.save_raw(d, root)
    _pin_task_prompts(root, name)


def _conditions(root, name):
    return {c["name"]: c for c in es.load_raw(name, root).get("conditions") or []}


def _validated(root, name, stamp="20990101T000000000"):
    """Validation evidence for the draft's exact pins, as a validate run on
    this engine would leave it."""
    scope = Manifest.load(name, root).validation_scope_hash()
    run_dir = os.path.join(root, "runs", f"{stamp}-exp-{name}-validate")
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "validation-evidence.json"), "w",
              encoding="utf-8") as handle:
        json.dump({"schemaVersion": 1, "task": "validate",
                   "substrate": "python-hf-transformers",
                   "validationScopeHash": scope}, handle)
    with open(os.path.join(run_dir, "validation-report.json"), "w",
              encoding="utf-8") as handle:
        json.dump({"concepts": {"fear": {"scenarioAccuracy": 0.9}}}, handle)


TASK_PROMPTS = "prompts/tasks/items.jsonl"


def _pin_task_prompts(root, name):
    """One task prompt, pinned, so a frozen study can run."""
    import hashlib
    path = os.path.join(root, TASK_PROMPTS)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "p0", "prompt": "Describe the town."}) + "\n")
    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    es.set_protocol(name, {"taskPromptsFile": TASK_PROMPTS,
                           "taskPromptsHash": digest}, root=root)


def _run(root, name, monkeypatch):
    """Run the study on a fake model; every generation's injections."""
    from test_sweep_promote import _fake_bundle
    manifest = Manifest.load(name, root)
    bundles = {c.name: _fake_bundle(c.stimulus_set_hash) for c in manifest.concepts}
    seen: list = []

    def generate(model, prompt, **kwargs):
        seen.append(list(kwargs.get("injections") or []))
        return "<think>x</think>the town woke 2"

    @contextmanager
    def provider(model_id, revision=None):
        yield SimpleNamespace(model_id=model_id, revision=revision or "abc")

    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: bundles)
    monkeypatch.setattr(_owner_generate, "generate", generate)
    run_dir = tasks.run(name, os.path.join(root, TASK_PROMPTS), root, model_provider=provider,
                        log=lambda *_: None)
    with open(os.path.join(run_dir, "generations.jsonl"), encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    return run_dir, records, seen


def _declare_own(root, name, layer, alpha):
    """The cell, declared as the researcher's own condition under the
    projected name (the first way forward the refusal names)."""
    es.declare_condition(name, {
        "name": "fear-recommended",
        "slots": [{"concept": "fear", "layer": layer, "alpha": alpha}],
        "alphaInNormUnits": True}, root)


def _freeze_refusal(root, name):
    with pytest.raises(ExperimentStoreError) as refused:
        es.freeze(name, root=root)
    return refused.value


# --- the reviewer's sequence ------------------------------------------------------


def test_the_released_engine_then_this_one(tmp_path, monkeypatch, released_engine):
    """The released engine judges the baseline and the first cell on whole
    replies and parks; this engine continues. The first cell wins on its
    reasoning alone. The recommendation is kept, marked, and not written as a
    condition; the criterion does not promote it; a person can promote it by
    hand, or declare it as their own condition, which freezes and runs."""
    root = str(tmp_path)
    _judged(root, "pj")
    run_dir = _earlier_sweep(released_engine, root, "pj", steered=[PRIZE],
                             park_after=4, prize_judge=True)
    logs: list[str] = []
    _continue(root, "pj", run_dir, monkeypatch, steered=PRIZE, prize_judge=True,
              logs=logs)
    block = _json(run_dir, "recommendations.json")["fear"]
    assert block["winningCell"] == {"layer": 2, "alpha": 0.2}
    assert block[sel.SCORED_BEFORE_RULES_KEY]["rows"] >= 1
    assert os.path.isfile(os.path.join(run_dir, "sweep.csv"))
    # Not written into the draft; the log says so, once, with the ways forward.
    assert "fear-recommended" not in _conditions(root, "pj")
    [line] = [line for line in logs if "was not written into the draft" in line]
    assert "--cell 2:0.2 --reason" in line
    assert "declare-condition pj fear-recommended --slots fear:2:0.2" in line
    assert "experiment sweep pj" in line
    assert not [line for line in logs if "written into draft manifest" in line]
    # The criterion does not promote it.
    with pytest.raises(promote_mod.PromoteError,
                       match="not promoted by the criterion") as refused:
        promote_mod.promote("pj", "fear", root=root, log=lambda *_: None)
    assert refused.value.gate == "promotionEvidence"
    # A person promotes it by hand, and the certificate says how it was scored.
    out = promote_mod.promote("pj", "fear", cell=(2, 0.2), root=root,
                              override_reason="read the grid by hand",
                              log=lambda *_: None)
    promotion = out["variant"]["promotion"]
    assert promotion["promotedBy"] == "manualOverride"
    assert promotion[sel.SCORED_BEFORE_RULES_KEY] is True
    # Or declares the cell as their own condition: the study freezes and runs.
    _declare_own(root, "pj", 2, 0.2)
    _validated(root, "pj")
    frozen = es.freeze("pj", root=root)
    assert frozen["status"] == "frozen" and "freezeForced" not in frozen
    _, records, seen = _run(root, "pj", monkeypatch)
    assert {r.get("condition") for r in records} >= {"baseline", "fear-recommended"}
    assert any(injections for injections in seen)


# --- a draft that already holds such a condition ---------------------------------


def _held_draft(root, released_engine, name="cg"):
    """A judged grid the released engine COMPLETED: that engine wrote its
    winner into the draft, as the code before this change did."""
    _judged(root, name)
    _earlier_sweep(released_engine, root, name, steered=[PRIZE], prize_judge=True)
    condition = _conditions(root, name)["fear-recommended"]
    assert isinstance(condition["selection"], dict)
    _validated(root, name)
    return condition


def test_freeze_refuses_a_held_condition_already_in_a_draft(tmp_path, released_engine):
    root = str(tmp_path)
    condition = _held_draft(root, released_engine)
    refusal = _freeze_refusal(root, "cg")
    assert refusal.gate == "selectionEvidence"
    assert refusal.gates == ("selectionEvidence",)
    run = condition["selection"]["sweepRun"]
    assert str(refusal) == (
        "cannot freeze 'cg': condition 'fear-recommended' is a sweep's recommendation "
        f"for 'fear' (L2 α0.2, sweep run '{run}'), and that sweep's grid was scored, "
        "in whole or in part, before the answer rules: its judge scores and battery "
        "accuracies were earned on whole replies, so its winner is not used "
        "automatically")
    assert refusal.repair_action == (
        "for condition 'fear-recommended', choose one: (a) declare the cell as your "
        "own condition under the same name, which replaces the sweep's condition and "
        "its selection: on your authoring client: steerlab-cli experiment "
        "declare-condition cg fear-recommended --slots fear:2:0.2 --alpha-units norm  "
        "(Mac command line), or steerlab experiment declare-condition cg "
        "fear-recommended --slots fear:2:0.2 --alpha-units norm  (cross-platform "
        "client); (b) promote the cell to an agent by hand, with your reason, and run "
        "the agent: steerlab-server experiment promote cg fear --cell 2:0.2 --reason "
        "\"<why accept this cell, given how it was scored>\"; or (c) sweep again, "
        "so the recommendation is scored wholly on answers: "
        "steerlab-server experiment sweep cg. Then on your authoring client: "
        "steerlab-cli experiment freeze cg  (Mac command line), or steerlab "
        "experiment freeze cg  (cross-platform client). Freezing with --force instead "
        "records in the frozen study, permanently, that this check was skipped")
    assert es.load_raw("cg", root)["status"] == "draft"


def test_a_forced_freeze_records_the_gate_and_then_runs(tmp_path, monkeypatch,
                                                         released_engine, capsys):
    root = str(tmp_path)
    _held_draft(root, released_engine)
    frozen = es.freeze("cg", force=True, root=root)
    assert frozen["freezeForced"] is True
    assert frozen["forcedGatesSkipped"] == ["selectionEvidence"]
    assert "skipping failing gate 'selectionEvidence'" in capsys.readouterr().err
    # Frozen is frozen: a run is never refused for it.
    _, records, _ = _run(root, "cg", monkeypatch)
    assert "fear-recommended" in {r.get("condition") for r in records}


@pytest.mark.parametrize("repair", ["remove", "declare"])
def test_a_draft_without_the_held_condition_freezes(tmp_path, released_engine, repair):
    root = str(tmp_path)
    _held_draft(root, released_engine)
    if repair == "remove":
        es.remove_condition("cg", "fear-recommended", root)
        assert "fear-recommended" not in _conditions(root, "cg")
    else:
        _declare_own(root, "cg", 2, 0.2)
        assert "selection" not in _conditions(root, "cg")["fear-recommended"]
    shutil.rmtree(os.path.join(root, "runs", "20990101T000000000-exp-cg-validate"))
    _validated(root, "cg")
    frozen = es.freeze("cg", root=root)
    assert frozen["status"] == "frozen" and "freezeForced" not in frozen


def test_verify_says_it_on_both_command_lines(tmp_path, monkeypatch, capsys,
                                             released_engine):
    from steerlab_server import cli, client_cli
    root = str(tmp_path)
    _held_draft(root, released_engine)
    monkeypatch.delenv("STEERLAB_ROOT", raising=False)
    monkeypatch.setenv(client_cli.WORKSPACE_ENV, root)
    capsys.readouterr()
    assert client_cli.main(["experiment", "verify", "cg", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    [note] = [a for a in document["advisories"] if a["code"] == "sweepRecommendationHeld"]
    assert "Freeze refuses it (gate 'selectionEvidence')" in note["detail"]
    assert "steerlab experiment declare-condition cg fear-recommended" in note["detail"]
    monkeypatch.setenv("STEERLAB_ROOT", root)
    assert cli.main(["experiment", "verify", "cg", "--json"]) == 0
    engine = json.loads(capsys.readouterr().out)
    [note] = [a for a in engine["advisories"] if a["code"] == "sweepRecommendationHeld"]
    assert "on your authoring client: " in note["detail"]


# --- a later sweep, and the projection an earlier one left ------------------------


def test_a_held_sweep_takes_out_the_earlier_projection(tmp_path, monkeypatch,
                                                       released_engine):
    """This engine's sweep projects its winner; a later sweep, begun on the
    released engine and continued here, is held: the earlier winner does not
    stay selected without anyone choosing it."""
    root = str(tmp_path)
    _judged(root, "st")
    # Its answers name the prize: this engine's judge of answers prefers them.
    _continue(root, "st", None, monkeypatch, steered="<think>x</think>PRIZE 2",
              prize_judge=True)
    earlier = _conditions(root, "st")["fear-recommended"]
    assert isinstance(earlier["selection"], dict)
    run_dir = _earlier_sweep(released_engine, root, "st", steered=[PRIZE],
                             park_after=4, prize_judge=True)
    logs: list[str] = []
    _continue(root, "st", run_dir, monkeypatch, steered=PRIZE, prize_judge=True,
              logs=logs)
    assert "fear-recommended" not in _conditions(root, "st")
    assert [line for line in logs if line.startswith(
        "⚠︎ removed condition 'fear-recommended' from the draft: an earlier sweep "
        "wrote it")]
    assert isinstance(_json(run_dir, "recommendations.json")["fear"], dict)


def test_a_condition_a_person_declared_is_left_alone(tmp_path, monkeypatch,
                                                    released_engine):
    root = str(tmp_path)
    _judged(root, "hw")
    _declare_own(root, "hw", 2, 0.6)
    before = _conditions(root, "hw")["fear-recommended"]
    run_dir = _earlier_sweep(released_engine, root, "hw", steered=[PRIZE],
                             park_after=4, prize_judge=True)
    logs: list[str] = []
    _continue(root, "hw", run_dir, monkeypatch, steered=PRIZE, prize_judge=True,
              logs=logs)
    assert _conditions(root, "hw")["fear-recommended"] == before
    assert ("condition 'fear-recommended' in the draft carries no sweep selection "
            "(a person declared it), so it is left as it is") in logs


# --- a result that is not held projects as it always did ------------------------


#: The base engine's fresh sweep, in its own process (the released-engine
#: driver of ``test_a_sweep_from_before_the_answer_rules``).
@pytest.mark.parametrize("reasoning", [True, False], ids=["reasoning", "not reasoning"])
def test_a_fresh_sweep_projects_as_the_base_engine_did(tmp_path, monkeypatch,
                                                       base_engine, reasoning):
    def study(root):
        _study(root, "fr")
        if not reasoning:
            d = es.load_raw("fr", root)
            d["reasoningEffort"] = "off"
            d.pop("reasoningMaxTokens", None)
            es.save_raw(d, root)

    def manifest_text(root):
        runs = [n for n in os.listdir(os.path.join(root, "runs")) if n.endswith("-sweep")]
        [run] = runs
        with open(os.path.join(root, "experiments", "fr", "experiment.json"),
                  encoding="utf-8") as handle:
            return handle.read().replace(run, "<sweep run>")

    base_root = str(tmp_path / "base")
    here_root = str(tmp_path / "here")
    for root in (base_root, here_root):
        os.makedirs(root)
        study(root)
    _earlier_sweep(base_engine, base_root, "fr", steered=[ANSWERED])
    _continue(here_root, "fr", None, monkeypatch, steered=ANSWERED)
    assert "fear-recommended" in _conditions(here_root, "fr")
    assert manifest_text(here_root) == manifest_text(base_root)


# --- the sweep's run is not in this workspace ------------------------------------


def _draft_with_selection(root, selection):
    _study(root, "rm", model_id=THINKING_MODEL)
    d = es.load_raw("rm", root)
    d["conditions"] = [{"name": "fear-recommended",
                        "slots": [{"concept": "fear", "layer": 2, "alpha": 0.4}],
                        "bandWidth": 1, "alphaInNormUnits": True,
                        "selection": selection}]
    es.save_raw(d, root)
    _pin_task_prompts(root, "rm")
    _validated(root, "rm")


MISSING_RUN = "20261001T000000000-exp-rm-sweep"


def test_a_marked_block_whose_run_is_elsewhere_is_still_refused(tmp_path):
    root = str(tmp_path)
    _draft_with_selection(root, {"sweepRun": MISSING_RUN,
                                 "winningCell": {"layer": 2, "alpha": 0.4},
                                 sel.SCORED_BEFORE_RULES_KEY: {"rows": 2}})
    assert _freeze_refusal(root, "rm").gate == "selectionEvidence"


def test_an_unmarked_block_whose_run_is_elsewhere_is_unchecked(tmp_path, capsys):
    root = str(tmp_path)
    _draft_with_selection(root, {"sweepRun": MISSING_RUN,
                                 "winningCell": {"layer": 2, "alpha": 0.4}})
    frozen = es.freeze("rm", root=root)
    assert frozen["status"] == "frozen" and "freezeForced" not in frozen
    err = capsys.readouterr().err
    assert (f"advisory: condition 'fear-recommended' is a sweep's recommendation for "
            f"'fear' (L2 α0.4) from sweep run '{MISSING_RUN}', whose recorded settings "
            "(its experiment.json) are not in this workspace's runs/ folder, so whether "
            "that sweep's grid was scored before the answer rules could not be "
            "checked") in err


def test_a_block_that_counted_its_answers_needs_no_run(tmp_path, capsys):
    root = str(tmp_path)
    _draft_with_selection(root, {"sweepRun": MISSING_RUN,
                                 "winningCell": {"layer": 2, "alpha": 0.4},
                                 "devAnswers": {"answered": 1, "generations": 1}})
    assert "freezeForced" not in es.freeze("rm", root=root)
    assert "could not be checked" not in capsys.readouterr().err


def test_a_condition_a_study_with_agents_does_not_run_is_not_asked(tmp_path):
    """A study with agent arms runs its agents; its conditions are carried."""
    from steerlab_server.experiment import held_sweep_conditions as held
    root = str(tmp_path)
    _draft_with_selection(root, {"sweepRun": MISSING_RUN,
                                 "winningCell": {"layer": 2, "alpha": 0.4},
                                 sel.SCORED_BEFORE_RULES_KEY: {"rows": 2}})
    d = es.load_raw("rm", root)
    d["variantConditions"] = [{"name": "agent", "artifactPath": "runs/variants/a.json",
                               "artifactHash": "aa" * 32,
                               "artifact": {"name": "agent", "baseModelID": "org/m",
                                            "injections": [], "adapters": []}}]
    assert held.draft_findings(d, root) == []
    assert held.draft_findings({**d, "variantConditions": []}, root) != []


def test_a_draft_that_does_not_reason_has_nothing_to_check(tmp_path, capsys):
    """A sweep of a study that does not reason never writes ``devAnswers``, and
    was never scored on answers: with its run elsewhere there is nothing to
    check, so nothing is said. A marked block is refused all the same."""
    from steerlab_server.experiment import held_sweep_conditions as held
    root = str(tmp_path)
    _draft_with_selection(root, {"sweepRun": MISSING_RUN,
                                 "winningCell": {"layer": 2, "alpha": 0.4}})
    d = es.load_raw("rm", root)
    d["reasoningEffort"] = "off"
    d.pop("reasoningMaxTokens", None)
    es.save_raw(d, root)
    assert held.verify_advisories("rm", es.load_raw("rm", root), root) == []
    marked = json.loads(json.dumps(d))
    marked["conditions"][0]["selection"][sel.SCORED_BEFORE_RULES_KEY] = {"rows": 2}
    assert [f.outcome for f in held.draft_findings(marked, root)] == [held.HELD]
    frozen = es.freeze("rm", root=root)
    assert frozen["status"] == "frozen" and "freezeForced" not in frozen
    assert "could not be checked" not in capsys.readouterr().err


# --- promoting from a held run that withdrew an earlier projection -----------------


def _withdrawn_by_a_held_sweep(root, monkeypatch, released_engine, name="st"):
    """This engine's sweep projects ``fear-recommended``; a later sweep, begun
    on the released engine and continued here, is held and withdraws it. The
    held run's directory."""
    _judged(root, name)
    _continue(root, name, None, monkeypatch, steered="<think>x</think>PRIZE 2",
              prize_judge=True)
    assert isinstance(_conditions(root, name)["fear-recommended"]["selection"], dict)
    run_dir = _earlier_sweep(released_engine, root, name, steered=[PRIZE],
                             park_after=4, prize_judge=True)
    _continue(root, name, run_dir, monkeypatch, steered=PRIZE, prize_judge=True,
              logs=[])
    assert "fear-recommended" not in _conditions(root, name)
    return run_dir


def _pinned_by_hand(root, name, run_dir, concept="fear"):
    cell = _json(run_dir, "recommendations.json")[concept]["winningCell"]
    pins = promote_mod.PromotionPins(sweep_run=os.path.basename(run_dir),
                                     experiment_hash=None)
    return promote_mod.promote(name, concept, cell=(cell["layer"], cell["alpha"]),
                               root=root, pins=pins, override_reason="read by hand",
                               log=lambda *_: None)


def test_a_pinned_promotion_from_the_held_run_is_not_refused_for_its_withdrawal(
        tmp_path, monkeypatch, released_engine):
    """Choice (b) of the refusal, as the Mac's Create Agent and a pinned caller
    make it (the reviewer's probe): the run's own withdrawal of an earlier
    projection is the run's completion, not a change since the run."""
    root = str(tmp_path)
    run_dir = _withdrawn_by_a_held_sweep(root, monkeypatch, released_engine)
    out = _pinned_by_hand(root, "st", run_dir)
    assert out["variant"]["promotion"]["sweepRun"] == os.path.basename(run_dir)
    record = _json(run_dir, "withdrawn-conditions.json")
    earlier = [n for n in os.listdir(os.path.join(root, "runs"))
               if n.endswith("-sweep") and os.path.join(root, "runs", n) != run_dir]
    assert record["sweepRun"] == os.path.basename(run_dir)
    assert record["withdrawn"] == [{"condition": "fear-recommended",
                                    "sweepRun": earlier[0]}]


def test_a_change_a_person_makes_after_the_held_sweep_is_still_refused(
        tmp_path, monkeypatch, released_engine):
    root = str(tmp_path)
    run_dir = _withdrawn_by_a_held_sweep(root, monkeypatch, released_engine)
    # The person declares the cell as their own condition: a real change.
    _declare_own(root, "st", 2, 0.6)
    with pytest.raises(promote_mod.PromoteError, match="has changed since source run"):
        _pinned_by_hand(root, "st", run_dir)


def test_a_two_concept_sweep_withdraws_one_and_promotes_the_other(
        tmp_path, monkeypatch):
    """A sweep whose recommendation for one concept is held (and withdraws an
    earlier projection) while the other's is not: the other is promoted by
    the criterion under pins, and the held one by hand. Which concept the
    answer rules hold is set here (``projection_held`` answers True for the
    first concept projected); an engine run marks every recommendation of a
    continued sweep at once, so a real mixed run is a run whose blocks differ."""
    from steerlab_server.experiment import held_sweep_conditions as held
    from test_sweep_promote import _write
    root = str(tmp_path)
    _study(root, "tw")
    _thinking(root, "tw")
    d = es.load_raw("tw", root)
    d["sweep"]["selection"] = {"objective": {"metric": "judgeScore"},
                               "constraints": {"coherenceFloor": 0.0}}
    d["judgeRubricFile"] = "prompts/rubrics/r.md"
    d["judgeRubricHash"] = _write(os.path.join(root, "prompts", "rubrics", "r.md"),
                                  "Which response is better?\n")
    d["judges"] = [{"name": "j1", "kind": "local", "model": "org/judge",
                    "revision": "1" * 40, "dtype": "bfloat16"}]
    es.save_raw(d, root)
    _pin_task_prompts(root, "tw")
    _continue(root, "tw", None, monkeypatch, steered="<think>x</think>PRIZE 2",
              prize_judge=True)
    assert isinstance(_conditions(root, "tw")["fear-recommended"]["selection"], dict)
    # A second concept, first swept by the next sweep. (A sweep that replaces
    # an earlier projection of a concept it does not hold records that too:
    # test_a_pinned_promotion_from_a_second_sweep_is_not_refused_for_its_replacement.)
    _concept_fixture(root, "calm")
    es.attach("tw", ["calm"], root=root)
    calls: list = []
    real = held.projection_held

    def held_first(block, run_directory):
        calls.append(block)
        return len(calls) == 1 or real(block, run_directory)

    monkeypatch.setattr(held, "projection_held", held_first)
    _continue(root, "tw", None, monkeypatch, steered="<think>x</think>PRIZE 2",
              prize_judge=True)
    monkeypatch.setattr(held, "projection_held", real)
    after = _conditions(root, "tw")
    runs = sorted(n for n in os.listdir(os.path.join(root, "runs")) if n.endswith("-sweep"))
    run_dir = os.path.join(root, "runs", runs[-1])
    held_concept, other = "fear", "calm"
    assert "fear-recommended" not in after
    assert after[f"{other}-recommended"]["selection"]["sweepRun"] == runs[-1]
    pins = promote_mod.PromotionPins(sweep_run=runs[-1], experiment_hash=None)
    by_criterion = promote_mod.promote("tw", other, root=root, pins=pins,
                                       log=lambda *_: None)
    assert by_criterion["variant"]["promotion"]["sweepRun"] == runs[-1]
    assert _pinned_by_hand(root, "tw", run_dir, held_concept)["variant"]
    assert _json(run_dir, "withdrawn-conditions.json")["withdrawn"] == [
        {"condition": f"{held_concept}-recommended", "sweepRun": runs[0]}]


def test_a_withdrawal_a_judgment_recorded_counts_for_its_sweep(tmp_path):
    """A deferred sweep withdraws when its judgment lands: the record is in the
    judgment run's folder, and counts for the sweep that run judged, and for
    no other."""
    from steerlab_server.experiment import held_sweep_conditions as held, run_epoch
    runs = tmp_path / "runs"
    sweep, other, judgment = (runs / n for n in ("s1-sweep", "s2-sweep", "j1-sweep-judgment"))
    for place in (sweep, other, judgment):
        place.mkdir(parents=True)
    (judgment / "judgment-source.json").write_text(json.dumps({"sweepRun": "s1-sweep"}))
    held.record_withdrawal(str(judgment), "s1-sweep", [
        {"name": "fear-recommended", "selection": {"sweepRun": "s0-sweep"}}])
    assert run_epoch.withdrawn_conditions(str(sweep), "s1-sweep") == {
        ("fear-recommended", "s0-sweep")}
    assert run_epoch.withdrawn_conditions(str(other), "s2-sweep") == set()


# --- every command the texts print runs as printed --------------------------------


def _printed_commands(text):
    import re
    found = []
    for match in re.finditer(
            r'(steerlab(?:-cli|-server)?) (experiment [a-z-]+'
            r'(?: (?:"[^"]*"|[^\s;()".]+(?:\.[^\s;()".]+)*))*)', text):
        # A word ends a command where a sentence ends ("… sweep cg. Then").
        found.append((match.group(1), shlex_split(match.group(2))))
    return found


def shlex_split(text):
    import shlex
    return shlex.split(text)


def _check_runs_as_printed(program, words):
    from steerlab_server import cli_envelope, client_cli
    if program == "steerlab-server":
        cli_envelope.parse("experiment", words[1:])
    elif program == "steerlab":
        client_cli.parse("experiment", words[1:])
    else:
        reference = open(os.path.join(os.path.dirname(__file__), "..", "..", "docs",
                                      "CLI-REFERENCE.md"), encoding="utf-8").read()
        synopsis = next(line for line in reference.splitlines()
                        if line.startswith(f"steerlab-cli experiment {words[1]} "))
        for flag in (w for w in words if w.startswith("--")):
            assert f"[{flag}" in synopsis, (flag, synopsis)
    if "--cell" in words:
        layer, alpha = words[words.index("--cell") + 1].split(":")
        int(layer), float(alpha)
    if "--slots" in words:
        if program == "steerlab":
            client_cli._parse_slots(words[words.index("--slots") + 1])
        _, layer, alpha = words[words.index("--slots") + 1].split(":")
        int(layer), float(alpha)


@pytest.mark.parametrize("surface", ["engine", "client", "mac"])
def test_every_printed_command_parses(surface):
    """Every command in the refusal, the repair, the sweep's log line, and the
    two advisories parses with the real parser of the product it names (a Mac
    command: appears with those flags in the generated CLI reference), and
    carries the cell itself."""
    from steerlab_server.experiment import command_vocabulary as vocabulary
    from steerlab_server.experiment import held_sweep_conditions as held
    finding = held.DraftFinding(condition="fear-recommended", concept="fear", layer=2,
                                alpha=0.1234567, sweep_run="20261001T000000000-exp-cg-sweep",
                                outcome=held.HELD)
    with vocabulary.speaking_as(surface):
        texts = [held.repair("cg", [finding]), held.refusal("cg", [finding]),
                 held.not_projected_line("cg", "fear", 2, 0.1234567),
                 held.verify_advisory("cg", finding),
                 held.unchecked_advisory("cg", finding)]
    commands = [c for text in texts for c in _printed_commands(text)]
    verbs = {(program, words[1]) for program, words in commands}
    assert {"declare-condition", "promote", "sweep", "freeze"} <= {v for _, v in verbs}
    if surface == "client":
        # The client sends a runner only a draft's extract and validate: the
        # sweep is the engine's.
        assert ("steerlab-server", "sweep") in verbs
        assert not [w for p, w in commands if p == "steerlab" and w[1] == "sweep"]
        assert "--verb sweep" not in " ".join(texts)
    for program, words in commands:
        _check_runs_as_printed(program, words)
    assert all("0.1234567" in " ".join(w) for _, w in commands
               if "--cell" in w or "--slots" in w)


# --- a second sweep of a concept replaces the first's projection ---------------------


def _swept_twice(root, monkeypatch, name="rs"):
    """An ordinary study that does not reason, swept twice: the second sweep
    starts with the first's ``fear-recommended`` in the draft and replaces it
    with its own. The two run directories."""
    _study(root, name)
    d = es.load_raw(name, root)
    d["reasoningEffort"] = "off"
    d.pop("reasoningMaxTokens", None)
    es.save_raw(d, root)
    _continue(root, name, None, monkeypatch, steered=ANSWERED)
    first = _conditions(root, name)["fear-recommended"]["selection"]["sweepRun"]
    _continue(root, name, None, monkeypatch, steered=ANSWERED)
    second = _conditions(root, name)["fear-recommended"]["selection"]["sweepRun"]
    assert first != second
    runs = os.path.join(root, "runs")
    return os.path.join(runs, first), os.path.join(runs, second)


def test_a_pinned_promotion_from_a_second_sweep_is_not_refused_for_its_replacement(
        tmp_path, monkeypatch):
    """Sweep, sweep again with the earlier winner in the draft, then promote
    under pins by the criterion, as the Mac's Create Agent does. The second
    sweep's replacement of the first's projection is its own completion, not a
    change since the run (refused on every engine before this change: the
    guard set aside only the run's own projection, not the one it replaced)."""
    root = str(tmp_path)
    first, second = _swept_twice(root, monkeypatch)
    snapshot = _json(second, "experiment.json")
    assert [(c["name"], c["selection"]["sweepRun"]) for c in snapshot["conditions"]] == [
        ("fear-recommended", os.path.basename(first))]
    pins = promote_mod.PromotionPins(sweep_run=os.path.basename(second),
                                     experiment_hash=None)
    out = promote_mod.promote("rs", "fear", root=root, pins=pins, log=lambda *_: None)
    assert out["variant"]["promotion"]["sweepRun"] == os.path.basename(second)
    record = _json(second, "withdrawn-conditions.json")
    assert record["sweepRun"] == os.path.basename(second)
    assert record["replaced"] == [{"condition": "fear-recommended",
                                   "sweepRun": os.path.basename(first)}]
    assert "withdrawn" not in record
    # The first sweep replaced nothing and records nothing.
    assert not os.path.exists(os.path.join(first, "withdrawn-conditions.json"))


@pytest.mark.parametrize("change", ["edited", "declared", "added", "foreign record"])
def test_a_change_after_the_second_sweep_is_still_refused(tmp_path, monkeypatch, change):
    root = str(tmp_path)
    first, second = _swept_twice(root, monkeypatch)
    d = es.load_raw("rs", root)
    if change == "edited":
        # A setting the sweep ran under. (An edit to the run's OWN projection
        # is set aside with it, as it always was: that is the guard's
        # self-projection rule, unchanged here.)
        d["sweep"]["selection"]["constraints"]["coherenceFloor"] = 0.5
    elif change == "declared":
        d["conditions"][0].pop("selection")
    elif change == "added":
        d["conditions"].append({"name": "mine", "bandWidth": 1, "alphaInNormUnits": True,
                                "slots": [{"concept": "fear", "layer": 2, "alpha": 0.6}]})
    else:
        path = os.path.join(second, "withdrawn-conditions.json")
        record = _json(second, "withdrawn-conditions.json")
        record["sweepRun"] = os.path.basename(first)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle)
    es.save_raw(d, root)
    pins = promote_mod.PromotionPins(sweep_run=os.path.basename(second),
                                     experiment_hash=None)
    with pytest.raises(promote_mod.PromoteError, match="has changed since source run"):
        promote_mod.promote("rs", "fear", root=root, pins=pins, log=lambda *_: None)
