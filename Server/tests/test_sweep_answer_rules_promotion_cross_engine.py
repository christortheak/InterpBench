"""Both engines decide alike whether a sweep's recommendation is promoted by
the criterion under the answer rules.

A reasoning sweep whose grid was scored, in whole or in part, before the
answer rules (its judge scores and battery accuracies earned on whole
replies) is never promoted by the criterion; a person may promote a cell by
hand with a reason, and the certificate says so (seventh review, R1 and R4).
``Tests/Fixtures/cross-engine/sweep-answer-rules-promotion.json`` holds the
cases; this module checks each against ``promote._require_established_answers``,
and the Mac checks the same cases in
``Tests/ExperimentKitTests/SweepGenerationDriftTests.swift``
(``AgentPromotion.answerRulesDecision`` and ``answerRulesCertificate``).

The same decision answers every other consumer (eighth review, B1): whether a
sweep writes its winner into the draft (``expect.projected``), and what
freeze's ``selectionEvidence`` gate does with a draft condition carrying it
(``expect.freeze``), including where the sweep's run is not in the workspace
(``runNotInWorkspace``). The Mac checks the freeze cases in
``HeldSweepConditionTests.swift``.
"""

from __future__ import annotations

import json
import os

import pytest

from steerlab_server.experiment import promote

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "..", "Tests", "Fixtures",
                       "cross-engine", "sweep-answer-rules-promotion.json")

with open(FIXTURE, encoding="utf-8") as _handle:
    CONTRACT = json.load(_handle)


def _sweep_run(case, root):
    run_dir = os.path.join(root, "runs", CONTRACT["sweepRun"])
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "recommendations.json"), "w", encoding="utf-8") as h:
        json.dump({"fear": case["block"]}, h)
    if case["snapshot"] is not None:
        with open(os.path.join(run_dir, "experiment.json"), "w", encoding="utf-8") as h:
            json.dump(case["snapshot"], h)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as h:
        h.write(case["config"])
    return run_dir


#: What freeze does with a draft condition, by the gate's finding.
FREEZE = {None: "frozen", "held": "refused", "unchecked": "unchecked"}


def _outcome(case, root, *, cell):
    run_dir = os.path.join(root, "runs", CONTRACT["sweepRun"])
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "recommendations.json"), "w", encoding="utf-8") as h:
        json.dump({"fear": case["block"]}, h)
    if case["snapshot"] is not None:
        with open(os.path.join(run_dir, "experiment.json"), "w", encoding="utf-8") as h:
            json.dump(case["snapshot"], h)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as h:
        h.write(case["config"])
    winning = CONTRACT["winningCell"]
    layer, alpha = ((cell["layer"], cell["alpha"]) if cell is not None
                    else (winning["layer"], winning["alpha"]))
    try:
        stamp = promote._require_established_answers(
            case.get("selection") or {"sweepRun": CONTRACT["sweepRun"]},
            layer=layer, alpha=alpha,
            manual_override=cell is not None, name="pr", concept="fear",
            root=root, request=None, agent_name=None)
    except promote.PromoteError as refusal:
        assert refusal.gate == "promotionEvidence"
        assert "--cell" in refusal.repair_action
        return "refused"
    return stamp if cell is not None else "promoted"


def test_the_contract_covers_every_shape():
    labels = " ".join(c["label"] for c in CONTRACT["cases"])
    for shape in ("completed", "continued", "current engine", "Mac", "not reason",
                  "awaiting string"):
        assert shape in labels
    assert len(CONTRACT["cases"]) >= 12


@pytest.mark.parametrize("case", CONTRACT["cases"], ids=lambda c: c["label"])
def test_a_recommendation_is_promoted_as_the_contract_says(case, tmp_path):
    expect = case["expect"]
    assert _outcome(case, str(tmp_path / "c"), cell=None) == expect["criterion"]
    assert _outcome(case, str(tmp_path / "h"), cell=CONTRACT["winningCell"]) \
        == expect["byHand"]
    assert _outcome(case, str(tmp_path / "o"), cell=CONTRACT["otherCell"]) \
        == expect["byHandOtherCell"]


def test_the_contract_covers_the_other_consumers():
    assert all({"projected", "freeze"} <= set(c["expect"]) for c in CONTRACT["cases"])
    freezes = {c["expect"]["freeze"] for c in CONTRACT["cases"]}
    freezes |= {c["expect"]["freeze"] for c in CONTRACT["runNotInWorkspace"]}
    assert freezes == {"refused", "frozen", "unchecked"}


@pytest.mark.parametrize("case", CONTRACT["cases"], ids=lambda c: c["label"])
def test_a_sweep_projects_and_freeze_decides_as_the_contract_says(case, tmp_path):
    """One decision: a result held from promotion by the criterion is neither
    written into the draft nor frozen there."""
    from steerlab_server.experiment import held_sweep_conditions as held
    root = str(tmp_path)
    run_dir = _sweep_run(case, root)
    selection = case.get("selection") or case["block"]
    assert (not held.projection_held(selection, run_dir)) is case["expect"]["projected"]
    assert case["expect"]["projected"] is (case["expect"]["criterion"] == "promoted")
    assert FREEZE[held.condition_outcome(selection, "fear", root)] == \
        case["expect"]["freeze"]


@pytest.mark.parametrize("case", CONTRACT["runNotInWorkspace"], ids=lambda c: c["label"])
def test_freeze_decides_as_the_contract_says_when_the_run_is_elsewhere(case, tmp_path):
    from steerlab_server.experiment import held_sweep_conditions as held
    root = str(tmp_path)
    os.makedirs(os.path.join(root, "runs"))
    draft = {"reasoningEffort": "low" if case["draftReasons"] else "off"}
    assert FREEZE[held.condition_outcome(case["selection"], "fear", root, draft)] == \
        case["expect"]["freeze"]


@pytest.mark.parametrize("case", CONTRACT["commandAlphas"], ids=lambda c: c["text"])
def test_a_repair_command_carries_the_cell_itself(case):
    """The alpha a repair command prints reads back as the sweep's own number,
    never one rounded to six digits."""
    from steerlab_server.experiment import held_sweep_conditions as held
    assert held.command_alpha(case["alpha"]) == case["text"]
    assert float(case["text"]) == case["alpha"]
