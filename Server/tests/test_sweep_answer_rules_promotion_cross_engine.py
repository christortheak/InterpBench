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
