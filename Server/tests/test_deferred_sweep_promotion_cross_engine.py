"""Both engines read a deferred sweep's completion alike at promotion, refuse
the same ones in the same words, and say the same thing when the sweep used is
not the most recent (ninth review, R5 and N2).

The cases are ``Tests/Fixtures/cross-engine/deferred-sweep-promotion.json``
(hand-authored; the files of ``runs/`` as text). The Mac checks them in
``DeferredSweepPromotionTests.swift``. The sequence through a real sweep,
judgment, and promotion is ``test_a_judged_deferred_sweep_is_promoted.py``.
"""
from __future__ import annotations

import json
import os
import re

import pytest

from steerlab_server.experiment import (
    held_sweep_conditions, judgment_evidence, promote, run_epoch)

from test_a_judged_deferred_sweep_is_promoted import _parses

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "..", "Tests", "Fixtures",
                       "cross-engine", "deferred-sweep-promotion.json")
with open(FIXTURE, encoding="utf-8") as _handle:
    CONTRACT = json.load(_handle)
NAME, CONCEPT, RUN = (CONTRACT[k] for k in ("experiment", "concept", "sweepRun"))


def _plant(files, root):
    for relative, text in files.items():
        path = os.path.join(root, "runs", *relative.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)


def _settle(case, root, *, by_hand):
    own = json.loads(case["files"][f"{RUN}/recommendations.json"])[CONCEPT]
    return own, promote._settled_entry(NAME, CONCEPT, RUN, own, root, by_hand=by_hand)


@pytest.mark.parametrize("case", CONTRACT["cases"], ids=lambda c: c["label"])
def test_a_completion_is_read_as_the_contract_says(case, tmp_path):
    root = str(tmp_path)
    _plant(case["files"], root)
    expect = case["expect"]
    if expect["outcome"] == "refused":
        with pytest.raises(promote.PromoteError) as refused:
            _settle(case, root, by_hand=False)
        assert str(refused.value) == expect["message"]
        assert refused.value.gate == "promotionEvidence"
        # By hand, none of these stops a person, and nothing is claimed.
        own, (entry, judgment_run) = _settle(case, root, by_hand=True)
        assert judgment_run is None
        if "byHand" not in expect:
            assert entry.startswith(own)
            return
        # Accepted judgments that disagree: the certificate's words, the note,
        # and what a draft condition from this sweep is told.
        assert entry == expect["byHand"]
        assert judgment_evidence.duplicates_note(NAME, RUN, root) == expect["note"]
        selection = {"sweepRun": RUN, "winningCell": {"layer": 2, "alpha": 0.4},
                     "devAnswers": {"answered": 1, "generations": 1}}
        assert held_sweep_conditions.condition_outcome(selection, CONCEPT, root) \
            == held_sweep_conditions.CONFLICTING
        assert held_sweep_conditions.held_sentence(held_sweep_conditions.DraftFinding(
            f"{CONCEPT}-recommended", CONCEPT, 2, 0.4, RUN,
            held_sweep_conditions.CONFLICTING,
            held_sweep_conditions.judgment_conflict(selection, CONCEPT, root))) \
            == expect["condition"]
        return
    assert judgment_evidence.duplicates_note(NAME, RUN, root) == expect.get("note")
    _, (entry, judgment_run) = _settle(case, root, by_hand=False)
    assert judgment_run == expect["judgmentRun"]
    if expect["outcome"] == "nothing":
        assert entry == expect["reason"]
    else:
        assert entry["winningCell"] == expect["winningCell"]
        assert entry["judgmentRun"] == judgment_run


def test_the_completion_command_in_the_contract_parses():
    """The Mac prints this same command, for the engine's command line."""
    [message] = {c["expect"]["message"] for c in CONTRACT["cases"]
                 if "is awaiting judgment" in c["expect"].get("message", "")}
    argv = _parses(re.search(r"steerlab-server .*$", message).group(0))
    assert argv[:3] == ["experiment", "complete-sweep-judgment", NAME]


@pytest.mark.parametrize("case", CONTRACT["notes"], ids=lambda c: c["label"])
def test_the_note_is_the_contracts(case, tmp_path, monkeypatch):
    root = str(tmp_path)
    _plant(case["files"], root)
    note = promote.newer_sweep_note(NAME, CONCEPT, RUN, root)
    if case["note"] is None or "still names" not in case["note"]:
        assert note == case["note"]
        return
    # The contract's runs carry no epoch stamp, so no command would work.
    assert note.startswith(case["note"] + ", and the newer run does not record")
    assert "steerlab-server" not in note
    # This engine's command line can name the newer run, so it adds how when
    # the epoch guard would accept it (its real answer is tested in
    # test_a_judged_deferred_sweep_is_promoted.py).
    monkeypatch.setattr(run_epoch, "stamped_experiment_hash", lambda _run: "stamped")
    monkeypatch.setattr(held_sweep_conditions, "promotable", lambda *_: True)
    note = promote.newer_sweep_note(NAME, CONCEPT, RUN, root)
    assert note.startswith(case["note"] + ". To promote the newer one, name it: ")
    argv = _parses(note.split("name it: ")[1])
    assert argv[:4] == ["experiment", "promote", NAME, CONCEPT]
    assert argv[4] == "--sweep-run" and argv[5] > RUN
