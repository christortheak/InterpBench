"""The record of a sweep's replaced conditions, as both engines read it
(``cross-engine/replaced-conditions.json``; Swift twin:
``SweepDraftNotesTests``)."""
from __future__ import annotations

import json
import os

import pytest

from steerlab_server.experiment import command_vocabulary as vocabulary
from steerlab_server.experiment import held_sweep_conditions as held
from steerlab_server.experiment import run_epoch

with open(os.path.join(os.path.dirname(__file__), "..", "..", "Tests", "Fixtures",
                       "cross-engine", "replaced-conditions.json"),
          encoding="utf-8") as _handle:
    FIXTURE = json.load(_handle)


@pytest.mark.parametrize("case", FIXTURE["conditions"], ids=lambda c: c["name"])
def test_a_condition_has_one_content_hash(case):
    assert run_epoch.condition_sha256(case["condition"]) == case["sha256"]


def test_what_is_not_a_condition_has_none():
    for value in (None, [], "x", 1, {"alpha": 10 ** 400}):
        assert run_epoch.condition_sha256(value) is None


@pytest.mark.parametrize("case", FIXTURE["records"], ids=lambda c: c["name"])
def test_a_record_is_read_entry_by_entry_and_never_raises(tmp_path, case):
    (tmp_path / run_epoch.REPLACED_FILE).write_text(json.dumps(case["record"]))
    entry = FIXTURE["entry"]
    expected = {(entry["condition"], entry["sweepRun"], entry["conditionSha256"])}
    assert run_epoch.read_replaced(str(tmp_path), FIXTURE["sweepRun"]) \
        == (expected if case["read"] else set())


def test_the_sentences_are_the_same_on_both_engines():
    winner, run = FIXTURE["winner"], FIXTURE["sweepRun"]
    earlier = FIXTURE["conditions"][0]["condition"]
    with vocabulary.speaking_as(vocabulary.MAC):
        assert held.own_condition_kept("s", "fear", winner["layer"], winner["alpha"], run,
                                       FIXTURE["ownCondition"]) \
            == FIXTURE["notes"]["ownConditionKept"]
    for held_back, key in ((False, "earlierChoiceStands"), (True, "earlierChoiceStandsHeld")):
        assert held.earlier_choice_stands("fear", earlier, run, held_back) \
            == FIXTURE["notes"][key]
