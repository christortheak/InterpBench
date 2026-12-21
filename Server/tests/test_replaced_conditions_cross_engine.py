"""The record of a sweep's replaced conditions, as both engines read it
(``cross-engine/replaced-conditions.json``; Swift twin:
``SweepDraftNotesTests``)."""
from __future__ import annotations

import json
import os

import pytest

from steerlab_server.experiment import command_vocabulary as vocabulary
from steerlab_server.experiment import experiment_store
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
        for promotable, key in ((True, "ownConditionKept"),
                                (False, "ownConditionKeptNotPromotable")):
            assert held.own_condition_kept(
                "s", "fear", winner["layer"], winner["alpha"], run,
                FIXTURE["ownCondition"], promotable) == FIXTURE["notes"][key]
    for held_back, key in ((False, "earlierChoiceStands"), (True, "earlierChoiceStandsHeld")):
        assert held.earlier_choice_stands("fear", earlier, run, held_back) \
            == FIXTURE["notes"][key]


DEFERRED = "20261201T000000000-exp-d-sweep"


def _plant(files, root):
    for relative, text in files.items():
        path = os.path.join(root, "runs", *relative.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)


@pytest.mark.parametrize("case", FIXTURE["judgedSelections"], ids=lambda c: c["label"])
def test_a_deferred_sweeps_block_is_the_verified_completions(tmp_path, case):
    _plant(case["files"], str(tmp_path))
    outcome = held.condition_outcome(case["selection"], "fear", str(tmp_path))
    assert outcome == (held.HELD if case["held"] else None)


@pytest.mark.parametrize("case", FIXTURE["judgmentRecords"], ids=lambda c: c["label"])
def test_a_judgments_record_counts_only_where_it_completed_the_sweep(tmp_path, case):
    _plant(case["files"], str(tmp_path))
    found = run_epoch.replaced_conditions(
        os.path.join(str(tmp_path), "runs", DEFERRED), DEFERRED, "d")
    assert bool(found) == case["counts"]


@pytest.mark.parametrize("case", FIXTURE["freezeReview"], ids=lambda c: c["label"])
def test_the_freeze_review_says_the_same_two_things(tmp_path, case):
    _plant(case["files"], str(tmp_path))
    notes = experiment_store.freeze_advisories(case["draft"], str(tmp_path))
    assert [n for n in notes if "a freeze would use" in n] \
        == ([case["earlierChoice"]] if case["earlierChoice"] else [])
    assert sum(n.startswith(FIXTURE["nothingToRunStart"]) for n in notes) \
        == sum("its run is refused" in n for n in notes) == int(case["nothingToRun"])
