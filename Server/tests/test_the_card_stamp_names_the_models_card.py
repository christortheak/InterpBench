"""``substrate.json`` names the card the model ran on.

It named CUDA device 0 whenever the process could see a card: a model placed
on device 1 was stamped with device 0's name, and a model on the CPU of a
machine with a card was stamped as having run on the card. A fan-out's merge
reads this stamp to tell whether its shards ran on one kind of card, so it
could ask about a difference that was not there and miss one that was.

``gpu`` is now the card or cards the model's weights are on, and nothing
when they are on none. ``visibleGPUs`` is every card the process could see,
kept apart from it; a panel, which has no one model, states only that.
"""
import json
import os

import pytest
import torch

from steerlab_server.experiment import execution_reporting, sharding

import test_a_merged_runs_methods_say_what_its_shards_ran_under as merged
import test_merged_run_states_what_its_shards_ran_under as ran
import test_shards_under_different_environments_are_held_until_accepted as held

SAMPLING = {"dtype": "bfloat16", "device": "cuda:1", "temperature": 0.0}


class _Model:
    model_id, revision = "org/model", "abc"

    def __init__(self, device=None, placed=None):
        if device is not None:
            self.device = torch.device(device)
        if placed is not None:
            self.model = type("Inner", (), {"hf_device_map": placed})()


def _cards(monkeypatch, names, current=0):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(names))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(names))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index=None: names[index])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)


def _stamped(tmp_path, model, sampling=SAMPLING):
    execution_reporting.write_substrate(model, str(tmp_path), sampling)
    with open(tmp_path / "substrate.json", encoding="utf-8") as handle:
        return json.load(handle)


# --- what is stamped ----------------------------------------------------------------------

def test_a_model_on_the_second_card_is_stamped_with_the_second_card(tmp_path, monkeypatch):
    _cards(monkeypatch, ["card A", "card B"])
    stamp = _stamped(tmp_path, _Model("cuda:1"))
    assert stamp["gpu"] == "card B"
    assert stamp["visibleGPUs"] == ["card A", "card B"]


def test_a_model_on_the_first_card_is_stamped_as_it_always_was(tmp_path, monkeypatch):
    _cards(monkeypatch, ["card A", "card B"])
    assert _stamped(tmp_path, _Model("cuda:0"))["gpu"] == "card A"


def test_a_device_with_no_index_is_the_current_one(tmp_path, monkeypatch):
    _cards(monkeypatch, ["card A", "card B"], current=1)
    assert _stamped(tmp_path, _Model("cuda"))["gpu"] == "card B"


def test_a_model_spread_over_cards_names_each(tmp_path, monkeypatch):
    _cards(monkeypatch, ["card A", "card B", "card C"])
    placed = {"embed": 2, "layers.0": 0, "layers.1": "cuda:2", "head": "cpu", "rest": "disk"}
    # The first parameter's device is one of them and does not speak for all.
    assert _stamped(tmp_path, _Model("cuda:0", placed))["gpu"] == "card A, card C"


def test_a_model_on_the_processor_of_a_machine_with_cards_ran_on_no_card(
        tmp_path, monkeypatch):
    _cards(monkeypatch, ["card A"])
    stamp = _stamped(tmp_path, _Model("cpu"))
    assert stamp["gpu"] is None
    assert stamp["visibleGPUs"] == ["card A"]
    assert stamp["cuda"] == torch.version.cuda     # the build's, as before


def test_a_machine_with_no_card(tmp_path, monkeypatch):
    _cards(monkeypatch, [])
    stamp = _stamped(tmp_path, _Model("cpu"))
    assert (stamp["gpu"], stamp["visibleGPUs"], stamp["cuda"]) == (None, [], None)


@pytest.mark.parametrize("model", [None, _Model("cuda:1")])
def test_a_panel_states_the_cards_it_could_see_and_claims_none(tmp_path, monkeypatch, model):
    """A panel's seats may name different models; there is no one model
    whose card this file could name."""
    _cards(monkeypatch, ["card A", "card B"])
    stamp = _stamped(tmp_path, model, sampling=None)
    assert stamp["gpu"] is None
    assert stamp["visibleGPUs"] == ["card A", "card B"]
    assert "modelID" not in stamp


def test_a_model_that_does_not_say_where_it_is_claims_no_card(tmp_path, monkeypatch):
    _cards(monkeypatch, ["card A"])
    assert _stamped(tmp_path, _Model())["gpu"] is None


def test_a_card_that_will_not_give_its_name_does_not_stop_the_run(tmp_path, monkeypatch):
    """Every visible card is asked its name now, and not device 0 alone: one
    that fails, which the model may not even be on, must not fail the run
    where it writes this file."""
    _cards(monkeypatch, ["card A", "card B"])

    def name(index=None):
        if index == 0:
            raise RuntimeError("device 0 is not answering")
        return "card B"
    monkeypatch.setattr(torch.cuda, "get_device_name", name)
    stamp = _stamped(tmp_path, _Model("cuda:1"))
    assert stamp["gpu"] == "card B"
    assert stamp["visibleGPUs"] == ["device 0 (name unavailable)", "card B"]


# --- what the merge then sees -------------------------------------------------------------

def _shards(tmp_path, monkeypatch, *stamps):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    for shard, stamp in zip(shards, stamps):
        merged._edit_substrate(shard, **stamp)
    return root, name, shards


def test_one_first_card_and_two_cards_the_models_ran_on_is_asked_about(
        tmp_path, monkeypatch):
    """Device 0 is the same card on both nodes; the models ran on device 1."""
    root, name, shards = _shards(
        tmp_path, monkeypatch,
        {"gpu": "card B", "visibleGPUs": ["card A", "card B"]},
        {"gpu": "card C", "visibleGPUs": ["card A", "card C"]})
    waits = held._held(name, shards, root)
    assert waits.needs_acceptance == ["card"]
    assert waits.differences["card"] == [
        {"shards": [0], "value": "card B"}, {"shards": [1], "value": "card C"}]


def test_one_card_the_models_ran_on_is_not_called_two(tmp_path, monkeypatch):
    """The reverse: device 0 differs, and both models ran on the same kind
    of card. What differs is what the shards could see, and it is named as
    that."""
    root, name, shards = _shards(
        tmp_path, monkeypatch,
        {"gpu": "card C", "visibleGPUs": ["card A", "card C"]},
        {"gpu": "card C", "visibleGPUs": ["card B", "card C"]})
    waits = held._held(name, shards, root)
    assert waits.needs_acceptance == ["visible cards"]
    assert "card" not in waits.differences
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    with open(os.path.join(run, "substrate.json"), encoding="utf-8") as handle:
        stamp = json.load(handle)
    assert stamp["gpu"] == "card C" and stamp["visibleGPUs"] is None
    assert list(stamp["mixed"]) == ["visibleGPUs"]


def test_shards_that_saw_and_used_the_same_cards_merge_unasked(tmp_path, monkeypatch):
    root, name, shards = _shards(
        tmp_path, monkeypatch,
        *[{"gpu": "card B", "visibleGPUs": ["card A", "card B"]}] * 2)
    run = sharding.merge_shard_runs(name, shards, root=root)
    assert ran._config(run)["notes"].get("shardEnvironment") is None


def test_a_panels_shards_that_saw_different_cards_are_asked_about(tmp_path, monkeypatch):
    target, shards = ran._panel_shards(tmp_path, monkeypatch)
    merged._edit_substrate(shards[0], gpu=None, visibleGPUs=["card A", "card B"])
    merged._edit_substrate(shards[1], gpu=None, visibleGPUs=["card A", "card C"])
    waits = held._held("panel", shards, str(target))
    assert waits.needs_acceptance == ["visible cards"]
    assert 'visible cards: ["card A", "card B"] (shard 0), ["card A", "card C"] (shard 1)' in str(waits)
