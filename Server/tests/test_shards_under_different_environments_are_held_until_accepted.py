"""A fan-out whose shards did not all run under one environment is merged
only once the researcher accepts that.

Shards are consecutive slices of a run's records, and the records are in
condition order. So a difference between two shards' software or hardware is
a difference between conditions, which is the comparison a study reports. A
line in the methods saying "mixed" does not say that. The merge therefore
stops, names what differs and which conditions each shard ran, keeps the
partials, and merges when it is told the difference is accepted; the merged
run then records the difference, the acceptance, and the shard-to-condition
map (``notes.shardEnvironment``), and its ``substrate.json`` says which
shards ran under what.

Three kinds of difference, by what they mean (maintainer's ruling,
2026-12-09):

- the shards ran different things (the model, its revision, its precision,
  the sampling settings, the engine kind in ``substrate.json``): refused, and
  no acceptance changes that;
- the shards ran under different software or hardware (engine build,
  platform, Python, any library, CUDA, the card): held until accepted;
- only the operating system's build string differs: merged and recorded,
  without asking.

A panel's shards write no ``substrate.json``; theirs are held on what their
stamps name.
"""
import json
import os

import pytest

from steerlab_server.client import results_export
from steerlab_server.experiment import sharding

import test_a_merged_runs_methods_say_what_its_shards_ran_under as merged
import test_merged_run_states_what_its_shards_ran_under as ran


def _substrate(directory):
    with open(os.path.join(directory, "substrate.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _note(run):
    return ran._config(run)["notes"].get("shardEnvironment")


def _held(name, shards, root, **more):
    runs = os.path.join(root, "runs")
    before = sorted(set(os.listdir(runs)) - {".merge-staging"})
    with pytest.raises(sharding.ShardEnvironmentHeld) as held:
        sharding.merge_shard_runs(name, shards, root=root, **more)
    assert sorted(set(os.listdir(runs)) - {".merge-staging"}) == before, (
        "a held merge leaves no run directory")
    return held.value


CARDS = [{"shards": [0], "value": "card A"}, {"shards": [1], "value": "card B"}]


def _two_cards(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    merged._edit_substrate(shards[0], gpu="card A")
    merged._edit_substrate(shards[1], gpu="card B")
    return root, name, shards


# --- held ---------------------------------------------------------------------------------

@pytest.mark.parametrize("field, value, named", [
    ("gpu", "another card", "card"), ("cuda", "13.0", "CUDA"),
    ("torch", "2.9.0", "torch (as loaded)"),
    ("transformers", "4.51.0", "transformers (as loaded)"),
    ("python", "3.12.9", "Python (as loaded)")])
def test_shards_whose_environment_files_differ_are_held(
        tmp_path, monkeypatch, field, value, named):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    before = _substrate(shards[0])[field]
    merged._edit_substrate(shards[1], **{field: value})
    held = _held(name, shards, root)
    assert held.needs_acceptance == [named]
    assert held.differences == {named: [{"shards": [0], "value": before},
                                        {"shards": [1], "value": value}]}


def test_the_refusal_says_what_differs_which_conditions_each_shard_ran_and_how_to_go_on(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    held = _held(name, shards, root, job_id="job-7")
    said = str(held)
    assert said.startswith(
        "shard merge held for the researcher's acceptance: the shards of "
        f"'{name}' did not all run under one environment — card: card A "
        "(shard 0), card B (shard 1). ")
    conditions = held.shard_conditions
    assert [entry["shard"] for entry in conditions] == [0, 1]
    for entry in conditions:
        for ran_under in entry["conditions"]:
            assert f"{ran_under['condition']} ({ran_under['records']}" in said
    assert ("Shards are consecutive slices of the run, in condition order, so a "
            "difference between shards is a difference between conditions") in said
    assert "Each shard's own records are sound, and the shard partials are kept" in said
    assert held.repair_action == (
        "steerlab-server jobs merge job-7 --accept-mixed-environment")


def test_what_the_stamps_name_is_held_too(tmp_path, monkeypatch):
    """The engine build and a library ``substrate.json`` does not name. These
    were merged and recorded as mixed without asking."""
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    ran._edit_config(shards[1], lambda config: config.update(
        appVersion="worker-build-2",
        pythonEnvironment=merged._environment("2.8.0", numpy="2.1.0")))
    held = _held(name, shards, root)
    assert held.needs_acceptance == ["engine build", "library numpy"]


def test_a_loaded_library_is_named_once_when_the_stamp_names_it_too(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    ran._edit_config(shards[1], lambda config: config.update(
        pythonEnvironment=merged._environment("2.9.0")))
    merged._edit_substrate(shards[1], torch="2.9.0")
    assert _held(name, shards, root).needs_acceptance == ["library torch"]


def test_a_panels_shards_are_held_on_what_their_stamps_name(tmp_path, monkeypatch):
    merged._software(monkeypatch, "worker-build", "linux-x86_64", "2.8.0")
    target, shards = ran._panel_shards(tmp_path, monkeypatch)
    ran._edit_config(shards[1], lambda config: config.update(
        platform="linux-aarch64", pythonEnvironment=merged._environment("2.9.0")))
    held = _held("panel", shards, str(target))
    assert held.needs_acceptance == ["platform", "library torch"]


# --- accepted -----------------------------------------------------------------------------

def test_an_accepted_difference_is_merged_and_recorded(tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    held = _held(name, shards, root)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    note = _note(run)
    assert note["differs"] == {"card": CARDS}
    assert note["needsAcceptance"] == ["card"]
    assert note["accepted"]["differences"] == ["card"]
    assert note["accepted"]["at"].endswith("Z")
    assert note["shardConditions"] == held.shard_conditions
    with open(os.path.join(run, "generations.jsonl"), encoding="utf-8") as handle:
        records = len(handle.read().splitlines())
    assert sum(entry["records"] for shard in note["shardConditions"]
               for entry in shard["conditions"]) == records


def test_the_merged_environment_file_says_which_shards_ran_under_what(tmp_path, monkeypatch):
    """It was shard 0's copy, which is not what shard 1 ran under."""
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    one = _substrate(shards[0])
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    assert _substrate(run) == {**one, "gpu": None, "mixed": {"gpu": CARDS}}


def test_shards_under_one_environment_merge_as_they_did(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    with open(os.path.join(shards[0], "substrate.json"), "rb") as handle:
        one = handle.read()
    run = sharding.merge_shard_runs(name, shards, root=root)
    assert _note(run) is None
    with open(os.path.join(run, "substrate.json"), "rb") as handle:
        assert handle.read() == one


def test_accepting_where_nothing_differs_records_no_acceptance(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    assert _note(run) is None


# --- only the operating system's build ----------------------------------------------------

def test_an_operating_system_build_alone_is_merged_and_recorded_without_asking(
        tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    before = _substrate(shards[0])["platform"]
    merged._edit_substrate(shards[1], platform="Linux-6.1.0-9-x86_64")
    run = sharding.merge_shard_runs(name, shards, root=root)
    builds = [{"shards": [0], "value": before},
              {"shards": [1], "value": "Linux-6.1.0-9-x86_64"}]
    assert _note(run) == {
        "differs": {"operating-system build": builds}, "needsAcceptance": [],
        "shardConditions": _note(run)["shardConditions"]}
    assert _substrate(run)["platform"] is None
    assert _substrate(run)["mixed"] == {"platform": builds}


# --- refused whatever is accepted ---------------------------------------------------------

@pytest.mark.parametrize("field, value", [
    ("modelRevision", "another-revision"), ("engine", "another-engine"),
    ("dtype", "float16"), ("device", "cpu"), ("sampling", {"temperature": 9})])
def test_shards_that_ran_different_things_are_refused_whatever_is_accepted(
        tmp_path, monkeypatch, field, value):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    merged._edit_substrate(shards[1], **{field: value})
    for accept in (False, True):
        with pytest.raises(sharding.ShardMergeError,
                           match=f"'substrate.json' differs between shard 0 and "
                                 f"shard 1 in {field}") as refused:
            sharding.merge_shard_runs(name, shards, root=root,
                                      accept_mixed_environment=accept)
        assert not isinstance(refused.value, sharding.ShardEnvironmentHeld)


def test_what_ran_is_judged_before_where_it_ran(tmp_path, monkeypatch):
    """One refusal, not an acceptance followed by a refusal."""
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    merged._edit_substrate(shards[1], modelRevision="another-revision")
    with pytest.raises(sharding.ShardMergeError) as refused:
        sharding.merge_shard_runs(name, shards, root=root)
    assert not isinstance(refused.value, sharding.ShardEnvironmentHeld)


# --- finishing a half-written merge -------------------------------------------------------

def test_a_half_written_accepted_merge_is_finished(tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    accepted = _note(run)["accepted"]
    merged._half_written(run)
    assert sharding.complete_merged_run(name, run, shards, root=root) == ["report.json"]
    assert _note(run)["accepted"] == accepted


def test_a_half_written_merge_with_no_acceptance_on_record_is_not_finished(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    merged._half_written(run, lambda config: config["notes"].pop("shardEnvironment"))
    with pytest.raises(sharding.ShardEnvironmentHeld):
        sharding.complete_merged_run(name, run, shards, root=root)
    assert not os.path.exists(os.path.join(run, "report.json"))


def test_a_half_written_merge_whose_record_names_another_difference_is_refused(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)

    def another(config):
        config["notes"]["shardEnvironment"]["differs"]["card"][1]["value"] = "card C"
    merged._half_written(run, another)
    with pytest.raises(sharding.ShardMergeError, match="states notes.shardEnvironment"):
        sharding.complete_merged_run(name, run, shards, root=root)


# --- the methods --------------------------------------------------------------------------

def test_the_methods_say_what_differed_who_ran_what_and_that_it_was_accepted(
        tmp_path, monkeypatch):
    root, name, shards = _two_cards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    note = _note(run)
    lines, facts, _ = merged._exported(root, name, run)
    line = merged._line(lines, "Mixed environment")
    assert line.startswith(
        "- Mixed environment: the shards of this run did not all run under one "
        "environment. card: `card A` (shard 0); `card B` (shard 1). ")
    for shard in note["shardConditions"]:
        for entry in shard["conditions"]:
            assert f"`{entry['condition']}` ({entry['records']}" in line
    assert ("Shards are consecutive slices of the run, in condition order, so this "
            "difference lies between conditions") in line
    assert (f"The researcher accepted this before the shards were merged "
            f"({note['accepted']['at']})") in line
    assert line.endswith(results_export.MIXED_ENVIRONMENT)
    assert merged._line(lines, "Mixed software") is None
    merged._same_on_the_page(lines, facts, "Mixed environment")


def test_the_methods_say_an_operating_system_build_differed_and_nothing_was_asked(
        tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    merged._edit_substrate(shards[1], platform="Linux-6.1.0-9-x86_64")
    run = sharding.merge_shard_runs(name, shards, root=root)
    lines, facts, _ = merged._exported(root, name, run)
    line = merged._line(lines, "Mixed environment")
    assert "operating-system build: " in line
    assert line.endswith(
        "Only the operating system's build differs, which the merge records "
        "without asking.")
    assert "accepted" not in line
    merged._same_on_the_page(lines, facts, "Mixed environment")


def test_a_run_whose_shards_agree_has_no_such_line(tmp_path, monkeypatch):
    root, name, shards = merged._shards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root)
    lines, facts, _ = merged._exported(root, name, run)
    assert merged._line(lines, "Mixed environment") is None
    assert "Mixed environment" not in facts
