"""A merged run's ``config.json`` says what its shards ran under.

The merge writes the merged run's ``config.json`` itself. It used to ask the
workspace, at the time of the merge, what the run's seed policy and the
model's chat-template capabilities are. A panel file or a capability record
that changed after the shards finished then gave a merged run a stamp none of
its shards ran under, while the records beside it said otherwise.

Each shard's own ``config.json`` already states what it ran under. The merge
carries those statements forward, refuses a shard set that states two
different things, and leaves unknown what no shard states.
"""
import json
import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from steerlab_server.experiment import (model_capabilities as mc, multi_agent,
                                        panel_workflow, sampling, sharding)
from steerlab_server.experiment.manifest import Manifest

import test_panel_reads_follow_the_run_root as panel
import test_sharding as study


def _config(directory):
    with open(os.path.join(directory, "config.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _edit_config(directory, change):
    """Rewrite a SHARD's ``config.json``: the way these tests make a shard
    that stated something else, or one from before a field was stamped."""
    path = os.path.join(directory, "config.json")
    config = _config(directory)
    change(config)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, sort_keys=True)


def _write_record(root, switch, *, at="2026-01-01T00:00:00Z"):
    """A probed capability record in the workspace, as a run leaves one."""
    record = mc.heuristic(panel.MODEL, panel.REVISION)
    record["source"] = mc.SOURCE_PROBE
    record["probedBy"] = {"engine": "test", "version": "0", "at": at}
    record["detected"]["thinkingSwitch"] = switch
    record["recordHash"] = mc.record_hash(record)
    path = mc.record_path(panel.MODEL, panel.REVISION, str(root))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle)
    return record["recordHash"]


def _panel_shards(tmp_path, monkeypatch, *, ava=0.7):
    """Two finished shards of a panel study that is greedy by default, with
    one seat at ``ava``, its panel file pinned by hash in the manifest, and a
    probed capability record in the workspace."""
    import hashlib
    import steerlab_server.experiment.execution_reporting as reporting

    target, _ = panel._roots(tmp_path, monkeypatch)
    panel._write_panel(target, panel._scenario(ava=ava))
    panel._study(target, temperature=0.0)
    spec = target / "experiments/panel.json"
    raw = json.loads(spec.read_text())
    raw["samplesPerItem"] = 2
    raw["multiAgentScenarioHash"] = hashlib.sha256(
        (target / panel.PANEL).read_bytes()).hexdigest()
    spec.write_text(json.dumps(raw))
    _write_record(target, mc.SUPPORTED)
    manifest = Manifest.load("panel", str(target))
    monkeypatch.setattr(reporting, "advise_cross_substrate", lambda *a, **k: None)
    monkeypatch.setattr(multi_agent, "generate", lambda *a, **k: "out")
    model = SimpleNamespace(model_id=panel.MODEL, revision=panel.REVISION,
                            device="cpu")
    shards = [panel_workflow.run_multi_agent_study(
        "panel", manifest, model, str(target),
        shard=sharding.ShardSpec(index=index, count=2)) for index in range(2)]
    return target, shards


def _merge(target, shards):
    return sharding.merge_shard_runs("panel", shards, root=str(target))


# --- the workspace changes after the shards finish -------------------------------


def test_a_panel_changed_after_its_shards_finished_does_not_restamp_the_merge(
        tmp_path, monkeypatch):
    """Both shards ran with a warm seat and say derivedSHA256. The workspace's
    panel is then made greedy, and the capability record replaced; the
    manifest and the shards are untouched. The merged run says what the
    shards said, and its records and its panel snapshot still agree with it."""
    target, shards = _panel_shards(tmp_path, monkeypatch)
    before = [_config(directory) for directory in shards]
    assert [c["seedPolicy"] for c in before] == [sampling.DERIVED_SHA256] * 2
    assert all(c["notes"]["modelCapabilities"]["thinkingSwitch"] == mc.SUPPORTED
               for c in before)

    panel._write_panel(target, panel._scenario(ava=0.0))
    _write_record(target, mc.UNSUPPORTED, at="2026-02-02T00:00:00Z")

    merged = _merge(target, shards)
    config = _config(merged)
    assert config["seedPolicy"] == sampling.DERIVED_SHA256
    assert (config["notes"]["modelCapabilities"]
            == before[0]["notes"]["modelCapabilities"])
    # The merged run's own evidence, which the stamp now agrees with.
    with open(os.path.join(merged, "generations.jsonl"), encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    assert len(records) == 8
    assert {r["seedPolicy"] for r in records} == {"derivedSHA256", "greedy"}


def test_a_capability_record_changed_after_the_shards_does_not_restamp_the_merge(
        tmp_path, monkeypatch):
    """The capability record alone changes; nothing else does."""
    target, shards = _panel_shards(tmp_path, monkeypatch)
    stamped = _config(shards[0])["notes"]["modelCapabilities"]
    changed = _write_record(target, mc.UNSUPPORTED, at="2026-02-02T00:00:00Z")
    assert changed != stamped["recordHash"]

    config = _config(_merge(target, shards))
    assert config["notes"]["modelCapabilities"] == stamped
    assert config["seedPolicy"] == sampling.DERIVED_SHA256


def test_a_record_removed_after_the_shards_leaves_the_merged_note_in_place(
        tmp_path, monkeypatch):
    target, shards = _panel_shards(tmp_path, monkeypatch)
    stamped = _config(shards[0])["notes"]["modelCapabilities"]
    os.remove(mc.record_path(panel.MODEL, panel.REVISION, str(target)))
    assert _config(_merge(target, shards))["notes"]["modelCapabilities"] == stamped


# --- shards that state two different things ----------------------------------------


def test_shards_that_stamped_two_seed_policies_are_not_merged(tmp_path, monkeypatch):
    target, shards = _panel_shards(tmp_path, monkeypatch)
    _edit_config(shards[1], lambda c: c.update(seedPolicy=sampling.MANIFEST_SEEDS))
    with pytest.raises(sharding.ShardMergeRefusal) as refusal:
        _merge(target, shards)
    message = str(refusal.value)
    assert "seedPolicy" in message
    assert "shard(s) 0 recorded derivedSHA256" in message
    assert "shard(s) 1 recorded manifestSeeds" in message
    assert "fresh fan-out" in refusal.value.repair_action
    # Refused before anything was written: no merged run, no staging left.
    runs = sorted(os.listdir(target / "runs"))
    assert [entry for entry in runs if not entry.startswith(".")] == sorted(
        os.path.basename(directory) for directory in shards)


def test_shards_that_rendered_under_two_capability_readings_are_not_merged(
        tmp_path, monkeypatch):
    target, shards = _panel_shards(tmp_path, monkeypatch)
    _edit_config(shards[1], lambda c: c["notes"]["modelCapabilities"].update(
        thinkingSwitch=mc.UNSUPPORTED))
    with pytest.raises(sharding.ShardMergeRefusal) as refusal:
        _merge(target, shards)
    message = str(refusal.value)
    assert "thinkingSwitch" in message
    assert f"shard(s) 0 recorded {mc.SUPPORTED}" in message
    assert f"shard(s) 1 recorded {mc.UNSUPPORTED}" in message


def test_shards_that_ran_in_two_precisions_are_not_merged(tmp_path, monkeypatch):
    target, shards = _panel_shards(tmp_path, monkeypatch)
    _edit_config(shards[0], lambda c: c.update(dtype="bfloat16"))
    _edit_config(shards[1], lambda c: c.update(dtype="float16"))
    with pytest.raises(sharding.ShardMergeRefusal) as refusal:
        _merge(target, shards)
    message = str(refusal.value)
    assert "dtype" in message
    assert "shard(s) 0 recorded bfloat16" in message
    assert "shard(s) 1 recorded float16" in message


# --- what differs between shards without being a different reading -------------------


def test_shards_that_each_probed_the_same_template_still_merge(tmp_path, monkeypatch):
    """A record's hash covers the time it was probed. Two shards started
    together on a workspace with no record each write one, so their stamps
    name two record hashes for one template and one set of facts. That is
    one reading: the merge goes through, the facts are carried, and the
    record no single shard set agreed on is left unnamed."""
    target, shards = _panel_shards(tmp_path, monkeypatch)
    _edit_config(shards[1], lambda c: c["notes"]["modelCapabilities"].update(
        recordHash="f" * 64, record="/elsewhere/prompts/models/record.json"))
    facts = dict(_config(shards[0])["notes"]["modelCapabilities"])

    note = _config(_merge(target, shards))["notes"]["modelCapabilities"]
    assert note["recordHash"] is None and note["record"] is None
    for key in ("record", "recordHash"):
        facts.pop(key)
        note.pop(key)
    assert note == facts and note["thinkingSwitch"] == mc.SUPPORTED


# --- shards that do not state a field ---------------------------------------------


def test_shards_from_before_the_capability_note_merge_without_one(
        tmp_path, monkeypatch):
    """No shard says what it rendered under, so the merged run does not
    either: the workspace's record today is not evidence of it."""
    target, shards = _panel_shards(tmp_path, monkeypatch)
    for directory in shards:
        _edit_config(directory, lambda c: c["notes"].pop("modelCapabilities"))
    assert "modelCapabilities" not in _config(_merge(target, shards))["notes"]


def test_one_shard_without_the_note_leaves_the_merged_run_without_it(
        tmp_path, monkeypatch):
    target, shards = _panel_shards(tmp_path, monkeypatch)
    _edit_config(shards[1], lambda c: c["notes"].pop("modelCapabilities"))
    assert "modelCapabilities" not in _config(_merge(target, shards))["notes"]


def test_a_fact_one_shards_note_lacks_is_not_stated_for_the_run(tmp_path, monkeypatch):
    """Every shard has a note, and one of them does not state one fact. The
    merged note states the rest; shard 0's word for that fact is not the
    run's."""
    target, shards = _panel_shards(tmp_path, monkeypatch)
    _edit_config(shards[1], lambda c: c["notes"]["modelCapabilities"].pop(
        "effortVariableRead"))
    stated = dict(_config(shards[0])["notes"]["modelCapabilities"])
    assert "effortVariableRead" in stated
    note = _config(_merge(target, shards))["notes"]["modelCapabilities"]
    assert "effortVariableRead" not in note
    stated.pop("effortVariableRead")
    assert note == stated


def test_a_key_the_shards_notes_do_not_share_is_left_out(tmp_path, monkeypatch):
    """A key this engine does not compare (one a later release adds) is
    carried when the shards agree on it, and left out when they do not."""
    target, shards = _panel_shards(tmp_path, monkeypatch)
    _edit_config(shards[0], lambda c: c["notes"]["modelCapabilities"].update(
        laterKey="one", sharedKey="same"))
    _edit_config(shards[1], lambda c: c["notes"]["modelCapabilities"].update(
        laterKey="two", sharedKey="same"))
    note = _config(_merge(target, shards))["notes"]["modelCapabilities"]
    assert "laterKey" not in note and note["sharedKey"] == "same"


@pytest.mark.parametrize("without", [0, 1])
def test_a_record_one_shard_does_not_name_is_null_whichever_shard_it_is(
        tmp_path, monkeypatch, without):
    target, shards = _panel_shards(tmp_path, monkeypatch)
    _edit_config(shards[without], lambda c: c["notes"]["modelCapabilities"].pop(
        "recordHash"))
    note = _config(_merge(target, shards))["notes"]["modelCapabilities"]
    assert "recordHash" in note and note["recordHash"] is None
    assert note["thinkingSwitch"] == mc.SUPPORTED


def test_a_key_only_a_later_shard_states_is_left_out(tmp_path, monkeypatch):
    target, shards = _panel_shards(tmp_path, monkeypatch)
    _edit_config(shards[1], lambda c: c["notes"]["modelCapabilities"].update(
        laterKey="two"))
    assert "laterKey" not in _config(_merge(target, shards))["notes"]["modelCapabilities"]


def test_shards_stamped_under_two_sets_of_overrides_are_not_merged(
        tmp_path, monkeypatch):
    """An override set in the workspace between two shards' starts."""
    target, shards = _panel_shards(tmp_path, monkeypatch)
    _edit_config(shards[1], lambda c: c["notes"]["modelCapabilities"].update(
        overrides={"systemRole": "unsupported"}))
    with pytest.raises(sharding.ShardMergeRefusal) as refusal:
        _merge(target, shards)
    assert "notes.modelCapabilities.overrides" in str(refusal.value)
    assert 'shard(s) 1 recorded {"systemRole":"unsupported"}' in str(refusal.value)


def test_one_shard_without_a_seed_policy_does_not_let_another_speak_for_the_run(
        tmp_path, monkeypatch):
    """Shard 0 states a policy and shard 1 states none: the run's policy is
    read from its turns, which here show a seeded turn."""
    target, shards = _panel_shards(tmp_path, monkeypatch)
    _edit_config(shards[0], lambda c: c.update(seedPolicy=sampling.MANIFEST_SEEDS))
    _edit_config(shards[1], lambda c: c.update(seedPolicy=None))
    assert _config(_merge(target, shards))["seedPolicy"] == sampling.DERIVED_SHA256


@pytest.mark.parametrize("ava, expected", [(0.7, sampling.DERIVED_SHA256),
                                           (0.0, sampling.MANIFEST_SEEDS)])
def test_a_panel_whose_shards_state_no_seed_policy_takes_it_from_its_turns(
        tmp_path, monkeypatch, ava, expected):
    """The turn records say which turns drew a seed, and the merge reads
    them; the panel file in the workspace, changed since, is not asked."""
    target, shards = _panel_shards(tmp_path, monkeypatch, ava=ava)
    for directory in shards:
        _edit_config(directory, lambda c: c.update(seedPolicy=None))
    panel._write_panel(target, panel._scenario(ava=0.7 if ava == 0.0 else 0.0))
    assert _config(_merge(target, shards))["seedPolicy"] == expected


# --- an ordinary study ----------------------------------------------------------------


@contextmanager
def _half_precision_model(model_id, revision=None):
    yield SimpleNamespace(model_id=model_id, revision=revision or "abc",
                          dtype="bfloat16")


def _study_shards(tmp_path, monkeypatch, name="carried", system_prompt=None):
    root = str(tmp_path)
    prompts = study._study_fixture(root, name)
    if system_prompt is not None:
        raw = study.es.load_raw(name, root)
        raw["systemPrompt"] = system_prompt
        study.es.save_raw(raw, root)
    directories = []
    for index in range(2):
        study._patch_study_fakes(monkeypatch, study._seed_sensitive_generate())
        directories.append(study.tasks.run(
            name, prompts, root, model_provider=_half_precision_model,
            log=lambda *_: None, shard=sharding.ShardSpec(index, 2)))
    return root, name, directories


def test_a_merged_study_run_states_the_precision_its_shards_ran_in(
        tmp_path, monkeypatch):
    """The merge loads no model, and used to stamp no precision at all."""
    root, name, shards = _study_shards(tmp_path, monkeypatch)
    assert [_config(d)["dtype"] for d in shards] == ["bfloat16"] * 2
    merged = sharding.merge_shard_runs(name, shards, root=root)
    config = _config(merged)
    assert config["dtype"] == "bfloat16"
    assert config["seedPolicy"] == sampling.DERIVED_SHA256
    # What the merge itself decides is still the merge's.
    assert config["runId"] == os.path.basename(merged)
    assert config["runType"] == "run"


def test_a_study_whose_shards_state_no_seed_policy_takes_it_from_its_manifest(
        tmp_path, monkeypatch):
    """An ordinary study's policy is a rule of its manifest, which the
    shards' hash matched and their records were held to."""
    root, name, shards = _study_shards(tmp_path, monkeypatch)
    for directory in shards:
        _edit_config(directory, lambda c: c.update(seedPolicy=None))
    merged = sharding.merge_shard_runs(name, shards, root=root)
    assert _config(merged)["seedPolicy"] == sampling.DERIVED_SHA256
    with open(os.path.join(merged, "generations.jsonl"), encoding="utf-8") as handle:
        stated = {json.loads(line).get("seedPolicy") for line in handle if line.strip()}
    assert sampling.DERIVED_SHA256 in stated


def test_a_precision_one_shard_does_not_state_is_not_stated_for_the_run(
        tmp_path, monkeypatch):
    """One shard's word is not the run's: the other may have run otherwise."""
    root, name, shards = _study_shards(tmp_path, monkeypatch)
    _edit_config(shards[1], lambda c: c.update(dtype=None))
    assert _config(sharding.merge_shard_runs(name, shards, root=root))["dtype"] is None


def test_a_merge_writes_no_advisory_its_shards_did_not(tmp_path, monkeypatch):
    """The merge used to judge the study against the workspace's capability
    record of the day and append what it found to the merged run's
    advisories. A record written after the shards ran put an advisory in a
    merged run that no shard had raised."""
    root, name, shards = _study_shards(tmp_path, monkeypatch,
                                       system_prompt="Answer in one sentence.")
    for directory in shards:
        # A shard set that raised no advisory. (This environment may have
        # raised one of its own, about its installed packages.)
        advisories = os.path.join(directory, "advisories.txt")
        if os.path.exists(advisories):
            os.remove(advisories)
        assert "modelCapabilities" not in _config(directory)["notes"]
    model_id = study.es.load_raw(name, root)["modelID"]
    # Written after the shards: a probed record of a template with no system
    # role, which draws an advisory for a study that declares a system prompt.
    record = mc.heuristic(model_id, "abc")
    record["source"] = mc.SOURCE_PROBE
    record["detected"]["systemRole"] = mc.UNSUPPORTED
    record["recordHash"] = mc.record_hash(record)
    path = mc.record_path(model_id, "abc", root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle)

    merged = sharding.merge_shard_runs(name, shards, root=root)
    assert not os.path.exists(os.path.join(merged, "advisories.txt"))
    assert "modelCapabilities" not in _config(merged)["notes"]
