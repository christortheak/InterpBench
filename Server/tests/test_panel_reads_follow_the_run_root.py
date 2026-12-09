"""What a panel run reads about its panel, it reads under the root it was handed.

Two reads were left on the process root (``STEERLAB_ROOT``, or the working
directory) after a panel's agent files were moved to the run's root:

* the seed policy a new run's ``config.json`` stamps, which asks the panel
  file whether any speaking seat runs above temperature 0;
* whether a seat that asks to think is taken to think, when the turn's model
  cannot be probed for it (its tokenizer carries no chat template, or the
  probe fails): a probed capability record in the workspace.

Both are pinned here with the process root pointed at another directory.
"""
import contextlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from steerlab_server.experiment import (model_capabilities as mc, model_variant,
                                        multi_agent, sampling, tasks)

MODEL = "test/qwen-panel"
REVISION = "a" * 40
PANEL = "prompts/panels/panel.json"


def _scenario(*, ava=None, ben=None, agent_path=None):
    seats = [multi_agent.Agent(id="a", name="Ava", base_model_id=MODEL,
                               temperature=ava, variant_artifact_path=agent_path),
             multi_agent.Agent(id="b", name="Ben", base_model_id=MODEL,
                               temperature=ben)]
    return multi_agent.Scenario(
        name="p", base_model_id=MODEL, agents=seats,
        turns=[multi_agent.Turn(id="t1", title="Ava speaks", speaker_agent_id="a",
                                prompt_template="Speak.", output_label="ava1",
                                routing="all"),
               multi_agent.Turn(id="t2", title="Ben replies", speaker_agent_id="b",
                                prompt_template="Ava said {{outputs.ava1}}",
                                output_label="ben1", routing="all")])


def _write_panel(root, scenario):
    path = Path(root) / PANEL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(multi_agent._scenario_to_dict(scenario)))


def _roots(tmp_path, monkeypatch):
    target, engine = tmp_path / "target", tmp_path / "engine-root"
    target.mkdir()
    engine.mkdir()
    monkeypatch.setenv("STEERLAB_ROOT", str(engine))
    return target, engine


def _study(target, *, temperature):
    for sub in ("experiments", "runs"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    spec = {"name": "panel", "modelID": MODEL, "modelRevision": REVISION,
            "studyKind": "multiAgent", "multiAgentScenarioPath": PANEL,
            "samplesPerItem": 1, "temperature": temperature, "seeds": [0],
            "seedPolicy": "derivedSHA256"}
    (target / "experiments/panel.json").write_text(json.dumps(spec))


@contextlib.contextmanager
def _model(model_id, revision=None):
    yield SimpleNamespace(model_id=model_id, revision=revision or REVISION,
                          device="cpu")


def _run(target, monkeypatch):
    """Run the panel study from the run's own entry, with ``config.json``
    written for real. Returns (config, turn records of the configured arm)."""
    import steerlab_server.experiment.execution_reporting as reporting
    monkeypatch.setattr(reporting, "advise_cross_substrate", lambda *a, **k: None)
    monkeypatch.setattr(multi_agent, "generate", lambda *a, **k: "out")
    run_dir = tasks.run("panel", None, str(target), model_provider=_model,
                        log=lambda *_: None)
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as handle:
        config = json.load(handle)
    # The turn records themselves: a greedy turn's ``seed`` is None there
    # (the run's flattened ``generations.jsonl`` writes 0 for it).
    with open(os.path.join(run_dir, "configured", "turns.jsonl"),
              encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    return config, records


# --- the seed policy config.json stamps ------------------------------------------


def test_a_greedy_panel_study_with_a_warm_seat_stamps_derived_seeds(
        tmp_path, monkeypatch):
    """The study is at temperature 0 and one seat declares 0.7: that seat's
    turns draw derived seeds, and the run's stamp says so. Read under the
    process root, the panel was not found and the stamp said manifestSeeds."""
    target, _ = _roots(tmp_path, monkeypatch)
    _write_panel(target, _scenario(ava=0.7))
    _study(target, temperature=0.0)
    assert sampling.run_seed_policy(
        SimpleNamespace(study_kind="multiAgent", temperature=0.0,
                        multi_agent_scenario_path=PANEL),
        str(target)) == sampling.DERIVED_SHA256
    config, records = _run(target, monkeypatch)
    assert config["seedPolicy"] == sampling.DERIVED_SHA256
    # The stamp agrees with what the turns did: Ava's turn drew a seed, and
    # Ben's, at the study's temperature 0, drew none.
    ava, ben = records
    assert (ava["turnID"], ava["temperature"]) == ("t1", 0.7)
    assert ava["seed"] is not None and ben["seed"] is None


def test_a_warm_panel_study_whose_seats_are_all_greedy_stamps_manifest_seeds(
        tmp_path, monkeypatch):
    """The reverse: the study is above 0 and every speaking seat declares 0,
    so no turn draws a seed."""
    target, _ = _roots(tmp_path, monkeypatch)
    _write_panel(target, _scenario(ava=0.0, ben=0.0))
    _study(target, temperature=0.7)
    config, records = _run(target, monkeypatch)
    assert config["seedPolicy"] == sampling.MANIFEST_SEEDS
    assert len(records) == 2
    assert all(r["temperature"] == 0.0 and r["seed"] is None for r in records)


def test_a_stale_panel_under_the_process_root_does_not_decide_the_stamp(
        tmp_path, monkeypatch):
    target, engine = _roots(tmp_path, monkeypatch)
    _write_panel(target, _scenario(ava=0.7))
    _write_panel(engine, _scenario())  # no seat declares a temperature
    _study(target, temperature=0.0)
    config, _ = _run(target, monkeypatch)
    assert config["seedPolicy"] == sampling.DERIVED_SHA256


# --- whether a seat that asks to think is taken to think ----------------------------


def _write_probe(root, switch):
    """A probed capability record, as a run's ``ensure_record`` leaves one."""
    record = mc.heuristic(MODEL, REVISION)
    record["source"] = mc.SOURCE_PROBE
    record["detected"]["thinkingSwitch"] = switch
    record["recordHash"] = mc.record_hash(record)
    path = Path(mc.record_path(MODEL, REVISION, str(root)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def _thinking_seat(target):
    agent = Path(target) / "runs/model-variants/thinker/model-variant.json"
    agent.parent.mkdir(parents=True, exist_ok=True)
    agent.write_text(json.dumps(model_variant.ModelVariant(
        name="thinker", base_model_id=MODEL, qwen_thinking_enabled=True).to_dict()))
    return _scenario(agent_path="runs/model-variants/thinker/model-variant.json")


def _play(tmp_path, target, scenario, monkeypatch):
    calls = []

    def generate(model, prompt, **kwargs):
        calls.append(kwargs)
        return "out"

    monkeypatch.setattr(multi_agent, "generate", generate)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # A model the turn cannot probe (here, one with no tokenizer; in a real
    # run, one whose tokenizer carries no chat template or whose probe
    # fails): it asks the workspace's record.
    multi_agent.run_scenario(SimpleNamespace(model_id=MODEL, revision=REVISION),
                             scenario, run_dir=str(run_dir), temperature=0.0,
                             root=str(target))
    with open(run_dir / "turns.jsonl", encoding="utf-8") as handle:
        return calls, [json.loads(line) for line in handle if line.strip()]


def test_the_runs_own_capability_record_says_the_seat_cannot_think(
        tmp_path, monkeypatch):
    """The study's workspace holds a probed record saying the template has
    no thinking switch; the process root holds none. The seat is not taken
    to think. Read under the process root, it was."""
    target, _ = _roots(tmp_path, monkeypatch)
    _write_probe(target, mc.UNSUPPORTED)
    calls, turns = _play(tmp_path, target, _thinking_seat(target), monkeypatch)
    assert calls[0]["qwen_thinking_enabled"] is False
    assert turns[0]["reasoningEffort"] == "off"
    assert multi_agent.seat_template(
        SimpleNamespace(model_id=MODEL, revision=REVISION), str(target)) is False


def test_a_record_under_the_process_root_does_not_clear_the_seat(
        tmp_path, monkeypatch):
    """The reverse: only the process root's record says the template cannot
    think. It is not this run's workspace, and the seat thinks."""
    target, engine = _roots(tmp_path, monkeypatch)
    _write_probe(engine, mc.UNSUPPORTED)
    calls, turns = _play(tmp_path, target, _thinking_seat(target), monkeypatch)
    assert calls[0]["qwen_thinking_enabled"] is True
    assert turns[0]["reasoningEffort"] != "off"


def test_the_turn_and_the_check_before_a_run_is_continued_read_one_record(
        tmp_path, monkeypatch):
    """Both ask whether the seat thinks, and both now ask the same record."""
    target, _ = _roots(tmp_path, monkeypatch)
    _write_probe(target, mc.UNSUPPORTED)
    scenario = _thinking_seat(target)
    assert multi_agent.panel_rule_changes(
        scenario, study_effort="off", study_temperature=0.0, root=str(target),
        study_revision=REVISION) == []
    calls, _ = _play(tmp_path, target, scenario, monkeypatch)
    assert calls[0]["qwen_thinking_enabled"] is False


# --- the stamp a shard merge writes -------------------------------------------------


def test_a_merged_panel_run_stamps_the_seed_policy_its_shards_stamped(
        tmp_path, monkeypatch):
    """The merge writes the merged run's ``config.json`` itself. It was
    written without the root the merge was handed, so a sharded panel run's
    shards said derivedSHA256 and the run merged from them manifestSeeds."""
    import steerlab_server.experiment.execution_reporting as reporting
    from steerlab_server.experiment import panel_workflow, sharding
    from steerlab_server.experiment.manifest import Manifest

    target, _ = _roots(tmp_path, monkeypatch)
    _write_panel(target, _scenario(ava=0.7))
    _study(target, temperature=0.0)
    raw = json.loads((target / "experiments/panel.json").read_text())
    raw["samplesPerItem"] = 2
    (target / "experiments/panel.json").write_text(json.dumps(raw))
    manifest = Manifest.load("panel", str(target))
    monkeypatch.setattr(reporting, "advise_cross_substrate", lambda *a, **k: None)
    monkeypatch.setattr(multi_agent, "generate", lambda *a, **k: "out")
    model = SimpleNamespace(model_id=MODEL, revision=REVISION, device="cpu")

    shards = [panel_workflow.run_multi_agent_study(
        "panel", manifest, model, str(target),
        shard=sharding.ShardSpec(index=index, count=2)) for index in range(2)]
    merged = sharding.merge_shard_runs("panel", shards, root=str(target))

    def stamp(directory):
        with open(os.path.join(directory, "config.json"), encoding="utf-8") as handle:
            return json.load(handle)["seedPolicy"]

    assert [stamp(directory) for directory in shards] == [sampling.DERIVED_SHA256] * 2
    assert stamp(merged) == sampling.DERIVED_SHA256
