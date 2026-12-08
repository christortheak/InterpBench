"""A capability battery finds an agent's file where the measured arm finds it.

A study that pins an agent by path, with no copy of the agent embedded in
the manifest (older manifests), may carry a path recorded on another
machine: an absolute path that names nothing here, though the same
``runs/…`` file sits in this workspace. The measured generations and the
check before the model loads rebase such a path onto the workspace
(``paths.resolve_artifact``). The two capability batteries joined it as it
stood, so the agent was measured while both batteries skipped it with "No
such file": the run had no capability control for that agent, and the
validation battery recorded an error for it.
"""
import hashlib
import json
import os

import steerlab_server.experiment.generate as _owner_generate
from steerlab_server.experiment import (experiment_store as store, run_workflow,
                                        validation_workflow)
from steerlab_server.experiment.manifest import Manifest

import test_agent_create as base
from test_agent_effort_paths import MODEL, PROMPT, REVISION, effort_llama

BATTERY = ('{"prompt": "example selected", "answer": "example"}\n'
           '{"prompt": "selected example", "answer": "selected"}\n')
AGENT = "runs/model-variants/steered/model-variant.json"
#: The agent's path as another machine recorded it.
ELSEWHERE = "/another-machine/Workspace/" + AGENT


def _workspace(tmp_path):
    """A workspace holding the agent's file and its vector. Returns (root,
    the agent file's hash)."""
    root = tmp_path / "ws"
    root.mkdir()
    reference, _ = base.make_vector(root, model=MODEL, revision=REVISION, name="fear")
    agent = root / AGENT
    agent.parent.mkdir(parents=True, exist_ok=True)
    agent.write_text(json.dumps({
        "name": "steered", "baseModelID": MODEL, "baseRevision": REVISION,
        "promptMode": "chatAssistant", "alphaInNormUnits": False,
        "injections": [{"concept": "fear", "vectorArtifactID": reference,
                        "layer": 0, "alpha": 2.0}]}))
    battery = root / "prompts" / "batteries" / "basic.jsonl"
    battery.parent.mkdir(parents=True, exist_ok=True)
    battery.write_text(BATTERY)
    return root, hashlib.sha256(agent.read_bytes()).hexdigest()


def _lines(run_dir, name):
    with open(os.path.join(run_dir, name), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_the_battery_in_a_run_scores_an_agent_named_by_another_machines_path(
        tmp_path):
    root, agent_hash = _workspace(tmp_path)
    store.create("study", model_id=MODEL, revision=REVISION, root=str(root))
    raw = store.load_raw("study", str(root))
    # Pinned by path and hash alone: no embedded copy of the agent.
    raw["variantConditions"] = [{"name": "steered", "artifactPath": ELSEWHERE,
                                 "artifactHash": agent_hash}]
    raw.update({"seeds": [0], "maxTokens": 2, "temperature": 0.0,
                "capabilityBatteryFile": "prompts/batteries/basic.jsonl",
                "capabilityBatteryHash": hashlib.sha256(
                    BATTERY.encode()).hexdigest()})
    store.save_raw(raw, str(root))
    prompts = root / "prompts.jsonl"
    prompts.write_text(json.dumps({"id": "item-0", "prompt": PROMPT}) + "\n")
    logs = []
    run_dir = run_workflow._run_impl(
        "study", Manifest.load("study", str(root)), effort_llama(), str(root),
        str(prompts), None, logs.append)
    # The arm was measured…
    measured = [r for r in _lines(run_dir, "generations.jsonl")
                if r["condition"] == "steered"]
    assert len(measured) == 1 and not measured[0].get("error")
    # …and the battery scored it too.
    assert {r["condition"] for r in _lines(run_dir, "battery.jsonl")} == {
        "baseline", "steered"}
    assert not [line for line in logs if "battery" in line and "skipped" in line]
    with open(os.path.join(run_dir, "report.json"), encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["conditions"]["steered"]["capabilityBattery"]["itemCount"] == 2


def test_the_validation_battery_scores_an_agent_named_by_another_machines_path(
        tmp_path, monkeypatch):
    root, agent_hash = _workspace(tmp_path)
    manifest = Manifest.from_dict({
        "name": "study", "modelID": MODEL, "modelRevision": REVISION,
        "capabilityBatteryFile": "prompts/batteries/basic.jsonl",
        "variantConditions": [{"name": "steered", "artifactPath": ELSEWHERE,
                               "artifactHash": agent_hash}]})
    seen = []

    def generate(model, prompt, **kwargs):
        seen.append(bool(kwargs.get("injections")))
        return "example"

    monkeypatch.setattr(_owner_generate, "generate", generate)
    rows = validation_workflow._battery_results(manifest, object(), str(root),
                                                lambda *_: None)
    row = {r["condition"]: r for r in rows}["steered"]
    assert "error" not in row and row["total"] == 2
    assert seen == [False, False, True, True]


def test_a_path_that_resolves_as_written_is_not_moved(tmp_path, monkeypatch):
    """The rebase is a fallback: an absolute path that names a file here is
    read where it is, even when the workspace holds one at the same tail."""
    root, _ = _workspace(tmp_path)
    other = tmp_path / "other" / AGENT
    other.parent.mkdir(parents=True, exist_ok=True)
    # The same agent under another name, so the two files can be told apart.
    document = json.loads((root / AGENT).read_text())
    other.write_text(json.dumps({**document, "systemPrompt": "OTHER"}))
    manifest = Manifest.from_dict({
        "name": "study", "modelID": MODEL, "modelRevision": REVISION,
        "capabilityBatteryFile": "prompts/batteries/basic.jsonl",
        "variantConditions": [{"name": "steered", "artifactPath": str(other),
                               "artifactHash": "x"}]})
    prompts = []

    def generate(model, prompt, **kwargs):
        prompts.append(kwargs.get("system_prompt"))
        return "example"

    monkeypatch.setattr(_owner_generate, "generate", generate)
    validation_workflow._battery_results(manifest, object(), str(root),
                                         lambda *_: None)
    assert prompts[2:] == ["OTHER", "OTHER"]
