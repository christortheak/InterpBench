"""A format-1 capability battery reads each arm the way that arm generates.

A run's battery and a validation's battery arm a format-1 (legacy) battery
from the arm it reads: the study's own context for the baseline, the agent's
for an agent arm. They used to hand ``generate`` the thinking switch alone,
which renders the highest effort under one budget shared by reasoning and
answer, so a study (or agent) at ``low`` was read at ``xhigh``. Now the study's
own arms take ``agent_identity.study_arm_reasoning_kwargs`` and an agent arm
takes its own level and the study's budget, by the rule its own generations
use (``EffectiveCondition.reasoning_kwargs``). A study whose reasoning is off,
and a legacy-boolean manifest with no budget, make the calls and write the
rows they always did; a format-2 battery keeps its own declared settings.

The model is the one-layer Llama of ``test_agent_effort_paths``, whose chat
template writes each level as its own token, so the level each battery prompt
was rendered at is read back from the tokens the model was fed.
"""
from __future__ import annotations

import hashlib
import json
import os

import pytest

import steerlab_server.experiment.generate as _owner_generate
from steerlab_server.experiment import condition_execution
from steerlab_server.experiment import experiment_store as store
from steerlab_server.experiment import model_capabilities
from steerlab_server.experiment import run_workflow, validation_workflow
from steerlab_server.experiment.manifest import Manifest

import test_agent_create as base
from test_agent_effort_paths import MODEL, PROMPT, REVISION, effort_llama, level_of

BATTERY = ('{"prompt": "example selected", "answer": "example"}\n'
           '{"prompt": "selected example", "answer": "selected"}\n')
BATTERY_PROMPTS = {"example selected", "selected example"}
AGENT = "runs/model-variants/steered/model-variant.json"
BUDGET = 3
LEVELS = ["low", "medium", "high", "xhigh", "on"]
#: What the template writes for a level: ``on`` passes no level, so the
#: template writes its own default.
WRITTEN = {"low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh",
           "on": "xhigh", "off": "off"}
LEGACY_KEYS = {"model_id", "max_tokens", "temperature", "injections",
               "prompt_mode", "system_prompt", "qwen_thinking_enabled"}


def _legacy_keys(study):
    """The historical call, plus the sampled-id seam on a reading that
    reasons (the legacy thinking switch): its answer is read from the ids
    it sampled, as a run's arm reads its own. The seam observes; it changes
    nothing the model is asked to do."""
    if study.get("qwenThinkingEnabled"):
        return LEGACY_KEYS | {"token_ids_out"}
    return LEGACY_KEYS


LEGACY_ROW = ["condition", "promptIndex", "promptID", "sampleIndex", "prompt",
              "answer", "output", "batteryHash", "correct"]


def _workspace(tmp_path, agent_fields):
    root = tmp_path / "ws"
    root.mkdir()
    reference, _ = base.make_vector(root, model=MODEL, revision=REVISION, name="fear")
    artifact = {"name": "steered", "baseModelID": MODEL, "baseRevision": REVISION,
                "promptMode": "chatAssistant", "alphaInNormUnits": False,
                "injections": [{"concept": "fear", "vectorArtifactID": reference,
                                "layer": 0, "alpha": 2.0}], **agent_fields}
    agent = root / AGENT
    agent.parent.mkdir(parents=True, exist_ok=True)
    agent.write_text(json.dumps(artifact))
    battery = root / "prompts" / "batteries" / "basic.jsonl"
    battery.parent.mkdir(parents=True, exist_ok=True)
    battery.write_text(BATTERY)
    # The workspace's record of the model's chat template, as a probe leaves
    # it: what the checks before a run read to know the template takes a level.
    model_capabilities.write_record(model_capabilities.probe_tokenizer(
        effort_llama().tokenizer, model_id=MODEL, revision=REVISION), str(root))
    return root, artifact, hashlib.sha256(agent.read_bytes()).hexdigest()


class _Trace:
    """Every generate call (prompt, keywords) and the tokens it fed the
    model, in order."""

    def __init__(self, monkeypatch):
        self.calls: list = []
        self.fed: list = []
        real_generate = _owner_generate.generate
        real_stream = _owner_generate._stream_rendered

        def generate(model, prompt, **kwargs):
            self.calls.append((prompt, dict(kwargs)))
            return real_generate(model, prompt, **kwargs)

        def stream(model, rendered, **kwargs):
            self.fed.append([int(i) for i in rendered.input_ids])
            return real_stream(model, rendered, **kwargs)

        monkeypatch.setattr(_owner_generate, "generate", generate)
        monkeypatch.setattr(_owner_generate, "_stream_rendered", stream)

    def battery(self, model, *, steered: bool):
        out = []
        for (prompt, kwargs), ids in zip(self.calls, self.fed):
            if prompt in BATTERY_PROMPTS and bool(kwargs.get("injections")) is steered:
                out.append((kwargs, level_of(model, ids)))
        return out


def _reasoning(kwargs):
    return {k: kwargs[k] for k in ("reasoning_effort", "reasoning_max_tokens") if k in kwargs}


def _run(tmp_path, monkeypatch, study, agent_fields):
    root, artifact, agent_hash = _workspace(tmp_path, agent_fields)
    store.create("study", model_id=MODEL, revision=REVISION, root=str(root))
    raw = store.load_raw("study", str(root))
    raw.pop("reasoningEffort", None)
    raw["variantConditions"] = [{"name": "steered", "artifactPath": AGENT,
                                 "artifactHash": agent_hash, "artifact": artifact}]
    raw.update({"seeds": [0], "maxTokens": 2, "temperature": 0.0,
                "capabilityBatteryFile": "prompts/batteries/basic.jsonl",
                "capabilityBatteryHash": hashlib.sha256(BATTERY.encode()).hexdigest(),
                **study})
    store.save_raw(raw, str(root))
    prompts = root / "prompts.jsonl"
    prompts.write_text(json.dumps({"id": "item-0", "prompt": PROMPT}) + "\n")
    model = effort_llama()
    trace = _Trace(monkeypatch)
    manifest = Manifest.load("study", str(root))
    run_dir = run_workflow._run_impl("study", manifest, model, str(root),
                                     str(prompts), None, lambda *_: None)
    with open(os.path.join(run_dir, "battery.jsonl"), encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return model, manifest, trace, rows


def _arm_kwargs(trace, *, steered):
    """The reasoning keywords the arm's own task generation was handed."""
    [kwargs] = [k for p, k in trace.calls
                if p == PROMPT and bool(k.get("injections")) is steered]
    return _reasoning(kwargs)


# --- a run ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", LEVELS)
def test_a_runs_battery_reads_the_study_and_the_agent_at_their_own_levels(
        tmp_path, monkeypatch, level):
    agent_level = "medium" if level != "medium" else "high"
    model, manifest, trace, rows = _run(
        tmp_path, monkeypatch,
        {"reasoningEffort": level, "reasoningMaxTokens": BUDGET},
        {"reasoningEffort": agent_level})
    baseline = trace.battery(model, steered=False)
    steered = trace.battery(model, steered=True)
    assert len(baseline) == len(steered) == 2
    for kwargs, written in baseline:
        assert written == WRITTEN[level]
        assert _reasoning(kwargs) == {"reasoning_effort": level,
                                      "reasoning_max_tokens": BUDGET}
        assert _reasoning(kwargs) == _arm_kwargs(trace, steered=False)
    for kwargs, written in steered:
        assert written == WRITTEN[agent_level]
        assert _reasoning(kwargs) == {"reasoning_effort": agent_level,
                                      "reasoning_max_tokens": BUDGET}
        assert _reasoning(kwargs) == _arm_kwargs(trace, steered=True)
    # A legacy row says what it ran under, beside its historical keys.
    for row in rows:
        assert list(row)[:len(LEGACY_ROW)] == LEGACY_ROW
        effort = level if row["condition"] == "baseline" else agent_level
        assert row["armingReasoningEffort"] == effort
        assert row["armingReasoningMaxTokens"] == BUDGET
        # And whether the reading wrote an answer at all, as the grader
        # read it: a row graded on its answer says which kind of reply it
        # graded.
        assert row["answerStatus"] in ("answered", "noAnswer",
                                       "cutOffInReasoning")


@pytest.mark.parametrize("study, agent", [
    ({"reasoningEffort": "off"}, {"qwenThinkingEnabled": False}),
    ({"qwenThinkingEnabled": True}, {"qwenThinkingEnabled": True}),
    ({}, {}),
])
def test_a_run_whose_battery_did_not_change_makes_the_same_calls_and_rows(
        tmp_path, monkeypatch, study, agent):
    model, _, trace, rows = _run(tmp_path, monkeypatch, study, agent)
    battery = [k for p, k in trace.calls if p in BATTERY_PROMPTS]
    assert len(battery) == 4
    for kwargs in battery:
        assert set(kwargs) == _legacy_keys(study)
    # The calls are the historical ones in every case. The rows keep the
    # exact historical keys too, with one addition where the reading
    # reasoned (the legacy thinking switch): it was graded on its answer,
    # and says whether it wrote one.
    reasoned = bool(study.get("qwenThinkingEnabled"))
    for row in rows:
        assert list(row) == LEGACY_ROW + (["answerStatus"] if reasoned else [])


# --- a validation ----------------------------------------------------------------------


def _validation(tmp_path, monkeypatch, study, agent_fields):
    root, artifact, agent_hash = _workspace(tmp_path, agent_fields)
    manifest = Manifest.from_dict({
        "name": "study", "modelID": MODEL, "modelRevision": REVISION,
        "promptMode": "chatAssistant", "maxTokens": 2,
        "capabilityBatteryFile": "prompts/batteries/basic.jsonl",
        "variantConditions": [{"name": "steered", "artifactPath": AGENT,
                               "artifactHash": agent_hash, "artifact": artifact}],
        **study})
    model = effort_llama()
    trace = _Trace(monkeypatch)
    validation_workflow._battery_results(manifest, model, str(root), lambda *_: None)
    return model, manifest, trace, str(root)


@pytest.mark.parametrize("level", LEVELS)
def test_a_validations_battery_reads_each_arm_at_its_own_level(
        tmp_path, monkeypatch, level):
    agent_level = "low" if level != "low" else "high"
    model, manifest, trace, root = _validation(
        tmp_path, monkeypatch,
        {"reasoningEffort": level, "reasoningMaxTokens": BUDGET},
        {"reasoningEffort": agent_level})
    [vc] = manifest.variant_conditions
    arm = condition_execution.effective_variant_condition(
        vc, manifest, model, root, wants_choice=False)
    for kwargs, written in trace.battery(model, steered=False):
        assert written == WRITTEN[level]
        assert _reasoning(kwargs) == {"reasoning_effort": level,
                                      "reasoning_max_tokens": BUDGET}
    steered = trace.battery(model, steered=True)
    assert steered
    for kwargs, written in steered:
        assert written == WRITTEN[agent_level]
        assert _reasoning(kwargs) == arm.reasoning_kwargs()


@pytest.mark.parametrize("study, agent", [
    ({"reasoningEffort": "off"}, {"qwenThinkingEnabled": False}),
    ({"qwenThinkingEnabled": True}, {"qwenThinkingEnabled": True}),
])
def test_a_validation_whose_battery_did_not_change_makes_the_same_calls(
        tmp_path, monkeypatch, study, agent):
    _, _, trace, _ = _validation(tmp_path, monkeypatch, study, agent)
    battery = [k for p, k in trace.calls if p in BATTERY_PROMPTS]
    assert len(battery) == 4
    for kwargs in battery:
        assert set(kwargs) == _legacy_keys(study)


def test_a_format_two_battery_keeps_its_own_settings_in_a_run(tmp_path, monkeypatch):
    root_battery = ('{"batteryFormat": 2, "scoring": "generatedText", "maxTokens": 2, '
                    '"promptMode": "chatAssistant", "qwenThinkingEnabled": false}\n'
                    '{"prompt": "example selected", "answer": "example", "grading": "token_exact"}\n')
    global BATTERY
    saved = BATTERY
    BATTERY = root_battery
    try:
        model, _, trace, rows = _run(
            tmp_path, monkeypatch,
            {"reasoningEffort": "low", "reasoningMaxTokens": BUDGET},
            {"reasoningEffort": "medium"})
    finally:
        BATTERY = saved
    battery = [(k, w) for k, w in trace.battery(model, steered=False)
               + trace.battery(model, steered=True)]
    assert battery
    for kwargs, written in battery:
        assert set(kwargs) == LEGACY_KEYS
        assert written == "off"
    for row in rows:
        assert "armingReasoningEffort" not in row
