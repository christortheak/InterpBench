"""A sweep generates under the settings a run of its study generates under.

A study declares a reasoning effort and, when it reasons, a separate
reasoning budget (``reasoningMaxTokens``); ``maxTokens`` is then the ANSWER
budget. A run hands both to ``generate`` through
``agent_identity.generation_reasoning_kwargs``. The sweep used to hand over
the legacy thinking switch alone, which the renderer expands to the highest
effort, under one budget shared by reasoning and answer: a study at ``low``
swept at ``xhigh`` and its development texts ended inside the reasoning, with
no answer, and were scored anyway.

These tests trace the actual calls ``tasks.sweep`` makes, on a two-layer
scripted model behind the message-channel template (which writes the level it
renders as a reasoning strength), and compare them with the call a run's own
arm makes. A study with reasoning off, and a manifest frozen under the legacy
``qwenThinkingEnabled: true``, keep the calls they always made.
"""
from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import steerlab_server.experiment.generate as _owner_generate
import steerlab_server.experiment.vector_materialization as _owner_vector_materialization
from steerlab_server.experiment import condition_execution
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import model_capabilities as mc
from steerlab_server.experiment import prompt_render
from steerlab_server.experiment import reasoning_split
from steerlab_server.experiment import tasks
from steerlab_server.experiment.manifest import Condition, Manifest
from steerlab_server.steering.vector_store import ConceptVectors

from test_reasoning_channel import MUSE, _scripted_model
from test_sweep_promote import _sweep_workspace, _write

FIXTURES = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "Tests", "Fixtures", "cross-engine")

#: The strength the fixture template writes for each level it accepts;
#: ``on`` passes no level, so the template's own default (xhigh) is written.
STRENGTH = {"low": 8, "medium": 32, "high": 256, "xhigh": 512, "on": 512}

REASONING_BUDGET = 32
ANSWER_BUDGET = 16

#: Fifteen words of reasoning, longer than the 16-token answer budget and
#: shorter than the 32-token reasoning budget, then the answer.
SCRIPT = (["to", "=", "self", "<|message|>"]
          + ["because", "the", "sky", "scatters", "blue"] * 3
          + ["<|eom|>", "<|start|>", "assistant", "to", "=", "user",
             "<|message|>", "YES", "<|eot|>"])

REASONING_KEYS = ("reasoning_effort", "reasoning_max_tokens")


@pytest.fixture(scope="module")
def family():
    with open(os.path.join(FIXTURES, "model-capabilities.json"), encoding="utf-8") as handle:
        fixture = json.load(handle)
    return next(f for f in fixture["families"] if f["label"] == "message-channel")


@pytest.fixture(autouse=True)
def _fresh_memo():
    mc.forget_memo()
    yield
    mc.forget_memo()


def _bundle():
    # Width eight and two layers, to match the scripted model.
    return _owner_vector_materialization.ConceptVectorBundle(
        vectors=ConceptVectors(per_layer=[[1.0] + [0.0] * 7] * 2),
        residual_norm_per_layer=[1.0] * 2,
        residual_norm_source="extraction-stimuli", stimulus_hash="h")


def _study(root, name, *, spec=True, **keys):
    """A Muse study with one concept and (unless ``spec`` is False) a
    declared sweep, its answer budget and the sweep's equal to
    :data:`ANSWER_BUDGET`, and ``keys`` written into the manifest."""
    _sweep_workspace(root, name, revision="0" * 40)
    d = es.load_raw(name, root)
    d["modelID"] = MUSE
    d["promptMode"] = prompt_render.CHAT_ASSISTANT
    d["maxTokens"] = ANSWER_BUDGET
    d.pop("reasoningEffort", None)
    d.update(keys)
    if not spec:
        d.pop("sweep", None)
    es.save_raw(d, root)
    return Manifest.load(name, root)


class _Trace:
    """Every ``generate`` call, with the prompt the template rendered for it
    and the text it produced. The scripted model starts its script again for
    each call."""

    def __init__(self, model):
        self.model = model
        self.calls: list[dict] = []
        self._real = _owner_generate.generate
        tokenizer = model.tokenizer
        rendered: list[str] = []
        real_template = tokenizer.apply_chat_template

        def apply_chat_template(*args, **kwargs):
            out = real_template(*args, **kwargs)
            if isinstance(out, str):
                rendered.append(out)
            return out

        tokenizer.apply_chat_template = apply_chat_template
        self._rendered = rendered

    def __call__(self, model, prompt, **kwargs):
        self.model.model.step = 0
        self._rendered.clear()
        text = self._real(model, prompt, **kwargs)
        prompts = list(self._rendered)
        self.calls.append({"prompt": prompt, "kwargs": kwargs, "text": text,
                           "rendered": prompts[-1] if prompts else None})
        return text


def _strength(rendered: str) -> int:
    match = re.search(r"Reasoning strength: (\d+)\.", rendered or "")
    assert match, rendered
    return int(match.group(1))


def _answer(text: str) -> str:
    return reasoning_split.strip_space(reasoning_split.split(text).answer)


def _sweep(root, name, family, monkeypatch):
    model, _ = _scripted_model(family, SCRIPT)
    trace = _Trace(model)

    @contextmanager
    def provider(model_id, revision):
        yield model

    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: {"fear": _bundle()})
    monkeypatch.setattr(_owner_vector_materialization, "persist_vectors",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(_owner_generate, "generate", trace)
    run_dir = tasks.sweep(name, root, model_provider=provider, log=lambda *_: None)
    monkeypatch.setattr(_owner_generate, "generate", trace._real)
    return run_dir, trace, model


def _run_call(manifest, model, trace):
    """The call a run's own arm makes for the same prompt: the baseline
    condition's effective configuration, handed to ``generate`` as
    ``execute_condition`` hands it."""
    eff = condition_execution.effective_ordinary_condition(
        Condition(name="baseline", slots=[]), {}, manifest)
    trace(model, "Write about the town.", model_id=manifest.model_id,
          max_tokens=manifest.max_tokens, temperature=0.0, injections=[],
          prompt_mode=eff.prompt_mode, system_prompt=eff.system_prompt,
          qwen_thinking_enabled=eff.qwen_thinking_enabled,
          **eff.reasoning_kwargs())
    return trace.calls.pop()


def _dev_calls(trace):
    return [c for c in trace.calls if c["prompt"] == "Write about the town."]


def _battery_calls(trace):
    return [c for c in trace.calls if c["prompt"] == "What is 1+1?"]


def _settings(run_dir):
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as handle:
        return json.load(handle)["notes"]["sweepGeneration"]


# --- the declared reasoning protocol, at every level the template takes -------


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "on"])
def test_baseline_and_steered_sweep_calls_generate_as_a_run_does(
        tmp_path, family, monkeypatch, effort):
    root = str(tmp_path)
    manifest = _study(root, "s", reasoningEffort=effort,
                      reasoningMaxTokens=REASONING_BUDGET)
    run_dir, trace, model = _sweep(root, "s", family, monkeypatch)
    run = _run_call(manifest, model, trace)
    assert _strength(run["rendered"]) == STRENGTH[effort]
    assert _answer(run["text"]) == "YES"

    dev = _dev_calls(trace)
    baseline = [c for c in dev if not c["kwargs"].get("injections")]
    steered = [c for c in dev if c["kwargs"].get("injections")]
    assert baseline and steered
    for call in baseline + steered:
        # The same rendered level, and the same two budget boundaries.
        assert _strength(call["rendered"]) == STRENGTH[effort]
        assert call["kwargs"]["max_tokens"] == ANSWER_BUDGET
        for key in REASONING_KEYS:
            assert call["kwargs"].get(key) == run["kwargs"].get(key)
        assert call["kwargs"]["reasoning_max_tokens"] == REASONING_BUDGET
        assert call["kwargs"]["qwen_thinking_enabled"] is True
        # The reasoning fits its own budget and the answer follows it.
        assert _answer(call["text"]) == "YES"
    assert _answer(baseline[0]["text"]) == _answer(run["text"])

    # A legacy (manifest-driven) battery generates at the study's level too,
    # with the study's reasoning budget beside its own answer budget.
    battery = _battery_calls(trace)
    assert battery
    for call in battery:
        assert _strength(call["rendered"]) == STRENGTH[effort]
        assert call["kwargs"]["reasoning_effort"] == effort
        assert call["kwargs"]["reasoning_max_tokens"] == REASONING_BUDGET

    settings = _settings(run_dir)
    assert settings["devPrompts"] == {
        "promptMode": prompt_render.CHAT_ASSISTANT,
        "reasoningEffort": effort,
        "renderedReasoningEffort": effort,
        "reasoningMaxTokens": REASONING_BUDGET,
        "maxTokens": ANSWER_BUDGET}
    assert settings["battery"]["reasoningEffort"] == effort
    assert settings["battery"]["reasoningMaxTokens"] == REASONING_BUDGET
    assert settings["battery"]["maxTokens"] == 24
    assert settings["battery"]["isolated"] is False


def test_the_legacy_single_prompt_sweep_generates_as_a_run_does(
        tmp_path, family, monkeypatch):
    root = str(tmp_path)
    manifest = _study(root, "legacy", spec=False, reasoningEffort="low",
                      reasoningMaxTokens=REASONING_BUDGET,
                      taskDescription="Write about the town.")
    run_dir, trace, model = _sweep(root, "legacy", family, monkeypatch)
    run = _run_call(manifest, model, trace)
    calls = _dev_calls(trace)
    assert calls
    for call in calls:
        assert _strength(call["rendered"]) == STRENGTH["low"] == _strength(run["rendered"])
        assert call["kwargs"]["max_tokens"] == ANSWER_BUDGET
        assert call["kwargs"]["reasoning_effort"] == "low"
        assert call["kwargs"]["reasoning_max_tokens"] == REASONING_BUDGET
        assert _answer(call["text"]) == "YES"
    assert _settings(run_dir)["devPrompts"]["reasoningMaxTokens"] == REASONING_BUDGET


# --- controls: what must not move ----------------------------------------------


def test_a_manifest_frozen_under_the_legacy_boolean_sweeps_as_it_always_did(
        tmp_path, family, monkeypatch):
    """``qwenThinkingEnabled: true`` means the template's default effort,
    xhigh, under one shared budget: the sweep and the run both make the call
    they always made, with no reasoning keyword."""
    root = str(tmp_path)
    manifest = _study(root, "old", qwenThinkingEnabled=True)
    assert prompt_render.read_reasoning_effort(manifest.raw) == "xhigh"
    run_dir, trace, model = _sweep(root, "old", family, monkeypatch)
    run = _run_call(manifest, model, trace)
    assert not any(k in run["kwargs"] for k in REASONING_KEYS)
    for call in _dev_calls(trace) + _battery_calls(trace):
        assert not any(k in call["kwargs"] for k in REASONING_KEYS)
        assert call["kwargs"]["qwen_thinking_enabled"] is True
        assert _strength(call["rendered"]) == 512 == _strength(run["rendered"])
    for call in _dev_calls(trace):
        assert call["kwargs"]["max_tokens"] == ANSWER_BUDGET
    settings = _settings(run_dir)
    assert settings["devPrompts"]["reasoningEffort"] == "xhigh"
    assert settings["devPrompts"]["reasoningMaxTokens"] is None


@contextmanager
def _plain_model(model_id, revision):
    yield SimpleNamespace(revision=revision)


def test_a_study_with_reasoning_off_sweeps_exactly_as_before(tmp_path, monkeypatch):
    """Every call keeps the exact keywords it had: a fake with the historical
    signature would refuse any new one."""
    root = str(tmp_path)
    _sweep_workspace(root, "off")
    calls: list[dict] = []

    def generate(model, prompt, *, model_id=None, max_tokens=0, temperature=0.0,
                 injections=None, prompt_mode=None, system_prompt=None,
                 qwen_thinking_enabled=False):
        calls.append({"prompt": prompt, "max_tokens": max_tokens,
                      "qwen_thinking_enabled": qwen_thinking_enabled,
                      "prompt_mode": prompt_mode, "system_prompt": system_prompt})
        return "dread filled the town 2" if injections else "the town woke 2"

    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: {"fear": _bundle_wide()})
    monkeypatch.setattr(_owner_generate, "generate", generate)
    run_dir = tasks.sweep("off", root, model_provider=_plain_model,
                          log=lambda *_: None)
    dev = [c for c in calls if c["prompt"] == "Write about the town."]
    battery = [c for c in calls if c["prompt"] == "What is 1+1?"]
    assert dev and battery
    assert {c["max_tokens"] for c in dev} == {16}
    assert {c["max_tokens"] for c in battery} == {24}
    assert not any(c["qwen_thinking_enabled"] for c in calls)
    assert {c["prompt_mode"] for c in calls} == {"chatAssistant"}
    settings = _settings(run_dir)
    assert settings["devPrompts"]["reasoningEffort"] == "off"
    assert settings["devPrompts"]["reasoningMaxTokens"] is None
    assert settings["battery"]["reasoningMaxTokens"] is None


def _bundle_wide():
    return _owner_vector_materialization.ConceptVectorBundle(
        vectors=ConceptVectors(per_layer=[[1.0, 0.0]] * 4),
        residual_norm_per_layer=[1.0] * 4,
        residual_norm_source="extraction-stimuli", stimulus_hash="h")


def test_a_format_two_battery_keeps_its_own_declared_settings(
        tmp_path, family, monkeypatch):
    """A format-2 battery is armed by its own file: the study's level and
    reasoning budget never reach it."""
    root = str(tmp_path)
    _study(root, "f2", reasoningEffort="low", reasoningMaxTokens=REASONING_BUDGET)
    _write(os.path.join(root, "prompts", "batteries", "b.jsonl"),
           json.dumps({"batteryFormat": 2, "maxTokens": 12,
                       "scoring": "generatedText",
                       "promptMode": "chatAssistant",
                       "qwenThinkingEnabled": False}) + "\n"
           + '{"prompt": "What is 1+1?", "answer": "2", "grading": "exact_number"}\n')
    run_dir, trace, _ = _sweep(root, "f2", family, monkeypatch)
    battery = _battery_calls(trace)
    assert battery
    for call in battery:
        assert not any(k in call["kwargs"] for k in REASONING_KEYS)
        assert call["kwargs"]["max_tokens"] == 12
        assert call["kwargs"]["qwen_thinking_enabled"] is False
    settings = _settings(run_dir)["battery"]
    assert settings["isolated"] is True
    assert settings["maxTokens"] == 12
    assert settings["reasoningMaxTokens"] is None
    # The development prompts still follow the study.
    for call in _dev_calls(trace):
        assert call["kwargs"]["reasoning_effort"] == "low"


# --- a checkpointed sweep resumes only under the settings its cells ran at ---


def _parked(root, name, monkeypatch, **keys):
    """A sweep parked before its first cell, on a model-free fake."""
    from steerlab_server.experiment import resume
    _sweep_workspace(root, name)
    d = es.load_raw(name, root)
    d.update(keys)
    es.save_raw(d, root)
    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: {"fear": _bundle_wide()})
    monkeypatch.setattr(_owner_generate, "generate",
                        lambda model, prompt, **kwargs: "the town woke 2")
    flag = resume.CheckpointFlag()
    flag.request()
    with pytest.raises(resume.CheckpointRequested) as caught:
        tasks.sweep(name, root, model_provider=_plain_model, checkpoint=flag,
                    log=lambda *_: None)
    return caught.value.run_directory


def _forget_settings(run_dir):
    """What a checkpoint written before the settings were recorded holds."""
    path = os.path.join(run_dir, "config.json")
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    del config["notes"]["sweepGeneration"]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(config, handle)


def test_a_checkpoint_from_before_the_record_resumes_when_nothing_changed(
        tmp_path, monkeypatch):
    root = str(tmp_path)
    run_dir = _parked(root, "off", monkeypatch)
    _forget_settings(run_dir)
    assert tasks.sweep("off", root, model_provider=_plain_model,
                       run_directory=run_dir, log=lambda *_: None) == run_dir


def test_a_checkpoint_whose_cells_ran_under_other_settings_is_refused(
        tmp_path, monkeypatch):
    from steerlab_server.experiment import lifecycle_gates
    root = str(tmp_path)
    run_dir = _parked(root, "low", monkeypatch, reasoningEffort="low",
                      reasoningMaxTokens=REASONING_BUDGET)
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as handle:
        original = handle.read()
    # Parked by an engine that generated under the legacy switch alone.
    _forget_settings(run_dir)
    with pytest.raises(lifecycle_gates.LifecycleError,
                       match="legacy thinking switch alone"):
        tasks.sweep("low", root, model_provider=_plain_model,
                    run_directory=run_dir, log=lambda *_: None)
    # Under the record it wrote itself, it resumes.
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as handle:
        handle.write(original)
    assert tasks.sweep("low", root, model_provider=_plain_model,
                       run_directory=run_dir, log=lambda *_: None) == run_dir
