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


# --- a checkpointed sweep continues under the settings its cells ran at ------
#
# A submitted sweep is never refused for its generation settings after compute
# was spent: it continues under the settings its completed cells ran under
# where they can be reproduced, else under the current ones, loudly, and is
# stamped so the comparison can be judged later.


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


DROP = "dread filled the quiet town before dawn broke 2"
CALM = "the town woke slowly to a bright morning 2"


def _graded_study(root, name, **keys):
    """A model-free study of three cells (each one development text and one
    battery item) that reasons at ``low`` under its own budget."""
    _sweep_workspace(root, name)
    d = es.load_raw(name, root)
    d["sweep"]["alphas"] = [0.2, 0.4, 0.6]
    d.update({"reasoningEffort": "low", "reasoningMaxTokens": REASONING_BUDGET,
              **keys})
    es.save_raw(d, root)
    return Manifest.load(name, root)


def _graded_sweep(root, name, monkeypatch, *, park_after=None, run_directory=None,
                  logs=None, steered_battery=DROP):
    """Run (or continue) the graded study on a fake that records every call's
    keywords; ``park_after`` calls in, a checkpoint is requested."""
    from steerlab_server.experiment import resume
    from test_sweep_promote import _fake_bundle
    stimulus = Manifest.load(name, root).concepts[0].stimulus_set_hash
    calls: list[dict] = []
    flag = resume.CheckpointFlag()

    def generate(model, prompt, **kwargs):
        calls.append({"prompt": prompt, **kwargs})
        if park_after is not None and len(calls) == park_after:
            flag.request()
        if not kwargs.get("injections"):
            return CALM
        return steered_battery if prompt == "What is 1+1?" else DROP

    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: {"fear": _fake_bundle(stimulus)})
    monkeypatch.setattr(_owner_generate, "generate", generate)
    kwargs = dict(model_provider=_plain_model, run_directory=run_directory,
                  log=(logs.append if logs is not None else lambda *_: None))
    if park_after is not None:
        from steerlab_server.experiment import resume as _resume
        with pytest.raises(_resume.CheckpointRequested) as caught:
            tasks.sweep(name, root, checkpoint=flag, **kwargs)
        return caught.value.run_directory, calls
    return tasks.sweep(name, root, **kwargs), calls


def _notes(run_dir):
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as handle:
        return json.load(handle)["notes"]


def _recommendation(run_dir):
    with open(os.path.join(run_dir, "recommendations.json"), encoding="utf-8") as handle:
        return json.load(handle)["fear"]


def test_a_checkpoint_from_before_the_record_continues_under_the_legacy_switch(
        tmp_path, monkeypatch):
    """Parked by an engine that generated under the legacy switch alone: the
    rest of the grid, the battery, and the record follow its completed cells,
    loudly, and the recommendation and the promoted agent say so."""
    from steerlab_server.experiment import promote as promote_mod
    root = str(tmp_path)
    # A template with a thinking switch and no levels (the Qwen shape): the
    # legacy switch renders as ``on`` there.
    _graded_study(root, "low", modelID="Qwen/Qwen3-14B")
    # Baseline (one text, one battery item) and the first cell.
    run_dir, _ = _graded_sweep(root, "low", monkeypatch, park_after=4)
    declared = _settings(run_dir)
    _forget_settings(run_dir)
    logs: list[str] = []
    # A second checkpoint after one more cell, then the end.
    _graded_sweep(root, "low", monkeypatch, park_after=2, run_directory=run_dir,
                  logs=logs)
    assert [line for line in logs if "CONTINUING UNDER THE CHECKPOINT" in line]
    _, calls = _graded_sweep(root, "low", monkeypatch, run_directory=run_dir)
    assert calls
    for call in calls:
        assert not any(key in call for key in REASONING_KEYS), call
        assert call["qwen_thinking_enabled"] is True
    notes = _notes(run_dir)
    used = notes["sweepGeneration"]
    assert used["devPrompts"]["reasoningEffort"] == "xhigh"
    assert used["devPrompts"]["reasoningMaxTokens"] is None
    assert used["battery"]["reasoningMaxTokens"] is None
    drift = notes["generationDriftAtContinuation"]
    # One entry, however many continuations found the same difference.
    assert len(drift) == 1
    assert drift[0]["kind"] == "checkpointPredatesRecord"
    assert drift[0]["ranUnder"] == used
    assert drift[0]["studySettings"] == declared
    block = _recommendation(run_dir)
    assert block["generationDriftAtContinuation"] == drift
    note = block["generationDriftNote"]
    assert "reasoning effort xhigh" in note and "reasoning effort low" in note
    assert "shared by reasoning and answer" in note
    out = promote_mod.promote("low", "fear", root=root, log=lambda *_: None)
    variant = out["variant"]
    assert variant["reasoningEffort"] == "xhigh"
    assert variant["promotion"]["generationDriftAtContinuation"] == drift
    assert "thinks at reasoning effort xhigh" in \
        variant["promotion"]["generationDriftNote"]


def test_a_reason_string_carries_the_continuation_note(tmp_path, monkeypatch):
    root = str(tmp_path)
    _graded_study(root, "none")
    d = es.load_raw("none", root)
    d["sweep"]["selection"] = {"constraints": {"capabilityTolerance": 0.0}}
    es.save_raw(d, root)
    # No steered cell keeps the battery: nothing is selected.
    run_dir, _ = _graded_sweep(root, "none", monkeypatch, park_after=4,
                               steered_battery="no idea")
    _forget_settings(run_dir)
    _graded_sweep(root, "none", monkeypatch, run_directory=run_dir,
                  steered_battery="no idea")
    reason = _recommendation(run_dir)
    assert isinstance(reason, str)
    assert reason.startswith("no cell passed")
    assert "— note: This sweep's cells ran under reasoning effort xhigh" in reason


def test_recorded_settings_that_cannot_be_reproduced_continue_as_a_mixed_grid(
        tmp_path, monkeypatch):
    root = str(tmp_path)
    _graded_study(root, "mix")
    run_dir, _ = _graded_sweep(root, "mix", monkeypatch, park_after=4)
    current = _settings(run_dir)
    # Recorded by an engine whose template rendered the level differently.
    path = os.path.join(run_dir, "config.json")
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    config["notes"]["sweepGeneration"]["devPrompts"]["renderedReasoningEffort"] = "medium"
    previous = config["notes"]["sweepGeneration"]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    logs: list[str] = []
    _, calls = _graded_sweep(root, "mix", monkeypatch, run_directory=run_dir,
                             logs=logs)
    assert [line for line in logs if "MIXED GRID" in line]
    for call in calls:
        assert call["reasoning_effort"] == "low"
        assert call["reasoning_max_tokens"] == REASONING_BUDGET
    notes = _notes(run_dir)
    assert notes["sweepGeneration"] == current
    (entry,) = notes["generationDriftAtContinuation"]
    assert entry["kind"] == "mixedGrid"
    assert entry["previous"] == previous
    assert entry["continuedUnder"] == current
    assert entry["cellsUnderPrevious"] == [
        {"concept": "fear", "layer": -1, "alpha": 0.0},
        {"concept": "fear", "layer": 2, "alpha": 0.2}]
    assert entry["baselineRegenerated"] is False
    block = _recommendation(run_dir)
    assert "mixed" in block["generationDriftNote"]
    assert "rendered as medium" in block["generationDriftNote"]


def test_a_continuation_that_changes_nothing_stamps_nothing(tmp_path, monkeypatch):
    root = str(tmp_path)
    _graded_study(root, "same")
    run_dir, _ = _graded_sweep(root, "same", monkeypatch, park_after=4)
    _, calls = _graded_sweep(root, "same", monkeypatch, run_directory=run_dir)
    assert all(call["reasoning_effort"] == "low" for call in calls)
    assert "generationDriftAtContinuation" not in _notes(run_dir)
    block = _recommendation(run_dir)
    assert "generationDriftNote" not in block
