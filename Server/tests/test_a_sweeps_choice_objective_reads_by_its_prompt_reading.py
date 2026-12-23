"""A sweep's answer-token readouts follow its prompt reading.

A sweep whose objective is ``logprobShift`` scores every cell on its choice
rows. Those readouts read each prompt in a single pass at every length, so a
sweep whose decision item is a long document ran out of memory at its first
step (the choice baseline), where a study run on the same document reads it
in chunks. Now the sweep hands its own reading to the baseline, every cell,
every matched control, and its battery's choice items; a new sweep records
that it does, and a resumed sweep continues as it began.

The sweep tests replace the readout with a stand-in that records the reading
it is handed; the readout's own arithmetic, steering included, is
``test_readout_prompt_reading.py``. One test runs the sweep's own entry point
on a tiny real model. Expected values are written by hand from the contract.
"""
import json
import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

import steerlab_server.experiment.choice_scoring as choice_scoring
import steerlab_server.experiment.generate as _owner_generate
import steerlab_server.experiment.vector_materialization as _owner_vector_materialization
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import logprob
from steerlab_server.experiment import prompt_reading as PR
from steerlab_server.experiment import prompt_render, resume, tasks
from test_prompt_reading import _no_ambient_overrides  # noqa: F401 - autouse
from test_sweep_checkpoint import _fake_bundle, _workspace

KEY = "answerTokenReadoutsFollowRule"
#: The rule a CUDA job reads by when nothing declares another.
CUDA_DEFAULT = {"mode": "chunked", "chunkTokens": 4096, "aboveTokens": 8192}


@contextmanager
def _cuda_model(model_id, revision):
    yield SimpleNamespace(revision=revision, device="cuda")


@contextmanager
def _cpu_model(model_id, revision):
    yield SimpleNamespace(revision=revision, device="cpu")


def _generate(model, prompt, *, injections=None, **kwargs):
    return "the town woke slowly 2"


def _readouts(monkeypatch, calls):
    """Replace the sweep's readout with a stand-in that records, per call,
    whether the call was steered and the reading it was handed ("none" when
    the call carried no ``reading`` at all)."""
    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: {"fear": _fake_bundle()})

    def score(model, manifest, prompt, options, injections, **kwargs):
        reading = kwargs.get("reading", "none")
        calls.append((bool(injections),
                      reading if reading == "none" else reading.rule()))
        gain = 0.5 if injections else 0.0
        return logprob.ChoiceResult(options=[
            logprob.OptionScore(option=option, token_ids=[7],
                                token_logprobs=[(-1.0 + gain) if i == 0 else -3.0])
            for i, option in enumerate(options)])
    monkeypatch.setattr(choice_scoring, "_score_choice", score)


def _with_controls(root, name):
    d = es.load_raw(name, root)
    d["sweep"]["selection"]["controls"] = {"matchedNormRandomMargin": 0}
    es.save_raw(d, root)


def _config(run_dir):
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as handle:
        return json.load(handle)


# --- a new sweep ---------------------------------------------------------------------

def test_a_new_sweep_hands_every_choice_readout_its_reading_and_records_so(
        tmp_path, monkeypatch):
    root = str(tmp_path)
    _workspace(root, "long")
    _with_controls(root, "long")
    calls = []
    _readouts(monkeypatch, calls)
    monkeypatch.setattr(_owner_generate, "generate", _generate)
    run_dir = tasks.sweep("long", root, model_provider=_cuda_model,
                          log=lambda *_: None)
    # One choice row: the baseline (unsteered), the two cells, and the
    # winner's matched control each read it once, all by the sweep's reading.
    assert calls == [(False, CUDA_DEFAULT), (True, CUDA_DEFAULT),
                     (True, CUDA_DEFAULT), (True, CUDA_DEFAULT)]
    entry = _config(run_dir)["notes"]["promptReading"]
    assert entry[KEY] is True
    assert (entry["mode"], entry["chunkTokens"], entry["aboveTokens"]) == (
        "chunked", 4096, 8192)


def test_a_sweep_that_reads_in_a_single_pass_calls_the_readout_as_before(
        tmp_path, monkeypatch):
    """No reading is handed on when the sweep's reading chunks nothing: on a
    device that reads in one pass, and under a single-pass declaration."""
    root = str(tmp_path)
    _workspace(root, "cpu")
    calls = []
    _readouts(monkeypatch, calls)
    monkeypatch.setattr(_owner_generate, "generate", _generate)
    tasks.sweep("cpu", root, model_provider=_cpu_model, log=lambda *_: None)
    assert calls == [(False, "none"), (True, "none"), (True, "none")]

    _workspace(root, "declared")
    d = es.load_raw("declared", root)
    d["promptReading"] = {"mode": "singlePass"}
    es.save_raw(d, root)
    calls.clear()
    run_dir = tasks.sweep("declared", root, model_provider=_cuda_model,
                          log=lambda *_: None)
    assert calls == [(False, "none"), (True, "none"), (True, "none")]
    # The record still says the readouts follow the rule: the rule is a
    # single pass.
    entry = _config(run_dir)["notes"]["promptReading"]
    assert (entry["mode"], entry[KEY]) == ("singlePass", True)


def test_the_sweeps_battery_is_handed_the_same_reading(tmp_path, monkeypatch):
    root = str(tmp_path)
    _workspace(root, "battery")
    _readouts(monkeypatch, [])
    monkeypatch.setattr(_owner_generate, "generate", _generate)
    seen = []
    real = choice_scoring.battery_backends

    def battery_backends(model, model_id, injections, *args, **kwargs):
        reading = kwargs.get("reading", "none")
        seen.append(reading if reading == "none" else reading.rule())
        return real(model, model_id, injections, *args, **kwargs)
    monkeypatch.setattr(choice_scoring, "battery_backends", battery_backends)
    tasks.sweep("battery", root, model_provider=_cuda_model, log=lambda *_: None)
    # The baseline's battery and each of the two cells'.
    assert seen == [CUDA_DEFAULT] * 3
    seen.clear()
    _workspace(root, "battery-cpu")
    tasks.sweep("battery-cpu", root, model_provider=_cpu_model,
                log=lambda *_: None)
    assert seen == ["none"] * 3


# --- a resumed sweep -----------------------------------------------------------------

def _park_after_the_first_cell(root, name, monkeypatch):
    """Run the sweep until its first cell is done, then park it."""
    flag = resume.CheckpointFlag()
    generations = []

    def tripping(model, prompt, *, injections=None, **kwargs):
        generations.append(prompt)
        if len(generations) == 4:  # baseline and cell 1: a dev text and a battery item each
            flag.request()
        return "the town woke slowly 2"
    monkeypatch.setattr(_owner_generate, "generate", tripping)
    with pytest.raises(resume.CheckpointRequested) as caught:
        tasks.sweep(name, root, model_provider=_cuda_model, checkpoint=flag,
                    log=lambda *_: None)
    monkeypatch.setattr(_owner_generate, "generate", _generate)
    return caught.value.run_directory


def test_a_resumed_sweep_keeps_reading_its_choice_rows_in_chunks(
        tmp_path, monkeypatch):
    root = str(tmp_path)
    _workspace(root, "parked")
    calls = []
    _readouts(monkeypatch, calls)
    run_dir = _park_after_the_first_cell(root, "parked", monkeypatch)
    assert calls == [(False, CUDA_DEFAULT), (True, CUDA_DEFAULT)]
    calls.clear()
    lines = []
    tasks.sweep("parked", root, model_provider=_cuda_model,
                run_directory=run_dir, log=lines.append)
    # The baseline is read again and the remaining cell is scored, both as
    # the finished cell was.
    assert calls == [(False, CUDA_DEFAULT), (True, CUDA_DEFAULT)]
    assert not [line for line in lines if "continue in a single pass" in line]
    assert not [line for line in lines if "it was started with" in line]


def test_a_resumed_sweep_keeps_its_own_reading_under_another_plan(
        tmp_path, monkeypatch):
    """Nothing compares a resumed sweep's readings, so a resume can be handed
    a plan with another rule. Its choice rows keep the rule its record
    states, so the cells scored before and after the park are read alike,
    and its log says so."""
    root = str(tmp_path)
    _workspace(root, "replanned")
    calls = []
    _readouts(monkeypatch, calls)
    run_dir = _park_after_the_first_cell(root, "replanned", monkeypatch)
    calls.clear()
    lines = []
    other = PR.plan({"mode": "chunked", "chunkTokens": 1024, "aboveTokens": 2048},
                    source=PR.SUBMISSION)
    with PR.plan_scope(other):
        tasks.sweep("replanned", root, model_provider=_cuda_model,
                    run_directory=run_dir, log=lines.append)
    assert calls == [(False, CUDA_DEFAULT), (True, CUDA_DEFAULT)]
    assert len([line for line in lines
                if "keep the prompt reading it was started with (prompts "
                   "longer than 8,192 tokens are read in chunks of 4,096 "
                   "tokens; shorter prompts are read in a single pass), not "
                   "this job's, so every cell is scored the same way." in line]) == 1


def test_a_sweep_started_before_this_keeps_its_single_pass_when_resumed(
        tmp_path, monkeypatch):
    """A sweep parked by an engine whose choice objective read in one pass
    has no mark in its record. Its remaining cells are scored the way its
    finished cells were, and its log says so."""
    root = str(tmp_path)
    _workspace(root, "older")
    calls = []
    _readouts(monkeypatch, calls)
    run_dir = _park_after_the_first_cell(root, "older", monkeypatch)
    # The record as that engine wrote it: the rule, without the mark.
    config_path = os.path.join(run_dir, "config.json")
    config = _config(run_dir)
    del config["notes"]["promptReading"][KEY]
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    calls.clear()
    lines = []
    tasks.sweep("older", root, model_provider=_cuda_model,
                run_directory=run_dir, log=lines.append)
    assert calls == [(False, "none"), (True, "none")]
    assert len([line for line in lines
                if "continue in a single pass at every length" in line]) == 1
    assert KEY not in _config(run_dir)["notes"]["promptReading"]


# --- the sweep's entry point on a real model -----------------------------------------

def test_the_sweeps_choice_score_really_reads_a_long_prompt_in_chunks():
    """``choice_target_logprobs``, the function the baseline, the cells, and
    the controls call, on a tiny model: handed a reading that chunks the
    prompt it makes chunked passes, and its steered score equals the single
    pass's within rounding."""
    import test_readout_prompt_reading as readout
    model = readout._model("llama")
    passes = readout._passes(model)
    manifest = SimpleNamespace(model_id=model.model_id,
                               prompt_mode=prompt_render.RAW_COMPLETION,
                               system_prompt=None, qwen_thinking_enabled=False,
                               outcome_instruments=[], max_tokens=16)
    rows = [SimpleNamespace(id="packet", prompt=readout.PROMPT,
                            options=tuple(readout.SINGLE_TOKEN), target="w1")]
    steering = readout._steering()
    single = choice_scoring.choice_target_logprobs(model, manifest, rows, steering)
    n = len(model.tokenizer(readout.PROMPT).input_ids)
    assert n > 8 and passes == [n]
    passes.clear()
    chunked = choice_scoring.choice_target_logprobs(
        model, manifest, rows, steering, reading=readout.RULE)
    assert passes == [4] * ((n - 1) // 4) + (
        [(n - 1) % 4] if (n - 1) % 4 else []) + [1]
    torch.testing.assert_close(torch.tensor([chunked["packet"]]),
                               torch.tensor([single["packet"]]),
                               **readout.TOLERANCE)


def test_the_scoring_boundary_passes_a_reading_only_when_given(monkeypatch):
    seen = []

    def score_options(model, prompt, options, **kwargs):
        seen.append("reading" in kwargs and kwargs["reading"])
        return "scored"
    monkeypatch.setattr(logprob, "score_options", score_options)
    manifest = SimpleNamespace(model_id="org/m", prompt_mode="chatAssistant",
                               system_prompt=None, qwen_thinking_enabled=False)
    rule = PR.PromptReading.chunked(4096, 8192, source="submission")
    assert choice_scoring._score_choice(None, manifest, "p", ["A", "B"], []) == "scored"
    assert choice_scoring._score_choice(None, manifest, "p", ["A", "B"], [],
                                        reading=rule) == "scored"
    assert seen == [False, rule]
