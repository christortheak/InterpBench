"""A sweep cell whose development generations wrote no answer cannot win.

On a sweep whose generations reason, each development text is read through
``answer_reading`` from its sampled ids. Its ``dev-generations.jsonl`` row
says whether it answered, each cell's evidence says how many of its texts
answered out of how many, and a cell none of whose texts answered is never
selected or ranked: the selection says so by name, and when no cell is left it
says what to change. A cell where only some texts answered stays eligible and
is named in the log. A sweep that does not reason is unchanged, key for key.

The model is the two-layer scripted model behind the message-channel
template (``test_reasoning_channel``), whose script is chosen per call: by the
cell's strength, and by the development prompt.
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager

import pytest

import steerlab_server.experiment.generate as _owner_generate
import steerlab_server.experiment.vector_materialization as _owner_vector_materialization
from steerlab_server.experiment import answer_reading
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import model_capabilities as mc
from steerlab_server.experiment import resume
from steerlab_server.experiment import sweep_evidence
from steerlab_server.experiment import sweep_selection as sel
from steerlab_server.experiment import tasks

from test_a_sweep_generates_as_its_study_runs import (
    REASONING_BUDGET, _bundle, _bundle_wide, _plain_model, _study)
from test_reasoning_channel import _scripted_model
from test_sweep_promote import _sweep_workspace, _write

FIXTURES = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "Tests", "Fixtures", "cross-engine")

ANSWER_HEADER = ["<|eom|>", "<|start|>", "assistant", "to", "=", "user",
                 "<|message|>"]
TO_SELF = ["to", "=", "self", "<|message|>"]

#: The unsteered text: plain reasoning that fits its budget, then YES.
PLAIN = TO_SELF + ["because", "the", "blue", "scatters"] * 3 + ANSWER_HEADER + ["YES", "<|eot|>"]
#: Steered, and answered: reasoning that names the marker, then YES.
ANSWERED = TO_SELF + ["sky", "the", "blue", "scatters"] * 3 + ANSWER_HEADER + ["YES", "<|eot|>"]
#: Steered harder, and never answered: reasoning longer than its 32-token
#: budget, dense with the marker, cut off before the answer message opens.
UNANSWERED = TO_SELF + ["sky", "sky", "the", "sky"] * 12 + ANSWER_HEADER + ["YES", "<|eot|>"]

TOWN = "Write about the town."
SEA = "Write about the sea."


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


def _script_list(model):
    """The scripted model's own script, replaced in place per call."""
    forward = type(model.model).forward
    return next(cell.cell_contents for cell in forward.__closure__
                if isinstance(cell.cell_contents, list))


def _reasoning_study(root, name, *, alphas, prompts=(TOWN,)):
    _study(root, name, reasoningEffort="low", reasoningMaxTokens=REASONING_BUDGET)
    d = es.load_raw(name, root)
    d["sweep"]["alphas"] = list(alphas)
    d["sweep"]["selection"] = {"constraints": {"coherenceFloor": 0.0}}
    d["sweep"].pop("devPromptsHash", None)
    es.save_raw(d, root)
    _write(os.path.join(root, "prompts", "dev", "dev.jsonl"),
           "".join(json.dumps({"text": p}) + "\n" for p in prompts))
    _write(os.path.join(root, "prompts", "concepts", "fear", "markers.json"),
           json.dumps({"words": ["sky"]}))


def _sweep(root, name, family, monkeypatch, choose, *, checkpoint=None,
           run_directory=None, after_call=None, logs=None):
    """Sweep with the script ``choose(prompt, alpha)`` picks for each call
    (``alpha`` None for an unsteered one)."""
    model, vocabulary = _scripted_model(family, PLAIN)
    script = _script_list(model)
    real = _owner_generate.generate
    calls: list[dict] = []

    def generate(model_, prompt, **kwargs):
        injections = kwargs.get("injections") or []
        alpha = injections[0].alpha if injections else None
        script[:] = [vocabulary[t] for t in choose(prompt, alpha)]
        model.model.step = 0
        text = real(model_, prompt, **kwargs)
        calls.append({"prompt": prompt, "kwargs": kwargs, "text": text})
        if after_call is not None:
            after_call(calls)
        return text

    @contextmanager
    def provider(model_id, revision):
        yield model

    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: {"fear": _bundle()})
    monkeypatch.setattr(_owner_vector_materialization, "persist_vectors",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(_owner_generate, "generate", generate)
    try:
        return tasks.sweep(name, root, model_provider=provider,
                           checkpoint=checkpoint, run_directory=run_directory,
                           log=(logs.append if logs is not None else lambda *_: None))
    finally:
        monkeypatch.setattr(_owner_generate, "generate", real)


def _by_alpha(table):
    """The fixture vector and its residual norm are both 1, so the alpha an
    injection carries is the declared one."""
    def choose(prompt, alpha):
        return table[None if alpha is None else round(alpha, 6)](prompt)
    return choose


def _dev_rows(run_dir):
    with open(os.path.join(run_dir, "dev-generations.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _recommendations(run_dir):
    with open(os.path.join(run_dir, "recommendations.json"), encoding="utf-8") as handle:
        return json.load(handle)


# --- the review's case: the answer is never reached ---------------------------


def test_cells_that_never_answered_are_marked_and_cannot_win(
        tmp_path, family, monkeypatch):
    root = str(tmp_path)
    _reasoning_study(root, "s", alphas=[0.4])
    run_dir = _sweep(root, "s", family, monkeypatch, _by_alpha({
        None: lambda p: PLAIN, 0.4: lambda p: UNANSWERED}))
    rows = _dev_rows(run_dir)
    baseline = [r for r in rows if r["kind"] == "baseline"]
    cells = [r for r in rows if r["kind"] == "cell"]
    assert [r["answerStatus"] for r in baseline] == [answer_reading.ANSWERED]
    assert [r["answerStatus"] for r in cells] == [answer_reading.CUT_OFF_IN_REASONING]
    # The cell expresses the marker far more than the baseline, and still
    # cannot win: it never answered.
    progress, _ = sweep_evidence.load_sweep_progress(run_dir)
    cell_row = next(r for r in progress if r["layer"] != -1)
    assert cell_row["answeredDevGenerations"] == 0
    assert cell_row["devGenerations"] == 1
    assert float(cell_row["markerDensity"]) > 0
    reason = _recommendations(run_dir)["fear"]
    assert isinstance(reason, str)
    assert "wrote no answer" in reason
    assert "reasoningMaxTokens" in reason and "maxTokens" in reason
    d = es.load_raw("s", root)
    assert not any(c["name"] == "fear-recommended" for c in d.get("conditions", []))
    # sweep.csv keeps the column order both engines share.
    with open(os.path.join(run_dir, "sweep.csv"), encoding="utf-8") as handle:
        assert handle.readline().strip() == (
            "concept,layer,alpha,markerDensity,distinct2,distinct2Ratio,words,"
            "lengthInflated,batteryAccuracy")


def test_a_mixed_grid_picks_the_answered_cell(tmp_path, family, monkeypatch):
    root = str(tmp_path)
    _reasoning_study(root, "m", alphas=[0.2, 0.4])
    run_dir = _sweep(root, "m", family, monkeypatch, _by_alpha({
        None: lambda p: PLAIN, 0.2: lambda p: ANSWERED,
        0.4: lambda p: UNANSWERED}))
    block = _recommendations(run_dir)["fear"]
    assert block["winningCell"]["alpha"] == 0.2
    assert block["devAnswers"] == {"answered": 1, "generations": 1}
    assert block["excludedUnanswered"] == [{"layer": 1, "alpha": 0.4}]
    # The excluded cell had the higher objective.
    progress, _ = sweep_evidence.load_sweep_progress(run_dir)
    density = {r["alpha"]: float(r["markerDensity"]) for r in progress}
    assert density[0.4] > density[0.2]


def test_a_partly_answered_cell_is_eligible_and_named(tmp_path, family, monkeypatch):
    root = str(tmp_path)
    _reasoning_study(root, "p", alphas=[0.4], prompts=(TOWN, SEA))
    logs: list[str] = []
    run_dir = _sweep(root, "p", family, monkeypatch, _by_alpha({
        None: lambda p: PLAIN,
        0.4: lambda p: ANSWERED if p == TOWN else UNANSWERED}), logs=logs)
    block = _recommendations(run_dir)["fear"]
    assert block["winningCell"]["alpha"] == 0.4
    assert block["devAnswers"] == {"answered": 1, "generations": 2}
    assert "excludedUnanswered" not in block
    named = [line for line in logs if "1 of 2" in line and "no answer" in line]
    assert len(named) == 1


def test_a_resumed_sweep_keeps_the_counts(tmp_path, family, monkeypatch):
    root = str(tmp_path)
    _reasoning_study(root, "r", alphas=[0.4, 0.2])
    choose = _by_alpha({None: lambda p: PLAIN, 0.2: lambda p: ANSWERED,
                        0.4: lambda p: UNANSWERED})
    flag = resume.CheckpointFlag()

    def trip(calls):
        # Baseline (one dev text, one battery item) and the first cell.
        if len(calls) == 4:
            flag.request()

    with pytest.raises(resume.CheckpointRequested) as caught:
        _sweep(root, "r", family, monkeypatch, choose, checkpoint=flag,
               after_call=trip)
    run_dir = caught.value.run_directory
    progress, _ = sweep_evidence.load_sweep_progress(run_dir)
    assert [(r["alpha"], r["answeredDevGenerations"]) for r in progress] == [(0, 1), (0.4, 0)]
    _sweep(root, "r", family, monkeypatch, choose, run_directory=run_dir)
    block = _recommendations(run_dir)["fear"]
    assert block["winningCell"]["alpha"] == 0.2
    assert block["excludedUnanswered"] == [{"layer": 1, "alpha": 0.4}]


# --- a sweep that does not reason is unchanged ---------------------------------


def test_a_sweep_that_does_not_reason_keeps_its_keys(tmp_path, monkeypatch):
    root = str(tmp_path)
    _sweep_workspace(root, "off")

    def generate(model, prompt, *, model_id=None, max_tokens=0, temperature=0.0,
                 injections=None, prompt_mode=None, system_prompt=None,
                 qwen_thinking_enabled=False):
        return ("dread filled the quiet town before dawn broke 2" if injections
                else "the town woke slowly to a bright morning 2")

    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: {"fear": _bundle_wide()})
    monkeypatch.setattr(_owner_generate, "generate", generate)
    run_dir = tasks.sweep("off", root, model_provider=_plain_model,
                          log=lambda *_: None)
    for row in _dev_rows(run_dir):
        assert set(row) == {"kind", "concept", "layer", "alpha", "promptIndex", "text"}
    progress, recs = sweep_evidence.load_sweep_progress(run_dir)
    for row in progress:
        assert set(row) == {"concept", "layer", "alpha", "markerDensity",
                            "distinct2", "distinct2Ratio", "words",
                            "lengthInflated", "batteryAccuracy"}
    assert set(_recommendations(run_dir)["fear"]) == {
        "sweepRun", "criterion", "devPromptsHash", "devMaxTokens",
        "winningCell", "metrics"}


# --- the rule itself -------------------------------------------------------------


BASE = sel.BaselineCell(metric=0.0, distinct2=0.8, battery_accuracy=0.9)


def _cell(alpha, metric, answered=None, generations=None):
    return sel.SweepCell(layer=3, alpha=alpha, metric=metric, distinct2=0.8,
                         battery_accuracy=0.9, answered=answered,
                         generations=generations)


def test_selection_never_picks_or_ranks_a_cell_that_never_answered():
    criterion = sel.SelectionCriterion()
    silent = _cell(0.4, 0.9, answered=0, generations=3)
    partial = _cell(0.2, 0.5, answered=1, generations=3)
    assert sel.select_cell([silent, partial], BASE, criterion) == partial
    assert sel.ranked_candidates([silent, partial], BASE, criterion, 3) == [partial]
    assert sel.select_cell([silent], BASE, criterion) is None
    reason = sel.no_selection_reason([silent], BASE, criterion)
    assert "1 of 1 cells wrote no answer" in reason
    assert "reasoningMaxTokens" in reason
    # A cell that does not reason (no counts) is judged as it always was.
    plain = _cell(0.1, 0.3)
    assert sel.select_cell([plain], BASE, criterion) == plain
    assert sel.no_selection_reason([], BASE, criterion) == "the sweep measured no cells"


def test_the_legacy_single_prompt_sweep_records_each_answer(
        tmp_path, family, monkeypatch):
    root = str(tmp_path)
    _study(root, "legacy", spec=False, reasoningEffort="low",
           reasoningMaxTokens=REASONING_BUDGET, taskDescription=TOWN)
    run_dir = _sweep(root, "legacy", family, monkeypatch, _by_alpha({
        -4.0: lambda p: UNANSWERED, 2.0: lambda p: ANSWERED,
        4.0: lambda p: ANSWERED, 8.0: lambda p: UNANSWERED}))
    statuses = {r["alpha"]: r["answerStatus"] for r in _dev_rows(run_dir)}
    assert statuses == {-4.0: answer_reading.CUT_OFF_IN_REASONING,
                        2.0: answer_reading.ANSWERED,
                        4.0: answer_reading.ANSWERED,
                        8.0: answer_reading.CUT_OFF_IN_REASONING}


def test_the_judge_reads_each_side_s_answer_not_its_reasoning(
        tmp_path, family, monkeypatch):
    """A judgeScore objective scores answers: each side the judge sees is the
    development text's answer, the empty string when it wrote none."""
    import steerlab_server.experiment.judge_resources as judge_resources
    root = str(tmp_path)
    _reasoning_study(root, "j", alphas=[0.2, 0.4])
    d = es.load_raw("j", root)
    d["sweep"]["selection"] = {"objective": {"metric": "judgeScore"},
                               "constraints": {"coherenceFloor": 0.0}}
    d["judgeRubricFile"] = "prompts/rubrics/r.md"
    d["judgeRubricHash"] = _write(os.path.join(root, "prompts", "rubrics", "r.md"),
                                  "Which response is better?\n")
    d["judges"] = [{"name": "j1", "kind": "local", "model": "org/judge"}]
    es.save_raw(d, root)
    seen: list = []

    def judge(model, rubric, a, b, structured, task_prompt=None):
        seen.append((a, b))
        return {"winner": "tie"}

    monkeypatch.setattr(
        judge_resources, "judge_callable",
        lambda ref, provider, *, study_model=None, study_revision=None, stack=None:
            (judge, "fake-judge", {"actual": ref.model}))
    _sweep(root, "j", family, monkeypatch, _by_alpha({
        None: lambda p: PLAIN, 0.2: lambda p: ANSWERED,
        0.4: lambda p: UNANSWERED}))
    sides = {side.strip() for pair in seen for side in pair}
    assert sides == {"YES", ""}
