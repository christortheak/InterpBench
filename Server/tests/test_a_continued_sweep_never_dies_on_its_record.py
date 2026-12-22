"""A continued sweep is never killed by what its checkpoint recorded, and a
sweep that does not reason writes what it always wrote.

- A checkpoint whose generation-settings record is damaged, of a shape or a
  level this engine does not know, or whose ``config.json`` cannot be read,
  continues under the current settings as a mixed grid: loudly, stamped, and
  with what was there kept verbatim.
- A judgeScore cell or control of a reasoning sweep judged on no pairs has no
  objective (never a 0.5 that reads as a judged tie), and its pair count
  says so.
- An agent promoted from a continued sweep takes the level its cells'
  input actually carried, at a level its template accepts.
- A sweep that does not reason, inline or deferred, with controls, writes
  every file byte for byte as e217907a wrote it (run names and times aside);
  its ``config.json`` differs only by the ``sweepGeneration`` record.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

import pytest

import steerlab_server.experiment.generate as _owner_generate
import steerlab_server.experiment.judge_resources as judge_resources
import steerlab_server.experiment.vector_materialization as _owner_vector_materialization
from steerlab_server.experiment import agent_identity
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import model_capabilities as mc
from steerlab_server.experiment import promote
from steerlab_server.experiment import prompt_render
from steerlab_server.experiment import sweep_evidence
from steerlab_server.experiment import sweep_selection as sel
from steerlab_server.experiment import sweep_workflow as sw
from steerlab_server.experiment import tasks
from steerlab_server.experiment.model_variant import ModelVariant

from test_a_sweep_generates_as_its_study_runs import (
    _graded_study, _graded_sweep, _notes, _recommendation)
from test_an_unanswered_sweep_cell_cannot_win import (
    ANSWERED, PLAIN, SILENT, TOWN, SEA, _by_alpha, _judged_study, _sweep)
from test_model_capabilities import _family, _probe_family
from test_sweep_objectives import _deferred_sweep, _pin_judges
from test_sweep_promote import (
    _fake_bundle, _fake_generate, _fake_model, _sweep_workspace)

FIXTURES = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "Tests", "Fixtures", "cross-engine")


@pytest.fixture(scope="module")
def fixture():
    with open(os.path.join(FIXTURES, "model-capabilities.json"), encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def family(fixture):
    return _family(fixture, "message-channel")


@pytest.fixture(autouse=True)
def _fresh_memo():
    mc.forget_memo()
    yield
    mc.forget_memo()


# --- 1. a damaged record is one that cannot be reproduced ----------------------

DEV = {"promptMode": "chatAssistant", "reasoningEffort": "low",
       "renderedReasoningEffort": "low", "reasoningMaxTokens": 32, "maxTokens": 16}


def _dev(**changes):
    return {"devPrompts": {**DEV, **changes}, "battery": {}}


#: Wrong types at every level, unknown levels, and impossible budgets.
DAMAGED = [
    "garbage", 3, None, True, [], {}, {"battery": {}}, {"devPrompts": None},
    {"devPrompts": []}, {"devPrompts": "x"}, {"devPrompts": {}},
    {"devPrompts": {"reasoningEffort": ["low"]}},
    _dev(reasoningEffort="ultra"), _dev(reasoningEffort=5), _dev(reasoningEffort=None),
    _dev(reasoningMaxTokens=-1), _dev(reasoningMaxTokens=0),
    _dev(reasoningMaxTokens=3.5), _dev(reasoningMaxTokens="32"),
    _dev(reasoningMaxTokens=True), _dev(maxTokens=-16), _dev(maxTokens="16"),
    _dev(maxTokens=None), _dev(renderedReasoningEffort=["x"]),
    {"devPrompts": dict(DEV), "battery": "x"},
]


def _write_config(run_dir, text):
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as handle:
        handle.write(text)


def _with_record(run_dir, recorded):
    path = os.path.join(run_dir, "config.json")
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    config["notes"]["sweepGeneration"] = recorded
    _write_config(run_dir, json.dumps(config))


#: Damage to one field of the record the sweep itself wrote: unknown levels,
#: and budgets that are not positive integers. Each is unreadable.
FIELD_DAMAGE = [
    ("reasoningEffort", "ultra"), ("reasoningEffort", 5), ("reasoningEffort", None),
    ("reasoningEffort", ["low"]), ("reasoningMaxTokens", -1), ("reasoningMaxTokens", 0),
    ("reasoningMaxTokens", 3.5), ("reasoningMaxTokens", "32"),
    ("reasoningMaxTokens", True), ("maxTokens", -16), ("maxTokens", "16"),
    ("maxTokens", None), ("maxTokens", 16.5)]


def _resume_with(root, name, monkeypatch, damage):
    """Park a graded sweep, damage its record with ``damage(record)``, and
    continue it; returns the run, the record it continued under, and the log."""
    _graded_study(root, name)
    run_dir, _ = _graded_sweep(root, name, monkeypatch, park_after=4)
    current = _notes(run_dir)["sweepGeneration"]
    recorded = damage(json.loads(json.dumps(current)))
    _with_record(run_dir, recorded)
    logs: list[str] = []
    assert _graded_sweep(root, name, monkeypatch, run_directory=run_dir,
                         logs=logs)[0] == run_dir
    assert [line for line in logs if "MIXED GRID" in line]
    return run_dir, current, recorded


def _assert_mixed(run_dir, current, recorded, *, unreadable):
    notes = _notes(run_dir)
    assert notes["sweepGeneration"] == current
    (entry,) = notes["generationDriftAtContinuation"]
    assert entry["kind"] == "mixedGrid"
    assert entry["continuedUnder"] == current
    assert entry["cellsUnderPrevious"] == [
        {"concept": "fear", "layer": -1, "alpha": 0.0},
        {"concept": "fear", "layer": 2, "alpha": 0.2}]
    if unreadable:
        # What the Mac reads: a ``previous`` with a ``devPrompts`` object, a
        # flag, and the record kept verbatim.
        assert entry["previous"] == {"devPrompts": {}}
        assert entry["previousUnreadable"] is True
        assert entry["previousRecord"] == recorded
    else:
        assert entry["previous"] == recorded
        assert "previousUnreadable" not in entry
    # Both engines' readers phrase it.
    assert sw.readable_drift_entry(entry)
    note = _recommendation(run_dir)["generationDriftNote"]
    assert note.startswith("This grid is mixed: 2 row(s)")
    assert ("settings whose record could not be read" in note) is unreadable


@pytest.mark.parametrize("recorded", DAMAGED[:12], ids=lambda r: json.dumps(r)[:40])
def test_a_record_of_the_wrong_shape_continues_as_a_mixed_grid(
        tmp_path, monkeypatch, recorded):
    run_dir, current, kept = _resume_with(str(tmp_path), "d", monkeypatch,
                                          lambda _record: recorded)
    _assert_mixed(run_dir, current, kept, unreadable=True)


@pytest.mark.parametrize("field,value", FIELD_DAMAGE,
                         ids=lambda v: json.dumps(v))
def test_a_damaged_field_continues_as_a_mixed_grid(tmp_path, monkeypatch, field, value):
    def damage(record):
        record["devPrompts"][field] = value
        return record

    run_dir, current, kept = _resume_with(str(tmp_path), "f", monkeypatch, damage)
    _assert_mixed(run_dir, current, kept, unreadable=True)


@pytest.mark.parametrize("damage", [
    lambda r: {**r, "battery": "x"},
    lambda r: {**r, "devPrompts": {**r["devPrompts"], "renderedReasoningEffort": ["x"]}},
], ids=["battery", "rendered"])
def test_a_readable_record_that_differs_is_kept_in_the_entry(tmp_path, monkeypatch, damage):
    run_dir, current, kept = _resume_with(str(tmp_path), "r", monkeypatch, damage)
    _assert_mixed(run_dir, current, kept, unreadable=False)


@pytest.mark.parametrize("config", ["not json", "[1, 2]", '{"notes": 3}',
                                    '{"notes": {"generationDriftAtContinuation": "junk"}}'])
def test_an_unreadable_config_still_continues_and_is_stamped(
        tmp_path, monkeypatch, config):
    root = str(tmp_path)
    _graded_study(root, "u")
    run_dir, _ = _graded_sweep(root, "u", monkeypatch, park_after=4)
    _write_config(run_dir, config)
    assert _graded_sweep(root, "u", monkeypatch, run_directory=run_dir)[0] == run_dir
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as handle:
        stamped = json.load(handle)
    entries = stamped["notes"]["generationDriftAtContinuation"]
    # An unreadable config is a mixed grid; a readable one with no settings
    # record is a checkpoint from before the record.
    assert [e["kind"] for e in entries] == (
        ["checkpointPredatesRecord"] if config.startswith('{"notes": {')
        else ["mixedGrid"])
    # Nothing that was there is lost.
    kept = json.dumps(stamped)
    for fragment in ("not json", "[1, 2]", "3", "junk"):
        if fragment in config:
            assert fragment in kept or json.dumps(fragment) in kept


def test_the_reviewer_s_probe_shapes_never_raise(tmp_path):
    current = {"devPrompts": dict(DEV), "battery": {"reasoningEffort": "low"}}

    def armed(reasoning):
        if reasoning.get("reasoning_effort") not in (None, "low", "xhigh"):
            raise ValueError("unknown reasoningEffort")
        return object(), current

    for recorded in DAMAGED:
        _write_config(str(tmp_path), json.dumps({"notes": {"sweepGeneration": recorded}}))
        continuation = sw._continuation(str(tmp_path), current, None, armed)
        assert continuation.entry["kind"] == "mixedGrid"
        assert continuation.reasoning is None


def test_a_record_the_renderer_refuses_is_unreadable_not_fatal(tmp_path):
    current = {"devPrompts": dict(DEV)}

    def armed(reasoning):
        if reasoning:
            raise prompt_render.EffortUnrenderable("rejected level")
        return object(), {"devPrompts": dict(DEV, reasoningEffort="xhigh")}

    _write_config(str(tmp_path), json.dumps({"notes": {"sweepGeneration": _dev(
        reasoningEffort="medium")}}))
    continuation = sw._continuation(str(tmp_path), current, None, armed)
    assert continuation.entry["previousUnreadable"] is True
    assert "rejected level" in continuation.log_line


#: Earlier drift entries of shapes no engine writes, whose values would be
#: unhashable if used as a lookup key or a set member (sixth review, N1).
DAMAGED_HISTORY = [
    [{"kind": []}],
    [{"kind": {"mixedGrid": True}}],
    [{"kind": "mixedGrid", "previous": {"devPrompts": {}},
      "continuedUnder": {"devPrompts": {}}, "cellsUnderPrevious": [{"layer": []}]}],
    [{"kind": "mixedGrid", "cellsUnderPrevious": [
        {"concept": {"x": 1}, "layer": 2, "alpha": [0.2]}, "row", None]}],
]


@pytest.mark.parametrize("history", DAMAGED_HISTORY, ids=lambda h: json.dumps(h)[:48])
def test_a_damaged_earlier_entry_never_stops_a_continuation(tmp_path, monkeypatch, history):
    """A record that forces the mixed-grid fallback beside an earlier entry of
    a shape no engine writes: the sweep continues to its end, the earlier
    entry is kept as it was for diagnosis, and the new entry names the cells
    that ran under the unread record."""
    root = str(tmp_path)
    _graded_study(root, "n1")
    run_dir, _ = _graded_sweep(root, "n1", monkeypatch, park_after=4)
    path = os.path.join(run_dir, "config.json")
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    config["notes"]["sweepGeneration"] = {}
    config["notes"]["generationDriftAtContinuation"] = history
    _write_config(run_dir, json.dumps(config))
    assert _graded_sweep(root, "n1", monkeypatch, run_directory=run_dir)[0] == run_dir
    entries = _notes(run_dir)["generationDriftAtContinuation"]
    assert entries[:len(history)] == history
    (entry,) = entries[len(history):]
    assert entry["kind"] == "mixedGrid"
    assert entry["cellsUnderPrevious"] == [
        {"concept": "fear", "layer": -1, "alpha": 0.0},
        {"concept": "fear", "layer": 2, "alpha": 0.2}]
    assert os.path.exists(os.path.join(run_dir, "recommendations.json"))
    # Every reader passes over what it cannot phrase.
    for damaged in history:
        assert sw.readable_drift_entry(damaged) is (
            damaged.get("kind") == "mixedGrid" and "previous" in damaged)
    assert sw.generation_drift_note(entries) is not None


def test_a_note_counts_a_non_list_of_cells_as_none():
    entry = {"kind": "mixedGrid", "previous": {"devPrompts": dict(DEV)},
             "continuedUnder": {"devPrompts": dict(DEV, renderedReasoningEffort="on")},
             "cellsUnderPrevious": "three"}
    assert sw.generation_drift_note([entry]).startswith("This grid is mixed: 0 row(s)")


# --- 3. judged on no pairs is no value ----------------------------------------


def test_a_cell_judged_on_no_pairs_has_no_objective(tmp_path, family, monkeypatch):
    root = str(tmp_path)
    _judged_study(root, "np", alphas=[0.2])
    calls: list = []

    def judge(model, rubric, a, b, structured, task_prompt=None):
        calls.append(task_prompt)
        return {"winner": "tie"}

    monkeypatch.setattr(
        judge_resources, "judge_callable",
        lambda ref, provider, *, study_model=None, study_revision=None, stack=None:
            (judge, "fake-judge", {"actual": ref.model}))
    logs: list[str] = []
    run_dir = _sweep(root, "np", family, monkeypatch, _by_alpha({
        None: lambda p: SILENT, 0.2: lambda p: ANSWERED}), logs=logs)
    assert calls == []
    progress, _ = sweep_evidence.load_sweep_progress(run_dir)
    cell = next(r for r in progress if r["layer"] != -1)
    assert cell["objective"] is None
    assert cell["judgeScoredPairs"] == 0
    with open(os.path.join(run_dir, "sweep.csv"), encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    header = lines[0].split(",")
    row = dict(zip(header, next(l for l in lines[1:] if ",-1," not in l).split(",")))
    # The Mac's parser reads an empty objective as no value.
    assert row["objective"] == ""
    assert len(lines[1].split(",")) == len(header)
    with open(os.path.join(run_dir, "sweep-answers.json"), encoding="utf-8") as handle:
        cells = json.load(handle)["concepts"]["fear"]["cells"]
    assert cells[0]["judgeScoredPairs"] == 0
    assert [line for line in logs if "judged on no pairs" in line]
    assert "baseline wrote no answer" in _recommendation(run_dir)


def test_a_judged_cell_carries_its_pair_count(tmp_path, family, monkeypatch):
    root = str(tmp_path)
    _judged_study(root, "pc", alphas=[0.2], prompts=(TOWN, SEA))
    monkeypatch.setattr(
        judge_resources, "judge_callable",
        lambda ref, provider, *, study_model=None, study_revision=None, stack=None:
            (lambda *a, **k: {"winner": "tie"}, "fake-judge", {"actual": ref.model}))
    run_dir = _sweep(root, "pc", family, monkeypatch, _by_alpha({
        None: lambda p: PLAIN if p == TOWN else SILENT,
        0.2: lambda p: ANSWERED}))
    progress, _ = sweep_evidence.load_sweep_progress(run_dir)
    cell = next(r for r in progress if r["layer"] != -1)
    assert cell["judgeScoredPairs"] == 1
    assert cell["objective"] == 0.5


def test_a_control_with_no_value_passes_no_margin():
    assert sel.control_passes(0.9, None, 0.0) is False
    assert sel.control_passes(None, 0.1, 0.0) is False
    assert "judged on no pairs" in sel.control_failure_message(0.9, None, 0.1)
    assert "judged on no pairs" in sel.top_k_control_failure_message(
        [{"layer": 1, "alpha": 0.2, "metricValue": 0.9,
          "controlMetricValue": None}], 0.1)
    # A cell with no objective is never eligible.
    base = sel.BaselineCell(metric=0.5, distinct2=0.8, battery_accuracy=0.9)
    cell = sel.SweepCell(layer=1, alpha=0.2, metric=None, distinct2=0.8,
                         battery_accuracy=0.9)
    assert sel.select_cell([cell], base, sel.SelectionCriterion()) is None
    assert sel.ranked_candidates([cell], base, sel.SelectionCriterion(), 3) == []


# --- 4. the level a promoted agent takes ----------------------------------------


def _continued_run(tmp_path, dev):
    run = "20261219T000000000-exp-pr-sweep"
    run_dir = tmp_path / "runs" / run
    run_dir.mkdir(parents=True)
    (run_dir / "experiment.json").write_text(
        json.dumps({"reasoningEffort": "low"}), encoding="utf-8")
    entry = {"kind": "checkpointPredatesRecord",
             "ranUnder": {"devPrompts": dev, "battery": {}},
             "studySettings": {"devPrompts": dict(DEV), "battery": {}}}
    (run_dir / "config.json").write_text(
        json.dumps({"notes": {sw.GENERATION_DRIFT_KEY: [entry]}}), encoding="utf-8")
    return run


@pytest.mark.parametrize("label,model_id,expected", [
    # A thinking switch and no levels: the legacy switch rendered as ``on``.
    ("chatml-switch", "Qwen/Qwen3-14B", ("on", True)),
    # Levels and no switch: the legacy meaning, xhigh, is a level it takes.
    ("message-channel", "fixture/message-channel", ("xhigh", True)),
])
def test_the_agent_takes_the_level_its_cells_rendered(
        tmp_path, fixture, label, model_id, expected):
    capabilities = mc.effective(_probe_family(_family(fixture, label)))
    rendered = agent_identity.rendered_effort(
        prompt_render.LEGACY_THINKING_EFFORT, model_id, capabilities,
        prompt_mode=prompt_render.CHAT_ASSISTANT)
    run = _continued_run(tmp_path, {
        "promptMode": "chatAssistant", "reasoningEffort": "xhigh",
        "renderedReasoningEffort": rendered, "reasoningMaxTokens": None,
        "maxTokens": 16})
    level = promote._sweep_run_level(run, "pr", "fear", str(tmp_path))
    assert level == expected
    agent = ModelVariant(name="a", base_model_id=model_id, base_revision="0" * 40,
                         injections=[], prompt_mode=prompt_render.CHAT_ASSISTANT,
                         qwen_thinking_enabled=level[1], reasoning_effort=level[0])
    # A level its template accepts, rendering exactly what the cells carried.
    assert agent_identity.variant_effort_violations(agent, capabilities) == []
    assert agent_identity.rendered_effort(
        level[0], model_id, capabilities,
        prompt_mode=prompt_render.CHAT_ASSISTANT) == rendered


def test_the_legacy_meaning_would_be_refused_on_a_switch_template(fixture):
    """Why the rendered value is the one taken: on the Qwen shape the legacy
    meaning, xhigh, is a level the template ignores."""
    capabilities = mc.effective(_probe_family(_family(fixture, "chatml-switch")))
    agent = ModelVariant(name="a", base_model_id="Qwen/Qwen3-14B",
                         base_revision="0" * 40, injections=[],
                         prompt_mode=prompt_render.CHAT_ASSISTANT,
                         qwen_thinking_enabled=True, reasoning_effort="xhigh")
    assert agent_identity.variant_effort_violations(agent, capabilities)


def test_cells_whose_input_carried_no_thinking_give_an_agent_that_does_not_think(
        tmp_path):
    run = _continued_run(tmp_path, {
        "promptMode": "chatAssistant", "reasoningEffort": "xhigh",
        "renderedReasoningEffort": "off", "reasoningMaxTokens": None,
        "maxTokens": 16})
    assert promote._sweep_run_level(run, "pr", "fear", str(tmp_path)) == (None, False)


def test_a_record_with_no_readable_level_says_so_on_the_certificate(tmp_path):
    run = _continued_run(tmp_path, {"reasoningEffort": "ultra", "maxTokens": 16})
    effort, _thinking = promote._sweep_run_level(run, "pr", "fear", str(tmp_path))
    assert effort == "low"
    promotion = {"sweepRun": run}
    promote._stamp_promotion_drift(promotion, str(tmp_path), effort)
    assert "could not be read from the record" in promotion[sw.GENERATION_DRIFT_NOTE_KEY]


# --- 2. a sweep that does not reason writes what it always wrote -----------------

#: sha256 of each file e217907a wrote for the same sweep, read as UTF-8 (with
#: replacement), its run name written RUN and its times TS / TIME.
E217907A = {
    "inline_marker": {
        "dev-generations.jsonl": "83efcd1ce78339355873ddddf2c30f8eefeb4fd410f1fb49ad756ecb2acd3c76",
        "experiment-hash.txt": "d245725bc8d7a9d6f8f44e720105b192311d45c02b48b33f196bdf587d1bb206",
        "experiment.json": "591d22e55ba18f43bf97a07c73837091351c8f0f96420ed2bdd6bcd036ed51d4",
        "fear.json": "0083bf631815d5e54af7b2b845347586fc012f10392ac25bb15fa85f07c8d766",
        "fear.safetensors": "70cf9f6636197cbf0e93d8e27e9f2aa80a39f6fb0270558bc87d1ce1b16336dc",
        "recommendations.json": "a1b1cfd06a9407c081cb7d3a00acb0fa414211981eda51f4fd417a775f93739a",
        "sweep-progress.jsonl": "b0705cff3139c6306ade27c118b4cae03c6ffb45d77d60339ddd983d77f36492",
        "sweep.csv": "a2f55575f7b7f95e8ab28f241e95fcf2a904ddffef5562e99480faaab9e23595",
        "task.txt": "7b18b4e149d2c09f9fffaa01ccb625d2b33c9892242bd3b5071ddfe5e04d82b8"},
    "inline_judge": {
        "dev-generations.jsonl": "83efcd1ce78339355873ddddf2c30f8eefeb4fd410f1fb49ad756ecb2acd3c76",
        "experiment-hash.txt": "b1cee2ec161b43575d6eb4877aa119bed8d3dfd59880692c7c0d13b2605e8400",
        "experiment.json": "ad8ff1e5d4bd2caa4312398da7b0989cf5cd5fd1cecdb53ece535ce4912e9fd3",
        "fear.json": "0083bf631815d5e54af7b2b845347586fc012f10392ac25bb15fa85f07c8d766",
        "fear.safetensors": "70cf9f6636197cbf0e93d8e27e9f2aa80a39f6fb0270558bc87d1ce1b16336dc",
        "recommendations.json": "2a3519efdecd92819cac51aac57d2f44f2de60a9a2a79bbf0f9caf0a42a8f90f",
        "sweep-progress.jsonl": "1fcfa868bf01f7d2da570a0a4e38cb545215e186047aa8c9745701fccd5a1580",
        "sweep.csv": "f6379d53dd01be3769022a5be12ffd091b40b29a60622cd5d20987f1a114489c",
        "task.txt": "7b18b4e149d2c09f9fffaa01ccb625d2b33c9892242bd3b5071ddfe5e04d82b8"},
    "deferred": {
        "awaiting-judgment.json": "d208e7598ff2b8ac7e07094ef1e6d78f500a8bea429981ca7f8dd9240225edcd",
        "deferred-selection.json": "9b1bb97f0af9a72629d4152d1afae2f9feb1a9c089e1524e2253eac22fe8bea5",
        "dev-generations.jsonl": "83efcd1ce78339355873ddddf2c30f8eefeb4fd410f1fb49ad756ecb2acd3c76",
        "experiment-hash.txt": "f4933372dfcf4b964a8e0635ec7e4b2594106b91871dac2db9b5a5fc2dd81181",
        "experiment.json": "385468de0de0c0f05e63d4baeb1c94af13543623c943c898ead267c3c68499e1",
        "fear.json": "2c101d9c8cb6d136f44a24a9a87634be6708f423fc9168b362a5eae2dd6582d2",
        "fear.safetensors": "70cf9f6636197cbf0e93d8e27e9f2aa80a39f6fb0270558bc87d1ce1b16336dc",
        "judging-manifest.json": "ad1f206d5cb2ea4b5a0292c9fdb07d90ae23051906ecd1cd06896b4fde8ba931",
        "judging-map.json": "da05070eba70474444b5d484ce76b594db204409aa1e54e88cd1cda13d76d606",
        "judging-packets.jsonl": "4ef15e51dc1a60d1a187b1f046662af48579c85a68352ae11145da6f0198f679",
        "recommendations.json": "f3e8033cc762ae898a4eeb20235a6636ac68c58269611c1ecff12a05f0c74225",
        "sweep-progress.jsonl": "c0368ed4daafd10bb72884a307f66e9c3950d803c8c021da1746c196e1df2497",
        "sweep.csv": "294737e3e04cf4530e249ba2ca3d539910e6406ad6ad9cc77011ea0b45f19741",
        "task.txt": "7b18b4e149d2c09f9fffaa01ccb625d2b33c9892242bd3b5071ddfe5e04d82b8"},
}

#: e217907a's config.json keys, and its notes'; the notes now also record
#: ``sweepGeneration`` (round 1's record, which a continuation reads).
CONFIG_KEYS = ["appVersion", "createdAt", "dtype", "experiment", "experimentHash",
               "jobId", "modelID", "notes", "platform", "pythonEnvironment",
               "revision", "runId", "runType", "samplesPerItem", "schemaVersion",
               "seedPolicy", "substrate", "temperature"]


def _check_against_e217907a(tag, run_dir):
    run = os.path.basename(run_dir)
    files = sorted(n for n in os.listdir(run_dir)
                   if os.path.isfile(os.path.join(run_dir, n)))
    assert files == sorted([*E217907A[tag], "config.json"])
    for name, expected in E217907A[tag].items():
        with open(os.path.join(run_dir, name), "rb") as handle:
            text = handle.read().decode("utf-8", "replace")
        text = text.replace(run, "RUN")
        text = re.sub(r"\d{8}T\d{9}", "TS", text)
        text = re.sub(r"\d{4}-\d\d-\d\dT[\d:.]+Z?", "TIME", text)
        assert hashlib.sha256(text.encode()).hexdigest() == expected, name
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as handle:
        config = json.load(handle)
    assert sorted(config) == CONFIG_KEYS
    # ``sweepInputs``: what every sweep is scored on, since the eleventh review.
    assert sorted(config["notes"]) == ["promptReading", "sweepGeneration", "sweepInputs"]


def test_an_inline_sweep_that_does_not_reason_writes_what_it_wrote(
        tmp_path, monkeypatch):
    root = str(tmp_path)
    _sweep_workspace(root, "inl", revision="abc",  # as when the digests were taken
                     selection={"controls": {"matchedNormRandomMargin": 0.0}})
    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: {"fear": _fake_bundle()})
    monkeypatch.setattr(_owner_generate, "generate", _fake_generate())
    _check_against_e217907a("inline_marker", tasks.sweep(
        "inl", root, model_provider=_fake_model, log=lambda *_: None))


def test_an_inline_judged_sweep_that_does_not_reason_writes_what_it_wrote(
        tmp_path, monkeypatch):
    root = str(tmp_path)
    _sweep_workspace(root, "inj", revision="abc",
                     selection={"objective": {"metric": "judgeScore"},
                                "controls": {"matchedNormRandomMargin": 0.1}})
    _pin_judges(root, "inj")
    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: {"fear": _fake_bundle()})
    monkeypatch.setattr(_owner_generate, "generate", _fake_generate())

    def judge(model, rubric, a, b, structured, task_prompt=None):
        return {"winner": "A" if "dread" in a else "B"}

    monkeypatch.setattr(
        judge_resources, "judge_callable",
        lambda ref, provider, *, study_model=None, study_revision=None, stack=None:
            (judge, "fake-judge", {"actual": ref.model}))
    _check_against_e217907a("inline_judge", tasks.sweep(
        "inj", root, model_provider=_fake_model, log=lambda *_: None))


def test_a_deferred_sweep_that_does_not_reason_writes_what_it_wrote(
        tmp_path, monkeypatch):
    root = str(tmp_path)
    run_dir, _ = _deferred_sweep(root, "jsdef", monkeypatch, margin=0.1)
    _check_against_e217907a("deferred", run_dir)
    with open(os.path.join(run_dir, "deferred-selection.json"), encoding="utf-8") as h:
        assert "controls" not in json.load(h)["concepts"]["fear"]
    with open(os.path.join(run_dir, "judging-manifest.json"), encoding="utf-8") as h:
        assert json.load(h)["selectionContextSha256"] == \
            E217907A["deferred"]["deferred-selection.json"]
