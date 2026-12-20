"""A reasoning sweep's work done by an engine from before the answer rules.

An engine before the rules (e217907a and earlier) counted no answers: its
grid rows carry no answered counts, its development texts no
``answerStatus``, and its ``config.json`` no record of the settings its
generations ran under. Its work is kept, and read under the rules a fresh
sweep applies (sixth review, F4):

- a row's answers are read from its retained development text by the shared
  answer reading; a cell that never answered cannot win, and a baseline that
  never answered selects nothing;
- where the text cannot settle them, they are unknown: the grid and the
  recommendation stay inspectable, the recommendation says so
  (``answersUnknown``), and promotion by the criterion holds it back, with a
  person's explicit cell (``--cell … --reason …``) as the way to accept it;
- a concept selected before the checkpoint is selected again under the
  rules, from its rows, with no cell regenerated;
- a sweep the earlier engine COMPLETED is promoted at the level its cells
  ran at (the thinking switch alone), with the note a continuation gives,
  and under the same answer rules.

The handoff is real: the earlier engine's package (``git archive
e217907a``) runs in a separate process, and this engine continues or
promotes from what it wrote. The test is skipped where the checkout does not
hold that commit (a shallow clone).
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import steerlab_server.experiment.generate as _owner_generate
import steerlab_server.experiment.vector_materialization as _owner_vector_materialization
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import model_capabilities as mc
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import sweep_evidence
from steerlab_server.experiment import sweep_selection as sel
from steerlab_server.experiment import tasks
from steerlab_server.experiment.manifest import Manifest

from test_a_sweep_generates_as_its_study_runs import _graded_study
from test_sweep_promote import _concept_fixture, _fake_bundle

EARLIER_ENGINE = "e217907a"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BATTERY = "What is 1+1?"
#: The unsteered reply: a closed reasoning block, then the answer.
PLAIN = "<think>calm</think>the town woke 2"
#: A steered reply that never left its reasoning (the block never closed).
OPEN = "<think>dread dread dread dread"
#: A steered reply with no tag at all: with no capability record saying
#: whether the template opened the block in the prompt, its text cannot
#: settle whether it is all reasoning or a direct answer.
TAGLESS = "dread dread dread dread"
#: A steered reply that answered.
ANSWERED = "<think>x</think>dread town 2"

#: Run with the earlier engine's package first on ``sys.path`` (``-I``: the
#: current checkout's editable install is never preferred).
DRIVER = r'''
import json, sys
from contextlib import contextmanager
from types import SimpleNamespace
old, root, name, spec_path = sys.argv[1:5]
sys.path.insert(0, old)
import steerlab_server
assert steerlab_server.__file__.startswith(old), steerlab_server.__file__
from steerlab_server.experiment import generate as G, resume, tasks
from steerlab_server.experiment import vector_materialization as VM
from steerlab_server.experiment.manifest import Manifest
from steerlab_server.steering.vector_store import ConceptVectors
with open(spec_path, encoding="utf-8") as handle:
    spec = json.load(handle)
manifest = Manifest.load(name, root)
bundles = {c.name: VM.ConceptVectorBundle(
               vectors=ConceptVectors(per_layer=[[1.0, 0.0]] * 4),
               residual_norm_per_layer=[1.0] * 4,
               residual_norm_source="extraction-stimuli",
               stimulus_hash=c.stimulus_set_hash)
           for c in manifest.concepts}
VM.extract_all = lambda model, manifest, root: bundles
flag = resume.CheckpointFlag()
steered = list(spec["steered"])
calls = []
def generate(model, prompt, **kwargs):
    calls.append(1)
    if spec.get("parkAfter") and len(calls) == spec["parkAfter"]:
        flag.request()
    if prompt == spec["batteryPrompt"]:
        return "2"
    if not kwargs.get("injections"):
        return spec["plain"]
    return steered.pop(0) if len(steered) > 1 else steered[0]
G.generate = generate
@contextmanager
def provider(model_id, revision):
    yield SimpleNamespace(revision=revision)
try:
    out = tasks.sweep(name, root, model_provider=provider, checkpoint=flag,
                      log=lambda *_: None)
    print(json.dumps({"runDirectory": out, "parked": False}))
except resume.CheckpointRequested as parked:
    print(json.dumps({"runDirectory": parked.run_directory, "parked": True}))
'''


@pytest.fixture(scope="module")
def earlier_engine(tmp_path_factory):
    """The earlier engine's ``steerlab_server`` package, extracted once."""
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    found = subprocess.run(["git", "-C", REPO, "cat-file", "-e",
                            f"{EARLIER_ENGINE}^{{commit}}"], capture_output=True)
    if found.returncode != 0:
        pytest.skip(f"this checkout does not hold {EARLIER_ENGINE} (a shallow clone)")
    where = tmp_path_factory.mktemp("earlier-engine")
    archive = subprocess.run(["git", "-C", REPO, "archive", EARLIER_ENGINE,
                              "Server/steerlab_server"], capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(where)], input=archive.stdout, check=True)
    driver = where / "driver.py"
    driver.write_text(DRIVER, encoding="utf-8")
    return str(where / "Server"), str(driver)


@pytest.fixture(autouse=True)
def _fresh_memo():
    mc.forget_memo()
    yield
    mc.forget_memo()


#: A model id whose chat template, by the id heuristic, has a thinking
#: switch and assumes the levels: the legacy switch renders as ``xhigh``.
THINKING_MODEL = "Qwen/Qwen3-8B"


def _study(root, name, *, concepts=("fear",), model_id=None):
    """The graded study (reasoning at ``low`` under its own budget, three
    alphas, one development prompt, one battery item), every cell eligible
    by coherence, with ``concepts`` attached. ``model_id`` renames the
    study's model, and its vector artifacts' with it."""
    _graded_study(root, name)
    for concept in concepts[1:]:
        _concept_fixture(root, concept)
        es.attach(name, [concept], root=root)
    d = es.load_raw(name, root)
    d["sweep"]["selection"] = {"constraints": {"coherenceFloor": 0.0}}
    if model_id is not None:
        d["modelID"] = model_id
        for sidecar in glob.glob(os.path.join(root, "runs", "*", "*.json")):
            with open(sidecar, encoding="utf-8") as handle:
                text = handle.read()
            if '"modelID"' in text:
                record = json.loads(text)
                if isinstance(record, dict) and "modelID" in record:
                    record["modelID"] = model_id
                    with open(sidecar, "w", encoding="utf-8") as handle:
                        json.dump(record, handle)
    es.save_raw(d, root)


def _earlier_sweep(earlier_engine, root, name, *, steered, park_after=None):
    """Run the sweep with the earlier engine; its run directory and whether
    it parked."""
    package, driver = earlier_engine
    spec_path = os.path.join(root, f"{name}-earlier.json")
    with open(spec_path, "w", encoding="utf-8") as handle:
        json.dump({"batteryPrompt": BATTERY, "plain": PLAIN, "steered": steered,
                   "parkAfter": park_after}, handle)
    done = subprocess.run([sys.executable, "-I", driver, package, root, name,
                           spec_path], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["parked"] is (park_after is not None)
    return out["runDirectory"]


def _continue(root, name, run_dir, monkeypatch, *, steered=ANSWERED, logs=None,
              calls=None):
    """Continue the parked sweep with this engine; ``calls`` collects each
    steered development call's prompt."""
    manifest = Manifest.load(name, root)
    bundles = {c.name: _fake_bundle(c.stimulus_set_hash) for c in manifest.concepts}

    def generate(model, prompt, **kwargs):
        if calls is not None and prompt != BATTERY and kwargs.get("injections"):
            calls.append(prompt)
        if prompt == BATTERY:
            return "2"
        return steered if kwargs.get("injections") else PLAIN

    @contextmanager
    def provider(model_id, revision):
        yield SimpleNamespace(revision=revision)

    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: bundles)
    monkeypatch.setattr(_owner_generate, "generate", generate)
    return tasks.sweep(name, root, model_provider=provider, run_directory=run_dir,
                       log=(logs.append if logs is not None else lambda *_: None))


def _json(run_dir, name):
    with open(os.path.join(run_dir, name), encoding="utf-8") as handle:
        return json.load(handle)


# --- a parked sweep, continued ------------------------------------------------


def test_an_earlier_cell_that_never_answered_cannot_win(
        tmp_path, monkeypatch, earlier_engine):
    """The reviewer's handoff: the earlier engine parks after the baseline and
    the first cell, whose reasoning never closed; it would win on density."""
    root = str(tmp_path)
    _study(root, "h")
    run_dir = _earlier_sweep(earlier_engine, root, "h", steered=[OPEN], park_after=4)
    logs: list[str] = []
    _continue(root, "h", run_dir, monkeypatch, logs=logs)
    block = _json(run_dir, "recommendations.json")["fear"]
    assert block["winningCell"] == {"layer": 2, "alpha": 0.4}
    assert block["excludedUnanswered"] == [{"layer": 2, "alpha": 0.2}]
    assert block["baselineDevAnswers"] == {"answered": 1, "generations": 1}
    assert sel.ANSWERS_UNKNOWN_KEY not in block
    answers = _json(run_dir, "sweep-answers.json")["concepts"]["fear"]
    assert answers["baseline"] == {"answeredDevGenerations": 1, "devGenerations": 1,
                                   "answersReadFromRetainedText": True}
    assert answers["excludedUnanswered"] == [{"layer": 2, "alpha": 0.2}]
    assert [line for line in logs if "did not count their answers" in line]
    # The journal the earlier engine wrote is never rewritten.
    rows, _ = sweep_evidence.load_sweep_progress(run_dir)
    assert "answeredDevGenerations" not in rows[0]


def test_an_earlier_cell_whose_answers_are_unknown_is_held_back(
        tmp_path, monkeypatch, earlier_engine):
    root = str(tmp_path)
    _study(root, "u")
    run_dir = _earlier_sweep(earlier_engine, root, "u", steered=[TAGLESS], park_after=4)
    _continue(root, "u", run_dir, monkeypatch)
    block = _json(run_dir, "recommendations.json")["fear"]
    # Kept in the grid and recommended, and marked.
    assert block["winningCell"] == {"layer": 2, "alpha": 0.2}
    assert block[sel.ANSWERS_UNKNOWN_KEY] == {
        "winningCell": True, "baseline": False,
        "cells": [{"layer": 2, "alpha": 0.2}]}
    assert "could not be established" in block[sel.ANSWERS_UNKNOWN_NOTE_KEY]
    assert "devAnswers" not in block
    answers = _json(run_dir, "sweep-answers.json")["concepts"]["fear"]
    assert answers["answersUnknown"] == [{"layer": 2, "alpha": 0.2}]
    with pytest.raises(promote_mod.PromoteError) as refused:
        promote_mod.promote("u", "fear", root=root, log=lambda *_: None)
    assert "could not be established" in str(refused.value)
    assert refused.value.gate == "promotionEvidence"
    assert "--cell 2:0.2 --reason" in refused.value.repair_action
    # The established override accepts it, and the certificate says so.
    out = promote_mod.promote("u", "fear", cell=(2, 0.2), override_reason="read by hand",
                              root=root, log=lambda *_: None)
    promotion = out["variant"]["promotion"]
    assert promotion["promotedBy"] == "manualOverride"
    assert promotion[sel.ANSWERS_UNKNOWN_KEY] == {"winningCell": True, "baseline": False}
    assert promotion[sel.ANSWERS_UNKNOWN_NOTE_KEY].endswith(
        "A person accepted the cell by promoting it explicitly.")


def test_a_concept_selected_before_the_checkpoint_is_selected_again(
        tmp_path, monkeypatch, earlier_engine):
    """The earlier engine selects ``fear`` (its first cell never answered) and
    parks at ``calm``: ``fear`` is selected again from its rows."""
    root = str(tmp_path)
    _study(root, "s", concepts=("fear", "calm"))
    # Baseline (two calls) and three cells (two calls each): the request
    # lands on the last cell, so the earlier engine parks once fear is
    # selected, before calm begins.
    run_dir = _earlier_sweep(earlier_engine, root, "s",
                             steered=[OPEN, ANSWERED, ANSWERED], park_after=8)
    _, journaled = sweep_evidence.load_sweep_progress(run_dir)
    assert journaled["fear"]["winningCell"] == {"layer": 2, "alpha": 0.2}
    calls: list = []
    _continue(root, "s", run_dir, monkeypatch, calls=calls)
    recommendations = _json(run_dir, "recommendations.json")
    assert recommendations["fear"]["winningCell"] == {"layer": 2, "alpha": 0.4}
    assert recommendations["fear"]["excludedUnanswered"] == [{"layer": 2, "alpha": 0.2}]
    assert isinstance(recommendations["calm"], dict)
    # Only calm's three cells were generated: no fear cell again.
    assert len(calls) == 3


def _dev_rows(run_dir):
    with open(os.path.join(run_dir, "dev-generations.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# --- a sweep the earlier engine completed --------------------------------------


def test_a_completed_earlier_sweep_promotes_at_the_level_its_cells_ran_at(
        tmp_path, earlier_engine):
    root = str(tmp_path)
    _study(root, "c", model_id=THINKING_MODEL)
    _earlier_sweep(earlier_engine, root, "c", steered=[ANSWERED])
    out = promote_mod.promote("c", "fear", root=root, log=lambda *_: None)
    variant = out["variant"]
    # The thinking switch alone: the legacy level, as a continuation of the
    # same checkpoint would have said, never the declared ``low``; this
    # template takes the level, so its input carried xhigh.
    assert variant["reasoningEffort"] == "xhigh"
    promotion = variant["promotion"]
    (entry,) = promotion["generationDriftAtContinuation"]
    assert entry["kind"] == "completedBeforeRecord"
    assert entry["ranUnder"]["devPrompts"] == {
        "promptMode": "chatAssistant", "reasoningEffort": "xhigh",
        "renderedReasoningEffort": "xhigh", "reasoningMaxTokens": None,
        "maxTokens": 16}
    assert entry["studySettings"]["devPrompts"] == {
        "reasoningEffort": "low", "reasoningMaxTokens": 32, "maxTokens": 16}
    note = promotion["generationDriftNote"]
    assert note.startswith(
        "This sweep's cells ran under reasoning effort xhigh under one budget of "
        "16 tokens shared by reasoning and answer, not the study's declared "
        "reasoning effort low with a reasoning budget of 32 tokens beside an "
        "answer budget of 16: it completed under an engine that did not record")
    assert note.endswith("The agent thinks at reasoning effort xhigh, the level its "
                         "cells ran at; in a run of this study it reasons under the "
                         "study's own reasoning budget, where its cells shared one "
                         "budget between reasoning and answer.")


def test_a_completed_earlier_sweep_on_a_template_without_a_switch_does_not_think(
        tmp_path, earlier_engine):
    """The input of a model whose template has no thinking switch carried no
    thinking, whatever the switch said: the agent does not think, as a
    continuation of the same checkpoint would have stamped it (the rendered
    level, never the switch's xhigh)."""
    root = str(tmp_path)
    _study(root, "o")    # the fixture's model id: no switch, by the heuristic
    _earlier_sweep(earlier_engine, root, "o", steered=[ANSWERED])
    out = promote_mod.promote("o", "fear", root=root, log=lambda *_: None)
    variant = out["variant"]
    assert "reasoningEffort" not in variant
    assert variant["qwenThinkingEnabled"] is False
    promotion = variant["promotion"]
    (entry,) = promotion["generationDriftAtContinuation"]
    assert entry["ranUnder"]["devPrompts"]["renderedReasoningEffort"] == "off"
    assert promotion["generationDriftNote"].endswith(
        "The agent does not think: its cells' input carried no thinking.")


def test_a_completed_earlier_sweep_whose_winner_never_answered_is_held_back(
        tmp_path, earlier_engine):
    root = str(tmp_path)
    _study(root, "n")
    _earlier_sweep(earlier_engine, root, "n", steered=[OPEN, ANSWERED, ANSWERED])
    with pytest.raises(promote_mod.PromoteError) as refused:
        promote_mod.promote("n", "fear", root=root, log=lambda *_: None)
    assert "the winning cell wrote no answer" in str(refused.value)
    assert "--cell 2:0.2 --reason" in refused.value.repair_action


def test_a_completed_sweep_with_no_engine_named_records_its_level_as_unknown(
        tmp_path, earlier_engine):
    """Where the run does not establish its engine, the level is unknown and
    the certificate says so; it is never the declared level said silently."""
    root = str(tmp_path)
    _study(root, "k")
    run_dir = _earlier_sweep(earlier_engine, root, "k", steered=[ANSWERED])
    config = _json(run_dir, "config.json")
    del config["substrate"]
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    promotion = promote_mod.promote("k", "fear", root=root,
                                    log=lambda *_: None)["variant"]["promotion"]
    (entry,) = promotion["generationDriftAtContinuation"]
    assert entry["ranUnderUnknown"] is True
    assert promotion["generationDriftNote"].startswith(
        "The settings this sweep's cells ran under are not recorded")
    assert "could not be read from the record" in promotion["generationDriftNote"]


# --- without the earlier engine: rows stripped of their counts ------------------


def test_a_row_whose_retained_text_was_capped_is_unknown(tmp_path, monkeypatch):
    """The in-process twin of the unknown case, for a checkout without the
    earlier commit: a current-engine checkpoint with its counts, answer
    statuses, and record removed, and its first cell's retained text capped."""
    from test_a_sweep_generates_as_its_study_runs import _graded_sweep
    root = str(tmp_path)
    _study(root, "t")
    run_dir, _ = _graded_sweep(root, "t", monkeypatch, park_after=4)
    progress = os.path.join(run_dir, "sweep-progress.jsonl")
    with open(progress, encoding="utf-8") as handle:
        entries = [json.loads(line) for line in handle if line.strip()]
    for entry in entries:
        for key in ("answeredDevGenerations", "devGenerations"):
            entry["row"].pop(key, None)
    with open(progress, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(e) + "\n" for e in entries)
    rows = _dev_rows(run_dir)
    for row in rows:
        row.pop("answerStatus", None)
        if row["kind"] == "cell":
            row["truncated"] = True
    with open(os.path.join(run_dir, "dev-generations.jsonl"), "w",
              encoding="utf-8") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in rows)
    config = _json(run_dir, "config.json")
    del config["notes"]["sweepGeneration"]
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    readings = sweep_evidence.load_dev_generations(run_dir)
    facts = sweep_evidence.retained_reading_facts(run_dir)
    assert sweep_evidence.retained_answer_counts(
        readings, kind="cell", concept="fear", layer=2, alpha=0.2,
        prompt_count=1, facts=facts) is None
    rows_now, _ = sweep_evidence.load_sweep_progress(run_dir)
    sweep_evidence.settle_resumed_answers(run_dir, rows_now, 1)
    assert rows_now[1]["answersUnknown"] is True
    assert "answeredDevGenerations" not in rows_now[1]


# --- what this gate never does --------------------------------------------------


def test_a_retried_promotion_returns_the_agent_it_minted(tmp_path, monkeypatch):
    """A promotion that already minted its agent is returned unchanged on a
    retry (a resubmitted pipeline stage after the engine upgrade), even when
    its recommendation was made before the answer rules and nothing retained
    establishes its answers: the gate holds back a NEW agent only."""
    from test_agent_round2 import _promotable_at
    root = str(tmp_path)
    sweep = _promotable_at(root, "medium")
    run_dir = os.path.join(root, "runs", sweep.SELECTION_BLOCK["sweepRun"])
    entries = _json(run_dir, "recommendations.json")
    for entry in entries.values():
        entry.pop("devAnswers", None)
        entry.pop("baselineDevAnswers", None)
    with open(os.path.join(run_dir, "recommendations.json"), "w",
              encoding="utf-8") as handle:
        json.dump(entries, handle)
    raw = es.load_raw("pr", root)
    for condition in raw["conditions"]:
        if isinstance(condition.get("selection"), dict):
            condition["selection"].pop("devAnswers", None)
            condition["selection"].pop("baselineDevAnswers", None)
    es.save_raw(raw, root)
    # Minted by an engine before the gate existed.
    with monkeypatch.context() as earlier:
        earlier.setattr(promote_mod, "_require_established_answers",
                        lambda *args, **kwargs: {})
        minted = promote_mod.promote("pr", "fear", root=root, log=lambda *_: None)
    with open(minted["path"], "rb") as handle:
        certificate = handle.read()
    again = promote_mod.promote("pr", "fear", root=root, log=lambda *_: None)
    assert again.get("idempotentReuse") is True
    assert again["path"] == minted["path"]
    with open(minted["path"], "rb") as handle:
        assert handle.read() == certificate
    # A new agent from the same recommendation is still held back.
    with pytest.raises(promote_mod.PromoteError, match="could not be established"):
        promote_mod.promote("pr", "fear", root=root, log=lambda *_: None,
                            agent_name="another")


#: Lines a damaged ``dev-generations.jsonl`` may hold: a kind or concept that
#: is a list or an object makes no key.
DAMAGED_LINES = [
    {"kind": "cell", "concept": ["fear"], "layer": 2, "alpha": 0.2,
     "promptIndex": 0, "text": PLAIN},
    {"kind": {"cell": True}, "concept": "fear", "layer": 2, "alpha": 0.2,
     "promptIndex": 0, "text": PLAIN},
    {"kind": "cell", "concept": {"name": "fear"}, "layer": 2, "alpha": 0.4,
     "promptIndex": 0, "text": PLAIN},
]


def _damage(run_dir, *, journal_row=False):
    with open(os.path.join(run_dir, "dev-generations.jsonl"), "a",
              encoding="utf-8") as handle:
        handle.writelines(json.dumps(line) + "\n" for line in DAMAGED_LINES)
    if journal_row:
        with open(os.path.join(run_dir, "sweep-progress.jsonl"), "a",
                  encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": "row", "row": {
                "concept": ["fear"], "layer": 9, "alpha": 0.8,
                "markerDensity": 0.0}}) + "\n")


def test_damaged_retained_lines_are_skipped(tmp_path):
    run_dir = str(tmp_path)
    good = {"kind": "cell", "concept": "fear", "layer": 2, "alpha": 0.2,
            "promptIndex": 0, "text": ANSWERED}
    with open(os.path.join(run_dir, "dev-generations.jsonl"), "w",
              encoding="utf-8") as handle:
        handle.writelines(json.dumps(line) + "\n"
                          for line in [*DAMAGED_LINES, good])
    generations = sweep_evidence.load_dev_generations(run_dir)
    assert list(generations.values()) == [good]
    facts = sweep_evidence.retained_reading_facts(run_dir)
    assert sweep_evidence.retained_answer_counts(
        generations, kind="cell", concept=["fear"], layer=2, alpha=0.2,
        prompt_count=1, facts=facts) is None


def test_a_journal_row_naming_no_concept_is_unknown_and_never_raises(tmp_path):
    rows = [{"concept": ["fear"], "layer": 2, "alpha": 0.2},
            {"concept": {"name": "fear"}, "layer": 2, "alpha": 0.4}]
    concepts = sweep_evidence.settle_resumed_answers(str(tmp_path), rows, 1)
    assert concepts == set()
    assert all(row["answersUnknown"] is True for row in rows)


def test_a_status_recorded_at_generation_reads_a_capped_text(tmp_path):
    """A retained text was capped, but the reply was read whole when it was
    generated: its recorded ``answerStatus`` settles it."""
    generations = {("cell", "fear", 2, 0.2, 0): {
        "text": "<think>xx", "truncated": True, "answerStatus": "answered"}}
    facts = sweep_evidence.retained_reading_facts(str(tmp_path))
    assert sweep_evidence.retained_answer_counts(
        generations, kind="cell", concept="fear", layer=2, alpha=0.2,
        prompt_count=1, facts=facts) == {"answered": 1, "generations": 1}


def test_damaged_retained_lines_never_stop_a_continuation(
        tmp_path, monkeypatch, earlier_engine):
    root = str(tmp_path)
    _study(root, "d")
    run_dir = _earlier_sweep(earlier_engine, root, "d", steered=[ANSWERED],
                             park_after=4)
    _damage(run_dir, journal_row=True)
    _continue(root, "d", run_dir, monkeypatch)
    assert "fear" in _json(run_dir, "recommendations.json")


def test_damaged_retained_lines_never_crash_a_promotion(tmp_path, earlier_engine):
    root = str(tmp_path)
    _study(root, "e", model_id=THINKING_MODEL)
    run_dir = _earlier_sweep(earlier_engine, root, "e", steered=[ANSWERED])
    _damage(run_dir)
    out = promote_mod.promote("e", "fear", root=root, log=lambda *_: None)
    assert out["variant"]["reasoningEffort"] == "xhigh"
