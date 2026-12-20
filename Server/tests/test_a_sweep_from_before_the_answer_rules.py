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
        battery = spec.get("battery") or {}
        return battery.get("steered" if kwargs.get("injections") else "plain", "2")
    if not kwargs.get("injections"):
        return spec["plain"]
    return steered.pop(0) if len(steered) > 1 else steered[0]
G.generate = generate
if spec.get("prizeJudge"):
    from steerlab_server.experiment import judge_resources as JR
    def judge(model, rubric, a, b, structured, task_prompt=None):
        if ("PRIZE" in a) != ("PRIZE" in b):
            return {"winner": "A" if "PRIZE" in a else "B"}
        return {"winner": "tie"}
    JR.judge_callable = lambda ref, provider, **kw: (judge, "fake-judge",
                                                     {"actual": ref.model})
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


def _engine_at(tmp_path_factory, commit):
    """An earlier engine's ``steerlab_server`` package at ``commit``,
    extracted, and the driver that runs a sweep with it."""
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    found = subprocess.run(["git", "-C", REPO, "cat-file", "-e",
                            f"{commit}^{{commit}}"], capture_output=True)
    if found.returncode != 0:
        pytest.skip(f"this checkout does not hold {commit} (a shallow clone)")
    where = tmp_path_factory.mktemp(f"engine-{commit}")
    archive = subprocess.run(["git", "-C", REPO, "archive", commit,
                              "Server/steerlab_server"], capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(where)], input=archive.stdout, check=True)
    driver = where / "driver.py"
    driver.write_text(DRIVER, encoding="utf-8")
    return str(where / "Server"), str(driver)


@pytest.fixture(scope="module")
def earlier_engine(tmp_path_factory):
    """The earlier engine's ``steerlab_server`` package, extracted once."""
    return _engine_at(tmp_path_factory, EARLIER_ENGINE)


#: The engine of the last release before the answer rules (0.9.26).
RELEASED_ENGINE = "7934bf50"


@pytest.fixture(scope="module", params=[RELEASED_ENGINE, EARLIER_ENGINE])
def scoring_engine(request, tmp_path_factory):
    """An engine that scored whole replies: the released one, and the
    earlier one."""
    return _engine_at(tmp_path_factory, request.param)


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


def _earlier_sweep(earlier_engine, root, name, *, steered, park_after=None,
                   plain=PLAIN, battery_prompt=BATTERY, battery=None,
                   prize_judge=False):
    """Run the sweep with the earlier engine; its run directory and whether
    it parked."""
    package, driver = earlier_engine
    spec_path = os.path.join(root, f"{name}-earlier.json")
    with open(spec_path, "w", encoding="utf-8") as handle:
        json.dump({"batteryPrompt": battery_prompt, "plain": plain,
                   "steered": steered, "parkAfter": park_after,
                   "battery": battery, "prizeJudge": prize_judge}, handle)
    done = subprocess.run([sys.executable, "-I", driver, package, root, name,
                           spec_path], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["parked"] is (park_after is not None)
    return out["runDirectory"]


def _continue(root, name, run_dir, monkeypatch, *, steered=ANSWERED, logs=None,
              calls=None, plain=PLAIN, battery_prompt=BATTERY, battery=None,
              prize_judge=False):
    """Continue the parked sweep with this engine; ``calls`` collects each
    steered development call's prompt."""
    manifest = Manifest.load(name, root)
    bundles = {c.name: _fake_bundle(c.stimulus_set_hash) for c in manifest.concepts}

    def generate(model, prompt, **kwargs):
        if calls is not None and prompt != battery_prompt and kwargs.get("injections"):
            calls.append(prompt)
        if prompt == battery_prompt:
            return (battery or {}).get(
                "steered" if kwargs.get("injections") else "plain", "2")
        return steered if kwargs.get("injections") else plain

    if prize_judge:
        _prize_judge(monkeypatch)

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
    assert [line for line in logs if "SCORED BEFORE THE ANSWER RULES" in line]
    # The baseline and the first cell were scored before the answer rules.
    assert block[sel.SCORED_BEFORE_RULES_KEY] == {"rows": 2}
    assert block[sel.SCORED_BEFORE_RULES_NOTE_KEY].startswith(
        "This grid holds 2 row(s) scored before the answer rules")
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


def _by_hand(name, root, run_dir=None, *, reason="read the grid by hand"):
    """Promote the recommended cell by hand, as a person accepts a cell from
    a grid scored before the answer rules (the criterion does not)."""
    with pytest.raises(promote_mod.PromoteError, match="not promoted by the criterion"):
        promote_mod.promote(name, "fear", root=root, log=lambda *_: None)
    runs = os.path.join(root, "runs")
    run_dir = run_dir or os.path.join(
        runs, sorted(n for n in os.listdir(runs) if "sweep" in n)[-1])
    winning = _json(run_dir, "recommendations.json")["fear"]["winningCell"]
    out = promote_mod.promote(name, "fear", root=root, log=lambda *_: None,
                              cell=(winning["layer"], winning["alpha"]),
                              override_reason=reason)
    promotion = out["variant"]["promotion"]
    assert promotion["promotedBy"] == "manualOverride"
    assert promotion[sel.SCORED_BEFORE_RULES_KEY] is True
    assert promotion[sel.SCORED_BEFORE_RULES_NOTE_KEY] == \
        sel.SCORED_BEFORE_RULES_CERTIFICATE_NOTE
    return out


def _dev_rows(run_dir):
    with open(os.path.join(run_dir, "dev-generations.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# --- a sweep the earlier engine completed --------------------------------------


def test_a_completed_earlier_sweep_promotes_at_the_level_its_cells_ran_at(
        tmp_path, earlier_engine):
    root = str(tmp_path)
    _study(root, "c", model_id=THINKING_MODEL)
    _earlier_sweep(earlier_engine, root, "c", steered=[ANSWERED])
    out = _by_hand("c", root)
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
    # The earlier engine recorded no reading of the template: the rendered
    # level is inferred from the model's name, and the certificate says so.
    assert entry["renderingReadFrom"] == "modelName"
    note = promotion["generationDriftNote"]
    assert ("How the model's template rendered that switch is inferred from the "
            "model's name alone: the run records no reading of its template.") in note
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
    out = _by_hand("o", root)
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
    promotion = _by_hand("k", root)["variant"]["promotion"]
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
    with pytest.raises(promote_mod.PromoteError,
                       match="not promoted by the criterion"):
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
    out = _by_hand("e", root)
    assert out["variant"]["reasoningEffort"] == "xhigh"


# --- scores earned under the earlier rule (seventh review, R1) ------------------


#: A reply whose reasoning names the prize and whose answer does not: a judge
#: of whole replies prefers it; a judge of answers sees a tie.
PRIZE = "<think>PRIZE</think>the town woke 2"
#: A yes/no battery item keyed YES, and replies that reason YES: the
#: baseline answers YES, every steered reply answers NO. A grader of whole
#: replies credits the first YES; a grader of answers reads the final NO.
YES_NO = "Is the town awake? Answer YES or NO."
YES_NO_REPLIES = {"plain": "<think>YES</think> YES", "steered": "<think>YES</think> NO"}


def _prize_judge(monkeypatch):
    import steerlab_server.experiment.judge_resources as judge_resources

    def judge(model, rubric, a, b, structured, task_prompt=None):
        if ("PRIZE" in a) != ("PRIZE" in b):
            return {"winner": "A" if "PRIZE" in a else "B"}
        return {"winner": "tie"}

    monkeypatch.setattr(
        judge_resources, "judge_callable",
        lambda ref, provider, **kwargs: (judge, "fake-judge", {"actual": ref.model}))


def _judged(root, name):
    from test_sweep_promote import _write
    _study(root, name)
    d = es.load_raw(name, root)
    d["sweep"]["selection"] = {"objective": {"metric": "judgeScore"},
                               "constraints": {"coherenceFloor": 0.0}}
    d["judgeRubricFile"] = "prompts/rubrics/r.md"
    d["judgeRubricHash"] = _write(os.path.join(root, "prompts", "rubrics", "r.md"),
                                  "Which response is better?\n")
    d["judges"] = [{"name": "j1", "kind": "local", "model": "org/judge"}]
    es.save_raw(d, root)


def _yes_no(root, name):
    _study(root, name)
    with open(os.path.join(root, "prompts", "batteries", "b.jsonl"), "w",
              encoding="utf-8") as handle:
        handle.write(json.dumps({"prompt": YES_NO, "answer": "YES"}) + "\n")


def _held_back_and_accepted_by_hand(root, name, run_dir):
    block = _json(run_dir, "recommendations.json")["fear"]
    assert isinstance(block, dict), block
    _by_hand(name, root, run_dir, reason="scored before the answer rules; read by hand")
    return block


def test_a_judged_grid_continued_from_an_engine_that_judged_whole_replies(
        tmp_path, monkeypatch, scoring_engine):
    """The reviewer's paired-judge case: the earlier engine's first cell won
    its pairs on its reasoning alone; the cells judged here tie. The grid is
    marked, and only a person promotes from it."""
    root = str(tmp_path)
    _judged(root, "pj")
    run_dir = _earlier_sweep(scoring_engine, root, "pj", steered=[PRIZE],
                             park_after=4, prize_judge=True)
    _continue(root, "pj", run_dir, monkeypatch, steered=PRIZE, prize_judge=True)
    block = _held_back_and_accepted_by_hand(root, "pj", run_dir)
    # The earlier engine's row wins on its whole-reply score (1.0 against
    # ties): the comparison the criterion must not certify.
    assert block["winningCell"] == {"layer": 2, "alpha": 0.2}
    assert block["metrics"]["judgeScore"] == 1.0
    assert block[sel.SCORED_BEFORE_RULES_KEY]["rows"] >= 1
    assert "judge scores and battery accuracies" in block[sel.SCORED_BEFORE_RULES_NOTE_KEY]


def test_a_battery_grid_continued_from_an_engine_that_graded_whole_replies(
        tmp_path, monkeypatch, scoring_engine):
    """The reviewer's battery case: the earlier engine credited the first YES
    of every steered reply; the cells graded here read the final NO."""
    root = str(tmp_path)
    _yes_no(root, "yn")
    run_dir = _earlier_sweep(scoring_engine, root, "yn", steered=[ANSWERED],
                             park_after=4, battery_prompt=YES_NO,
                             battery=YES_NO_REPLIES)
    _continue(root, "yn", run_dir, monkeypatch, battery_prompt=YES_NO,
              battery=YES_NO_REPLIES)
    block = _held_back_and_accepted_by_hand(root, "yn", run_dir)
    # Only the earlier engine's row passed the capability floor.
    assert block["winningCell"] == {"layer": 2, "alpha": 0.2}
    assert block["metrics"]["batteryAccuracy"] == 1.0
    assert block[sel.SCORED_BEFORE_RULES_KEY]["rows"] >= 1


@pytest.mark.parametrize("case", ["judge", "battery"])
def test_a_completed_grid_of_an_engine_that_scored_whole_replies(
        tmp_path, scoring_engine, case):
    """A grid the earlier engine completed is never promoted by the
    criterion, whatever its retained texts say of its answers; a person may
    promote it by hand."""
    root = str(tmp_path)
    if case == "judge":
        _judged(root, "cg")
        run_dir = _earlier_sweep(scoring_engine, root, "cg", steered=[PRIZE],
                                 prize_judge=True)
    else:
        _yes_no(root, "cg")
        run_dir = _earlier_sweep(scoring_engine, root, "cg", steered=[ANSWERED],
                                 battery_prompt=YES_NO, battery=YES_NO_REPLIES)
    block = _held_back_and_accepted_by_hand(root, "cg", run_dir)
    assert sel.SCORED_BEFORE_RULES_KEY not in block   # written before the marker


# --- a deferred (client-judged) sweep: its run says "awaiting judgment" ---------


def _awaiting_sweep_run(root, run, *, cell_text):
    """A deferred reasoning sweep's run from before the answer rules: its
    own entry is the awaiting string, and its kept texts are the baseline's
    answer and the winning cell's ``cell_text``."""
    run_dir = os.path.join(root, "runs", run)
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "recommendations.json"), "w", encoding="utf-8") as h:
        json.dump({"fear": "awaiting judgment — blinded packets emitted; judge them "
                           "on the Mac, then complete-judgment computes the "
                           "selection"}, h)
    with open(os.path.join(run_dir, "experiment.json"), "w", encoding="utf-8") as h:
        json.dump({"modelID": "example-org/example-model", "reasoningEffort": "low"}, h)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as h:
        json.dump({"substrate": "python-hf-transformers",
                   "notes": {"modelCapabilities": {"thinkOpenInPrompt": True}}}, h)
    with open(os.path.join(run_dir, "dev-generations.jsonl"), "w", encoding="utf-8") as h:
        h.write(json.dumps({"kind": "baseline", "concept": None, "layer": -1,
                            "alpha": 0.0, "promptIndex": 0,
                            "text": "<think>calm</think>the town woke"}) + "\n")
        h.write(json.dumps({"kind": "cell", "concept": "fear", "layer": 2,
                            "alpha": 0.4, "promptIndex": 0, "text": cell_text}) + "\n")


@pytest.mark.parametrize("held_in", ["selection", "judgment run"])
def test_a_deferred_sweep_judged_before_the_rules_is_held_back(tmp_path, held_in):
    """The reviewer's probe: the sweep run's own entry is the awaiting
    string, so the rule reads the selection promote holds (or the judgment
    run it names), with the snapshot and engine still the sweep run's. Its
    winning cell never left its reasoning: the refusal says so; by hand, the
    certificate is marked."""
    root = str(tmp_path)
    run = "20261001T000000000-exp-d-sweep"
    _awaiting_sweep_run(root, run, cell_text="<think>PRIZE PRIZE PRIZE")
    block = {"sweepRun": run, "judgedOn": "client",
             "winningCell": {"layer": 2, "alpha": 0.4},
             "metrics": {"judgeScore": 1.0}}
    selection = block
    if held_in == "judgment run":
        judgment = "20261001T000000001-exp-d-sweep-judgment"
        os.makedirs(os.path.join(root, "runs", judgment))
        with open(os.path.join(root, "runs", judgment, "recommendations.json"), "w",
                  encoding="utf-8") as h:
            json.dump({"fear": {**block, "judgmentRun": judgment}}, h)
        # The manifest's projection, without the keys the block carries.
        selection = {"sweepRun": run, "judgmentRun": judgment,
                     "winningCell": {"layer": 2, "alpha": 0.4},
                     "devAnswers": {"answered": 1, "generations": 1}}
    kwargs = dict(layer=2, alpha=0.4, name="d", concept="fear", root=root,
                  request={}, agent_name=None)
    with pytest.raises(promote_mod.PromoteError, match="wrote no answer") as refused:
        promote_mod._require_established_answers(selection, manual_override=False,
                                                 **kwargs)
    assert refused.value.gate == "promotionEvidence"
    stamp = promote_mod._require_established_answers(selection, manual_override=True,
                                                     **kwargs)
    assert stamp[sel.SCORED_BEFORE_RULES_KEY] is True


def test_a_deferred_sweep_judged_under_the_rules_is_not_held_back(
        tmp_path, monkeypatch):
    """A deferred reasoning sweep judged wholly by this engine: its judgment
    block carries the counts a current block carries (``devAnswers``), so
    nothing is held back and nothing is stamped."""
    from steerlab_server.experiment import paired_judge
    from test_a_sweep_generates_as_its_study_runs import _graded_sweep
    root = str(tmp_path)
    _study(root, "dj")
    d = es.load_raw("dj", root)
    from test_sweep_promote import _write
    d["sweep"]["selection"] = {"objective": {"metric": "judgeScore"},
                               "constraints": {"coherenceFloor": 0.0}}
    d["judgeRubricFile"] = "prompts/rubrics/r.md"
    d["judgeRubricHash"] = _write(os.path.join(root, "prompts", "rubrics", "r.md"),
                                  "Which response is better?\n")
    d["judges"] = [{"name": "opus-judge", "kind": "claude"}]
    es.save_raw(d, root)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("STEERLAB_JUDGE_KEY_FILE", os.path.join(root, "no-such-key"))
    run_dir, _ = _graded_sweep(root, "dj", monkeypatch)
    assert isinstance(_json(run_dir, "recommendations.json")["fear"], str)
    packets = _json(run_dir, "judging-map.json")["packets"]
    judgments = [{"packetID": pid, "judge": "opus-judge",
                  "winner": "B" if meta["baselineIsA"] else "A",
                  "model": paired_judge.DEFAULT_JUDGE_MODEL}
                 for pid, meta in packets.items()]
    judgment_dir = tasks.complete_sweep_judgment(
        "dj", os.path.basename(run_dir), judgments, root, log=lambda *_: None)
    block = _json(judgment_dir, "recommendations.json")["fear"]
    assert "devAnswers" in block and block["sweepRun"] == os.path.basename(run_dir)
    selection = next(c["selection"] for c in es.load_raw("dj", root)["conditions"]
                     if c["name"] == "fear-recommended")
    cell = block["winningCell"]
    for manual in (False, True):
        assert promote_mod._require_established_answers(
            selection, layer=cell["layer"], alpha=cell["alpha"],
            manual_override=manual, name="dj", concept="fear", root=root,
            request={}, agent_name=None) == {}
