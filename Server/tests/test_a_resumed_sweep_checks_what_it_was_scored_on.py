"""A resumed sweep compares its files with the ones its rows were scored on
(eleventh review, B2).

A draft names its development prompts and its capability battery without
pinning them until freeze, so a file edited while a sweep is parked used to
give one ranking over two tests, with no mark. Now the sweep records both
digests when it starts, and a resume that finds another one completes, keeps
every row, is marked, and chooses no winner.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex

import pytest

import steerlab_server.experiment.generate as _owner_generate
import steerlab_server.experiment.vector_materialization as _owner_vector_materialization
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import lifecycle_gates
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import resume, sweep_baseline, sweep_inputs, tasks
from steerlab_server.experiment.manifest import Manifest

import recipe_sweep_workspace as w
from test_a_resumed_judged_sweep_keeps_its_baseline import (
    PRIZE, YES, _judge_study, _json, _lines, _scores)
from test_a_sweep_from_before_the_answer_rules import _judged, _prize_judge
from test_sweep_promote import _fake_bundle, _fake_model

KEY, NOTE = sweep_inputs.CHANGED_KEY, sweep_inputs.CHANGED_NOTE_KEY
UNKNOWN = sweep_inputs.NOT_RECORDED_KEY
#: The reviewer's two batteries: the baseline always answers 2, and every
#: steered reply 3.
ORIGINAL, REVISED = ("What is 1+2?", "3"), ("What is 1+1?", "2")
FILE = "prompts/batteries/b.jsonl"
MARKERS = "prompts/concepts/fear/markers.json"


def _digest(root, file=FILE):
    with open(os.path.join(root, file), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _study(root, name="s", *, battery=ORIGINAL, concepts=("fear",), judged=True):
    _judge_study(root, name, concepts=concepts)
    if not judged:
        d = es.load_raw(name, root)
        d["sweep"]["selection"] = {"constraints": {"coherenceFloor": 0.0}}
        es.save_raw(d, root)
    w.edit_battery(root, *battery)


def _attempt(root, monkeypatch, *, name="s", run_dir=None, park_after=None, logs=None):
    """One attempt on a scripted model: the first strength ties and the other
    two win. ``park_after`` requests a checkpoint during that call."""
    manifest = Manifest.load(name, root)
    bundles = {c.name: _fake_bundle(c.stimulus_set_hash) for c in manifest.concepts}
    flag, calls = resume.CheckpointFlag(), []

    def generate(model, prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == park_after:
            flag.request()
        cell = kwargs.get("injections")
        if prompt.startswith("What is"):
            return "3" if cell else "2"
        return PRIZE if cell and cell[0].alpha > 0.3 else YES

    _prize_judge(monkeypatch)
    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: bundles)
    monkeypatch.setattr(_owner_generate, "generate", generate)
    kwargs = dict(model_provider=_fake_model, run_directory=run_dir, checkpoint=flag,
                  log=logs.append if logs is not None else lambda *_: None)
    if park_after is None:
        return tasks.sweep(name, root, **kwargs)
    with pytest.raises(resume.CheckpointRequested) as parked:
        tasks.sweep(name, root, **kwargs)
    return parked.value.run_directory


def _battery_row(run_dir, concept="fear"):
    return [e["row"]["batteryAccuracy"] for e in _lines(run_dir, "sweep-progress.jsonl")
            if e["kind"] == "row" and e["row"]["concept"] == concept]


def _notes(run_dir):
    return _json(run_dir, "config.json")["notes"]


# --- the reviewer's table ---------------------------------------------------------


@pytest.mark.parametrize("battery,accuracies,winner", [
    (ORIGINAL, [0.0, 1.0, 1.0, 1.0], 0.4), (REVISED, [1.0, 0.0, 0.0, 0.0], None)])
@pytest.mark.parametrize("parks", [False, True], ids=["throughout", "resumed, no edit"])
def test_one_battery_gives_one_answer(tmp_path, monkeypatch, battery, accuracies,
                                      winner, parks):
    root = str(tmp_path)
    _study(root, battery=battery)
    run_dir = _attempt(root, monkeypatch, park_after=4) if parks else None
    run_dir = _attempt(root, monkeypatch, run_dir=run_dir)
    assert _battery_row(run_dir) == accuracies
    assert _scores(run_dir) == [0.5, 1.0, 1.0]
    block = _json(run_dir, "recommendations.json")["fear"]
    notes = _notes(run_dir)
    assert KEY not in notes and UNKNOWN not in notes
    assert notes["sweepInputs"] == {
        "devPromptsFile": "prompts/dev/dev.jsonl",
        "devPromptsHash": _digest(root, "prompts/dev/dev.jsonl"),
        "batteryFile": FILE, "batteryHash": _digest(root),
        "scoring": {"fear": {"markersFile": MARKERS, "markersHash": _digest(root, MARKERS)}}}
    if winner is None:
        assert isinstance(block, str) and "no winner was chosen" not in block
    else:
        assert block["winningCell"] == {"layer": 2, "alpha": winner}
        assert UNKNOWN not in block
    # Nothing more is journaled where nothing changed.
    kinds = [e["kind"] for e in _lines(run_dir, "sweep-progress.jsonl")]
    assert kinds.count("sweepInputs") == 0
    [reference] = [e for e in _lines(run_dir, "sweep-progress.jsonl")
                   if e["kind"] == sweep_baseline.REFERENCE_KIND] if parks else [None]
    assert reference is None or reference["batteryHash"] == _digest(root)


@pytest.mark.parametrize("first,second,accuracies", [
    (ORIGINAL, REVISED, [0.0, 1.0, 0.0, 0.0]),
    (REVISED, ORIGINAL, [1.0, 0.0, 1.0, 1.0])], ids=["to revised", "to original"])
def test_an_edit_during_the_pause_leaves_no_winner(
        tmp_path, monkeypatch, first, second, accuracies):
    root = str(tmp_path)
    _study(root, battery=first)
    run_dir = _attempt(root, monkeypatch, park_after=4)
    then = _digest(root)
    w.edit_battery(root, *second)
    now, logs = _digest(root), []
    _attempt(root, monkeypatch, run_dir=run_dir, logs=logs)
    # The job completed and every row is kept, each as it was scored.
    assert resume.is_complete(run_dir, "sweep")
    assert _battery_row(run_dir) == accuracies
    assert _scores(run_dir) == [0.5, 1.0, 1.0]
    said = (f"no winner was chosen: this sweep was resumed after a change to its "
            f"capability battery ({FILE}, sha256 {then[:12]}… before, {now[:12]}… "
            "after). 1 of this concept's cell(s) were scored before the change and 2 "
            "after it, so they are not one comparison. Every row is kept in sweep.csv")
    assert _json(run_dir, "recommendations.json") == {"fear": said}
    mark = {"changed": [{"input": "battery", "file": FILE, "then": then, "now": now}],
            "cellsBefore": [{"layer": 2, "alpha": 0.2}],
            "cellsAfter": [{"layer": 2, "alpha": 0.4}, {"layer": 2, "alpha": 0.6}]}
    assert _notes(run_dir)[KEY] == {"fear": {**mark, "note": said}}
    # The baseline was not generated again, and the draft gained nothing.
    assert sweep_baseline.REGENERATED_KEY not in _notes(run_dir)
    assert not es.load_raw("s", root).get("conditions")
    assert any("INPUTS CHANGED SINCE THE CHECKPOINT" in line for line in logs)


def test_an_explicit_pin_still_refuses(tmp_path, monkeypatch):
    root = str(tmp_path)
    _study(root)
    d = es.load_raw("s", root)
    d["sweep"]["batteryHash"] = _digest(root)
    es.save_raw(d, root)
    run_dir = _attempt(root, monkeypatch, park_after=4)
    w.edit_battery(root, *REVISED)
    with pytest.raises(Exception) as refused:
        _attempt(root, monkeypatch, run_dir=run_dir)
    assert refused.value.gate == lifecycle_gates.SWEEP_INPUT_DRIFT
    # Restored, the same checkpoint finishes with its winner.
    w.edit_battery(root, *ORIGINAL)
    _attempt(root, monkeypatch, run_dir=run_dir)
    assert _json(run_dir, "recommendations.json")["fear"]["winningCell"]["alpha"] == 0.4


# --- an older checkpoint ------------------------------------------------------------


@pytest.mark.parametrize("edited,pinned", [(False, False), (True, False), (False, True)])
def test_a_checkpoint_with_no_record_proceeds_and_says_so(
        tmp_path, monkeypatch, edited, pinned):
    root = str(tmp_path)
    _study(root)
    if pinned:
        d = es.load_raw("s", root)
        d["sweep"]["batteryHash"] = _digest(root)
        es.save_raw(d, root)
    run_dir = _attempt(root, monkeypatch, park_after=4)
    w.forget_inputs(run_dir)
    if edited:
        w.edit_battery(root, *REVISED)
    _attempt(root, monkeypatch, run_dir=run_dir)
    block = _json(run_dir, "recommendations.json")["fear"]
    assert block["winningCell"] == {"layer": 2, "alpha": 0.4}
    assert KEY not in _notes(run_dir)
    if pinned:
        # The pin was enforced when the first rows were scored: it is the record.
        assert UNKNOWN not in block and UNKNOWN not in _notes(run_dir)
        return
    said = ("This sweep was resumed from a checkpoint that does not record the "
            "capability battery its earlier rows, the baseline included, were scored "
            "on, so whether that changed during the pause could not be checked.")
    assert block[UNKNOWN] == _notes(run_dir)[UNKNOWN] == said
    [condition] = es.load_raw("s", root)["conditions"]
    assert condition["selection"][UNKNOWN] == said


def test_a_later_resume_of_an_older_checkpoint_checks_what_the_first_recorded(
        tmp_path, monkeypatch):
    root = str(tmp_path)
    _study(root)
    run_dir = _attempt(root, monkeypatch, park_after=4)
    w.forget_inputs(run_dir)
    _attempt(root, monkeypatch, run_dir=run_dir, park_after=1)
    w.edit_battery(root, *REVISED)
    _attempt(root, monkeypatch, run_dir=run_dir)
    said = _json(run_dir, "recommendations.json")["fear"]
    assert said.startswith("no winner was chosen") and "does not record the" in said
    assert _notes(run_dir)[KEY]["fear"]["cellsBefore"] == [
        {"layer": 2, "alpha": 0.2}, {"layer": 2, "alpha": 0.4}]


# --- more than one pause --------------------------------------------------------------


@pytest.mark.parametrize("scored", [0, 1])
def test_restoring_the_file_undoes_only_a_change_nothing_was_scored_on(
        tmp_path, monkeypatch, scored):
    """Original, revised (parked before or after a cell), original."""
    root = str(tmp_path)
    _study(root)
    run_dir = _attempt(root, monkeypatch, park_after=4)
    then = _digest(root)
    w.edit_battery(root, *REVISED)
    now = _digest(root)
    if scored:
        _attempt(root, monkeypatch, run_dir=run_dir, park_after=2)
    else:
        real = resume.CheckpointFlag
        monkeypatch.setattr(resume, "CheckpointFlag", lambda: _requested(real()))
        with pytest.raises(resume.CheckpointRequested):
            _attempt(root, monkeypatch, run_dir=run_dir)
        monkeypatch.setattr(resume, "CheckpointFlag", real)
    w.edit_battery(root, *ORIGINAL)
    _attempt(root, monkeypatch, run_dir=run_dir)
    block = _json(run_dir, "recommendations.json")["fear"]
    if not scored:
        assert block["winningCell"] == {"layer": 2, "alpha": 0.4}
        assert KEY not in _notes(run_dir)
        return
    assert block.startswith("no winner was chosen")
    assert _notes(run_dir)[KEY]["fear"]["changed"] == [
        {"input": "battery", "file": FILE, "then": then, "now": now}]


def _requested(flag):
    flag.request()
    return flag


def test_a_concept_selected_before_the_change_is_not_projected(tmp_path, monkeypatch):
    """The first concept was finished before the pause: a freeze would pin a
    battery that did not decide it."""
    root = str(tmp_path)
    _study(root, concepts=("fear", "calm"))
    run_dir = _attempt(root, monkeypatch, park_after=10)
    assert len(_scores(run_dir, "calm")) == 1
    w.edit_battery(root, *REVISED)
    _attempt(root, monkeypatch, run_dir=run_dir)
    found = _json(run_dir, "recommendations.json")
    assert "All 3 of this concept's cell(s) were scored before the change" in found["fear"]
    assert "1 of this concept's cell(s) were scored before the change and 2" in found["calm"]
    assert not es.load_raw("s", root).get("conditions")


# --- the other file, and the other objective -------------------------------------------


@pytest.mark.parametrize("judged", [False, True], ids=["density", "judged"])
@pytest.mark.parametrize("what", ["battery", "devPrompts"])
def test_either_file_and_either_objective(tmp_path, monkeypatch, judged, what):
    root = str(tmp_path)
    _study(root, judged=judged)
    d = es.load_raw("s", root)
    d["sweep"].pop("devPromptsHash", None)
    es.save_raw(d, root)
    run_dir = _attempt(root, monkeypatch, park_after=4)
    if what == "battery":
        w.edit_battery(root, *REVISED)
    else:
        with open(os.path.join(root, "prompts", "dev", "dev.jsonl"), "w",
                  encoding="utf-8") as handle:
            handle.write(json.dumps({"text": "Write about the sea."}) + "\n")
    _attempt(root, monkeypatch, run_dir=run_dir)
    said = _json(run_dir, "recommendations.json")["fear"]
    assert said.startswith("no winner was chosen: this sweep was resumed after a change "
                           "to its " + ("capability battery (" if what == "battery"
                                        else "development prompts ("))
    [change] = _notes(run_dir)[KEY]["fear"]["changed"]
    assert change["input"] == what
    assert not es.load_raw("s", root).get("conditions")


def test_no_packet_is_issued_for_a_sweep_that_can_have_no_winner(tmp_path, monkeypatch):
    root = str(tmp_path)
    _study(root)
    d = es.load_raw("s", root)
    d["judges"] = [{"name": "opus-judge", "kind": "claude"}]
    es.save_raw(d, root)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("STEERLAB_JUDGE_KEY_FILE", os.path.join(root, "no-key"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-value")
    run_dir = _attempt(root, monkeypatch, park_after=4)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    w.edit_battery(root, *REVISED)
    _attempt(root, monkeypatch, run_dir=run_dir)
    assert resume.is_complete(run_dir, "sweep")
    assert _json(run_dir, "recommendations.json")["fear"].endswith(
        "Every row is kept in sweep.csv. The cells scored after the resume were not "
        "judged, and no judging packet was issued")
    assert not os.path.exists(os.path.join(run_dir, "judging-packets.jsonl"))
    assert tasks.list_awaiting_judgment("s", root) == []


# --- promotion --------------------------------------------------------------------------


@pytest.mark.parametrize("pinned", [False, True], ids=["newest sweep", "named sweep"])
def test_only_a_person_promotes_from_it_and_the_agent_says_so(
        tmp_path, monkeypatch, pinned):
    root = str(tmp_path)
    run = w.build(root, "inputsChanged", monkeypatch)["sweepRun"]
    mark = dict(_notes(os.path.join(root, "runs", run))[KEY]["fear"])
    note, [change] = mark.pop("note"), mark["changed"]
    with pytest.raises(promote_mod.PromoteError) as refused:
        promote_mod.promote("s", "fear", root=root, log=w.quiet,
                            sweep_run=run if pinned else None)
    refusal = refused.value
    assert refusal.gate == lifecycle_gates.PROMOTION_EVIDENCE
    assert str(refused.value).startswith(
        f"sweep run '{run}' has no winner for 'fear' that the criterion could "
        f"promote: {note}")
    by_hand = (f"steerlab-server experiment promote s fear --sweep-run {run} "
               '--cell <layer>:<alpha> --reason "<why this cell>"')
    assert refusal.repair_action == (
        "sweep again, so every cell is scored on one version (to score every cell on "
        f"the original, first restore {FILE} (sha256 {change['then']})): "
        "steerlab-server experiment sweep s && steerlab-server experiment promote s "
        f"fear; or promote a cell of this sweep by hand, with your reason: {by_hand}")
    # By hand, as printed, with the two blanks filled in.
    from steerlab_server import cli
    words = shlex.split(by_hand.replace("<layer>:<alpha>", "2:0.4")
                        .replace("<why this cell>", "it reads best"))[1:]
    assert cli.main([*words, "--root", root]) in (0, None)
    [agent] = [os.path.join(folder, f) for folder, _, files in os.walk(
        os.path.join(root, "runs")) for f in files if '"promotionKey"' in open(
            os.path.join(folder, f), encoding="utf-8", errors="replace").read()]
    with open(agent, encoding="utf-8") as handle:
        promotion = json.load(handle)["promotion"]
    assert promotion["promotedBy"] == "manualOverride"
    assert promotion["sweepRun"] == run
    assert promotion["winningCell"] == {"layer": 2, "alpha": 0.4}
    assert promotion[KEY] == mark and promotion[NOTE] == note
    assert promotion["selectionOutcome"] == note


def test_the_first_repair_gives_a_winner(tmp_path, monkeypatch):
    """Restore the file, sweep again, promote: the agent carries no mark."""
    root = str(tmp_path)
    w.build(root, "inputsChanged", monkeypatch)
    w.edit_battery(root, "What is 1+1?", "2")
    again = w.sweep(root, "s")
    out = promote_mod.promote("s", "fear", root=root, log=w.quiet)
    promotion = out["variant"]["promotion"]
    assert promotion["promotedBy"] == "criterion" and promotion["sweepRun"] == again
    assert KEY not in promotion and UNKNOWN not in promotion


def test_an_unrecorded_battery_is_said_on_the_agent(tmp_path, monkeypatch):
    root = str(tmp_path)
    run = w.build(root, "inputsNotRecorded", monkeypatch)["sweepRun"]
    said = _json(os.path.join(root, "runs", run), "recommendations.json")["fear"][UNKNOWN]
    out = promote_mod.promote("s", "fear", root=root, log=w.quiet)
    assert out["variant"]["promotion"]["promotedBy"] == "criterion"
    assert out["variant"]["promotion"][UNKNOWN] == said and said in out["notes"]


def test_what_promotion_reads_is_the_shared_contract(tmp_path):
    """Swift twin: ``SweepInputsChangedTests``."""
    from test_fixture_staleness import FIXTURES
    with open(os.path.join(FIXTURES, "sweep-inputs-changed.json"),
              encoding="utf-8") as handle:
        contract = json.load(handle)
    assert len(contract["cases"]) >= 33
    for case in contract["cases"]:
        marks = case["marks"]
        with open(tmp_path / "config.json", "w", encoding="utf-8") as handle:
            json.dump({"notes": {} if marks is None else {KEY: marks}}, handle)
        found = sweep_inputs.run_mark(str(tmp_path), contract["concept"])
        assert (None if found is None else {
            "mark": found[0], "note": found[1],
            "refusal": sweep_inputs.promotion_refusal(
                contract["concept"], contract["sweepRun"], found[1]),
            "restore": sweep_inputs.restore_step(found[0])}) == case["expect"], case["label"]
