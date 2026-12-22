"""A resumed sweep compares the files its cells are scored by with the ones
its earlier rows were scored by (twelfth review, R2).

A concept's marker file, and the choice prompts of a sweep that selects by
them, decide the winner, and a draft pins neither. Edited while a sweep was
parked, one gave a selection that a sweep under either version would not. The
sweep now records both by concept, and a concept whose own file changed has no
winner.

The real loader and extraction over a small local model, offline
(``moving_branch_workspace``); scripted replies.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import moving_branch_workspace as moving
import recipe_sweep_workspace as w
from moving_branch_workspace import A, B
from steerlab_server.experiment import choice_scoring
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import resume, selection_inputs, sweep_inputs
from steerlab_server.experiment.manifest import Manifest
from steerlab_server.experiment.manifest_errors import ExperimentStoreError
from test_a_held_sweep_recommendation_is_not_used_automatically import (
    _pin_task_prompts, _validated)
from test_a_resumed_judged_sweep_keeps_its_baseline import _json, _lines
from test_a_resumed_sweep_keeps_its_vectors import Attempts, _study

KEY, UNKNOWN = sweep_inputs.CHANGED_KEY, sweep_inputs.NOT_RECORDED_KEY
MARKERS = "prompts/concepts/fear/markers.json"
#: The word every steered reply holds, and one only the baseline does.
ORIGINAL, REVISED = "dread", "bright"


@pytest.fixture
def branch(tmp_path, monkeypatch):
    return moving.Branch(tmp_path / "workspace", tmp_path / "hub", monkeypatch, revision=A)


def _markers(root, word, concept="fear"):
    path = os.path.join(root, "prompts", "concepts", concept, "markers.json")
    if word is None:
        os.remove(path)
        return
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"words": [word]}, handle)


def _digest(root, file=MARKERS):
    with open(os.path.join(root, file), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _found(root, run):
    """The run's densities, baseline first, its recommendations, and its notes."""
    folder = os.path.join(root, "runs", os.path.basename(run))
    assert resume.is_complete(folder, "sweep")
    with open(os.path.join(folder, "sweep.csv"), encoding="utf-8") as handle:
        densities = [float(r["markerDensity"]) for r in csv.DictReader(handle)
                     if r["concept"] == "fear"]
    return (densities, _json(folder, "recommendations.json"),
            _json(folder, "config.json")["notes"])


def _lines_of(root, run):
    return [e for e in _lines(os.path.join(root, "runs", run), "sweep-progress.jsonl")
            if e["kind"] == "sweepInputs"]


# --- the reviewer's table ----------------------------------------------------------------


@pytest.mark.parametrize("parks", [False, True], ids=["uninterrupted", "resumed, no edit"])
@pytest.mark.parametrize("word,densities,winner", [
    (ORIGINAL, [0, 0.125, 0.125, 0.125], 0.2), (REVISED, [0.125, 0, 0, 0], None)])
def test_one_rule_throughout_gives_its_own_answer(
        branch, monkeypatch, word, densities, winner, parks):
    root = branch.root
    _markers(root, word)
    if parks:
        run = branch.parked_sweep(monkeypatch, lambda _: None)
    else:
        d = es.load_raw("s", root)
        d["sweep"]["alphas"] = [0.2, 0.4, 0.6]
        es.save_raw(d, root)
        run = branch.sweep()
    scored, said, notes = _found(root, run)
    assert scored == densities
    if winner is None:
        assert isinstance(said["fear"], str) and "was resumed" not in said["fear"]
    else:
        assert said["fear"]["winningCell"] == {"layer": 2, "alpha": winner}
    assert KEY not in notes and UNKNOWN not in notes
    assert notes["sweepInputs"]["scoring"] == {
        "fear": {"markersFile": MARKERS, "markersHash": _digest(root)}}
    assert _lines_of(root, run) == []


@pytest.mark.parametrize("first,second,densities", [
    (ORIGINAL, REVISED, [0, 0.125, 0, 0]), (REVISED, ORIGINAL, [0.125, 0, 0.125, 0.125])],
    ids=["to revised", "to original"])
def test_a_rule_changed_while_parked_leaves_no_winner(
        branch, monkeypatch, first, second, densities):
    root = branch.root
    _markers(root, first)
    then = _digest(root)
    run = branch.parked_sweep(monkeypatch, lambda _: _markers(root, second))
    now = _digest(root)
    scored, said, notes = _found(root, run)
    assert scored == densities  # every row is kept as it was scored
    note = (f"no winner was chosen: this sweep was resumed after a change to its marker "
            f"file ({MARKERS}, sha256 {then[:12]}… before, {now[:12]}… after). 1 of this "
            "concept's cell(s) were scored before the change and 2 after it, so they are "
            "not one comparison. Every row is kept in sweep.csv")
    assert said == {"fear": note}
    assert notes[KEY] == {"fear": {
        "changed": [{"input": "markers", "file": MARKERS, "then": then, "now": now}],
        "cellsBefore": [{"layer": 2, "alpha": 0.2}],
        "cellsAfter": [{"layer": 2, "alpha": 0.4}, {"layer": 2, "alpha": 0.6}],
        "note": note}}
    [line] = _lines_of(root, run)
    assert line["scoring"]["fear"]["markersHash"] == now
    assert notes["sweepInputs"]["scoring"]["fear"]["markersHash"] == then
    assert not es.load_raw("s", root).get("conditions")
    # Restored once the sweep is over, the mark stays.
    _markers(root, first)
    with pytest.raises(promote_mod.PromoteError) as refused:
        promote_mod.promote("s", "fear", root=root, log=w.quiet)
    assert note in str(refused.value)
    assert f"first restore {MARKERS} (sha256 {then})): " in refused.value.repair_action


@pytest.mark.parametrize("first,second,words,step", [
    (None, None, None, None),
    (None, ORIGINAL, "no file before, sha256 {now}… after",
     f"first move away {MARKERS}, which did not exist when the sweep began"),
    (ORIGINAL, None, "sha256 {then}… before, no file after",
     f"first restore {MARKERS} (sha256 {{then_whole}})")],
    ids=["never", "appears", "removed"])
def test_a_concept_with_no_marker_file(branch, monkeypatch, first, second, words, step):
    root = branch.root
    if first is None:
        _markers(root, None)
    then = _digest(root) if first else ""

    def between(run_dir):
        recorded = _json(run_dir, "config.json")["notes"]["sweepInputs"]["scoring"]
        assert recorded == {"fear": {"markersFile": MARKERS, "markersHash": then or None}}
        if second != first:
            _markers(root, second)

    run = branch.parked_sweep(monkeypatch, between)
    now = _digest(root) if second else ""
    _, said, notes = _found(root, run)
    if words is None:
        assert KEY not in notes and UNKNOWN not in notes and _lines_of(root, run) == []
        return
    assert f"marker file ({MARKERS}, " + words.format(
        then=then[:12], now=now[:12]) + ")" in said["fear"]
    [change] = notes[KEY]["fear"]["changed"]
    assert (change["then"], change["now"]) == (then or "absent", now or "absent")
    mark, _ = sweep_inputs.run_mark(os.path.join(root, "runs", run), "fear")
    assert sweep_inputs.restore_step(mark).endswith(step.format(then_whole=then))


# --- what is recorded, and what a later reader compares it with -------------------------------


CHOICES = "prompts/choices/fear.jsonl"


def _choices(root, prompt="I feel", file=CHOICES):
    path = os.path.join(root, file)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"prompt": prompt, "options": ["dread", "calm"],
                                 "target": "dread"}) + "\n")


def _select_by_choices(root, **objective):
    d = es.load_raw("s", root)
    d["promptMode"] = "rawCompletion"  # the small tokenizer has no chat template
    d["sweep"]["selection"] = {"objective": {"metric": "logprobShift", **objective}}
    es.save_raw(d, root)


@pytest.mark.parametrize("objective", [
    {}, {"choicePromptsFile": CHOICES}, {"choicePromptsFiles": {"fear": CHOICES}}],
    ids=["markers", "one file", "by concept"])
def test_the_record_is_what_a_later_reader_finds(branch, objective):
    root = branch.root
    if objective:
        _choices(root)
        _select_by_choices(root, **objective)
    run = branch.sweep()
    recorded = _found(root, run)[2]["sweepInputs"]["scoring"]["fear"]
    assert recorded == {
        "markersFile": MARKERS, "markersHash": _digest(root),
        **({"choicePromptsFile": CHOICES, "choicePromptsHash": _digest(root, CHOICES)}
           if objective else {})}
    study = Manifest.load("s", root)
    assert sweep_inputs.live_scoring(study, "fear", root) == recorded
    assert sweep_inputs.live_scoring(study.raw, "fear", root) == recorded
    if objective:
        _choices(root, "I dread")
        now = sweep_inputs.live_scoring(study, "fear", root)
        assert now == {**recorded, "choicePromptsHash": _digest(root, CHOICES)} != recorded
        os.remove(os.path.join(root, CHOICES))
        assert sweep_inputs.live_scoring(study, "fear", root)["choicePromptsHash"] is None
    _markers(root, None)
    now = sweep_inputs.live_scoring(study, "fear", root)
    assert (now["markersFile"], now["markersHash"]) == (MARKERS, None)


# --- choice prompts -----------------------------------------------------------------------------


@pytest.mark.parametrize("edit", [None, "choices", "markers"])
def test_choice_prompts_decide_a_sweep_that_selects_by_them(branch, monkeypatch, edit):
    """There the marker file decides nothing, so it changes no selection."""
    root = branch.root
    _choices(root)
    _select_by_choices(root, choicePromptsFile=CHOICES)
    then = _digest(root, CHOICES)

    def between(_):
        if edit == "choices":
            _choices(root, "I dread")
        if edit == "markers":
            _markers(root, REVISED)

    run = branch.parked_sweep(monkeypatch, between)
    _, said, notes = _found(root, run)
    assert UNKNOWN not in notes
    assert len(_lines_of(root, run)) == (0 if edit is None else 1)
    if edit != "choices":
        assert KEY not in notes and "was resumed after" not in json.dumps(said)
        return
    assert notes[KEY]["fear"]["changed"] == [{
        "input": "choicePrompts", "file": CHOICES, "then": then,
        "now": _digest(root, CHOICES)}]
    assert said["fear"].startswith("no winner was chosen: this sweep was resumed after a "
                                   f"change to its choice prompts ({CHOICES}, sha256 ")


# --- one concept's file, and more than one pause ---------------------------------------------------


def test_a_concepts_own_file_marks_that_concept(tmp_path, monkeypatch):
    root = str(tmp_path)
    _study(root, ("fear", "calm"))
    attempts = Attempts(root, monkeypatch)
    run_dir = attempts.run(park_after=10)  # fear is selected; calm has one cell
    _markers(root, REVISED, "calm")
    attempts.run(run_dir)
    _, said, notes = _found(root, run_dir)
    assert said["fear"]["winningCell"] == {"layer": 2, "alpha": 0.2}
    assert list(notes[KEY]) == ["calm"] and said["calm"].startswith("no winner was chosen")
    assert [c["name"] for c in es.load_raw("s", root)["conditions"]] == ["fear-recommended"]


@pytest.mark.parametrize("scored", [0, 1])
def test_restoring_the_file_undoes_only_a_change_nothing_was_scored_on(
        tmp_path, monkeypatch, scored):
    root = str(tmp_path)
    _study(root)
    attempts = Attempts(root, monkeypatch)
    run_dir = attempts.run(park_after=4)
    _markers(root, REVISED)
    attempts.run(run_dir, park_after=2 * scored)
    _markers(root, ORIGINAL)
    attempts.run(run_dir)
    _, said, notes = _found(root, run_dir)
    assert (KEY in notes) is bool(scored)
    if not scored:
        assert said["fear"]["winningCell"] == {"layer": 2, "alpha": 0.2}


# --- a finished sweep's winner, and the file that chose it ------------------------------------------


class ByChoices(Attempts):
    """Attempts at a sweep that selects by choice prompts, with a scripted
    logprob: a steered cell scores higher than the baseline."""

    def run(self, *args, **kwargs):
        self.patch.setattr(
            choice_scoring, "choice_target_logprobs",
            lambda model, manifest, rows, injections, **_: {
                row.id: -1.0 if injections else -2.0 for row in rows})
        return super().run(*args, **kwargs)


def _edit(root, concept, kind, which):
    """Write ``concept``'s scoring file: every reply of a steered cell holds
    either marker word. Returns the file's path."""
    if kind == "markers":
        _markers(root, ["dread", "fell"][which], concept)
        return f"prompts/concepts/{concept}/markers.json"
    file = f"prompts/choices/{concept}.jsonl"
    _choices(root, ["I feel", "I dread"][which], file)
    return file


def _two_concepts(root, monkeypatch, kind):
    """``fear`` and ``calm``, each scored by its own file of ``kind``."""
    _study(root, ("fear", "calm"))
    files = {c: _edit(root, c, kind, 0) for c in ("fear", "calm")}
    if kind == "choices":
        _select_by_choices(root, choicePromptsFiles=files)
    _pin_task_prompts(root, "s")
    return (ByChoices if kind == "choices" else Attempts)(root, monkeypatch), files


def _refusals(root, concept):
    """Promotion by the criterion, then freeze, each refused; their errors."""
    with pytest.raises(promote_mod.PromoteError) as promoting:
        promote_mod.promote("s", concept, root=root, log=w.quiet)
    assert promoting.value.gate == "promotionEvidence"
    with pytest.raises(ExperimentStoreError) as freezing:
        es.freeze("s", root=root)
    assert freezing.value.gates == ("selectionEvidence",)
    return promoting.value, freezing.value


def _promotes_and_freezes(root, concept):
    promotion = promote_mod.promote("s", concept, root=root, log=w.quiet)["variant"][
        "promotion"]
    assert promotion["promotedBy"] == "criterion" and promotion["metrics"]
    assert selection_inputs.CERTIFICATE_KEY not in promotion
    frozen = es.freeze("s", root=root)
    assert frozen["status"] == "frozen" and "freezeForced" not in frozen


@pytest.mark.parametrize("kind", ["markers", "choices"])
@pytest.mark.parametrize("put_back", [False, True], ids=["as scored", "old file put back"])
def test_a_concept_first_scored_after_the_pause_is_held_to_the_file_that_scored_it(
        tmp_path, monkeypatch, kind, put_back):
    """``fear`` was finished before the pause and ``calm`` had no row, so
    ``calm`` was scored throughout by the file the resume found."""
    root = str(tmp_path)
    attempts, files = _two_concepts(root, monkeypatch, kind)
    run_dir = attempts.run(park_after=8)
    before = _lines(run_dir, "sweep-progress.jsonl")
    assert {e["row"]["concept"] for e in before if e["kind"] == "row"} == {"fear"}
    then = _digest(root, files["calm"])
    _edit(root, "calm", kind, 1)
    scored_on = _digest(root, files["calm"])
    attempts.run(run_dir)
    _, said, notes = _found(root, run_dir)
    assert KEY not in notes
    assert said["calm"]["winningCell"] == {"layer": 2, "alpha": 0.2}
    _validated(root, "s", concepts=("fear", "calm"))
    d = es.load_raw("s", root)
    if not put_back:
        assert selection_inputs.draft_findings(d, root) == []
        _promotes_and_freezes(root, "calm")
        return
    _edit(root, "calm", kind, 0)
    [finding] = selection_inputs.draft_findings(d, root)
    assert finding.concept == "calm"
    changed = (f"scoring file {files['calm']} (now sha256 {then[:12]}…, in the sweep "
               f"sha256 {scored_on[:12]}…)")
    for refused in _refusals(root, "calm"):
        assert changed in str(refused)
        assert f"restore the original {files['calm']} (sha256 {scored_on})" \
            in refused.repair_action
    # The step as printed: the file that scored it.
    _edit(root, "calm", kind, 1)
    _promotes_and_freezes(root, "calm")


@pytest.mark.parametrize("kind", ["markers", "choices"])
def test_a_concept_selected_before_its_own_file_changed_keeps_its_winner(
        tmp_path, monkeypatch, kind):
    """Every cell of ``fear`` was scored, and its winner chosen, by one file.
    Edited while ``calm`` was pending, that file changed no score, so the sweep
    says nothing; promotion and freeze refuse, as they do where it is edited
    after the sweep's end."""
    root = str(tmp_path)
    attempts, files = _two_concepts(root, monkeypatch, kind)
    run_dir = attempts.run(park_after=10)  # fear is selected; calm has one cell
    before = _lines(run_dir, "sweep-progress.jsonl")
    assert [e["concept"] for e in before if e["kind"] == "recommendation"] == ["fear"]
    then = _digest(root, files["fear"])
    _edit(root, "fear", kind, 1)
    now = _digest(root, files["fear"])
    attempts.run(run_dir)
    _, said, notes = _found(root, run_dir)
    assert KEY not in notes and UNKNOWN not in notes
    for concept in ("fear", "calm"):
        assert said[concept]["winningCell"] == {"layer": 2, "alpha": 0.2}
    [line] = _lines_of(root, run_dir)  # what a cell scored from here on would use
    key = {"markers": "markersHash", "choices": "choicePromptsHash"}[kind]
    assert line["scoring"]["fear"][key] == now
    _validated(root, "s", concepts=("fear", "calm"))

    promoting, freezing = _refusals(root, "fear")
    for refused, ways in ((promoting, ("sweep again, so the selection is made",
                                       "promote the cell by hand, with your reason")),
                          (freezing, ("sweep again, so the recommendation is made",
                                      "declare the strength as your own condition"))):
        assert (f"scoring file {files['fear']} (now sha256 {now[:12]}…, in the sweep "
                f"sha256 {then[:12]}…)") in str(refused)
        assert (f"choose one: (a) restore the original {files['fear']} (sha256 {then})"
                in refused.repair_action)
        assert all(way in refused.repair_action for way in ways)
    # The other concept's winner is not held back by it.
    assert [f.concept for f in selection_inputs.draft_findings(
        es.load_raw("s", root), root)] == ["fear"]
    _edit(root, "fear", kind, 0)
    _promotes_and_freezes(root, "fear")


def test_a_concept_whose_cells_used_two_files_has_no_winner_at_a_later_resume(
        tmp_path, monkeypatch):
    """Its own rows say so, whatever the file holds at a later resume."""
    root = str(tmp_path)
    _study(root, ("fear", "calm"))
    attempts = Attempts(root, monkeypatch)
    run_dir = attempts.run(park_after=4)
    _markers(root, "fell")
    attempts.run(run_dir, park_after=6)  # fear has every cell; calm its baseline
    before = _lines(run_dir, "sweep-progress.jsonl")
    assert [e["row"]["concept"] for e in before if e["kind"] == "row"] == [
        "fear"] * 4 + ["calm"]
    _markers(root, ORIGINAL)
    attempts.run(run_dir)
    _, said, notes = _found(root, run_dir)
    assert list(notes[KEY]) == ["fear"]
    assert said["fear"].startswith("no winner was chosen: this sweep was resumed after")
    assert said["calm"]["winningCell"] == {"layer": 2, "alpha": 0.2}


# --- a checkpoint from before the record ----------------------------------------------------------


@pytest.mark.parametrize("uses", [True, False], ids=["has markers", "has none"])
def test_a_checkpoint_with_no_record_says_so_where_a_file_is_used(
        branch, monkeypatch, uses):
    root = branch.root
    if not uses:
        _markers(root, None)

    def forget(run_dir):
        config = _json(run_dir, "config.json")
        config["notes"]["sweepInputs"].pop("scoring")
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as handle:
            json.dump(config, handle)

    run = branch.parked_sweep(monkeypatch, forget)
    _, said, notes = _found(root, run)
    assert KEY not in notes
    if not uses:
        assert UNKNOWN not in notes and "does not record" not in said["fear"]
        return
    assert said["fear"]["winningCell"] == {"layer": 2, "alpha": 0.2}
    assert said["fear"][UNKNOWN] == notes[UNKNOWN] == (
        "This sweep was resumed from a checkpoint that does not record the marker file its "
        "earlier rows, the baseline included, were scored on, so whether that changed "
        "during the pause could not be checked.")


# --- the tokenizer's commit ----------------------------------------------------------------------


def _load(model, tokenizer):
    return SimpleNamespace(resolved_revision=model, resolved_tokenizer_revision=tokenizer)


@pytest.mark.parametrize("first,then,now,revision", [
    ((B, A), A, B, "main"), ((B, A), None, None, B), ((B, B), None, None, "main"),
    ((B, None), None, None, "main")],
    ids=["split, then one commit", "pinned", "the same", "not known"])
def test_a_tokenizer_from_another_commit_is_a_change(tmp_path, first, then, now, revision):
    def record(loaded):
        return sweep_inputs.record("d", "1" * 64, "b", "2" * 64, _load(*loaded))
    with open(tmp_path / "config.json", "w", encoding="utf-8") as handle:
        json.dump({"notes": {"sweepInputs": record(first)}}, handle)
    with open(tmp_path / "sweep-progress.jsonl", "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"kind": "row", "row": {}}) + "\n")
    found = sweep_inputs.history(str(tmp_path), {}, record((B, B)), 1, model_id="org/m",
                                 revision=revision)
    assert found.changed == ([] if then is None else [{
        "input": "tokenizer", "model": "org/m", "then": then, "now": now,
        "modelCommit": B}])


def test_a_sweep_that_changed_tokenizers_names_the_commit_to_pin(tmp_path, monkeypatch):
    """The branch moved between the two reads of the first load."""
    branch = moving.Branch(tmp_path / "workspace", tmp_path / "hub", monkeypatch)
    real, loads = branch.provider, []

    @contextmanager
    def provider(model_id, asked):
        with real(model_id, asked) as model:
            loads.append(1)
            if len(loads) == 1:
                model.resolved_tokenizer_revision = B
            yield model

    branch.provider = provider
    run = branch.parked_sweep(monkeypatch, lambda _: None)
    _, said, notes = _found(branch.root, run)
    assert said["fear"].startswith(
        "no winner was chosen: this sweep was resumed after a change to the model's "
        "tokenizer (org/m, commit b2b2b2b2b2b2… before, a1a1a1a1a1a1… after). ")
    mark, _ = sweep_inputs.run_mark(os.path.join(branch.root, "runs", run), "fear")
    repair = sweep_inputs.promotion_repair("s", "fear", run, mark)
    assert f"first pin the study to commit {A} of org/m, " in repair
    assert f"experiment pin-revision s {A}" in repair
    branch.pin(A)
    branch.sweep()
    promoted = promote_mod.promote("s", "fear", root=branch.root, log=w.quiet)
    assert promoted["variant"]["promotion"]["promotedBy"] == "criterion"
