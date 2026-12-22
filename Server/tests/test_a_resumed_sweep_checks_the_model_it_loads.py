"""A resumed sweep compares the model it loaded with the one its rows were
scored on (eleventh review, B2, second read).

A draft may name its model revision as a branch. A sweep parked on ``main``
and resumed after the branch moved used to score its remaining cells with the
other commit's weights and direction, and chose a winner across both with no
word said. The commit is now a third input a resume compares, beside the
development prompts and the battery (``sweep_inputs``).

The real loader and extraction over two small local snapshots, offline
(``moving_branch_workspace``); scripted replies.
"""
from __future__ import annotations

import csv
import json
import os
import shlex
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

import moving_branch_workspace as moving
import recipe_sweep_workspace as w
from moving_branch_workspace import A, B, SHORT
from steerlab_server import cli, client_cli
from steerlab_server.experiment import command_vocabulary as vocabulary
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import generate as generate_module
from steerlab_server.experiment import lifecycle_gates, model_variant, paths, resume
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import sweep_inputs
from steerlab_server.steering import vector_store

KEY, NOTE = sweep_inputs.CHANGED_KEY, sweep_inputs.CHANGED_NOTE_KEY
UNKNOWN = sweep_inputs.NOT_RECORDED_KEY
BEFORE = [{"layer": 2, "alpha": 0.2}]
AFTER = [{"layer": 2, "alpha": 0.4}, {"layer": 2, "alpha": 0.6}]
CHANGE = {"input": "model", "model": "org/m", "then": A, "now": B}
SAID = ("no winner was chosen: this sweep was resumed after a change to the model "
        "(org/m, commit a1a1a1a1a1a1… before, b2b2b2b2b2b2… after). 1 of this "
        "concept's cell(s) were scored before the change and 2 after it, so they are "
        "not one comparison. Every row is kept in sweep.csv")
NOT_RECORDED = ("This sweep was resumed from a checkpoint that does not record the model "
                "commit its earlier rows, the baseline included, were scored on, so "
                "whether that changed during the pause could not be checked.")
LOST = ("This sweep was resumed, and an attempt after the first could not say which model "
        "commit it loaded, so whether the model changed during the pause could not be "
        "checked.")


@pytest.fixture
def study(tmp_path, monkeypatch):
    def make(revision="main"):
        return moving.Branch(tmp_path / "workspace", tmp_path / "hub", monkeypatch,
                             revision=revision)
    return make


def _json(folder, name):
    with open(os.path.join(folder, name), encoding="utf-8") as handle:
        return json.load(handle)


def _write(folder, name, value):
    with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
        json.dump(value, handle)


def _journal(run):
    with open(os.path.join(run, "sweep-progress.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _forget(run, *, vector):
    """The checkpoint as an engine left it before a sweep recorded its model
    commit; ``vector``: and before its vectors did."""
    config = _json(run, "config.json")
    config["notes"]["sweepInputs"].pop("modelCommit", None)
    _write(run, "config.json", config)
    if vector:
        card = _json(run, "fear.json")
        card.pop("resolvedRevision", None)
        _write(run, "fear.json", card)


def _outcome(branch, run):
    """What every resumed sweep here keeps: a complete run of four rows."""
    folder = os.path.join(branch.root, "runs", run)
    assert resume.is_complete(folder, "sweep")
    with open(os.path.join(folder, "sweep.csv"), encoding="utf-8") as handle:
        assert [(int(r["layer"]), float(r["alpha"])) for r in csv.DictReader(handle)] == [
            (-1, 0.0), (2, 0.2), (2, 0.4), (2, 0.6)]
    return (folder, _json(folder, "recommendations.json")["fear"],
            _json(folder, "config.json")["notes"])


def _marked(branch, run):
    folder, said, notes = _outcome(branch, run)
    assert said == SAID
    assert notes[KEY] == {"fear": {"changed": [CHANGE], "cellsBefore": BEFORE,
                                   "cellsAfter": AFTER, "note": SAID}}
    assert UNKNOWN not in notes
    assert not es.load_raw("s", branch.root).get("conditions")
    return folder


def _won(branch, run, note=None):
    folder, block, notes = _outcome(branch, run)
    assert block["winningCell"]["layer"] == 2
    assert KEY not in notes
    assert block.get(UNKNOWN) == notes.get(UNKNOWN) == note
    return folder


# --- the branch moved ---------------------------------------------------------------


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "by its vector"])
def test_a_branch_that_moved_during_the_pause_leaves_no_winner(
        study, monkeypatch, recorded):
    branch = study()

    def between(run):
        if not recorded:
            _forget(run, vector=False)
        assert _json(run, "fear.json")["resolvedRevision"] == A
        branch.point(B)

    folder = _marked(branch, branch.parked_sweep(monkeypatch, between))
    assert branch.loaded == [A, B]
    [line] = [e for e in _journal(folder) if e["kind"] == "sweepInputs"]
    assert line["modelCommit"] == B
    assert _json(folder, "config.json")["notes"]["sweepInputs"].get("modelCommit") == (
        A if recorded else None)


def test_the_kept_vector_counts_even_where_no_row_was_scored(study, monkeypatch):
    """Parked before its baseline: every row is B's, and the vector the run
    keeps, which a promotion would carry, is A's."""
    from steerlab_server.experiment import tasks
    branch = study()
    flag = resume.CheckpointFlag()
    flag.request()
    with pytest.raises(resume.CheckpointRequested) as parked:
        tasks.sweep("s", branch.root, model_provider=branch.provider, checkpoint=flag,
                    log=w.quiet)
    journal = os.path.join(parked.value.run_directory, "sweep-progress.jsonl")
    assert not os.path.exists(journal) or not [
        e for e in _journal(parked.value.run_directory) if e["kind"] == "row"]
    branch.point(B)
    tasks.sweep("s", branch.root, model_provider=branch.provider, log=w.quiet,
                run_directory=parked.value.run_directory)
    said = _json(parked.value.run_directory, "recommendations.json")["fear"]
    assert "scored after the change, in a sweep that began before it" in said
    assert _json(parked.value.run_directory, "config.json")["notes"][KEY]["fear"][
        "changed"] == [CHANGE]


# --- controls -------------------------------------------------------------------------


@pytest.mark.parametrize("revision,moves", [("main", False), (SHORT, False), (A, True)],
                         ids=["branch", "short", "full pin, and main moved"])
def test_a_model_that_did_not_move_gives_a_winner(study, monkeypatch, revision, moves):
    branch = study(revision)
    folder = _won(branch, branch.parked_sweep(
        monkeypatch, lambda run: branch.point(B) if moves else None))
    assert branch.loaded == [A, A]
    assert _json(folder, "config.json")["notes"]["sweepInputs"]["modelCommit"] == A
    assert not [e for e in _journal(folder) if e["kind"] == "sweepInputs"]


@pytest.mark.parametrize("revision,note,lines", [
    ("main", NOT_RECORDED, 1), (SHORT, NOT_RECORDED, 1), (A, None, 0)],
    ids=["branch", "short", "full pin"])
def test_a_checkpoint_with_no_commit_anywhere_is_said_unless_the_pin_is_full(
        study, monkeypatch, revision, note, lines):
    branch = study(revision)
    folder = _won(branch, branch.parked_sweep(
        monkeypatch, lambda run: _forget(run, vector=True)), note)
    assert len([e for e in _journal(folder) if e["kind"] == "sweepInputs"]) == lines


@pytest.mark.parametrize("revision,note", [("main", LOST), (A, None)])
def test_a_load_that_cannot_say_is_not_a_change(study, monkeypatch, revision, note):
    branch = study(revision)
    real, loads = branch.provider, []

    @contextmanager
    def provider(model_id, asked):
        with real(model_id, asked) as model:
            loads.append(1)
            if len(loads) == 2:
                model.resolved_revision = None
            yield model

    branch.provider = provider
    _won(branch, branch.parked_sweep(monkeypatch, lambda run: None), note)
    assert len(loads) == 2


# --- more than one resume ---------------------------------------------------------------

LIVE = {"devPromptsFile": "d", "devPromptsHash": "1" * 64, "batteryFile": "b",
        "batteryHash": "2" * 64}


@pytest.mark.parametrize("first,later,now,changed,boundary,unrecorded,lost", [
    # (rows before it, commit) of each later record; three rows in all.
    (A, [], A, [], 3, [], False),
    (A, [], B, [(A, B)], 3, [], False),
    (A, [(1, B)], A, [(A, B)], 1, [], False),
    (A, [(1, B), (1, A)], A, [], 3, [], False),  # nothing was scored on B
    (A, [(1, B)], "c3" * 20, [(A, B), (A, "c3" * 20)], 1, [], False),
    (A, [(1, None)], A, [], 3, [], True),
    (A, [], None, [], 3, [], True),
    (None, [(1, A)], B, [(A, B)], 3, ["model commit"], False),
    (None, [], None, [], 3, ["model commit"], False)])
def test_each_attempt_counts_by_the_rows_it_scored(
        tmp_path, first, later, now, changed, boundary, unrecorded, lost):
    def record(commit):
        return sweep_inputs.record(
            "d", LIVE["devPromptsHash"], "b", LIVE["batteryHash"],
            SimpleNamespace(resolved_revision=commit))
    _write(tmp_path, "config.json", {"notes": {"sweepInputs": record(first)}})
    with open(tmp_path / "sweep-progress.jsonl", "w", encoding="utf-8") as handle:
        for row in range(4):
            for before, commit in later:
                if before == row:
                    handle.write(json.dumps({"kind": "sweepInputs", **record(commit)}) + "\n")
            if row < 3:
                handle.write(json.dumps({"kind": "row", "row": {}}) + "\n")
    found = sweep_inputs.history(str(tmp_path), {}, record(now), 3, model_id="org/m",
                                 revision="main", concepts=["fear"])
    assert [(c["then"], c["now"]) for c in found.changed] == changed
    assert (found.boundary, found.unrecorded, found.commit_lost) == (
        boundary, unrecorded, lost)


# --- promotion ----------------------------------------------------------------------------


@pytest.fixture
def moved(tmp_path, monkeypatch):
    root = str(tmp_path / "workspace")
    run = w.build(root, "movedWhileParked", monkeypatch)["sweepRun"]
    return root, run


def _agents(root):
    return [name for name in os.listdir(os.path.join(root, "runs")) if "variant" in name]


@pytest.mark.parametrize("pinned", [False, True], ids=["newest sweep", "named sweep"])
def test_only_a_person_promotes_from_it_and_the_agent_says_so(moved, pinned):
    root, run = moved
    with pytest.raises(promote_mod.PromoteError) as refused:
        promote_mod.promote("s", "fear", root=root, log=w.quiet,
                            sweep_run=run if pinned else None)
    assert refused.value.gate == lifecycle_gates.PROMOTION_EVIDENCE
    assert str(refused.value).startswith(
        f"sweep run '{run}' has no winner for 'fear' that the criterion could promote: "
        f"{SAID}")
    by_hand = (f"steerlab-server experiment promote s fear --sweep-run {run} "
               '--cell <layer>:<alpha> --reason "<why this cell>"')
    assert refused.value.repair_action == (
        "sweep again, so every cell is scored on one version (to score every cell on the "
        f"original, first pin the study to commit {A} of org/m, on your authoring client: "
        f"steerlab-cli experiment pin-revision s {A}  (Mac command line), or steerlab "
        f"experiment pin-revision s {A}  (cross-platform client)): steerlab-server "
        "experiment sweep s && steerlab-server experiment promote s fear; or promote a "
        f"cell of this sweep by hand, with your reason: {by_hand}")
    assert _agents(root) == []
    words = shlex.split(by_hand.replace("<layer>:<alpha>", "2:0.4")
                        .replace("<why this cell>", "it reads best"))[1:]
    assert cli.main([*words, "--root", root]) in (0, None)
    [agent] = [os.path.join(folder, f) for folder, _, files in os.walk(
        os.path.join(root, "runs")) for f in files if '"promotionKey"' in open(
            os.path.join(folder, f), encoding="utf-8", errors="replace").read()]
    promotion = _json(*os.path.split(agent))["promotion"]
    assert promotion["promotedBy"] == "manualOverride" and promotion["sweepRun"] == run
    assert promotion[KEY] == {"changed": [CHANGE], "cellsBefore": BEFORE,
                              "cellsAfter": AFTER}
    assert promotion[NOTE] == SAID


def test_the_printed_pin_gives_one_model_and_a_winner(tmp_path, monkeypatch):
    """The first repair, as printed: pin the commit, sweep again, promote."""
    branch = moving.Branch(tmp_path / "workspace", tmp_path / "hub", monkeypatch)
    run = branch.parked_sweep(monkeypatch, lambda _: branch.point(B))
    mark, _ = sweep_inputs.run_mark(os.path.join(branch.root, "runs", run), "fear")
    command = f"steerlab experiment pin-revision s {A}"
    with vocabulary.speaking_as(vocabulary.CLIENT):
        repair = sweep_inputs.promotion_repair("s", "fear", run, mark)
    assert f"of org/m, with {command}): " in repair
    assert client_cli.main([*shlex.split(command)[1:], "--root", branch.root]) == 0
    again = branch.sweep()
    assert branch.loaded == [A, B, A]
    promotion = promote_mod.promote("s", "fear", root=branch.root, log=w.quiet)[
        "variant"]["promotion"]
    assert promotion["promotedBy"] == "criterion" and promotion["sweepRun"] == again
    assert KEY not in promotion and UNKNOWN not in promotion


# --- the direction (twelfth review, R1) ------------------------------------------------------
#
# Each attempt used to extract the direction again, and the run folder to keep the first
# attempt's only. A score could then be credited to a direction that never earned it.

STRENGTHS = [0.2, 0.4, 0.6]


def _injection(cell):
    return cell.alpha * np.asarray(cell.vector, dtype=np.float64)


def _record_injections(monkeypatch):
    """Scripted replies, better the stronger the cell; the list returned holds what each
    steered development reply was generated under, in the order they were asked for."""
    steered = []

    def generate(model, prompt, *, injections=None, **_):
        if not injections:
            return "the town woke slowly to a bright morning 2"
        [cell] = injections
        if not prompt.startswith("What is"):
            steered.append((cell.layer, _injection(cell)))
        return f"dread {'dread ' * (len(steered) - 1)}filled the quiet town before dawn broke 2"

    monkeypatch.setattr(generate_module, "generate", generate)
    monkeypatch.setattr(w, "_fake_generate", lambda: generate)
    return steered


def _apart(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def _kept_injections(folder, layer=2):
    """What the run folder's own vector injects at each strength."""
    vectors, card = vector_store.load(folder, "fear")
    vector = np.asarray(vectors.per_layer[layer])
    return [a * card.residualNormPerLayer[layer] * vector / np.linalg.norm(vector)
            for a in STRENGTHS]


def _agent_injection(branch, out):
    [cell] = model_variant.variant_injections(
        model_variant.ModelVariant.from_dict(out["variant"]), root=branch.root)
    return _injection(cell)


def _credited(branch, run, steered):
    """The strongest cell won, every cell was steered with the vector the run keeps, and
    the agent promoted from it injects what the winning cell was generated under."""
    folder, block, notes = _outcome(branch, run)
    assert block["winningCell"] == {"layer": 2, "alpha": 0.6}
    assert KEY not in notes and UNKNOWN not in notes and UNKNOWN not in block
    assert [layer for layer, _ in steered] == [2, 2, 2]
    for (_, used), kept in zip(steered, _kept_injections(folder)):
        assert _apart(used, kept) < 1e-6
    out = promote_mod.promote("s", "fear", root=branch.root, log=w.quiet)
    assert out["variant"]["promotion"]["promotedBy"] == "criterion"
    assert out["variant"]["promotion"]["sweepRun"] == run
    assert _apart(steered[2][1], _agent_injection(branch, out)) < 1e-6
    return folder


def _examples(branch, name):
    return os.path.join(paths.concept_directory("fear", branch.root), name)


def _last_word(branch, word):
    path = _examples(branch, "positive.jsonl")
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    row = json.loads(lines[0])
    assert row["text"].endswith("dread")
    row["text"] = " ".join([*row["text"].split()[:-1], word])
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join([json.dumps(row), *lines[1:]]) + "\n")


def _exchange(branch):
    one, two = _examples(branch, "positive.jsonl"), _examples(branch, "negative.jsonl")
    os.rename(one, one + ".held")
    os.rename(two, one)
    os.rename(one + ".held", two)


@pytest.mark.parametrize("edit", [
    lambda branch: None, lambda branch: _last_word(branch, "calm"), _exchange],
    ids=["unchanged", "one word", "poles exchanged"])
def test_every_cell_is_steered_with_the_vector_the_run_keeps(study, monkeypatch, edit):
    branch = study(A)
    steered = _record_injections(monkeypatch)
    run = branch.parked_sweep(monkeypatch, lambda _: edit(branch))
    if edit is _exchange:
        _exchange(branch)  # restored once the sweep is over
    folder = _credited(branch, run, steered)
    assert not [e for e in _journal(folder) if e["kind"] == "sweepInputs"]


def test_a_sweep_that_changed_precision_leaves_no_winner(study, monkeypatch):
    branch = study(A)
    steered = _record_injections(monkeypatch)

    def between(run):
        assert _json(run, "config.json")["notes"]["sweepInputs"]["precision"] == "float32"
        branch.precision = "bfloat16"

    run = branch.parked_sweep(monkeypatch, between)
    folder, said, notes = _outcome(branch, run)
    assert said == ("no winner was chosen: this sweep was resumed after a change to the "
                    "precision the model ran in (org/m, float32 before, bfloat16 after). 1 "
                    "of this concept's cell(s) were scored before the change and 2 after "
                    "it, so they are not one comparison. Every row is kept in sweep.csv")
    assert notes[KEY] == {"fear": {
        "changed": [{"input": "precision", "model": "org/m", "then": "float32",
                     "now": "bfloat16"}],
        "cellsBefore": BEFORE, "cellsAfter": AFTER, "note": said}}
    [line] = [e for e in _journal(folder) if e["kind"] == "sweepInputs"]
    assert line["precision"] == "bfloat16"
    # The direction is the kept one all the same.
    for (_, used), kept in zip(steered, _kept_injections(folder), strict=True):
        assert _apart(used, kept) < 1e-6
    with pytest.raises(promote_mod.PromoteError) as refused:
        promote_mod.promote("s", "fear", root=branch.root, log=w.quiet)
    assert refused.value.gate == lifecycle_gates.PROMOTION_EVIDENCE
    assert said in str(refused.value) and _agents(branch.root) == []
    assert ("first run the sweep at float32, with --dtype float32 on the Python engine's "
            "sweep command)") in refused.value.repair_action
