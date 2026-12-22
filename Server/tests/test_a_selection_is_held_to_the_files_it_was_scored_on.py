"""A sweep's selection is held to the files it was scored on (twelfth review, R2).

A draft pins its development prompts and its battery when it is frozen, so a
file edited after the sweep used to be frozen beside the winner of the earlier
one, and promoted with its scores. ``selection_inputs.compare`` is asked by
promotion, ``verify``, and freeze.

Real sweeps with scripted replies; no model. Printed commands are run as
printed, through the command line they name.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex

import pytest

import recipe_sweep_workspace as w
from steerlab_server import cli, client_cli
from steerlab_server.experiment import choice_scoring
from steerlab_server.experiment import command_vocabulary as vocabulary
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import model_variant, resume, selection_inputs, sweep_inputs, tasks
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment.manifest import Manifest
from steerlab_server.experiment.manifest_errors import ExperimentStoreError

from test_a_held_sweep_recommendation_is_not_used_automatically import (
    _pin_task_prompts, _validated)
from test_a_recommendation_does_not_outlive_its_recipe import _verify
from test_a_resumed_sweep_checks_what_it_was_scored_on import (
    ORIGINAL, REVISED, _attempt, _battery_row, _study)

KEY = selection_inputs.CERTIFICATE_KEY
FILES = {"battery": "prompts/batteries/b.jsonl", "devPrompts": "prompts/dev/dev.jsonl"}
WORDS = {"battery": "capability battery", "devPrompts": "development prompts"}


def _digest(root, file):
    with open(os.path.join(root, file), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _edit(root, what):
    """Change the file, and return its bytes as they were."""
    path = os.path.join(root, FILES[what])
    with open(path, "rb") as handle:
        original = handle.read()
    if what == "battery":
        w.edit_battery(root, "What is 5-3?", "2")
    else:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"text": "Write about the sea."}) + "\n")
    return original


def _put(root, what, content):
    with open(os.path.join(root, FILES[what]), "wb") as handle:
        handle.write(content)


def _swept(tmp_path, monkeypatch, **kwargs):
    root = str(tmp_path)
    w.patched(monkeypatch)
    w.study(root, "s", **kwargs)
    _pin_task_prompts(root, "s")
    run = w.sweep(root, "s")
    _validated(root, "s")
    monkeypatch.setenv("STEERLAB_ROOT", root)
    monkeypatch.setenv(client_cli.WORKSPACE_ENV, root)
    return root, run


def _promote(root, **kwargs):
    return promote_mod.promote("s", "fear", root=root, log=w.quiet, **kwargs)


def _refused(root, **kwargs):
    with pytest.raises(promote_mod.PromoteError) as refused:
        _promote(root, **kwargs)
    assert refused.value.gate == "promotionEvidence"
    return refused.value


def _freeze_refusal(root):
    with pytest.raises(ExperimentStoreError) as refused:
        es.freeze("s", root=root)
    assert refused.value.gates == ("selectionEvidence",)
    assert es.load_raw("s", root)["status"] == "draft"
    return refused.value


def _changed(run, what, then, now):
    return (f"what sweep run '{run}' was scored on for 'fear' has changed since: "
            f"{WORDS[what]} {FILES[what]} (now sha256 {now[:12]}…, in the sweep sha256 "
            f"{then[:12]}…)")


def _engine(monkeypatch, command, root):
    """Run one printed ``steerlab-server`` command."""
    real = tasks.sweep
    with monkeypatch.context() as patch:
        patch.setattr(tasks, "sweep", lambda *a, **k: real(
            *a, **{**k, "model_provider": w._model}))
        words = shlex.split(command)
        assert words[0] == "steerlab-server"
        assert cli.main([*words[1:], "--root", root]) in (0, None), command


def _client(repair, verb):
    """Run the printed ``steerlab experiment <verb>`` command."""
    [command] = re.findall(rf"or steerlab (experiment {verb} .*?)  \(cross", repair)
    assert client_cli.main(shlex.split(command)) == 0


def _agents(root):
    out = []
    for variant in model_variant.list_variants(root):
        with open(variant["path"], encoding="utf-8") as handle:
            out.append(json.load(handle)["promotion"])
    return out


# --- the reviewer's sequence ----------------------------------------------------------


@pytest.mark.parametrize("promoted_first", [False, True])
def test_the_edited_battery_is_not_frozen_with_the_old_winner(
        tmp_path, monkeypatch, promoted_first):
    """On the original battery the baseline scores 0 and the winner 1; on the
    revised one no steered cell passes. Both engines froze the 0.4 condition
    with the revised battery."""
    root = str(tmp_path)
    _study(root)
    d = es.load_raw("s", root)
    d["sweep"].pop("devPromptsHash", None)
    for judge in d["judges"]:
        judge.setdefault("revision", "b" * 40)
        judge["dtype"] = "bfloat16"
    es.save_raw(d, root)
    _pin_task_prompts(root, "s")
    run_dir = _attempt(root, monkeypatch)
    run = os.path.basename(run_dir)
    assert _battery_row(run_dir) == [0.0, 1.0, 1.0, 1.0]
    [condition] = es.load_raw("s", root)["conditions"]
    assert condition["selection"]["winningCell"] == {"layer": 2, "alpha": 0.4}
    if promoted_first:
        assert _promote(root)["variant"]["promotion"]["promotedBy"] == "criterion"
    then = _digest(root, FILES["battery"])
    w.edit_battery(root, *REVISED)
    said = _changed(run, "battery", then, _digest(root, FILES["battery"]))
    if promoted_first:
        # A retry of that promotion is handed the agent it made.
        again = _promote(root)
        assert again["idempotentReuse"] and KEY not in again["variant"]["promotion"]
    else:
        assert said in str(_refused(root))
    assert len(_agents(root)) == int(promoted_first)
    _validated(root, "s")
    assert said in str(_freeze_refusal(root))

    # Swept again on the revised battery: no winner, so the earlier condition
    # stays in the draft (as the guide promises), and still does not match.
    revised = _attempt(root, monkeypatch)
    assert _battery_row(revised) == [1.0, 0.0, 0.0, 0.0]
    assert es.load_raw("s", root)["conditions"] == [condition]
    assert said in str(_freeze_refusal(root))
    # On the original again, that same condition freezes.
    w.edit_battery(root, *ORIGINAL)
    frozen = es.freeze("s", root=root)
    assert frozen["sweep"]["batteryHash"] == then and "freezeForced" not in frozen


# --- each file, each door, each way on --------------------------------------------------


@pytest.mark.parametrize("what", ["battery", "devPrompts"])
def test_promotion_by_the_criterion_refuses_and_each_way_on_works(
        tmp_path, monkeypatch, capsys, what):
    root, run = _swept(tmp_path, monkeypatch)
    then = _digest(root, FILES[what])
    original = _edit(root, what)
    now = _digest(root, FILES[what])
    said = _changed(run, what, then, now)
    refusal = _refused(root)
    program = "steerlab-server experiment"
    by_hand = (f'{program} promote s fear --cell 2:0.4 --reason '
               f'"{selection_inputs.REASON_PLACEHOLDER}"')
    assert str(refusal) == (
        f"promote: {said}. An agent promoted by the criterion would carry that sweep's "
        "scores in a study that no longer holds the files they were earned on")
    assert refusal.repair_action == (
        f"choose one: (a) restore the original {FILES[what]} (sha256 {then}), then promote "
        f"again: {program} promote s fear; (b) sweep again, so the selection is made on the "
        f"present files: {program} sweep s; or (c) promote the cell by hand, with your "
        f"reason, and the agent carries none of the old scores: {by_hand}")
    assert _agents(root) == []

    # (c) By hand: the mark, and no inherited score.
    _engine(monkeypatch, by_hand, root)
    [agent] = _agents(root)
    assert agent["promotedBy"] == "manualOverride" and agent[KEY] == said
    assert "metrics" not in agent and "control" not in agent
    assert agent["sweepRun"] == run and agent["winningCell"] == {"layer": 2, "alpha": 0.4}
    changed = es.load_raw("s", root)["conditions"][0]["selection"]
    assert changed["metrics"] and changed["sweepRun"] == run

    # (a) Restored: promotes, freezes, and nothing is said.
    revised = open(os.path.join(root, FILES[what]), "rb").read()
    _put(root, what, original)
    capsys.readouterr()
    _engine(monkeypatch, f"{program} promote s fear", root)
    assert "has changed since" not in "".join(capsys.readouterr())
    [restored] = [a for a in _agents(root) if a["promotedBy"] == "criterion"]
    assert restored["metrics"] and KEY not in restored
    assert _verify(root, monkeypatch, capsys) == [[], []]

    # (b) Swept again on the revised file: that selection promotes and freezes.
    _put(root, what, revised)
    _engine(monkeypatch, f"{program} sweep s", root)
    block = es.load_raw("s", root)["conditions"][0]["selection"]
    assert block["sweepRun"] != run
    out = _promote(root, agent_name="again")["variant"]["promotion"]
    assert out["sweepRun"] == block["sweepRun"] and out["metrics"] and KEY not in out
    _validated(root, "s", stamp="20990102T000000000")
    frozen = es.freeze("s", root=root)
    assert frozen["sweep"][f"{what}Hash"] == now and "freezeForced" not in frozen


@pytest.mark.parametrize("what", ["battery", "devPrompts"])
@pytest.mark.parametrize("way", ["restore", "sweep again", "declare"])
def test_freeze_refuses_verify_says_so_and_each_way_on_freezes(
        tmp_path, monkeypatch, capsys, what, way):
    root, run = _swept(tmp_path, monkeypatch)
    then = _digest(root, FILES[what])
    original = _edit(root, what)
    now = _digest(root, FILES[what])
    said = ("condition 'fear-recommended' is a sweep's recommendation for 'fear' (L2 α0.4), "
            "and " + _changed(run, what, then, now))
    refusal = _freeze_refusal(root)
    assert str(refusal) == f"cannot freeze 's': {said}"
    repair = refusal.repair_action
    assert repair.startswith(
        "for condition 'fear-recommended', choose one: (a) restore the original "
        f"{FILES[what]} (sha256 {then}); (b) sweep again, so the recommendation is made on "
        "the present files: steerlab-server experiment sweep s; or (c) declare the strength "
        "as your own condition under the same name, which replaces the sweep's condition and "
        "its selection: on your authoring client: ")
    for [note] in _verify(root, monkeypatch, capsys):
        assert note["code"] == "sweepRecommendationHeld"
        assert note["detail"].startswith(
            f"{said}. Freeze refuses it (gate 'selectionEvidence'): for condition ")
    if way == "restore":
        _put(root, what, original)
    elif way == "sweep again":
        _engine(monkeypatch, "steerlab-server experiment sweep s", root)
    else:
        _client(repair, "declare-condition")
        assert "selection" not in es.load_raw("s", root)["conditions"][0]
    assert _verify(root, monkeypatch, capsys) == [[], []]
    _validated(root, "s", stamp="20990102T000000000")
    _client(repair, "freeze")
    frozen = es.load_raw("s", root)
    assert frozen["status"] == "frozen" and "freezeForced" not in frozen
    assert frozen["sweep"][f"{what}Hash"] == (then if way == "restore" else now)
    selection = frozen["conditions"][0].get("selection")
    if selection is not None:
        assert selection["devPromptsHash"] == frozen["sweep"]["devPromptsHash"]


def test_a_forced_freeze_records_the_gate_and_a_frozen_study_is_left_alone(
        tmp_path, monkeypatch, capsys):
    root, _ = _swept(tmp_path, monkeypatch)
    _edit(root, "battery")
    frozen = es.freeze("s", force=True, root=root)
    assert frozen["forcedGatesSkipped"] == ["selectionEvidence"]
    d = es.load_raw("s", root)
    assert selection_inputs.draft_findings(d, root) == []
    assert selection_inputs.compare(
        d, "fear", d["conditions"][0]["selection"], root).outcome == "same"


@pytest.mark.parametrize("pinned", [False, True], ids=["another file", "a pinned hash"])
def test_a_study_that_names_or_pins_another_file_is_told_how_to_go_back(
        tmp_path, monkeypatch, pinned):
    root, run = _swept(tmp_path, monkeypatch)
    then = _digest(root, FILES["battery"])
    d = es.load_raw("s", root)
    if pinned:
        original = _edit(root, "battery")
        d["sweep"]["batteryHash"] = _digest(root, FILES["battery"])
        es.save_raw(d, root)
        _put(root, "battery", original)
    else:
        other = "prompts/batteries/my other.jsonl"
        with open(os.path.join(root, other), "w", encoding="utf-8") as handle:
            handle.write('{"prompt": "What is 5-3?", "answer": "2"}\n')
        es.set_sweep_grid("s", battery_file=other, root=root)
        assert (f"capability battery (now {other}, sha256 {_digest(root, other)[:12]}…; in "
                f"the sweep {FILES['battery']}, sha256 {then[:12]}…)") in str(_refused(root))
    repair = _refused(root).repair_action
    assert (f"(a) restore the original {FILES['battery']} (sha256 {then}), and name it in "
            "the study again: on your authoring client: steerlab-cli experiment "
            f"set-sweep-grid s --battery {FILES['battery']}  (Mac command line)") in repair
    _client(repair, "set-sweep-grid")
    assert _promote(root)["variant"]["promotion"]["promotedBy"] == "criterion"
    _validated(root, "s", stamp="20990102T000000000")
    assert "freezeForced" not in es.freeze("s", root=root)


def test_a_pin_is_cleared_where_the_sweep_run_is_not_here(tmp_path, monkeypatch):
    """The path the sweep read is not known then. The draft's pin is what is
    compared, so the original bytes alone would never clear the refusal."""
    root, run = _swept(tmp_path, monkeypatch)
    then = _digest(root, FILES["devPrompts"])
    original = _edit(root, "devPrompts")
    d = es.load_raw("s", root)
    d["sweep"]["devPromptsHash"] = _digest(root, FILES["devPrompts"])
    es.save_raw(d, root)
    os.rename(os.path.join(root, "runs", run), os.path.join(root, "elsewhere"))
    repair = _freeze_refusal(root).repair_action
    assert (f"(a) restore the development prompts the sweep read (sha256 {then}), and name "
            "it in the study again: on your authoring client: steerlab-cli experiment "
            f"set-sweep-grid s --dev-prompts {FILES['devPrompts']}  (Mac command line)"
            ) in repair
    _put(root, "devPrompts", original)
    with pytest.raises(ExperimentStoreError):
        es.freeze("s", root=root)
    _client(repair, "set-sweep-grid")
    frozen = es.freeze("s", root=root)
    assert frozen["sweep"]["devPromptsHash"] == then and "freezeForced" not in frozen


CHOICES = "prompts/choices/the first.jsonl"
OTHER_CHOICES = "prompts/choices/other.jsonl"


def _swept_by_choices(tmp_path, monkeypatch, **objective):
    """A sweep that selects by choice prompts, with a scripted logprob."""
    root = str(tmp_path)
    monkeypatch.setattr(
        choice_scoring, "choice_target_logprobs",
        lambda model, manifest, rows, injections, **_: {
            row.id: -1.0 if injections else -2.0 for row in rows})
    for file, prompt in ((CHOICES, "I feel"), (OTHER_CHOICES, "I dread")):
        path = os.path.join(root, file)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"prompt": prompt, "options": ["dread", "calm"],
                                     "target": "dread"}) + "\n")
    w.patched(monkeypatch)
    w.study(root, "s")
    _name_choices(root, constraints={"capabilityTolerance": 0.2}, **objective)
    _pin_task_prompts(root, "s")
    run = w.sweep(root, "s")
    _validated(root, "s")
    monkeypatch.setenv("STEERLAB_ROOT", root)
    monkeypatch.setenv(client_cli.WORKSPACE_ENV, root)
    return root, run


def _name_choices(root, constraints=None, **objective):
    d = es.load_raw("s", root)
    selection = d["sweep"].setdefault("selection", {})
    selection["objective"] = {"metric": "logprobShift", **objective}
    if constraints:
        selection["constraints"] = constraints
    es.save_raw(d, root)


@pytest.mark.parametrize("now", [
    {"choicePromptsFile": OTHER_CHOICES}, {"choicePromptsFiles": {"fear": OTHER_CHOICES}}],
    ids=["another file", "one for each concept"])
def test_a_study_that_names_other_choice_prompts_is_told_how_to_name_them_again(
        tmp_path, monkeypatch, now):
    """The original file was never edited, so restoring it changes nothing."""
    root, run = _swept_by_choices(tmp_path, monkeypatch, choicePromptsFile=CHOICES)
    swept = es.load_raw("s", root)["sweep"]
    then, present = _digest(root, CHOICES), _digest(root, OTHER_CHOICES)
    _name_choices(root, **now)
    repairs = [_refused(root).repair_action, _freeze_refusal(root).repair_action]
    assert (f"scoring file (now {OTHER_CHOICES}, sha256 {present[:12]}…; in the sweep "
            f"{CHOICES}, sha256 {then[:12]}…)") in str(_refused(root))
    for repair in repairs:
        assert (f"(a) restore the original {CHOICES} (sha256 {then}), and name it in the "
                "sweep's selection again: on your authoring client: steerlab-cli experiment "
                f"set-sweep-selection s --objective logprobShift --choice-prompts '{CHOICES}'"
                "  (Mac command line), or steerlab experiment set-protocol s --set ") in repair
    _client(repairs[0], "set-protocol")
    assert es.load_raw("s", root)["sweep"] == swept
    promotion = _promote(root)["variant"]["promotion"]
    assert promotion["promotedBy"] == "criterion" and KEY not in promotion
    assert "freezeForced" not in es.freeze("s", root=root)


def test_the_battery_and_the_choice_prompts_are_both_named_again(tmp_path, monkeypatch):
    """The client's second command writes the whole sweep block: it keeps what
    the first one set."""
    root, _ = _swept_by_choices(tmp_path, monkeypatch, choicePromptsFile=CHOICES)
    swept = es.load_raw("s", root)["sweep"]
    other = "prompts/batteries/other.jsonl"
    with open(os.path.join(root, other), "w", encoding="utf-8") as handle:
        handle.write('{"prompt": "What is 5-3?", "answer": "2"}\n')
    es.set_sweep_grid("s", battery_file=other, root=root)
    _name_choices(root, choicePromptsFile=OTHER_CHOICES)
    d = es.load_raw("s", root)
    d["sweep"]["batteryHash"] = _digest(root, other)
    es.save_raw(d, root)
    repair = _refused(root).repair_action
    assert repair.index("set-sweep-grid s --battery ") < repair.index("set-protocol s --set ")
    _client(repair, "set-sweep-grid")
    _client(repair, "set-protocol")
    assert es.load_raw("s", root)["sweep"] == swept
    assert _promote(root)["variant"]["promotion"]["promotedBy"] == "criterion"


def test_a_choice_file_of_one_concept_is_named_again_in_words(tmp_path, monkeypatch):
    root, _ = _swept_by_choices(
        tmp_path, monkeypatch, choicePromptsFiles={"fear": CHOICES})
    then = _digest(root, CHOICES)
    _name_choices(root, choicePromptsFiles={"fear": OTHER_CHOICES})
    said = (f"(a) restore the original {CHOICES} (sha256 {then}), and name {CHOICES} for "
            "'fear' again under choicePromptsFiles in the study's sweep selection")
    assert said + ", then promote again: " in _refused(root).repair_action
    assert said + "; (b) " in _freeze_refusal(root).repair_action
    _name_choices(root, choicePromptsFiles={"fear": CHOICES})
    assert _promote(root)["variant"]["promotion"]["promotedBy"] == "criterion"


def test_choice_prompts_edited_in_place_are_only_restored(tmp_path, monkeypatch):
    root, _ = _swept_by_choices(tmp_path, monkeypatch, choicePromptsFile=CHOICES)
    then = _digest(root, CHOICES)
    os.replace(os.path.join(root, OTHER_CHOICES), os.path.join(root, CHOICES))
    assert (f"(a) restore the original {CHOICES} (sha256 {then}), then promote again: "
            ) in _refused(root).repair_action


def test_a_promotion_that_names_its_run_is_told_so_in_each_command(tmp_path, monkeypatch):
    root, run = _swept(tmp_path, monkeypatch)
    original = _edit(root, "battery")
    pins = promote_mod.PromotionPins(sweep_run=run)
    repair = _refused(root, pins=pins).repair_action
    again = f"steerlab-server experiment promote s fear --sweep-run {run}"
    [by_hand] = re.findall(r'steerlab-server experiment promote [^;]*--reason ".*?"', repair)
    assert f"then promote again: {again}; (b)" in repair and by_hand.startswith(again)
    _engine(monkeypatch, by_hand, root)
    _put(root, "battery", original)
    _engine(monkeypatch, again, root)
    assert [KEY in a for a in sorted(_agents(root), key=lambda a: a["promotedBy"])] \
        == [False, True]


# --- what must not trigger it -------------------------------------------------------------


def test_no_edit_and_an_unrelated_edit_change_nothing(tmp_path, monkeypatch, capsys):
    root, _ = _swept(tmp_path, monkeypatch)
    for unrelated in ("prompts/batteries/other.jsonl", "prompts/dev/notes.txt"):
        with open(os.path.join(root, unrelated), "w", encoding="utf-8") as handle:
            handle.write("anything\n")
    assert _verify(root, monkeypatch, capsys) == [[], []]
    out = _promote(root)
    assert "notes" not in out
    assert out["variant"]["promotion"]["metrics"] and KEY not in out["variant"]["promotion"]
    assert "freezeForced" not in es.freeze("s", root=root)


def test_a_condition_a_person_declared_is_not_checked(tmp_path, monkeypatch, capsys):
    root, _ = _swept(tmp_path, monkeypatch)
    d = es.load_raw("s", root)
    d["conditions"][0].pop("selection")
    es.save_raw(d, root)
    _edit(root, "battery")
    _edit(root, "devPrompts")
    assert _verify(root, monkeypatch, capsys) == [[], []]
    assert "freezeForced" not in es.freeze("s", root=root)


@pytest.mark.parametrize("edited", [False, True])
def test_a_sweep_that_recorded_no_battery_is_refused_by_nothing_and_adds_no_note(
        tmp_path, monkeypatch, capsys, edited):
    """Every sweep of an earlier build: the comparison answers "not recorded",
    and a study that did nothing unusual hears nothing new."""
    root, run = _swept(tmp_path, monkeypatch)
    w.forget_inputs(os.path.join(root, "runs", run))
    if edited:
        _edit(root, "battery")
    d = es.load_raw("s", root)
    [found] = selection_inputs.draft_findings(d, root)
    assert found.comparison.outcome == selection_inputs.NOT_RECORDED
    assert list(found.comparison.unrecorded) == ["capability battery"]
    assert _verify(root, monkeypatch, capsys) == [[], []]
    assert [a for a in es.freeze_advisories(d, root) if "battery" in a] == []
    out = _promote(root)
    assert "notes" not in out and out["variant"]["promotion"]["metrics"]
    assert "freezeForced" not in es.freeze("s", root=root)


def test_that_sweeps_development_prompts_are_checked_all_the_same(tmp_path, monkeypatch):
    root, run = _swept(tmp_path, monkeypatch)
    w.forget_inputs(os.path.join(root, "runs", run))
    then = _digest(root, FILES["devPrompts"])
    _edit(root, "devPrompts")
    said = _changed(run, "devPrompts", then, _digest(root, FILES["devPrompts"]))
    assert said in str(_refused(root)) and said in str(_freeze_refusal(root))


def test_a_battery_the_swept_study_pinned_is_a_record(tmp_path, monkeypatch, capsys):
    root = str(tmp_path)
    w.patched(monkeypatch)
    w.study(root, "s")
    d = es.load_raw("s", root)
    d["sweep"]["batteryHash"] = _digest(root, FILES["battery"])
    es.save_raw(d, root)
    run = w.sweep(root, "s")
    w.forget_inputs(os.path.join(root, "runs", run))
    assert _verify(root, monkeypatch, capsys) == [[], []]


@pytest.mark.parametrize("edited", [None, "battery", "devPrompts"])
def test_a_sweep_that_is_not_here(tmp_path, monkeypatch, capsys, edited):
    """Its battery cannot be checked, which joins the note that says the run is
    not here. Its development prompts are on the draft's own block."""
    root, run = _swept(tmp_path, monkeypatch)
    os.rename(os.path.join(root, "runs", run), os.path.join(root, "elsewhere"))
    if edited:
        _edit(root, edited)
    for notes in _verify(root, monkeypatch, capsys):
        unchecked = [n for n in notes if n["code"] == "sweepScoringUnchecked"]
        assert len(unchecked) == 1 and len(notes) == 1 + (edited == "devPrompts")
        assert ("Nor is it known whether the study still holds the capability battery that "
                "sweep was scored on. Freeze does not refuse it" in unchecked[0]["detail"]) \
            == (edited != "devPrompts")
    if edited == "devPrompts":
        repair = _freeze_refusal(root).repair_action
        assert "(a) restore the development prompts the sweep read (sha256 " in repair
    else:
        assert "freezeForced" not in es.freeze("s", root=root)


def test_a_file_changed_before_any_row_was_scored_is_the_one_recorded(
        tmp_path, monkeypatch):
    """Parked before its first row and resumed on another battery: the run's
    first record names a file no row was scored on."""
    root, _ = _swept(tmp_path, monkeypatch)
    flag = resume.CheckpointFlag()
    flag.request()
    with pytest.raises(resume.CheckpointRequested) as parked:
        tasks.sweep("s", root, model_provider=w._model, checkpoint=flag, log=w.quiet)
    run_dir = parked.value.run_directory
    _edit(root, "battery")
    tasks.sweep("s", root, model_provider=w._model, run_directory=run_dir, log=w.quiet)
    [condition] = es.load_raw("s", root)["conditions"]
    assert condition["selection"]["sweepRun"] == os.path.basename(run_dir)
    assert selection_inputs.draft_findings(es.load_raw("s", root), root) == []
    assert _promote(root)["variant"]["promotion"]["metrics"]


# --- with the recipe, and the third kind of input -------------------------------------------


def test_pinning_the_commit_is_said_to_need_the_file_too(tmp_path, monkeypatch, capsys):
    """The model and the battery changed. The way that keeps the sweep's scores
    names both, and works when both are done."""
    root, run = _swept(tmp_path, monkeypatch)
    then = _digest(root, FILES["battery"])
    original = _edit(root, "battery")
    w.pin_revision(root, "s", "b" * 40)
    _validated(root, "s", stamp="20990102T000000000")
    also = (" (to keep the sweep's scores, also put back what they were earned on: restore "
            f"the original {FILES['battery']} (sha256 {then}))")
    refusal = _freeze_refusal(root)
    assert also in refusal.repair_action
    assert "earned by a different recipe" in str(refusal) and "has changed since" in str(refusal)
    assert refusal.repair_action.count("choose one: ") == 1
    for [note] in _verify(root, monkeypatch, capsys):
        assert "earned by a different recipe" in note["detail"]
        assert "; condition 'fear-recommended' is a sweep's recommendation for 'fear' (L2 α0.4)" \
            ", and what sweep run" in note["detail"]
        assert also in note["detail"]
    promoting = _refused(root).repair_action
    assert promoting.endswith(also)
    _client(promoting, "pin-revision")
    _put(root, "battery", original)
    assert _promote(root)["variant"]["promotion"]["metrics"]
    es.freeze("s", root=root)


def test_a_condition_the_answer_rules_hold_too_gets_one_note_and_one_list(
        tmp_path, monkeypatch, capsys):
    root, run = _swept(tmp_path, monkeypatch)
    w.mark_selection(root, "s", run, **w.HELD)
    _edit(root, "battery")
    for [note] in _verify(root, monkeypatch, capsys):
        assert "before the answer rules" in note["detail"]
        assert "has changed since" in note["detail"]
        assert note["detail"].count("Freeze refuses it") == 1
    refusal = _freeze_refusal(root)
    assert "before the answer rules" in str(refusal) and "has changed since" in str(refusal)
    assert "restore the original" not in refusal.repair_action
    # The answer rules' own ways on settle both.
    _client(refusal.repair_action, "declare-condition")
    assert _verify(root, monkeypatch, capsys) == [[], []]
    assert "freezeForced" not in es.freeze("s", root=root)


def test_a_recipe_that_cannot_keep_the_scores_is_not_offered_the_file(
        tmp_path, monkeypatch):
    root, _ = _swept(tmp_path, monkeypatch)
    _edit(root, "battery")
    w.reattach(root, "s")
    w.extract(root, "s")
    assert "also put back" not in _refused(root).repair_action
    out = _promote(root, cell=(2, 0.4), override_reason="a look")["variant"]["promotion"]
    assert out[KEY] and out["recipeChangedSinceSweep"] and "metrics" not in out


def test_a_scoring_file_is_one_more_row_where_the_study_can_say(
        tmp_path, monkeypatch, capsys):
    """A record of per-concept scoring files is compared like the two files of
    the whole sweep, whatever answers for the present."""
    root, run = _swept(tmp_path, monkeypatch)
    path = os.path.join(root, "runs", run, "config.json")
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    marker = "prompts/concepts/fear/markers.json"
    config["notes"]["sweepInputs"]["scoring"] = {
        "fear": {"markersFile": marker, "markersHash": "1" * 64}}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    monkeypatch.setattr(selection_inputs, "live_scoring", lambda d, concept, root: {
        "markersFile": marker, "markersHash": "2" * 64})
    said = f"scoring file {marker} (now sha256 222222222222…, in the sweep sha256 111111111111…)"
    assert said in str(_refused(root)) and said in str(_freeze_refusal(root))


# --- the shared cases -------------------------------------------------------------------------


def _contract():
    from test_fixture_staleness import FIXTURES
    with open(os.path.join(FIXTURES, "selection-inputs.json"), encoding="utf-8") as handle:
        return json.load(handle)


@pytest.mark.parametrize("case", _contract()["cases"], ids=lambda c: c["label"])
def test_both_engines_answer_alike(tmp_path, case):
    """Swift twin: ``SelectionInputsTests``. The commands are the Mac's."""
    contract, root = _contract(), str(tmp_path)
    for file, text in case["files"].items():
        path = os.path.join(root, file)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
    run_dir = os.path.join(root, "runs", contract["sweepRun"])
    os.makedirs(run_dir)
    for file, value in case["run"].items():
        with open(os.path.join(run_dir, file), "w", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(line) + "\n" for line in value)
                         if file.endswith(".jsonl") else json.dumps(value))
    d = {**contract["study"], **case["study"]}
    Manifest.from_dict(d)
    selection = {**contract["selection"], **case.get("selection", {})}
    if "live" in case:
        # The present as this engine reads it, and the record it would write.
        assert "scoring" not in case
        assert selection_inputs.live_scoring(d, "fear", root) == case["live"]
        assert case["live"].items() <= sweep_inputs.live_scoring(d, "fear", root).items()
    found = selection_inputs.compare(d, "fear", selection, root, case.get("scoring"))
    expect = case["expect"]
    assert found.outcome == expect["outcome"]
    if expect["outcome"] == "notRecorded":
        assert list(found.unrecorded) == expect["unrecorded"]
    if expect["outcome"] == "different":
        with vocabulary.speaking_as(vocabulary.MAC):
            assert {
                "outcome": found.outcome,
                "sentence": selection_inputs.changed_sentence(
                    "fear", contract["sweepRun"], found),
                "refusal": selection_inputs.promotion_refusal(
                    "fear", contract["sweepRun"], found),
                "repair": selection_inputs.promotion_repair("study", "fear", 2, 0.4, found),
                "repairByRun": selection_inputs.promotion_repair(
                    "study", "fear", 2, 0.4, found, contract["sweepRun"]),
            } == expect


# --- the files that score one concept ---------------------------------------------------


def _scored_by(root, run):
    """The sweep's own record of what 'fear' was scored by."""
    with open(os.path.join(root, "runs", run, "config.json"), encoding="utf-8") as handle:
        return json.load(handle)["notes"]["sweepInputs"]["scoring"]["fear"]


def test_a_marker_file_edited_after_the_sweep_is_not_frozen_with_its_winner(
        tmp_path, monkeypatch, capsys):
    """A sweep that selects by marker density chose its winner with one marker
    file. Edited afterwards, the criterion does not promote and freeze does not
    pin the new file beside the old winner; put back, both go on, with nothing
    said."""
    root, run = _swept(tmp_path, monkeypatch)
    record = _scored_by(root, run)
    path = os.path.join(root, record["markersFile"])
    original = None
    if record["markersHash"] is not None:
        with open(path, "rb") as handle:
            original = handle.read()
        assert hashlib.sha256(original).hexdigest() == record["markersHash"]
    assert selection_inputs.draft_findings(es.load_raw("s", root), root) == []

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"words": ["an-unrelated-word"]}, handle)
    said = f"scoring file {record['markersFile']} (now sha256 "
    refused = _refused(root)
    assert said in str(refused) and _agents(root) == []
    assert ("restore the original" if original is not None else "remove ") \
        in refused.repair_action
    assert said in str(_freeze_refusal(root))
    for advisories in _verify(root, monkeypatch, capsys):
        assert [said in a["detail"] for a in advisories] == [True]

    if original is None:
        os.remove(path)
    else:
        with open(path, "wb") as handle:
            handle.write(original)
    assert selection_inputs.draft_findings(es.load_raw("s", root), root) == []
    assert _verify(root, monkeypatch, capsys) == [[], []]
    _promote(root)
    [agent] = _agents(root)
    assert agent["promotedBy"] == "criterion" and KEY not in agent
    es.freeze("s", root=root)
    assert es.load_raw("s", root)["status"] == "frozen"


@pytest.mark.parametrize("metric, keys", [
    (None, {"markersFile", "markersHash"}),
    ("markerDensity", {"markersFile", "markersHash"}),
    ("judgeScore", set()),
])
def test_only_the_files_that_decide_the_objective_are_held(tmp_path, metric, keys):
    """Every sweep reports marker densities, and records the marker file. An
    edit to it cannot change the winner of a sweep that selects by a judge, so
    such a study's selection is not held to it."""
    sweep = {} if metric is None else {"selection": {"objective": {"metric": metric}}}
    found = selection_inputs.live_scoring({"sweep": sweep}, "fear", str(tmp_path))
    assert set(found) == keys
    if keys:
        assert found["markersHash"] is None
