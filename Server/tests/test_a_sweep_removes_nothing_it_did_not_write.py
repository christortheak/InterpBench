"""What a sweep, and a repeated completion, may change in a draft (ninth
review: B2, H1, H2, N2, and N3).

- A sweep removes nothing it did not write, and a repeated completion of a
  deferred sweep changes nothing newer than the first: what a judgment may
  replace is settled before it is sealed, by name, source run, and content.
- A condition a person declared under ``<concept>-recommended`` is never
  written over; the winner is reported, with the commands that take it.
- The epoch guard sets aside a replaced condition only for a sweep, only by
  content, and only from a completed judgment that verifies; a record of any
  other shape counts for nothing.
- Where an earlier winner still stands, the sweep and the freeze say so.
- A draft with nothing to run freezes, and the freeze explains that its run is
  refused; ``verify`` says nothing of it.

Every model output is scripted. The earlier engine is the released package run
in its own process, as in ``test_a_sweep_from_before_the_answer_rules``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

from steerlab_server.experiment import command_vocabulary as vocabulary
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import lifecycle_gates
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import run_epoch, study_admission, sweep_evidence, tasks
from steerlab_server.experiment import sweep_selection as sel
from steerlab_server.experiment import held_sweep_conditions as held
from steerlab_server.experiment.manifest import Manifest

from test_a_held_sweep_recommendation_is_not_used_automatically import (
    RECORD, RELEASED_ENGINE, TASK_PROMPTS, _check_runs_as_printed, _conditions,
    _declare_own, _held_after_an_earlier_winner, _judged, _pin_task_prompts,
    _printed_commands, _run, _swept_twice, _thinking, _validated)
from test_a_sweep_from_before_the_answer_rules import (
    ANSWERED, PLAIN, PRIZE, _continue, _earlier_sweep, _engine_at, _json, _study)
from test_sweep_objectives import _judgments_from_map


@pytest.fixture(scope="module")
def released_engine(tmp_path_factory):
    return _engine_at(tmp_path_factory, RELEASED_ENGINE)


def _draft_bytes(root, name):
    with open(os.path.join(root, "experiments", name, "experiment.json"), "rb") as handle:
        return handle.read()


def _folder(directory):
    """Every file under ``directory`` and its bytes."""
    found = {}
    for where, _, names in os.walk(directory):
        for file in names:
            path = os.path.join(where, file)
            with open(path, "rb") as handle:
                found[os.path.relpath(path, directory)] = handle.read()
    return found


def _promote(root, name, run_dir, **kwargs):
    return promote_mod.promote(
        name, "fear", root=root, log=lambda *_: None,
        pins=promote_mod.PromotionPins(sweep_run=os.path.basename(run_dir),
                                       experiment_hash=None), **kwargs)


def _guard(root, name, run_dir, verb="promote"):
    manifest = Manifest.load(name, root)
    return run_epoch.epoch_refusal(verb, name, manifest.content_hash(), run_dir,
                                   allow_unverified=False, live_manifest=manifest)[0]


# --- B2: a repeated completion of a deferred sweep ------------------------------


def _deferred_study(root, name, monkeypatch):
    """The judged reasoning study with a judge only the Mac can ask, so its
    sweep emits packets and waits."""
    _judged(root, name)
    d = es.load_raw(name, root)
    d["judges"] = [{"name": "opus-judge", "kind": "claude"}]
    es.save_raw(d, root)
    for key in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STEERLAB_JUDGE_KEY_FILE", os.path.join(root, "no-such-key"))


def _emit(root, name, monkeypatch):
    return _continue(root, name, None, monkeypatch, steered=ANSWERED)


def _complete(root, name, run_dir, logs=None, **winners):
    return tasks.complete_sweep_judgment(
        name, os.path.basename(run_dir), _judgments_from_map(run_dir, **winners), root,
        log=logs.append if logs is not None else lambda *_: None)


def test_repeating_a_held_completion_after_the_next_sweep_changes_nothing(
        tmp_path, monkeypatch, released_engine):
    """The reviewer's sequence. Deferred sweep A is emitted by the released
    engine and completed here: held. Sweep B runs and completes: its condition
    is in the draft. Completing A again, with the same rows, changes neither
    the draft nor A's completed judgment."""
    root = str(tmp_path)
    _deferred_study(root, "ab", monkeypatch)
    a = _earlier_sweep(released_engine, root, "ab", steered=[ANSWERED])
    judged_a = _complete(root, "ab", a)
    assert _conditions(root, "ab").get("fear-recommended") is None
    b = _emit(root, "ab", monkeypatch)
    _complete(root, "ab", b)
    assert _conditions(root, "ab")["fear-recommended"]["selection"]["sweepRun"] \
        == os.path.basename(b)
    draft, folder = _draft_bytes(root, "ab"), _folder(judged_a)
    logs: list[str] = []
    assert _complete(root, "ab", a, logs) == judged_a
    assert _draft_bytes(root, "ab") == draft
    assert _folder(judged_a) == folder
    assert len([line for line in logs if "from a later sweep, run "
                f"'{os.path.basename(b)}', is still in the draft" in line]) == 1


def _two_judged(root, name, monkeypatch):
    """Deferred sweeps A and B of one concept, both completed, both with a
    winner: ``(A, its judgment, B, its judgment)``."""
    _deferred_study(root, name, monkeypatch)
    a = _emit(root, name, monkeypatch)
    judged_a = _complete(root, name, a)
    b = _emit(root, name, monkeypatch)
    return a, judged_a, b, _complete(root, name, b)


def test_repeating_a_successful_completion_after_the_next_sweep_changes_nothing(
        tmp_path, monkeypatch):
    root = str(tmp_path)
    a, judged_a, b, judged_b = _two_judged(root, "ab", monkeypatch)
    standing = _conditions(root, "ab")["fear-recommended"]
    assert standing["selection"]["judgmentRun"] == os.path.basename(judged_b)
    draft = _draft_bytes(root, "ab")
    folders = _folder(judged_a), _folder(judged_b)
    logs: list[str] = []
    assert _complete(root, "ab", a, logs) == judged_a
    # B's own repeat finds its result already there.
    quiet: list[str] = []
    assert _complete(root, "ab", b, quiet) == judged_b
    assert _draft_bytes(root, "ab") == draft
    assert (_folder(judged_a), _folder(judged_b)) == folders
    [line] = [line for line in logs if "fear-recommended" in line]
    assert "is left as it is: the draft now holds L2 α0.2 from sweep run " \
        f"'{os.path.basename(b)}'" in line
    assert not [line for line in quiet if "fear-recommended" in line]


def test_the_second_judgment_records_the_projection_it_replaced(tmp_path, monkeypatch):
    root = str(tmp_path)
    a, judged_a, b, judged_b = _two_judged(root, "ab", monkeypatch)
    [before] = _json(b, "experiment.json")["conditions"]
    assert _json(judged_b, RECORD)["replaced"] == [{
        "condition": "fear-recommended", "sweepRun": os.path.basename(a),
        "conditionSha256": run_epoch.condition_sha256(before)}]
    assert not os.path.exists(os.path.join(judged_a, RECORD))
    # The guard reads it for sweep B, from a judgment that verifies.
    assert _guard(root, "ab", b) is None
    with open(os.path.join(judged_b, "judgments.jsonl"), "a", encoding="utf-8") as handle:
        handle.write("\n")
    assert "has changed since source run" in _guard(root, "ab", b)


@pytest.mark.parametrize("meanwhile", ["nothing", "edited", "removed"])
def test_a_completion_that_stopped_before_the_draft_is_finished(
        tmp_path, monkeypatch, meanwhile):
    """The judgment is sealed, and the engine stops before the draft changes.
    Completing again finishes it, where the draft still holds the projection
    the judgment recorded; a draft changed since is left as it is."""
    root = str(tmp_path)
    _deferred_study(root, "cr", monkeypatch)
    _complete(root, "cr", _emit(root, "cr", monkeypatch))
    b = _emit(root, "cr", monkeypatch)
    real = es.project_sweep_conditions

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(es, "project_sweep_conditions", stop)
    before = _draft_bytes(root, "cr")
    with pytest.raises(KeyboardInterrupt):
        _complete(root, "cr", b)
    monkeypatch.setattr(es, "project_sweep_conditions", real)
    assert _draft_bytes(root, "cr") == before
    [judged] = [os.path.join(root, "runs", n) for n in os.listdir(os.path.join(root, "runs"))
                if os.path.exists(os.path.join(root, "runs", n, RECORD))]
    folder = _folder(judged)
    d = es.load_raw("cr", root)
    if meanwhile == "edited":
        d["conditions"][0]["slots"][0]["alpha"] = 0.6
        es.save_raw(d, root)
    elif meanwhile == "removed":
        es.remove_condition("cr", "fear-recommended", root)
    draft = _draft_bytes(root, "cr")
    logs: list[str] = []
    assert _complete(root, "cr", b, logs) == judged
    assert _folder(judged) == folder
    if meanwhile == "nothing":
        assert _conditions(root, "cr")["fear-recommended"]["selection"]["sweepRun"] \
            == os.path.basename(b)
        assert "recommended condition 'fear-recommended' written into draft manifest" in logs
    else:
        assert _draft_bytes(root, "cr") == draft
        assert len([line for line in logs if "is left as it is" in line]) == 1


@pytest.mark.parametrize("predecessor", ["an earlier projection", "nothing"])
def test_a_draft_that_cannot_be_written_never_fails_a_sealed_judgment(
        tmp_path, monkeypatch, predecessor):
    """Once the judgment is sealed nothing raises: a draft that cannot be
    saved is said, with the command that finishes it, and that command does."""
    root = str(tmp_path)
    _deferred_study(root, "ns", monkeypatch)
    if predecessor != "nothing":
        _complete(root, "ns", _emit(root, "ns", monkeypatch))
    b = _emit(root, "ns", monkeypatch)
    before = _draft_bytes(root, "ns")
    real = es.save_raw

    def full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(es, "save_raw", full)
    logs: list[str] = []
    judged = _complete(root, "ns", b, logs)
    monkeypatch.setattr(es, "save_raw", real)
    assert _draft_bytes(root, "ns") == before
    assert "⚠︎ the draft could not be written: disk full" in logs
    [note] = sweep_evidence.judgment_draft_notes("ns", judged, os.path.basename(b), root)
    assert note in logs and "is not in the draft yet" in note
    command = note.split("steerlab-server ", 1)[1].split()
    assert command == ["experiment", "complete-sweep-judgment", "ns", "--awaiting-run",
                       os.path.basename(b), "--judgments", "<reviewed-file>"]
    # The command as printed, with a file in place of the placeholder.
    from steerlab_server import cli
    rows = tmp_path / "reviewed.jsonl"
    rows.write_text("".join(json.dumps(r) + "\n" for r in _judgments_from_map(b)),
                    encoding="utf-8")
    monkeypatch.setenv("STEERLAB_ROOT", root)
    folder = _folder(judged)
    assert cli.main([*command[:-1], str(rows), "--json"]) in (0, None)
    assert _conditions(root, "ns")["fear-recommended"]["selection"]["sweepRun"] \
        == os.path.basename(b)
    assert _folder(judged) == folder
    assert sweep_evidence.judgment_draft_notes(
        "ns", judged, os.path.basename(b), root) == []


@pytest.mark.parametrize("route", ["no run named", "named"])
@pytest.mark.parametrize("earlier", ["deferred", "inline"])
def test_promotion_from_a_judged_sweep_that_replaced_an_earlier_one(
        tmp_path, monkeypatch, earlier, route):
    """Deferred sweep B completes over sweep A's projection, and is promoted;
    A's completion is repeated, and B is promoted again: the same agent."""
    root = str(tmp_path)
    _deferred_study(root, "pj", monkeypatch)
    if earlier == "deferred":
        a = _emit(root, "pj", monkeypatch)
        _complete(root, "pj", a)
    else:
        judged = es.load_raw("pj", root)["sweep"]["selection"]
        d = es.load_raw("pj", root)
        d["sweep"]["selection"] = {"constraints": {"coherenceFloor": 0.0}}
        es.save_raw(d, root)
        a = _emit(root, "pj", monkeypatch)
        d = es.load_raw("pj", root)
        d["sweep"]["selection"] = judged
        es.save_raw(d, root)
    assert _conditions(root, "pj")["fear-recommended"]["selection"]["sweepRun"] \
        == os.path.basename(a)
    b = _emit(root, "pj", monkeypatch)
    judged_b = _complete(root, "pj", b)
    assert [e["sweepRun"] for e in _json(judged_b, RECORD)["replaced"]] \
        == [os.path.basename(a)]

    def promote():
        if route == "named":
            return _promote(root, "pj", b)
        return promote_mod.promote("pj", "fear", root=root, log=lambda *_: None)

    first = promote()
    certificate = first["variant"]["promotion"]
    assert certificate["promotedBy"] == "criterion"
    assert certificate["sweepRun"] == os.path.basename(b)
    assert certificate["judgmentRun"] == os.path.basename(judged_b)
    assert not first.get("notes")
    if earlier == "deferred":
        draft = _draft_bytes(root, "pj")
        _complete(root, "pj", a)
        assert _draft_bytes(root, "pj") == draft
    again = promote()
    assert again["variant"]["promotion"] == certificate
    assert again["variant"]["name"] == first["variant"]["name"]


def test_promotion_from_a_judged_sweep_that_kept_a_persons_condition(tmp_path, monkeypatch):
    root = str(tmp_path)
    _deferred_study(root, "pk", monkeypatch)
    _declare_own(root, "pk", 2, 0.6)
    run_dir = _emit(root, "pk", monkeypatch)
    judged = _complete(root, "pk", run_dir)
    certificate = _promote(root, "pk", run_dir)["variant"]["promotion"]
    assert certificate["promotedBy"] == "criterion"
    assert certificate["judgmentRun"] == os.path.basename(judged)
    assert _conditions(root, "pk")["fear-recommended"].get("selection") is None


def test_a_record_edited_after_its_judgment_was_sealed_counts_for_nothing(
        tmp_path, monkeypatch):
    root = str(tmp_path)
    a, judged_a, b, judged_b = _two_judged(root, "se", monkeypatch)
    assert _guard(root, "se", b) is None
    path = os.path.join(judged_b, RECORD)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n")
    assert "has changed since source run" in _guard(root, "se", b)
    # The judgment itself still verifies, in an engine that knows no stamp too.
    from steerlab_server.experiment import judgment_evidence
    assert judgment_evidence.find_judgment_run("se", os.path.basename(b), root)[0] == judged_b


# --- H1: a condition a person declared -------------------------------------------


@pytest.mark.parametrize("reasoning", [True, False], ids=["reasoning", "not reasoning"])
@pytest.mark.parametrize("alpha", [0.2, 0.6], ids=["the winner's strength", "another"])
def test_a_successful_sweep_keeps_a_condition_a_person_declared(
        tmp_path, monkeypatch, capsys, reasoning, alpha):
    from steerlab_server import cli
    root = str(tmp_path)
    _study(root, "hd")
    if not reasoning:
        d = es.load_raw("hd", root)
        d["reasoningEffort"] = "off"
        d.pop("reasoningMaxTokens", None)
        es.save_raw(d, root)
    _declare_own(root, "hd", 2, alpha)
    draft = _draft_bytes(root, "hd")
    logs: list[str] = []
    ran: list[str] = []

    def sweep(name, root, *_, **__):
        ran.append(_continue(root, name, None, monkeypatch, steered=ANSWERED, logs=logs))
        return ran[0]

    real = tasks.sweep
    with monkeypatch.context() as patched:
        patched.setattr(tasks, "sweep", lambda *a, **k: (
            real(*a, **k) if "model_provider" in k else sweep(*a, **k)))
        monkeypatch.setenv("STEERLAB_ROOT", root)
        assert cli.main(["experiment", "sweep", "hd", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    [run_dir] = ran
    assert _draft_bytes(root, "hd") == draft
    assert _json(run_dir, "recommendations.json")["fear"]["winningCell"] \
        == {"layer": 2, "alpha": 0.2}
    [line] = [line for line in logs if "fear-recommended" in line]
    assert line.startswith(
        f"⚠︎ the draft kept your own condition 'fear-recommended' (L2 α{alpha:g}), which "
        "a person declared. This sweep's winner for 'fear' is L2 α0.2;")
    assert result["draftNotes"] == [line]
    # The sweep changed nothing, so promoting from it by name succeeds.
    out = _promote(root, "hd", run_dir)
    assert out["variant"]["promotion"]["promotedBy"] == "criterion"
    assert out["variant"]["promotion"]["sweepRun"] == os.path.basename(run_dir)


def test_the_commands_a_kept_condition_names_take_the_winner(tmp_path, monkeypatch, capsys):
    """Both printed commands, run as printed: the promotion, and then the
    declaration, on this package's own two command lines."""
    from steerlab_server import cli, client_cli
    root = str(tmp_path)
    _study(root, "hc")
    _declare_own(root, "hc", 2, 0.6)
    run_dir = _continue(root, "hc", None, monkeypatch, steered=ANSWERED)
    [note] = held.draft_notes("hc", _json(run_dir, "recommendations.json"),
                              os.path.basename(run_dir), root)
    commands = _printed_commands(note)
    [promote] = [w for p, w in commands if p == "steerlab-server"]
    [declare] = [w for p, w in commands if p == "steerlab"]
    monkeypatch.setenv("STEERLAB_ROOT", root)
    monkeypatch.setenv(client_cli.WORKSPACE_ENV, root)
    assert cli.main([*promote, "--json"]) == 0
    monkeypatch.delenv("STEERLAB_ROOT")
    assert client_cli.main([*declare, "--json"]) == 0
    capsys.readouterr()
    assert _conditions(root, "hc")["fear-recommended"]["slots"] == [
        {"concept": "fear", "layer": 2, "alpha": 0.2}]


def test_a_deferred_completion_keeps_a_condition_a_person_declared(tmp_path, monkeypatch):
    root = str(tmp_path)
    _deferred_study(root, "dd", monkeypatch)
    _declare_own(root, "dd", 2, 0.6)
    run_dir = _emit(root, "dd", monkeypatch)
    draft = _draft_bytes(root, "dd")
    logs: list[str] = []
    judged = _complete(root, "dd", run_dir, logs)
    assert _draft_bytes(root, "dd") == draft
    assert not os.path.exists(os.path.join(judged, RECORD))
    assert len([line for line in logs if "the draft kept your own condition" in line]) == 1
    # Removed since: the judgment never settled on writing here, so a repeat
    # does not either.
    es.remove_condition("dd", "fear-recommended", root)
    _complete(root, "dd", run_dir)
    assert "fear-recommended" not in _conditions(root, "dd")


def _runs(root, tmp_path, monkeypatch, capsys, note):
    """Every command ``note`` prints, run as printed on this package's own two
    command lines, each on its own copy of the workspace: the verbs that ran.
    A sweep needs a model, so its command is only parsed."""
    from steerlab_server import cli, client_cli
    verbs = []
    for index, (program, words) in enumerate(_printed_commands(note)):
        _check_runs_as_printed(program, words)
        if words[1] == "sweep":
            continue
        copy = str(tmp_path / f"copy-{index}")
        shutil.copytree(root, copy)
        monkeypatch.delenv("STEERLAB_ROOT", raising=False)
        monkeypatch.setenv(client_cli.WORKSPACE_ENV, copy)
        main = client_cli.main
        if program == "steerlab-server":
            monkeypatch.setenv("STEERLAB_ROOT", copy)
            main = cli.main
        capsys.readouterr()
        code = main([*words, "--json"])
        assert code in (0, None), (program, words, capsys.readouterr().out[-900:])
        verbs.append(words[1])
    return verbs


@pytest.mark.parametrize("case, offered", [
    ("declared before the sweep", ["declare-condition", "promote"]),
    ("declared while the sweep ran", ["declare-condition"]),
    ("an older completion repeated", ["declare-condition"]),
    ("the predecessor removed before the draft was written",
     ["declare-condition", "promote"]),
    ("a held completion repeated", ["declare-condition"]),
])
def test_every_printed_command_works_where_it_is_printed(
        tmp_path, monkeypatch, capsys, released_engine, case, offered):
    root = str(tmp_path / "w")
    os.makedirs(root)
    logs: list[str] = []
    key = "is left as it is"
    if case.startswith("declared"):
        key = "the draft kept your own condition"
        _study(root, "pc")
        if case == "declared before the sweep":
            _declare_own(root, "pc", 2, 0.6)
        else:
            from steerlab_server.experiment import sweep_selection
            real, declared = sweep_selection.select_cell, []

            def select(*args, **kwargs):
                if not declared:
                    declared.append(True)
                    _declare_own(root, "pc", 2, 0.6)
                return real(*args, **kwargs)

            monkeypatch.setattr(sweep_selection, "select_cell", select)
        _continue(root, "pc", None, monkeypatch, steered=ANSWERED, logs=logs)
    elif case == "an older completion repeated":
        a, *_ = _two_judged(root, "pc", monkeypatch)
        _complete(root, "pc", a, logs)
    elif case == "a held completion repeated":
        key = "was not written into the draft as condition"
        _deferred_study(root, "pc", monkeypatch)
        a = _earlier_sweep(released_engine, root, "pc", steered=[ANSWERED])
        _complete(root, "pc", a)
        _complete(root, "pc", _emit(root, "pc", monkeypatch))
        _complete(root, "pc", a, logs)
    else:
        _deferred_study(root, "pc", monkeypatch)
        _complete(root, "pc", _emit(root, "pc", monkeypatch))
        b = _emit(root, "pc", monkeypatch)
        with monkeypatch.context() as patched:
            def full(*args, **kwargs):
                raise OSError("disk full")
            patched.setattr(es, "save_raw", full)
            _complete(root, "pc", b)
        es.remove_condition("pc", "fear-recommended", root)
        _complete(root, "pc", b, logs)
    [note] = [line for line in logs if key in line]
    # The declaration is printed for both command lines.
    assert set(_runs(root, tmp_path, monkeypatch, capsys, note)) == set(offered)


# --- what a printed by-hand promotion produces ---------------------------------------


def _by_hand_words(text):
    """The one by-hand promotion ``text`` prints, as the engine's words."""
    [words] = [w for p, w in _printed_commands(text)
               if p == "steerlab-server" and w[1] == "promote" and "--cell" in w]
    return words


def _minted(root, words, monkeypatch, capsys):
    """The agent a printed promotion mints, run as printed on the engine's
    command line."""
    from steerlab_server import cli
    monkeypatch.setenv("STEERLAB_ROOT", root)
    capsys.readouterr()
    code = cli.main([*words, "--json"])
    out = capsys.readouterr().out
    assert code in (0, None), out[-900:]
    path = json.loads(out)["result"]["artifact"]
    with open(os.path.join(root, path), encoding="utf-8") as handle:
        return json.load(handle)


def _is_of_the_held_sweep(root, agent, held_run, judged=None):
    """The agent's record is the held sweep's: its run, its judgment, its
    metrics, the mark and its note, the drift its cells ran under, and the
    level they thought at (the earlier engine's switch, not the study's)."""
    record = agent["promotion"]
    assert record["sweepRun"] == os.path.basename(held_run)
    assert record.get("judgmentRun") == (os.path.basename(judged) if judged else None)
    block = _json(judged or held_run, "recommendations.json")["fear"]
    assert record["metrics"] == block["metrics"]
    assert record["promotedBy"] == "manualOverride"
    assert record[sel.SCORED_BEFORE_RULES_KEY] is True
    assert record[sel.SCORED_BEFORE_RULES_NOTE_KEY] \
        == sel.SCORED_BEFORE_RULES_CERTIFICATE_NOTE
    assert record["generationDriftAtContinuation"]
    assert es.load_raw(record["experiment"], root)["reasoningEffort"] == "low"
    assert agent["reasoningEffort"] == "xhigh"


@pytest.mark.parametrize("case", [
    "an inline sweep", "an inline sweep over an earlier winner",
    "a completion", "a completion over an earlier winner",
    "a completion repeated", "a completion over an earlier winner repeated"])
def test_a_printed_promotion_by_hand_records_the_held_sweep(
        tmp_path, monkeypatch, capsys, released_engine, case):
    """The command a held sweep prints cites that sweep, whatever condition
    stands in the draft."""
    root = str(tmp_path)
    logs: list[str] = []
    judged = None
    if "inline" in case:
        if "earlier" in case:
            run_dir, logs = _held_after_an_earlier_winner(
                root, monkeypatch, released_engine, name="bh")
        else:
            _judged(root, "bh")
            run_dir = _earlier_sweep(released_engine, root, "bh", steered=[PRIZE],
                                     park_after=4, prize_judge=True)
            _continue(root, "bh", run_dir, monkeypatch, steered=PRIZE, prize_judge=True,
                      logs=logs)
    else:
        _deferred_study(root, "bh", monkeypatch)
        if "earlier" in case:
            _complete(root, "bh", _emit(root, "bh", monkeypatch))
        run_dir = _earlier_sweep(released_engine, root, "bh", steered=[ANSWERED])
        judged = _complete(root, "bh", run_dir, logs)
        if "repeated" in case:
            logs.clear()
            assert _complete(root, "bh", run_dir, logs) == judged
    standing = _conditions(root, "bh").get("fear-recommended")
    assert (standing is not None) is ("earlier" in case)
    [note] = [line for line in logs if "was not written into the draft as condition" in line]
    words = _by_hand_words(note)
    agent = _minted(root, words, monkeypatch, capsys)
    _is_of_the_held_sweep(root, agent, run_dir, judged)
    assert words[words.index("--sweep-run") + 1] == os.path.basename(run_dir)


@pytest.mark.parametrize("case", ["a later sweep's condition stands",
                                  "a condition declared while the sweep ran"])
def test_a_held_sweep_that_cannot_be_promoted_says_why(
        tmp_path, monkeypatch, released_engine, case):
    root = str(tmp_path)
    logs: list[str] = []
    if case.startswith("a later"):
        _deferred_study(root, "np", monkeypatch)
        run_dir = _earlier_sweep(released_engine, root, "np", steered=[ANSWERED])
        _complete(root, "np", run_dir)
        _complete(root, "np", _emit(root, "np", monkeypatch))
        _complete(root, "np", run_dir, logs)
    else:
        _judged(root, "np")
        run_dir = _earlier_sweep(released_engine, root, "np", steered=[PRIZE],
                                 park_after=4, prize_judge=True)
        real, declared = sel.select_cell, []

        def select(*args, **kwargs):
            if not declared:
                declared.append(True)
                _declare_own(root, "np", 2, 0.6)
            return real(*args, **kwargs)

        monkeypatch.setattr(sel, "select_cell", select)
        _continue(root, "np", run_dir, monkeypatch, steered=PRIZE, prize_judge=True,
                  logs=logs)
    [note] = [line for line in logs if "was not written into the draft as condition" in line]
    assert (f"Promoting it from sweep run '{os.path.basename(run_dir)}' would be refused: "
            "the draft as it is now does not match the study that sweep ran on") in note
    assert {w[1] for _, w in _printed_commands(note)} == {"declare-condition", "sweep"}
    # And it would be.
    with pytest.raises(promote_mod.PromoteError, match="has changed since source run"):
        _promote(root, "np", run_dir, cell=(2, 0.2), override_reason="read by hand")


#: Complete a deferred sweep with an earlier engine, in its own process.
COMPLETE_THERE = r"""
import json, sys
package, root, name, run, rows = sys.argv[1:6]
sys.path.insert(0, package)
import steerlab_server
assert steerlab_server.__file__.startswith(package), steerlab_server.__file__
from steerlab_server.experiment import tasks
with open(rows, encoding="utf-8") as handle:
    judgments = json.load(handle)
try:
    tasks.complete_sweep_judgment(name, run, judgments, root, log=lambda *_: None)
    print("completed")
except Exception as error:
    print("raised", error)
"""


def _complete_there(engine, root, name, run_dir):
    rows = os.path.join(root, "rows.json")
    with open(rows, "w", encoding="utf-8") as handle:
        json.dump(_judgments_from_map(run_dir), handle)
    done = subprocess.run([sys.executable, "-I", "-c", COMPLETE_THERE, engine[0], root,
                           name, os.path.basename(run_dir), rows],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.split()[0]


@pytest.mark.parametrize("deferred", [False, True], ids=["inline", "deferred"])
def test_the_freeze_and_verify_promotions_record_the_condition_s_own_sweep(
        tmp_path, monkeypatch, capsys, released_engine, deferred):
    """The by-hand command of the freeze refusal and of both ``verify``
    advisories names no run and needs none: the held condition it is printed
    for names its sweep, and promotion reads that condition, also after a
    later sweep that selected no cell."""
    from steerlab_server import cli, client_cli
    root = str(tmp_path / "w")
    os.makedirs(root)
    judged = None
    if deferred:
        _deferred_study(root, "fv", monkeypatch)
        run_dir = _earlier_sweep(released_engine, root, "fv", steered=[ANSWERED])
        assert _complete_there(released_engine, root, "fv", run_dir) == "completed"
        _complete(root, "fv", _emit(root, "fv", monkeypatch), cell_winner="baseline")
        judged = os.path.join(root, "runs", _conditions(root, "fv")["fear-recommended"][
            "selection"]["judgmentRun"])
    else:
        _judged(root, "fv")
        run_dir = _earlier_sweep(released_engine, root, "fv", steered=[PRIZE],
                                 prize_judge=True)
        _continue(root, "fv", None, monkeypatch, steered=PLAIN, prize_judge=True)
    assert _conditions(root, "fv")["fear-recommended"]["selection"]["sweepRun"] \
        == os.path.basename(run_dir)
    texts = []
    for main, variable in ((client_cli.main, client_cli.WORKSPACE_ENV),
                           (cli.main, "STEERLAB_ROOT")):
        monkeypatch.delenv("STEERLAB_ROOT", raising=False)
        monkeypatch.setenv(variable, root)
        capsys.readouterr()
        assert main(["experiment", "verify", "fv", "--json"]) == 0
        texts += [a["detail"] for a in json.loads(capsys.readouterr().out)["advisories"]
                  if a["code"] == "sweepRecommendationHeld"]
    _validated(root, "fv")
    with pytest.raises(es.ExperimentStoreError) as refused:
        es.freeze("fv", root=root)
    texts.append(refused.value.repair_action)
    assert len(texts) == 3
    for index, text in enumerate(texts):
        copy = str(tmp_path / f"copy-{index}")
        shutil.copytree(root, copy)
        agent = _minted(copy, _by_hand_words(text), monkeypatch, capsys)
        _is_of_the_held_sweep(copy, agent, run_dir, judged)


def test_a_judgment_an_older_engine_sealed_without_a_record_is_explained(
        tmp_path, monkeypatch, released_engine):
    """Deferred sweeps A and B completed on the released engine, which sealed
    B's judgment and left A's condition in the draft. Completing B again here
    changes nothing, and gives the true reason."""
    root = str(tmp_path)
    _deferred_study(root, "ol", monkeypatch)
    d = es.load_raw("ol", root)
    d["reasoningEffort"] = "off"
    d.pop("reasoningMaxTokens", None)
    es.save_raw(d, root)
    a = _emit(root, "ol", monkeypatch)
    assert _complete_there(released_engine, root, "ol", a) == "completed"
    b = _emit(root, "ol", monkeypatch)
    assert _complete_there(released_engine, root, "ol", b) == "raised"
    draft = _draft_bytes(root, "ol")
    logs: list[str] = []
    _complete(root, "ol", b, logs)
    assert _draft_bytes(root, "ol") == draft
    [note] = [line for line in logs if "is left as it is" in line]
    assert note.startswith(
        "⚠︎ condition 'fear-recommended' is left as it is: the draft still holds L2 α0.2 "
        f"from sweep run '{os.path.basename(a)}', as it did when this sweep was judged, "
        "but that judgment has no usable record that it was to replace it (a judgment "
        "completed by an older engine has none). This sweep's winner for 'fear' is L2 α0.2")
    # Edited since, the draft is not what the judgment found, and that is said.
    d = es.load_raw("ol", root)
    d["conditions"][0]["slots"][0]["alpha"] = 0.6
    es.save_raw(d, root)
    logs.clear()
    _complete(root, "ol", b, logs)
    assert [line for line in logs if "which is not what this sweep's judgment found" in line]


@pytest.mark.parametrize("surface", ["engine", "client", "mac"])
def test_every_printed_command_parses(surface):
    standing = {"name": "fear-recommended",
                "slots": [{"concept": "fear", "layer": 2, "alpha": 0.6}]}
    draft = {"name": "cg", "status": "draft", "concepts": [{"name": "fear"}]}
    run = "20261001T000000000-exp-cg-sweep"
    with vocabulary.speaking_as(surface):
        texts = [
            held.own_condition_kept("cg", "fear", 2, 0.1234567, run, standing, True),
            held.changed_since_judged("cg", "fear", 2, 0.1234567, run, standing, True),
            held.changed_since_judged("cg", "fear", 2, 0.1234567, run, None, True),
            held.no_replacement_record("cg", "fear", 2, 0.1234567, run, standing, True),
            held.not_projected_line("cg", "fear", 2, 0.1234567, run, True),
        ]
        plain = [study_admission.nothing_to_run_advisory(draft),
                 study_admission.nothing_to_run_advisory({**draft, "status": "frozen"})]
    commands = [c for text in texts for c in _printed_commands(text)]
    assert {words[1] for _, words in commands} == {"declare-condition", "promote", "sweep"}
    for program, words in commands:
        _check_runs_as_printed(program, words)
        assert "0.1234567" in " ".join(words) or words[1] in ("promote", "sweep")
    verbs = set()
    for text in plain:
        # Placeholders a person fills in; the verb and its flags are real.
        filled = (text.replace("<arm>", "arm").replace("<concept>:<layer>:<alpha>", "fear:2:0.2")
                  .replace("norm|raw", "norm"))
        for program, words in _printed_commands(filled):
            verbs.add(words[1])
            _check_runs_as_printed(program, words)
    assert verbs == {"declare-condition", "duplicate"}


# --- H2: the epoch exception -------------------------------------------------------


def _forge(root, sweep_run, record, marker=None):
    """A folder that claims to be the judgment of ``sweep_run``: two files, no
    judgments, no packet pins, and no completion that verifies."""
    place = os.path.join(root, "runs", "20990101T000000000-forged")
    os.makedirs(place)
    for file, content in ((RECORD, record),
                          ("judgment-source.json", marker or {"sweepRun": sweep_run})):
        with open(os.path.join(place, file), "w", encoding="utf-8") as handle:
            json.dump(content, handle)
    return place


def test_a_forged_judgment_beside_a_sweep_counts_for_nothing(tmp_path, monkeypatch):
    root = str(tmp_path)
    _, second = _swept_twice(root, monkeypatch)
    record = _json(second, RECORD)
    os.remove(os.path.join(second, RECORD))
    _forge(root, os.path.basename(second), record)
    with pytest.raises(promote_mod.PromoteError, match="has changed since source run"):
        _promote(root, "rs", second)


def test_a_generation_run_never_gets_the_exception(tmp_path, monkeypatch):
    """The reviewer's second case: an executed condition is removed from the
    draft, and a record beside (and in) the generation run says it was
    replaced. ``analyze`` still refuses the run."""
    root = str(tmp_path)
    _swept_twice(root, monkeypatch)
    _pin_task_prompts(root, "rs")
    run_dir, _, _ = _run(root, "rs", monkeypatch)
    [executed] = es.load_raw("rs", root)["conditions"]
    es.remove_condition("rs", "fear-recommended", root)
    run = os.path.basename(run_dir)
    record = {"sweepRun": run, "replaced": [{
        "condition": "fear-recommended", "sweepRun": executed["selection"]["sweepRun"],
        "conditionSha256": run_epoch.condition_sha256(executed)}]}
    _forge(root, run, record)
    with open(os.path.join(run_dir, RECORD), "w", encoding="utf-8") as handle:
        json.dump(record, handle)
    with pytest.raises(lifecycle_gates.LifecycleError, match="has changed since source run"):
        study_admission.require_source_epoch(
            "analyze", "rs", Manifest.load("rs", root), run_dir,
            allow_unverified_epoch=False)


@pytest.mark.parametrize("content", ["f" * 64, None, 42], ids=["another", "absent", "a number"])
def test_a_record_that_names_other_content_counts_for_nothing(tmp_path, monkeypatch, content):
    root = str(tmp_path)
    _, second = _swept_twice(root, monkeypatch)
    record = _json(second, RECORD)
    record["replaced"][0]["conditionSha256"] = content
    if content is None:
        del record["replaced"][0]["conditionSha256"]
    with open(os.path.join(second, RECORD), "w", encoding="utf-8") as handle:
        json.dump(record, handle)
    with pytest.raises(promote_mod.PromoteError, match="has changed since source run"):
        _promote(root, "rs", second)


@pytest.mark.parametrize("listed", [42, "x", {"condition": "fear-recommended"}, None, True,
                                    [1, None, "x", []],
                                    [{"condition": 1, "sweepRun": [], "conditionSha256": {}}]])
def test_a_malformed_record_is_ignored_and_raises_nothing(tmp_path, monkeypatch, listed):
    root = str(tmp_path)
    _, second = _swept_twice(root, monkeypatch)
    with open(os.path.join(second, RECORD), "w", encoding="utf-8") as handle:
        json.dump({"sweepRun": os.path.basename(second), "replaced": listed,
                   "withdrawn": listed}, handle)
    with pytest.raises(promote_mod.PromoteError, match="has changed since source run"):
        _promote(root, "rs", second)


# --- N2: an earlier winner still stands ------------------------------------------------


def _freeze_notes(root, name, capsys):
    capsys.readouterr()
    es.freeze(name, root=root)
    return [line for line in capsys.readouterr().err.splitlines() if " advisory: " in line]


def test_a_sweep_with_no_winner_names_the_earlier_choice(tmp_path, monkeypatch, capsys):
    root = str(tmp_path)
    _judged(root, "nw")
    first = _continue(root, "nw", None, monkeypatch, steered="<think>x</think>PRIZE 2",
                      prize_judge=True)
    draft = _draft_bytes(root, "nw")
    logs: list[str] = []
    # Every pair ties: no cell beats the baseline.
    second = _continue(root, "nw", None, monkeypatch, steered=PLAIN, prize_judge=True,
                       logs=logs)
    assert isinstance(_json(second, "recommendations.json")["fear"], str)
    assert _draft_bytes(root, "nw") == draft
    sentence = (
        f"sweep run '{os.path.basename(second)}' gave the draft nothing for 'fear' (it "
        "selected no cell), so condition 'fear-recommended' (L2 α0.2) from an earlier "
        f"sweep, run '{os.path.basename(first)}', is still in the draft, and is still the "
        "choice a freeze would use")
    assert [line for line in logs if "fear-recommended" in line] == ["⚠︎ " + sentence]
    # The freeze says the same, and freezes.
    _validated(root, "nw")
    assert [line for line in _freeze_notes(root, "nw", capsys) if sentence in line]


def test_the_freeze_review_names_an_earlier_choice_after_a_held_sweep(
        tmp_path, monkeypatch, released_engine):
    root = str(tmp_path)
    run_dir, logs = _held_after_an_earlier_winner(root, monkeypatch, released_engine)
    [line] = [line for line in logs if "still the choice a freeze would use" in line]
    assert line in es.freeze_advisories(es.load_raw("st", root), root)


def test_a_deferred_completion_with_no_winner_names_the_earlier_choice(
        tmp_path, monkeypatch):
    root = str(tmp_path)
    _deferred_study(root, "dn", monkeypatch)
    a = _emit(root, "dn", monkeypatch)
    _complete(root, "dn", a)
    b = _emit(root, "dn", monkeypatch)
    # Awaiting its judgment, the sweep has decided nothing, and says nothing.
    assert held.draft_notes("dn", _json(b, "recommendations.json"),
                            os.path.basename(b), root) == []
    assert held.earlier_choice_advisories(es.load_raw("dn", root), root) == []
    draft = _draft_bytes(root, "dn")
    logs: list[str] = []
    _complete(root, "dn", b, logs, cell_winner="baseline")
    assert _draft_bytes(root, "dn") == draft
    [line] = [line for line in logs if "still the choice a freeze would use" in line]
    assert f"from an earlier sweep, run '{os.path.basename(a)}'" in line
    assert held.earlier_choice_advisories(es.load_raw("dn", root), root) == [line]


# --- N3: a draft with nothing to run ------------------------------------------------------


def test_a_draft_with_nothing_to_run_freezes_and_is_explained(
        tmp_path, monkeypatch, capsys):
    from steerlab_server import cli, client_cli
    root = str(tmp_path)
    _study(root, "em")
    _thinking(root, "em")
    _pin_task_prompts(root, "em")
    _validated(root, "em")
    monkeypatch.delenv("STEERLAB_ROOT", raising=False)
    monkeypatch.setenv(client_cli.WORKSPACE_ENV, root)
    capsys.readouterr()
    assert client_cli.main(["experiment", "verify", "em", "--json"]) == 0
    client = json.loads(capsys.readouterr().out)
    monkeypatch.setenv("STEERLAB_ROOT", root)
    assert cli.main(["experiment", "verify", "em", "--json"]) == 0
    engine = json.loads(capsys.readouterr().out)
    # Every draft is here before its sweep, so `verify` stays quiet.
    for document in (client, engine):
        assert "its run is refused" not in json.dumps(document)
    # The run's own explanation, word for word.
    with pytest.raises(lifecycle_gates.LifecycleError) as refused:
        tasks.run("em", os.path.join(root, TASK_PROMPTS), root, log=lambda *_: None)
    notes = _freeze_notes(root, "em", capsys)
    assert es.load_raw("em", root)["status"] == "frozen"
    [note] = [line for line in notes if str(refused.value) in line]
    assert "this draft can be frozen, but its run is refused" in note
    assert "experiment declare-condition em <arm>" in note


def test_a_draft_with_a_condition_has_nothing_to_explain(tmp_path):
    root = str(tmp_path)
    _study(root, "ok")
    _declare_own(root, "ok", 2, 0.2)
    assert study_admission.nothing_to_run_advisory(es.load_raw("ok", root)) is None
