"""A sweep with two accepted judgments that disagree is used by nothing
automatically (eleventh review, B4).

A writer stopped for longer than its claim lasts can seal a second judgment
folder after another writer sealed the first. Every reader used to take the
first in name order, and a draft kept whichever recommendation was written last,
so "Freeze succeeded without force, and execution ran the baseline and layer 2
at strength 0.2" though the accepted judgment said no cell won. Publication is
as it was; every reader now notices, and a person chooses. Two that agree count
as the earliest, and a note says so.

Scripted outputs only; no model is loaded.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import time

import pytest

from steerlab_server import cli, client_cli
from steerlab_server.experiment import completion_claims as claims
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import held_sweep_conditions as held
from steerlab_server.experiment import recipe_since_sweep, sweep_evidence
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment.manifest import Manifest

from test_a_held_sweep_recommendation_is_not_used_automatically import (
    _conditions, _pin_task_prompts, _run, _thinking, _validated)
from test_a_judged_deferred_sweep_is_promoted import (
    ROUTES, _agents, _complete, _deferred_study, _emit, _json, _parses, _route)
from test_a_sweep_from_before_the_answer_rules import _fresh_memo  # noqa: F401

NAME = "tw"
NONE = "no cell beat the baseline judgeScore"
EARLY, LATE = "20200101T000000000", "20991231T000000000"


def _study(root, monkeypatch):
    """A study that freezes and runs, with a deferred sweep emitted."""
    _deferred_study(root, NAME, monkeypatch)
    _thinking(root, NAME)
    _pin_task_prompts(root, NAME)
    return _emit(root, NAME, monkeypatch)


def _second(root, judgment_dir, stamp, entry):
    """Another sealed judgment folder of the same sweep, as the completion
    writes one, that says ``entry`` of the concept."""
    run = f"{stamp}-exp-{NAME}-sweep-judgment"
    place = os.path.join(root, "runs", run)
    shutil.copytree(judgment_dir, place)
    if isinstance(entry, dict):
        entry = {**entry, "judgmentRun": run}
    body = json.dumps({"fear": entry}, indent=2, sort_keys=True).encode()
    with open(os.path.join(place, "recommendations.json"), "wb") as handle:
        handle.write(body)
    marker = _json(place, "judgment-source.json")
    marker["recommendationsSha256"] = hashlib.sha256(body).hexdigest()
    with open(os.path.join(place, "judgment-source.json"), "w", encoding="utf-8") as handle:
        json.dump(marker, handle)
    return run


#: What the second folder says, given the first one's block.
OTHERS = {
    "no cell won": lambda block: NONE,
    "another cell": lambda block: {**block, "winningCell": {"layer": 3, "alpha": 0.2}},
    "other scores": lambda block: {**block, "metrics": {**block["metrics"],
                                                        "judgeScore": 0.625}},
}


def _two(root, monkeypatch, other, stamp):
    """``(sweep folder, the projected judgment's run, the other's run)``. The
    draft holds the first judgment's winner."""
    run_dir = _study(root, monkeypatch)
    judged = _complete(root, NAME, run_dir)
    block = _json(judged, "recommendations.json")["fear"]
    second = _second(root, judged, stamp,
                     OTHERS[other](block) if other else block)
    assert "fear-recommended" in _conditions(root, NAME)
    return run_dir, os.path.basename(judged), second


def _sealed(root):
    """The sealed judgment runs, in name order."""
    runs = os.path.join(root, "runs")
    return sorted(run for run in os.listdir(runs)
                  if os.path.isfile(os.path.join(runs, run, "judgment-source.json")))


def _tree(root):
    """Every file under runs/, with its bytes."""
    found = {}
    for place, _, names in os.walk(os.path.join(root, "runs")):
        for name in names:
            path = os.path.join(place, name)
            with open(path, "rb") as handle:
                found[os.path.relpath(path, root)] = handle.read()
    return found


def _promotions(text):
    return re.findall(r'steerlab-server experiment promote .*?--reason "<[^>]*>"', text)


def _declarations(text):
    return re.findall(r"steerlab experiment declare-condition .*?--alpha-units norm", text)


both_orders = pytest.mark.parametrize("stamp", [EARLY, LATE],
                                      ids=["sealed second, named first", "named second"])
every_difference = pytest.mark.parametrize("other", sorted(OTHERS))


# --- promotion --------------------------------------------------------------------


def test_the_app_is_told_the_choices_with_the_reason(tmp_path, monkeypatch):
    """The app promotes through the HTTP route and shows the refusal's text.
    It carried the reason and none of the choices."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from steerlab_server.api.routes import ServiceState, build_router

    root = str(tmp_path)
    monkeypatch.setenv("STEERLAB_ROOT", root)
    _two(root, monkeypatch, "another cell", LATE)
    with pytest.raises(promote_mod.PromoteError) as refused:
        promote_mod.promote(NAME, "fear", root=root, log=lambda *_: None)
    assert "--cell" in refused.value.repair_action
    app = FastAPI()
    app.include_router(build_router(ServiceState()))
    answer = TestClient(app).post(f"/api/experiment/{NAME}/promote", json={"concept": "fear"})
    assert answer.status_code == 400
    assert answer.json()["detail"] == f"{refused.value}. {refused.value.repair_action}"


@both_orders
@every_difference
@pytest.mark.parametrize("route", ROUTES)
def test_the_criterion_promotes_from_neither(tmp_path, monkeypatch, route, other, stamp):
    root = str(tmp_path)
    run_dir, judged, second = _two(root, monkeypatch, other, stamp)
    before = _tree(root)
    with pytest.raises(promote_mod.PromoteError) as refused:
        _route(route, NAME, run_dir, root)
    assert refused.value.gate == "promotionEvidence"
    text = str(refused.value)
    assert "2 accepted judgments, and they disagree" in text
    for run in (judged, second):
        assert f"judgment run '{run}' says for 'fear': " in text
    assert {"no cell won": f"no cell won ({NONE})", "another cell": "L3 α0.2 (judgeScore",
            "other scores": "(judgeScore 0.625)"}[other] in text
    assert _tree(root) == before
    # Every by-hand command it prints runs as printed.
    printed = _promotions(refused.value.repair_action)
    assert len(printed) == (2 if other == "another cell" else 1)
    for number, command in enumerate(printed):
        argv = _parses(command)
        assert ("--sweep-run" in argv) is (route == "pinned")
        assert cli.main(shlex.split(command)[1:]
                        + ["--agent-name", f"mine-{number}", "--root", root]) in (0, None)
    agents = [_json(os.path.join(root, "runs", entry), name)
              for entry in _agents(root)
              for name in os.listdir(os.path.join(root, "runs", entry))
              if name.endswith(".json")]
    promotions = [a["promotion"] for a in agents if isinstance(a.get("promotion"), dict)]
    assert len(promotions) == len(printed)
    for promotion in promotions:
        assert promotion["promotedBy"] == "manualOverride"
        assert promotion["selectionOutcome"].startswith("conflicting judgments: ")
        assert judged in promotion["selectionOutcome"] and second in promotion["selectionOutcome"]
        assert "metrics" not in promotion and "judgmentRun" not in promotion


@both_orders
@pytest.mark.parametrize("route", ROUTES)
def test_by_hand_says_the_judgments_disagree(tmp_path, monkeypatch, route, stamp):
    root = str(tmp_path)
    run_dir, judged, second = _two(root, monkeypatch, "no cell won", stamp)
    out = _route(route, NAME, run_dir, root, cell=(2, 0.4), override_reason="read the grid")
    [note] = [n for n in out["notes"] if "accepted judgments" in n]
    assert "they disagree" in note and judged in note and second in note


@both_orders
def test_two_that_agree_are_promoted_from_the_earliest(tmp_path, monkeypatch, stamp):
    root = str(tmp_path)
    run_dir, judged, second = _two(root, monkeypatch, None, stamp)
    first = min(judged, second)
    for route in ROUTES:
        out = _route(route, NAME, run_dir, root)
        assert out["variant"]["promotion"]["promotedBy"] == "criterion"
        assert out["variant"]["promotion"]["judgmentRun"] == first
        assert (f"sweep run '{os.path.basename(run_dir)}' has 2 accepted judgments, and they "
                f"agree: '{first}', '{max(judged, second)}'. The earliest, '{first}', is the "
                "one used") in out["notes"]


# --- freeze, and the run ------------------------------------------------------------


@both_orders
@every_difference
def test_a_study_does_not_freeze_on_either(tmp_path, monkeypatch, other, stamp):
    """The reviewer's outcome, which must not happen: a freeze without force,
    and a run of the draft's cell."""
    root = str(tmp_path)
    _two(root, monkeypatch, other, stamp)
    _validated(root, NAME)
    with pytest.raises(es.ExperimentStoreError) as refused:
        es.freeze(NAME, root=root)
    assert refused.value.gates == ("selectionEvidence",)
    forced = es.freeze(NAME, root=root, force=True)
    assert forced["freezeForced"] and "selectionEvidence" in json.dumps(forced)


@both_orders
@every_difference
def test_freeze_refuses_and_a_draft_run_says_so(tmp_path, monkeypatch, other, stamp):
    root = str(tmp_path)
    run_dir, judged, second = _two(root, monkeypatch, other, stamp)
    _validated(root, NAME)
    # The draft may still explore with it: said, not refused.
    logs = []
    from steerlab_server.experiment import tasks
    real = tasks.run
    monkeypatch.setattr(tasks, "run", lambda *args, log=None, **kwargs: real(
        *args, log=logs.append, **kwargs))
    _, records, _ = _run(root, NAME, monkeypatch)
    assert {r["condition"] for r in records} == {"baseline", "fear-recommended"}
    [said] = [line for line in logs if "accepted judgments" in line]
    assert "they disagree" in said and judged in said and second in said
    assert "This draft's run goes ahead with it" in said
    # Freeze does not use it.
    with pytest.raises(es.ExperimentStoreError) as refused:
        es.freeze(NAME, root=root)
    assert refused.value.gates == ("selectionEvidence",)
    assert judged in str(refused.value) and second in str(refused.value)
    assert "condition 'fear-recommended' is a sweep's recommendation" in str(refused.value)
    assert es.load_raw(NAME, root)["status"] == "draft"
    # The cell, declared as the researcher's own with the command it prints,
    # freezes without force and runs without the note.
    commands = _declarations(refused.value.repair_action)
    assert len(commands) == (2 if other == "another cell" else 1)
    for command in commands:
        assert client_cli.main(shlex.split(command)[1:] + ["--root", root]) in (0, None)
    _validated(root, NAME, stamp="20990102T000000000")
    frozen = es.freeze(NAME, root=root)
    assert frozen["status"] == "frozen" and "freezeForced" not in frozen
    logs.clear()
    _run(root, NAME, monkeypatch)
    assert not [line for line in logs if "accepted judgments" in line]


def test_every_cell_offered_by_hand_is_extracted_first_where_that_is_needed(
        tmp_path, monkeypatch):
    """The recipe changed too, and its new vector is not made yet: promoting
    either judgment's cell needs it."""
    root = str(tmp_path)
    _two(root, monkeypatch, "another cell", LATE)
    d = es.load_raw(NAME, root)
    [finding] = held.draft_findings(d, root)
    monkeypatch.setattr(recipe_since_sweep, "needs_extraction", lambda *args: True)
    ways = recipe_since_sweep._held_and_changed_choices(NAME, d, finding, finding, root)
    first = recipe_since_sweep._extract_first(NAME)
    assert len(_promotions(ways)) == 2
    assert ways.count(first + "steerlab-server experiment promote ") == 2


@both_orders
def test_two_that_agree_freeze_and_run_as_before(tmp_path, monkeypatch, stamp):
    root = str(tmp_path)
    _two(root, monkeypatch, None, stamp)
    _validated(root, NAME)
    frozen = es.freeze(NAME, root=root)
    assert frozen["status"] == "frozen" and "freezeForced" not in frozen
    _, records, _ = _run(root, NAME, monkeypatch)
    assert {r["condition"] for r in records} == {"baseline", "fear-recommended"}


def test_a_frozen_study_with_such_a_condition_still_runs(tmp_path, monkeypatch):
    """The second folder arrived after the freeze: a frozen study is never
    touched."""
    root = str(tmp_path)
    run_dir = _study(root, monkeypatch)
    judged = _complete(root, NAME, run_dir)
    _validated(root, NAME)
    es.freeze(NAME, root=root)
    _second(root, judged, EARLY, NONE)
    _, records, _ = _run(root, NAME, monkeypatch)
    assert {r["condition"] for r in records} == {"baseline", "fear-recommended"}


# --- completion ---------------------------------------------------------------------


@both_orders
@pytest.mark.parametrize("steered_wins", [True, False])
def test_completing_again_reports_the_conflict_and_writes_nothing(
        tmp_path, monkeypatch, steered_wins, stamp):
    """Whichever of the two the repeated answers are."""
    root = str(tmp_path)
    run_dir, judged, second = _two(root, monkeypatch, "no cell won", stamp)
    before, draft = _tree(root), es.load_raw(NAME, root)
    with pytest.raises(sweep_evidence.SweepCompletionConflict) as refused:
        _complete(root, NAME, run_dir, steered_wins=steered_wins)
    assert judged in str(refused.value) and second in str(refused.value)
    assert "Nothing was written from the answers given here" in str(refused.value)
    assert _tree(root) == before and es.load_raw(NAME, root) == draft
    repair = refused.value.repair_action
    [command] = _promotions(repair)
    assert _parses(command)[4:6] == ["--sweep-run", os.path.basename(run_dir)]
    assert cli.main(shlex.split(command)[1:] + ["--root", root]) in (0, None)
    [command] = _declarations(repair)
    assert client_cli.main(shlex.split(command)[1:] + ["--root", root]) in (0, None)
    assert "selection" not in _conditions(root, NAME)["fear-recommended"]


def test_the_command_line_reports_the_conflict(tmp_path, monkeypatch, capsys):
    from steerlab_server.experiment import paired_judge
    root = str(tmp_path)
    run_dir, judged, second = _two(root, monkeypatch, "no cell won", EARLY)
    rows = os.path.join(root, "rows.json")
    with open(rows, "w", encoding="utf-8") as handle:
        json.dump([{"packetID": pid, "judge": "opus-judge", "winner": "tie",
                    "model": paired_judge.DEFAULT_JUDGE_MODEL}
                   for pid in _json(run_dir, "judging-map.json")["packets"]], handle)
    before = _tree(root)
    capsys.readouterr()
    code = cli.main(["experiment", "complete-sweep-judgment", NAME, "--awaiting-run",
                     os.path.basename(run_dir), "--judgments", rows, "--root", root, "--json"])
    envelope = json.loads(capsys.readouterr().out)
    assert code != 0 and envelope["state"] != "ready"
    assert judged in envelope["message"] and second in envelope["message"]
    assert _promotions(envelope["error"]["repairAction"])
    assert _tree(root) == before


def _overtaken_while_sealing(root, run_dir, monkeypatch, *, first_wins, second_wins):
    """The reviewer's race, through the real completion: the second writer
    checked its claim, was stopped for longer than a claim lasts, and seals
    after another writer has completed the sweep. ``(the first judgment's run,
    the draft it left, what the second writer did)``."""
    real, told = claims.Claim.held, {}
    record = sweep_evidence._record_judgment_replacements

    def held_then_stopped(claim):
        assert real(claim)
        monkeypatch.setattr(claims.Claim, "held", real)
        then = time.time() - claims.STALE_SECONDS - 5
        os.utime(claim.path, (then, then))
        told["first"] = os.path.basename(
            _complete(root, NAME, run_dir, steered_wins=first_wins))
        told["draft"] = es.load_raw(NAME, root)
        return True

    def about_to_seal(*args):
        record(*args)
        monkeypatch.setattr(sweep_evidence, "_record_judgment_replacements", record)
        monkeypatch.setattr(claims.Claim, "held", held_then_stopped)

    monkeypatch.setattr(sweep_evidence, "_record_judgment_replacements", about_to_seal)
    return told, lambda: _complete(root, NAME, run_dir, steered_wins=second_wins)


@pytest.mark.parametrize("first_wins", [True, False])
def test_the_second_writer_to_seal_leaves_the_draft_alone(tmp_path, monkeypatch, first_wins):
    """Its folder is kept, its winner is not written into the draft, and the
    study does not freeze on either."""
    root = str(tmp_path)
    run_dir = _study(root, monkeypatch)
    told, second = _overtaken_while_sealing(
        root, run_dir, monkeypatch, first_wins=first_wins, second_wins=not first_wins)
    with pytest.raises(sweep_evidence.SweepCompletionConflict) as refused:
        second()
    accepted = _sealed(root)
    [mine] = set(accepted) - {told["first"]}
    assert len(accepted) == 2 and f"its own judgment is '{mine}'" in str(refused.value)
    assert es.load_raw(NAME, root) == told["draft"]
    assert ("fear-recommended" in _conditions(root, NAME)) is first_wins
    if first_wins:
        _validated(root, NAME)
        with pytest.raises(es.ExperimentStoreError) as frozen:
            es.freeze(NAME, root=root)
        assert frozen.value.gates == ("selectionEvidence",)


def test_the_second_writer_with_the_same_answers_is_the_same_judgment(tmp_path, monkeypatch):
    root = str(tmp_path)
    run_dir = _study(root, monkeypatch)
    told, second = _overtaken_while_sealing(
        root, run_dir, monkeypatch, first_wins=True, second_wins=True)
    used = second()
    accepted = _sealed(root)
    assert len(accepted) == 2 and told["first"] in accepted
    assert os.path.basename(used) == accepted[0]
    # The draft keeps what the first writer wrote; the certificate names the
    # earliest, whichever of the two agreeing folders the draft's block names.
    assert es.load_raw(NAME, root) == told["draft"]
    out = _route("no run named", NAME, run_dir, root)
    assert out["variant"]["promotion"]["judgmentRun"] == accepted[0]
    [note] = [n for n in sweep_evidence.judgment_draft_notes(
        NAME, used, os.path.basename(run_dir), root) if "accepted judgments" in n]
    assert "they agree" in note
    # And a repeat after that is the accepted judgment.
    assert _complete(root, NAME, run_dir) == used


# --- what is not a second judgment --------------------------------------------------


def test_a_folder_that_was_never_sealed_or_was_altered_is_no_second_judgment(
        tmp_path, monkeypatch):
    root = str(tmp_path)
    run_dir, judged, second = _two(root, monkeypatch, "no cell won", LATE)
    with open(os.path.join(root, "runs", second, "judgments.jsonl"), "a",
              encoding="utf-8") as handle:
        handle.write("{}\n")
    out = _route("pinned", NAME, run_dir, root)
    assert out["variant"]["promotion"]["judgmentRun"] == judged
    assert "notes" not in out
    assert held.draft_findings(Manifest.load(NAME, root).raw, root) == []
