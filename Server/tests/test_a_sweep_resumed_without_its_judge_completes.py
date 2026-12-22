"""A judged sweep that scored cells and was resumed with no judge credential
can be completed (eleventh review, B3).

It emitted packets for the unscored cells only, and completion then refused
with "no judgments for cell", whatever was answered. Each earlier cell now
brings its recorded score and the panel that gave it, or is judged again from
its retained replies; a concept with a cell that has neither gets no packet
and says why.

Scripted outputs and judges only; no model is loaded and nobody is contacted.
"""
from __future__ import annotations

import json
import os

import pytest

from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import paired_judge
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import sweep_baseline, sweep_evidence, sweep_handover
from steerlab_server.experiment import tasks

from test_a_resumed_judged_sweep_keeps_its_baseline import (
    PRIZE, YES, _attempt, _judge_study, _lines, _reply)
from test_a_sweep_from_before_the_answer_rules import _fresh_memo, _json  # noqa: F401

def _quiet(*_):
    return None


def _study(root, monkeypatch, *, margin=None, **kwargs):
    _judge_study(root, "d", **kwargs)
    d = es.load_raw("d", root)
    d["judges"] = [{"name": "opus-judge", "kind": "claude"}]
    if margin is not None:
        d["sweep"]["selection"]["controls"] = {"matchedNormRandomMargin": margin}
    es.save_raw(d, root)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("STEERLAB_JUDGE_KEY_FILE", os.path.join(root, "no-key"))


def _key(monkeypatch, there):
    if there:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-value")
    else:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def _handed_over(root, monkeypatch, park_after, *, between=None, **kwargs):
    """The sweep, parked with a credential and finished without one."""
    _key(monkeypatch, True)
    run_dir, _ = _attempt(root, "d", monkeypatch, park_after=park_after, **kwargs)
    if between is not None:
        between(run_dir)
    _key(monkeypatch, False)
    logs: list = []
    _attempt(root, "d", monkeypatch, run_dir=run_dir, logs=logs, **kwargs)
    return run_dir, logs


def _cells(run_dir, kind="cell", concept="fear"):
    return sorted(m["alpha"] for m in _json(run_dir, "judging-map.json")["packets"].values()
                  if m["kind"] == kind and m["concept"] == concept)


def _answers(run_dir):
    """Every packet, answered as the scripted inline judge answers: the
    steered side where it holds the prize, else a tie."""
    packets = {p["packetID"]: p for p in _lines(run_dir, "judging-packets.jsonl")}
    rows = []
    for pid in _json(run_dir, "judging-map.json")["packets"]:
        a, b = (PRIZE in packets[pid][side] for side in ("responseA", "responseB"))
        rows.append({"packetID": pid, "judge": "opus-judge",
                     "winner": "tie" if a == b else "A" if a else "B",
                     "model": paired_judge.DEFAULT_JUDGE_MODEL})
    return rows


def _complete(root, run_dir, rows=None):
    return tasks.complete_sweep_judgment(
        "d", os.path.basename(run_dir), _answers(run_dir) if rows is None else rows,
        root, log=_quiet)


def _straight(root, monkeypatch, **kwargs):
    """The same sweep, judged inline throughout: its recommendations."""
    _key(monkeypatch, True)
    run_dir, _ = _attempt(root, "d", monkeypatch, **kwargs)
    return _json(run_dir, "recommendations.json")


def _result(block):
    """What a selection says, whoever judged it."""
    if isinstance(block, str):
        return block
    found = {k: block.get(k) for k in ("winningCell", "metrics", "criterion", "control",
                                       "devPromptsHash", "devAnswers")}
    # A judged result writes out the model a blank entry stands for; an inline
    # one repeats the study's entry.
    found["criterion"] = {**found["criterion"], "objective": {
        k: v for k, v in found["criterion"]["objective"].items() if k != "judges"}}
    return found


def _edit_journal(run_dir, change):
    path = sweep_evidence.sweep_progress_path(run_dir)
    kept = [change(e) for e in _lines(run_dir, "sweep-progress.jsonl")]
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(e, sort_keys=True) + "\n" for e in kept if e)


def _forget_panel(run_dir):
    """The checkpoint as an earlier build left it."""
    _edit_journal(run_dir, lambda e: None if e["kind"] == sweep_handover.PANEL_KIND else e)


def _forget_replies(run_dir, alpha=0.2):
    records = [r for r in _lines(run_dir, "dev-generations.jsonl")
               if not (r["kind"] == "cell" and r["alpha"] == alpha)]
    with open(os.path.join(run_dir, "dev-generations.jsonl"), "w",
              encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, sort_keys=True) + "\n" for r in records)


@pytest.fixture
def roots(tmp_path):
    made = [tmp_path / "straight", tmp_path / "resumed"]
    for root in made:
        root.mkdir()
    return [str(root) for root in made]


# --- the reviewer's table ----------------------------------------------------------


@pytest.mark.parametrize("reasons", [False, True], ids=["plain", "reasoning"])
@pytest.mark.parametrize("park_after,inline,sent", [
    (1, [], [0.2, 0.4, 0.6]), (4, [0.2], [0.4, 0.6]), (6, [0.2, 0.4], [0.6])],
    ids=["none", "one", "two"])
def test_it_completes_as_one_continuous_sweep(
        roots, monkeypatch, park_after, inline, sent, reasons):
    straight, root = roots
    texts = dict(baseline=_reply(YES, reasons), steered=_reply(PRIZE, reasons))
    for where in roots:
        _study(where, monkeypatch, reasons=reasons)
    whole = _straight(straight, monkeypatch, **texts)["fear"]
    run_dir, _ = _handed_over(root, monkeypatch, park_after, **texts)
    assert _cells(run_dir) == sent
    judged = _complete(root, run_dir)
    block = _json(judged, "recommendations.json")["fear"]
    assert _result(block) == _result(whole)
    assert block["winningCell"]["alpha"] == 0.2
    assert [c["alpha"] for c in block.get("cellsJudgedBeforeResume", [])] == inline
    # Retrying the same answers changes nothing and makes no second judgment.
    before = es.load_raw("d", root)
    assert _complete(root, run_dir) == judged
    assert es.load_raw("d", root) == before
    [condition] = [c for c in before["conditions"] if c["name"] == "fear-recommended"]
    assert condition["selection"] == block
    # And its winner is promoted by the criterion, from the judged result.
    promotion = promote_mod.promote("d", "fear", root=root, log=_quiet)["variant"]["promotion"]
    assert promotion["promotedBy"] == "criterion"
    assert promotion["sweepRun"] == os.path.basename(run_dir)


def test_a_carried_score_that_loses_and_one_that_wins(roots, monkeypatch):
    """The carried score is ranked, not only accepted: 0.2 tied and a later
    cell won; then 0.2 won and the later cells tied."""
    for index, (first, rest, winner) in enumerate([(YES, PRIZE, 0.4), (PRIZE, YES, 0.2)]):
        root = os.path.join(roots[1], str(index))
        os.makedirs(root)
        _study(root, monkeypatch)
        _key(monkeypatch, True)
        run_dir, _ = _attempt(root, "d", monkeypatch, YES, steered=first, park_after=4)
        _key(monkeypatch, False)
        _attempt(root, "d", monkeypatch, YES, steered=rest, run_dir=run_dir)
        block = _json(_complete(root, run_dir), "recommendations.json")["fear"]
        assert block["winningCell"]["alpha"] == winner
        assert block["metrics"]["judgeScore"] == 1.0


def test_an_unanswered_packet_is_still_incomplete(roots, monkeypatch):
    root = roots[1]
    _study(root, monkeypatch)
    run_dir, _ = _handed_over(root, monkeypatch, 4, baseline=YES)
    with pytest.raises(ValueError, match=r"incomplete judgments: 1 of 2"):
        _complete(root, run_dir, _answers(run_dir)[:1])
    assert [r["run"] for r in tasks.list_awaiting_judgment("d", root)] == [
        os.path.basename(run_dir)]
    assert not [c for c in es.load_raw("d", root).get("conditions") or []
                if c["name"] == "fear-recommended"]


def test_a_carried_score_names_the_panel_the_packets_pin(roots, monkeypatch):
    root = roots[1]
    _study(root, monkeypatch)
    run_dir, _ = _handed_over(root, monkeypatch, 4, baseline=YES)
    manifest = _json(run_dir, "judging-manifest.json")
    [cell] = [c for c in _json(run_dir, "deferred-selection.json")["concepts"]["fear"]["cells"]
              if "judgedInline" in c]
    assert cell["alpha"] == 0.2
    assert cell["judgedInline"] == {"judgeScore": 1.0, "judges": manifest["judges"],
                                    "rubricHash": manifest["rubricHash"]}
    assert sweep_handover.carried_score(cell, "fear", manifest) == 1.0
    for changed in ({"judges": []}, {"rubricHash": "0" * 64}):
        with pytest.raises(ValueError, match="does not name the judge panel"):
            sweep_handover.carried_score(cell, "fear", {**manifest, **changed})
    for score in (None, "1.0", True):
        damaged = {**cell, "judgedInline": {**cell["judgedInline"], "judgeScore": score}}
        with pytest.raises(ValueError, match="does not name the judge panel"):
            sweep_handover.carried_score(damaged, "fear", manifest)


# --- controls ----------------------------------------------------------------------


@pytest.mark.parametrize("park_after,controls", [(4, [0.2, 0.4, 0.6]), (6, [0.2, 0.6])],
                         ids=["one", "two"])
def test_a_control_is_judged_for_every_cell_that_can_win(
        roots, monkeypatch, park_after, controls):
    """Of the cells judged before the pause, only the best can win the grid."""
    straight, root = roots
    for where in roots:
        _study(where, monkeypatch, margin=0.1)
    # The control writes the prize too, so it ties with its cell and fails.
    whole = _straight(straight, monkeypatch, baseline=YES)["fear"]
    run_dir, _ = _handed_over(root, monkeypatch, park_after, baseline=YES)
    assert _cells(run_dir, "control") == controls
    result = _json(_complete(root, run_dir), "recommendations.json")["fear"]
    assert isinstance(result, str) and result == whole
    # Judges who find the control no better than the baseline: it passes.
    other = os.path.join(root, "again")
    os.makedirs(other)
    _study(other, monkeypatch, margin=0.1)
    run_dir, _ = _handed_over(other, monkeypatch, park_after, baseline=YES)
    mapped = _json(run_dir, "judging-map.json")["packets"]
    rows = [{**r, "winner": "tie"} if mapped[r["packetID"]]["kind"] == "control" else r
            for r in _answers(run_dir)]
    block = _json(_complete(other, run_dir, rows), "recommendations.json")["fear"]
    assert block["winningCell"]["alpha"] == 0.2
    assert (block["control"]["metricValue"], block["metrics"]["judgeScore"]) == (0.5, 1.0)


# --- a score that cannot be carried -------------------------------------------------


@pytest.mark.parametrize("reasons", [False, True], ids=["plain", "reasoning"])
@pytest.mark.parametrize("how", ["not recorded", "another model", "another rubric"])
def test_another_panels_cells_are_judged_again_from_their_replies(
        roots, monkeypatch, how, reasons):
    straight, root = roots
    texts = dict(baseline=_reply(YES, reasons), steered=_reply(PRIZE, reasons))
    for where in roots:
        _study(where, monkeypatch, reasons=reasons)

    def between(run_dir):
        if how == "not recorded":
            return _forget_panel(run_dir)

        def change(entry):
            if entry["kind"] == sweep_handover.PANEL_KIND:
                if how == "another model":
                    entry["judges"][0]["model"] = "another-model"
                else:
                    entry["rubricHash"] = "0" * 64
            return entry
        _edit_journal(run_dir, change)

    whole = _straight(straight, monkeypatch, **texts)["fear"]
    run_dir, logs = _handed_over(root, monkeypatch, 6, between=between, **texts)
    assert _cells(run_dir) == [0.2, 0.4, 0.6]
    assert any("L2 α0.2 is judged from its retained replies" in line for line in logs)
    for packet in _lines(run_dir, "judging-packets.jsonl"):
        assert {packet["responseA"], packet["responseB"]} == {YES, PRIZE}
    block = _json(_complete(root, run_dir), "recommendations.json")["fear"]
    assert _result(block) == _result(whole)
    assert "cellsJudgedBeforeResume" not in block


@pytest.mark.parametrize("lost", ["missing", "capped", "another text"])
def test_a_cell_with_neither_stops_the_packets_and_is_named(roots, monkeypatch, lost):
    root = roots[1]
    _study(root, monkeypatch)

    def between(run_dir):
        _forget_panel(run_dir)
        if lost == "missing":
            return _forget_replies(run_dir)
        records = _lines(run_dir, "dev-generations.jsonl")
        for record in records:
            if record["kind"] == "cell":
                record.update({"truncated": True} if lost == "capped"
                              else {"text": "some other reply entirely"})
        with open(os.path.join(run_dir, "dev-generations.jsonl"), "w",
                  encoding="utf-8") as handle:
            handle.writelines(json.dumps(r, sort_keys=True) + "\n" for r in records)

    run_dir, _ = _handed_over(root, monkeypatch, 4, between=between, baseline=YES)
    reason = _json(run_dir, "recommendations.json")["fear"]
    assert reason == sweep_handover.unjudgeable_reason([(2, 0.2)])
    assert "1 of this concept's cell(s) (L2 α0.2)" in reason
    assert not os.path.exists(os.path.join(run_dir, "judging-packets.jsonl"))
    assert tasks.list_awaiting_judgment("d", root) == []
    # The job completed, and every row is there.
    rows, _ = sweep_evidence.load_sweep_progress(run_dir)
    assert [r["alpha"] for r in rows] == [0, 0.2, 0.4, 0.6]


def test_replies_that_are_lost_do_not_matter_where_the_score_counts(roots, monkeypatch):
    root = roots[1]
    _study(root, monkeypatch)
    run_dir, _ = _handed_over(root, monkeypatch, 4, between=_forget_replies, baseline=YES)
    block = _json(_complete(root, run_dir), "recommendations.json")["fear"]
    assert block["winningCell"]["alpha"] == 0.2


# --- more than one concept ------------------------------------------------------------


def _alphas(root):
    return {c["slots"][0]["concept"]: c["slots"][0]["alpha"]
            for c in es.load_raw("d", root).get("conditions") or []
            if c["name"].endswith("-recommended")}


def test_a_concept_selected_before_the_pause_waits_for_the_packets(roots, monkeypatch):
    """Writing it into the draft when the sweep ends would change the study
    the packets are bound to, and completion would refuse them all."""
    straight, root = roots
    for where in roots:
        _study(where, monkeypatch, concepts=("fear", "calm"))
    whole = _straight(straight, monkeypatch, baseline=YES)
    # Eight calls finish the first concept; the second has one cell by ten.
    run_dir, logs = _handed_over(root, monkeypatch, 10, baseline=YES)
    own = _json(run_dir, "recommendations.json")
    assert own["fear"]["winningCell"]["alpha"] == 0.2
    assert own["calm"].startswith("awaiting judgment")
    assert _cells(run_dir, concept="fear") == []
    assert _alphas(root) == {}
    assert any(line.startswith("selected without further judging: fear;") for line in logs)
    judged = _json(_complete(root, run_dir), "recommendations.json")
    assert judged["fear"] == own["fear"]
    assert _result(judged["calm"]) == _result(whole["calm"])
    assert _alphas(root) == {"fear": 0.2, "calm": 0.2}
    for concept in ("fear", "calm"):
        made = promote_mod.promote("d", concept, root=root, log=_quiet)["variant"]
        assert made["promotion"]["promotedBy"] == "criterion"


def test_nothing_left_to_judge_is_selected_at_once(roots, monkeypatch):
    """Parked after the last cell, before its concept was selected: every
    score is recorded, so no packet and no judging job is made up."""
    straight, root = roots
    for where in roots:
        _study(where, monkeypatch, margin=0.1)
    _key(monkeypatch, True)
    # The checkpoint is asked for during the last cell, and taken at the control.
    run_dir, _ = _attempt(root, "d", monkeypatch, YES, park_after=8)
    d = _lines(run_dir, "sweep-progress.jsonl")
    assert sum(e["kind"] == "row" for e in d) == 4
    _key(monkeypatch, False)
    _attempt(root, "d", monkeypatch, YES, run_dir=run_dir)
    # Its margin needs one control, the best cell's, and nothing else.
    assert (_cells(run_dir), _cells(run_dir, "control")) == ([], [0.2])
    whole = _straight(straight, monkeypatch, baseline=YES)["fear"]
    assert _json(_complete(root, run_dir), "recommendations.json")["fear"] == whole


@pytest.mark.parametrize("margin", [None, 0.1], ids=["no control", "control"])
def test_replies_with_no_answer_leave_the_carried_score_to_decide(
        roots, monkeypatch, margin):
    """The remaining cells (and the control) wrote only reasoning, so the
    no-answer rules score them and no packet exists: the carried cell wins at
    once, and nobody is sent to judge nothing."""
    root = roots[1]
    _study(root, monkeypatch, reasons=True, margin=margin)
    _key(monkeypatch, True)
    run_dir, _ = _attempt(root, "d", monkeypatch, _reply(YES, True),
                          steered=_reply(PRIZE, True), park_after=4)
    _key(monkeypatch, False)
    _attempt(root, "d", monkeypatch, "unused", run_dir=run_dir, steered="<think>only")
    block = _json(run_dir, "recommendations.json")["fear"]
    assert (block["winningCell"]["alpha"], block["metrics"]["judgeScore"]) == (0.2, 1.0)
    assert [c["alpha"] for c in block["excludedUnanswered"]] == [0.4, 0.6]
    if margin is not None:
        assert block["control"]["metricValue"] == 0.0
    assert tasks.list_awaiting_judgment("d", root) == []
    assert _alphas(root) == {"fear": 0.2}


def test_no_eligible_cell_and_nothing_to_judge_awaits_nothing(roots, monkeypatch):
    root = roots[1]
    _study(root, monkeypatch, margin=0.1)
    _key(monkeypatch, True)
    run_dir, _ = _attempt(root, "d", monkeypatch, YES, steered=PRIZE, park_after=8)
    # Every recorded score is a tie: no cell beats the baseline.
    _edit_journal(run_dir, lambda e: {**e, "row": {**e["row"], "objective": 0.5}}
                  if e["kind"] == "row" else e)
    _key(monkeypatch, False)
    _attempt(root, "d", monkeypatch, YES, run_dir=run_dir)
    reason = _json(run_dir, "recommendations.json")["fear"]
    assert reason.startswith("no eligible cell beat the baseline judgeScore")
    assert reason.endswith("no judging packet was emitted and nothing awaits judgment")
    assert tasks.list_awaiting_judgment("d", root) == []


# --- what the completed result must still say ------------------------------------------


def test_the_sweeps_marks_reach_the_judged_result(roots, monkeypatch):
    """The baseline could not be recovered, and the battery was not recorded:
    the completed selection says both, as an inline one does."""
    root = roots[1]
    _study(root, monkeypatch)

    def between(run_dir):
        def change(entry):
            if entry["kind"] == sweep_baseline.REFERENCE_KIND:
                return None
            return entry
        _edit_journal(run_dir, change)
        records = [r for r in _lines(run_dir, "dev-generations.jsonl")
                   if r["kind"] != "baseline"]
        with open(os.path.join(run_dir, "dev-generations.jsonl"), "w",
                  encoding="utf-8") as handle:
            handle.writelines(json.dumps(r, sort_keys=True) + "\n" for r in records)
        config = _json(run_dir, "config.json")
        config["notes"].pop("sweepInputs")
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as handle:
            json.dump(config, handle)

    run_dir, _ = _handed_over(root, monkeypatch, 4, between=between, baseline=YES)
    block = _json(_complete(root, run_dir), "recommendations.json")["fear"]
    assert block["baselineRegeneratedAtResume"] == {"cellsBefore": 1, "cellsAfter": 2}
    assert block["baselineRegeneratedAtResumeNote"] == sweep_baseline.regenerated_note(1, 2)
    assert block["inputsNotRecordedBeforeResume"]
    promotion = promote_mod.promote("d", "fear", root=root, log=_quiet)["variant"]["promotion"]
    for key in ("baselineRegeneratedAtResume", "inputsNotRecordedBeforeResume"):
        assert promotion[key] == block[key]


# --- cells an attempt without a judge generated -----------------------------------------


def test_a_stopped_keyless_attempt_is_finished_by_either(roots, monkeypatch):
    """It scored nothing, so its cells are judged from their replies: by the
    judge where the next attempt has one, else from packets."""
    class Stopped(Exception):
        pass

    for judge_back in (True, False):
        root = os.path.join(roots[1], str(judge_back))
        os.makedirs(root)
        _study(root, monkeypatch)
        _key(monkeypatch, True)
        run_dir, _ = _attempt(root, "d", monkeypatch, YES, park_after=4)
        _key(monkeypatch, False)

        def stop(line):
            if "L2 α0.6 dev" in line:
                raise Stopped
        with pytest.raises(Stopped):
            _attempt(root, "d", monkeypatch, YES, run_dir=run_dir,
                     logs=type("Log", (), {"append": staticmethod(stop)})())
        rows, _ = sweep_evidence.load_sweep_progress(run_dir)
        assert [r["objective"] for r in rows] == [0.5, 1.0, None]
        _key(monkeypatch, judge_back)
        _attempt(root, "d", monkeypatch, YES, run_dir=run_dir)
        if judge_back:
            block = _json(run_dir, "recommendations.json")["fear"]
            with open(os.path.join(run_dir, "sweep.csv"), encoding="utf-8") as handle:
                assert [line.strip().split(",")[-1] for line in handle][1:] == [
                    "0.5", "1.0", "1.0", "1.0"]
        else:
            assert _cells(run_dir) == [0.4, 0.6]
            block = _json(_complete(root, run_dir), "recommendations.json")["fear"]
        assert (block["winningCell"]["alpha"], block["metrics"]["judgeScore"]) == (0.2, 1.0)


# --- a checkpoint an earlier engine wrote ------------------------------------------------


@pytest.mark.parametrize("before_the_answer_rules", [False, True])
def test_an_earlier_engines_checkpoint_completes(
        roots, monkeypatch, tmp_path_factory, before_the_answer_rules):
    """It records no panel, so its cell is judged again from its replies. A
    grid begun before the answer rules still says so once it is judged, and
    is still not used automatically."""
    from test_a_sweep_from_before_the_answer_rules import (
        RELEASED_ENGINE, _earlier_sweep, _engine_at)
    root = roots[1]
    _study(root, monkeypatch, reasons=True)
    _key(monkeypatch, True)
    engine = _engine_at(
        tmp_path_factory, RELEASED_ENGINE if before_the_answer_rules else "e69ed1e2")
    run_dir = _earlier_sweep(engine, root, "d", steered=[_reply(PRIZE, True)],
                             park_after=4, plain=_reply(YES, True), prize_judge=True)
    rows, _ = sweep_evidence.load_sweep_progress(run_dir)
    assert len(rows) == 2
    _key(monkeypatch, False)
    _attempt(root, "d", monkeypatch, "unused", run_dir=run_dir, steered=_reply(PRIZE, True))
    assert _cells(run_dir) == [0.2, 0.4, 0.6]
    block = _json(_complete(root, run_dir), "recommendations.json")["fear"]
    assert (block["winningCell"]["alpha"], block["metrics"]["judgeScore"]) == (0.2, 1.0)
    assert ("scoredBeforeAnswerRules" in block) is before_the_answer_rules
    assert _alphas(root) == ({} if before_the_answer_rules else {"fear": 0.2})
