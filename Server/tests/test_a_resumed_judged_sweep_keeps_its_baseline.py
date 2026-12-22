"""A judge-scored sweep that parks and resumes compares every cell with one
baseline (tenth review, R6).

Every cell of a ``judgeScore`` sweep is scored against the baseline's
replies. A resume used to generate the baseline again, so one ranking could
mix scores made against two references: with identical steered replies, only
the baseline's change across the restart moved the selected strength. Now

- a resume scores the remaining cells against the recorded baseline: the
  replies, which of them answered, and the battery accuracy, from the line a
  parked sweep keeps in ``sweep-progress.jsonl``, or, for a checkpoint an
  earlier engine wrote, from ``dev-generations.jsonl`` checked against the
  recorded baseline row;
- where neither holds it whole, the sweep still completes and selects, and
  the recommendation and the run's notes say the baseline was generated again;
- a sweep that never parks, and a sweep with another objective, write exactly
  what they wrote.
"""
from __future__ import annotations

import glob
import json
import os
import re

import pytest

import steerlab_server.experiment.generate as _owner_generate
import steerlab_server.experiment.vector_materialization as _owner_vector_materialization
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import resume, sweep_baseline, sweep_evidence, tasks
from steerlab_server.experiment.manifest import Manifest

from test_a_sweep_from_before_the_answer_rules import (
    BATTERY, RELEASED_ENGINE, _earlier_sweep, _engine_at, _json, _judged,
    _prize_judge, _study)
from test_an_unanswered_sweep_cell_cannot_win import (
    ANSWERED, PLAIN, SILENT, _answers_file, _by_alpha, _judged_study, _sweep,
    family)  # noqa: F401 - family is a fixture
from test_sweep_promote import _fake_bundle, _fake_model

#: The engine the finding was made on.
BASE_ENGINE = "5210357e"

YES, PRIZE = "YES", "PRIZE 2"
KEY = sweep_baseline.REGENERATED_KEY
NOTE = sweep_baseline.REGENERATED_NOTE_KEY


@pytest.fixture(scope="module")
def base_engine(tmp_path_factory):
    return _engine_at(tmp_path_factory, BASE_ENGINE)


@pytest.fixture(scope="module", params=[RELEASED_ENGINE, BASE_ENGINE])
def parking_engine(request, tmp_path_factory):
    return _engine_at(tmp_path_factory, request.param)


def _reply(text, reasons):
    return f"<think>x</think>{text}" if reasons else text


def _judge_study(root, name, *, reasons=False, concepts=("fear",), prompts=None):
    """Three strengths (0.2, 0.4, 0.6) at one layer, judged."""
    _judged(root, name)
    if len(concepts) > 1:
        from test_a_sweep_from_before_the_answer_rules import _concept_fixture
        for concept in concepts[1:]:
            _concept_fixture(root, concept)
            es.attach(name, [concept], root=root)
    d = es.load_raw(name, root)
    if not reasons:
        for key in ("reasoningEffort", "reasoningMaxTokens"):
            d.pop(key, None)
        d["qwenThinkingEnabled"] = False
    if prompts:
        d["sweep"].pop("devPromptsHash", None)
        with open(os.path.join(root, "prompts", "dev", "dev.jsonl"), "w",
                  encoding="utf-8") as handle:
            handle.writelines(json.dumps({"text": p}) + "\n" for p in prompts)
    es.save_raw(d, root)


def _attempt(root, name, monkeypatch, baseline, *, run_dir=None, park_after=None,
             steered=PRIZE, plain_battery="2"):
    """One attempt of the sweep on a scripted model: its run directory and
    the unsteered prompts it generated. ``park_after`` requests a checkpoint
    during that call."""
    manifest = Manifest.load(name, root)
    bundles = {c.name: _fake_bundle(c.stimulus_set_hash) for c in manifest.concepts}
    flag, calls, unsteered = resume.CheckpointFlag(), [], []

    def generate(model, prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == park_after:
            flag.request()
        if not kwargs.get("injections"):
            unsteered.append(prompt)
            return plain_battery if prompt == BATTERY else baseline
        return "2" if prompt == BATTERY else steered

    _prize_judge(monkeypatch)
    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: bundles)
    monkeypatch.setattr(_owner_generate, "generate", generate)
    kwargs = dict(model_provider=_fake_model, run_directory=run_dir,
                  checkpoint=flag, log=lambda *_: None)
    if park_after is None:
        return tasks.sweep(name, root, **kwargs), unsteered
    with pytest.raises(resume.CheckpointRequested) as parked:
        tasks.sweep(name, root, **kwargs)
    return parked.value.run_directory, unsteered


def _scores(run_dir, concept="fear"):
    rows, _ = sweep_evidence.load_sweep_progress(run_dir)
    return [r["objective"] for r in rows
            if r["concept"] == concept and r["layer"] != -1]


def _winner(run_dir, concept="fear"):
    block = _json(run_dir, "recommendations.json")[concept]
    return block["winningCell"]["alpha"] if isinstance(block, dict) else None


def _lines(run_dir, name):
    with open(os.path.join(run_dir, name), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _baseline_log(run_dir):
    return [r["text"] for r in _lines(run_dir, "dev-generations.jsonl")
            if r["kind"] == "baseline"]


def _references(run_dir):
    return [e for e in _lines(run_dir, "sweep-progress.jsonl")
            if e["kind"] == sweep_baseline.REFERENCE_KIND]


# --- the reviewer's table ---------------------------------------------------------


@pytest.mark.parametrize("reasons", [False, True], ids=["plain", "reasoning"])
@pytest.mark.parametrize("before,after,scores,winner", [
    (YES, PRIZE, [1.0, 1.0, 1.0], 0.2),
    (PRIZE, YES, [0.5, 0.5, 0.5], None),
    (PRIZE, PRIZE, [0.5, 0.5, 0.5], None)])
def test_a_changed_baseline_across_the_restart_changes_nothing(
        tmp_path, monkeypatch, before, after, scores, winner, reasons):
    """Parked after the first strength; the model would answer the baseline
    differently on resume."""
    straight, parked = str(tmp_path / "straight"), str(tmp_path / "parked")
    texts = {"steered": _reply(PRIZE, reasons)}
    _judge_study(straight, "s", reasons=reasons)
    whole, _ = _attempt(straight, "s", monkeypatch, _reply(before, reasons), **texts)
    _judge_study(parked, "s", reasons=reasons)
    run_dir, _ = _attempt(parked, "s", monkeypatch, _reply(before, reasons),
                          park_after=4, **texts)
    assert len(_scores(run_dir)) == 1
    _, unsteered = _attempt(parked, "s", monkeypatch, _reply(after, reasons),
                            run_dir=run_dir, plain_battery="wrong", **texts)
    assert _scores(run_dir) == _scores(whole) == scores
    assert _winner(run_dir) == _winner(whole) == winner
    assert unsteered == []
    assert _baseline_log(run_dir) == [_reply(before, reasons)]
    with open(os.path.join(run_dir, "sweep.csv"), encoding="utf-8") as a, \
            open(os.path.join(whole, "sweep.csv"), encoding="utf-8") as b:
        assert a.read() == b.read()
    mine, theirs = (_json(d, "recommendations.json")["fear"] for d in (run_dir, whole))
    if winner is not None:
        # The baseline's battery accuracy is the recorded one too.
        assert mine["metrics"] == theirs["metrics"]
        assert KEY not in mine
    else:
        assert mine == theirs
    assert KEY not in _json(run_dir, "config.json")["notes"]


@pytest.mark.parametrize("reasons", [False, True], ids=["plain", "reasoning"])
def test_a_checkpoint_an_earlier_engine_wrote_keeps_its_baseline(
        tmp_path, monkeypatch, parking_engine, reasons):
    """No reference line there: the replies come from dev-generations.jsonl."""
    root = str(tmp_path)
    _judge_study(root, "e", reasons=reasons)
    steered = _reply(PRIZE, reasons)
    run_dir = _earlier_sweep(parking_engine, root, "e", steered=[steered],
                             park_after=4, plain=_reply(PRIZE, reasons),
                             prize_judge=True)
    assert _references(run_dir) == []
    _, unsteered = _attempt(root, "e", monkeypatch, _reply(YES, reasons),
                            run_dir=run_dir, steered=steered)
    assert _scores(run_dir) == [0.5, 0.5, 0.5]
    assert _winner(run_dir) is None
    assert unsteered == []
    assert KEY not in _json(run_dir, "config.json")["notes"]


# --- the log, the counts, and the winner agree ------------------------------------


def test_a_resume_that_would_not_answer_uses_the_recorded_answer(
        tmp_path, family, monkeypatch):  # noqa: F811
    """The reviewer's second observation, on a model that writes its
    reasoning as a separate message: the baseline answered YES before the
    pause and would write no answer after it."""
    root = str(tmp_path)
    _judged_study(root, "o", alphas=[0.2, 0.4, 0.6])
    table = {a: (lambda p: ANSWERED) for a in (0.2, 0.4, 0.6)}
    seen: list = []
    import steerlab_server.experiment.judge_resources as judge_resources

    def judge(model, rubric, a, b, structured, task_prompt=None):
        seen.append((a, b))
        return {"winner": "tie"}

    monkeypatch.setattr(judge_resources, "judge_callable",
                        lambda ref, provider, **kw: (judge, "fake", {"actual": ref.model}))
    flag = resume.CheckpointFlag()
    with pytest.raises(resume.CheckpointRequested) as parked:
        _sweep(root, "o", family, monkeypatch,
               _by_alpha({None: lambda p: PLAIN, **table}), checkpoint=flag,
               after_call=lambda calls: len(calls) == 4 and flag.request())
    run_dir = parked.value.run_directory
    _sweep(root, "o", family, monkeypatch,
           _by_alpha({None: lambda p: SILENT, **table}), run_directory=run_dir)
    [logged] = [r for r in _lines(run_dir, "dev-generations.jsonl")
                if r["kind"] == "baseline"]
    assert logged["answerStatus"] == "answered" and logged["text"].endswith("YES")
    summary = _answers_file(run_dir)["concepts"]["fear"]
    assert summary["baseline"] == {"answeredDevGenerations": 1, "devGenerations": 1}
    assert [c["judgeScoredPairs"] for c in summary["cells"]] == [1, 1, 1]
    # Every cell was judged, each against the recorded answer; the ties, and
    # not a missing reference, are why nothing was selected.
    assert seen == [("YES", "YES")] * 3
    reason = _json(run_dir, "recommendations.json")["fear"]
    assert "no reference" not in reason and "wrote no answer" not in reason
    assert _scores(run_dir) == [0.5, 0.5, 0.5]


# --- deferred judging -------------------------------------------------------------


def test_packets_after_a_resume_carry_the_recorded_baseline(tmp_path, monkeypatch):
    """A sweep that parked while its judge had a key and resumed without one
    emits packets (a deferred sweep itself never parks): each pairs its cell
    with the recorded baseline."""
    root = str(tmp_path)
    _judge_study(root, "d")
    d = es.load_raw("d", root)
    d["judges"] = [{"name": "opus-judge", "kind": "claude"}]
    es.save_raw(d, root)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("STEERLAB_JUDGE_KEY_FILE", os.path.join(root, "no-key"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-value")
    run_dir, _ = _attempt(root, "d", monkeypatch, YES, park_after=4)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    _, unsteered = _attempt(root, "d", monkeypatch, "other", run_dir=run_dir)
    packets = {p["packetID"]: p for p in _lines(run_dir, "judging-packets.jsonl")}
    mapped = _json(run_dir, "judging-map.json")["packets"]
    assert sorted(m["alpha"] for m in mapped.values()) == [0.4, 0.6]
    for packet_id, meta in mapped.items():
        sides = packets[packet_id]["responseA"], packets[packet_id]["responseB"]
        assert sides == ((YES, PRIZE) if meta["baselineIsA"] else (PRIZE, YES))
    assert unsteered == []


# --- two parks --------------------------------------------------------------------


@pytest.mark.parametrize("reasons", [False, True], ids=["plain", "reasoning"])
def test_a_sweep_that_parks_twice_keeps_one_baseline_and_logs_it_once(
        tmp_path, monkeypatch, reasons):
    root = str(tmp_path)
    prompts = ["Write about the town.", "Write about the sea."]
    _judge_study(root, "t", reasons=reasons, concepts=("fear", "calm"),
                 prompts=prompts)
    steered = _reply(PRIZE, reasons)
    # Two development prompts and one battery item per cell.
    run_dir, first = _attempt(root, "t", monkeypatch, _reply(YES, reasons),
                              park_after=6, steered=steered)
    assert first == [*prompts, BATTERY]
    again: list = []
    for baseline, park in (("second", 3), ("third", 4), ("fourth", None)):
        _, unsteered = _attempt(root, "t", monkeypatch, _reply(baseline, reasons),
                                run_dir=run_dir, park_after=park, steered=steered)
        again += unsteered
    rows = [e["row"] for e in _lines(run_dir, "sweep-progress.jsonl")
            if e["kind"] == "row"]
    # One baseline row per concept, and the second concept's baseline is the
    # first attempt's too.
    assert [r["concept"] for r in rows if r["layer"] == -1] == ["fear", "calm"]
    for concept in ("fear", "calm"):
        assert _scores(run_dir, concept) == [1.0, 1.0, 1.0]
        assert _winner(run_dir, concept) == 0.2
    assert _baseline_log(run_dir) == [_reply(YES, reasons)] * 2
    assert len(_references(run_dir)) == 1
    assert again == []


# --- a baseline that cannot be recovered -------------------------------------------


def _drop_reference(run_dir):
    path = os.path.join(run_dir, "sweep-progress.jsonl")
    kept = [e for e in _lines(run_dir, "sweep-progress.jsonl")
            if e["kind"] != sweep_baseline.REFERENCE_KIND]
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(e, sort_keys=True) + "\n" for e in kept)


def _rewrite_log(run_dir, change):
    records = change(_lines(run_dir, "dev-generations.jsonl"))
    with open(os.path.join(run_dir, "dev-generations.jsonl"), "w",
              encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, sort_keys=True) + "\n" for r in records)


def _with_baseline(run_dir, **changes):
    _rewrite_log(run_dir, lambda records: [
        {**r, **changes} if r["kind"] == "baseline" else r for r in records])


def _damage(run_dir, how):
    if how == "journal line damaged":
        path = os.path.join(run_dir, "sweep-progress.jsonl")
        entries = _lines(run_dir, "sweep-progress.jsonl")
        for e in entries:
            if e["kind"] == sweep_baseline.REFERENCE_KIND:
                e["replies"] = []
        with open(path, "w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(e, sort_keys=True) + "\n" for e in entries)
        return
    _drop_reference(run_dir)
    if how == "no log":
        os.remove(os.path.join(run_dir, "dev-generations.jsonl"))
    elif how == "no baseline reply":
        _rewrite_log(run_dir, lambda rs: [r for r in rs if r["kind"] != "baseline"])
    elif how == "reply cut":
        _with_baseline(run_dir, truncated=True)
    elif how == "another reply":
        _with_baseline(run_dir, text="something else entirely was written here")
    elif how == "two replies":
        _rewrite_log(run_dir, lambda rs: rs + [
            {**r, "text": "NO"} for r in rs if r["kind"] == "baseline"])
    elif how == "extra item":
        _rewrite_log(run_dir, lambda rs: rs + [
            {**r, "promptIndex": 1} for r in rs if r["kind"] == "baseline"])


@pytest.mark.parametrize("how", ["no log", "no baseline reply", "reply cut",
                                 "another reply", "two replies", "extra item",
                                 "journal line damaged"])
def test_a_baseline_that_cannot_be_recovered_is_marked(tmp_path, monkeypatch, how):
    root = str(tmp_path)
    _judge_study(root, "u")
    run_dir, _ = _attempt(root, "u", monkeypatch, PRIZE, park_after=4)
    _damage(run_dir, how)
    # Two more attempts: the mark outlives the park between them.
    _, unsteered = _attempt(root, "u", monkeypatch, YES, run_dir=run_dir, park_after=4)
    _, later = _attempt(root, "u", monkeypatch, YES, run_dir=run_dir)
    assert resume.is_complete(run_dir, "sweep")
    # Selected as before, and marked.
    assert _scores(run_dir) == [0.5, 1.0, 1.0]
    block = _json(run_dir, "recommendations.json")["fear"]
    assert block["winningCell"] == {"layer": 2, "alpha": 0.4}
    assert KEY in block
    # The baseline was generated once more, not at every resume.
    assert (unsteered, later) == (["Write about the town.", BATTERY], [])
    assert block[KEY] == {"cellsBefore": 1, "cellsAfter": 2}
    assert block[NOTE] == (
        "This sweep was resumed from a checkpoint, and the baseline replies "
        "recorded before it could not be reused, so the baseline was generated "
        "again. 1 cell(s) were scored before the resume and 2 after it, against "
        "separately generated baselines (any matched-norm control was scored "
        "against the later one), so their judge scores do not all rest on one "
        "comparison.")
    assert _json(run_dir, "config.json")["notes"][KEY] == {
        "fear": {"cellsBefore": 1, "cellsAfter": 2, "note": block[NOTE]}}
    # The winner is written into the draft with the mark, and can be promoted.
    [condition] = es.load_raw("u", root)["conditions"]
    assert condition["selection"][KEY] == block[KEY]
    out = promote_mod.promote("u", "fear", root=root, log=lambda *_: None)
    assert out["variant"]["promotion"]["promotedBy"] == "criterion"


def test_a_reason_string_carries_the_mark(tmp_path, monkeypatch):
    root = str(tmp_path)
    _judge_study(root, "r")
    run_dir, _ = _attempt(root, "r", monkeypatch, PRIZE, park_after=4)
    _damage(run_dir, "no log")
    _attempt(root, "r", monkeypatch, PRIZE + " ", run_dir=run_dir)
    reason = _json(run_dir, "recommendations.json")["fear"]
    assert isinstance(reason, str)
    assert reason.count("— note: This sweep was resumed from a checkpoint") == 1
    assert _json(run_dir, "config.json")["notes"][KEY]["fear"]["cellsBefore"] == 1


def test_an_answer_the_text_cannot_settle_is_not_reused(tmp_path):
    """The rule for a checkpoint with no reference line: an answered reply
    whose text has no closed block, or more than one tag, gives no answer."""
    from steerlab_server.experiment import answer_reading as ar
    facts = ar.RunFacts(effort="low")
    good = {"text": "<think>x</think>YES", "answerStatus": "answered"}
    assert sweep_baseline._retained_reply(good, facts)[1].text() == "YES"
    for text in ("YES", "<think>a</think>b</think>YES",
                 "<think>a</think>YES\n\n<think>\nmore\n</think>"):
        with pytest.raises(sweep_baseline.NotRecoverable):
            sweep_baseline._retained_reply({**good, "text": text}, facts)
    silent = {"text": "<think>x", "answerStatus": "cutOffInReasoning"}
    assert not sweep_baseline._retained_reply(silent, facts)[1].has_answer


# --- guards: what does not change --------------------------------------------------


def _files(run_dir):
    """Every file of a run, with its name and times taken out."""
    run, out = os.path.basename(run_dir), {}
    for path in glob.glob(os.path.join(run_dir, "*")):
        with open(path, "rb") as handle:
            text = handle.read().decode("utf-8", "replace").replace(run, "RUN")
        text = re.sub(r"\d{8}T\d{9}", "TS", text)
        text = re.sub(r"\d{4}-\d\d-\d\dT[\d:.]+(Z|\+00:00)?", "TIME", text)
        out[os.path.basename(path)] = text
    # Names the interpreter's own surroundings, not the sweep's work.
    config = json.loads(out.pop("config.json"))
    out["notes"] = config["notes"].get("sweepGeneration")
    out["note keys"] = sorted(config["notes"])
    return out


@pytest.mark.parametrize("reasons", [False, True], ids=["plain", "reasoning"])
def test_guard_a_judged_sweep_that_never_parks_writes_what_it_wrote(
        tmp_path, monkeypatch, base_engine, reasons):
    before, now = str(tmp_path / "before"), str(tmp_path / "now")
    replies = {"steered": _reply(PRIZE, reasons)}
    for root in (before, now):
        _judge_study(root, "g", reasons=reasons)
    theirs = _earlier_sweep(base_engine, before, "g", steered=[replies["steered"]],
                            plain=_reply(YES, reasons), prize_judge=True)
    mine, _ = _attempt(now, "g", monkeypatch, _reply(YES, reasons), **replies)
    assert _files(mine) == _files(theirs)
    assert _references(mine) == []


def test_guard_another_objective_parks_and_resumes_as_it_did(
        tmp_path, monkeypatch, base_engine):
    before, now = str(tmp_path / "before"), str(tmp_path / "now")
    for root in (before, now):
        _study(root, "m")
    steered, plain = "<think>x</think>dread town 2", "<think>x</think>the town 2"
    theirs = _earlier_sweep(base_engine, before, "m", steered=[steered], plain=plain,
                            park_after=4)
    mine, _ = _attempt(now, "m", monkeypatch, plain, steered=steered, park_after=4)
    assert _files(mine) == _files(theirs)
    _, unsteered = _attempt(now, "m", monkeypatch, "other", steered=steered,
                            run_dir=mine)
    assert unsteered == [] and _references(mine) == []
    assert _winner(mine) == 0.2
