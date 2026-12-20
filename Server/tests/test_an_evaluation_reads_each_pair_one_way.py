"""A judged evaluation never shows a judge one side whole and the other as
its answer alone, says what it actually read, and a resume reads the
records as the first attempt read them (sixth review, F3).

Records an older engine wrote carry no ``answer``/``answerStatus``; two
kinds cannot be settled from their text (``answer_reading.UNSETTLED_KINDS``)
and keep the whole output. A pair with such a side is read whole on BOTH
sides, counted, flagged, and warned about before any input reaches a judge
or a coder. The facts the first attempt read under are saved with its
judging context, so a capability record written between attempts cannot
change what the remaining judges see.

Every test drives the production workflow (``tasks.evaluate``,
``tasks.complete_evaluate_judgment``) and asserts on the exact strings the
stub judges and coders received. Not built (out of scope by decision): a
digest of the exact ordered judge inputs and verdict-by-verdict input
verification on retry.
"""

from __future__ import annotations

import json
import os

import pytest

from steerlab_server.experiment import answer_reading, paired_judge, tasks
from steerlab_server.experiment import model_capabilities as mc
from steerlab_server.experiment import response_coding
import steerlab_server.experiment.evaluation_evidence as evaluation_evidence

from test_answer_reading_followups import (_complete, _deferred, _evaluate_dirs,
                                           _judge_fixture, _json)

RUN = "20260101T000000000-exp-ev-run"


@pytest.fixture(autouse=True)
def _fresh_memo():
    mc.forget_memo()
    yield
    mc.forget_memo()


def _rewrite(root, change):
    """The fixture's source run, each record rewritten as an older engine
    wrote it: no ``answer``/``answerStatus``."""
    path = os.path.join(root, "runs", RUN, "generations.jsonl")
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for row in rows:
        row.pop("answer", None)
        row.pop("answerStatus", None)
        change(row)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _untagged(row):
    row["output"] = "pondering NO"
    row["finishReason"] = "stop"


def _historical_arm(prompts):
    """The variant of each prompt in ``prompts`` becomes an agent arm's
    record written before agents recorded their level."""
    def change(row):
        row["finishReason"] = "stop"
        if row["condition"] == "fear" and row["promptID"] in prompts:
            row["variantArtifactPath"] = "runs/fit/agent.json"
    return change


def _events(monkeypatch, *, fail_after=None):
    """One ordered list of what was logged and what each judge received."""
    events: list = []

    def judge(model, rubric, a, b, structured=None, task_prompt=None):
        events.append(("judge", (a, b)))
        if fail_after is not None and len(_judged(events)) > fail_after:
            raise RuntimeError("judge transport exploded")
        return {"winner": "tie", "confidence": 0.5}

    monkeypatch.setattr(paired_judge, "judge_pair", judge)
    return events, (lambda line: events.append(("log", line)))


def _judged(events):
    return [pair for kind, pair in events if kind == "judge"]


def _logged(events):
    return [line for kind, line in events if kind == "log"]


def _unordered(pairs):
    return sorted(tuple(sorted(pair)) for pair in pairs)


def _probe(root):
    """The fixture model's capability record, as a probe leaves it: its
    template opens the reasoning block in the prompt."""
    from test_reasoning_channel import FIXTURES
    with open(os.path.join(FIXTURES, "model-capabilities.json"), encoding="utf-8") as handle:
        family = {f["label"]: f for f in json.load(handle)["families"]}["chatml-effort"]
    ids = dict(family["thinkTokenIDs"])
    record = mc.probe(
        mc.template_renderer(family["template"], family["specialTokens"]),
        model_id="org/qwen-m", revision=None,
        think_token_id=lambda token: ids.get(token),
        architecture={"layerCount": 4, "hiddenSize": 8,
                      "layerTypes": ["full_attention"] * 4},
        template_sha256=mc.sha256_text(family["template"]),
        engine="python-hf-transformers", engine_version="fixture",
        probed_at="2026-09-05T00:00:00Z")
    mc.write_record(record, root)
    mc.forget_memo()
    facts = answer_reading.RunFacts.for_run({"modelID": "org/qwen-m",
                                             "reasoningEffort": "low"}, root)
    assert facts.opens_in_prompt is True


WHOLE_P0 = ("<think>pondering calm</think>calm", "<think>pondering scared</think>scared")
ANSWERS_P1 = ("fine", "afraid")


# --- inline ------------------------------------------------------------------------


def test_a_pair_with_an_unsettled_side_is_judged_whole_on_both_sides(tmp_path, monkeypatch):
    """The reviewer's fresh-run case: only the variant is a historical agent
    arm. Its pair is shown whole on both sides; the other pair is judged on
    answers; the log says so before the first judge call."""
    root = _judge_fixture(tmp_path, reasons=True)
    _rewrite(root, _historical_arm({"p0"}))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    events, log = _events(monkeypatch)
    out = tasks.evaluate("ev", root=root, log=log)

    judged = _judged(events)
    assert _unordered(judged) == _unordered([WHOLE_P0, ANSWERS_P1] * 2)
    # Never one side whole and the other an answer.
    for a, b in judged:
        assert ("<think>" in a) == ("<think>" in b)

    first_judge = next(i for i, (kind, _) in enumerate(events) if kind == "judge")
    warnings = [i for i, (kind, line) in enumerate(events)
                if kind == "log" and line.startswith("WARNING: 1 of 2 judged pair(s)")]
    assert len(warnings) == 1 and warnings[0] < first_judge
    warning = events[warnings[0]][1]
    assert "agentReasoningUnknown" in warning and "(sideReading: mixed)" in warning
    assert answer_reading.side_reading_note() not in _logged(events)

    summary = {"unit": "pairs", "answer": 1, "wholeOutput": 1,
               "unsettled": {"promptFormUnknown": 0, "agentReasoningUnknown": 1}}
    context = _json(os.path.join(out, evaluation_evidence.JUDGING_CONTEXT_FILENAME))
    report = _json(os.path.join(out, "judge-report.json"))
    assert context["sideReading"] == report["sideReading"] == "mixed"
    assert context["sideReadings"] == report["sideReadings"] == summary
    assert context["readingFacts"] == {"reasoningEffort": "low", "opensInPrompt": None}
    rows = [json.loads(line) for line in open(os.path.join(out, "judgments.jsonl"),
                                              encoding="utf-8")]
    flagged = {(r["promptID"], r.get("sideReading"), tuple(r.get("unsettled") or ()))
               for r in rows}
    assert flagged == {("p0", "wholeOutput", ("agentReasoningUnknown",)),
                       ("p1", None, ())}


def test_every_pair_unsettled_is_stamped_whole_output(tmp_path, monkeypatch):
    root = _judge_fixture(tmp_path, reasons=True)
    _rewrite(root, _untagged)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    events, log = _events(monkeypatch)
    out = tasks.evaluate("ev", root=root, log=log)
    assert _judged(events) == [("pondering NO", "pondering NO")] * 4
    report = _json(os.path.join(out, "judge-report.json"))
    assert report["sideReading"] == "wholeOutput"
    assert report["sideReadings"] == {
        "unit": "pairs", "answer": 0, "wholeOutput": 2,
        "unsettled": {"promptFormUnknown": 4, "agentReasoningUnknown": 0}}
    [warning] = [line for line in _logged(events) if line.startswith("WARNING")]
    assert warning.startswith("WARNING: 2 of 2 judged pair(s)")
    assert "4 record(s) have no reasoning tag" in warning
    assert "model capabilities --probe" in warning


# --- resume ------------------------------------------------------------------------


def test_a_probe_written_between_attempts_does_not_change_what_the_rest_see(
        tmp_path, monkeypatch):
    """The reviewer's three steps: interrupt after two verdicts with no
    probe, write the probe, resume. The remaining judge sees what the first
    saw (the engine before this change showed it two empty sides)."""
    root = _judge_fixture(tmp_path, reasons=True)
    _rewrite(root, _untagged)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    events, log = _events(monkeypatch, fail_after=2)
    with pytest.raises(RuntimeError, match="exploded"):
        tasks.evaluate("ev", root=root, log=log)
    assert _judged(events)[:2] == [("pondering NO", "pondering NO")] * 2
    partial = _evaluate_dirs(root)[-1]

    _probe(root)
    events, log = _events(monkeypatch)
    out = tasks.evaluate("ev", root=root, resume_from=partial, log=log)
    assert _judged(events) == [("pondering NO", "pondering NO")] * 2
    report = _json(os.path.join(out, "judge-report.json"))
    assert report["judgingSessions"]["reusedJudgments"] == 2
    assert report["judgingSessions"]["freshJudgments"] == 2
    assert report["sideReading"] == "wholeOutput"
    before = _json(os.path.join(root, "runs", partial,
                                evaluation_evidence.JUDGING_CONTEXT_FILENAME))
    after = _json(os.path.join(out, evaluation_evidence.JUDGING_CONTEXT_FILENAME))
    assert before["readingFacts"] == after["readingFacts"] == {
        "reasoningEffort": "low", "opensInPrompt": None}
    assert before["sideReadings"] == after["sideReadings"]

    # A fresh evaluation reads under the probe, and says so.
    events, log = _events(monkeypatch)
    fresh = tasks.evaluate("ev", root=root, log=log)
    assert _judged(events) == [("", "")] * 4
    assert _json(os.path.join(fresh, "judge-report.json"))["sideReading"] == "answer"
    assert answer_reading.side_reading_note() in _logged(events)


def test_a_partial_that_saved_no_facts_is_finished_as_before_and_says_so(
        tmp_path, monkeypatch):
    root = _judge_fixture(tmp_path, reasons=True)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    events, log = _events(monkeypatch, fail_after=2)
    with pytest.raises(RuntimeError, match="exploded"):
        tasks.evaluate("ev", root=root, log=log)
    partial = _evaluate_dirs(root)[-1]
    path = os.path.join(root, "runs", partial, evaluation_evidence.JUDGING_CONTEXT_FILENAME)
    context = _json(path)
    # As the engine before this change wrote it: a reading, no facts.
    context.pop("readingFacts")
    context.pop("sideReadings")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(context, handle, indent=2, sort_keys=True)
    events, log = _events(monkeypatch)
    out = tasks.evaluate("ev", root=root, resume_from=partial, log=log)
    assert _unordered(_judged(events)) == _unordered([("calm", "scared"), ("fine", "afraid")])
    loud = [line for line in _logged(events) if "saved no readingFacts" in line]
    assert len(loud) == 1 and loud[0].startswith("WARNING")
    assert _json(os.path.join(out, "judge-report.json"))["sideReading"] == "answer"


# --- deferred ----------------------------------------------------------------------


def test_deferred_packets_never_mix_a_pair_and_say_what_they_carry(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    root = _judge_fixture(tmp_path, reasons=True)
    _rewrite(root, _historical_arm({"p0"}))
    lines: list = []
    eval_dir = tasks.evaluate("ev", root=root, log=lines.append)
    packets = [json.loads(line) for line in
               open(os.path.join(eval_dir, "judging-packets.jsonl"), encoding="utf-8")]
    assert _unordered((p["responseA"], p["responseB"]) for p in packets) == \
        _unordered([WHOLE_P0, ANSWERS_P1])
    assert [line for line in lines if line.startswith("WARNING: 1 of 2 judged pair(s)")]
    jm = _json(os.path.join(eval_dir, "judging-manifest.json"))
    summary = {"unit": "pairs", "answer": 1, "wholeOutput": 1,
               "unsettled": {"promptFormUnknown": 0, "agentReasoningUnknown": 1}}
    assert jm["sideReading"] == "mixed"
    assert jm["sideReadings"] == summary
    assert jm["readingFacts"] == {"reasoningEffort": "low", "opensInPrompt": None}
    report = _complete(root, eval_dir, os.path.basename(eval_dir), [])
    assert report["sideReading"] == "mixed" and report["sideReadings"] == summary
    out = sorted(d for d in os.listdir(os.path.join(root, "runs"))
                 if d.endswith("-evaluate-judgment"))[-1]
    rows = [json.loads(line) for line in
            open(os.path.join(root, "runs", out, "judgments.jsonl"), encoding="utf-8")]
    assert {(r["promptID"], r.get("sideReading")) for r in rows} == {
        ("p0", "wholeOutput"), ("p1", None)}


def test_deferred_packets_of_settled_records_are_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    root = _judge_fixture(tmp_path, reasons=True)
    eval_dir, run = _deferred(root)
    jm = _json(os.path.join(eval_dir, "judging-manifest.json"))
    assert jm["sideReading"] == "answer"
    assert jm["sideReadings"]["wholeOutput"] == 0
    mapped = _json(os.path.join(eval_dir, "judging-map.json"))["packets"]
    assert all("sideReading" not in entry for entry in mapped.values())


# --- per-response coding -------------------------------------------------------------


def test_the_coder_reads_an_unsettled_record_whole_and_says_so_first(tmp_path, monkeypatch):
    from test_response_coding import _coding_generate, _fixture, _provider
    generations = [
        {"promptID": "p0", "seed": 0, "condition": "baseline", "prompt": "Decide.",
         "output": "<think>weighing</think>The rule controls.", "finishReason": "stop"},
        {"promptID": "p0", "seed": 1, "condition": "fear", "prompt": "Decide.",
         "output": "<think>worrying</think>Fairness matters.", "finishReason": "stop",
         "variantArtifactPath": "runs/fit/agent.json"},
    ]
    root = _fixture(tmp_path, generations=generations,
                    manifest_extra={"reasoningEffort": "low", "reasoningMaxTokens": 64})
    codes = ('{"codes": {"mentionsLegalRule": true, "mentionsEquity": false}, '
             '"brief_reason": "r"}')
    _coding_generate(monkeypatch, [codes])
    events: list = []
    real = response_coding.valid_codes

    def valid_codes(complete_fn, schema, response, *args, **kwargs):
        events.append(("coder", response))
        return real(complete_fn, schema, response, *args, **kwargs)

    monkeypatch.setattr(response_coding, "valid_codes", valid_codes)
    out = tasks.evaluate("cf", root=root, model_provider=_provider(), max_loaded=1,
                         log=lambda *p: events.append(("log", " ".join(map(str, p)))))
    received = [text for kind, text in events if kind == "coder"]
    assert received == ["The rule controls.", "<think>worrying</think>Fairness matters."] * 2
    first = next(i for i, (kind, _) in enumerate(events) if kind == "coder")
    [warning] = [(i, line) for i, (kind, line) in enumerate(events)
                 if kind == "log" and line.startswith("WARNING: 1 of 2 coded record(s)")]
    assert warning[0] < first and "agentReasoningUnknown" in warning[1]
    report = _json(os.path.join(out, "coding-report.json"))
    assert report["sideReading"] == "mixed"
    assert report["sideReadings"] == {
        "unit": "records", "answer": 1, "wholeOutput": 1,
        "unsettled": {"promptFormUnknown": 0, "agentReasoningUnknown": 1}}
