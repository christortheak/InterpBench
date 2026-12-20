"""A resumed evaluation decides which pairs are eligible as its first
attempt did, and says so when the eligible sample changed (seventh review,
R2).

The attention checks that exclude records run before any judge, so a resume
resolves how it reads its records first: under the facts the first attempt
saved, or, when it continues the whole-output reading of an earlier engine,
on whole replies, as that session checked them. What an attempt found
eligible is saved with its judging context (``eligiblePairs``); a resume
whose eligible pairs differ records the change (``eligibleSampleChange``)
and says so in one line before any judge is called, never refusing and
never touching the verdicts the first attempt wrote.

The released-engine case is a live handoff: the release's package
(``git archive 7934bf50 Server/steerlab_server``) starts the evaluation in
its own process, and this engine resumes it. Not built (by decision): a
digest of the presented sides, verdict-by-verdict input verification, and
declaring a fresh evaluation automatically.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

from steerlab_server.experiment import model_capabilities as mc
from steerlab_server.experiment import tasks
from steerlab_server.experiment.manifest import Manifest
import steerlab_server.experiment.evaluation_evidence as evaluation_evidence

from test_an_evaluation_reads_each_pair_one_way import (RUN, _events, _judged, _logged,
                                                        _probe, _rewrite)
from test_answer_reading_followups import _evaluate_dirs, _judge_fixture, _json

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RELEASED_ENGINE = "7934bf50"


@pytest.fixture(autouse=True)
def _fresh_memo():
    mc.forget_memo()
    yield
    mc.forget_memo()


def _with_checks(root, checks):
    """The fixture study with a pinned task file whose items carry
    ``checks`` (promptID → attentionCheck) and the failedAttentionCheck
    rule; the source run's epoch stamp follows the manifest."""
    items = "".join(json.dumps({"id": pid, "prompt": "Describe the room.",
                                **({"attentionCheck": checks[pid]} if pid in checks else {})})
                    + "\n" for pid in ("p0", "p1"))
    path = os.path.join(root, "prompts", "tasks", "t.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(items)
    manifest_path = os.path.join(root, "experiments", "ev", "experiment.json")
    d = _json(manifest_path)
    d.update(exclusionRules=[{"rule": "failedAttentionCheck"}],
             taskPromptsFile="prompts/tasks/t.jsonl",
             taskPromptsHash=hashlib.sha256(items.encode("utf-8")).hexdigest())
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(d, handle, indent=2)
    with open(os.path.join(root, "runs", RUN, "experiment-hash.txt"), "w",
              encoding="utf-8") as handle:
        handle.write(Manifest.from_dict(d).content_hash() + "\n")


def _first_untagged(row):
    """The reviewer's records: p0 untagged on both sides, p1's closed
    reasoning blocks kept."""
    row["finishReason"] = "stop"
    if row["promptID"] == "p0":
        row["output"] = "pondering NO"


def _all_untagged(row):
    row["finishReason"] = "stop"
    row["output"] = "pondering NO"


def _partial(root, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    events, log = _events(monkeypatch, fail_after=2)
    with pytest.raises(RuntimeError, match="exploded"):
        tasks.evaluate("ev", root=root, log=log)
    return _evaluate_dirs(root)[-1], events


def _edit_context(root, partial, change):
    path = os.path.join(root, "runs", partial, evaluation_evidence.JUDGING_CONTEXT_FILENAME)
    context = _json(path)
    change(context)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(context, handle, indent=2, sort_keys=True)


def _resume(root, partial, monkeypatch):
    events, log = _events(monkeypatch)
    out = tasks.evaluate("ev", root=root, resume_from=partial, log=log)
    return out, events


def test_a_probe_written_between_attempts_does_not_change_which_pairs_qualify(
        tmp_path, monkeypatch):
    """The reviewer's three steps, with an attention check pinned on the
    first prompt: the resume keeps both pairs, reuses its verdicts, and
    reads as the first attempt read."""
    root = _judge_fixture(tmp_path, reasons=True)
    _rewrite(root, _first_untagged)
    _with_checks(root, {"p0": {"expected": "pondering NO", "grading": "exact_normalized"}})
    partial, first = _partial(root, monkeypatch)
    assert len(_judged(first)) == 3  # two verdicts, then the failing call
    before = _json(os.path.join(root, "runs", partial,
                                evaluation_evidence.JUDGING_CONTEXT_FILENAME))
    assert before["eligiblePairs"]["count"] == 2
    assert before["eligiblePairs"]["keys"] == [["p0", 0, "fear"], ["p1", 0, "fear"]]

    _probe(root)
    out, events = _resume(root, partial, monkeypatch)
    assert sorted(map(sorted, _judged(events))) == [["afraid", "fine"],
                                                    ["pondering NO", "pondering NO"]]
    report = _json(os.path.join(out, "judge-report.json"))
    assert report["judgingSessions"]["reusedJudgments"] == 2
    assert report["judgingSessions"]["freshJudgments"] == 2
    assert report["exclusions"]["excludedRecords"] == 0
    assert report["sideReadings"] == before["sideReadings"]
    assert "eligibleSampleChange" not in report
    after = _json(os.path.join(out, evaluation_evidence.JUDGING_CONTEXT_FILENAME))
    assert after["eligiblePairs"] == before["eligiblePairs"]
    assert not [line for line in _logged(events) if "eligible sample changed" in line]


def _set_saved_keys(keys):
    def change(context):
        context["eligiblePairs"] = {**context["eligiblePairs"], "count": len(keys),
                                    "keys": keys}
    return change


@pytest.mark.parametrize("saved,added,removed", [
    # The first attempt also had a pair that is gone now.
    ([["p0", 0, "fear"], ["p1", 0, "fear"], ["p9", 0, "fear"]], [], [["p9", 0, "fear"]]),
    # The first attempt did not have a pair that is eligible now.
    ([["p0", 0, "fear"]], [["p1", 0, "fear"]], []),
], ids=["removed", "added"])
def test_a_changed_sample_is_said_before_judging_and_recorded(
        tmp_path, monkeypatch, saved, added, removed):
    root = _judge_fixture(tmp_path, reasons=True)
    _rewrite(root, _first_untagged)
    _with_checks(root, {"p0": {"expected": "pondering NO", "grading": "exact_normalized"}})
    partial, _ = _partial(root, monkeypatch)
    _edit_context(root, partial, _set_saved_keys(saved))
    out, events = _resume(root, partial, monkeypatch)
    change = {"resumedFrom": partial, "firstAttemptRecorded": True,
              "firstAttempt": len(saved), "now": 2,
              "added": {"count": len(added), "keys": added},
              "removed": {"count": len(removed), "keys": removed}}
    report = _json(os.path.join(out, "judge-report.json"))
    context = _json(os.path.join(out, evaluation_evidence.JUDGING_CONTEXT_FILENAME))
    assert report["eligibleSampleChange"] == context["eligibleSampleChange"] == change
    [line] = [(i, text) for i, (kind, text) in enumerate(events)
              if kind == "log" and "eligible sample changed" in text]
    first_judge = next(i for i, (kind, _) in enumerate(events) if kind == "judge")
    assert line[0] < first_judge and line[1].startswith("WARNING")
    assert f"{len(added)} added, {len(removed)} removed" in line[1]
    # Never refused, and the verdicts on pairs still eligible are reused.
    assert report["judgingSessions"]["reusedJudgments"] == 2


def test_an_empty_surviving_sample_completes_and_says_so(tmp_path, monkeypatch):
    """Every pair passed in the first attempt; none passes now (a partial
    that recorded its sample but saved no facts, read under a probe written
    since). The resume completes, judges nothing, and records the change;
    the first attempt's verdicts stay in its own directory."""
    root = _judge_fixture(tmp_path, reasons=True)
    _rewrite(root, _all_untagged)
    check = {"expected": "pondering NO", "grading": "exact_normalized"}
    _with_checks(root, {"p0": check, "p1": check})
    partial, _ = _partial(root, monkeypatch)
    def as_saved_without_facts(context):
        # The shape of a partial that recorded a reading and its sample but
        # saved no facts, so the resume reads under the workspace's facts.
        context.pop("readingFacts")
        context["sideReading"] = "answer"
    _edit_context(root, partial, as_saved_without_facts)
    _probe(root)
    out, events = _resume(root, partial, monkeypatch)
    assert _judged(events) == []
    report = _json(os.path.join(out, "judge-report.json"))
    change = report["eligibleSampleChange"]
    assert (change["firstAttempt"], change["now"]) == (2, 0)
    assert change["removed"] == {"count": 2, "keys": [["p0", 0, "fear"], ["p1", 0, "fear"]]}
    assert report["pairs"] == 0
    assert os.path.getsize(os.path.join(root, "runs", partial, "judgments.jsonl")) > 0


def test_a_partial_that_recorded_no_sample_says_it_cannot_be_compared(tmp_path, monkeypatch):
    root = _judge_fixture(tmp_path, reasons=True)
    _rewrite(root, _first_untagged)
    _with_checks(root, {"p0": {"expected": "pondering NO", "grading": "exact_normalized"}})
    partial, _ = _partial(root, monkeypatch)
    _edit_context(root, partial, lambda c: c.pop("eligiblePairs"))
    out, events = _resume(root, partial, monkeypatch)
    loud = [line for line in _logged(events) if "cannot compare its sample" in line]
    assert len(loud) == 1
    assert _json(os.path.join(out, "judge-report.json"))["eligibleSampleChange"] == {
        "resumedFrom": partial, "firstAttemptRecorded": False, "now": 2}


@pytest.mark.parametrize("damaged", [
    {"count": 2, "keys": [[["p0"], 0, "fear"], ["p1", 0, "fear"]]},
    {"count": 2, "keys": [["p0", {"sample": 0}, "fear"], ["p1", 0, "fear"]]},
    {"count": 2, "keys": [{"promptID": "p0"}, ["p1", 0, "fear"]]},
    {"count": 2, "keys": "p0,p1"},
    {"count": 2, "keys": [["p0", 0], ["p1", 0, "fear"]]},
    {"count": [2], "keys": [["p0", "0", "fear"]]},
    "not a record",
], ids=["nested-list-part", "dict-part", "dict-key", "keys-not-a-list",
        "short-key", "string-sample-index", "record-not-an-object"])
def test_a_damaged_saved_sample_is_said_unreadable_never_raised(
        tmp_path, monkeypatch, damaged):
    root = _judge_fixture(tmp_path, reasons=True)
    _rewrite(root, _first_untagged)
    _with_checks(root, {"p0": {"expected": "pondering NO", "grading": "exact_normalized"}})
    partial, _ = _partial(root, monkeypatch)
    _edit_context(root, partial, lambda c: c.__setitem__("eligiblePairs", damaged))
    out, events = _resume(root, partial, monkeypatch)
    loud = [line for line in _logged(events) if "cannot be read" in line]
    assert len(loud) == 1 and loud[0].startswith("WARNING")
    report = _json(os.path.join(out, "judge-report.json"))
    assert report["eligibleSampleChange"] == {
        "resumedFrom": partial, "firstAttemptRecorded": False, "now": 2}
    assert report["judgingSessions"]["reusedJudgments"] == 2


def test_an_evaluation_without_exclusion_rules_records_no_sample(tmp_path, monkeypatch):
    root = _judge_fixture(tmp_path, reasons=True)
    partial, _ = _partial(root, monkeypatch)
    assert "eligiblePairs" not in _json(os.path.join(
        root, "runs", partial, evaluation_evidence.JUDGING_CONTEXT_FILENAME))
    out, events = _resume(root, partial, monkeypatch)
    assert "eligibleSampleChange" not in _json(os.path.join(out, "judge-report.json"))
    assert not [line for line in _logged(events) if "sample" in line]


# --- the released engine's evaluation, continued here --------------------------------

DRIVER = r'''
import json, os, sys
package, root = sys.argv[1], sys.argv[2]
sys.path.insert(0, package)
os.environ["ANTHROPIC_API_KEY"] = "sk-test"
from steerlab_server.experiment import paired_judge, tasks
seen = []
def judge(model, rubric, a, b, structured=None, task_prompt=None):
    seen.append([a, b])
    if len(seen) > 2:
        raise RuntimeError("judge transport exploded")
    return {"winner": "tie", "confidence": 0.5}
paired_judge.judge_pair = judge
try:
    tasks.evaluate("ev", root=root, log=lambda *_: None)
    print(json.dumps({"failed": False, "seen": seen}))
except RuntimeError as exc:
    print(json.dumps({"failed": "exploded" in str(exc), "seen": seen}))
'''


@pytest.fixture(scope="module")
def released_engine(tmp_path_factory):
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    found = subprocess.run(["git", "-C", REPO, "cat-file", "-e",
                            f"{RELEASED_ENGINE}^{{commit}}"], capture_output=True)
    if found.returncode != 0:
        pytest.skip(f"this checkout does not hold {RELEASED_ENGINE} (a shallow clone)")
    where = tmp_path_factory.mktemp("released-engine")
    archive = subprocess.run(["git", "-C", REPO, "archive", RELEASED_ENGINE,
                              "Server/steerlab_server"], capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(where)], input=archive.stdout, check=True)
    driver = where / "driver.py"
    driver.write_text(DRIVER, encoding="utf-8")
    return str(where / "Server"), str(driver)


def test_a_released_evaluation_continued_here_keeps_its_sample(
        tmp_path, monkeypatch, released_engine):
    """Begun on the release, which checked attention on whole replies: the
    first prompt's replies reason YES and answer NO, the check is keyed YES.
    The release admitted both pairs; continuing it here keeps both, as it
    continues judging whole replies. A fresh evaluation here reads the
    answer, and excludes them."""
    root = _judge_fixture(tmp_path, reasons=True)

    def reasoned_yes(row):
        row["finishReason"] = "stop"
        if row["promptID"] == "p0":
            row["output"] = "<think>YES</think> NO"
    _rewrite(root, reasoned_yes)
    _with_checks(root, {"p0": {"expected": "YES", "grading": "yes_no"}})
    package, driver = released_engine
    done = subprocess.run([sys.executable, "-I", driver, package, root],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-4000:]
    first = json.loads(done.stdout.strip().splitlines()[-1])
    assert first["failed"] is True and len(first["seen"]) == 3
    partial = _evaluate_dirs(root)[-1]
    assert "sideReading" not in _json(os.path.join(
        root, "runs", partial, evaluation_evidence.JUDGING_CONTEXT_FILENAME))

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    out, events = _resume(root, partial, monkeypatch)
    report = _json(os.path.join(out, "judge-report.json"))
    assert report["exclusions"]["excludedRecords"] == 0
    assert report["judgingSessions"]["reusedJudgments"] == 2
    assert report["judgingSessions"]["freshJudgments"] == 2
    assert report["sideReading"] == "wholeOutput"
    assert sorted(map(sorted, _judged(events))) == [
        ["<think>YES</think> NO", "<think>YES</think> NO"],
        ["<think>pondering afraid</think>afraid", "<think>pondering fine</think>fine"]]
    assert any("grade whole replies" in line for line in _logged(events))
    # The release saved no record of its sample: said, not compared.
    assert report["eligibleSampleChange"]["firstAttemptRecorded"] is False

    # A fresh evaluation keeps the answer rule.
    events, log = _events(monkeypatch)
    fresh = tasks.evaluate("ev", root=root, log=log)
    assert _json(os.path.join(fresh, "judge-report.json"))["exclusions"]["excludedRecords"] == 2
