"""Both engines read the same ANSWER out of the same generation.

``Tests/Fixtures/cross-engine/answer-reading.json`` is a hand-authored
contract: each case states the answer, the reasoning, and the answer status a
generation that reasoned reads as, and what a reader that scores the answer
then reads from it (the parsed choice, the battery's grade, and the text a
judge, the coder, and the attention check see). This module runs every case
through ``answer_reading.read`` and ``answer_reading.of_record``; the Mac
engine runs the same cases through ``AnswerReading`` in
``Tests/ExperimentKitTests/AnswerReadingTests.swift``.
"""

from __future__ import annotations

import json
import os

import pytest

from steerlab_server.experiment import answer_reading, judicial, scoring
from steerlab_server.experiment import truncation_gate as tg

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "..", "Tests", "Fixtures",
                       "cross-engine", "answer-reading.json")

with open(FIXTURE, encoding="utf-8") as _handle:
    CONTRACT = json.load(_handle)

OPTIONS = CONTRACT["options"]
REFERENCE = CONTRACT["reference"]


def _scored(reading, finish_reason):
    """What the answer-scoring readers read from one reading."""
    text = reading.text()
    truncated = isinstance(finish_reason, str) and finish_reason in tg.CUT_OFF_REASONS
    choice = (judicial.parse_choice(text, OPTIONS, truncated=truncated)
              if reading.has_answer else None)
    correct = bool(reading.has_answer
                   and scoring.is_correct(text, REFERENCE, "yes_no"))
    return choice, correct, text


@pytest.mark.parametrize("case", CONTRACT["read"], ids=lambda c: c["label"])
def test_a_generation_reads_as_the_contract_says(case):
    decoded = case.get("decodedAnswer")
    reading = answer_reading.read(
        case["output"], reasoning=case["reasoning"],
        finish_reason=case["finishReason"], opens_in_prompt=case["opensInPrompt"],
        token_ids=case.get("tokenIDs"), think_close_id=case.get("thinkCloseID"),
        decode=(lambda _ids: decoded) if decoded is not None else None)
    expect = case["expect"]
    assert reading.status == expect["answerStatus"]
    assert reading.answer == expect["answer"]
    assert reading.reasoning == expect["reasoning"]
    choice, correct, text = _scored(reading, case["finishReason"])
    assert choice == expect["parsedChoice"]
    assert correct is expect["correct"]
    assert text == expect["judgedText"]
    # Only a generation that reasoned gains record keys.
    fields = reading.record_fields()
    if expect["answerStatus"] is None:
        assert fields == {}
    else:
        assert fields == {"answer": expect["answer"] if expect["answerStatus"] == "answered"
                          else None, "answerStatus": expect["answerStatus"]}


def _facts(raw):
    if raw is None:
        return None
    return answer_reading.RunFacts(effort=raw["effort"], opens_in_prompt=raw["opensInPrompt"])


@pytest.mark.parametrize("case", CONTRACT["records"], ids=lambda c: c["label"])
def test_a_stored_record_reads_as_the_contract_says(case):
    reading = answer_reading.of_record(case["record"], _facts(case["facts"]))
    expect = case["expect"]
    assert reading.status == expect["answerStatus"]
    assert reading.answer == expect["answer"]
    # Why an older record's text cannot settle its reading (None when it can,
    # and for the cases written before the kinds existed).
    assert reading.unsettled == expect.get("unsettled")
    assert answer_reading.answer_text(case["record"], _facts(case["facts"])) == expect["judgedText"]


@pytest.mark.parametrize("case", CONTRACT["settings"], ids=lambda c: c["label"])
def test_a_runs_settings_declare_its_effort(case):
    assert answer_reading.RunFacts.from_settings(case["settings"]).effort == case["effort"]


def test_the_words_about_answers_are_the_contracts():
    from steerlab_server.experiment import choice_reread
    words = CONTRACT["sentences"]
    assert choice_reread.ANSWER_NOTE == words["rereadAnswerNote"]
    records = [{"output": "x", "parsedChoice": "YES", "condition": "baseline"}] * 2
    facts = answer_reading.RunFacts(effort="low", opens_in_prompt=False)
    assert answer_reading.stored_choices_advisory(records, facts) == \
        words["storedChoicesAdvisoryForTwo"]
    assert answer_reading.side_reading_note() == words["sideReadingNote"]


@pytest.mark.parametrize("case", CONTRACT["sentences"]["storedChoicesAdvisoryCases"],
                         ids=lambda c: c["label"])
def test_the_analyze_advisory_tells_apart_what_the_reread_settles(case):
    """The stored choices the re-read reads from an answer are told apart
    from those whose text cannot settle the reading, each kind said only
    when it has a count; the Mac checks the same cases."""
    facts = answer_reading.RunFacts(effort=case["effort"],
                                    opens_in_prompt=case["opensInPrompt"])
    assert answer_reading.stored_choices_counts(case["records"], facts) == case["counts"]
    assert answer_reading.stored_choices_advisory(case["records"], facts) == case["advisory"]
