"""A panel turn and a study read one generation alike (seventh review, R3,
which carries the earlier F1 and F2).

F1. A panel re-read the RENDERED TEXT of a thinking turn and took the first
literal ``</think>`` as the boundary, although it had the sampled ids. A
reply that spelled ``</think>`` with an ordinary token inside its reasoning
then had the rest of its reasoning routed to the next seat as its answer, and
a reply with such a string, a real close, and a real answer was withheld as
unclear. The panel now builds the routed answer, the retained reasoning, and
the turn's status from the study's own reading of the sampled ids
(``answer_reading.LiveReader``, through ``multi_agent.turn_of_reading``), on
a tag template and on a message-channel model alike.

F2. On a message-channel model the answer was the whole rendering from the
first visible message on, so a private message written after a visible one
was scored (an empty visible message followed by a private NO stored
``<think>\\nNO`` as the answer and earned battery credit). The answer is now
the visible message bodies alone; the stored ``output`` keeps the complete
rendering.

Each test drives the real executor, battery, or panel on a tiny scripted
model; the readers that only call the shared reading are checked from the
stored record.
"""

from __future__ import annotations

import json
import os

import pytest

from steerlab_server.experiment import (answer_reading, exclusions, judicial,
                                        model_capabilities as mc, multi_agent,
                                        scoring)

import test_channel_identity as tci
from test_answer_reading import TAG_MODEL, _manifest, _run
from test_answer_reading_followups import _arming, _grade, _tag_model_with
from test_reasoning_channel import FIXTURES, MUSE

OPTIONS = ["YES", "NO"]
REFERENCE = "NO"
LITERAL_CLOSE = "x</think>"


@pytest.fixture(scope="module")
def family():
    with open(os.path.join(FIXTURES, "model-capabilities.json"), encoding="utf-8") as handle:
        families = json.load(handle)["families"]
    return {f["label"]: f for f in families}


@pytest.fixture(autouse=True)
def _fresh_memo():
    mc.forget_memo()
    yield
    mc.forget_memo()


def _play(tmp_path, model, model_id, label="panel", **kwargs):
    """The two seats of ``test_channel_identity._panel``, at effort low and a
    reasoning budget of 32, unless ``kwargs`` say otherwise."""
    run_dir = os.path.join(str(tmp_path), label)
    os.makedirs(run_dir)
    scenario = kwargs.pop("scenario", None) or tci._panel(model_id)
    kwargs.setdefault("reasoning_effort", "low")
    kwargs.setdefault("reasoning_max_tokens", 32)
    multi_agent.run_scenario(model, scenario, run_dir=run_dir, **kwargs)
    with open(os.path.join(run_dir, "turns.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _routed_prompt(answer: str) -> str:
    """Ben's exact prompt when Ava's turn passed ``answer`` on: the shared
    context entry and the template's substitution, both the answer."""
    return f"Visible prior context:\n[ava1] Ava votes — Ava\n{answer}\n\nAva said : {answer}"


#: Ben's exact prompt when Ava's turn was withheld: no context entry, and an
#: empty substitution.
WITHHELD_PROMPT = "Ava said : "


# --- F1 on a tag template: the reviewer's control --------------------------------


def _tag(family, script):
    return _tag_model_with(family, script, [LITERAL_CLOSE])


def test_a_literal_close_in_tag_reasoning_with_no_true_close_passes_nothing_on(
        tmp_path, family):
    """YES, ordinary ``x</think>``, NO, because, end of turn: the reasoning
    the prompt opened never closed. Before, the panel routed ``NO because``
    twice into the next seat's prompt."""
    script = ["YES", LITERAL_CLOSE, "NO", "because", "<|im_end|>"]
    first, second = _play(tmp_path, _tag(family, script), TAG_MODEL)
    assert first["reasoningStatus"] == "unfinished"
    assert first["output"] == "" and first["routedAgentIDs"] == []
    # The whole reasoning is kept, the literal tag in it included.
    assert first["reasoning"] == "YES x</think> NO because"
    assert second["prompt"] == WITHHELD_PROMPT
    # The study reads the same generation as having no answer.
    record = _run(tmp_path, _tag(family, script), _manifest(TAG_MODEL))
    assert record["answerStatus"] == "noAnswer"
    assert record.get("parsedChoice") is None


def test_a_literal_close_then_a_true_close_routes_the_answer(tmp_path, family):
    """The same reasoning, then the true ``</think>`` and a public YES.
    Before, the panel withheld the valid answer as unclear."""
    script = ["YES", LITERAL_CLOSE, "NO", "because", "</think>", "YES", "<|im_end|>"]
    first, second = _play(tmp_path, _tag(family, script), TAG_MODEL)
    assert first["reasoningStatus"] == "complete"
    assert first["output"] == "YES"
    assert first["reasoning"] == "YES x</think> NO because"
    assert first["routedAgentIDs"] == ["a", "b"]
    assert second["prompt"] == _routed_prompt("YES")
    record = _run(tmp_path, _tag(family, script), _manifest(TAG_MODEL))
    assert record["answerStatus"] == "answered"
    assert record["answer"].strip() == first["output"]
    assert record["parsedChoice"] == "YES"


def test_the_clean_control_still_routes_its_answer(tmp_path, family):
    script = ["NO", "because", "</think>", "NO", "<|im_end|>"]
    first, second = _play(tmp_path, _tag(family, script), TAG_MODEL)
    assert first["reasoningStatus"] == "complete"
    assert first["output"] == "NO"
    assert second["prompt"] == _routed_prompt("NO")
    record = _run(tmp_path, _tag(family, script), _manifest(TAG_MODEL))
    assert record["answerStatus"] == "answered"
    assert record["parsedChoice"] == "NO"


# --- F1 on a message-channel model ----------------------------------------------


@pytest.fixture
def channel_words(monkeypatch):
    monkeypatch.setattr(tci, "WORDS", tci.WORDS + [LITERAL_CLOSE, "months"])


def _channel(family, script):
    return tci._channel_model(family, script, tci.ORDER, repeats=False)[0]


SELF = ["to", "=", "self", "<|message|>"]
USER = ["to", "=", "user", "<|message|>"]
LATER_SELF = ["<|start|>", "assistant", *SELF]
LATER_USER = ["<|start|>", "assistant", *USER]


def test_a_private_message_with_a_literal_close_reaches_no_seat(
        tmp_path, family, channel_words):
    """A single self-addressed message ``YES x</think> NO because``, and no
    public message. Before, the panel routed ``NO because``."""
    script = [*SELF, "YES", LITERAL_CLOSE, "NO", "because", "<|eot|>"]
    first, second = _play(tmp_path, _channel(family, script), MUSE)
    assert first["reasoningStatus"] == "unfinished"
    assert first["output"] == "" and first["routedAgentIDs"] == []
    assert first["reasoning"] == "YES x</think> NO because"
    assert second["prompt"] == WITHHELD_PROMPT
    record = _run(tmp_path, _channel(family, script), _manifest(MUSE))
    assert record["answerStatus"] == "noAnswer"
    assert record.get("parsedChoice") is None


def test_a_private_message_with_a_literal_close_then_a_public_yes_routes_yes(
        tmp_path, family, channel_words):
    """Before, the study read YES and the panel withheld the turn."""
    script = [*SELF, "YES", LITERAL_CLOSE, "NO", "because", "<|eom|>",
              *LATER_USER, "YES", "<|eot|>"]
    first, second = _play(tmp_path, _channel(family, script), MUSE)
    assert first["reasoningStatus"] == "complete"
    assert first["output"] == "YES"
    assert first["reasoning"] == "YES x</think> NO because"
    assert second["prompt"] == _routed_prompt("YES")
    record = _run(tmp_path, _channel(family, script), _manifest(MUSE))
    assert record["answerStatus"] == "answered"
    assert record["answer"] == "YES" and record["parsedChoice"] == "YES"


# --- F2: the answer is the visible message bodies alone ---------------------------

PRIVATE = ["NO", "8", "months"]

#: label -> (script, stored answer, answer status, the panel's status, the
#: answer it routes or None when it withholds the turn).
SEQUENCES = {
    "self-user": ([*SELF, *PRIVATE, "<|eom|>", *LATER_USER, "YES", "<|eot|>"],
                  "YES", "answered", "complete", "YES"),
    "user-self": ([*USER, "YES", "<|eom|>", *LATER_SELF, *PRIVATE, "<|eot|>"],
                  "YES", "answered", "complete", "YES"),
    "empty-user-self": ([*USER, "<|eom|>", *LATER_SELF, *PRIVATE, "<|eot|>"],
                        None, "noAnswer", "complete", ""),
    "self-user-self-user": ([*SELF, *PRIVATE, "<|eom|>", *LATER_USER, "YES",
                             "<|eom|>", *LATER_SELF, *PRIVATE, "<|eom|>",
                             *LATER_USER, "sky", "<|eot|>"],
                            "YES\n\nsky", "answered", "complete", "YES\n\nsky"),
    # A literal tag the PUBLIC message wrote is the answer's own text and
    # stays in it. The panel's guard still withholds an answer that carries
    # a reasoning tag, so the turn passes nothing on.
    "literal-tag-in-public-text": ([*SELF, *PRIVATE, "<|eom|>", *LATER_USER, "YES",
                                    LITERAL_CLOSE, "<|eot|>"],
                                   "YES x</think>", "answered", "unclear", None),
}


def _visible_choice(answer):
    return judicial.parse_choice(answer, OPTIONS) if answer is not None else None


@pytest.mark.parametrize("label", list(SEQUENCES))
def test_the_study_scores_the_visible_bodies_only(tmp_path, family, channel_words, label):
    script, answer, status, _panel_status, _routed = SEQUENCES[label]
    record = _run(tmp_path, _channel(family, script), _manifest(MUSE, answer_budget=40))
    assert record["answerStatus"] == status
    assert record["answer"] == answer
    # The stored output keeps the complete rendering, private text included.
    assert "8 months" in record["output"]
    assert record.get("parsedChoice") == _visible_choice(answer)
    # Every reader that scores the answer reads the visible bodies.
    facts = answer_reading.RunFacts(effort="low", opens_in_prompt=False)
    text = answer_reading.answer_text(record, facts)
    assert text == (answer or "")
    assert "months" not in text and "<think>" not in text
    assert judicial.parse_months(text) is None
    # The coder reads ``answer_text``; the paired judge reads ``pair_sides``.
    sides = answer_reading.pair_sides(record, record, facts)
    assert sides.baseline == sides.variant == (answer or "")
    # The attention check, expecting NO, never passes on the private NO.
    rules = [{"rule": exclusions.RULE_FAILED_ATTENTION_CHECK}]
    checks = {record["promptID"]: {"expected": REFERENCE, "grading": "yes_no"}}
    kept, stamp = exclusions.apply([dict(record)], rules, checks, facts=facts)
    assert kept == [] and stamp["excludedRecords"] == 1


@pytest.mark.parametrize("label", list(SEQUENCES))
def test_the_battery_grades_the_visible_bodies_only(family, channel_words, label):
    script, answer, status, _panel_status, _routed = SEQUENCES[label]
    fields = _grade(_channel(family, script), MUSE, _arming(budget=None, max_tokens=40))
    assert fields["answerStatus"] == status
    # Graded on the visible bodies: the private NO never earns credit.
    assert fields["correct"] is False
    assert "8 months" in fields["output"]


@pytest.mark.parametrize("label", list(SEQUENCES))
def test_the_panel_routes_the_visible_bodies_only(tmp_path, family, channel_words, label):
    script, _answer, _status, panel_status, routed = SEQUENCES[label]
    first, second = _play(tmp_path, _channel(family, script), MUSE)
    assert first["reasoningStatus"] == panel_status
    if routed is None:
        assert first["output"] == "" and first["routedAgentIDs"] == []
        assert "8 months" in first["withheldText"]
        assert second["prompt"] == WITHHELD_PROMPT
    else:
        assert first["output"] == routed
        assert "NO 8 months" in first["reasoning"]
        assert second["prompt"] == _routed_prompt(routed)
    assert "months" not in second["prompt"]


# --- a seat that does not reason, in the same panel ------------------------------


def test_a_seat_that_does_not_reason_routes_what_it_wrote(tmp_path, family):
    """Ava thinks through her agent file; Ben is bare in a study whose
    reasoning is off, so he does not reason. His turn is unsplit: its output
    is every byte he generated, a literal tag included, and it carries no
    reasoning keys, exactly as before."""
    from steerlab_server.experiment import model_variant
    artifact = model_variant.ModelVariant(
        name="thinker", base_model_id=TAG_MODEL, qwen_thinking_enabled=True,
        reasoning_effort="low")
    path = os.path.join(str(tmp_path), "thinker.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(artifact.to_dict(), handle)
    scenario = tci._panel(TAG_MODEL)
    scenario.agents[0] = multi_agent.Agent(id="a", name="Ava", base_model_id=TAG_MODEL,
                                           variant_artifact_path=path)
    scenario.turns.append(multi_agent.Turn(
        id="t3", title="Ava reads", speaker_agent_id="a",
        prompt_template="Ben said : {{outputs.ben1}}", output_label="ava2",
        routing="all", max_tokens=32))
    script = ["YES", LITERAL_CLOSE, "NO", "</think>", "YES", "<|im_end|>",
              "hello", LITERAL_CLOSE, "NO", "<|im_end|>", "<|im_end|>"]
    first, second, third = _play(tmp_path, _tag(family, script), TAG_MODEL,
                                 scenario=scenario, reasoning_effort="off",
                                 reasoning_max_tokens=None)
    assert first["reasoningStatus"] == "complete" and first["output"] == "YES"
    assert second["output"] == "hello x</think> NO"
    for key in ("reasoningStatus", "reasoning", "withheldText"):
        assert key not in second
    assert second["routedAgentIDs"] == ["a", "b"]
    assert third["prompt"].endswith("Ben said : hello x</think> NO")
