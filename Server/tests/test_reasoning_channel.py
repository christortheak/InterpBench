"""A model that takes a reasoning-effort LEVEL with no thinking switch and
writes its reasoning as a SEPARATE MESSAGE (Muse Glimmer 1.5), end to end:

1. the loader picks the image-text-to-text class when the architecture has
   no causal-LM class, and leaves every other model's class alone;
2. the probe records the three new facts (effort without a switch, the
   reasoning channel, the clock variable) and nothing new for a template
   that has none of them;
3. the render passes the level alone, pins the clock, and never says "off";
4. the gates refuse a declared ``off`` and advise a frozen one;
5. the message grammar becomes the ``<think>`` block every reader expects;
6. the reasoning budget and the finish reason split where the first visible
   message opens;
7. the real generation loop does all of it on a scripted model.

The template is the cross-engine fixture's ``message-channel`` family, so
the Swift tests hold the same template to the same verdicts. The real
template is checked when its tokenizer is cached (skipped otherwise).
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from steerlab_server.experiment import agent_identity
from steerlab_server.experiment import model_capabilities as mc
from steerlab_server.experiment import prompt_render
from steerlab_server.experiment import reasoning_channel as rc
from steerlab_server.experiment import reasoning_split
from steerlab_server.experiment import truncation_gate as tg
from steerlab_server.steering import model_loader

FIXTURES = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "Tests", "Fixtures", "cross-engine")
MUSE = "meta-models/Muse-Glimmer-1.5-30B"

# A vocabulary small enough to read: the three markers, the stop token, and
# words. Decoding joins words with a space, as a word-level tokenizer does.
START, MESSAGE, EOM, EOT = 21, 22, 23, 24
WORDS = {30: "assistant", 31: "to", 32: "=", 33: "self", 34: "user",
         35: "commentary", 40: "why", 41: "because", 42: "YES", 43: "NO",
         44: "wait", 45: "line\n"}
TO_SELF = [31, 32, 33]
TO_USER = [31, 32, 34]
TO_COMMENTARY = [31, 32, 35]
PROMPT = [1, START, 34, MESSAGE, 40, EOT, START, 30]


def _decode(ids):
    return " ".join(WORDS[i] for i in ids if i in WORDS)


CHANNEL = rc.Channel(start_id=START, message_id=MESSAGE, end_of_message_id=EOM,
                     reasoning_mark="self", stop_ids=frozenset({EOT}))


class _WordTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return _decode(ids)


def _render(ids, prompt=PROMPT):
    return rc.render_ids(CHANNEL, _WordTokenizer(), ids, prompt_ids=prompt)


def _streamed(ids, prompt=PROMPT):
    streamer = rc.ChannelTextStreamer(_WordTokenizer(), CHANNEL)
    streamer.put(list(prompt))
    for token_id in ids:
        streamer.put([token_id])
    streamer.end()
    return "".join(streamer)


@pytest.fixture(scope="module")
def fixture():
    with open(os.path.join(FIXTURES, "model-capabilities.json"), encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def family(fixture):
    return next(f for f in fixture["families"] if f["label"] == "message-channel")


@pytest.fixture()
def record(family):
    ids = dict(family["thinkTokenIDs"])
    return mc.probe(
        mc.template_renderer(family["template"], family["specialTokens"]),
        model_id=MUSE, revision="0" * 40,
        think_token_id=lambda token: ids.get(token))


@pytest.fixture()
def view(record):
    return mc.effective(record)


@pytest.fixture(autouse=True)
def _fresh_memo():
    mc.forget_memo()
    yield
    mc.forget_memo()


# --- 1. the loader -----------------------------------------------------------


def _config_dir(tmp_path, model_type):
    folder = tmp_path / model_type
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": model_type}))
    return str(folder)


def test_an_architecture_without_a_causal_lm_class_loads_as_image_text_to_text(tmp_path):
    transformers = pytest.importorskip("transformers")
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    if "muse_glimmer" not in CONFIG_MAPPING:
        pytest.skip("this transformers has no muse_glimmer")
    factory = model_loader._model_factory(_config_dir(tmp_path, "muse_glimmer"))
    assert factory is transformers.AutoModelForImageTextToText


def test_every_model_with_a_causal_lm_class_keeps_it(tmp_path):
    for model_type in ("gemma3", "qwen3", "llama"):
        from transformers.models.auto.modeling_auto import (
            MODEL_FOR_CAUSAL_LM_MAPPING_NAMES)
        if model_type not in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
            continue
        assert model_loader._model_factory(_config_dir(tmp_path, model_type)) \
            is model_loader.AutoModelForCausalLM


def test_an_unreadable_or_unknown_config_falls_back_to_the_causal_lm_class(tmp_path):
    assert model_loader._model_factory("no-such/model-anywhere") \
        is model_loader.AutoModelForCausalLM
    assert model_loader._model_factory(_config_dir(tmp_path, "not-a-model-type")) \
        is model_loader.AutoModelForCausalLM
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text("{not json")
    assert model_loader._model_factory(str(broken)) is model_loader.AutoModelForCausalLM


def test_a_test_that_replaces_the_causal_lm_class_still_reaches_the_load(
        tmp_path, monkeypatch):
    """The suites monkeypatch ``model_loader.AutoModelForCausalLM``; the
    factory returns the module attribute, so they keep intercepting."""
    sentinel = object()
    monkeypatch.setattr(model_loader, "AutoModelForCausalLM", sentinel)
    assert model_loader._model_factory("no-such/model-anywhere") is sentinel
    assert model_loader._model_factory(_config_dir(tmp_path, "llama")) is sentinel


# --- 2. the probe ------------------------------------------------------------


def test_the_probe_reads_an_effort_level_without_a_switch(record, view):
    detected = record["detected"]
    assert detected["thinkingSwitch"] == mc.UNSUPPORTED
    assert detected["effortVariableRead"] is True
    assert detected["effortLevels"] == {level: mc.ACCEPTED
                                        for level in mc.EFFORT_CANDIDATES}
    assert detected["thinkTokens"] == {"open": None, "close": None}
    assert view.effort_only and view.has_reasoning_mode
    assert not view.has_thinking_switch
    assert view.lowest_accepted_effort == "low"
    assert not mc.validate_record(record)


def test_the_probe_reads_the_reasoning_channel_and_the_clock(record, view):
    assert record["detected"]["reasoningChannel"] == {
        "start": "<|start|>", "message": "<|message|>", "endOfMessage": "<|eom|>",
        "reasoningHeader": "assistant to=self", "answerHeader": "assistant to=user",
        "tokenIDs": {"start": 21, "message": 22, "endOfMessage": 23}}
    assert record["detected"]["clockVariable"] == {
        "name": "current_date", "emptyOmits": True}
    assert view.clock_pin == {"current_date": ""}


def test_templates_without_the_new_facts_record_no_new_key(fixture):
    """Every record probed before 2026-12-18 keeps its bytes and its hash:
    the optional keys are written only when found, and a switch-less template
    that does not read the effort keeps its two nulls."""
    for family in fixture["families"]:
        if family["label"] == "message-channel":
            continue
        ids = dict(family["thinkTokenIDs"])
        detected = mc.probe(
            mc.template_renderer(family["template"], family["specialTokens"]),
            model_id="fixture/" + family["label"],
            think_token_id=lambda token, ids=ids: ids.get(token))["detected"]
        assert "reasoningChannel" not in detected, family["label"]
        assert "clockVariable" not in detected, family["label"]
        if detected["thinkingSwitch"] == mc.UNSUPPORTED:
            assert detected["effortVariableRead"] is None
            assert detected["effortLevels"] is None
        view = mc.effective({"detected": detected, "source": mc.SOURCE_PROBE,
                             "modelID": "x"})
        assert not view.effort_only and view.clock_pin == {}


def test_a_clock_an_empty_value_does_not_remove_is_recorded_as_such():
    # An empty value falls back to the clock here (``default(..., true)``),
    # so rendering it empty would not keep the prompt from moving.
    template = ("{% set d = current_date | default('today', true) %}"
                "Date: {{ d }}|{% for m in messages %}{{ m['content'] }}{% endfor %}")
    detected = mc.probe(mc.template_renderer(template), model_id="x/clock")["detected"]
    assert detected["clockVariable"] == {"name": "current_date", "emptyOmits": False}
    view = mc.effective({"detected": detected, "source": mc.SOURCE_PROBE,
                         "modelID": "x/clock"})
    assert view.clock_pin == {}
    notes = prompt_render.record_render_notes("x/clock", view)
    assert len(notes) == 1 and "changes with the day" in notes[0]


def test_the_channel_needs_two_headers_that_end_differently():
    def render(header_a, header_b):
        text = (f"<s>{header_a}<m>{mc.PROBE_REASONING_TEXT}<e><s>{header_b}<m>"
                f"{mc.PROBE_ANSWER_TEXT}<e>")
        return mc.reasoning_channel_of(text, lambda token: None)
    found = render("assistant to=self", "assistant to=user")
    assert found["reasoningHeader"] == "assistant to=self"
    assert found["tokenIDs"] == {"start": None, "message": None, "endOfMessage": None}
    assert render("assistant", "assistant") is None
    assert render("assistant", "assistant final") is None
    # A think-tag template, an answer written first, and a template that
    # drops the reasoning are none of them a message channel.
    assert mc.reasoning_channel_of(
        f"<think>{mc.PROBE_REASONING_TEXT}</think>{mc.PROBE_ANSWER_TEXT}") is None
    assert mc.reasoning_channel_of(
        f"<s>a<m>{mc.PROBE_ANSWER_TEXT}<e><s>b<m>{mc.PROBE_REASONING_TEXT}") is None
    assert mc.reasoning_channel_of(f"<s>a<m>{mc.PROBE_ANSWER_TEXT}<e>") is None


def test_the_fixture_pins_the_probes_text_rules(fixture):
    for case in fixture["markerSpans"]:
        assert [list(s) for s in mc.marker_spans(case["text"])] == case["spans"]
    for case in fixture["deletions"]:
        assert mc.is_deletion_of(case["full"], case["part"], case["needle"]) \
            is case["isDeletion"], case
    for case in fixture["channelMarks"]:
        marks = mc.channel_marks(case["reasoningHeader"], case["answerHeader"])
        assert (list(marks) if marks else None) == case["marks"]


def test_a_malformed_channel_or_clock_block_is_refused_by_name(record):
    broken = json.loads(json.dumps(record))
    broken["detected"]["reasoningChannel"]["start"] = ""
    broken["detected"]["clockVariable"] = {"name": "current_date"}
    problems = mc.validate_record({k: v for k, v in broken.items() if k != "recordHash"})
    assert any("reasoningChannel.start" in p for p in problems)
    assert any("clockVariable" in p for p in problems)


def test_the_real_muse_glimmer_template_is_read_as_built():
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            MUSE, local_files_only=True)
    except Exception as exc:  # noqa: BLE001 - not cached / offline
        pytest.skip(f"{MUSE} tokenizer unavailable: {exc}")
    detected = mc.probe_tokenizer(tokenizer, model_id=MUSE)["detected"]
    assert detected["thinkingSwitch"] == mc.UNSUPPORTED
    assert detected["effortVariableRead"] is True
    assert set(detected["effortLevels"].values()) == {mc.ACCEPTED}
    assert detected["reasoningChannel"]["reasoningHeader"] == "assistant to=self"
    assert detected["reasoningChannel"]["answerHeader"] == "assistant to=user"
    assert detected["reasoningChannel"]["tokenIDs"] == {
        "start": 200022, "message": 200023, "endOfMessage": 200007}
    assert detected["clockVariable"] == {"name": "current_date", "emptyOmits": True}


# --- 3. the render -----------------------------------------------------------


def test_the_level_reaches_the_template_alone_and_the_clock_is_pinned(view):
    kwargs = prompt_render.thinking_template_kwargs
    assert kwargs(MUSE, "medium", view) == {"reasoning_effort": "medium",
                                            "current_date": ""}
    assert kwargs(MUSE, "on", view) == {"current_date": ""}
    # Nothing renders "off": the lowest level, never the template's default.
    assert kwargs(MUSE, "off", view) == {"reasoning_effort": "low",
                                         "current_date": ""}


def test_the_rendered_prompt_names_the_level_and_carries_no_date(family):
    tokenizer = _TemplateTokenizer(family["template"], family["specialTokens"])
    low = prompt_render.render(tokenizer, "hello", model_id=MUSE,
                               reasoning_effort="low")
    assert "Reasoning strength: 8." in low.text
    assert "Current date" not in low.text
    assert low.text.endswith("<|start|>assistant")
    high = prompt_render.render(tokenizer, "hello", model_id=MUSE,
                                reasoning_effort="high")
    assert "Reasoning strength: 256." in high.text
    # An ungated caller that says nothing (off) gets the lowest level.
    default = prompt_render.render(tokenizer, "hello", model_id=MUSE)
    assert default.text == low.text
    # Rendered twice, the bytes are the same: nothing reads the clock.
    assert prompt_render.render(tokenizer, "hello", model_id=MUSE,
                                reasoning_effort="low").text == low.text


def test_raw_completion_appends_no_soft_switch(family):
    tokenizer = _TemplateTokenizer(family["template"], family["specialTokens"])
    raw = prompt_render.render(tokenizer, "hello", model_id=MUSE,
                               prompt_mode=prompt_render.RAW_COMPLETION,
                               reasoning_effort="low")
    assert raw.text == "hello"


def test_the_rendered_effort_says_what_reached_the_template(fixture, view):
    assert agent_identity.rendered_effort(
        "off", MUSE, view, prompt_mode="chatAssistant") == "low"
    assert agent_identity.rendered_effort(
        "on", MUSE, view, prompt_mode="chatAssistant") == "on"
    assert agent_identity.rendered_effort(
        "high", MUSE, view, prompt_mode="chatAssistant") == "high"
    assert agent_identity.rendered_effort(
        "high", MUSE, view, prompt_mode=prompt_render.RAW_COMPLETION) == "off"
    cases = [c for c in fixture["renderedEfforts"] if c["record"] == "message-channel"]
    assert cases
    for case in cases:
        assert agent_identity.rendered_effort(
            case["effort"], "fixture", view,
            prompt_mode=case["promptMode"]) == case["rendered"]


# --- 4. the gates ------------------------------------------------------------


def test_a_level_is_legal_and_needs_its_budget(view):
    violations = prompt_render.reasoning_protocol_violations
    assert violations(effort="low", reasoning_max_tokens=512, model_id=MUSE,
                      capabilities=view) == []
    assert violations(effort="on", reasoning_max_tokens=512, model_id=MUSE,
                      capabilities=view) == []
    missing = violations(effort="low", reasoning_max_tokens=None, model_id=MUSE,
                         capabilities=view)
    assert len(missing) == 1 and "reasoningMaxTokens" in missing[0]


def test_a_declared_off_is_refused_with_the_levels_it_could_be(fixture, view):
    problems = prompt_render.reasoning_protocol_violations(
        effort="off", reasoning_max_tokens=None, model_id=MUSE, capabilities=view)
    assert problems == [fixture["refusals"]["effortOffUnavailable"]]
    assert "low, medium, high, xhigh" in problems[0]
    assert prompt_render.has_thinking_mode(MUSE, view)


def test_an_agent_that_declares_off_is_refused_and_one_that_says_nothing_is_not(
        fixture, view):
    def variant(effort, prompt_mode="chatAssistant"):
        return SimpleNamespace(reasoning_effort=effort, base_model_id=MUSE,
                               prompt_mode=prompt_mode)
    assert agent_identity.variant_effort_violations(variant("off"), view) == [
        fixture["refusals"]["effortOffUnavailable"]]
    # Raw completion renders no template, so its off is true.
    assert agent_identity.variant_effort_violations(
        variant("off", prompt_render.RAW_COMPLETION), view) == []
    assert agent_identity.variant_effort_violations(variant(None), view) == []
    assert agent_identity.variant_effort_violations(variant("medium"), view) == []
    assert agent_identity.effort_repair(view) == fixture["refusals"]["effortOnlyRepair"]


def test_the_advisories_say_what_the_template_does_to_every_render(fixture, view):
    notes = prompt_render.reasoning_protocol_advisories(
        effort="low", model_id=MUSE, capabilities=view)
    pinned = next(n["notes"] for n in fixture["renderNotes"]
                  if n["label"] == "message-channel")
    assert notes[:2] == pinned and len(pinned) == 2
    assert "carries no date" in notes[0] and "<think>" in notes[1]
    for entry in fixture["renderNotes"]:
        if entry["label"] != "message-channel":
            assert entry["notes"] == []


# --- 5. the message grammar --------------------------------------------------


def test_reasoning_then_answer_reads_as_a_think_block():
    ids = TO_SELF + [MESSAGE, 41, 41, EOM, START, 30] + TO_USER + [MESSAGE, 42, EOT]
    text = _render(ids)
    assert text == "<think>\nbecause because\n</think>\n\nYES"
    split = reasoning_split.split(text)
    assert split.state == reasoning_split.CLOSED
    assert reasoning_split.strip_space(split.answer) == "YES"
    assert _streamed(ids) == text


def test_a_reasoning_message_cut_off_leaves_the_block_open():
    text = _render(TO_SELF + [MESSAGE, 41, 41])
    assert text == "<think>\nbecause because"
    assert reasoning_split.split(text).state == reasoning_split.UNCLOSED
    # Only an answer message closes the block. Reasoning that ended on its
    # own marker with no answer after it, and reasoning followed by a header
    # a token cap cut off, both leave it open: no answer was written.
    for ids in (TO_SELF + [MESSAGE, 41, EOM],
                TO_SELF + [MESSAGE, 41, EOM, START, 30, 31],
                TO_SELF + [MESSAGE, 41, EOM, EOT]):
        text = _render(ids)
        assert text == "<think>\nbecause"
        assert reasoning_split.split(text).state == reasoning_split.UNCLOSED
        assert _streamed(ids) == text


def test_a_cap_in_the_answer_header_passes_nothing_on_in_a_panel():
    """The reasoning cap can land in the header that follows the reasoning
    message. The finish reason says the reasoning was cut off, and the text
    must agree: an open block, so the turn is withheld like any other whose
    reasoning never closed."""
    from steerlab_server.experiment import multi_agent
    text = _render(TO_SELF + [MESSAGE, 41, EOM, START, 30, 31])
    said = multi_agent.turn_text(text, thinking=True,
                                 finish=tg.FINISH_LENGTH_IN_REASONING,
                                 opens_in_prompt=False)
    assert said.answer == "" and said.status != multi_agent.REASONING_COMPLETE


def test_an_answer_alone_is_the_answer():
    assert _render(TO_USER + [MESSAGE, 42, EOT]) == "YES"


def test_two_reasoning_messages_share_one_block():
    ids = (TO_SELF + [MESSAGE, 41, EOM, START, 30] + TO_SELF + [MESSAGE, 44, EOM,
           START, 30] + TO_USER + [MESSAGE, 43, EOT])
    assert _render(ids) == "<think>\nbecause\n\nwait\n</think>\n\nNO"


def test_an_unknown_recipient_is_visible_text_and_late_reasoning_is_marked():
    ids = (TO_SELF + [MESSAGE, 41, EOM, START, 30] + TO_COMMENTARY
           + [MESSAGE, 44, EOM, START, 30] + TO_SELF + [MESSAGE, 40, EOM, START, 30]
           + TO_USER + [MESSAGE, 43, EOT])
    text = _render(ids)
    assert text == ("<think>\nbecause\n</think>\n\nwait\n\n"
                    "<think>\nwhy\n</think>\n\nNO")
    # The panel runner withholds an answer that still carries a tag.
    answer = text.split("</think>", 1)[1]
    assert reasoning_split.has_tag(answer)
    assert _streamed(ids) == text


def test_output_without_a_marker_is_the_plain_decode():
    # The model ended it itself: text the grammar does not describe.
    assert _render([41, 42, EOT]) == "because YES"
    assert _streamed([41, 42, EOT]) == "because YES"
    # So is anything longer than a header could be.
    long = [41] * (rc.HEADER_TOKEN_LIMIT + 1)
    assert _render(long) == " ".join(["because"] * len(long))
    assert _streamed(long) == _render(long)


def test_a_header_a_token_cap_cut_off_is_not_an_answer():
    """Two tokens of budget end inside the first header. Its words (the
    recipient) are not something the model said."""
    for ids in (TO_SELF[:2], TO_USER, []):
        assert _render(ids) == ""
        assert _streamed(ids) == ""


def test_text_ending_in_a_newline_streams_as_it_renders():
    ids = TO_SELF + [MESSAGE, 45, 41, EOM, START, 30] + TO_USER + [MESSAGE, 45, 42, EOT]
    assert _streamed(ids) == _render(ids)
    # The newline flushes the word cache, as the transformers streamer's does.
    assert _render(ids) == "<think>\nline\nbecause\n</think>\n\nline\nYES"


def test_a_continued_answer_starts_inside_the_answer():
    prompt = PROMPT + TO_USER + [MESSAGE, 42]
    parser = rc.ChannelParser(CHANNEL, _decode)
    parser.prime(prompt)
    assert parser.state == rc.ANSWER
    assert rc.ChannelBoundary(parser).closed
    assert _render([43, EOT], prompt=prompt) == "NO"
    reasoning_prompt = PROMPT + TO_SELF + [MESSAGE, 41]
    assert _render([41, EOM, START, 30] + TO_USER + [MESSAGE, 42, EOT],
                   prompt=reasoning_prompt) == "because\n</think>\n\nYES"


def test_the_channel_is_built_from_the_record_and_only_from_a_complete_one(view):
    channel = rc.channel_of(view, stop_ids=[EOT])
    assert channel == rc.Channel(21, 22, 23, "self", frozenset({EOT}))
    assert rc.channel_of(mc.effective(mc.heuristic("Qwen/Qwen3-14B"))) is None
    # A marker that is not one token in this vocabulary: no channel.
    incomplete = dict(view.reasoning_channel)
    incomplete["tokenIDs"] = {"start": 21, "message": None, "endOfMessage": 23}
    partial = SimpleNamespace(reasoning_channel=incomplete)
    assert rc.channel_of(partial) is None

    # With a tokenizer in hand every marker is ITS id, never the record's
    # (a record is shared by every tokenizer with this template): all three
    # resolve, or there is no channel.
    class OwnIds:
        ids = {"<|start|>": 97, "<|message|>": 98, "<|eom|>": 99}

        def encode(self, text, add_special_tokens=False):
            return [self.ids[text]] if text in self.ids else [1, 2]
    assert rc.channel_of(view, OwnIds(), stop_ids=[EOT]) == rc.Channel(
        97, 98, 99, "self", frozenset({EOT}))
    assert rc.channel_of(partial, OwnIds()).message_id == 98

    class OneToken:
        def encode(self, text, add_special_tokens=False):
            return [99] if text == "<|message|>" else [1, 2]
    assert rc.channel_of(partial, OneToken()) is None


# --- 6. the budget and the finish reason -------------------------------------


def _budget(reasoning_max, answer_max, prompt=PROMPT):
    parser = rc.ChannelParser(CHANNEL, _decode)
    parser.prime(prompt)
    return tg.ReasoningBudget(reasoning_max_tokens=reasoning_max,
                              max_tokens=answer_max,
                              boundary=rc.ChannelBoundary(parser))


FULL = TO_SELF + [MESSAGE, 41, 41, EOM, START, 30] + TO_USER + [MESSAGE, 42, EOT]


def test_the_reasoning_budget_ends_where_the_answer_message_opens():
    budget = _budget(64, 4)
    assert [budget.observe(t) for t in FULL] == [None] * len(FULL)
    # Everything through the answer's MESSAGE token is reasoning-side.
    assert budget.reasoning_tokens == len(FULL) - 2
    assert budget.answer_tokens == 2
    capped = _budget(5, 4)
    verdicts = [capped.observe(t) for t in FULL[:5]]
    assert verdicts[-1] == tg.FINISH_LENGTH_IN_REASONING
    answer_capped = _budget(64, 1)
    verdicts = [answer_capped.observe(t) for t in FULL[:-1]]
    assert verdicts[-1] == tg.FINISH_LENGTH
    # A generation that starts inside an answer has no reasoning to budget.
    continued = _budget(64, 2, prompt=PROMPT + TO_USER + [MESSAGE, 42])
    assert continued.closed and continued.observe(43) is None
    assert continued.observe(43) == tg.FINISH_LENGTH


def test_the_finish_reason_splits_at_the_same_boundary():
    def boundary():
        return rc.ChannelBoundary(rc.ChannelParser(CHANNEL, _decode))
    kw = dict(stop_ids={EOT}, reasoning_boundary=boundary)
    assert tg.finish_reason(FULL, max_tokens=8, reasoning_max_tokens=64, **kw) \
        == tg.FINISH_STOP
    assert tg.finish_reason(FULL[:5], max_tokens=8, reasoning_max_tokens=5, **kw) \
        == tg.FINISH_LENGTH_IN_REASONING
    # Stopped by itself mid-reasoning, under the cap: not a cap.
    assert tg.finish_reason(FULL[:5], max_tokens=8, reasoning_max_tokens=64, **kw) \
        == tg.FINISH_STOP
    assert tg.finish_reason(FULL[:-1], max_tokens=1, reasoning_max_tokens=64, **kw) \
        == tg.FINISH_LENGTH
    # The answer filled its budget and ended on a stop token: a natural end.
    assert tg.finish_reason(FULL, max_tokens=2, reasoning_max_tokens=64, **kw) \
        == tg.FINISH_STOP


def test_a_budget_needs_a_boundary_of_one_kind_or_the_other():
    with pytest.raises(ValueError):
        tg.ReasoningBudget(reasoning_max_tokens=4, max_tokens=4)
    tagged = tg.ReasoningBudget(reasoning_max_tokens=4, max_tokens=4, close_id=7)
    assert tagged.observe(7) is None and tagged.closed


# --- 7. the real generation loop, on a scripted model ------------------------


class _TemplateTokenizer:
    """A tokenizer double that carries the fixture template (rendered
    through jinja2), as ``test_model_capabilities`` uses."""

    def __init__(self, template, special_tokens=None):
        self.chat_template = template
        self._special = special_tokens or {}

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=True, **kwargs):
        return mc.render_template_text(
            self.chat_template, messages,
            add_generation_prompt=add_generation_prompt,
            special_tokens=self._special, **kwargs)

    def encode(self, text, add_special_tokens=False):
        return [1, 2, 3]

    def __call__(self, text, add_special_tokens=True):
        return SimpleNamespace(input_ids=list(range(len(text.split()))))


def _scripted_model(family, script, *, repeats=False):
    """A two-layer random model whose next token is forced from ``script``,
    behind a real word-level tokenizer that carries the fixture template —
    so the real generate loop, streamer, stopping criterion and budget run.
    ``repeats`` starts the script again for each generation that ran it to
    its end, for a test that generates more than once."""
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from steerlab_server.steering.hooks import HookedModel
    from steerlab_server.steering.model_loader import SteeredModel

    words = ["assistant", "to", "=", "self", "user", "because", "the", "sky",
             "scatters", "blue", "YES", "NO", "system", "You", "are", "a",
             "fixture", ".", "Reasoning", "strength", ":", "8", "32", "256",
             "512", "hello", "Vote", "Ava", "said"]
    specials = ["[PAD]", "[UNK]", "<|begin_of_text|>", "<|start|>",
                "<|message|>", "<|eom|>", "<|eot|>"]
    vocabulary = {token: index for index, token in enumerate(specials + words)}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
        eos_token="<|eot|>", bos_token="<|begin_of_text|>",
        additional_special_tokens=["<|start|>", "<|message|>", "<|eom|>"])
    tokenizer.chat_template = family["template"]
    script_ids = [vocabulary[token] for token in script]

    class Scripted(LlamaForCausalLM):
        step = 0

        def forward(self, *args, **kwargs):
            out = super().forward(*args, **kwargs)
            at = (self.step % len(script_ids) if repeats
                  else min(self.step, len(script_ids) - 1))
            forced = script_ids[at]
            self.step += 1
            out.logits[:, -1, :] = -1e9
            out.logits[:, -1, forced] = 0.0
            return out

    torch.manual_seed(0)
    lm = Scripted(LlamaConfig(
        vocab_size=len(vocabulary), hidden_size=8, intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=256, pad_token_id=0,
        eos_token_id=vocabulary["<|eot|>"],
        bos_token_id=vocabulary["<|begin_of_text|>"])).eval()
    model = SteeredModel(model=lm, tokenizer=tokenizer, hooked=HookedModel(lm),
                         model_id=MUSE, revision="0" * 40)
    return model, vocabulary


SCRIPT = ["to", "=", "self", "<|message|>", "because", "the", "sky", "scatters",
          "blue", "<|eom|>", "<|start|>", "assistant", "to", "=", "user",
          "<|message|>", "YES", "<|eot|>"]


def test_generation_yields_the_think_block_and_the_ids_keep_the_markers(family):
    from steerlab_server.experiment.generate import generate
    model, vocabulary = _scripted_model(family, SCRIPT)
    ids: list = []
    text = generate(model, "hello", model_id=MUSE, max_tokens=8, temperature=0.0,
                    reasoning_effort="low", reasoning_max_tokens=32,
                    token_ids_out=ids)
    assert text == "<think>\nbecause the sky scatters blue\n</think>\n\nYES"
    assert ids == [vocabulary[token] for token in SCRIPT]
    assert reasoning_split.strip_space(reasoning_split.split(text).answer) == "YES"
    boundary = rc.boundary_factory(model, "chatAssistant")
    assert boundary is not None
    assert tg.finish_reason(ids, max_tokens=8, stop_ids=tg.stop_token_ids(model),
                            reasoning_max_tokens=32,
                            reasoning_boundary=boundary) == tg.FINISH_STOP
    assert rc.boundary_factory(model, prompt_render.RAW_COMPLETION) is None


def test_generation_stops_at_the_reasoning_cap_inside_the_reasoning_message(family):
    from steerlab_server.experiment.generate import generate
    model, vocabulary = _scripted_model(family, SCRIPT)
    ids: list = []
    text = generate(model, "hello", model_id=MUSE, max_tokens=8, temperature=0.0,
                    reasoning_effort="low", reasoning_max_tokens=6,
                    token_ids_out=ids)
    assert len(ids) == 6
    assert text == "<think>\nbecause the"
    assert reasoning_split.split(text).state == reasoning_split.UNCLOSED
    assert tg.finish_reason(
        ids, max_tokens=8, stop_ids=tg.stop_token_ids(model),
        reasoning_max_tokens=6,
        reasoning_boundary=rc.boundary_factory(model, "chatAssistant")
    ) == tg.FINISH_LENGTH_IN_REASONING


def test_the_answer_budget_counts_from_the_answer_message(family):
    from steerlab_server.experiment.generate import generate
    long_answer = SCRIPT[:-2] + ["YES", "NO", "YES", "NO", "YES", "<|eot|>"]
    model, _ = _scripted_model(family, long_answer)
    ids: list = []
    text = generate(model, "hello", model_id=MUSE, max_tokens=3, temperature=0.0,
                    reasoning_effort="low", reasoning_max_tokens=32,
                    token_ids_out=ids)
    assert text == "<think>\nbecause the sky scatters blue\n</think>\n\nYES NO YES"
    assert len(ids) == 16 + 3


def test_a_raw_completion_on_the_same_model_is_decoded_as_it_always_was(family):
    from steerlab_server.experiment.generate import generate
    model, _ = _scripted_model(family, ["because", "the", "sky", "<|eot|>"])
    text = generate(model, "hello", model_id=MUSE, max_tokens=8, temperature=0.0,
                    prompt_mode=prompt_render.RAW_COMPLETION)
    assert text == "because the sky"


def test_a_model_without_a_message_channel_never_gets_one():
    plain = SimpleNamespace(model_id="Qwen/Qwen3-14B", revision=None,
                            tokenizer=SimpleNamespace(chat_template=None))
    assert rc.for_model(plain, prompt_mode="chatAssistant") is None
    assert rc.for_model(SimpleNamespace(model_id="x", tokenizer=None),
                        prompt_mode="chatAssistant") is None
    assert rc.boundary_factory(plain, "chatAssistant") is None


# --- 8. a panel: one seat's reasoning message never reaches another ----------


def _two_seat_panel():
    from steerlab_server.experiment import multi_agent
    return multi_agent.Scenario(
        name="p", base_model_id=MUSE,
        agents=[multi_agent.Agent(id="a", name="Ava", base_model_id=MUSE),
                multi_agent.Agent(id="b", name="Ben", base_model_id=MUSE)],
        turns=[multi_agent.Turn(id="t1", title="Ava votes", speaker_agent_id="a",
                                prompt_template="Vote .", output_label="ava1",
                                routing="all", max_tokens=32),
               multi_agent.Turn(id="t2", title="Ben reads", speaker_agent_id="b",
                                prompt_template="Ava said : {{outputs.ava1}}",
                                output_label="ben1", routing="all",
                                max_tokens=32)])


def _play(tmp_path, family, **kwargs):
    from steerlab_server.experiment import multi_agent
    model, _ = _scripted_model(family, SCRIPT, repeats=True)
    run_dir = os.path.join(str(tmp_path), "run")
    os.makedirs(run_dir)
    multi_agent.run_scenario(model, _two_seat_panel(), run_dir=run_dir, **kwargs)
    with open(os.path.join(run_dir, "turns.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def test_a_seat_that_declares_nothing_still_has_its_reasoning_kept_back(
        tmp_path, family):
    """The template has no off, so a seat at the study's off reasons at the
    lowest level. Its turn is split like a thinking seat's: the next seat
    reads the answer, and the record says the level that was rendered."""
    first, second = _play(tmp_path, family)
    assert first["output"] == "YES"
    assert "because" not in second["prompt"] and "YES" in second["prompt"]
    assert "because the sky scatters blue" in first["reasoning"]
    assert first["reasoningEffort"] == "low"
    assert first["reasoningStatus"] == "complete"
    assert first[tg.RECORD_KEY] == tg.FINISH_STOP


def test_a_seat_at_the_studys_level_gets_the_studys_reasoning_budget(
        tmp_path, family):
    first, second = _play(tmp_path, family, reasoning_effort="medium",
                          reasoning_max_tokens=6)
    # Six tokens end inside the reasoning message: nothing is passed on.
    assert first[tg.RECORD_KEY] == tg.FINISH_LENGTH_IN_REASONING
    assert first["reasoningEffort"] == "medium"
    assert first["output"] == ""
    assert "because" not in second["prompt"]


# --- 9. the study gates, with and without a probed record, draft and frozen --


def _study(tmp_path, record=None, **fields):
    from steerlab_server.experiment.manifest import Manifest
    root = str(tmp_path)
    if record is not None:
        mc.write_record(record, root)
    raw = {"name": "s", "modelID": MUSE, "modelRevision": "0" * 40,
           "conditions": [{"name": "c", "slots": []}], **fields}
    return [v for v in Manifest.from_dict(raw).verify(root=root)
            if "reasoning" in v.lower() or "answer-token" in v]


@pytest.mark.parametrize("probed", [True, False])
@pytest.mark.parametrize("status", ["draft", "frozen"])
def test_a_declared_level_verifies_as_a_draft_and_still_does_once_frozen(
        tmp_path, record, probed, status):
    """The study the gates ask for must be one that can run: a level and a
    budget, whether or not the workspace holds a probed record, and after
    the freeze as before it."""
    assert _study(tmp_path, record if probed else None, status=status,
                  reasoningEffort="low", reasoningMaxTokens=256) == []


@pytest.mark.parametrize("probed", [True, False])
@pytest.mark.parametrize("status", ["draft", "frozen"])
def test_off_and_no_declaration_at_all_are_both_refused(
        tmp_path, record, fixture, probed, status):
    refusal = fixture["refusals"]["effortOffUnavailable"]
    assert _study(tmp_path, record if probed else None, status=status,
                  reasoningEffort="off") == [refusal]
    assert _study(tmp_path, record if probed else None, status=status) == [refusal]
    # A level with no budget is refused for the budget, as on any model.
    problems = _study(tmp_path, record if probed else None, status=status,
                      reasoningEffort="low")
    assert len(problems) == 1 and "needs a reasoningMaxTokens" in problems[0]


@pytest.mark.parametrize("probed", [True, False])
def test_a_raw_completion_study_may_say_off(tmp_path, record, probed):
    for fields in ({"reasoningEffort": "off"}, {}):
        assert _study(tmp_path, record if probed else None,
                      promptMode=prompt_render.RAW_COMPLETION, **fields) == []


@pytest.mark.parametrize("probed", [True, False])
@pytest.mark.parametrize("effort", ["low", "off", None])
def test_an_answer_token_instrument_is_refused_with_one_true_repair(
        tmp_path, record, fixture, probed, effort):
    fields = {"outcomeInstruments": ["answerTokenLogprob"]}
    if effort is not None:
        fields["reasoningEffort"] = effort
    if effort == "low":
        fields["reasoningMaxTokens"] = 64
    problems = _study(tmp_path, record if probed else None, **fields)
    assert fixture["refusals"]["alwaysReasonsInstrument"] in problems
    # Never the sentence whose repair is "declare off", which this model
    # cannot do.
    assert not any("declare reasoningEffort off" in v for v in problems)


def test_other_models_keep_the_instrument_sentence_they_had():
    from steerlab_server.experiment.manifest import Manifest
    problems = Manifest.from_dict({
        "name": "s", "modelID": "Qwen/Qwen3-14B",
        "conditions": [{"name": "c", "slots": []}],
        "outcomeInstruments": ["answerTokenLogprob"],
        "reasoningEffort": "on", "reasoningMaxTokens": 64}).verify(root="/nonexistent")
    assert any("declare reasoningEffort off or use sampled answers" in v
               for v in problems)


def test_the_id_rule_knows_this_family_and_changes_no_other(fixture):
    view = mc.effective(mc.heuristic(MUSE))
    assert view.effort_only and not view.has_thinking_switch
    assert view.usable_efforts == list(mc.EFFORT_CANDIDATES)
    assert view.accepted_efforts == []
    for entry in fixture["heuristics"]:
        assert mc.heuristic(entry["modelID"])["recordHash"] == entry["recordHash"]
    for other in ("Qwen/Qwen3.8-27B", "google/gemma-3-27b-it", "openai/gpt-oss-20b"):
        assert not mc.effective(mc.heuristic(other)).effort_only


def test_an_overridden_switch_keeps_the_meaning_it_had(fixture):
    """A record whose switch a person overrode to unsupported, on a template
    that also reads the effort, is not read as effort-only: off renders
    nothing and a level is refused, as before."""
    overridden = mc.effective(next(
        r["record"] for r in fixture["records"]
        if r["label"] == "chatml-effort-switch-off"))
    assert overridden.effort_variable_read is True and not overridden.effort_only
    assert prompt_render.thinking_template_kwargs("x", "off", overridden) == {}
    assert prompt_render.reasoning_protocol_violations(
        effort="off", reasoning_max_tokens=None, model_id="x",
        capabilities=overridden) == []


def test_a_null_channel_or_clock_is_malformed_not_absent(record):
    for key in ("reasoningChannel", "clockVariable"):
        broken = {**record, "detected": {**record["detected"], key: None}}
        assert any(key in problem for problem in mc.validate_record(broken))


def test_an_answer_token_score_is_refused_where_it_would_read_the_reasoning(family):
    from steerlab_server.experiment import logprob
    model, _ = _scripted_model(family, SCRIPT)
    with pytest.raises(prompt_render.AnswerTokenUnscorable, match="sampled answers"):
        logprob.score_options(model, "hello", ["YES", "NO"], model_id=MUSE)


# --- 10. incremental decoding, on a byte-level tokenizer ---------------------


class _ByteTokenizer:
    """Ids 100.. are single UTF-8 bytes, so a character can span tokens, as
    it does in a byte-pair vocabulary. Lower ids are markers and decode to
    nothing."""

    def decode(self, ids, skip_special_tokens=True):
        return bytes(i - 100 for i in ids if i >= 100).decode("utf-8", errors="replace")


def _bytes(text):
    return [b + 100 for b in text.encode("utf-8")]


@pytest.mark.parametrize("reasoning, answer", [
    ("caf\u00e9 \u2014 \u65e5\u672c\u8a9e too", "na\u00efve \U0001f600 yes"),
    ("line one\nline two\n", "\u65e5\u672c"),
    ("a", "b"),
])
def test_a_character_that_spans_tokens_is_never_written_in_halves(reasoning, answer):
    header_self, header_user = _bytes(" to=self"), _bytes(" to=user")
    ids = (header_self + [MESSAGE] + _bytes(reasoning) + [EOM, START]
           + _bytes("assistant") + header_user + [MESSAGE] + _bytes(answer) + [EOT])
    tokenizer = _ByteTokenizer()
    whole = rc.render_ids(CHANNEL, tokenizer, ids, prompt_ids=PROMPT)
    assert whole == f"<think>\n{reasoning}\n</think>\n\n{answer}"
    streamer = rc.ChannelTextStreamer(tokenizer, CHANNEL)
    streamer.put(list(PROMPT))
    for token_id in ids:
        streamer.put([token_id])
    streamer.end()
    chunks = list(streamer)
    assert "".join(chunks) == whole
    assert not any("\ufffd" in chunk for chunk in chunks)
