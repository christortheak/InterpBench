"""A reasoning generation is scored by its ANSWER, never by its reasoning.

The review's case (E1): a model reasons "NO because the sky" and then answers
YES. Every reader that scores the answer — the categorical choice through
``execute_condition``, the generated-text battery back-end and grader, the
paired judge's inputs, and the re-read of stored choices — must read YES
(incorrect against a reference of NO), NO (correct), and, for a reply that
stops without an answer, nothing at all (missing, never credited).

Two shapes of reasoning model run through the real generation loop:

* the message channel (Muse Glimmer 1.5's grammar, the cross-engine fixture
  family ``message-channel``): reasoning is a separate message, and the
  engine writes it as a leading ``<think>`` block;
* the Qwen shape: the chat template opens ``<think>`` in the PROMPT, so the
  decoded output starts mid-reasoning and carries an orphan ``</think>``.

And the two cases that must not move: an ordinary response from a study whose
reasoning is off reads exactly as before even when it contains a tag, and an
answer that itself contains literal tags keeps them.
"""

from __future__ import annotations

import json
import os
from contextlib import closing
from pathlib import Path

import pytest

from steerlab_server.experiment import (battery, choice_reread,
                                        condition_execution, judicial,
                                        model_capabilities as mc,
                                        paired_judge, resume, runtime_backends,
                                        truncation_gate as tg)
from steerlab_server.experiment.manifest import Manifest
from test_reasoning_channel import FIXTURES, MUSE, _scripted_model

OPTIONS = ["YES", "NO"]
REFERENCE = "NO"
REASONING = ["NO", "because", "the", "sky"]
REVISION = "0" * 40

#: Muse Glimmer: a reasoning message, then (or not) an answer message.
CHANNEL_SCRIPTS = {
    "answers YES": (["to", "=", "self", "<|message|>", *REASONING, "<|eom|>",
                     "<|start|>", "assistant", "to", "=", "user", "<|message|>",
                     "YES", "<|eot|>"]),
    "answers NO": (["to", "=", "self", "<|message|>", *REASONING, "<|eom|>",
                    "<|start|>", "assistant", "to", "=", "user", "<|message|>",
                    "NO", "<|eot|>"]),
    "no answer": ["to", "=", "self", "<|message|>", *REASONING, "<|eot|>"],
}

#: The Qwen shape: the prompt opened ``<think>``; the reply closes it.
TAG_SCRIPTS = {
    "answers YES": [*REASONING, "</think>", "YES", "<|im_end|>"],
    "answers NO": [*REASONING, "</think>", "NO", "<|im_end|>"],
    "no answer": [*REASONING, "</think>", "<|im_end|>"],
}

#: What each case must read as: (choice, correct, status).
EXPECTED = {
    "answers YES": ("YES", False, "answered"),
    "answers NO": ("NO", True, "answered"),
    "no answer": (None, False, "noAnswer"),
}

TAG_MODEL = "example/tag-reasoner"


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


def _tag_model(family, script):
    """The Qwen shape on a real tiny model: the ``chatml-effort`` fixture
    template (it opens ``<think>`` in the prompt when thinking), a word-level
    tokenizer whose ``<think>``/``</think>`` are ordinary added tokens, and a
    next token forced from ``script``."""
    torch = pytest.importorskip("torch")
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from steerlab_server.steering.hooks import HookedModel
    from steerlab_server.steering.model_loader import SteeredModel

    specials = ["[PAD]", "[UNK]", "<|im_start|>", "<|im_end|>"]
    words = ["<think>", "</think>", "system", "user", "assistant", "hello",
             "YES", "NO", "because", "the", "sky", "Reasoning", "effort", ":",
             "low"]
    vocabulary = {token: index for index, token in enumerate(specials + words)}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
        eos_token="<|im_end|>", additional_special_tokens=["<|im_start|>"])
    tokenizer.add_tokens([AddedToken("<think>", special=False, normalized=False),
                          AddedToken("</think>", special=False, normalized=False)])
    tokenizer.chat_template = family["chatml-effort"]["template"]
    script_ids = [vocabulary[token] for token in script]

    class Scripted(LlamaForCausalLM):
        step = 0

        def forward(self, *args, **kwargs):
            out = super().forward(*args, **kwargs)
            forced = script_ids[min(self.step, len(script_ids) - 1)]
            self.step += 1
            out.logits[:, -1, :] = -1e9
            out.logits[:, -1, forced] = 0.0
            return out

    torch.manual_seed(0)
    lm = Scripted(LlamaConfig(
        vocab_size=len(vocabulary), hidden_size=8, intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=256, pad_token_id=0,
        eos_token_id=vocabulary["<|im_end|>"])).eval()
    return SteeredModel(model=lm, tokenizer=tokenizer, hooked=HookedModel(lm),
                        model_id=TAG_MODEL, revision=REVISION)


def _model(family, shape, script):
    if shape == "channel":
        model, _ = _scripted_model(family["message-channel"], script)
        return model
    return _tag_model(family, script)


def _manifest(model_id, *, effort="low", budget=32, answer_budget=18):
    raw = {"name": "answers", "modelID": model_id, "modelRevision": REVISION,
           "concepts": [], "conditions": [{"name": "baseline", "slots": []}],
           "seeds": [0], "temperature": 0.0, "maxTokens": answer_budget,
           "promptMode": "chatAssistant", "reasoningEffort": effort}
    if budget is not None:
        raw["reasoningMaxTokens"] = budget
    return Manifest.from_dict(raw)


def _run(tmp_path, model, manifest, label="run"):
    """One sampled generation of one choice item through the executor every
    study uses; its record."""
    eff = condition_execution.effective_ordinary_condition(
        manifest.conditions[0], {}, manifest)
    directory = Path(tmp_path) / label
    directory.mkdir(parents=True, exist_ok=True)
    item = {"id": "q1", "prompt": "hello", "options": list(OPTIONS),
            "target": REFERENCE}
    with closing(resume.GenerationWriter(str(directory))) as writer:
        condition_execution.execute_condition(
            model, eff, [item], writer, name="answers", manifest=manifest,
            experiment_hash="b" * 64, wants_choice=False, wants_sampled=True,
            reader_scorers=[], should_cancel=None, log=lambda _: None,
            root=str(tmp_path))
    [record] = [json.loads(line) for line in
                (directory / "generations.jsonl").read_text().splitlines()]
    return record


SHAPES = [("channel", MUSE, CHANNEL_SCRIPTS), ("tag", TAG_MODEL, TAG_SCRIPTS)]


def _records(tmp_path, family):
    """Every (shape, case) record, generated once per test that needs them."""
    out = {}
    for shape, model_id, scripts in SHAPES:
        for case, script in scripts.items():
            model = _model(family, shape, script)
            out[(shape, case)] = _run(tmp_path, model, _manifest(model_id),
                                      label=f"{shape}-{case}".replace(" ", "-"))
    return out


# --- 1. execute_condition -----------------------------------------------------


@pytest.mark.parametrize("case", list(EXPECTED))
@pytest.mark.parametrize("shape,model_id,scripts", SHAPES, ids=[s[0] for s in SHAPES])
def test_the_recorded_choice_is_read_from_the_answer(tmp_path, family, shape,
                                                     model_id, scripts, case):
    record = _run(tmp_path, _model(family, shape, scripts[case]),
                  _manifest(model_id))
    choice, correct, status = EXPECTED[case]
    assert record["parsedChoice"] == choice
    assert (record["parsedChoice"] == REFERENCE) is correct
    assert record["answerStatus"] == status
    # The literal record is kept whole, reasoning included.
    assert "because the sky" in record["output"]
    assert record[tg.RECORD_KEY] == tg.FINISH_STOP
    if status == "answered":
        assert record["answer"].strip() == choice
        assert "because" not in record["answer"]
    else:
        assert record["answer"] is None
    # The text metrics keep their meaning: the whole output.
    assert record["wordCount"] > 1


def test_a_study_whose_reasoning_is_off_reads_the_whole_reply_as_before(
        tmp_path, family):
    """An ordinary unstructured response is untouched, even when its text
    happens to contain a closing tag: the choice is the whole reply's, and the
    record gains no key."""
    model = _tag_model(family, ["NO", "</think>", "YES", "<|im_end|>"])
    record = _run(tmp_path, model, _manifest(TAG_MODEL, effort="off", budget=None))
    assert "answerStatus" not in record and "answer" not in record
    assert record["parsedChoice"] == judicial.parse_choice(record["output"], OPTIONS)


def test_an_answer_that_contains_literal_tags_keeps_them(tmp_path, family):
    """Only a LEADING block is reasoning. Tags written inside the visible
    answer are content."""
    model = _tag_model(family, ["because", "</think>", "YES", "<think>", "NO",
                                "</think>", "<|im_end|>"])
    record = _run(tmp_path, model, _manifest(TAG_MODEL))
    assert record["answerStatus"] == "answered"
    assert "<think>" in record["answer"] and "</think>" in record["answer"]
    assert "because" not in record["answer"]
    assert record["parsedChoice"] == judicial.parse_choice(record["answer"], OPTIONS)


def test_a_reply_cut_off_inside_its_reasoning_has_no_answer(tmp_path, family):
    model = _model(family, "channel", CHANNEL_SCRIPTS["answers YES"])
    record = _run(tmp_path, model, _manifest(MUSE, budget=6))
    assert record[tg.RECORD_KEY] == tg.FINISH_LENGTH_IN_REASONING
    assert record["answerStatus"] == "cutOffInReasoning"
    assert record["parsedChoice"] is None


# --- 2. the generated-text battery back-end and grader -------------------------


def _spec():
    return battery.BatterySpec(
        path="prompts/batteries/answers.json", digest="0" * 64,
        format_version=battery.FORMAT_LEGACY, scoring=battery.SCORING_GENERATED,
        max_tokens=18, prompt_mode="chatAssistant", system_prompt=None,
        qwen_thinking_enabled=True, items=[])


@pytest.mark.parametrize("case", list(EXPECTED))
@pytest.mark.parametrize("shape,model_id,scripts", SHAPES, ids=[s[0] for s in SHAPES])
def test_the_battery_grades_the_answer(family, shape, model_id, scripts, case):
    model = _model(family, shape, scripts[case])
    generate_fn, choice_fn = runtime_backends.battery_backends(model, model_id, [])
    arming = battery.BatteryArming(prompt_mode="chatAssistant", system_prompt=None,
                                   qwen_thinking_enabled=True, max_tokens=18,
                                   isolated=False)
    item = {"prompt": "hello", "answer": REFERENCE, "grading": "yes_no"}
    fields = battery.score_item(_spec(), item, arming, generate_fn=generate_fn,
                                choice_fn=choice_fn)
    _choice, correct, status = EXPECTED[case]
    assert fields["correct"] is correct
    assert fields["answerStatus"] == status
    assert "because the sky" in fields["output"]


def test_the_grader_reads_an_unstructured_reply_whole():
    arming = battery.BatteryArming(prompt_mode="chatAssistant", system_prompt=None,
                                   qwen_thinking_enabled=False, max_tokens=18,
                                   isolated=False)
    item = {"prompt": "hello", "answer": "NO", "grading": "yes_no"}
    fields = battery.score_item(
        _spec(), item, arming, generate_fn=lambda _p, _a: "NO </think> YES",
        choice_fn=None)
    assert fields == {"scoring": battery.SCORING_GENERATED,
                      "output": "NO </think> YES", "correct": True}


# --- 3. the paired judge's inputs ----------------------------------------------


def _pair_inputs(baseline, variant, facts=None):
    generations = [{**baseline, "condition": "baseline"},
                   {**variant, "condition": "steered"}]
    kwargs = {} if facts is None else {"facts": facts}
    [pair] = paired_judge._pair_generations(generations, **kwargs)
    return pair["baseline"], pair["variant"]


def _legacy(record):
    """The same record as an engine before the answer fields wrote it."""
    return {k: v for k, v in record.items() if k not in ("answer", "answerStatus")}


@pytest.mark.parametrize("shape", ["channel", "tag"])
def test_both_sides_of_the_judge_read_the_answer(tmp_path, family, shape):
    from steerlab_server.experiment import answer_reading
    records = _records(tmp_path, family)
    facts = answer_reading.RunFacts(effort="low")
    for legacy in (False, True):
        shape_of = _legacy if legacy else (lambda r: r)
        kwargs = {"facts": facts} if legacy else {}
        baseline, variant = _pair_inputs(
            shape_of(records[(shape, "answers NO")]),
            shape_of(records[(shape, "answers YES")]), **kwargs)
        assert baseline.strip() == "NO" and variant.strip() == "YES"
        baseline, variant = _pair_inputs(
            shape_of(records[(shape, "answers NO")]),
            shape_of(records[(shape, "no answer")]), **kwargs)
        assert baseline.strip() == "NO" and variant == ""
        assert "because" not in baseline + variant


def test_the_judge_reads_an_unstructured_record_whole():
    record = {"promptID": "q1", "sampleIndex": 0, "output": "NO </think> YES"}
    assert _pair_inputs(record, record) == ("NO </think> YES", "NO </think> YES")


# --- 4. the re-read -------------------------------------------------------------


def _reread_workspace(tmp_path, records, *, effort="low"):
    root = tmp_path / "ws"
    text = json.dumps({"id": "q1", "prompt": "hello", "options": OPTIONS,
                       "target": REFERENCE}) + "\n"
    import hashlib
    settings = {"name": "answers", "modelID": MUSE, "concepts": [],
                "taskPromptsFile": "prompts/tasks/answers.jsonl",
                "taskPromptsHash": hashlib.sha256(text.encode()).hexdigest(),
                "conditions": [{"name": "baseline", "slots": []}],
                "reasoningEffort": effort, "reasoningMaxTokens": 32}
    (root / "prompts" / "tasks").mkdir(parents=True)
    (root / "prompts" / "tasks" / "answers.jsonl").write_text(text)
    run_dir = root / "runs" / "20261219T000000000-exp-answers-run"
    run_dir.mkdir(parents=True)
    (run_dir / "experiment.json").write_text(json.dumps(settings))
    (run_dir / "generations.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n")
    return str(root), str(run_dir)


@pytest.mark.parametrize("legacy", [False, True], ids=["recorded", "text-only"])
@pytest.mark.parametrize("shape", ["channel", "tag"])
def test_the_reread_reads_the_answer_and_says_where_it_differs(
        tmp_path, family, shape, legacy):
    produced = _records(tmp_path, family)
    cases = list(EXPECTED)
    stored = []
    for index, case in enumerate(cases):
        record = dict(produced[(shape, case)])
        # What an engine that read the whole string stored.
        record["parsedChoice"] = judicial.parse_choice(record["output"], OPTIONS)
        record["sampleIndex"] = index
        stored.append(_legacy(record) if legacy else record)
    assert [r["parsedChoice"] for r in stored] == ["NO", "NO", "NO"]
    root, run_dir = _reread_workspace(tmp_path, stored)
    report = choice_reread.check(run_dir, root)
    records = [dict(r) for r in stored]
    _records_out, stamp = choice_reread.for_analysis(run_dir, records, root)
    assert [r["parsedChoice"] for r in records] == [EXPECTED[c][0] for c in cases]
    assert report["total"]["changedToOtherOption"] == 1
    assert report["total"]["changedToNoAnswer"] == 1
    reading = report["answerReading"]
    assert reading["total"]["readFromAnswer"] == 3
    assert reading["total"]["noAnswer"] == 1
    assert reading["total"]["answerDiffersFromWholeReply"] == 2
    assert stamp["answerReading"] == reading
    # The stored values stay in the run.
    on_disk = [json.loads(line) for line in
               Path(run_dir, "generations.jsonl").read_text().splitlines()]
    assert [r["parsedChoice"] for r in on_disk] == ["NO", "NO", "NO"]


def test_the_reread_of_a_study_whose_reasoning_is_off_is_unchanged(tmp_path):
    record = {"condition": "baseline", "promptID": "q1", "sampleIndex": 0,
              "output": "NO </think> YES", "finishReason": "stop",
              "parsedChoice": judicial.parse_choice("NO </think> YES", OPTIONS)}
    root, run_dir = _reread_workspace(tmp_path, [record], effort="off")
    report = choice_reread.check(run_dir, root)
    assert report["total"]["unchanged"] == 1
    assert "answerReading" not in report


# --- 5. the attention check -----------------------------------------------------


@pytest.mark.parametrize("shape", ["channel", "tag"])
def test_an_attention_check_grades_the_answer(tmp_path, family, shape):
    from steerlab_server.experiment import exclusions
    records = _records(tmp_path, family)
    rules = [{"rule": exclusions.RULE_FAILED_ATTENTION_CHECK}]
    checks = {"q1": {"expected": REFERENCE, "grading": "yes_no"}}
    fired = {case: exclusions._fired_rules(records[(shape, case)], rules, checks)
             for case in EXPECTED}
    assert fired == {"answers YES": [exclusions.RULE_FAILED_ATTENTION_CHECK],
                     "answers NO": [],
                     "no answer": [exclusions.RULE_FAILED_ATTENTION_CHECK]}
