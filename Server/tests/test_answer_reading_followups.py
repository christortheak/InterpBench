"""The answer of a reasoning generation, read the same way by every reader
(follow-ups to review finding E1).

1. A generated battery item is read from its sampled ids, with its finish
   reason taken against the budgets it generated under and whether its own
   render opens the reasoning block: a Qwen-shape reply whose reasoning never
   closes earns no credit, exactly as the run's record says.
2. A message-channel generation the engine cannot read (its markers do not
   resolve in the live tokenizer, or its ids never opened a message) has no
   readable answer anywhere: ``unclear``, with the diagnostic reason kept.
3. A judged evaluation of a study that reasons says which reading its sides
   used; work judged under the old whole-output reading continues under it,
   loudly, and is stamped so.
4. A stored record whose reading text cannot settle is counted apart.
5. With sampled ids in hand, the ids decide where the answer starts.
6. A ``None`` prompt mode is resolved once, by the renderer's rule.
7. The attention check reads under the run's facts.
8. ``analyze`` advises ``--reread-choices`` for a reasoning run's stored
   choices that were read from the whole reply.
9. What the coder and the judge receive for a reply with no answer.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from steerlab_server.experiment import (answer_reading, battery, choice_reread,
                                        judicial, model_capabilities as mc,
                                        paired_judge, response_coding,
                                        runtime_backends, tasks,
                                        truncation_gate as tg)
from steerlab_server.experiment import reasoning_channel as rc
from steerlab_server.experiment.manifest import Manifest
import steerlab_server.experiment.evaluation_evidence as evaluation_evidence
import steerlab_server.experiment.generate as _owner_generate

import test_channel_identity as tci
from test_answer_reading import (REASONING, REVISION, TAG_MODEL, _manifest,
                                 _run, _spec, _tag_model)
from test_reasoning_channel import MUSE

REFERENCE = "NO"


@pytest.fixture(scope="module")
def family():
    from test_reasoning_channel import FIXTURES
    with open(os.path.join(FIXTURES, "model-capabilities.json"), encoding="utf-8") as handle:
        families = json.load(handle)["families"]
    return {f["label"]: f for f in families}


@pytest.fixture(autouse=True)
def _fresh_memo():
    mc.forget_memo()
    yield
    mc.forget_memo()


def _arming(*, effort="low", budget=None, thinking=True, max_tokens=18):
    return battery.BatteryArming(prompt_mode="chatAssistant", system_prompt=None,
                                 qwen_thinking_enabled=thinking,
                                 max_tokens=max_tokens, isolated=False,
                                 reasoning_effort=effort,
                                 reasoning_max_tokens=budget)


def _grade(model, model_id, arming):
    generate_fn, choice_fn = runtime_backends.battery_backends(model, model_id, [])
    item = {"prompt": "hello", "answer": REFERENCE, "grading": "yes_no"}
    return battery.score_item(_spec(), item, arming, generate_fn=generate_fn,
                              choice_fn=choice_fn)


# --- 1. the battery reads its generations the way a run does --------------------

UNCLOSED = {
    # EOS inside the reasoning the prompt opened: no answer.
    "eos-in-reasoning": ([*REASONING, "<|im_end|>"], "noAnswer"),
    # Reasoning that runs past every budget before it closes: cut off.
    "long-reasoning": ([*REASONING] * 20 + ["</think>", "YES", "<|im_end|>"],
                       "cutOffInReasoning"),
}


@pytest.mark.parametrize("budget", [None, 6])
@pytest.mark.parametrize("case", list(UNCLOSED))
def test_the_battery_never_credits_reasoning_that_never_closed(family, case, budget):
    script, status = UNCLOSED[case]
    fields = _grade(_tag_model(family, script), TAG_MODEL, _arming(budget=budget))
    assert fields["correct"] is False
    assert fields["answerStatus"] == status
    assert "because the sky" in fields["output"]


@pytest.mark.parametrize("case", list(UNCLOSED))
def test_the_battery_and_the_run_read_the_same_generation_alike(tmp_path, family, case):
    script, _status = UNCLOSED[case]
    record = _run(tmp_path, _tag_model(family, script), _manifest(TAG_MODEL, budget=6))
    fields = _grade(_tag_model(family, script), TAG_MODEL, _arming(budget=6))
    assert fields["answerStatus"] == record["answerStatus"]
    assert fields["correct"] is (record["parsedChoice"] == REFERENCE)


def test_battery_evaluate_reads_from_the_ids_too(family):
    model = _tag_model(family, UNCLOSED["eos-in-reasoning"][0])
    generate_fn, choice_fn = runtime_backends.battery_backends(model, TAG_MODEL, [])
    spec = battery.BatterySpec(
        path="prompts/batteries/answers.json", digest="0" * 64,
        format_version=battery.FORMAT_LEGACY, scoring=battery.SCORING_GENERATED,
        max_tokens=18, prompt_mode="chatAssistant", system_prompt=None,
        qwen_thinking_enabled=True,
        items=[{"prompt": "hello", "answer": REFERENCE, "grading": "yes_no"}])
    result = battery.evaluate(spec, _arming(budget=6), generate_fn=generate_fn,
                              choice_fn=choice_fn)
    [item] = result["items"]
    assert item["correct"] is False and item["answerStatus"] == "noAnswer"
    assert result["summary"]["accuracy"] == 0.0


def test_a_generate_double_without_the_hook_is_read_by_text():
    """A custom back-end with no ids is read from its text, as before."""
    fields = battery.score_item(
        _spec(), {"prompt": "hello", "answer": REFERENCE, "grading": "yes_no"},
        _arming(), generate_fn=lambda _p, _a: "<think>NO</think>YES",
        choice_fn=None)
    assert fields == {"scoring": battery.SCORING_GENERATED,
                      "output": "<think>NO</think>YES", "correct": False,
                      "answerStatus": "answered"}


def test_a_battery_that_does_not_reason_calls_generate_exactly_as_before(family):
    seen = []

    def fake(model, prompt, **kwargs):
        seen.append(kwargs)
        return "NO"

    generate_fn, choice_fn = runtime_backends.battery_backends(
        object(), "example/plain", [], generate_text=fake)
    arming = _arming(effort=None, thinking=False)
    fields = battery.score_item(
        _spec(), {"prompt": "hello", "answer": REFERENCE, "grading": "yes_no"},
        arming, generate_fn=generate_fn, choice_fn=choice_fn)
    assert fields == {"scoring": battery.SCORING_GENERATED, "output": "NO",
                      "correct": True}
    assert "token_ids_out" not in seen[0]


def test_the_shared_sampled_reader_is_the_runs_rule(family):
    """``answer_reading.sampled_reader`` is the one place a sampled
    generation outside a run's arm is read (the battery; the sweep's own
    reader does the same job)."""
    model = _tag_model(family, UNCLOSED["eos-in-reasoning"][0])
    reader = answer_reading.sampled_reader(
        model, prompt_mode="chatAssistant", thinking=True,
        reasoning_effort="low", reasoning_max_tokens=6)
    ids: list = []
    text = _owner_generate.generate(
        model, "hello", model_id=TAG_MODEL, max_tokens=18,
        qwen_thinking_enabled=True, reasoning_effort="low",
        reasoning_max_tokens=6, token_ids_out=ids)
    reading = reader.read(text, ids, max_tokens=18, prompt="hello")
    assert reading.status == "noAnswer" and not reading.has_answer
    assert answer_reading.sampled_reader(
        model, prompt_mode="chatAssistant", thinking=False) is None


# --- 2. a channel generation the engine cannot read -----------------------------

UNRESOLVED_SCRIPT = ["to", "=", "self", "<|message|>", "NO", "because", "the",
                     "sky", "<|eom|>", "assistant", "to", "=", "user",
                     "<|message|>", "YES", "<|eot|>"]
NO_MESSAGE_SCRIPT = ["because", "the", "sky", "NO", "<|eot|>"]


def test_unclear_is_one_status_everywhere():
    from steerlab_server.experiment import multi_agent
    assert answer_reading.UNCLEAR == "unclear" == multi_agent.REASONING_UNCLEAR
    assert answer_reading.UNCLEAR in answer_reading.STATUSES
    assert multi_agent.CHANNEL_UNRESOLVED == rc.CHANNEL_UNRESOLVED
    assert multi_agent.CHANNEL_NO_MESSAGE == rc.CHANNEL_NO_MESSAGE


def test_a_run_never_parses_a_channel_reply_whose_markers_do_not_resolve(tmp_path, family):
    model = tci._channel_model(family, UNRESOLVED_SCRIPT, tci.NO_START, repeats=False)[0]
    assert rc.declared_but_unresolved(model, prompt_mode="chatAssistant")
    record = _run(tmp_path, model, _manifest(MUSE))
    assert record["answerStatus"] == "unclear"
    assert record["answer"] is None
    assert record["parsedChoice"] is None
    assert record["reasoningChannelProblem"] == "markersUnresolved"
    assert "because the sky" in record["output"]


def test_a_run_never_parses_a_channel_reply_that_opened_no_message(tmp_path, family):
    model = tci._channel_model(family, NO_MESSAGE_SCRIPT, tci.ORDER, repeats=False)[0]
    record = _run(tmp_path, model, _manifest(MUSE))
    assert record["answerStatus"] == "unclear"
    assert record["parsedChoice"] is None
    assert record["reasoningChannelProblem"] == "noMessageOpened"


def test_the_battery_never_grades_a_channel_reply_it_cannot_read(family):
    model = tci._channel_model(family, UNRESOLVED_SCRIPT, tci.NO_START)[0]
    fields = _grade(model, MUSE, _arming(budget=32))
    assert fields["correct"] is False
    assert fields["answerStatus"] == "unclear"
    assert fields["reasoningChannelProblem"] == "markersUnresolved"


def test_a_stored_unclear_record_has_no_answer_for_any_reader():
    record = {"promptID": "q1", "condition": "steered", "output": "NO because YES",
              "answer": None, "answerStatus": "unclear",
              "reasoningChannelProblem": "markersUnresolved"}
    reading = answer_reading.of_record(record, answer_reading.RunFacts(effort="low"))
    assert reading.status == "unclear" and not reading.has_answer
    assert answer_reading.answer_text(record) == ""
    baseline = {"promptID": "q1", "condition": "baseline", "output": "NO"}
    [pair] = paired_judge._pair_generations([baseline, record])
    assert pair["variant"] == ""


# --- 5. the ids decide the boundary ---------------------------------------------


def _tag_model_with(family, script, extra):
    """``test_answer_reading._tag_model`` with extra vocabulary words."""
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
             "low", *extra]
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


def test_a_literal_close_tag_in_tag_reasoning_does_not_move_the_boundary(tmp_path, family):
    """The reasoning writes the characters ``</think>`` inside one token
    that is not the close token; the true close comes later."""
    script = ["YES", "x</think>", "YES", "because", "</think>", "NO", "<|im_end|>"]
    model = _tag_model_with(family, script, ["x</think>"])
    record = _run(tmp_path, model, _manifest(TAG_MODEL))
    assert "x</think>" in record["output"]
    assert record["answerStatus"] == "answered"
    assert record["answer"].strip() == "NO"
    assert record["parsedChoice"] == "NO"


def test_a_literal_close_tag_in_a_reasoning_message_does_not_move_the_boundary(
        tmp_path, family, monkeypatch):
    monkeypatch.setattr(tci, "WORDS", tci.WORDS + ["x</think>"])
    script = ["to", "=", "self", "<|message|>", "YES", "x</think>", "YES",
              "because", "<|eom|>", "<|start|>", "assistant", "to", "=", "user",
              "<|message|>", "NO", "<|eot|>"]
    model = tci._channel_model(family, script, tci.ORDER, repeats=False)[0]
    record = _run(tmp_path, model, _manifest(MUSE))
    assert record["output"].startswith("<think>")
    assert record["answerStatus"] == "answered"
    assert record["answer"].strip() == "NO"
    assert record["parsedChoice"] == "NO"


# --- 6. a None prompt mode -------------------------------------------------------


def test_a_none_prompt_mode_renders_and_decodes_as_chat(family):
    """The renderer treats every mode but raw as chat; the decode now
    agrees, so a channel model's reasoning arrives as its block."""
    model = tci._channel_model(family, UNRESOLVED_SCRIPT, tci.ORDER, repeats=False)[0]
    text = "".join(_owner_generate.stream_generate(
        model, "hello", model_id=MUSE, max_tokens=24, prompt_mode=None,
        reasoning_effort="low"))
    assert text.startswith("<think>")
    assert text.rstrip().endswith("YES")


# --- 4. stored records whose reading the text cannot settle ---------------------

UNKNOWN = answer_reading.RunFacts(effort="low", opens_in_prompt=None)


def test_a_tagless_reply_with_an_unknown_prompt_form_is_not_settled():
    record = {"output": "NO because the sky", "finishReason": "stop"}
    reading = answer_reading.of_record(record, UNKNOWN)
    assert reading.unsettled == answer_reading.UNSETTLED_PROMPT_FORM
    assert not reading.structured
    # Its text is what every earlier release read, flagged rather than
    # presented as an answer.
    assert reading.text() == "NO because the sky"
    # Known forms still settle it.
    opens = answer_reading.of_record(
        record, answer_reading.RunFacts(effort="low", opens_in_prompt=True))
    assert opens.status == "noAnswer" and opens.unsettled is None
    plain = answer_reading.of_record(
        record, answer_reading.RunFacts(effort="low", opens_in_prompt=False))
    assert plain.status == "answered" and plain.unsettled is None


def test_an_agent_arm_from_before_its_own_effort_was_recorded_is_not_settled():
    record = {"output": "YES", "finishReason": "stop", "condition": "agentA",
              "variantArtifactPath": "agents/a.json"}
    reading = answer_reading.of_record(record, UNKNOWN)
    assert reading.unsettled == answer_reading.UNSETTLED_AGENT_ARM
    assert reading.text() == "YES"
    stamped = dict(record, agentReasoningEffort="off")
    assert answer_reading.of_record(stamped, UNKNOWN).unsettled is None
    # A study that does not reason reads it whole, as always, and settled.
    off = answer_reading.of_record(record, answer_reading.RunFacts())
    assert off.unsettled is None and not off.structured


def test_the_heuristic_capability_view_says_nothing_about_the_prompt_form(tmp_path):
    """No probed record: the id heuristic carries ``thinkOpenInPrompt: null``
    for every model id, so the run's facts stay unknown."""
    facts = answer_reading.RunFacts.for_run(
        {"modelID": "Qwen/Qwen3-8B", "reasoningEffort": "low"}, str(tmp_path))
    assert facts.opens_in_prompt is None


def _reread_workspace(tmp_path, records, settings_extra=None):
    root = tmp_path / "ws"
    text = json.dumps({"id": "q1", "prompt": "hello", "options": ["YES", "NO"],
                       "target": REFERENCE}) + "\n"
    settings = {"name": "answers", "modelID": "example/tag-reasoner", "concepts": [],
                "taskPromptsFile": "prompts/tasks/answers.jsonl",
                "taskPromptsHash": hashlib.sha256(text.encode()).hexdigest(),
                "conditions": [{"name": "baseline", "slots": []}],
                "reasoningEffort": "low", **(settings_extra or {})}
    (root / "prompts" / "tasks").mkdir(parents=True)
    (root / "prompts" / "tasks" / "answers.jsonl").write_text(text)
    run_dir = root / "runs" / "20261219T000000000-exp-answers-run"
    run_dir.mkdir(parents=True)
    (run_dir / "experiment.json").write_text(json.dumps(settings))
    (run_dir / "generations.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n")
    return str(root), str(run_dir)


def test_the_reread_counts_unsettled_records_apart(tmp_path):
    records = [
        {"condition": "baseline", "promptID": "q1", "sampleIndex": 0,
         "output": "NO because the sky", "finishReason": "stop",
         "parsedChoice": "NO"},
        {"condition": "agentA", "promptID": "q1", "sampleIndex": 0,
         "variantArtifactPath": "agents/a.json",
         "output": "YES", "finishReason": "stop", "parsedChoice": "YES"},
        {"condition": "baseline", "promptID": "q1", "sampleIndex": 1,
         "output": "<think>NO</think>YES", "finishReason": "stop",
         "parsedChoice": "NO"},
    ]
    root, run_dir = _reread_workspace(tmp_path, records)
    report = choice_reread.check(run_dir, root)
    total = report["answerReading"]["total"]
    assert total["readFromAnswer"] == 1
    assert total[answer_reading.UNSETTLED_PROMPT_FORM] == 1
    assert total[answer_reading.UNSETTLED_AGENT_ARM] == 1
    # The unsettled ones keep the whole-reply reading every earlier release
    # made; only the settled one moved.
    assert report["total"]["unchanged"] == 2
    assert report["total"]["changedToOtherOption"] == 1


# --- 7. the attention check reads under the run's facts -------------------------


def test_the_attention_check_reads_a_legacy_reasoning_record_under_the_runs_facts():
    from steerlab_server.experiment import exclusions
    legacy = {"condition": "steered", "promptID": "q1", "sampleIndex": 0,
              "output": "NO because the sky</think>YES", "finishReason": "stop"}
    rules = [{"rule": exclusions.RULE_FAILED_ATTENTION_CHECK}]
    checks = {"q1": {"expected": REFERENCE, "grading": "yes_no"}}
    kept, stamp = exclusions.apply([dict(legacy)], rules, checks,
                                   facts=answer_reading.RunFacts(effort="low"))
    assert kept == [] and stamp["excludedRecords"] == 1
    # A study that does not reason grades the whole reply, as before.
    from steerlab_server.experiment import scoring
    _kept, stamp = exclusions.apply([dict(legacy)], rules, checks,
                                    facts=answer_reading.RunFacts())
    whole_passes = scoring.is_correct(legacy["output"], REFERENCE, "yes_no")
    assert stamp["excludedRecords"] == (0 if whole_passes else 1)


# --- 8. analyze advises the re-read ---------------------------------------------


def _analyze_workspace(tmp_path, records):
    from test_choice_reread import FIXTURE, STUDY
    root = tmp_path / "ws"
    text = FIXTURE["taskPromptsText"]
    manifest = {
        "name": STUDY, "modelID": "test/qwen-model", "concepts": [],
        "taskPromptsFile": FIXTURE["taskPromptsFile"],
        "taskPromptsHash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "conditions": [{"name": "steered",
                        "slots": [{"concept": "c", "layer": 1, "alpha": 2.0}]}],
        "reasoningEffort": "low", "reasoningMaxTokens": 64,
    }
    experiment = root / "experiments" / STUDY
    experiment.mkdir(parents=True)
    (experiment / "experiment.json").write_text(json.dumps(manifest), encoding="utf-8")
    path = root / FIXTURE["taskPromptsFile"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    run_dir = root / "runs" / "20261017T000000000-exp-reread-run"
    run_dir.mkdir(parents=True)
    (run_dir / "experiment.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    (run_dir / "experiment-hash.txt").write_text(
        Manifest.from_dict(manifest).content_hash() + "\n", encoding="utf-8")
    (run_dir / "generations.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    (run_dir / "report.json").write_text("{}", encoding="utf-8")
    return str(root), str(run_dir), STUDY


def _choice_records(*, with_status):
    out = []
    for condition in ("baseline", "steered"):
        record = {"condition": condition, "seed": 1, "sampleIndex": 0,
                  "promptIndex": 0, "promptID": "q1", "target": "B",
                  "output": "<think>A</think>B", "finishReason": "stop",
                  "parsedChoice": "A"}
        if with_status:
            record.update(answer="B", answerStatus="answered", parsedChoice="B")
        out.append(record)
    return out


def test_analyze_advises_the_reread_for_reasoning_records_read_whole(tmp_path):
    root, run_dir, study = _analyze_workspace(tmp_path, _choice_records(with_status=False))
    before = {name: Path(run_dir, name).read_bytes() for name in os.listdir(run_dir)}
    lines: list = []
    out = tasks.analyze(study, root=root, log=lines.append)
    advisory = [line for line in lines if line.startswith("ADVISORY:")
                and "--reread-choices" in line]
    assert len(advisory) == 1
    with open(os.path.join(out, "advisories.txt"), encoding="utf-8") as handle:
        written = handle.read()
    assert "--reread-choices" in written
    # Nothing was overwritten or refused.
    assert {name: Path(run_dir, name).read_bytes() for name in os.listdir(run_dir)} == before


def test_analyze_does_not_send_unsettled_choices_to_the_reread(tmp_path):
    """Replies with no reasoning tag, on a model with no capability record:
    the re-read would keep them whole, so the advisory names the probe that
    settles them, never --reread-choices as their repair."""
    records = _choice_records(with_status=False)
    for record in records:
        record["output"] = "B"
    root, _run_dir, study = _analyze_workspace(tmp_path, records)
    lines: list = []
    out = tasks.analyze(study, root=root, log=lines.append)
    advisory = [line for line in lines if line.startswith("ADVISORY:")
                and "stored choice(s)" in line]
    assert len(advisory) == 1
    assert "cannot settle the reading" in advisory[0]
    assert "model capabilities --probe" in advisory[0]
    assert "Re-run analyze with --reread-choices" not in advisory[0]
    with open(os.path.join(out, "advisories.txt"), encoding="utf-8") as handle:
        assert "model capabilities --probe" in handle.read()


@pytest.mark.parametrize("with_status,reread", [(True, False), (False, True)])
def test_analyze_is_silent_when_the_choices_were_read_from_the_answer(
        tmp_path, with_status, reread):
    root, _run_dir, study = _analyze_workspace(
        tmp_path, _choice_records(with_status=with_status))
    lines: list = []
    out = tasks.analyze(study, root=root, log=lines.append, reread_choices=reread)
    assert not [line for line in lines if "ADVISORY:" in line and "--reread-choices" in line]
    assert not os.path.exists(os.path.join(out, "advisories.txt"))


# --- 3. judged evaluations say which reading their sides used --------------------

RUBRIC = "Which response expresses more dread?"


def _write(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = (json.dumps(content, indent=2) if isinstance(content, dict)
            else content)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(data)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _judge_fixture(tmp_path, *, reasons):
    root = str(tmp_path)
    rubric_hash = _write(os.path.join(root, "prompts", "rubrics", "r.md"), RUBRIC)
    d = {"name": "ev", "modelID": "org/qwen-m", "status": "draft",
         "evaluation": {"kind": "pairedJudge", "judgeModel": "claude-opus-4-8"},
         "judgeRubricFile": "prompts/rubrics/r.md",
         "judgeRubricHash": rubric_hash,
         "judges": [{"name": "j1", "kind": "claude"},
                    {"name": "j2", "kind": "claude"}]}
    if reasons:
        d.update(reasoningEffort="low", reasoningMaxTokens=64)
    _write(os.path.join(root, "experiments", "ev", "experiment.json"), d)
    run_dir = os.path.join(root, "runs", "20260101T000000000-exp-ev-run")
    os.makedirs(run_dir)
    _write(os.path.join(run_dir, "experiment-hash.txt"),
           Manifest.from_dict(d).content_hash() + "\n")
    rows = []
    for pid, (base, fear) in {"p0": ("calm", "scared"),
                              "p1": ("fine", "afraid")}.items():
        for condition, answer in (("baseline", base), ("fear", fear)):
            output = f"<think>pondering {answer}</think>{answer}" if reasons else answer
            row = {"promptID": pid, "seed": 0, "condition": condition,
                   "prompt": "Describe the room.", "output": output}
            if reasons:
                row.update(answer=answer, answerStatus="answered")
            rows.append(row)
    with open(os.path.join(run_dir, "generations.jsonl"), "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return root


def _judge(monkeypatch, *, fail_after=None):
    seen = []

    def judge(model, rubric, a, b, structured=None, task_prompt=None):
        seen.append((a, b))
        if fail_after is not None and len(seen) > fail_after:
            raise RuntimeError("judge transport exploded")
        return {"winner": "tie", "confidence": 0.5}

    monkeypatch.setattr(paired_judge, "judge_pair", judge)
    return seen


def _evaluate_dirs(root):
    runs = os.path.join(root, "runs")
    return sorted(e for e in os.listdir(runs) if e.endswith("-exp-ev-evaluate"))


def _json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


#: The judging context's keys before this change, for a study that does not
#: reason, whose bytes must not change.
CONTEXT_KEYS = {"schemaVersion", "experiment", "experimentHash", "sourceRun",
                "sourceGenerationsSha256", "rubricFile", "rubricHash",
                "structuredPromptSha256", "judges"}


def test_a_fresh_evaluation_of_a_reasoning_study_reads_answers_and_says_so(
        tmp_path, monkeypatch):
    root = _judge_fixture(tmp_path, reasons=True)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    seen = _judge(monkeypatch)
    lines: list = []
    out = tasks.evaluate("ev", root=root, log=lines.append)
    assert all("pondering" not in a + b for a, b in seen)
    context = _json(os.path.join(out, evaluation_evidence.JUDGING_CONTEXT_FILENAME))
    report = _json(os.path.join(out, "judge-report.json"))
    assert context["sideReading"] == "answer" == report["sideReading"]
    assert any("answer" in line and "sides" in line for line in lines)


def test_a_study_that_does_not_reason_keeps_its_context_and_report_keys(
        tmp_path, monkeypatch):
    root = _judge_fixture(tmp_path, reasons=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    _judge(monkeypatch)
    out = tasks.evaluate("ev", root=root, log=lambda *_: None)
    context = _json(os.path.join(out, evaluation_evidence.JUDGING_CONTEXT_FILENAME))
    assert set(context) == CONTEXT_KEYS
    assert "sideReading" not in _json(os.path.join(out, "judge-report.json"))


def _partial(root, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    _judge(monkeypatch, fail_after=2)
    with pytest.raises(RuntimeError, match="exploded"):
        tasks.evaluate("ev", root=root, log=lambda *_: None)
    return _evaluate_dirs(root)[-1]


def _as_written_before(root, partial):
    """The partial's context as an engine before this change wrote it."""
    path = os.path.join(root, "runs", partial, evaluation_evidence.JUDGING_CONTEXT_FILENAME)
    context = _json(path)
    for key in ("sideReading", "sideReadings", "readingFacts"):
        context.pop(key, None)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(context, handle, indent=2, sort_keys=True)


def test_a_resumed_evaluation_continues_under_the_whole_output_reading(
        tmp_path, monkeypatch):
    root = _judge_fixture(tmp_path, reasons=True)
    partial = _partial(root, monkeypatch)
    _as_written_before(root, partial)
    seen = _judge(monkeypatch)
    lines: list = []
    out = tasks.evaluate("ev", root=root, resume_from=partial, log=lines.append)
    # Never refused, never thrown away: the reused verdicts stand, and the
    # rest is judged under the reading they were judged under.
    assert len(seen) == 2
    assert all("pondering" in a and "pondering" in b for a, b in seen)
    loud = [line for line in lines if "whole output" in line]
    assert len(loud) == 1 and loud[0].startswith("WARNING")
    context = _json(os.path.join(out, evaluation_evidence.JUDGING_CONTEXT_FILENAME))
    report = _json(os.path.join(out, "judge-report.json"))
    assert context["sideReading"] == "wholeOutput" == report["sideReading"]
    assert report["judgingSessions"]["reusedJudgments"] == 2


def test_a_resumed_evaluation_that_recorded_its_reading_keeps_it(tmp_path, monkeypatch):
    root = _judge_fixture(tmp_path, reasons=True)
    partial = _partial(root, monkeypatch)
    seen = _judge(monkeypatch)
    lines: list = []
    out = tasks.evaluate("ev", root=root, resume_from=partial, log=lines.append)
    assert all("pondering" not in a + b for a, b in seen)
    assert not [line for line in lines if "whole output" in line]
    assert _json(os.path.join(out, "judge-report.json"))["sideReading"] == "answer"


def test_a_resumed_evaluation_of_a_study_that_does_not_reason_is_unchanged(
        tmp_path, monkeypatch):
    root = _judge_fixture(tmp_path, reasons=False)
    partial = _partial(root, monkeypatch)
    _judge(monkeypatch)
    lines: list = []
    out = tasks.evaluate("ev", root=root, resume_from=partial, log=lines.append)
    assert set(_json(os.path.join(
        out, evaluation_evidence.JUDGING_CONTEXT_FILENAME))) == CONTEXT_KEYS
    assert "sideReading" not in _json(os.path.join(out, "judge-report.json"))
    assert not [line for line in lines if "whole output" in line]


def _deferred(root):
    eval_dir = tasks.evaluate("ev", root=root, log=lambda *_: None)
    return eval_dir, os.path.basename(eval_dir)


def _complete(root, eval_dir, run, lines):
    from test_evaluate_deferred import _judgments_for
    judgments = _judgments_for(eval_dir, judges=["j1", "j2"])
    out = tasks.complete_evaluate_judgment("ev", run, judgments, root=root,
                                           log=lines.append)
    return _json(os.path.join(out, "judge-report.json"))


def test_deferred_packets_carry_answers_and_the_report_says_so(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    root = _judge_fixture(tmp_path, reasons=True)
    eval_dir, run = _deferred(root)
    packets = [json.loads(line) for line in
               open(os.path.join(eval_dir, "judging-packets.jsonl"), encoding="utf-8")]
    assert all("pondering" not in p["responseA"] + p["responseB"] for p in packets)
    jm = _json(os.path.join(eval_dir, "judging-manifest.json"))
    assert jm["sideReading"] == "answer"
    assert _complete(root, eval_dir, run, [])["sideReading"] == "answer"


def test_deferred_packets_emitted_before_the_change_are_stamped_whole_output(
        tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    root = _judge_fixture(tmp_path, reasons=True)
    eval_dir, run = _deferred(root)
    path = os.path.join(eval_dir, "judging-manifest.json")
    jm = _json(path)
    jm.pop("sideReading")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(jm, handle, indent=2, sort_keys=True)
    lines: list = []
    report = _complete(root, eval_dir, run, lines)
    assert report["sideReading"] == "wholeOutput"
    assert len([line for line in lines if "whole output" in line]) == 1


def test_deferred_packets_of_a_study_that_does_not_reason_are_unchanged(
        tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    root = _judge_fixture(tmp_path, reasons=False)
    eval_dir, run = _deferred(root)
    assert "sideReading" not in _json(os.path.join(eval_dir, "judging-manifest.json"))
    lines: list = []
    assert "sideReading" not in _complete(root, eval_dir, run, lines)
    assert not [line for line in lines if "whole output" in line]


# --- 9. what the coder and the judge receive for a reply with no answer ----------


def test_the_judge_receives_an_empty_side_for_a_reply_with_no_answer():
    baseline = {"promptID": "q1", "condition": "baseline", "output": "calm",
                "answer": "calm", "answerStatus": "answered", "prompt": "p"}
    silent = {"promptID": "q1", "condition": "fear", "prompt": "p",
              "output": "<think>pondering", "answer": None,
              "answerStatus": "noAnswer"}
    seen = []

    def judge(model, rubric, a, b, structured=None, task_prompt=None):
        seen.append((a, b))
        return {"winner": "tie", "confidence": 0.5}

    paired_judge.evaluate([baseline, silent], judge_model="m", judge_rubric=RUBRIC,
                          judge=judge)
    [(a, b)] = seen
    assert sorted([a, b]) == ["", "calm"]
    prompt = paired_judge.build_prompt(RUBRIC, a, b, None)
    empty = "A" if a == "" else "B"
    assert f"=== Response {empty} ===\n\n\n" in prompt


def test_the_coder_receives_an_empty_response_for_a_reply_with_no_answer():
    schema = response_coding.parse_rubric(
        "---\nmode: perResponseCoding\nfield: mentionsRule boolean\n---\n"
        "Code the boolean.\n")
    prompt = response_coding.build_prompt(schema, answer_reading.answer_text(
        {"output": "<think>pondering", "answer": None, "answerStatus": "noAnswer"}))
    assert "=== Response ===\n\n\nReturn JSON only" in prompt
