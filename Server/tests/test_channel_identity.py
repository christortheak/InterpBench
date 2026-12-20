"""Which tokens mark a reasoning message, and whether a generation is read
through them at all, are facts of THIS generation (review findings E3, E7).

E3: the capability record is shared by every tokenizer whose template has the
same hash, and it carries token ids. A tokenizer probed earlier in the process
must never decide how a later one's output is split, so the marker ids are
resolved against the live tokenizer — in either loading order, and with no
revision named. A structured response the engine cannot read (its markers do
not resolve, or it never opened a message) is withheld from the next seat,
with its text kept on the record for diagnosis. A plain-text model's panel is
unchanged.

E7: a raw completion is never read as a message-channel generation, even when
its prompt quotes the start marker. The requested prompt mode decides it.
"""

from __future__ import annotations

import json
import os

import pytest

from steerlab_server.experiment import model_capabilities as mc
from steerlab_server.experiment import multi_agent, prompt_render
from steerlab_server.experiment import reasoning_channel as rc
from test_answer_reading import TAG_MODEL, _tag_model
from test_reasoning_channel import FIXTURES, MUSE, SCRIPT

CHAT = prompt_render.CHAT_ASSISTANT
WORDS = ["assistant", "to", "=", "self", "user", "because", "the", "sky",
         "scatters", "blue", "YES", "NO", "system", "You", "are", "a",
         "fixture", ".", "Reasoning", "strength", ":", "8", "32", "256",
         "512", "hello", "Vote", "Ava", "said"]
#: The fixture's own order (start 3, message 4), and one with the two
#: markers' ids swapped: the same template, another vocabulary.
ORDER = ["[PAD]", "[UNK]", "<|begin_of_text|>", "<|start|>", "<|message|>",
         "<|eom|>", "<|eot|>"]
SWAPPED = ["[PAD]", "[UNK]", "<|begin_of_text|>", "<|message|>", "<|start|>",
           "<|eom|>", "<|eot|>"]
#: No single start token at all: the marker is three word pieces here.
NO_START = ["[PAD]", "[UNK]", "<|begin_of_text|>", "<|message|>", "<|eom|>",
            "<|eot|>"]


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


def _channel_model(family, script, specials, *, revision="0" * 40, repeats=True):
    """The message-channel fixture template on a real tiny model whose
    vocabulary puts the special tokens in ``specials`` order."""
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from steerlab_server.steering.hooks import HookedModel
    from steerlab_server.steering.model_loader import SteeredModel

    vocabulary = {token: index for index, token in enumerate(specials + WORDS)}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    extra = [t for t in ("<|start|>", "<|message|>", "<|eom|>") if t in vocabulary]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
        eos_token="<|eot|>", bos_token="<|begin_of_text|>",
        additional_special_tokens=extra)
    tokenizer.chat_template = family["message-channel"]["template"]
    script_ids = [vocabulary[token] for token in script]

    class Scripted(LlamaForCausalLM):
        step = 0

        def forward(self, *args, **kwargs):
            out = super().forward(*args, **kwargs)
            at = (self.step % len(script_ids) if repeats
                  else min(self.step, len(script_ids) - 1))
            self.step += 1
            out.logits[:, -1, :] = -1e9
            out.logits[:, -1, script_ids[at]] = 0.0
            return out

    torch.manual_seed(0)
    lm = Scripted(LlamaConfig(
        vocab_size=len(vocabulary), hidden_size=8, intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=256, pad_token_id=0,
        eos_token_id=vocabulary["<|eot|>"],
        bos_token_id=vocabulary["<|begin_of_text|>"])).eval()
    return SteeredModel(model=lm, tokenizer=tokenizer, hooked=HookedModel(lm),
                        model_id=MUSE, revision=revision), vocabulary


def _panel(model_id):
    return multi_agent.Scenario(
        name="p", base_model_id=model_id,
        agents=[multi_agent.Agent(id="a", name="Ava", base_model_id=model_id),
                multi_agent.Agent(id="b", name="Ben", base_model_id=model_id)],
        turns=[multi_agent.Turn(id="t1", title="Ava votes", speaker_agent_id="a",
                                prompt_template="Vote .", output_label="ava1",
                                routing="all", max_tokens=32),
               multi_agent.Turn(id="t2", title="Ben reads", speaker_agent_id="b",
                                prompt_template="Ava said : {{outputs.ava1}}",
                                output_label="ben1", routing="all",
                                max_tokens=32)])


def _play(tmp_path, model, model_id=MUSE, label="run"):
    run_dir = os.path.join(str(tmp_path), label)
    os.makedirs(run_dir)
    multi_agent.run_scenario(model, _panel(model_id), run_dir=run_dir)
    with open(os.path.join(run_dir, "turns.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _second_seat_reads(second):
    """The next seat's rendered input: the substitution sits in its prompt,
    and its context is that same text."""
    return second["prompt"]


# --- E3: the live tokenizer's ids, in either loading order --------------------


@pytest.mark.parametrize("revision", ["0" * 40, None], ids=["pinned", "unspecified"])
@pytest.mark.parametrize("first,then", [(ORDER, SWAPPED), (SWAPPED, ORDER)],
                         ids=["fixture-then-swapped", "swapped-then-fixture"])
def test_the_markers_are_this_tokenizers_whichever_was_probed_first(
        family, first, then, revision):
    earlier, _ = _channel_model(family, SCRIPT, first, revision=revision)
    later, vocabulary = _channel_model(family, SCRIPT, then, revision=revision)
    assert rc.for_model(earlier, prompt_mode=CHAT) is not None
    channel = rc.for_model(later, prompt_mode=CHAT)
    assert channel.start_id == vocabulary["<|start|>"]
    assert channel.message_id == vocabulary["<|message|>"]
    assert channel.end_of_message_id == vocabulary["<|eom|>"]


@pytest.mark.parametrize("revision", ["0" * 40, None], ids=["pinned", "unspecified"])
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_the_next_seat_reads_the_answer_whichever_tokenizer_ran_earlier(
        tmp_path, family, warm, revision):
    if warm:
        other, _ = _channel_model(family, SCRIPT, SWAPPED, revision=revision)
        prompt_render.capabilities_for(MUSE, tokenizer=other.tokenizer,
                                       revision=revision)
    model, _ = _channel_model(family, SCRIPT, ORDER, revision=revision)
    first, second = _play(tmp_path, model)
    assert first["reasoningStatus"] == "complete"
    assert first["output"] == "YES"
    read = _second_seat_reads(second)
    assert "YES" in read
    for private in ("because", "self", "scatters"):
        assert private not in read


def test_markers_this_tokenizer_cannot_resolve_withhold_the_turn(tmp_path, family):
    """The record says the template writes separate messages, but this
    vocabulary has no single start token: the decode cannot tell reasoning
    from answer, so nothing reaches the next seat and the text is kept."""
    resolvable, _ = _channel_model(family, SCRIPT, ORDER)
    prompt_render.capabilities_for(MUSE, tokenizer=resolvable.tokenizer,
                                   revision="0" * 40)
    script = [t for t in SCRIPT if t != "<|start|>"]
    model, _ = _channel_model(family, script, NO_START)
    first, second = _play(tmp_path, model)
    assert first["reasoningStatus"] == "unclear"
    assert first["reasoningChannelProblem"] == "markersUnresolved"
    assert "because" in first["withheldText"]
    assert first["output"] == "" and first["routedAgentIDs"] == []
    read = _second_seat_reads(second)
    assert "because" not in read and "YES" not in read


@pytest.mark.parametrize("script", [
    ["to", "=", "self", "because", "the", "sky", "<|eot|>"],
    ["to", "=", "self"] + ["because"] * 20 + ["<|eot|>"],
], ids=["short", "long"])
def test_a_self_header_that_never_reaches_the_message_marker_is_withheld(
        tmp_path, family, script):
    model, _ = _channel_model(family, script, ORDER)
    first, second = _play(tmp_path, model)
    assert first["reasoningChannelProblem"] == "noMessageOpened"
    assert first["reasoningStatus"] in multi_agent.WITHHELD_STATUSES
    assert "because" in first["withheldText"]
    read = _second_seat_reads(second)
    assert "because" not in read and "self" not in read


def test_a_plain_text_models_panel_passes_its_reply_on(tmp_path, family):
    model = _tag_model(family, ["YES", "<|im_end|>"])
    first, second = _play(tmp_path, model, model_id=TAG_MODEL)
    assert "reasoningChannelProblem" not in first
    assert first["output"].strip() == "YES"
    assert "YES" in _second_seat_reads(second)


# --- E7: the requested mode decides, never a marker in the prompt -------------


def test_a_raw_prompt_that_quotes_the_marker_is_decoded_plainly(family):
    from steerlab_server.experiment.generate import generate
    raw_model, vocabulary = _channel_model(family, SCRIPT, ORDER, repeats=False)
    raw_ids: list = []
    raw = generate(raw_model, "<|start|> assistant", model_id=MUSE, max_tokens=32,
                   temperature=0.0, prompt_mode=prompt_render.RAW_COMPLETION,
                   token_ids_out=raw_ids)
    chat_model, _ = _channel_model(family, SCRIPT, ORDER, repeats=False)
    chat_ids: list = []
    chat = generate(chat_model, "hello", model_id=MUSE, max_tokens=32,
                    temperature=0.0, prompt_mode=CHAT, token_ids_out=chat_ids)
    # The same sampled ids, read two ways by the mode that was asked for.
    assert raw_ids == chat_ids == [vocabulary[t] for t in SCRIPT]
    assert "<think>" not in raw
    assert raw == "to = self because the sky scatters blue assistant to = user YES"
    assert chat == "<think>\nbecause the sky scatters blue\n</think>\n\nYES"
    assert rc.for_model(raw_model, prompt_mode=prompt_render.RAW_COMPLETION) is None
    assert rc.boundary_factory(raw_model, prompt_render.RAW_COMPLETION) is None
