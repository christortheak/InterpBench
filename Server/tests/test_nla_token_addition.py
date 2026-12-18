"""The injection a natural language autoencoder's verbalizer reads through.

``h[pos] + ‖h[pos]‖ · v/‖v‖`` at one block output and one prompt token:
checked against numbers worked by hand, then through a real (tiny) model's
hooks, single-pass and chunked, with the decode passes untouched.
"""
from types import SimpleNamespace

import pytest
import torch

from steerlab_server.experiment import generate as generation
from steerlab_server.steering import intervention as scope_vocabulary
from steerlab_server.steering.hooks import HookedModel
from steerlab_server.steering.intervention import LayerIntervention
from steerlab_server.steering.token_addition import (CONVENTION, NormMatchedTokenAddition,
                                                     TokenAdditionError)

HIDDEN = 32
LAYERS = 4


def test_the_arithmetic_matches_numbers_worked_by_hand():
    # h at the position is (3, 4, 0, 0), of norm 5. v is (0, 0, 2, 0), of
    # norm 2, so its direction is (0, 0, 1, 0). The edit is h + 5 * unit(v).
    h = torch.zeros(1, 3, 4)
    h[0, 0] = torch.tensor([1.0, 1.0, 1.0, 1.0])
    h[0, 1] = torch.tensor([3.0, 4.0, 0.0, 0.0])
    h[0, 2] = torch.tensor([0.0, 2.0, 0.0, 0.0])
    edit = NormMatchedTokenAddition(torch.tensor([0.0, 0.0, 2.0, 0.0]), layer=1, position=1, prompt_length=3)
    out = edit.apply(h, layer=1, offset=0)
    assert out[0, 1].tolist() == [3.0, 4.0, 5.0, 0.0]
    assert torch.equal(out[0, 0], h[0, 0]) and torch.equal(out[0, 2], h[0, 2])   # no other position
    assert h[0, 1].tolist() == [3.0, 4.0, 0.0, 0.0]                                # the input is not mutated
    assert edit.fired == 1


def test_only_the_direction_enters():
    h = torch.randn(1, 5, HIDDEN, generator=torch.Generator().manual_seed(1))
    v = torch.randn(HIDDEN, generator=torch.Generator().manual_seed(2))
    small = NormMatchedTokenAddition(v * 1e-3, layer=0, position=2, prompt_length=5).apply(h, 0, 0)
    large = NormMatchedTokenAddition(v * 1e3, layer=0, position=2, prompt_length=5).apply(h, 0, 0)
    assert torch.allclose(small, large, atol=1e-5)
    added = small[0, 2] - h[0, 2]
    assert torch.linalg.vector_norm(added).item() == pytest.approx(torch.linalg.vector_norm(h[0, 2]).item(), rel=1e-5)
    assert torch.nn.functional.cosine_similarity(added, v, dim=0).item() == pytest.approx(1.0, abs=1e-5)


def test_it_edits_its_own_layer_only_and_returns_the_same_object_elsewhere():
    h = torch.randn(1, 5, HIDDEN)
    edit = NormMatchedTokenAddition(torch.ones(HIDDEN), layer=2, position=1, prompt_length=5)
    for layer in (0, 1, 3):
        assert edit.apply(h, layer, 0) is h
    assert edit.fired == 0
    assert edit.apply(h, 2, 0) is not h and edit.fired == 1


def test_a_chunked_read_is_edited_in_the_chunk_that_holds_the_token():
    """Position 4 of a 9-token prompt read as [0:3], [3:6], [6:8], then the
    last token: only the second pass holds it, at local index 1."""
    prompt = torch.randn(1, 9, HIDDEN, generator=torch.Generator().manual_seed(3))
    v = torch.randn(HIDDEN, generator=torch.Generator().manual_seed(4))
    whole = NormMatchedTokenAddition(v, layer=1, position=4, prompt_length=9).apply(prompt, 1, 0)
    edit = NormMatchedTokenAddition(v, layer=1, position=4, prompt_length=9)
    pieces = [edit.apply(prompt[:, start:stop], 1, start) for start, stop in ((0, 3), (3, 6), (6, 8), (8, 9))]
    assert edit.fired == 1
    assert torch.equal(torch.cat(pieces, dim=1), whole)
    assert pieces[0] is not None and torch.equal(pieces[0], prompt[:, 0:3])
    assert not torch.equal(pieces[1][0, 1], prompt[0, 4])


def test_decode_passes_are_never_edited_and_an_uncached_reread_is_an_error():
    v = torch.ones(HIDDEN)
    edit = NormMatchedTokenAddition(v, layer=0, position=2, prompt_length=6)
    step = torch.randn(1, 1, HIDDEN)
    for offset in (6, 7, 40):
        assert edit.apply(step, 0, offset) is step
    assert edit.fired == 0
    with pytest.raises(TokenAdditionError, match='without its cache'):
        edit.apply(torch.randn(1, 7, HIDDEN), 0, 6)


def test_the_stream_dtype_is_kept_and_the_arithmetic_is_float32():
    h = torch.randn(1, 4, HIDDEN).to(torch.bfloat16)
    v = torch.randn(HIDDEN)
    out = NormMatchedTokenAddition(v, layer=0, position=3, prompt_length=4).apply(h, 0, 0)
    assert out.dtype == torch.bfloat16
    here = h[0, 3].float()
    expected = (here + torch.linalg.vector_norm(here) * v / torch.linalg.vector_norm(v)).to(torch.bfloat16)
    assert torch.equal(out[0, 3], expected)


@pytest.mark.parametrize('vector, position, message', [
    (torch.zeros(HIDDEN), 1, 'finite and nonzero'),
    (torch.full((HIDDEN,), float('nan')), 1, 'finite and nonzero'),
    (torch.ones(HIDDEN), 5, 'outside the prompt'),
    (torch.ones(2, HIDDEN), 1, 'one vector'),
])
def test_what_cannot_be_added_is_refused_when_it_is_built(vector, position, message):
    with pytest.raises(ValueError, match=message):
        NormMatchedTokenAddition(vector, layer=0, position=position, prompt_length=5)


def test_a_direction_of_another_width_is_an_error_not_a_broadcast():
    edit = NormMatchedTokenAddition(torch.ones(1), layer=0, position=0, prompt_length=2)
    with pytest.raises(TokenAdditionError, match='width'):
        edit.apply(torch.randn(1, 2, HIDDEN), 0, 0)


# --- through a real model's hooks ----------------------------------------------

class _Record(LayerIntervention):
    """Keeps each pass's block output at one layer, after the edits before it."""

    def __init__(self, layer):
        self.layer, self.passes = layer, []

    def apply(self, h, layer, offset):
        if layer == self.layer:
            self.passes.append((offset, h.detach().clone()))
        return h


def _tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(7)
    config = LlamaConfig(hidden_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=4,
                         num_key_value_heads=2, intermediate_size=64, vocab_size=128, max_position_embeddings=256)
    model = LlamaForCausalLM(config).eval()
    return SimpleNamespace(model=model, hooked=HookedModel(model), device=torch.device('cpu'))


def _prompt(n=9):
    return torch.randint(1, 128, (1, n), generator=torch.Generator().manual_seed(11))


def _generate(model, ids, interventions, *, steps=4, past=None):
    with torch.no_grad():
        return model.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=steps,
                                    do_sample=False, use_cache=True, pad_token_id=0,
                                    **({'past_key_values': past} if past is not None else {}))


def test_block_one_output_at_the_token_is_the_base_output_plus_the_matched_direction():
    """The layer site is the named block's OUTPUT, 0-based: an edit at block 1
    changes what block 2 reads, and block 0's output is as it was."""
    model, ids = _tiny(), _prompt()
    v = torch.randn(HIDDEN, generator=torch.Generator().manual_seed(5))
    base0, base1 = _Record(0), _Record(1)
    with model.hooked.session([base0, base1]), torch.no_grad():
        model.model(input_ids=ids)
    edit = NormMatchedTokenAddition(v, layer=1, position=4, prompt_length=ids.shape[1])
    after0, after1 = _Record(0), _Record(1)
    with model.hooked.session([edit, after0, after1]):
        out = _generate(model, ids, None)
    assert edit.fired == 1
    assert out.shape[1] == ids.shape[1] + 4                       # four decode passes ran, none edited
    h = base1.passes[0][1]
    expected = h.clone()
    expected[0, 4] = h[0, 4] + torch.linalg.vector_norm(h[0, 4]) * v / torch.linalg.vector_norm(v)
    assert torch.allclose(after1.passes[0][1], expected, atol=1e-6)
    assert torch.equal(after0.passes[0][1], base0.passes[0][1])   # the block before is untouched
    assert [offset for offset, _ in after1.passes] == [0, 9, 10, 11]


def test_a_chunked_prefill_gives_the_single_pass_result():
    """Compared on the scores of every step, not on the chosen tokens: a tiny
    random model can pick the same tokens whatever it read."""
    model, ids = _tiny(), _prompt()
    v = torch.randn(HIDDEN, generator=torch.Generator().manual_seed(5))

    def scores(chunk, edited=True):
        edit = NormMatchedTokenAddition(v, layer=1, position=4, prompt_length=ids.shape[1])
        with model.hooked.session([edit] if edited else []), torch.no_grad():
            past = generation._chunked_prefill(model, ids, chunk) if chunk else None
            out = model.model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=6, do_sample=False,
                use_cache=True, pad_token_id=0, return_dict_in_generate=True, output_scores=True,
                **({'past_key_values': past} if past is not None else {}))
        assert edit.fired == (1 if edited else 0)
        return torch.stack(out.scores)

    single = scores(None)
    assert not torch.allclose(single, scores(None, edited=False), atol=1e-4)   # the edit reaches the output
    for chunk in (2, 3, 5):
        assert torch.allclose(scores(chunk), single, atol=1e-5)


def test_the_scope_descriptor_names_what_the_class_does():
    edit = NormMatchedTokenAddition(torch.ones(HIDDEN), layer=1, position=4, prompt_length=9)
    scope = edit.scope().to_dict()
    assert scope['path'] == scope_vocabulary.NORM_MATCHED_TOKEN_ADDITION == 'normMatchedTokenAddition'
    assert scope['layers'] == [1]
    assert scope['positions'] == scope_vocabulary.POSITIONS_ONE_PROMPT_TOKEN
    assert scope['decode'] == scope_vocabulary.DECODE_ONE_PROMPT_TOKEN
    assert scope['detail'] == {'convention': CONVENTION, 'position': 4, 'promptTokenCount': 9}
    # Not a condition path: no study chain can arm it.
    assert scope_vocabulary.NORM_MATCHED_TOKEN_ADDITION not in scope_vocabulary.PATHS
