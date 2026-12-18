"""Add one activation at one marked prompt token, matched to the norm there.

This is the injection a natural language autoencoder's verbalizer is trained
under (convention ``additive-norm-matched-v1``): at the output of one named
block, at the single prompt position that holds the instrument's injection
token,

    h[pos] ← h[pos] + ‖h[pos]‖ · v / ‖v‖

Only the direction of ``v`` enters. The arithmetic runs in float32 and the
result is cast back to the stream's dtype, as the source instrument does.

It is separate from :class:`~steerlab_server.steering.injector.VectorInjector`
on purpose. That class adds at the LAST position of every pass, prompt end and
every generated token; this one adds at ONE prompt token and never during
decoding. The position is found from the pass's cache offset, so a prompt read
in chunks is edited in the chunk that holds the token and nowhere else.

The owner (``experiment.nla_describe``) computes ``position`` from the prompt
and requires exactly one occurrence of the injection token. After a generation
it reads :attr:`fired`: a count other than one means the hook did not see the
prompt the owner thought it did, and the description is not reported.
"""

from __future__ import annotations

import torch

from . import intervention as scope_vocabulary
from .intervention import InterventionScope, LayerIntervention

CONVENTION = "additive-norm-matched-v1"


class TokenAdditionError(RuntimeError):
    """The pass the hook saw is not one this injection is defined for."""


class NormMatchedTokenAddition(LayerIntervention):
    """``h[pos] + ‖h[pos]‖ · unit(v)`` at one block output and one prompt token.

    Args:
        vector: the direction, any nonzero finite length-``hidden`` tensor.
        layer: 0-based index of the block whose OUTPUT is edited.
        position: 0-based index of the token in the prompt.
        prompt_length: the prompt's token count; passes that begin at or after
            it are decode passes and are never edited.
    """

    def __init__(self, vector: torch.Tensor, *, layer: int, position: int, prompt_length: int):
        if vector.dim() != 1:
            raise ValueError("the direction must be one vector")
        if not 0 <= position < prompt_length:
            raise ValueError("the injection position is outside the prompt")
        if layer < 0:
            raise ValueError("the injection layer is a 0-based block index")
        direction = vector.detach().to(torch.float32)
        norm = torch.linalg.vector_norm(direction)
        if not torch.isfinite(direction).all() or not torch.isfinite(norm) or float(norm) == 0.0:
            raise ValueError("the direction must be finite and nonzero")
        self.unit = direction / norm
        self.layer = int(layer)
        self.position = int(position)
        self.prompt_length = int(prompt_length)
        #: How many passes this object edited. One generation edits exactly one.
        self.fired = 0

    def apply(self, h: torch.Tensor, layer: int, offset: int) -> torch.Tensor:
        if layer != self.layer:
            return h
        sequence = h.shape[1]
        if offset >= self.prompt_length:
            # A decode pass holds one new token. A longer one means the
            # prompt is being read again without a cache, where this object's
            # offset arithmetic would silently miss the token.
            if sequence != 1:
                raise TokenAdditionError(
                    "a pass after the prompt held more than one token: the prompt was read again without its "
                    "cache, and this injection is defined only for cached decoding")
            return h
        local = self.position - offset
        if not 0 <= local < sequence:
            return h
        if h.shape[-1] != self.unit.shape[0]:
            raise TokenAdditionError("the direction's width differs from the residual stream's")
        unit = self.unit.to(h.device)
        here = h[:, local].to(torch.float32)
        edited = here + torch.linalg.vector_norm(here, dim=-1, keepdim=True) * unit
        out = h.clone()
        out[:, local] = edited.to(h.dtype)
        self.fired += 1
        return out

    def scope(self) -> InterventionScope:
        """Positions are pinned to behaviour by
        ``tests/test_nla_token_addition.py``: the arithmetic, the one edited
        position, the chunked read, and the untouched decode passes."""
        return InterventionScope(
            path=scope_vocabulary.NORM_MATCHED_TOKEN_ADDITION,
            site=scope_vocabulary.SITE_BLOCK_OUTPUT,
            layers=(self.layer,),
            positions=scope_vocabulary.POSITIONS_ONE_PROMPT_TOKEN,
            prefill=scope_vocabulary.PREFILL_ONE_PROMPT_TOKEN,
            decode=scope_vocabulary.DECODE_ONE_PROMPT_TOKEN,
            centering=scope_vocabulary.CENTERING_NOT_APPLICABLE,
            dose_units=scope_vocabulary.DOSE_UNITS_NORM_MATCHED,
            control=scope_vocabulary.CONTROL_DESCRIBED_DIRECTIONS,
            claim_limits=scope_vocabulary.CLAIM_LIMITS_TOKEN_ADDITION,
            detail={"convention": CONVENTION, "position": self.position,
                    "promptTokenCount": self.prompt_length})
