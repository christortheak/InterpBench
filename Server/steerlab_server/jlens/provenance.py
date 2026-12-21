"""What a J-lens token direction says it is, read from its sidecar.

A derived direction (``jlens/derive.py``) records its lens provenance as flat
keys beside the ordinary sidecar fields: the derivation identity hash, the lens
id and source-tensor hash, the token id and piece, and the direction and
readout conventions. The identity hash is recomputable from those keys, the
model, and the revision, and the sidecar's ``stimulusSetHash`` is
``jlens:<identity>``, so the three must agree.

:func:`block` gathers them into the one nested block that travels onward, as
``jlensSource``: into a study's manifest pin when the direction is attached,
and into the materialized copy a sweep writes, which is the copy a promoted
agent injects. A copy already carries the nested block, and :func:`block`
returns it as it is.

Each value has one type, read alike on both engines: the token id a whole
JSON number (never a fraction, a string, or a boolean coerced to one), the
lens and conventions strings, the lens hash and revision a string or null. A
record that states a fact twice, in a nested block and in its own flat keys,
must state it the same way both times. Anything else is refused with the
"does not match" sentence and :data:`REPAIR`.

Swift twin: ``JLensProvenance`` in ExperimentKit (same keys, same refusal
sentences, same identity hash).
"""

from __future__ import annotations

import math

#: The sidecar and manifest-pin key of the nested block.
BLOCK_KEY = "jlensSource"

#: The block's keys, each read from the flat sidecar key named beside it.
#: ``modelRevision`` is the sidecar's own ``revision``: part of the identity.
FIELDS = (
    ("derivationIdentityHash", "derivationIdentityHash"),
    ("lensID", "sourceLensID"),
    ("lensSourceSHA256", "sourceLensSHA256"),
    ("tokenID", "tokenID"),
    ("tokenPiece", "tokenPiece"),
    ("modelRevision", "revision"),
    ("directionConvention", "directionConvention"),
    ("readoutConvention", "readoutConvention"),
)

#: Keys without which the identity cannot be recomputed.
REQUIRED = ("derivationIdentityHash", "lensID", "tokenID",
            "directionConvention", "readoutConvention")

#: Keys whose value must be a string, and keys whose value must be a string
#: or null. A value of another type is refused rather than coerced, so a record
#: reads as one direction on both engines (Swift twin: ``JLensProvenance``).
STRINGS = ("derivationIdentityHash", "lensID", "directionConvention",
           "readoutConvention")
OPTIONAL_STRINGS = ("lensSourceSHA256", "modelRevision", "tokenPiece")

#: The repair for a record whose provenance is missing or does not match.
REPAIR = ("Derive the direction again (steerlab-server jlens derive <lens-id> "
          "<model-id> --token-id N --corpus <path>) and attach the new "
          "artifact.")


def block(sidecar: dict) -> dict | None:
    """The ``jlensSource`` block for a lens direction's sidecar, or ``None``
    when the sidecar records none of its provenance."""
    nested = sidecar.get(BLOCK_KEY)
    if isinstance(nested, dict):
        return _whole_token(dict(nested))
    out = {key: sidecar.get(flat) for key, flat in FIELDS}
    if all(out[key] is None for key in REQUIRED):
        return None
    return _whole_token(out)


def _whole_token(provenance: dict) -> dict:
    """A whole-number token id written as ``7.0`` is pinned as ``7``, the
    number the Swift twin encodes for it, so both engines pin the same bytes."""
    token = token_id(provenance.get("tokenID"))
    if token is not None and isinstance(provenance.get("tokenID"), float):
        provenance["tokenID"] = token
    return provenance


def token_id(value) -> int | None:
    """A token id as both engines read it: a JSON number that is whole (``7``
    or ``7.0``) and smaller than 10^15 in magnitude, or ``None``. A boolean, a
    string, or a fraction such as ``7.9`` is not a token id and is never
    coerced to one. Swift twin: the ``tokenID`` guard in
    ``JLensProvenance.identity``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not (math.isfinite(value)
                                         and value.is_integer()):
        return None
    if abs(value) >= 1e15:
        return None
    return int(value)


def _typed(provenance: dict) -> bool:
    """Whether every provenance value has the one type it may have."""
    if token_id(provenance.get("tokenID")) is None:
        return False
    if not all(isinstance(provenance.get(key), str) for key in STRINGS):
        return False
    return all(provenance.get(key) is None or isinstance(provenance.get(key), str)
               for key in OPTIONAL_STRINGS)


def _same(a, b) -> bool:
    """JSON equality as the Swift twin's ``SidecarJSON`` compares: a boolean
    equals only a boolean, numbers compare by value (``7`` equals ``7.0``),
    and everything else by type and value."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    numbers = (int, float)
    if isinstance(a, numbers) and isinstance(b, numbers):
        return a == b
    return type(a) is type(b) and a == b


def _agrees(sidecar: dict) -> bool:
    """Where a record states a fact twice, in the nested block and in its own
    flat keys (revision, model, lens, token, and the rest of the block), the
    two must agree. A record with no nested block states each fact once."""
    nested = sidecar.get(BLOCK_KEY)
    if not isinstance(nested, dict):
        return True
    for key, flat in FIELDS:
        if flat in sidecar and not _same(nested.get(key), sidecar[flat]):
            return False
    return "modelID" not in nested or _same(nested["modelID"], sidecar.get("modelID"))


def identity(provenance: dict, model_id: str | None) -> str:
    """The derivation identity those provenance values hash to. Raises
    ``ValueError`` for a token id that is not a whole number."""
    from .derive import derivation_identity_hash
    token = token_id(provenance.get("tokenID"))
    if token is None:
        raise ValueError("the token id is not a whole number")
    return derivation_identity_hash(
        lens_id=str(provenance.get("lensID")),
        lens_source_hash=provenance.get("lensSourceSHA256"),
        model_id=str(model_id), revision=provenance.get("modelRevision"),
        token_id=token,
        direction_convention=str(provenance.get("directionConvention")),
        readout_convention=str(provenance.get("readoutConvention")))


def problem(sidecar: dict, artifact: str) -> str | None:
    """Why a lens direction's record cannot be attached, or ``None``."""
    from .derive import STIMULUS_PREFIX
    provenance = block(sidecar)
    missing = [key for key in REQUIRED
               if provenance is None or provenance.get(key) in (None, "")]
    if missing:
        return (f"vector artifact '{artifact}' is a J-lens token direction "
                "but carries no J-lens provenance (" + ", ".join(missing)
                + " missing), so nothing says which lens and token it came "
                "from. " + REPAIR)
    expected = None
    if _typed(provenance) and _agrees(sidecar):
        try:
            expected = identity(provenance, sidecar.get("modelID"))
        except (TypeError, ValueError):
            expected = None
    recorded = provenance.get("derivationIdentityHash")
    stimulus = str(sidecar.get("stimulusSetHash") or "")
    if expected != recorded or stimulus != STIMULUS_PREFIX + str(recorded):
        return (f"vector artifact '{artifact}' is a J-lens token direction "
                "whose provenance does not match its identity: its lens, "
                "token, model, revision, and conventions do not hash to the "
                "derivationIdentityHash and jlens: stimulus hash it records. "
                + REPAIR)
    return None
