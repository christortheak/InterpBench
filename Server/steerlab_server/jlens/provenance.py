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

Swift twin: ``JLensProvenance`` in ExperimentKit (same keys, same refusal
sentences, same identity hash).
"""

from __future__ import annotations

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

#: The repair for a record whose provenance is missing or does not match.
REPAIR = ("Derive the direction again (steerlab-server jlens derive <lens-id> "
          "<model-id> --token-id N --corpus <path>) and attach the new "
          "artifact.")


def block(sidecar: dict) -> dict | None:
    """The ``jlensSource`` block for a lens direction's sidecar, or ``None``
    when the sidecar records none of its provenance."""
    nested = sidecar.get(BLOCK_KEY)
    if isinstance(nested, dict):
        return dict(nested)
    out = {key: sidecar.get(flat) for key, flat in FIELDS}
    if all(out[key] is None for key in REQUIRED):
        return None
    return out


def identity(provenance: dict, model_id: str | None) -> str:
    """The derivation identity those provenance values hash to."""
    from .derive import derivation_identity_hash
    return derivation_identity_hash(
        lens_id=str(provenance.get("lensID")),
        lens_source_hash=provenance.get("lensSourceSHA256"),
        model_id=str(model_id), revision=provenance.get("modelRevision"),
        token_id=int(provenance.get("tokenID")),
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
