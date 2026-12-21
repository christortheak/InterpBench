"""Which checkpoint a vector's residual norms were measured on, and the
advisory when it is not the one a study or an agent pins.

A vector record's extraction revision (its ``revision``) and the revision its
residual norms were MEASURED on are separate facts. A legacy record can carry
no extraction revision yet a known measurement revision: the stored table it
was stamped from (``normTable.identity.revision``), or the measurement made
for it (``normBackfill.measurementRevision``). When that revision is known and
is not the pinned one, the residual-norm denominator, and so every strength in
norm units, comes from another checkpoint. That is said, never refused: nothing
in a run changes, and an extraction revision is never invented or written.

Swift twin: ``NormMeasurementRevision`` in ExperimentKit (the same reading and
the same sentence, pinned by ``Tests/Fixtures/cross-engine/jlens-attach.json``).
"""

from __future__ import annotations

import re

_FULL_COMMIT = re.compile(r"[0-9a-f]{40}")


def _text(value) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def measurement_revision(record: dict) -> str | None:
    """The revision a record's residual norms were measured on, when the
    record says: its ``normTable`` stamp's identity, else its
    ``normBackfill.measurementRevision``. ``None`` when neither is known."""
    table = record.get("normTable")
    identity = table.get("identity") if isinstance(table, dict) else None
    if isinstance(identity, dict) and _text(identity.get("revision")):
        return _text(identity.get("revision"))
    backfill = record.get("normBackfill")
    if isinstance(backfill, dict):
        return _text(backfill.get("measurementRevision"))
    return None


def differs(measured: str | None, pinned: str | None) -> bool:
    """Whether two revisions are both full commits (compared without regard
    to case) and name different commits. Anything else says nothing."""
    a, b = (_text(measured) or "").lower(), (_text(pinned) or "").lower()
    return bool(_FULL_COMMIT.fullmatch(a) and _FULL_COMMIT.fullmatch(b)
                and a != b)


def advisory(subject: str, model: str, measured: str, pinned: str,
             whose: str) -> str:
    """The shared sentence. ``subject`` names the vector as the caller does;
    ``whose`` is ``"the study's pinned"`` or ``"the agent's"``."""
    return (f"{subject} has residual norms measured on revision {measured} of "
            f"{model}, not on {whose} revision {pinned}: its residual-norm "
            "denominator, and so every strength in norm units, was measured "
            "on the other checkpoint. To measure it on revision "
            f"{pinned}, run steerlab-server vectors backfill-norms on the "
            "vector it was made from (the sourceArtifact in its normBackfill "
            f"block) with --revision {pinned} --remeasure, or the vector-norms "
            f"job with revision {pinned} and remeasure set, then use the new "
            "artifact. Nothing is refused, and a run is not changed")


def note(subject: str, record: dict, model: str, pinned: str | None,
         whose: str) -> str | None:
    """The advisory for one record, or ``None`` when its measurement revision
    is unknown or is not a different full commit."""
    measured = measurement_revision(record)
    if not differs(measured, pinned):
        return None
    return advisory(subject, model, str(measured), str(pinned).strip(), whose)
