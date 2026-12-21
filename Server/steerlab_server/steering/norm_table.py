"""Residual-norm TABLES, kept once per measurement identity.

A neutral-corpus residual-norm denominator (``residualNormPerLayer``) is a
measurement of the MODEL, not of the vector it is stamped on. What
:func:`norm_backfill.backfill_norms` measures goes through
:func:`extractor.activations` with exactly these inputs, and nothing else:

- the model's weights and tokenizer (model id and revision),
- the neutral corpus texts (its file's SHA-256),
- the reading position, parsed from the vector's own ``readingPosition``
  label (``from_label``, so an absent label reads at the last token),
- the rendering, which backfill never passes, so it is always raw,
- the averaging rule (``perTextMean-v1``),
- and the numerics the forward pass ran under (dtype, device, attention
  kernel), which no request names before a model is loaded.

The vector's own values, concept, and every other sidecar field play no part:
the only thing the vector contributes is its reading position, and its layer
count, which takes a block-index prefix of the measured table. So five
directions measured on one model and one corpus at one reading position
produce one table five times over. This module keeps that table once, and
lets a later record be stamped from it without loading the model.

**Identity.** :func:`identity` is everything above that can be named without
a model: model id, revision, corpus hash, convention, reading position label,
rendering, norm source, and the engine (substrate). Its SHA-256 is the
``identitySHA256``. The numerics a measurement ran under are not knowable at
lookup time, so they are recorded in the table (``measuredOn``) and are part
of its FILE name, never of the identity: two measurements of one identity
under different dtypes are two files, and a lookup that finds two files whose
norms differ refuses to pick one (:class:`Lookup` ``state == "ambiguous"``).

**Pinned revision only.** A revision that is not a full 40-character commit
hash (absent, or a branch name such as ``main``) is no identity at all: the
weights behind it can move. No such table is stored, and none is looked up.

**Write once.** A table file is created atomically and never rewritten. A
damaged or unreadable file is treated as absent, never raised.

**Where.** The site's lens library folder (``STEERLAB_LENS_LIBRARY_ROOT``,
``<library>/norm-tables``) when this engine has one: it is where a site keeps
model-level instruments that outlive one workspace. Otherwise the engine's
run root (``runs/norm-tables``, a mutable library subtree like
``runs/jlens-lenses``). Lookups read both, library first.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .reading_position import from_label
from .residual_norm_convention import PER_TEXT_MEAN

SCHEMA_VERSION = 1
KIND = "steerlab-residual-norm-table"
DIRECTORY = "norm-tables"
#: The only rendering a backfill measurement uses (it never passes one).
RAW = "raw"
#: The sidecar key a record stamped from a table carries.
STAMP_KEY = "normTable"

_COMMIT = re.compile(r"[0-9a-f]{40}")
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def is_pinned_revision(revision) -> bool:
    """A full commit hash: the only revision whose weights cannot move."""
    return isinstance(revision, str) and bool(_COMMIT.fullmatch(revision))


def reading_position_label(sidecar_label) -> str:
    """The reading position a measurement actually uses for a sidecar label,
    resolved exactly as backfill resolves it (absent reads the last token)."""
    return from_label(sidecar_label or "").label


def identity(*, model_id: str, revision: str, corpus_sha256: str,
             reading_position: str, substrate: str,
             convention: str = PER_TEXT_MEAN, rendering: str = RAW,
             source: str = "neutral-corpus") -> dict:
    return {"modelID": model_id, "revision": revision,
            "neutralCorpusSHA256": corpus_sha256,
            "readingPosition": reading_position,
            "residualNormConvention": convention,
            "residualNormRendering": rendering,
            "residualNormSource": source,
            "substrate": substrate}


def identity_sha256(ident: dict) -> str:
    blob = json.dumps(ident, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def directories(root: str | None = None) -> list[str]:
    """Where tables live, the one written to first: the lens library's
    ``norm-tables`` when this engine has a library, then the run root's."""
    from ..experiment import paths
    out: list[str] = []
    try:
        from ..jlens import lens_library
        library = lens_library.root()
    except Exception:  # noqa: BLE001 - no library is a normal state
        library = None
    if library:
        out.append(os.path.join(str(library), DIRECTORY))
    out.append(os.path.join(paths.runs_directory(root), DIRECTORY))
    return out


def _measurement_key(measured_on: dict) -> str:
    parts = [str(measured_on.get(k) or "unknown")
             for k in ("dtype", "device", "attnImplementation")]
    return _SAFE.sub("-", "_".join(parts))[:80] or "unknown"


def _read(path: str) -> tuple[dict, str] | None:
    """A table and its file hash, or None for anything unreadable."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
        table = json.loads(data)
    except (OSError, ValueError, UnicodeError):
        return None
    if not isinstance(table, dict) or table.get("kind") != KIND:
        return None
    norms = table.get("residualNormPerLayer")
    if (not isinstance(norms, list) or not norms
            or not all(isinstance(n, (int, float)) and not isinstance(n, bool)
                       and math.isfinite(n) for n in norms)):
        return None
    ident = table.get("identity")
    if not isinstance(ident, dict) or \
            identity_sha256(ident) != table.get("identitySHA256"):
        return None
    return table, hashlib.sha256(data).hexdigest()


@dataclass
class Candidate:
    path: str
    file_sha256: str
    table: dict

    def describe(self) -> dict:
        return {"path": self.path, "fileSHA256": self.file_sha256,
                "measuredOn": self.table.get("measuredOn"),
                "measuredInRun": (self.table.get("provenance") or {}).get(
                    "runDirectory")}


@dataclass
class Lookup:
    """``state``: ``hit`` (``candidate`` set), ``absent``, ``ambiguous`` (two
    or more stored tables match and their norms differ: none is chosen), or
    ``unpinned`` (no full commit revision, so no identity)."""
    state: str
    identity: dict
    identity_sha256: str
    candidate: Candidate | None = None
    candidates: list[Candidate] = field(default_factory=list)

    @property
    def message(self) -> str:
        ident = self.identity
        what = (f"{ident.get('modelID')}@{ident.get('revision')}, corpus "
                f"{str(ident.get('neutralCorpusSHA256'))[:12]}…, "
                f"{ident.get('readingPosition')}")
        if self.state == "hit":
            return (f"residual norms taken from the stored table "
                    f"{self.candidate.path} (measured in "
                    f"{self.candidate.describe()['measuredInRun']}) for {what}")
        if self.state == "unpinned":
            return (f"no stored residual-norm table is used for {what}: the "
                    "revision is not a full commit hash, so the weights behind "
                    "it can move")
        if self.state == "ambiguous":
            listed = "; ".join(
                f"{c.path} (measured on {c.table.get('measuredOn')})"
                for c in self.candidates)
            return (f"{len(self.candidates)} stored residual-norm tables match "
                    f"{what} and their norms differ, so none is used: "
                    f"{listed}")
        return f"no stored residual-norm table exists for {what}"


def lookup(ident: dict, dirs: list[str]) -> Lookup:
    """The one stored table for ``ident``, or why there is none."""
    digest = identity_sha256(ident)
    if not is_pinned_revision(ident.get("revision")):
        return Lookup("unpinned", ident, digest)
    found: list[Candidate] = []
    seen: set[str] = set()
    for directory in dirs:
        try:
            names = sorted(os.listdir(directory))
        except OSError:
            continue
        for entry in names:
            if not (entry.startswith(digest + ".") and entry.endswith(".json")):
                continue
            path = os.path.join(directory, entry)
            read = _read(path)
            if read is None or read[0].get("identity") != ident:
                continue
            if read[1] in seen:
                continue
            seen.add(read[1])
            found.append(Candidate(path, read[1], read[0]))
    if not found:
        return Lookup("absent", ident, digest)
    first = found[0].table["residualNormPerLayer"]
    if all(c.table["residualNormPerLayer"] == first for c in found[1:]):
        return Lookup("hit", ident, digest, candidate=found[0], candidates=found)
    return Lookup("ambiguous", ident, digest, candidates=found)


def store(ident: dict, norms: list[float], *, measured_on: dict,
          provenance: dict, corpus_text_count: int, directory: str,
          log=None) -> Candidate | None:
    """Write a table once. Returns the stored (or already present) table, or
    None when nothing was stored: an unpinned revision, non-finite norms, or a
    folder that cannot be written (logged, never raised: a cache that cannot
    be filled must not fail the measurement it would have kept)."""
    say = log or (lambda _m: None)
    if not is_pinned_revision(ident.get("revision")):
        return None
    if not norms or not all(math.isfinite(n) for n in norms):
        return None
    digest = identity_sha256(ident)
    path = os.path.join(directory,
                        f"{digest}.{_measurement_key(measured_on)}.json")
    existing = _read(path) if os.path.exists(path) else None
    if existing is not None:
        table, file_sha = existing
        if table["residualNormPerLayer"] != list(norms):
            say("RESIDUAL-NORM TABLE DISAGREEMENT: this measurement differs from "
                f"the stored table {path}, which is kept unchanged. Stored: "
                f"measured in {(table.get('provenance') or {}).get('runDirectory')} "
                f"on {table.get('measuredOn')}; this one: measured in "
                f"{provenance.get('runDirectory')} on {measured_on}")
        return Candidate(path, file_sha, table)
    table = {
        "schemaVersion": SCHEMA_VERSION, "kind": KIND,
        "identity": ident, "identitySHA256": digest,
        "residualNormPerLayer": [float(n) for n in norms],
        "layerCount": len(norms),
        "corpusTextCount": int(corpus_text_count),
        "measuredOn": dict(measured_on),
        "provenance": dict(provenance),
    }
    data = json.dumps(table, sort_keys=True, indent=2).encode("utf-8")
    try:
        os.makedirs(directory, exist_ok=True)
        handle, tmp = tempfile.mkstemp(dir=directory, prefix=".incoming-",
                                       suffix=".json")
        try:
            with os.fdopen(handle, "wb") as out:
                out.write(data)
            try:
                os.link(tmp, path)        # first write wins, atomically
            except FileExistsError:
                pass
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    except OSError as exc:
        say(f"residual-norm table not stored ({directory}): {exc}")
        return None
    read = _read(path)
    if read is None:
        return None
    if read[0]["residualNormPerLayer"] != table["residualNormPerLayer"]:
        # Another writer won the race with different numbers: report it.
        say(f"RESIDUAL-NORM TABLE DISAGREEMENT: {path} was written by another "
            "measurement first and is kept unchanged")
    say(f"stored residual-norm table {path}")
    return Candidate(path, read[1], read[0])


def stamp(candidate: Candidate) -> dict:
    """The ``normTable`` block on a record whose norms were TAKEN from a
    stored table rather than measured for it."""
    table = candidate.table
    provenance = table.get("provenance") or {}
    return {
        "tablePath": candidate.path,
        "tableFileSHA256": candidate.file_sha256,
        "identity": dict(table["identity"]),
        "identitySHA256": table["identitySHA256"],
        "tableLayerCount": table.get("layerCount"),
        "measuredInRun": provenance.get("runDirectory"),
        "measuredAt": provenance.get("date"),
        "measuredBy": provenance.get("engineVersion"),
        "measuredOn": table.get("measuredOn"),
        "stampedAt": now(),
    }


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def measured_on(model) -> dict:
    """The numerics a loaded model measures under."""
    device = None
    try:
        device = str(model.device.type)
    except Exception:  # noqa: BLE001 - fakes and wrappers without parameters
        device = None
    return {"dtype": getattr(model, "dtype", None), "device": device,
            "attnImplementation": getattr(model, "attn_implementation", None)}
