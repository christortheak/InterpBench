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

**No paths in what travels.** A table's provenance names the run that
measured it by its folder name and the vector it was measured for relative to
the workspace, and a record stamped from a table names the table by its store
and file name (:func:`reference`): records and tables travel in bundles to
other machines, where a path would name nothing, or name someone.

**A copy kept elsewhere.** :func:`keep` writes the exact bytes of a table
that travelled (in a managed job's run folder, say) into a store, after
checking its identity hash: the stored table is then the one the stamped
record names, byte for byte, and its ``tableFileSHA256`` still holds.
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


def labelled_directories(root: str | None = None) -> list[tuple[str, str]]:
    """Where tables live, each with the name of its store, the one written to
    first: ``("library", <lens library>/norm-tables)`` when this engine has a
    library, then ``("runRoot", <run root>/norm-tables)``."""
    from ..experiment import paths
    out: list[tuple[str, str]] = []
    try:
        from ..jlens import lens_library
        library = lens_library.root()
    except Exception:  # noqa: BLE001 - no library is a normal state
        library = None
    if library:
        out.append(("library", os.path.join(str(library), DIRECTORY)))
    # Expanded as the server profile expands STEERLAB_RUN_ROOT, which is the
    # spelling a scheduler job's bundle carries: a controller started with a
    # literal ``~`` or ``$VAR`` in it then reads the folder its jobs keep
    # tables in, not a folder of that literal name.
    runs = os.path.expanduser(os.path.expandvars(paths.runs_directory(root)))
    out.append(("runRoot", os.path.join(runs, DIRECTORY)))
    return out


def directories(root: str | None = None) -> list[str]:
    """Where tables live, the one written to first: the lens library's
    ``norm-tables`` when this engine has a library, then the run root's."""
    return [directory for _store, directory in labelled_directories(root)]


def store_of(path: str, root: str | None = None) -> str:
    """Which store a table file is in: ``library``, ``runRoot``, or
    ``other`` (a folder this engine does not name, such as a run folder that
    carries a copy)."""
    here = os.path.realpath(os.path.dirname(path))
    for store, directory in labelled_directories(root):
        if os.path.realpath(directory) == here:
            return store
    return "other"


def reference(candidate: "Candidate") -> dict:
    """A table named so that a record or bundle carries no machine's path:
    the store it is in and its file name. The file name begins with the
    identity hash, so the same table is found in any store that holds it."""
    return {"store": candidate.store or store_of(candidate.path),
            "fileName": os.path.basename(candidate.path)}


def run_name(run_directory) -> str | None:
    """A run folder named by its folder name only, never its path."""
    if not run_directory:
        return None
    return os.path.basename(os.path.normpath(str(run_directory)))


def portable_artifact(path: str, root: str | None = None) -> str:
    """An artifact named without a machine's path: relative to the workspace
    when it is inside it (``runs/<run>/<name>``), else its run folder and
    name."""
    from ..experiment import paths
    base = os.path.realpath(root or paths.project_root())
    full = os.path.realpath(path)
    if full == base or full.startswith(base + os.sep):
        return os.path.relpath(full, base).replace(os.sep, "/")
    return "/".join(os.path.normpath(path).split(os.sep)[-2:])


def _measurement_key(measured_on: dict) -> str:
    parts = [str(measured_on.get(k) or "unknown")
             for k in ("dtype", "device", "attnImplementation")]
    return _SAFE.sub("-", "_".join(parts))[:80] or "unknown"


def _parse(data: bytes) -> dict | None:
    """A table from its bytes, or None for anything that is not one."""
    try:
        table = json.loads(data)
    except (ValueError, UnicodeError):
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
    return table


def _read(path: str) -> tuple[dict, str] | None:
    """A table and its file hash, or None for anything unreadable."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    table = _parse(data)
    if table is None:
        return None
    return table, hashlib.sha256(data).hexdigest()


def file_name(table: dict) -> str:
    """The name a table is stored under: its identity hash, then the
    numerics it was measured under."""
    return (f"{table['identitySHA256']}."
            f"{_measurement_key(table.get('measuredOn') or {})}.json")


@dataclass
class Candidate:
    path: str
    file_sha256: str
    table: dict
    #: The store it was found in, when the lookup was told (``library``,
    #: ``runRoot``); otherwise :func:`store_of` works it out from the path.
    store: str | None = None

    def describe(self) -> dict:
        return {"path": self.path, "fileSHA256": self.file_sha256,
                "measuredOn": self.table.get("measuredOn"),
                "measuredInRun": run_name((self.table.get("provenance") or {})
                                          .get("runDirectory"))}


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
                    f"{os.path.basename(self.candidate.path)} (measured in "
                    f"{self.candidate.describe()['measuredInRun']}) for {what}")
        if self.state == "unpinned":
            return (f"no stored residual-norm table is used for {what}: the "
                    "revision is not a full commit hash, so the weights behind "
                    "it can move")
        if self.state == "ambiguous":
            listed = "; ".join(
                f"{os.path.basename(c.path)} (measured on {c.table.get('measuredOn')})"
                for c in self.candidates)
            return (f"{len(self.candidates)} stored residual-norm tables match "
                    f"{what} and their norms differ, so none is used: "
                    f"{listed}")
        return f"no stored residual-norm table exists for {what}"


def lookup(ident: dict, dirs: list) -> Lookup:
    """The one stored table for ``ident``, or why there is none. Each of
    ``dirs`` is a folder, or a ``(store, folder)`` pair that names the store
    a table found there is in."""
    digest = identity_sha256(ident)
    if not is_pinned_revision(ident.get("revision")):
        return Lookup("unpinned", ident, digest)
    found: list[Candidate] = []
    seen: set[str] = set()
    for entry_dir in dirs:
        store, directory = (entry_dir if isinstance(entry_dir, tuple)
                            else (None, entry_dir))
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
            found.append(Candidate(path, read[1], read[0], store))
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
    if existing is None and os.path.exists(path):
        say(damaged_message(path))
        return None
    try:
        write_once(directory, path, data)
    except OSError as exc:
        say(f"residual-norm table not stored in {os.path.basename(directory)}: "
            f"{plain_error(exc)}")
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


def damaged_message(path: str) -> str:
    """What a store says about a file under a table's name that is not a
    readable table. It is never replaced automatically: a file another
    writer is still creating reads as damaged until it is complete."""
    return (f"the residual-norm table file {os.path.basename(path)} is damaged "
            "(not a readable table), so this table is not kept there. Remove "
            "the damaged file; the next measurement writes it")


def plain_error(exc: BaseException) -> str:
    """An error as a sentence that names files by name, never by path."""
    if isinstance(exc, OSError):
        text = exc.strerror or type(exc).__name__
        for name in (exc.filename, exc.filename2):
            if name:
                text += f": {os.path.basename(str(name))}"
        return text
    detail = str(exc)
    return (f"{type(exc).__name__}: {detail}"
            if detail and os.sep not in detail else type(exc).__name__)


def write_once(directory: str, path: str, data: bytes) -> bool:
    """Write ``data`` to ``path`` unless a file is already there: True when
    written now, False when another writer was first. A file is linked into
    place from a complete temporary copy; where hard links are refused, the
    final name is created exclusively and then written and synced. Either way
    the first writer wins, and no rename that replaces is used (some cluster
    filesystems cannot rename without replacing). Raises ``OSError`` when the
    folder cannot be written."""
    os.makedirs(directory, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=directory, prefix=".incoming-",
                                   suffix=".json")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        try:
            os.link(tmp, path)            # first write wins, atomically
            return True
        except FileExistsError:
            return False
        except OSError:
            pass                          # no hard links here: create instead
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
    except OSError:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    return True


def keep(data: bytes, directory: str) -> tuple[str, Candidate | None]:
    """Keep the exact bytes of a table that travelled into ``directory``,
    once. Returns the outcome and the stored table:

    - ``kept``: written now;
    - ``alreadyKept``: the same bytes were there already;
    - ``differs``: a table of this identity and numerics is there with other
      bytes. It is kept unchanged (a table is never rewritten), and the
      returned table is the stored one;
    - ``notATable``: the bytes are not a table, or its identity hash does not
      match its identity. Nothing is written.
    - ``damaged``: a file under this table's name is there and is not a
      readable table. It is left as it is (see :func:`damaged_message`).
    - ``unwritable``: the folder could not be written."""
    table = _parse(data)
    if table is None or not is_pinned_revision(
            (table.get("identity") or {}).get("revision")):
        return "notATable", None
    path = os.path.join(directory, file_name(table))
    existing = _read(path) if os.path.exists(path) else None
    if existing is not None:
        state = ("alreadyKept"
                 if existing[1] == hashlib.sha256(data).hexdigest() else "differs")
        return state, Candidate(path, existing[1], existing[0])
    if os.path.exists(path):
        return "damaged", None
    try:
        state = "kept" if write_once(directory, path, data) else None
    except OSError:
        return "unwritable", None
    read = _read(path)
    if read is None:
        return ("damaged" if os.path.exists(path) else "unwritable"), None
    if state is None:
        state = ("alreadyKept"
                 if read[1] == hashlib.sha256(data).hexdigest() else "differs")
    return state, Candidate(path, read[1], read[0])


def stamp(candidate: Candidate) -> dict:
    """The ``normTable`` block on a record whose norms were TAKEN from a
    stored table rather than measured for it. It names the table by store and
    file name, and the measuring run by its folder name: a record travels in
    bundles to other machines, so it carries no path."""
    table = candidate.table
    provenance = table.get("provenance") or {}
    return {
        "table": reference(candidate),
        "tableFileSHA256": candidate.file_sha256,
        "identity": dict(table["identity"]),
        "identitySHA256": table["identitySHA256"],
        "tableLayerCount": table.get("layerCount"),
        "measuredInRun": run_name(provenance.get("runDirectory")),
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
