"""Residual-norm BACKFILL for vector artifacts that predate norm-unit alphas.

Norm-unit alphas (the default steering denomination) need
``residualNormPerLayer`` in the vector sidecar, measured on a pinned neutral
corpus. Three artifact classes lack it: legacy pre-capture vectors, Gemma Scope
SAE imports, and RepE reader-derived steering vectors. Backfill measures the
per-layer typical residual norms on a neutral corpus and writes a **new**
artifact (runs are immutable — the original is never mutated).

The denominator convention is load-bearing: this module calls the *same*
measurement path extraction uses for its neutral corpus —
:func:`steerlab_server.steering.extractor.activations` — at the reading
position stamped in the artifact's own sidecar, and averages exactly the way
``extract()`` does (the PER-TEXT rule, ``perTextMean-v1``), so a backfilled α
means the same thing as an extraction-time α.

Backfill is also THE opt-in migration onto the current residual-norm
DENOMINATOR CONVENTION (:mod:`residual_norm_convention`). Existing sidecars
are never rewritten in place and never recomputed: an artifact with no
``residualNormConvention`` stamp is LEGACY and keeps meaning exactly what it
always meant. Running this verb re-measures the denominator under the current
convention and stamps it, which is how a researcher chooses to move a specific
artifact forward.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import extractor, norm_table, stimulus_set, vector_store
from .reading_position import from_label
from .residual_norm_convention import PER_TEXT_MEAN as RESIDUAL_NORM_CONVENTION

# Must match the string ``extractor.extract`` / ``extract_grand_mean`` write
# when the norms come from a neutral corpus (extractor.py: ``norm_source =
# "neutral-corpus"``) — the sidecar convention the catalog and Swift decode.
RESIDUAL_NORM_SOURCE_NEUTRAL_CORPUS = "neutral-corpus"

# Extraction only accepts a neutral corpus as the norm denominator when it has
# at least this many texts (``extract(...)``'s ``len(neutral_texts) >= 4``
# gate); a backfilled denominator must clear the same bar.
MINIMUM_CORPUS_TEXTS = 4

#: The files a direct backfill (the route and the engine CLI) writes into its
#: run folder besides the new vector: ``run_config.RUN_CONFIG_FILENAME``.
#: A test pins the two equal.
DIRECT_RUN_FILES = ("config.json",)


def check_direct_run(run_directory: str, output_name: str) -> None:
    """:func:`check_run_folder` for the route's and the engine CLI's run
    folder: the vector opens, and ``config.json`` reads back as this run's."""
    check_run_folder(run_directory, output_name, DIRECT_RUN_FILES)
    with open(os.path.join(run_directory, DIRECT_RUN_FILES[0]), encoding="utf-8") as handle:
        if json.load(handle).get("runType") != "norm-backfill":
            raise ValueError(
                f"the run document {DIRECT_RUN_FILES[0]} does not read back as "
                "this run's, so this run is not published as a success")


def output_name_refusal(output_name: str, *, inherited: bool) -> str | None:
    """A direct backfill's refusal of an output name one of its run's files
    has, or None. ``inherited``: the name is the source vector's own."""
    clash = norm_table.output_name_clash(output_name, DIRECT_RUN_FILES)
    if clash is None:
        return None
    return (("the source vector's own name is used when no output name is "
             "given, and " if inherited else "") + clash)


def check_run_folder(run_directory: str, output_name: str,
                     documents=()) -> None:
    """Before success is published: the new vector opens with the normal
    loader, and each run document in ``documents`` reads as a JSON object.
    Raises ``ValueError`` with the true reason, naming files by name."""
    try:
        vector_store.load(run_directory, output_name)
    except Exception as exc:  # noqa: BLE001 - any failure is the reason
        raise ValueError(
            f"the new vector {output_name} does not open after it was written "
            f"({norm_table.plain_error(exc)}), so this run is not published "
            "as a success") from None
    for document in documents:
        try:
            with open(os.path.join(run_directory, document), encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"the run document {document} cannot be read after the run "
                f"was written ({norm_table.plain_error(exc)}), so this run is "
                "not published as a success") from None
        if not isinstance(value, dict):
            raise ValueError(
                f"the run document {document} is not a JSON object after the "
                "run was written, so this run is not published as a success")


@dataclass
class BackfillResult:
    run_directory: str
    artifact_id: str                # "<run_directory>/<name>" (catalog id)
    vectors_path: str
    sidecar_path: str
    residual_norm_per_layer: list[float]
    residual_norm_source: str
    residual_norm_convention: str
    layer_count: int
    neutral_corpus_hash: str


    #: ``"measured"`` (this run measured the norms for this artifact) or
    #: ``"stored-table"`` (taken from a table measured once, see
    #: :mod:`norm_table`; the sidecar then carries a ``normTable`` block).
    norms_origin: str = "measured"
    #: The table the norms were taken from, or the table this measurement
    #: was stored as: only ever a table whose norms ARE the published ones
    #: (None when no table was used or stored, or when the stored table of
    #: this identity disagrees with this measurement).
    table_path: str | None = None
    #: A stored table of this identity that this measurement disagrees with,
    #: kept unchanged: ``{"store", "fileName", "fileSHA256", "differs": True}``
    #: (None when there is none). Never the source of the published norms.
    #: After a stamp, the same block (with ``changedDuringRun`` and a
    #: ``message``) says the stored file changed while this run used it
    #: (:func:`norm_table.changed_in_store`).
    retained_table: dict | None = None
    #: The bytes of the table the published norms came from, as they were
    #: when it was read; a caller that copies the table writes these.
    table_data: bytes | None = field(default=None, repr=False)
    #: The full commit the norms were measured on (lower case), when known.
    measurement_revision: str | None = None


def _replaced_norm_source(sidecar, redenominate: bool) -> str | None:
    if not sidecar.residualNormPerLayer:
        return None
    source = sidecar.residualNormSource or "unrecorded"
    if not redenominate:
        raise ValueError(
            f"artifact already has residual norms (source: {source}) — "
            "backfill never overwrites; pass redenominate to write a NEW "
            "artifact denominated on the neutral corpus")
    if source.startswith("neutral-corpus"):
        raise ValueError(
            f"artifact is already neutral-corpus denominated ({source}) — "
            "nothing to redenominate")
    return source


def _require_model(sidecar, model_id: str, what: str) -> None:
    # HARD guard: a norm table is a per-model measurement (same contract as
    # the reader model guard).
    if sidecar.modelID != model_id:
        raise ValueError(
            f"vectors were extracted on model {sidecar.modelID!r}; {what} is "
            f"{model_id!r} — a residual-norm table is a per-model measurement, "
            "backfill it on the artifact's own model")


def _load_corpus(corpus_path: str):
    corpus = stimulus_set.load_texts(corpus_path)
    if len(corpus.texts) < MINIMUM_CORPUS_TEXTS:
        raise ValueError(
            f"neutral corpus has {len(corpus.texts)} texts; extraction requires at "
            f"least {MINIMUM_CORPUS_TEXTS} for a norm denominator")
    return corpus


def aligned_norms(norms, layer_count: int, *, measured: bool = True) -> list[float]:
    """The denominator for an artifact of ``layer_count`` layers.

    A non-finite norm ANYWHERE means the forward pass overflowed (fp16
    activation blow-up, the Gemma-3 failure mode) — the whole measurement is
    untrustworthy as a denominator, even at layers before the overflow. Same
    rule as the Swift twin's alignedNorms.

    Equality-or-prefix alignment (mirrors the Swift twin's alignedNorms):
    reader-/SAE-derived artifacts deliberately carry vectors only up to their
    injection layer (zeros-below convention), so the measurement may
    legitimately cover MORE layers than the artifact — take the block-index
    prefix. Fewer measured layers than vectors means the wrong model."""
    norms = list(norms)
    if not all(math.isfinite(n) for n in norms):
        raise ValueError(
            "measured residual norms contain non-finite values — activation "
            "overflow; re-measure with a float32-capable dtype (Gemma 3 needs "
            "float32 on MPS)")
    if len(norms) < layer_count:
        raise ValueError(
            f"{'measured' if measured else 'the stored table has'} {len(norms)} "
            f"per-layer norms but the artifact has {layer_count} layers — "
            "wrong model family for this artifact")
    return norms[:layer_count]


def table_identity(sidecar, corpus_hash: str, *, revision: str | None = None,
                   model_id: str | None = None) -> dict:
    """The :mod:`norm_table` identity a measurement for ``sidecar`` has:
    its model, the revision (the given one, else the sidecar's), the corpus,
    and the reading position backfill measures it at."""
    return norm_table.identity(
        model_id=model_id or sidecar.modelID,
        revision=revision if revision is not None else sidecar.revision,
        corpus_sha256=corpus_hash,
        reading_position=norm_table.reading_position_label(
            sidecar.readingPosition),
        substrate=vector_store.SUBSTRATE,
        convention=RESIDUAL_NORM_CONVENTION)


def table_fields(candidate, layer_count: int) -> dict:
    """The sidecar fields a record stamped from a stored table carries: the
    same four a measurement writes, plus the ``normTable`` provenance block
    that says the norms were taken from a table measured once, in another
    run, rather than measured for this record."""
    table = candidate.table
    ident = table["identity"]
    return {
        "residualNormPerLayer": aligned_norms(
            table["residualNormPerLayer"], layer_count, measured=False),
        "residualNormSource": RESIDUAL_NORM_SOURCE_NEUTRAL_CORPUS,
        "residualNormConvention": ident["residualNormConvention"],
        "neutralCorpusHash": ident["neutralCorpusSHA256"],
        norm_table.STAMP_KEY: norm_table.stamp(candidate),
    }


def _write_artifact(vector_dir: str, name: str, run_directory: str, *,
                    fields: dict, replaced_norm_source: str | None,
                    output_name: str | None, layer_count: int,
                    norms_origin: str, table_path: str | None,
                    source_reference: str | None = None,
                    measurement_revision: str | None = None,
                    retained_table: dict | None = None,
                    table_data: bytes | None = None,
                    run_files=DIRECT_RUN_FILES
                    ) -> BackfillResult:
    out_name = output_name or name
    clash = norm_table.output_name_clash(out_name, run_files)
    if clash:
        # Callers refuse this before any model load; this is the last guard.
        raise ValueError(clash)
    measurement_revision = norm_table.normalize_revision(measurement_revision)
    if not norm_table.is_pinned_revision(measurement_revision):
        measurement_revision = None
    # Copy the artifact as raw bytes/raw JSON, not through the dataclass, so
    # sidecar fields this engine does not model survive untouched.
    source_vectors_path = os.path.join(vector_dir, f"{name}.safetensors")
    source_sidecar_path = os.path.join(vector_dir, f"{name}.json")
    with open(source_vectors_path, "rb") as handle:
        vector_bytes = handle.read()
    with open(source_sidecar_path, encoding="utf-8") as handle:
        sidecar_dict = json.load(handle)

    # Backfill IS the opt-in migration to the current denominator convention:
    # the norms were measured by this code, through ``extractor.activations``
    # (now, or once for a stored table of the same identity) — one window-mean
    # per text, averaged with equal weight per text — so the stamp is
    # ``residual_norm_convention.PER_TEXT_MEAN``, the rule that was actually
    # applied. Legacy artifacts are never stamped in place — running backfill
    # is how a researcher chooses to move one onto the stamped convention.
    sidecar_dict.update(fields)
    if norm_table.STAMP_KEY not in fields:
        # Norms measured for this record replace any taken from a table, so
        # a ``normTable`` block the source carried no longer describes them.
        sidecar_dict.pop(norm_table.STAMP_KEY, None)
    # Pinned provenance contract (Swift decodes this exact shape;
    # replacedNormSource is optional and present only on redenomination).
    sidecar_dict["normBackfill"] = {
        "sourceArtifact": source_reference or os.path.join(vector_dir, name),
        "sourceVectorsHash": hashlib.sha256(vector_bytes).hexdigest(),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **({"replacedNormSource": replaced_norm_source}
           if replaced_norm_source else {}),
        # The full commit the norms were measured on, when known: on a record
        # measured for itself, the revision the measuring model was pinned
        # to; on one stamped from a table, the table's. Never the record's
        # own extraction ``revision``, which is left as it was.
        **({"measurementRevision": measurement_revision}
           if measurement_revision else {}),
    }

    os.makedirs(run_directory, exist_ok=True)
    vectors_path = os.path.join(run_directory, f"{out_name}.safetensors")
    with open(vectors_path, "wb") as handle:
        handle.write(vector_bytes)
    sidecar_path = os.path.join(run_directory, f"{out_name}.json")
    with open(sidecar_path, "w", encoding="utf-8") as handle:
        json.dump(sidecar_dict, handle, sort_keys=True, indent=2)
    check_run_folder(run_directory, out_name)

    return BackfillResult(
        run_directory=run_directory,
        artifact_id=os.path.join(run_directory, out_name),
        vectors_path=vectors_path, sidecar_path=sidecar_path,
        residual_norm_per_layer=list(fields["residualNormPerLayer"]),
        residual_norm_source=RESIDUAL_NORM_SOURCE_NEUTRAL_CORPUS,
        residual_norm_convention=fields["residualNormConvention"],
        layer_count=layer_count,
        neutral_corpus_hash=fields["neutralCorpusHash"],
        norms_origin=norms_origin, table_path=table_path,
        retained_table=retained_table, table_data=table_data,
        measurement_revision=measurement_revision)


def backfill_norms(model, vector_dir: str, name: str, corpus_path: str,
                   run_directory: str, *, output_name: str | None = None,
                   redenominate: bool = False,
                   table_directory: str | None = None,
                   table_directories: list[str] | None = None,
                   log=None, source_reference: str | None = None,
                   measurement_revision: str | None = None,
                   run_files=DIRECT_RUN_FILES
                   ) -> BackfillResult:
    """Measure per-layer residual norms for an existing vector artifact on a
    pinned neutral corpus and write a NEW artifact into ``run_directory``.

    The vectors bytes are copied verbatim; the sidecar is copied with only
    ``residualNormPerLayer`` / ``residualNormSource`` /
    ``residualNormConvention`` / ``neutralCorpusHash`` updated plus a
    ``normBackfill`` provenance stamp — every other field
    (extraction method, stimulus hashes, reader provenance, …) is preserved
    byte-for-byte, including fields this engine does not know about.

    ``redenominate`` (loud, never silent — the same override pattern as
    ``freeze --force``): re-measures an artifact whose EXISTING norms were
    taken on a non-neutral distribution (``extraction-stimuli``, the legacy
    concept-dependent denominator, under which "α = 1 norm units" does not
    mean what the methods policy promises). Refused when the artifact is
    already neutral-corpus denominated; the provenance stamp records the
    replaced source. The original artifact is never mutated either way.

    ``table_directory``: when given, the FULL measured table (before the
    prefix is taken) is stored there once, under its :mod:`norm_table`
    identity, if the model has a pinned revision. ``table_directories`` are
    read first: a stored table this measurement disagrees with is kept
    unchanged, and the disagreement is logged with both provenances. Without
    either, nothing is stored or compared (the historical behavior).

    ``source_reference``: how ``normBackfill.sourceArtifact`` names the
    source. By default its path on this machine (the pinned historical
    value); a managed job passes the workspace-relative reference, so a
    record that travels in a bundle names no machine's path.

    ``measurement_revision``: the full commit the model was pinned to (the
    route and the managed job pin it); otherwise the loaded model's own
    ``revision``. Recorded as ``normBackfill.measurementRevision`` when it
    is a full commit. ``run_files``: the other files the caller writes into
    ``run_directory``; an output name that would collide with one is refused.
    """
    say = log or (lambda _m: None)
    clash = norm_table.output_name_clash(output_name or name, run_files)
    if clash:
        raise ValueError(clash)
    if measurement_revision is None:
        measurement_revision = getattr(model, "revision", None)
    vectors, sidecar = vector_store.load(vector_dir, name)
    replaced_norm_source = _replaced_norm_source(sidecar, redenominate)
    _require_model(sidecar, model.model_id, "the loaded model")
    corpus = _load_corpus(corpus_path)

    # Same reading-position semantics as extraction: the position stamped in
    # the sidecar, resolved by the same ``from_label`` helper routes use.
    position = from_label(sidecar.readingPosition or "")
    measured = extractor.activations(model, corpus.texts, position)
    full = list(measured.residual_norm_per_layer)
    norms = aligned_norms(full, vectors.layer_count)

    table_path = None
    table_data = None
    retained = None
    if table_directory is not None:
        ident = table_identity(sidecar, corpus.hash,
                               revision=getattr(model, "revision", None),
                               model_id=model.model_id)
        on = norm_table.measured_on(model)
        prior = norm_table.lookup(ident, list(table_directories or [])
                                  + [table_directory])
        for candidate in prior.candidates:
            if candidate.table["residualNormPerLayer"] != full:
                retained = retained or candidate
                say("RESIDUAL-NORM TABLE DISAGREEMENT: this measurement "
                    f"(run {run_directory}, measured on {on}) differs from the "
                    f"stored table {candidate.path} (measured in "
                    f"{candidate.describe()['measuredInRun']} on "
                    f"{candidate.table.get('measuredOn')}). The stored table is "
                    "kept unchanged; this artifact carries its own measurement")
        stored = norm_table.store(
            ident, full, measured_on=on, corpus_text_count=len(corpus.texts),
            provenance={"runDirectory": norm_table.run_name(run_directory),
                        "date": norm_table.now(),
                        "engineVersion": _engine_version(),
                        "sourceArtifact": norm_table.portable_artifact(
                            os.path.join(vector_dir, name))},
            directory=table_directory, log=say)
        if stored is not None and stored.table["residualNormPerLayer"] == full:
            table_path, table_data = stored.path, stored.data
        elif stored is not None:
            # The store kept an earlier table of this identity that this
            # measurement disagrees with: it is not where these norms came
            # from, so it is reported apart, never as their source.
            retained = stored
    retained_table = None
    if retained is not None:
        retained_table = {**norm_table.reference(retained),
                          "fileSHA256": retained.file_sha256, "differs": True}

    fields = {"residualNormPerLayer": list(norms),
              "residualNormSource": RESIDUAL_NORM_SOURCE_NEUTRAL_CORPUS,
              "residualNormConvention": RESIDUAL_NORM_CONVENTION,
              "neutralCorpusHash": corpus.hash}
    return _write_artifact(vector_dir, name, run_directory, fields=fields,
                           replaced_norm_source=replaced_norm_source,
                           output_name=output_name,
                           layer_count=vectors.layer_count,
                           norms_origin="measured", table_path=table_path,
                           source_reference=source_reference,
                           measurement_revision=measurement_revision,
                           retained_table=retained_table,
                           table_data=table_data, run_files=run_files)


def lookup_table(vector_dir: str, name: str, corpus_path: str,
                 table_directories: list[str], *,
                 revision: str | None = None):
    """The stored-table lookup for an artifact: no model, no forward pass.
    ``revision`` is the revision the caller pinned (else the sidecar's)."""
    _vectors, sidecar = vector_store.load(vector_dir, name)
    corpus = stimulus_set.load_texts(corpus_path)
    return norm_table.lookup(
        table_identity(sidecar, corpus.hash, revision=revision),
        table_directories)


def stamp_from_table(vector_dir: str, name: str, corpus_path: str,
                     run_directory: str, candidate, *,
                     output_name: str | None = None,
                     redenominate: bool = False,
                     source_reference: str | None = None,
                     run_files=DIRECT_RUN_FILES) -> BackfillResult:
    """:func:`backfill_norms` with NO model: the norms come from a stored
    table (:mod:`norm_table`) of the artifact's own measurement identity.

    Same output as a measurement (a NEW artifact, the same four fields, the
    same ``normBackfill`` block, the same prefix alignment) and the same
    refusals (norms already present, wrong model, too few corpus texts,
    non-finite values), plus a ``normTable`` block naming the table, its file
    hash, its identity, and the run that measured it."""
    clash = norm_table.output_name_clash(output_name or name, run_files)
    if clash:
        raise ValueError(clash)
    vectors, sidecar = vector_store.load(vector_dir, name)
    replaced_norm_source = _replaced_norm_source(sidecar, redenominate)
    ident = candidate.table["identity"]
    _require_model(sidecar, ident["modelID"], "the stored table's model")
    if sidecar.revision and not norm_table.same_revision(sidecar.revision,
                                                         ident["revision"]):
        raise ValueError(
            f"the artifact records revision {sidecar.revision!r}; the stored "
            f"table was measured on {ident['revision']!r}")
    if norm_table.reading_position_label(sidecar.readingPosition) \
            != ident["readingPosition"]:
        raise ValueError(
            "the stored table was measured at reading position "
            f"{ident['readingPosition']!r}, not the artifact's")
    corpus = _load_corpus(corpus_path)
    if corpus.hash != ident["neutralCorpusSHA256"]:
        raise ValueError("the neutral corpus is not the one the stored table "
                         "was measured on")
    fields = table_fields(candidate, vectors.layer_count)
    result = _write_artifact(vector_dir, name, run_directory, fields=fields,
                             replaced_norm_source=replaced_norm_source,
                             output_name=output_name,
                             layer_count=vectors.layer_count,
                             norms_origin="stored-table",
                             table_path=candidate.path,
                             source_reference=source_reference,
                             measurement_revision=ident["revision"],
                             table_data=candidate.data,
                             run_files=run_files)
    result.retained_table = norm_table.changed_in_store(candidate)
    if result.retained_table:
        result.table_path = None        # the file there is no longer the source
    return result


def _engine_version() -> str | None:
    try:
        from ..build_identity import engine_version
        return engine_version()
    except Exception:  # noqa: BLE001 - provenance only
        return None
