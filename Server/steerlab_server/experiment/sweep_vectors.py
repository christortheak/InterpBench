"""The vectors a resumed sweep steers its remaining cells with.

A sweep keeps the vectors it extracted when it starts, and a promotion carries
those. A resume used to extract again, so a cell scored after a pause could be
steered by a direction the run does not hold: another one wherever the
concept's files had been edited meanwhile. Now it steers with the kept vector
and the residual norms stored with it, which are all that a cell's injection
is built from, and extracts nothing.

Where a kept vector cannot be used the concept is extracted again, as before,
and the result is compared with the kept one (:func:`difference`). The entry of
one that differs, or that nothing can be compared with, joins the sweep's
changed inputs (``sweep_inputs``), and that concept has no winner.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os

import numpy as np

from ..steering import vector_store
from . import sweep_inputs
from . import vector_materialization as vm

#: The largest relative L2 difference, at any layer, between what two
#: extractions inject at one strength that is still called the same direction.
#: Two devices do not add the same numbers in the same order, so equal bytes
#: cannot be asked for. One rounding step of bfloat16, the coarsest precision
#: a model runs in, is 2**-8 of a number (0.4%), and an extraction of a small
#: model at float32 and at bfloat16 differed by 0.8%; one changed word in one
#: example moved it by more than 50%.
DIRECTION_TOLERANCE = 0.02


def _effective(bundle) -> list:
    """What each layer adds to the residual stream at strength 1."""
    norms = bundle.residual_norm_per_layer or []
    found = []
    for layer, vector in enumerate(bundle.vectors.per_layer):
        values = np.asarray(vector, dtype=np.float64)
        length = float(np.linalg.norm(values))
        residual = float(norms[layer]) if layer < len(norms) else 0.0
        found.append(values * (residual / length) if length > 0 else values)
    return found


def difference(kept, fresh) -> float:
    """The largest relative L2 difference between two bundles' injections at
    any layer; infinite where they do not have the same shape."""
    one, two = _effective(kept), _effective(fresh)
    if len(one) != len(two) or any(a.shape != b.shape for a, b in zip(one, two)):
        return float("inf")
    worst = 0.0
    for a, b in zip(one, two):
        length, apart = float(np.linalg.norm(a)), float(np.linalg.norm(a - b))
        if apart > 0:
            worst = max(worst, apart / length if length > 0 else float("inf"))
    return worst


def digest(bundle) -> str:
    """SHA-256 of :func:`_effective`, as float32."""
    found = hashlib.sha256()
    for layer in _effective(bundle):
        found.update(np.asarray(layer, dtype="<f4").tobytes())
    return found.hexdigest()


def _read(run_directory: str, name: str):
    """``(bundle, None)`` for the vector this run kept, or ``(None, why)``."""
    try:
        vectors, card = vector_store.load(run_directory, name)
    except Exception as exc:  # noqa: BLE001 — whatever is wrong, the sweep goes on
        return None, f"it could not be read ({type(exc).__name__}: {exc})"
    norms = [float(x) for x in card.residualNormPerLayer or []]
    if not norms or not np.isfinite(norms).all():
        return None, "it holds no usable residual norms"
    return vm.ConceptVectorBundle(
        vectors=vectors, residual_norm_per_layer=norms,
        residual_norm_source=card.residualNormSource or "",
        stimulus_hash=card.stimulusSetHash), None


def _fits(bundle, model) -> bool:
    """Whether the loaded model has the vector's shape (a branch may come to
    name a model of another size). True where the model cannot say."""
    for mine, attribute in ((bundle.vectors.layer_count, "num_layers"),
                            (bundle.vectors.hidden_size, "hidden_size")):
        try:
            theirs = getattr(model, attribute)
        except AttributeError:
            continue
        if isinstance(theirs, int) and theirs != mine:
            return False
    return True


def _is_absent(run_directory: str, name: str) -> bool:
    return not any(os.path.exists(os.path.join(run_directory, name + suffix))
                   for suffix in (".json", ".safetensors"))


def for_resume(model, manifest, root, run_directory: str, rows: list, finished,
               log) -> tuple[dict, dict]:
    """``(bundles, changes)``: what each concept is steered with from here,
    and the changed-input entry of each whose direction is not the kept one.
    A concept in ``finished`` has no cell left, and may have no bundle.

    A concept pinned to an artifact is materialized from it as always: its
    bytes are checked against the study's own hashes, so a kept copy that
    cannot be read leaves nothing in doubt."""
    kept, unusable, fresh_for = {}, {}, []
    for concept in manifest.concepts:
        name = concept.name
        kept[name], why = _read(run_directory, name)
        if why is None and not _fits(kept[name], model):
            why = "the model now loaded has another shape"
        if why is not None:
            unusable[name] = why
        if name not in finished and (concept.is_pinned_artifact or why is not None):
            fresh_for.append(concept)
    fresh = vm.extract_all(model, dataclasses.replace(manifest, concepts=fresh_for),
                           root) if fresh_for else {}
    bundles, changes = {}, {}
    # In the order an extraction gives them, which is the grid's.
    for concept in sorted(manifest.concepts,
                          key=lambda c: c.options.method.is_grand_mean):
        name, mine = concept.name, kept[concept.name]
        if concept not in fresh_for:
            bundles[name] = mine
            continue
        bundles[name] = now = fresh[name]
        if mine is not None:
            if difference(mine, now) <= DIRECTION_TOLERANCE:
                continue
            then = digest(mine)
        elif concept.is_pinned_artifact:
            continue
        elif _is_absent(run_directory, name) and not any(
                r.get("concept") == name and r.get("layer") != -1 for r in rows):
            # None was kept and none was used: this one is the sweep's.
            vm.persist_vectors({name: now}, manifest, model, run_directory)
            log(f"resume: this run kept no vector for {name}, and none of its cells "
                "is scored yet, so the one extracted now is kept")
            continue
        else:
            then = sweep_inputs.UNREADABLE
        log(f"⚠︎ resume: the vector this run kept for {name} is not used"
            + (f": {unusable[name]}" if name in unusable else ""))
        changes[name] = {
            "input": sweep_inputs.DIRECTION,
            "file": f"runs/{os.path.basename(run_directory)}/{name}.safetensors",
            "then": then, "now": digest(now)}
    return bundles, changes
