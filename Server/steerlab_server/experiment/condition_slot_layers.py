"""A condition's steering slot against the layers its vector will have, before
the run.

A study condition that steers on a slot of its own (no agent) names a layer.
The run refuses one the vector does not have
(:func:`steering_layers.slot_center`), but that used to be the first place it
was met: when the run reached that condition, after the conditions before it
had been measured. This module says the same sentence earlier, in three
places:

* where the slot is WRITTEN (``experiment_store.declare_condition``);
* at ``verify`` on a draft, so ``freeze`` refuses it, and for a study frozen
  before the rule at submission and at run start, before the queue and the
  model load (``study_admission.settings_refusal``), with a ``refusedWhenRun``
  note on its ``verify`` (:func:`frozen_advisory`);
* at run start once the run HAS its vectors and before the first condition is
  measured (:func:`refuse_against_vectors`), which is exact.

The first two need the vector's depth before there is a vector, and it is
known only sometimes:

* a concept pinned to a vector file has exactly that file's layers, read from
  its sidecar;
* a concept the run derives again has the model's depth, which is known when
  the vectors this workspace already holds for that model agree on one
  (``experiment_store.cached_depth``, the lookup ``set-sweep-grid`` uses);
* anything else decides nothing here: no vectors for the model yet, vectors
  that disagree, a method whose vectors are partial by construction, or a
  concept that is not attached. The run-start check still catches it.

An ablating slot covers every layer and is not judged by its layer, and a
study whose declared type keeps its concept conditions inert has no slot that
runs. Swift twin: ``ConditionSlotLayers``, same sentences.

A slot whose layer is not a whole number (``1.75``, ``true``) is said in the
same places, whatever is known of the vector's depth: it names no layer at
all. ``Manifest`` still loads such a study, reading the layer as ``int()``
does, so a frozen one's runs stay readable; these checks are what keep it
from running. The write refuses it outright
(``experiment_store._condition_entry``). No Swift twin: the Mac engine
cannot decode such a document.
"""

from __future__ import annotations

import json
import os

from . import steering_layers

#: Where a depth was read from, said in the repair so a wrong depth can be
#: traced to the files that state it.
PINNED_SOURCE = "the vector file its concept is pinned to"


def workspace_source(model_id: str) -> str:
    return f"the vectors this workspace holds for {model_id}"


def _pinned_depth(block: dict, root: str | None) -> int | None:
    """The layer count the pinned artifact's sidecar states, or None."""
    from . import paths
    rel = str(block.get("path") or "")
    if not rel:
        return None
    base = paths.project_root() if root is None else root
    path = rel if os.path.isabs(rel) else os.path.join(base, rel)
    try:
        with open(path + ".json", encoding="utf-8") as handle:
            sidecar = json.load(handle)
    except (OSError, ValueError):
        return None  # a missing or unreadable pin is verify's own violation
    count = sidecar.get("layerCount") if isinstance(sidecar, dict) else None
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        return None
    return count


class _Depths:
    """How many layers each attached concept's vector will have, as far as
    that is known before the run. The workspace is scanned at most once, and
    only when a slot needs the model's depth."""

    def __init__(self, document: dict, root: str | None):
        self._root = root
        self._model_id = str(document.get("modelID") or "")
        self._revision = str(document.get("modelRevision") or "") or None
        self._concepts = {
            str(c.get("name")): c for c in document.get("concepts") or []
            if isinstance(c, dict)}
        self._model_depth: int | None = None
        self._scanned = False

    def of(self, concept: str) -> tuple[int, str] | None:
        from . import catalog
        ref = self._concepts.get(concept)
        if ref is None:
            return None
        options = ref.get("options") if isinstance(ref.get("options"), dict) else {}
        method = str(options.get("method") or "")
        if method == "pinnedArtifact":
            block = ref.get("vectorArtifact")
            depth = _pinned_depth(block, self._root) if isinstance(block, dict) else None
            return None if depth is None else (depth, PINNED_SOURCE)
        if method in catalog.PARTIAL_DEPTH_METHODS:
            return None
        if not self._scanned:
            from . import experiment_store
            self._scanned = True
            if self._model_id:
                try:
                    self._model_depth = experiment_store.cached_depth(
                        self._model_id, self._root, revision=self._revision).depth
                except (OSError, TypeError, ValueError):
                    # A sidecar the catalog cannot read (a layer count that is
                    # not a number): this check was never the place to say so.
                    self._model_depth = None
        if not self._model_depth:
            return None
        return self._model_depth, workspace_source(self._model_id)


def findings(document: dict, root: str | None, *,
             conditions: list | None = None) -> list[tuple[str, str]]:
    """``(sentence, where the depth was read)`` for every steering slot of
    ``document``'s conditions (or of ``conditions``, entries in the stored
    shape) at a layer its vector will not have. Empty when nothing is known
    to be outside."""
    from .manifest import concept_machinery_operative
    # Only conditions a run executes (``manifest.effective_conditions``): a
    # study with agent arms runs its baseline and its agents, and carries
    # its conditions without running them.
    if document.get("variantConditions") or not concept_machinery_operative(document):
        return []
    depths = _Depths(document, root)
    found: list[tuple[str, str]] = []
    for condition in (document.get("conditions") or []) if conditions is None else conditions:
        if not isinstance(condition, dict):
            continue
        for slot in condition.get("slots") or []:
            if not isinstance(slot, dict) or str(slot.get("mode") or "add") == "ablate":
                continue
            concept = str(slot.get("concept") or "")
            layer = steering_layers.whole_layer(slot.get("layer"))
            if layer is None:
                # No layer of any vector. Nothing was read to learn it, so
                # the finding names no source.
                if "layer" in slot:
                    found.append((
                        f"condition '{condition.get('name')}': "
                        + steering_layers.slot_not_whole_problem(concept, slot["layer"]),
                        ""))
                continue
            known = depths.of(concept)
            if known is None:
                continue
            depth, source = known
            problem = steering_layers.slot_problem(concept, layer, depth)
            if problem:
                found.append((f"condition '{condition.get('name')}': {problem}", source))
    return found


def problems(manifest, root: str | None) -> list[str]:
    """The sentences alone, for ``verify`` on a draft."""
    return [sentence for sentence, _ in findings(manifest.raw, root)]


def repair(name: str, found: list[tuple[str, str]], *, frozen: bool) -> str:
    """What to do about ``found``, for the reader's authoring client."""
    from . import command_vocabulary as vocabulary
    # A layer that is not a whole number was read from no file.
    sources = list(dict.fromkeys(source for _, source in found if source))
    read_from = (" (the layers are read from " + " and ".join(sources) + ")"
                 if sources else "")
    a_layer = ("a layer its vector has" if all(source for _, source in found)
               else "a whole-number layer its vector has")
    again = vocabulary.authoring(
        f"experiment declare-condition {name + '-v2' if frozen else name} "
        "<condition> --slots <concept>:<layer>:<alpha> --alpha-units norm|raw")
    if frozen:
        return ("duplicate the study, declare the condition again in the copy "
                f"with {a_layer}, then validate and freeze the copy: "
                + vocabulary.authoring(f"experiment duplicate {name} {name}-v2")
                + ", then " + again + read_from)
    return (f"declare the condition again with {a_layer} (the "
            "same name replaces it): " + again + read_from)


def refusal(manifest, root: str | None):
    """The refusal a step that runs the study gives on its conditions' slots,
    or None: at submission and at run start, before the queue and the model
    load. Swift twin: ``ConditionSlotLayers.refusal``."""
    from . import lifecycle_gates
    found = findings(manifest.raw, root)
    if not found:
        return None
    return lifecycle_gates.refusing(
        lifecycle_gates.STUDY_DECLARATION,
        "; ".join(sentence for sentence, _ in found),
        repair=repair(manifest.name, found, frozen=manifest.status != "draft"))


def frozen_advisory(manifest, root: str | None) -> str | None:
    """What ``verify`` says of a frozen study with such a slot: it still
    verifies, so its runs stay readable, and the reader learns here that
    running it needs a corrected duplicate. Advisory code ``refusedWhenRun``.
    Swift twin: ``ConditionSlotLayers.frozenAdvisory``."""
    if manifest.status == "draft":
        return None
    found = findings(manifest.raw, root)
    if not found:
        return None
    return ("this study will be refused when its run is submitted or started, "
            "because " + "; ".join(sentence for sentence, _ in found)
            + ". To run it: " + repair(manifest.name, found, frozen=True))


def refuse_declared(name: str, document: dict, entries: list[dict],
                    root: str | None) -> None:
    """Refuse to write ``entries`` (conditions in the stored shape) into
    ``document`` when one steers at a layer its vector will not have."""
    from . import lifecycle_gates
    from .manifest_errors import ExperimentStoreError
    found = findings(document, root, conditions=entries)
    if found:
        raise ExperimentStoreError(
            "; ".join(sentence for sentence, _ in found),
            gate=lifecycle_gates.STUDY_DECLARATION,
            repair=repair(name, found, frozen=False))


def refuse_against_vectors(conditions, bundles: dict) -> None:
    """Run start, once the run has its vectors and before the first condition
    is measured: every steering slot against the vector it will steer with.
    Exact, where the checks above go by a depth read from files. Raises what
    the condition itself would raise when the run reached it
    (:func:`steering_layers.slot_center`). A slot whose concept has no vector
    is left to the refusal that names that."""
    for condition in conditions:
        for slot in condition.slots:
            bundle = bundles.get(slot.concept)
            if slot.is_ablation or bundle is None:
                continue
            steering_layers.slot_center(
                condition.name, slot.concept, slot.layer, bundle.vectors.layer_count)
