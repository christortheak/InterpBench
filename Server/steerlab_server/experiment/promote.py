"""Headless Promote: mint an agent (variant artifact) from a sweep-selected cell.

The lifecycle edge between screening and confirmation: a sweep selects a
``<concept>-recommended`` condition under a data-declared criterion and stamps
selection provenance; ``promote`` turns that cell into a named, reusable
variant artifact carrying a *birth certificate* — which sweep run, which
resolved criterion, which dev split, which cell, which metrics — so an
evidence-grade agent can prove its settings were chosen on dev data by a
predeclared rule, before held-out confirmation or panel studies.

Promoting an arbitrary non-selected cell is possible but LOUD: it requires an
explicit ``cell`` override and is stamped ``promotedBy: "manualOverride"``
(never silently — the same pattern as ``freeze --force``).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from ..build_identity import engine_version
from ..steering.vector_store import SUBSTRATE
from . import (catalog, lifecycle_gates, model_variant, paths,
               recipe_identity, recipe_since_sweep, run_epoch)
from .manifest import Manifest


class PromoteError(lifecycle_gates.LifecycleRefusalMixin, RuntimeError):
    """A promotion refusal.

    WP0 step 8: it now CARRIES its gate id and repair when the refusal is one
    of the closed lifecycle vocabulary's (``promotionEvidence``,
    ``promotionEpoch``, ``artifactPin``). Strictly additive — the base is still
    ``RuntimeError``, ``str(exc)`` is unchanged, every existing ``except
    PromoteError`` still catches, and a raise with no gate keyword behaves
    exactly as it always did.
    """


@dataclass(frozen=True)
class PromotionPins:
    """The PINNED promotion contract (B2, 2026-07-26).

    Promotion used to resolve its own inputs by recency: the newest sweep run
    in the workspace, and the newest extraction artifact matching the recipe.
    Both are ambient — they change when unrelated work lands in the
    workspace. With several sweeps per concept (the ordinary state once a
    grid is being iterated), a promote issued after a re-sweep silently bound
    to whichever run was newest, and the birth certificate then recorded a
    cell the researcher had not chosen.

    Every field here is supplied by the caller and VERIFIED against the
    evidence rather than discovered from it:

    - ``sweep_run`` — the only recommendations.json consulted.
    - ``winning_cell`` — must AGREE with that run's recommendation. A
      disagreement means the caller's view is stale, and is refused; it is
      NOT treated as a manual override (an override is a deliberate,
      separately stamped gesture).
    - ``vector_artifact_id`` — the exact extraction artifact to inject. Still
      checked against the experiment's full recipe identity; pinning selects
      *which* artifact, it never waives *whether* it matches.
    - ``vector_artifact_hash`` — the artifact bytes the caller expects.
    - ``experiment_hash`` — the manifest epoch the caller believes it is
      promoting under.

    Unset fields are simply not pinned; ``sweep_run`` alone already removes
    the ambient run lookup.
    """
    sweep_run: str
    experiment_hash: str | None = None
    winning_cell: tuple[int, float] | None = None
    vector_artifact_id: str | None = None
    vector_artifact_hash: str | None = None


def promotion_key(*, experiment: str, experiment_hash: str, concept: str,
                  sweep_run: str | None, layer: int, alpha: float,
                  vector_artifact_id: str, promoted_by: str,
                  agent_name: str,
                  vector_artifact_hash: str | None = None) -> str:
    """Deterministic identity of a promotion REQUEST — the idempotency key.

    A pipeline stage that is retried (auto-resubmit after a checkpoint, a
    re-submitted chain) must not mint a second agent from the same evidence.
    Two promotions agreeing on every field below are the same promotion, so
    the second returns the first instead of creating a duplicate that then
    competes with it in every picker.

    Deliberately EXCLUDES the timestamp: a retry is the same promotion even
    though it happens later. Deliberately INCLUDES the vector bytes: without
    them a retry could validate NEW bytes at the same path and then return an
    OLDER agent whose birth certificate names the old hash. Cross-engine: Swift ``AgentPromotion.promotionKey``
    builds the identical canonical form.

    ``ensure_ascii=False`` is load-bearing (2026-07-27): the house canonical
    form is raw UTF-8 (``recipe_identity.canonical_json``, and the Swift
    twin's ``RecipeIdentity.jsonString``). The default ``ensure_ascii=True``
    escaped non-ASCII to ``\\uXXXX`` while Swift passed it through raw, so a
    concept or agent name with an accent hashed to DIFFERENT keys per engine
    — and an imported server agent was re-minted as a duplicate, the exact
    failure idempotency exists to prevent."""
    canonical = json.dumps({
        "experiment": experiment,
        "experimentHash": experiment_hash,
        "concept": concept,
        "sweepRun": sweep_run,
        "winningCell": {"layer": int(layer), "alpha": float(alpha)},
        "vectorArtifactID": vector_artifact_id,
        # The BYTES, not only the path. Excluding them let a retry validate
        # NEW bytes at the same path and then return an OLDER agent whose
        # birth certificate names the old hash — an artifact asserting
        # provenance it no longer has. Different bytes are a different
        # promotion; identical bytes re-hash identically and stay idempotent.
        "vectorArtifactHash": vector_artifact_hash,
        "promotedBy": promoted_by,
        "agentName": agent_name,
    }, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _artifact_content_hash(artifact) -> str | None:
    """SHA-256 over the artifact's tensor bytes — WHICH bytes were injected,
    not merely which recipe they claim. None when unreadable (an artifact
    that cannot be read will fail later, loudly, at load)."""
    path = os.path.join(artifact.runDirectory, f"{artifact.name}.safetensors")
    try:
        with open(path, "rb") as handle:
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _pole_provenance(ref, artifact, root: str | None, log) -> dict | None:
    """The certificate's MIRRORED-POLE inheritance (cross-engine contract key
    ``promotion.poleProvenance``; Swift twin:
    ``AgentPromotion.poleProvenance``). ``None`` unless the promotion's
    evidence carries a machine-readable swap claim, from one of two provable
    places, in order:

    1. The MATCHED artifact's own sidecar declares ``polesSwappedFromSource``
       — the injected bytes are a minted mirror (:mod:`pole_mirror`), and the
       same sidecar the rest of the certificate already trusts names the
       source pole in ``negatedFrom``.
    2. The manifest's artifact pin declares it (``attach_artifact``'s mirror
       linkage): the pin's own facts (``polesSwappedFromSource``,
       ``sourceStimulusSetHash``) are the study's hash-checked claim and
       inherit directly; the source CONCEPT and TENSOR hash live in the
       pinned artifact's sidecar, which is read here only after its bytes
       re-verify against the pin's ``sha256SidecarHash`` — a missing or
       drifted sidecar downgrades to the pin's facts, loudly, rather than
       inheriting unverifiable claims or refusing a promotion the pin itself
       supports.

    Deliberately NOT inherited: a fresh extraction over role-swapped stimulus
    files. It is tensor-identical to a minted mirror, but the swap is
    recorded nowhere the pins can prove (PROVENANCE.md is prose, and names
    are not evidence), so the honest certificate stays silent — mint the
    mirror (``vectors mirror-poles``) or attach the minted artifact to make
    the claim provable.

    The record's fields, each present only when provable:
    ``{"polesSwappedFromSource": true, "sourceConcept": …,
    "sourceStimulusSetHash": …, "sourceTensorHash": …}``.
    """
    def _from_negated(record: dict, negated) -> dict:
        if isinstance(negated, dict):
            if negated.get("concept"):
                record["sourceConcept"] = str(negated["concept"])
            if negated.get("sha256TensorHash"):
                record["sourceTensorHash"] = str(negated["sha256TensorHash"])
        return record

    try:
        with open(os.path.join(artifact.runDirectory,
                               f"{artifact.name}.json"),
                  encoding="utf-8") as handle:
            sidecar = json.load(handle)
    except (OSError, ValueError):
        sidecar = {}
    if isinstance(sidecar, dict) and sidecar.get("polesSwappedFromSource"):
        record: dict = {"polesSwappedFromSource": True}
        # The qualified hash the mirror carries VERBATIM — the SOURCE
        # concept's order-sensitive stimulus hash.
        if sidecar.get("stimulusSetHash"):
            record["sourceStimulusSetHash"] = str(sidecar["stimulusSetHash"])
        return _from_negated(record, sidecar.get("negatedFrom"))

    pin = getattr(ref, "vector_artifact", None) or {}
    if not pin.get("polesSwappedFromSource"):
        return None
    record = {"polesSwappedFromSource": True}
    if pin.get("sourceStimulusSetHash"):
        record["sourceStimulusSetHash"] = str(pin["sourceStimulusSetHash"])
    pinned_sidecar = None
    sidecar_path = paths.resolve(str(pin.get("path") or ""), root) + ".json"
    try:
        with open(sidecar_path, "rb") as handle:
            raw = handle.read()
        if hashlib.sha256(raw).hexdigest() == pin.get("sha256SidecarHash"):
            decoded = json.loads(raw.decode("utf-8"))
            if isinstance(decoded, dict):
                pinned_sidecar = decoded
    except (OSError, ValueError):
        pinned_sidecar = None
    if pinned_sidecar is None:
        log(f"⚠︎ promote '{ref.name}': the pinned mirrored artifact's "
            f"sidecar at {pin.get('path')}.json is missing or no longer "
            f"hashes {str(pin.get('sha256SidecarHash') or '')[:12]}… — the "
            "certificate carries the manifest pin's facts only")
        return record
    _from_negated(record, pinned_sidecar.get("negatedFrom"))
    if "sourceStimulusSetHash" not in record \
            and pinned_sidecar.get("stimulusSetHash"):
        record["sourceStimulusSetHash"] = \
            str(pinned_sidecar["stimulusSetHash"])
    return record


def _existing_promotion(key: str, root: str | None) -> dict | None:
    """An already-minted agent carrying this promotion key, or None.

    Reads the artifacts directly rather than going through
    ``list_variants``, whose summary rows deliberately omit the promotion
    block."""
    runs = paths.runs_directory(root)
    if not os.path.isdir(runs):
        return None
    for entry in sorted(os.listdir(runs), reverse=True):
        run_dir = os.path.join(runs, entry)
        if not os.path.isdir(run_dir):
            continue
        try:
            names = os.listdir(run_dir)
        except OSError:
            continue
        for fname in names:
            if not fname.endswith(".json") or fname == "config.json":
                continue
            path = os.path.join(run_dir, fname)
            try:
                with open(path, encoding="utf-8") as handle:
                    d = json.load(handle)
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(d, dict) or "injections" not in d:
                continue
            promotion = d.get("promotion")
            if isinstance(promotion, dict) and promotion.get("promotionKey") == key:
                blob = json.dumps(d, indent=2, sort_keys=True)
                return {"variant": d, "path": path, "runDirectory": run_dir,
                        "hash": hashlib.sha256(blob.encode()).hexdigest()}
    return None


def _evidence_layer(value, source: str) -> int:
    """A layer read from stored sweep evidence, held to a whole number
    (``steering_layers.whole_layer``).

    A sweep writes whole layers, but evidence that was imported, recovered,
    or edited by hand may not hold one. ``int()`` read 3.75 as 3 and JSON
    ``true`` as 1, and the agent minted there was stamped
    ``promotedBy: criterion``: its certificate credited the criterion with a
    cell it did not select. ``source`` names the file and the entry. Nothing
    is written, and the evidence is left as it is."""
    from . import steering_layers
    layer = steering_layers.whole_layer(value)
    if layer is None:
        raise PromoteError(
            f"promote: {source} names layer {steering_layers.written(value)}, "
            "which is not a whole number — a sweep selects among whole "
            "layers, so this is not a cell its criterion selected; re-run the "
            "sweep, or promote with an explicit cell override (stamped "
            "manualOverride)")
    return layer


def _run_evidence(sweep_run: str, concept: str,
                  judgment_run: str | None = None) -> str:
    """How :func:`_evidence_layer` names a sweep run's recommendation (for a
    deferred sweep, its judgment run's)."""
    source = (f"sweep run '{sweep_run}'" if judgment_run is None
              else f"judgment run '{judgment_run}'")
    return (f"{source} (recommendations.json, the winningCell "
            f"for '{concept}')")


# --- a deferred sweep, completed by a judgment run -----------------------------

#: How a deferred sweep's own ``recommendations.json`` entry begins while its
#: packets wait to be judged (``sweep_workflow`` writes it). The entry never
#: changes: the selection is in the judgment run that completes the sweep.
AWAITING_JUDGMENT = "awaiting judgment"


class _UnusableCompletion(PromoteError):
    """A sweep's judgment run is there and cannot be relied on. ``reason`` is
    what a promotion by hand records of it."""

    def __init__(self, sweep_run: str, name: str, concept: str, reason: str):
        self.reason = reason
        super().__init__(
            f"promote: the judgment that completed sweep run '{sweep_run}' "
            f"cannot be used for '{concept}': {reason}",
            gate=lifecycle_gates.PROMOTION_EVIDENCE,
            repair=("put the judgment run's folder back as it was written (copy it "
                    "again from where the sweep was judged) and promote again; or "
                    + _sweep_again_repair(name, concept)))


class _ConflictingCompletion(PromoteError):
    """A sweep has accepted judgments that disagree
    (``judgment_evidence.ConflictingJudgments``). ``pinned``: the request
    named the sweep run, so its repair does."""

    def __init__(self, conflict, name: str, concept: str, root, *, pinned: bool = False):
        from . import held_sweep_conditions
        self.conflict = conflict
        super().__init__(
            f"promote: {conflict}, so none of them is used automatically for '{concept}'",
            gate=lifecycle_gates.PROMOTION_EVIDENCE,
            repair=held_sweep_conditions.conflict_choices(
                name, concept, conflict, root,
                sweep_run=conflict.sweep_run if pinned else None))


def awaiting_judgment(entry) -> bool:
    """Whether a sweep run's own entry for a concept says its packets were
    emitted for judging elsewhere."""
    return isinstance(entry, str) and entry.startswith(AWAITING_JUDGMENT)


def completed_judgment(name: str, concept: str, sweep_run: str,
                       root) -> tuple[str, object] | None:
    """``(judgment run, its entry for the concept)`` of the completed judgment
    of a deferred sweep, or None when none has completed it.

    The judgment run is the one the draft's projection uses, chosen and
    verified by the same function (``judgment_evidence.find_judgment_run``).
    One that names this sweep and does not verify is refused, never read as
    absent, and so are several that disagree. The entry is a selection block, or the reason nothing was
    selected. Swift twin: ``AgentPromotion.completedJudgment``."""
    from . import judgment_evidence
    try:
        found = judgment_evidence.find_judgment_run(name, sweep_run, root)
    except judgment_evidence.ConflictingJudgments as conflict:
        raise _ConflictingCompletion(conflict, name, concept, root) from None
    except ValueError as exc:
        raise _UnusableCompletion(sweep_run, name, concept, str(exc)) from exc
    if found is None:
        return None
    run_dir, _marker = found
    judgment_run = os.path.basename(run_dir)
    try:
        with open(os.path.join(run_dir, "recommendations.json"),
                  encoding="utf-8") as handle:
            entries = json.load(handle)
    except (OSError, ValueError):
        entries = None
    entry = entries.get(concept) if isinstance(entries, dict) else None
    if not isinstance(entry, (dict, str)):
        raise _UnusableCompletion(
            sweep_run, name, concept,
            f"judgment run '{judgment_run}' carries no recommendation for it")
    if isinstance(entry, dict):
        named = (entry.get("sweepRun"), entry.get("judgmentRun", judgment_run))
        if named != (sweep_run, judgment_run):
            raise _UnusableCompletion(
                sweep_run, name, concept,
                f"judgment run '{judgment_run}' carries a recommendation stamped "
                f"for sweep run '{named[0]}' and judgment run '{named[1]}', so its "
                "evidence does not name itself (copied or edited run?)")
        entry = {**entry, "judgmentRun": judgment_run}
    return judgment_run, entry


def _awaiting_refusal(name: str, concept: str, sweep_run: str, *,
                      pinned: bool) -> PromoteError:
    """The refusal for a sweep nobody has finished judging."""
    import shlex
    command = " ".join(shlex.quote(word) for word in (
        "steerlab-server", "experiment", "complete-sweep-judgment", name,
        "--awaiting-run", sweep_run)) + " --judgments <judgments-file>"
    again = " ".join(shlex.quote(word) for word in (
        ["steerlab-server", "experiment", "promote", name, concept]
        + (["--sweep-run", sweep_run] if pinned else [])))
    return PromoteError(
        f"sweep run '{sweep_run}' is awaiting judgment for '{concept}': its "
        "blinded packets were emitted, and no completed judgment of them is in "
        "this workspace's runs/ folder, so there is no recommendation to promote "
        f"yet. Judge the packets, then complete the sweep: {command}",
        gate=lifecycle_gates.PROMOTION_EVIDENCE,
        repair=(f"judge the packets, then complete the sweep: {command} (if it was "
                "completed in another workspace, copy that judgment run's folder "
                f"into runs/ instead); then promote again: {again}"))


def _settled_entry(name: str, concept: str, sweep_run: str, entry, root, *,
                   by_hand: bool, pinned: bool = False) -> tuple[object, str | None]:
    """``(entry, judgment run)``: a sweep run's entry for the concept, or, for
    a deferred sweep, the entry of the judgment run that completed it.

    A sweep still awaiting judgment, one whose completion does not verify, and
    one whose completions disagree are refused; by hand (an explicit cell)
    none of these stops a person, and the entry says what was there instead."""
    if not awaiting_judgment(entry):
        return entry, None
    try:
        found = completed_judgment(name, concept, sweep_run, root)
    except _ConflictingCompletion as refused:
        if not by_hand:
            raise _ConflictingCompletion(refused.conflict, name, concept, root,
                                         pinned=pinned) from None
        return f"conflicting judgments: {refused.conflict}", None
    except _UnusableCompletion as unusable:
        if not by_hand:
            raise
        return (f"{entry} (a judgment run completed it and cannot be used: "
                f"{unusable.reason})"), None
    if found is None:
        if not by_hand:
            raise _awaiting_refusal(name, concept, sweep_run, pinned=pinned)
        return entry, None
    judgment_run, judged = found
    return judged, judgment_run


def newer_sweep_note(name: str, concept: str, used_run, root) -> str | None:
    """What promotion says when the run it uses is not the concept's most
    recent sweep: both runs, and why the newer one is not used. None when it
    is the most recent. A note only: nothing here refuses or raises, and a
    newer folder that cannot be read is passed over, as if it were not there.
    Swift twin: ``AgentPromotion.newerSweepNote``."""
    if not isinstance(used_run, str):
        return None
    runs_root = paths.runs_directory(root)
    try:
        newer_first = sorted(os.listdir(runs_root), reverse=True)
    except OSError:
        return None
    for dirname in newer_first:
        if dirname <= used_run:
            return None
        if not _sweep_run_name_matches(dirname, name):
            continue
        # Broad on purpose: whatever is wrong with a folder this promotion
        # does not use, it is not a reason to fail the promotion. The run
        # that IS used is read elsewhere, and refuses there.
        try:
            why = _why_not_used(name, concept, dirname, runs_root, root)
            if why is None:
                continue
            note = (f"this promotion of '{concept}' uses sweep run '{used_run}', which "
                    f"is not the most recent sweep of '{concept}'. The newer sweep run "
                    f"'{dirname}' was not used: {why}")
            note.encode("utf-8")  # it is printed: text that cannot be is damage
        except Exception:  # noqa: BLE001
            continue
        return note
    return None


def _why_not_used(name: str, concept: str, newer: str, runs_root: str,
                  root) -> str | None:
    """Why promotion does not use the sweep run ``newer``, or None when the
    folder is not a readable sweep of this concept."""
    def read(file):
        try:
            with open(os.path.join(runs_root, newer, file), encoding="utf-8") as handle:
                found = json.load(handle)
        except (OSError, ValueError):
            return {}
        return found if isinstance(found, dict) else {}

    def is_block(entry):
        from . import steering_layers
        winning = entry.get("winningCell") if isinstance(entry, dict) else None
        return (isinstance(winning, dict)
                and steering_layers.whole_layer(winning.get("layer")) is not None
                and isinstance(winning.get("alpha"), (int, float))
                and not isinstance(winning.get("alpha"), bool))

    if not os.path.isfile(os.path.join(runs_root, newer, "sweep.csv")):
        return None
    # A snapshot that names no study leaves the folder's own name to say.
    stated = read("experiment.json").get("name")
    if isinstance(stated, str) and stated != name:
        return None
    entry = read("recommendations.json").get(concept)
    if not isinstance(entry, str) and not is_block(entry):
        return None
    if awaiting_judgment(entry):
        try:
            found = completed_judgment(name, concept, newer, root)
        except _ConflictingCompletion:
            return "its accepted judgments disagree"
        except PromoteError:
            return "the judgment that completed it could not be verified"
        if found is None:
            return "it is awaiting judgment"
        entry = found[1]
        if not isinstance(entry, str) and not is_block(entry):
            return "the judgment that completed it could not be verified"
    if isinstance(entry, str):
        return f"it found no eligible winner ({entry})"
    if entry.get("sweepRun") != newer:
        return "its recommendation does not name its own run"
    _, snapshot, substrate = sweep_run_answer_inputs({"sweepRun": newer}, concept, root)
    if answer_rules_decision(entry, snapshot, substrate)["scoredBefore"]:
        return ("its winner is held back, because its grid was scored, in whole "
                "or in part, before the answer rules")
    import shlex

    from . import held_sweep_conditions
    still = f"the study's condition '{concept}-recommended' still names the earlier run"
    run_dir = os.path.join(runs_root, newer)
    # The command is printed only where it works: naming the run asks the
    # epoch guard, which refuses a sweep of a study that has since changed.
    if run_epoch.stamped_experiment_hash(run_dir) is None:
        return still + (", and the newer run does not record which version of the "
                        "study it swept")
    if not held_sweep_conditions.promotable(name, run_dir, root):
        return still + ", and the study has changed since the newer sweep"
    return (still + ". To promote the newer one, name it: " + " ".join(
                shlex.quote(word) for word in (
                    "steerlab-server", "experiment", "promote", name, concept,
                    "--sweep-run", newer)))


def _whole_cell(cell, what: str):
    """``cell`` with its layer as the whole number it states, or a refusal."""
    if cell is None:
        return None
    from . import steering_layers
    layer = steering_layers.whole_layer(cell[0])
    if layer is None:
        raise PromoteError(
            f"promote: {what} names layer {steering_layers.written(cell[0])}, "
            "which is not a whole number")
    return (layer, cell[1])


def promote(name: str, concept: str, agent_name: str | None = None,
            cell: tuple[int, float] | None = None,
            override_reason: str | None = None,
            root: str | None = None, log=print,
            sweep_run: str | None = None,
            pins: PromotionPins | None = None,
            qualification: str | None = None) -> dict:
    """Mint a variant artifact from the concept's sweep-selected cell.

    Default path: the manifest's ``<concept>-recommended`` condition WITH a
    ``selection`` provenance block (written by a spec'd sweep); when the
    manifest carries none (a sweep on a frozen manifest cannot stamp it),
    the newest sweep run's recommendations.json entry is the evidence
    instead. ``sweep_run`` PINS the evidence source to that exact sweep
    run's recommendations.json (pipeline stage 4, engineer review
    2026-07-18: a frozen manifest keeps stale ``-recommended`` conditions
    forever, and "newest run" is ambient — the chain must promote ITS OWN
    sweep's winner, so it names the run). ``cell=(layer, alpha)`` is the
    explicit manual override — it promotes that cell instead and stamps
    ``promotedBy: "manualOverride"``. Works on any manifest status:
    promoting from a frozen experiment is the expected confirmation-stage
    gesture.

    ``qualification`` optionally names a durable
    ``sae-feature-qualification.json`` (proposal r2 §6/§8 P0-4). It is
    CITED, never a seat: the birth certificate gains a
    ``qualification`` block ``{path, contentHash, decision}`` and nothing
    else changes. A rejected record, or one describing a different feature
    than the artifact being promoted, refuses.

    A deferred sweep is promoted from the judgment run that completed it
    (:func:`completed_judgment`); the certificate names both runs.

    Returns ``{"variant": <dict>, "path": ..., "hash": ..., "runDirectory": ...}``,
    and ``"notes"`` (a list of sentences) when there is something to say of
    the run used (:func:`newer_sweep_note`).
    """
    manifest = Manifest.load(name, root)
    ref = next((c for c in manifest.concepts if c.name == concept), None)
    if ref is None:
        raise PromoteError(
            f"concept '{concept}' is not attached to experiment '{name}'")
    # A layer is a whole number (`steering_layers.whole_layer`). `int()` below
    # read a hand-given layer 1.75 as 1 and minted an agent there; a pinned
    # 3.75 was read as 3 and agreed with a sweep that selected layer 3.
    cell = _whole_cell(cell, "the cell given by hand")
    if pins is not None and pins.winning_cell is not None:
        pins = replace(pins, winning_cell=_whole_cell(
            pins.winning_cell, "the pinned contract's cell"))
    # The request as typed, so a refusal's repair can repeat every flag.
    request = {"agent_name": agent_name, "cell": cell, "override_reason": override_reason,
               "sweep_run": sweep_run if pins is None else pins.sweep_run, "pins": pins,
               "qualification": qualification}

    if pins is not None:
        if sweep_run is not None and sweep_run != pins.sweep_run:
            raise PromoteError(
                f"promote: sweep_run '{sweep_run}' contradicts the pinned "
                f"contract's '{pins.sweep_run}' — pass one or the other")
        return _promote_pinned(manifest, ref, name, concept, pins, agent_name,
                               cell, override_reason, root, log,
                               qualification=qualification, request=request)

    if sweep_run is not None:
        # The named run is the ONLY evidence consulted — never the
        # manifest's (possibly stale) recommended condition, never the
        # newest run in the workspace.
        _require_plain_run_name(sweep_run, "the sweep_run argument")
        return _promote_from_sweep_run(
            manifest, ref, name, concept, sweep_run, agent_name, cell,
            override_reason, root, log, qualification=qualification,
            request=request)

    recommended = next(
        (c for c in manifest.raw.get("conditions", [])
         if c.get("name") == f"{concept}-recommended"
         and isinstance(c.get("selection"), dict)), None)
    selection = recommended.get("selection") if recommended else None

    # Set only when the sweep's recommendations.json entry for this concept
    # was a FAILURE message: the run that concluded it, and what it concluded
    # — so an override after a failed selection records what the human
    # deviated from.
    failure_sweep_run: str | None = None
    selection_outcome: str | None = None
    #: The judgment run whose outcome that was, for a deferred sweep.
    failure_judgment_run: str | None = None

    if cell is None:
        if recommended is not None:
            slot = recommended["slots"][0]
            layer = _evidence_layer(
                slot["layer"], f"condition '{concept}-recommended' (its slot "
                               f"for '{concept}')")
            alpha = float(slot["alpha"])
            band_width = int(recommended.get("bandWidth", 1))
            alpha_in_norm_units = bool(recommended.get("alphaInNormUnits", True))
            # The manifest condition is a PROJECTION of a sweep run, not
            # evidence in itself: require the run it names to have actually
            # completed and to still recommend this exact cell — and take
            # the RUN's entry as the certificate source, so the birth
            # certificate can only carry the evidence's own criterion,
            # metrics, and control outcome (rounds 3–4).
            selection = _condition_run_evidence(concept, selection, layer,
                                                alpha, root, log, name)
            promoted_by = "criterion"
        else:
            # No stamped manifest condition. A sweep on a FROZEN manifest
            # cannot stamp ``<concept>-recommended`` (the manifest is
            # read-only) — it only reports into its run directory's
            # recommendations.json. The declared criterion still selected
            # that cell, so promoting it from the run evidence IS criterion
            # promotion, with the full provenance copied from the run entry.
            evidence = _newest_sweep_evidence(name, concept, root)
            if evidence is None:
                raise PromoteError(
                    f"no sweep-selected recommendation for '{concept}' in "
                    f"'{name}' — run 'experiment sweep' first",
                    gate=lifecycle_gates.PROMOTION_EVIDENCE,
                    repair=(f"steerlab-server experiment sweep {name} && "
                            f"steerlab-server experiment promote {name} "
                            f"{concept}"))
            newest_run, entry = evidence
            entry, judgment_run = _settled_entry(name, concept, newest_run, entry,
                                                 root, by_hand=False)
            if not isinstance(entry, dict):
                _refuse_changed_inputs(name, concept, newest_run, root)
                raise PromoteError(
                    f"the sweep selected no cell for '{concept}': {entry} — a "
                    "manual override (--cell … --reason …) is the only way to "
                    "promote from this sweep",
                    gate=lifecycle_gates.PROMOTION_EVIDENCE,
                    repair=(f"steerlab-server experiment promote {name} "
                            f"{concept} --cell <layer>:<alpha> --reason "
                            '"<why this cell, given the sweep declined>"'))
            winning = entry.get("winningCell")
            if not (isinstance(winning, dict)
                    and "layer" in winning and "alpha" in winning):
                raise PromoteError(
                    f"sweep evidence for '{concept}' carries no winningCell — "
                    "the run's recommendations.json entry is malformed",
                    gate=lifecycle_gates.PROMOTION_EVIDENCE,
                    repair=(f"steerlab-server experiment sweep {name}  (the "
                            "recommendation is unreadable; re-run the sweep "
                            "rather than promoting from it)"))
            selection = entry
            layer = _evidence_layer(winning["layer"],
                                    _run_evidence(newest_run, concept,
                                                  judgment_run))
            alpha = float(winning["alpha"])
            # The sweep writes norm-unit cells; a run-evidence promotion gets
            # the same defaults the sweep stamps on the manifest.
            band_width, alpha_in_norm_units = 1, True
            promoted_by = "criterion"
    else:
        layer, alpha = int(cell[0]), float(cell[1])
        band_width, alpha_in_norm_units = 1, True
        promoted_by = "manualOverride"
        log(f"⚠︎ promote --cell L{layer} α{alpha:g}: bypassing the declared "
            f"selection for '{concept}' — stamped promotedBy=manualOverride")
        if selection is None:
            # A manual override documents a DEVIATION from a sweep; with no
            # sweep at all it would be hand-creation wearing a promotion
            # badge, so it must refuse. A failed selection (failure string in
            # recommendations.json) is legitimate evidence — overriding after
            # it is loud, not forbidden.
            evidence = _newest_sweep_evidence(name, concept, root)
            if evidence is None:
                raise PromoteError(
                    f"no sweep has run for '{concept}' in '{name}' — run "
                    "'experiment sweep' first (manual override documents a "
                    "deviation from a sweep, it cannot replace one)",
                    gate=lifecycle_gates.PROMOTION_EVIDENCE,
                    repair=(f"steerlab-server experiment sweep {name} && "
                            f"steerlab-server experiment promote {name} "
                            f"{concept}"))
            run_name, entry = evidence
            entry, judgment_run = _settled_entry(name, concept, run_name, entry,
                                                 root, by_hand=True)
            if isinstance(entry, dict):
                selection = entry
            else:
                failure_sweep_run = run_name
                selection_outcome = str(entry)
                failure_judgment_run = judgment_run
        else:
            # The draft's condition projects a deferred sweep's judgment: the
            # certificate copies that judgment run's block, as the criterion's
            # path does. With no judgment run here, the condition's own block
            # stands, as an inline sweep's does.
            own, _, _ = sweep_run_answer_inputs(selection, concept, root)
            entry, judgment_run = _settled_entry(
                name, concept, str(selection.get("sweepRun")), own, root, by_hand=True)
            if awaiting_judgment(own) and entry != own:
                if isinstance(entry, dict):
                    selection = entry
                else:
                    failure_sweep_run = selection.get("sweepRun")
                    selection_outcome = str(entry)
                    failure_judgment_run = judgment_run
                    selection = None

    note = (newer_sweep_note(name, concept,
                             (selection or {}).get("sweepRun") or failure_sweep_run, root)
            if recommended is not None else None)
    if note is not None:
        log(f"⚠︎ {note}")
    minted = _mint(manifest, ref, name, concept, layer=layer, alpha=alpha,
                 band_width=band_width,
                 alpha_in_norm_units=alpha_in_norm_units,
                 promoted_by=promoted_by, selection=selection,
                 manual_override=(cell is not None),
                 override_reason=override_reason,
                 failure_sweep_run=failure_sweep_run,
                 failure_judgment_run=failure_judgment_run,
                 selection_outcome=selection_outcome, agent_name=agent_name,
                 root=root, log=log, qualification=qualification, request=request)
    return minted if note is None else {
        **minted, "notes": [note, *minted.get("notes", [])]}


def _promote_pinned(manifest, ref, name: str, concept: str,
                    pins: PromotionPins, agent_name, cell, override_reason,
                    root, log, qualification: str | None = None,
                    request: dict | None = None) -> dict:
    """Promotion under the PINNED contract: every input verified against the
    caller's declaration, nothing discovered by recency, retries idempotent.

    Order matters — the epoch guard runs FIRST, because a sweep run from a
    different manifest epoch makes every later check meaningless (it selected
    its cell under different settings)."""
    live_hash = manifest.content_hash()
    if pins.experiment_hash is not None and pins.experiment_hash != live_hash:
        raise PromoteError(
            f"promote: the pinned contract names experiment hash "
            f"{pins.experiment_hash}, but '{name}' currently hashes "
            f"{live_hash} — the manifest changed since the promotion was "
            "planned; re-plan against the current manifest",
            gate=lifecycle_gates.PROMOTION_EPOCH,
            repair=(f"steerlab-server experiment promote {name} {concept} "
                    f"--sweep-run <run> --expect-epoch {live_hash}"))

    _require_plain_run_name(pins.sweep_run, "the pinned contract")
    run_dir = os.path.join(paths.runs_directory(root), pins.sweep_run)
    # Strict on purpose — no measurement-drift tolerance here: promote binds
    # a JUDGED sweep's evidence, and a judge swap changes what that evidence
    # means.
    refusal, _, _ = run_epoch.epoch_refusal(
        "promote", name, live_hash, run_dir, allow_unverified=False,
        live_manifest=manifest)
    if refusal:
        raise PromoteError(
            refusal + " — an agent minted from a sweep of a different epoch "
            "would carry a birth certificate naming settings selected under "
            "a different study",
            gate=lifecycle_gates.PROMOTION_EPOCH,
            repair=(f"steerlab-server experiment sweep {name} && "
                    f"steerlab-server experiment promote {name} {concept}"))

    result = _promote_from_sweep_run(
        manifest, ref, name, concept, pins.sweep_run, agent_name, cell,
        override_reason, root, log, pins=pins, qualification=qualification,
        request=request)
    return result


def _check_pinned_cell(pins: PromotionPins, layer: int, alpha: float,
                       concept: str, manual_override: bool) -> None:
    """A pinned winning cell must AGREE with the sweep's recommendation.

    Disagreement means the caller's view is stale — refuse. It is NOT
    silently reinterpreted as a manual override: an override is a deliberate
    gesture that carries its own stamp and reason, and inferring one from a
    mismatch would let a stale plan mint an agent that looks deliberate."""
    if pins.winning_cell is None or manual_override:
        return
    want_layer, want_alpha = int(pins.winning_cell[0]), float(pins.winning_cell[1])
    if want_layer != int(layer) or abs(want_alpha - float(alpha)) > 1e-12:
        raise PromoteError(
            f"promote: the pinned contract names cell L{want_layer} "
            f"α{want_alpha:g} for '{concept}', but sweep run "
            f"'{pins.sweep_run}' selected L{layer} α{alpha:g} — the plan is "
            "stale. Re-read the sweep's recommendation, or pass an explicit "
            "--cell override with a reason to deviate deliberately")


def _require_plain_run_name(sweep_run, source: str) -> str:
    """EVERY path that joins a caller- or manifest-provided sweep-run name
    onto runs/ funnels through here (review 2026-08-03 round 5, P1: the
    condition path validated, but the explicit sweep_run argument and the
    pinned contract joined raw values). A run name is a plain directory
    basename — never a path."""
    if not isinstance(sweep_run, str) or not sweep_run:
        raise PromoteError(f"promote: {source} carries no sweep run name")
    if os.path.basename(sweep_run) != sweep_run or sweep_run in (".", ".."):
        raise PromoteError(
            f"promote: {source} names sweep run '{sweep_run}', which is "
            "not a plain run name — refusing to read outside runs/")
    return sweep_run


def _require_entry_names_its_run(entry, sweep_run: str, concept: str) -> None:
    """Self-identity (round 5, P2): the recommendation read from directory
    ``sweep_run`` must STAMP that same run — an entry claiming another run
    means the directory was copied or its recommendations.json edited, and
    a certificate naming run B from bytes read under run A is exactly the
    provenance corruption the gate exists to stop."""
    stamped = entry.get("sweepRun") if isinstance(entry, dict) else None
    if stamped != sweep_run:
        raise PromoteError(
            f"promote: sweep run '{sweep_run}' carries a recommendation "
            f"for '{concept}' stamped for run '{stamped}' — the directory's "
            "evidence does not name itself (copied or edited run?); not "
            "promotable evidence")


def _condition_run_evidence(concept: str, selection, layer: int,
                            alpha: float, root, log, name: str) -> dict:
    """The manifest's ``<concept>-recommended`` condition is a PROJECTION of
    a sweep run, not evidence in itself (review 2026-08-03 rounds 3–4, P2/P1):
    require the run its selection names to carry the final completion marker
    and a recommendation matching the condition's cell, then return the
    RUN's entry — the birth certificate copies from the evidence, so a
    condition whose stamped criterion/metrics/control drifted (or were
    edited) cannot certify inaccurate claims. FAIL-CLOSED: a condition with
    no stamped sweepRun refuses (both engines' schemas stamp it; a truly
    legacy or hand-written condition is not criterion evidence — use the
    explicit cell override, which stamps manualOverride). The run name must
    be a plain basename — never a path. Swift twin:
    ``requireConditionRunComplete``; refusal strings are the cross-engine
    contract."""
    sweep_run = (selection.get("sweepRun")
                 if isinstance(selection, dict) else None)
    if not isinstance(sweep_run, str) or not sweep_run:
        raise PromoteError(
            f"promote: condition '{concept}-recommended' carries no sweepRun "
            "stamp — hand-written or legacy provenance is not criterion "
            "evidence; re-run the sweep (which stamps it), or promote with "
            "an explicit cell override (stamped manualOverride)")
    _require_plain_run_name(sweep_run, f"condition '{concept}-recommended'")
    run_dir = os.path.join(paths.runs_directory(root), sweep_run)
    if not os.path.isdir(run_dir):
        raise PromoteError(
            f"promote: condition '{concept}-recommended' names sweep run "
            f"'{sweep_run}' which is not in runs/ — fetch the sweep's "
            "results (a bundle-submitted sweep returns them in its results "
            "tarball) or re-run the sweep before promoting")
    try:
        with open(os.path.join(run_dir, "recommendations.json"),
                  encoding="utf-8") as handle:
            recommendations = json.load(handle)
    except (OSError, ValueError):
        raise PromoteError(
            f"promote: sweep run '{sweep_run}' has no readable "
            "recommendations.json — that sweep never completed, so "
            f"condition '{concept}-recommended' is a projection without "
            "evidence; re-run the sweep") from None
    entry = (recommendations.get(concept)
             if isinstance(recommendations, dict) else None)
    judgment_run = None
    if awaiting_judgment(entry):
        claimed = selection.get("judgmentRun")
        if completed_judgment(name, concept, sweep_run, root) is None \
                and isinstance(claimed, str) and claimed:
            # The draft was completed, elsewhere: its own projection changed
            # it since the sweep, so completing here again would be refused.
            raise PromoteError(
                f"promote: condition '{concept}-recommended' comes from judgment "
                f"run '{claimed}', which completed sweep run '{sweep_run}' and is "
                "not in this workspace's runs/ folder, so its recommendation "
                "cannot be checked",
                gate=lifecycle_gates.PROMOTION_EVIDENCE,
                repair=(f"copy the folder runs/{claimed} from the workspace where "
                        "the sweep was judged into this workspace's runs/ folder, "
                        "and promote again; or " + _sweep_again_repair(name, concept)))
        entry, judgment_run = _settled_entry(name, concept, sweep_run, entry, root,
                                             by_hand=False)
    winning = entry.get("winningCell") if isinstance(entry, dict) else None
    if not isinstance(winning, dict):
        raise PromoteError(
            f"promote: sweep run '{sweep_run}' carries no successful "
            f"recommendation for '{concept}' — condition "
            f"'{concept}-recommended' does not match its own evidence; "
            "re-run the sweep")
    if winning.get("layer") is not None:
        # Before the comparison: `int()` made a recorded 3.75 agree with a
        # condition at layer 3.
        _evidence_layer(winning["layer"],
                        _run_evidence(sweep_run, concept, judgment_run))
    try:
        run_layer = int(winning.get("layer"))
        run_alpha = float(winning.get("alpha"))
    except (TypeError, ValueError):
        run_layer, run_alpha = None, None
    if run_layer != int(layer) or run_alpha is None \
            or abs(run_alpha - float(alpha)) > 1e-12:
        raise PromoteError(
            f"promote: sweep run '{sweep_run}' recommends "
            f"L{winning.get('layer')} α{winning.get('alpha')} for "
            f"'{concept}' but condition '{concept}-recommended' pins "
            f"L{layer} α{alpha:g} — the manifest condition is stale; re-run "
            "the sweep or promote with an explicit cell override")
    _require_entry_names_its_run(entry, sweep_run, concept)
    if selection != entry:
        # Same cell, drifted provenance (criterion / metrics / control /
        # dev-split hash): not a refusal — the identity check passed — but
        # the certificate must copy the RUN's block, and the drift is worth
        # a loud line in the promote log.
        log(f"⚠︎ condition '{concept}-recommended' stamped provenance "
            f"differs from sweep run '{sweep_run}' — the run's "
            "recommendation is the certificate source")
    return entry


def _promote_from_sweep_run(manifest, ref, name: str, concept: str,
                            sweep_run: str, agent_name, cell,
                            override_reason, root, log,
                            pins: PromotionPins | None = None,
                            qualification: str | None = None,
                            request: dict | None = None) -> dict:
    """Criterion promotion whose evidence is PINNED to one named sweep
    run's recommendations.json — the chain-runner path. A failure entry
    refuses (unless a loud manual ``cell`` override documents the
    deviation); a missing entry refuses; the stale manifest condition and
    every other sweep run in the workspace are never consulted."""
    _require_plain_run_name(
        sweep_run,
        "the pinned contract" if pins is not None
        else "the sweep_run argument")
    recommendations_path = os.path.join(
        paths.runs_directory(root), sweep_run, "recommendations.json")
    try:
        with open(recommendations_path, encoding="utf-8") as handle:
            recommendations = json.load(handle)
    except (OSError, ValueError) as exc:
        raise PromoteError(
            f"sweep run '{sweep_run}' has no readable recommendations.json "
            f"({type(exc).__name__}) — cannot promote from it") from exc
    if concept not in recommendations:
        raise PromoteError(
            f"sweep run '{sweep_run}' carries no recommendation entry for "
            f"'{concept}'")
    entry, judgment_run = _settled_entry(
        name, concept, sweep_run, recommendations[concept], root,
        by_hand=cell is not None, pinned=True)
    failure_sweep_run = failure_judgment_run = selection_outcome = None
    if isinstance(entry, dict):
        winning = entry.get("winningCell")
        if not (isinstance(winning, dict)
                and "layer" in winning and "alpha" in winning):
            raise PromoteError(
                f"sweep run '{sweep_run}' recommendation for '{concept}' "
                "carries no winningCell — malformed entry")
        _require_entry_names_its_run(entry, sweep_run, concept)
        selection = entry
        if cell is None:
            layer = _evidence_layer(winning["layer"],
                                    _run_evidence(sweep_run, concept,
                                                  judgment_run))
            alpha = float(winning["alpha"])
            promoted_by = "criterion"
        else:
            layer, alpha = int(cell[0]), float(cell[1])
            promoted_by = "manualOverride"
            log(f"⚠︎ promote --cell L{layer} α{alpha:g}: bypassing the "
                f"declared selection for '{concept}' — stamped "
                "promotedBy=manualOverride")
    else:
        if cell is None:
            _refuse_changed_inputs(name, concept, sweep_run, root)
            raise PromoteError(
                f"the sweep '{sweep_run}' selected no cell for '{concept}': "
                f"{entry} — a manual override (--cell … --reason …) is the "
                "only way to promote from this sweep")
        selection = None
        layer, alpha = int(cell[0]), float(cell[1])
        promoted_by = "manualOverride"
        failure_sweep_run, selection_outcome = sweep_run, str(entry)
        failure_judgment_run = judgment_run
        log(f"⚠︎ promote --cell L{layer} α{alpha:g}: overriding a FAILED "
            f"selection for '{concept}' — stamped promotedBy=manualOverride")
    if pins is not None:
        _check_pinned_cell(pins, layer, alpha, concept, cell is not None)
    return _mint(manifest, ref, name, concept, layer=layer, alpha=alpha,
                 band_width=1, alpha_in_norm_units=True,
                 promoted_by=promoted_by, selection=selection,
                 manual_override=(cell is not None),
                 override_reason=override_reason,
                 failure_sweep_run=failure_sweep_run,
                 failure_judgment_run=failure_judgment_run,
                 selection_outcome=selection_outcome, agent_name=agent_name,
                 root=root, log=log, pins=pins, qualification=qualification,
                 request=request)


def _refuse_changed_inputs(name: str, concept: str, sweep_run: str, root) -> None:
    """Refuse a criterion promotion from a sweep whose development prompts,
    battery, or model changed at a resume (``sweep_inputs``), with the ways
    on. Swift twin: ``SweepInputsChanged.refusal``."""
    from . import sweep_inputs
    found = sweep_inputs.run_mark(
        os.path.join(paths.runs_directory(root), sweep_run), concept)
    if found is not None:
        raise PromoteError(
            sweep_inputs.promotion_refusal(concept, sweep_run, found[1]),
            gate=lifecycle_gates.PROMOTION_EVIDENCE,
            repair=sweep_inputs.promotion_repair(name, concept, sweep_run, found[0]))


def _mint(manifest, ref, name: str, concept: str, *, layer: int,
          alpha: float, band_width: int, alpha_in_norm_units: bool,
          promoted_by: str, selection, manual_override: bool,
          override_reason, failure_sweep_run, selection_outcome, agent_name,
          root, log, pins: PromotionPins | None = None,
          qualification: str | None = None, request: dict | None = None,
          failure_judgment_run: str | None = None) -> dict:
    """The shared minting tail: match the vector artifact by full recipe
    identity, stamp the birth certificate, save the variant. The agent
    thinks at the level the sweep's cells ran at, read from the sweep run's
    own manifest snapshot, never the study's level now."""
    # The sweep measured one recipe's vector. Asked here, where every route to
    # an agent ends, so the routes cannot disagree.
    rests_on = (selection or {}).get("sweepRun") or failure_sweep_run
    since = recipe_since_sweep.compare(manifest, concept, rests_on, root, pins=pins)
    since, unchecked_vector = _checked_against_the_scored(
        since, manifest, ref, root, pins, rests_on)
    recipe_changed = since.outcome == recipe_since_sweep.DIFFERENT
    # And one set of files: the study may hold others now.
    from . import selection_inputs
    files = selection_inputs.compare(manifest.raw, concept, selection, root)
    files_changed = files.outcome == selection_inputs.DIFFERENT
    notes: list[str] = []
    if recipe_changed and not manual_override:
        named = pins.vector_artifact_id if pins is not None else None
        unnamed, _ = _checked_against_the_scored(
            recipe_since_sweep.compare(manifest, concept, rests_on, root),
            manifest, ref, root, None, rests_on)
        raise PromoteError(
            recipe_since_sweep.promotion_refusal(concept, rests_on, since),
            gate=lifecycle_gates.PROMOTION_EVIDENCE,
            repair=recipe_since_sweep.named_copy_repair(
                name, concept, layer, alpha, rests_on, named, unnamed,
                recipe_since_sweep.settling_commit(manifest, concept, rests_on, unnamed, root),
                recipe_since_sweep.consistent_sweep(manifest, concept, rests_on, unnamed, root))
            if named is not None else recipe_since_sweep.promotion_repair(
                name, concept, layer, alpha,
                recipe_since_sweep.needs_extraction(manifest, concept, rests_on, root),
                recipe_since_sweep.settling_commit(manifest, concept, rests_on, since, root),
                recipe_since_sweep.consistent_sweep(manifest, concept, rests_on, since, root))
            + (selection_inputs.also_changed(name, files)
               if (named is not None and unnamed.outcome != recipe_since_sweep.DIFFERENT)
               or recipe_since_sweep.settling_commit(
                   manifest, concept, rests_on, unnamed, root) is not None else ""))
    if since.outcome == recipe_since_sweep.CANNOT_TELL:
        notes.append(recipe_since_sweep.cannot_tell_note(concept, since))
        log(f"⚠︎ {notes[-1]}")
    # More than one accepted judgment of the sweep: which one counts, or, for a
    # promotion by hand, that they disagree.
    from . import judgment_evidence
    judgments = judgment_evidence.duplicates_note(name, rests_on, root)
    if judgments is not None:
        notes.append(judgments)
        log(f"⚠︎ {judgments}")
    # A sweep whose baseline was generated again at a resume says so on its
    # recommendation: a mark, never a gate, and the agent carries it.
    from . import sweep_baseline, sweep_inputs
    regenerated = {key: selection[key] for key in (
        sweep_baseline.REGENERATED_KEY, sweep_baseline.REGENERATED_NOTE_KEY,
        sweep_inputs.NOT_RECORDED_KEY)
        if key in (selection or {})}
    # A sweep whose files changed at a resume chose no winner, so only a
    # person's own cell reaches here from it: the agent carries that too.
    inputs_changed = sweep_inputs.run_mark(
        os.path.join(paths.runs_directory(root), rests_on), concept) \
        if isinstance(rests_on, str) and rests_on else None
    if inputs_changed is not None:
        regenerated[sweep_inputs.CHANGED_KEY] = inputs_changed[0]
        regenerated[sweep_inputs.CHANGED_NOTE_KEY] = inputs_changed[1]
    for key in (sweep_baseline.REGENERATED_NOTE_KEY, sweep_inputs.NOT_RECORDED_KEY,
                sweep_inputs.CHANGED_NOTE_KEY):
        if isinstance(regenerated.get(key), str):
            notes.append(regenerated[key])
            log(f"⚠︎ {notes[-1]}")
    # The answer rules a fresh reasoning sweep applies, for a recommendation
    # made before them: a criterion promotion of a cell that never answered,
    # or whose answers cannot be established, is held back. Held, not raised
    # here: a retry of a promotion that already minted its agent returns
    # that agent unchanged (below), whatever this gate would say now.
    held_back = None
    try:
        answers_stamp = _require_established_answers(
            selection, layer=layer, alpha=alpha, manual_override=manual_override,
            name=name, concept=concept, root=root, request=request,
            agent_name=agent_name)
    except PromoteError as refusal:
        held_back, answers_stamp = refusal, {}
    if files_changed and not manual_override and held_back is None:
        # Held too: the draft's own hash does not move when a file does, so a
        # retry finds the agent it already made.
        held_back = PromoteError(
            selection_inputs.promotion_refusal(concept, rests_on, files),
            gate=lifecycle_gates.PROMOTION_EVIDENCE,
            repair=selection_inputs.promotion_repair(
                name, concept, layer, alpha, files, (request or {}).get("sweep_run")))
    artifact, recipe_identity_hash = _matching_vector_artifact(
        manifest, ref, root, pins=pins, sweep_run=rests_on, since=since.outcome)
    if unchecked_vector is not None:
        notes.append(unchecked_vector)
        log(f"⚠︎ {unchecked_vector}")
    artifact_hash = _artifact_content_hash(artifact)
    if pins is not None and pins.vector_artifact_hash is not None:
        # An expected hash with NO computable actual hash must refuse.
        # Comparing only when both exist fails OPEN: an unreadable or missing
        # .safetensors let the promotion proceed and mint an agent whose
        # claimed vector bytes were never verified — the one thing the pin
        # exists to prevent.
        if artifact_hash is None:
            raise PromoteError(
                f"promote: the pinned contract expects vector artifact bytes "
                f"{pins.vector_artifact_hash[:12]}… for '{ref.name}', but the "
                f"artifact's tensors could not be read at "
                f"{artifact.runDirectory} — an unverifiable pin cannot pass")
        if pins.vector_artifact_hash != artifact_hash:
            raise PromoteError(
                f"promote: the pinned contract expects vector artifact bytes "
                f"{pins.vector_artifact_hash[:12]}… for '{ref.name}', but the "
                f"artifact on disk hashes {artifact_hash[:12]}… — it was "
                "re-extracted since the promotion was planned; re-plan against "
                "the current artifact")

    promotion: dict = {
        "experiment": name,
        "experimentHash": manifest.content_hash(),
        "promotedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "promotedBy": promoted_by,
        "winningCell": {"layer": layer, "alpha": alpha},
        # The canonical full-recipe identity the matched artifact satisfied —
        # the birth certificate proves WHICH recipe the injected vector
        # embodies, not just which artifact file was newest.
        "recipeIdentityHash": recipe_identity_hash,
        "substrate": SUBSTRATE,
        "appVersion": engine_version(),
    }
    # The reason documents a DEVIATION; a criterion-selected promotion has
    # nothing to explain, so it never carries one.
    if manual_override and override_reason:
        promotion["overrideReason"] = str(override_reason)
    if selection is not None:
        # Copy the sweep's stamped provenance verbatim. On a manual override
        # the recommendation's criterion/context still travel (they say what
        # the override DEVIATED from), but its metrics describe the selected
        # cell, so they only carry over when the cells coincide.
        # devMaxTokens travels WITH the metrics it contextualizes: the
        # certificate carries the winning cell's distinct2, and a coherence
        # number without the generation length it was measured at is exactly
        # the c18 trap the sweep-side stamp exists to prevent.
        # A deferred sweep's block also names the run that judged it
        # (``judgmentRun``); no inline sweep's does.
        for key in ("sweepRun", "judgmentRun", "criterion", "devPromptsHash",
                    "devMaxTokens"):
            if key in selection:
                promotion[key] = selection[key]
        # Nor do they describe a vector built by another recipe, or a cell
        # on files the sweep never read.
        same_cell = not recipe_changed and not files_changed and (
            not manual_override or selection.get("winningCell") ==
            {"layer": layer, "alpha": alpha})
        if same_cell:
            for key in ("metrics", "control"):
                if key in selection:
                    promotion[key] = selection[key]
    # A person who accepted a cell whose answers could not be established
    # (``--cell … --reason …``) has it said on the certificate, plainly.
    promotion.update(answers_stamp)
    promotion.update(regenerated)
    if failure_sweep_run is not None:
        promotion["sweepRun"] = failure_sweep_run
    if failure_judgment_run is not None:
        promotion["judgmentRun"] = failure_judgment_run
    if selection_outcome is not None:
        promotion["selectionOutcome"] = selection_outcome
    if recipe_changed:
        said = recipe_since_sweep.changed_sentence(concept, rests_on, since)
        promotion[recipe_since_sweep.CERTIFICATE_KEY] = said
        log(f"⚠︎ {said}; the agent carries none of them")
    if files_changed:
        said = selection_inputs.changed_sentence(concept, rests_on, files)
        promotion[selection_inputs.CERTIFICATE_KEY] = said
        log(f"⚠︎ {said}; the agent carries none of that sweep's scores")
    # WHICH bytes were injected, not merely which recipe they claim.
    if artifact_hash is not None:
        promotion["vectorArtifactHash"] = artifact_hash

    # MIRRORED-POLE inheritance: when the evidence proves the injected
    # direction is another concept's negation, the certificate says so.
    # Deliberately OUTSIDE the promotion key below, for the qualification
    # block's reason: the key is the cross-engine identity of the promotion
    # REQUEST, and this record is additional evidence about an
    # already-identified promotion, not a different promotion.
    pole_provenance = _pole_provenance(ref, artifact, root, log)
    if pole_provenance is not None:
        promotion["poleProvenance"] = pole_provenance
        source = pole_provenance.get("sourceConcept")
        label = f"'{source}'" if source else "its source concept"
        log(f"promote '{concept}': the injected direction is a MIRRORED "
            f"POLE — the negation of {label} — stamped poleProvenance")

    root_dir = paths.project_root() if root is None else root
    variant_name = agent_name or f"{name}-{concept}-agent"
    relative_artifact_id = os.path.relpath(artifact.id, root_dir)

    # CITED evidence, never a seat (proposal r2 §6). The certificate gains one
    # optional block; the promotion is otherwise byte-identical to what it
    # would have been. Deliberately OUTSIDE the promotion key below: the key is
    # the cross-engine identity of the promotion REQUEST (Swift builds the same
    # canonical form), so adding a field would change every existing key and
    # break idempotency across engines. A citation is additional evidence about
    # an already-identified promotion, not a different promotion.
    if qualification is not None:
        from . import sae_qualification
        try:
            # The artifact promote matched is usually the run's MATERIALIZED
            # COPY of the import (a pinned concept re-materializes every run);
            # the citation resolver follows its hash-pinned `pinnedFrom` back
            # to the import that carries the feature identity.
            promotion["qualification"] = sae_qualification.citation(
                qualification, artifact_reference=artifact.id, root=root)
        except sae_qualification.QualificationError as exc:
            raise PromoteError(f"promote: {exc}") from exc
        log(f"promote '{concept}': citing qualification "
            f"{promotion['qualification']['path']} "
            f"(decision {promotion['qualification']['decision']}, "
            f"{promotion['qualification']['contentHash'][:12]}…)")

    # The level the sweep's cells ran at (public issue #16), from the run's
    # own snapshot: a `set-sampling` after the sweep changes the study, not
    # what the sweep measured.
    swept_effort, swept_thinking = _sweep_run_level(
        promotion.get("sweepRun"), name, concept, root)
    # A sweep continued under settings other than its study's says so on the
    # agent's certificate, in the sweep's own words, with the level the
    # agent took.
    _stamp_promotion_drift(promotion, root, swept_effort)

    key = promotion_key(
        experiment=name, experiment_hash=promotion["experimentHash"],
        concept=concept, sweep_run=promotion.get("sweepRun"),
        layer=layer, alpha=alpha, vector_artifact_id=relative_artifact_id,
        vector_artifact_hash=artifact_hash,
        promoted_by=promoted_by, agent_name=variant_name)
    promotion["promotionKey"] = key

    # Idempotent retries: a re-submitted pipeline stage (auto-resubmit after
    # a checkpoint, a chain run again) must not mint a second agent from the
    # same evidence — the duplicate would then compete with the original in
    # every picker, with nothing to distinguish them.
    existing = _existing_promotion(key, root)
    if existing is not None:
        # The key leaves the thinking level out (it is the cross-engine
        # identity of the REQUEST), so an agent minted before promotion
        # carried the sweep's level can match it while thinking at another
        # level. Never hand that back silently (FR6-B round 2).
        from . import agent_identity, prompt_render
        want = prompt_render.resolve_reasoning_effort(swept_effort, swept_thinking)
        have = agent_identity._artifact_effort(existing["variant"])
        if have != want:
            raise PromoteError(
                f"promote '{concept}': the agent already minted for this promotion "
                f"({existing['path']}) thinks at reasoning effort {have}, but the "
                f"sweep's cells ran at {want}; returning it would hand back an agent "
                "at a level the sweep never measured",
                gate=lifecycle_gates.PROMOTION_EVIDENCE,
                repair=("promote again under a new name, which mints an agent at "
                        f"{want}: " + _promote_command(
                            name, concept, request, agent_name=f"{variant_name}-{want}")))
        log(f"promote '{concept}': an agent for this exact promotion already "
            f"exists ({existing['path']}) — returning it unchanged")
        # The citation is outside the key (see above), so a retry that cites
        # a DIFFERENT record legitimately returns the original agent. Say so:
        # silently discarding a researcher's new citation would leave them
        # believing the agent carries evidence it does not.
        existing_citation = (
            (existing["variant"].get("promotion") or {}).get("qualification"))
        if qualification is not None and \
                existing_citation != promotion.get("qualification"):
            log(f"⚠︎ promote '{concept}': the existing agent carries a "
                f"different qualification citation "
                f"({(existing_citation or {}).get('path') or 'none'}) — "
                "returning it unchanged; records are immutable, so mint a "
                "new agent (--agent-name) to seat the new citation")
        return {"variant": existing["variant"], **{
            k: v for k, v in existing.items() if k != "variant"},
            "idempotentReuse": True, **({"notes": notes} if notes else {})}
    if held_back is not None:
        raise held_back

    variant = model_variant.ModelVariant(
        name=variant_name,
        base_model_id=manifest.model_id,
        base_revision=manifest.model_revision,
        injections=[{"concept": concept,
                     "vectorArtifactID": relative_artifact_id,
                     "layer": layer, "alpha": alpha}],
        band_width=band_width,
        alpha_in_norm_units=alpha_in_norm_units,
        prompt_mode=manifest.prompt_mode,
        # The level the sweep's cells ran at travels with the agent (public
        # issue #16): a sweep that ran at `medium` promotes an agent that
        # thinks at `medium`, not one whose boolean later reads as xhigh. A
        # sweep that did not think, or spelled only the legacy boolean,
        # promotes exactly the bytes it always did. Swift twin:
        # `AgentPromotion.sweepRunLevel`.
        qwen_thinking_enabled=swept_thinking,
        reasoning_effort=swept_effort,
        temperature=manifest.temperature,
        # A newborn agent's identity is BARE (2026-08-24 ruling). This used to
        # copy `manifest.system_prompt`, which made the study's deployment
        # frame look like the agent's persona: the copy then travelled with
        # the agent into other studies, and — once effective prompts compose
        # rather than replace — would have been concatenated with the new
        # study's own frame, doubling it. The frame belongs to the study and
        # is applied at run time; a persona is something a researcher gives
        # the agent deliberately.
        system_prompt=None,
        created_at=promotion["promotedAt"],
        promotion=promotion)
    saved = model_variant.save_variant(variant, root)
    log(f"promoted '{concept}' → agent '{variant.name}' "
        f"(L{layer}, α{alpha:g}, {promoted_by}) → {saved['path']}")
    return {"variant": variant.to_dict(), **saved,
            **({"notes": notes} if notes else {})}


def _sweep_run_level(sweep_run, name: str, concept: str,
                     root: str | None) -> tuple[str | None, bool]:
    """The level a sweep run's cells ran at, as a promoted agent spells it:
    ``(reasoningEffort, qwenThinkingEnabled)``, read from the run's own
    ``experiment.json`` snapshot by ``prompt_render.read_reasoning_effort``. A
    declared non-off level is the agent's ``reasoningEffort``; a sweep that
    spelled only the legacy boolean gives the boolean alone, so such an agent
    keeps the bytes it always had. Refused when the run holds no readable
    snapshot, or a level outside the vocabulary: the agent would carry a level
    no cell was measured at. Swift twin: ``AgentPromotion.sweepRunLevel``."""
    from . import prompt_render
    if not isinstance(sweep_run, str) or not sweep_run:
        # A hand-written or legacy selection that names no sweep run.
        raise PromoteError(
            "the sweep evidence this promotion uses names no sweep run, so the "
            "thinking level the sweep's cells ran at cannot be read, and the agent "
            "would carry a level no cell was measured at",
            gate=lifecycle_gates.PROMOTION_EVIDENCE,
            repair=_sweep_again_repair(name, concept))
    _require_plain_run_name(sweep_run, "the promotion's sweep run")
    run_dir = os.path.join(paths.runs_directory(root), sweep_run)
    if not os.path.isdir(run_dir):
        raise PromoteError(
            f"sweep run '{sweep_run}' is not in this workspace's runs/ folder, so its "
            "experiment.json, which records the thinking level the sweep's cells ran "
            "at, cannot be read",
            gate=lifecycle_gates.PROMOTION_EVIDENCE,
            repair=("fetch the sweep's results into runs/ (a bundle-submitted sweep "
                    "returns them in its results tarball) and promote again; or "
                    + _sweep_again_repair(name, concept)))
    try:
        with open(os.path.join(run_dir, "experiment.json"), encoding="utf-8") as handle:
            snapshot = json.load(handle)
    except (OSError, ValueError):
        snapshot = None
    if not isinstance(snapshot, dict):
        raise PromoteError(
            f"sweep run '{sweep_run}' holds no readable experiment.json, so the "
            "thinking level its cells ran at is unknown, and the agent would "
            "carry a level no cell was measured at",
            gate=lifecycle_gates.PROMOTION_EVIDENCE,
            repair=_sweep_again_repair(name, concept))
    ran_at = prompt_render.read_reasoning_effort(snapshot)
    if ran_at not in prompt_render.REASONING_EFFORTS:
        raise PromoteError(
            f"sweep run '{sweep_run}' records reasoning effort {ran_at!r}, which is "
            "not a level SteerLab knows, so the agent's level cannot be read from it",
            gate=lifecycle_gates.PROMOTION_EVIDENCE,
            repair=_sweep_again_repair(name, concept))
    # A sweep continued from a checkpoint under the settings its completed
    # cells ran under (``sweep_workflow.GENERATION_DRIFT_KEY``) ran at THAT
    # level, not the one its snapshot declares: the agent takes it.
    continued = _sweep_run_continued_level(run_dir)
    if continued is not None:
        return continued
    declared = snapshot.get(prompt_render.REASONING_EFFORT_KEY)
    if declared == ran_at and ran_at != prompt_render.REASONING_OFF:
        return ran_at, True
    return None, ran_at != prompt_render.REASONING_OFF


def _retained_selection_answers(selection: dict, concept: str,
                                root) -> tuple | None:
    """For a recommendation of a reasoning sweep made before the sweep
    counted its answers (its block carries no ``devAnswers``): the winning
    cell's and the baseline's counts, each read from the run's retained
    development texts (``sweep_evidence.retained_answer_counts``), None for
    one that cannot be established. None when there is nothing to read: the
    block carries its counts or the marker of a later continuation, names no
    run, the run's study does not reason, or the run is the Mac's (whose
    sweep generations do not reason)."""
    from . import prompt_render, sweep_evidence, sweep_selection
    if "devAnswers" in selection or sweep_selection.ANSWERS_UNKNOWN_KEY in selection:
        return None
    sweep_run = selection.get("sweepRun")
    winning = selection.get("winningCell")
    if not isinstance(sweep_run, str) or not sweep_run or not isinstance(winning, dict):
        return None
    run_dir = os.path.join(paths.runs_directory(root), sweep_run)
    try:
        with open(os.path.join(run_dir, "experiment.json"), encoding="utf-8") as handle:
            snapshot = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(snapshot, dict) or prompt_render.read_reasoning_effort(
            snapshot) in (prompt_render.REASONING_OFF,):
        return None
    try:
        with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as handle:
            substrate = json.load(handle).get("substrate")
    except (OSError, ValueError, AttributeError):
        substrate = None
    if substrate == _MAC_SUBSTRATE:
        return None
    try:
        layer, alpha = int(winning["layer"]), float(winning["alpha"])
    except (KeyError, TypeError, ValueError):
        return None
    generations = sweep_evidence.load_dev_generations(run_dir)
    prompt_count = 1 + max((key[4] for key in generations), default=-1)
    facts = sweep_evidence.retained_reading_facts(run_dir)
    cell = sweep_evidence.retained_answer_counts(
        generations, kind="cell", concept=concept, layer=layer, alpha=alpha,
        prompt_count=prompt_count, facts=facts)
    baseline = sweep_evidence.retained_answer_counts(
        generations, kind="baseline", concept=None, layer=-1, alpha=0.0,
        prompt_count=prompt_count, facts=facts)
    return cell, baseline


def answer_rules_decision(block, snapshot, substrate) -> dict:
    """Whether a sweep's recommendation was scored, in whole or in part,
    before the answer rules, by what the run itself carries (no text is
    read): the block's :data:`sweep_selection.SCORED_BEFORE_RULES_KEY` or
    ``answersUnknown`` marker (a continuation of an older grid), or a block
    with no ``devAnswers`` from a run whose snapshot says the study reasons,
    on any engine but the Mac's (whose sweeps do not read answers). The same
    rule the Mac applies (``AgentPromotion.answerRulesDecision``).

    ``{"scoredBefore": bool, "completedBefore": bool, "unknown": (winning,
    baseline) | None}``."""
    from . import prompt_render, sweep_selection
    if not isinstance(block, dict):
        return {"scoredBefore": False, "completedBefore": False, "unknown": None}
    marker = block.get(sweep_selection.ANSWERS_UNKNOWN_KEY)
    unknown = ((marker.get("winningCell") is True, marker.get("baseline") is True)
               if isinstance(marker, dict) else None)
    completed = ("devAnswers" not in block and isinstance(snapshot, dict)
                 and prompt_render.read_reasoning_effort(snapshot)
                 != prompt_render.REASONING_OFF
                 and substrate != _MAC_SUBSTRATE)
    scored = (isinstance(block.get(sweep_selection.SCORED_BEFORE_RULES_KEY), dict)
              or isinstance(marker, dict) or completed)
    return {"scoredBefore": scored, "completedBefore": completed, "unknown": unknown}


def sweep_run_answer_inputs(selection, concept: str, root):
    """The sweep run's own recommendation for ``concept`` (never the
    manifest's projection of it, which a client may have saved without keys
    it does not know), its manifest snapshot, and the substrate its
    ``config.json`` names; ``(None, None, None)`` where unreadable."""
    sweep_run = selection.get("sweepRun") if isinstance(selection, dict) else None
    if not isinstance(sweep_run, str) or not sweep_run \
            or os.path.basename(sweep_run) != sweep_run or sweep_run in (".", ".."):
        return None, None, None
    run_dir = os.path.join(paths.runs_directory(root), sweep_run)

    def read(name):
        try:
            with open(os.path.join(run_dir, name), encoding="utf-8") as handle:
                found = json.load(handle)
        except (OSError, ValueError):
            return None
        return found if isinstance(found, dict) else None
    entries = read("recommendations.json") or {}
    config = read("config.json") or {}
    return entries.get(concept), read("experiment.json"), config.get("substrate")


def judged_selection(selection: dict, concept: str, root) -> dict:
    """The selection block a deferred (client-judged) sweep's recommendation
    rests on, for a sweep run whose own entry for ``concept`` is the
    "awaiting judgment" string: the judgment run's block when the selection
    promote holds names one (``judgmentRun``) that reads as a block for the
    same sweep, else that selection itself (both carry what the judgment
    computed: ``devAnswers`` on a grid judged under the answer rules). Its
    ``sweepRun`` is kept, so the source run's retained texts can still be
    read."""
    judgment_run = selection.get("judgmentRun")
    if isinstance(judgment_run, str) and judgment_run \
            and os.path.basename(judgment_run) == judgment_run \
            and judgment_run not in (".", ".."):
        try:
            with open(os.path.join(paths.runs_directory(root), judgment_run,
                                   "recommendations.json"), encoding="utf-8") as handle:
                found = json.load(handle)
        except (OSError, ValueError):
            found = None
        block = found.get(concept) if isinstance(found, dict) else None
        if isinstance(block, dict) and block.get("sweepRun") == selection.get("sweepRun"):
            return block
    return selection


def _require_established_answers(selection, *, layer: int, alpha: float,
                                 manual_override: bool, name: str, concept: str,
                                 root, request, agent_name) -> dict:
    """Hold back a criterion promotion from a reasoning sweep whose grid was
    scored, in whole or in part, before the answer rules
    (:func:`answer_rules_decision`): its judge scores and battery accuracies
    were earned on whole replies, so the criterion's comparison is not one a
    sweep that reads answers would make. Nothing is rescored.

    - A criterion promotion is refused, with the established manual override
      (``--cell <the winning cell> --reason …``) as the repair and sweeping
      again as the alternative. Where the retained texts of a sweep completed
      before the rules show its winning cell or its baseline never answered,
      the refusal says that specifically; where a continuation could not
      establish the answers (``answersUnknown``), it says that.
    - A promotion by hand is minted; its certificate says a person accepted a
      cell from such a grid, and, for the recommended cell itself, whose
      answers could not be established.

    Returns the certificate fields to stamp (empty when there is nothing to
    say). Called before the idempotency check, whose retry is never refused
    (``_mint`` holds the refusal)."""
    from . import sweep_selection
    if not isinstance(selection, dict):
        return {}
    block, snapshot, substrate = sweep_run_answer_inputs(selection, concept, root)
    if not isinstance(block, dict):
        # A deferred sweep's run says "awaiting judgment": its selection was
        # computed in a judgment run, and the same rule reads that block,
        # with the snapshot and engine still the sweep run's own.
        block = judged_selection(selection, concept, root)
    decision = answer_rules_decision(block, snapshot, substrate)
    if not decision["scoredBefore"]:
        return {}
    unknown = decision["unknown"]
    if unknown is not None and not any(unknown):
        unknown = None
    same_cell = block.get("winningCell") == {"layer": layer, "alpha": alpha}
    if manual_override:
        stamp = {sweep_selection.SCORED_BEFORE_RULES_KEY: True,
                 sweep_selection.SCORED_BEFORE_RULES_NOTE_KEY:
                     sweep_selection.SCORED_BEFORE_RULES_CERTIFICATE_NOTE}
        if unknown is not None and same_cell:
            stamp.update({sweep_selection.ANSWERS_UNKNOWN_KEY: {
                              "winningCell": unknown[0], "baseline": unknown[1]},
                          sweep_selection.ANSWERS_UNKNOWN_NOTE_KEY:
                              sweep_selection.answers_unknown_note(
                                  *unknown, accepted=True)})
        return stamp
    accept = dict(request or {})
    accept["cell"] = (layer, alpha)
    accept["override_reason"] = "<why accept this cell, given how it was scored>"
    repair = ("promote the cell explicitly, with your reason: " + _promote_command(
        name, concept, accept, agent_name=agent_name or f"{name}-{concept}-agent")
        + "; or " + _sweep_again_repair(name, concept))
    if decision["completedBefore"]:
        # A block an older engine wrote without naming its run still reads
        # the run promote resolved.
        found = _retained_selection_answers(
            {**block, "sweepRun": block.get("sweepRun") or selection.get("sweepRun")},
            concept, root)
        if found is not None and found[0] is not None and found[1] is not None \
                and (not found[0]["answered"] or not found[1]["answered"]):
            never = "the winning cell" if not found[0]["answered"] else "the baseline"
            raise PromoteError(
                f"the sweep recommended L{layer} α{alpha:g} for '{concept}' before "
                f"it applied the answer rules, and {never} wrote no answer in any "
                "development generation (read from the sweep's retained texts): a "
                "sweep would not recommend it now, so it is not promoted by the "
                "criterion",
                gate=lifecycle_gates.PROMOTION_EVIDENCE, repair=repair)
    reason = (f"the sweep's recommendation for '{concept}' (L{layer} α{alpha:g}) is "
              "not promoted by the criterion: its grid was scored, in whole or in "
              "part, before the answer rules, so its judge scores and battery "
              "accuracies were earned on whole replies and are not comparable with "
              "a grid scored on answers")
    if unknown is not None:
        reason += (", and it rests on answers that could not be established: "
                   + sweep_selection.answers_unknown_note(*unknown))
    raise PromoteError(reason, gate=lifecycle_gates.PROMOTION_EVIDENCE, repair=repair)


def _sweep_run_generation_drift(run_dir: str) -> list:
    """The drift entries a sweep run's ``config.json`` records for a
    continuation under settings other than its study's (empty when none),
    or, for a sweep of a reasoning study that completed with no record of
    its generation settings at all, the entry promotion infers for it
    (:func:`_completed_before_record_entry`)."""
    from . import sweep_workflow
    try:
        with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        config = None
    notes = config.get("notes") if isinstance(config, dict) else None
    entries = (notes.get(sweep_workflow.GENERATION_DRIFT_KEY)
               if isinstance(notes, dict) else None)
    # Only entries of the shape the engine writes: a damaged one is passed
    # over (``sweep_workflow.readable_drift_entry``), never an error.
    readable = ([e for e in entries if sweep_workflow.readable_drift_entry(e)]
                if isinstance(entries, list) else [])
    if readable:
        return readable
    inferred = _completed_before_record_entry(run_dir, config)
    return [] if inferred is None else [inferred]


#: The compute substrates whose sweep generations ran under the thinking
#: switch alone until they recorded their settings (this engine's), and the
#: one that never records them (the Mac's, whose sweeps this engine never
#: describes).
_RECORDING_SUBSTRATE = SUBSTRATE
_MAC_SUBSTRATE = "swift-mlx"


def _completed_before_record_entry(run_dir: str, config) -> dict | None:
    """What promotion reads for a sweep of a reasoning study, with its own
    reasoning budget, that completed with no record of the settings its
    generations ran under (``sweep_workflow.GENERATION_NOTES_KEY``): an
    engine of this substrate from before the record gave every development
    generation the thinking switch alone (the legacy level, one budget shared
    by reasoning and answer), which is what a continuation of the same
    checkpoint infers (``checkpointPredatesRecord``), with the effort that
    input carried (``renderedReasoningEffort``, :func:`_legacy_rendering`).
    Where the run does not establish its engine (``config.json`` cannot be
    read, or names another substrate), or the rendered effort cannot be
    worked out, the settings are recorded as unknown. None when nothing is
    to be said: a record exists, the study does not reason or has no
    reasoning budget (its sweeps always ran under the switch alone), or the
    run is the Mac's. Never a refusal. Swift twin:
    ``AgentPromotion.completedBeforeRecordEntry``."""
    from . import prompt_render, sweep_workflow
    try:
        with open(os.path.join(run_dir, "experiment.json"), encoding="utf-8") as handle:
            snapshot = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(snapshot, dict):
        return None
    declared = prompt_render.read_reasoning_effort(snapshot)
    budget = prompt_render.read_reasoning_max_tokens(snapshot)
    if declared not in prompt_render.REASONING_EFFORTS \
            or declared == prompt_render.REASONING_OFF or budget is None:
        return None
    notes = config.get("notes", {}) if isinstance(config, dict) else None
    if isinstance(notes, dict) and sweep_workflow.GENERATION_NOTES_KEY in notes:
        return None
    substrate = config.get("substrate") if isinstance(config, dict) else None
    if substrate == _MAC_SUBSTRATE:
        return None
    spec = snapshot.get("sweep")
    answer_budget = spec.get("maxTokens") if isinstance(spec, dict) else None
    if isinstance(answer_budget, bool) or not isinstance(answer_budget, int) \
            or answer_budget < 1:
        answer_budget = 80  # the sweep's own default when none is declared
    study = {"devPrompts": {"reasoningEffort": declared,
                            "reasoningMaxTokens": budget,
                            "maxTokens": answer_budget}}
    rendered = (_legacy_rendering(snapshot, notes)
                if substrate == _RECORDING_SUBSTRATE and isinstance(notes, dict)
                else None)
    if rendered is not None:
        prompt_mode, rendered_effort, read_from = rendered
        return {"kind": sweep_workflow.DRIFT_COMPLETED_BEFORE_RECORD,
                "ranUnder": {"devPrompts": {
                    "promptMode": prompt_mode,
                    "reasoningEffort": prompt_render.LEGACY_THINKING_EFFORT,
                    "renderedReasoningEffort": rendered_effort,
                    "reasoningMaxTokens": None,
                    "maxTokens": answer_budget}},
                sweep_workflow.RENDERING_READ_FROM_KEY: read_from,
                "studySettings": study}
    return {"kind": sweep_workflow.DRIFT_COMPLETED_BEFORE_RECORD,
            "ranUnder": {"devPrompts": {}},
            sweep_workflow.RAN_UNDER_UNKNOWN_KEY: True,
            "studySettings": study}


def _stamped_capabilities(stamp, model_id: str):
    """A run's own capability stamp (``notes.modelCapabilities``, written by
    ``Capabilities.stamp``) as the record the renderer reads, or None when it
    is absent or not of the stamp's shape. Only the facts the rendering rule
    reads are taken: the thinking switch, whether the template reads the
    effort variable, its verdict on each level, and which facts a person
    overrode. Swift twin: ``AgentPromotion.stampedCapabilities``."""
    import dataclasses
    from . import model_capabilities as mc
    if not isinstance(stamp, dict):
        return None
    switch = stamp.get("thinkingSwitch")
    read = stamp.get("effortVariableRead")
    levels = stamp.get("effortLevels")
    overrides = stamp.get("overrides")
    if switch not in (mc.SUPPORTED, mc.UNSUPPORTED) \
            or not (read is None or isinstance(read, bool)) \
            or not (levels is None or (isinstance(levels, dict) and all(
                isinstance(k, str) and v in mc.EFFORT_VERDICTS
                for k, v in levels.items()))) \
            or not (overrides is None or (isinstance(overrides, dict) and all(
                isinstance(v, (str, bool)) for v in overrides.values()))):
        return None
    view = mc.effective({"modelID": model_id, "detected": {
        "thinkingSwitch": switch, "effortVariableRead": read,
        "effortLevels": levels}})
    return dataclasses.replace(
        view, overrides={k: {"value": v} for k, v in (overrides or {}).items()})


def _legacy_rendering(snapshot: dict, notes: dict) -> tuple[str, str, str] | None:
    """The prompt mode a sweep from before the generation record rendered its
    development prompts with, and the effort that input carried for the
    legacy thinking switch, by the rule a continuation of the same
    checkpoint stamps (``agent_identity.rendered_effort`` on the legacy
    level), with no model loaded: the run's own capability stamp where it is
    readable, else the id heuristic, as every caller without a tokenizer
    reads it, with which of the two it was (the drift entry's
    ``renderingReadFrom``, so a level inferred from a name is never read as
    observed). None when it cannot be worked out (no model id, a prompt mode
    this engine does not know, a level the template rejects, or anything
    raises), and the settings are then recorded as unknown. Swift twin:
    ``AgentPromotion.legacyRendering``."""
    from . import agent_identity, model_capabilities as mc, prompt_render
    model_id = snapshot.get("modelID")
    mode = snapshot.get("promptMode")
    if mode is None or mode == "":
        mode = prompt_render.CHAT_ASSISTANT
    if not isinstance(model_id, str) or not model_id \
            or mode not in (prompt_render.CHAT_ASSISTANT, prompt_render.RAW_COMPLETION):
        return None
    from . import sweep_workflow
    try:
        stamped = _stamped_capabilities(notes.get("modelCapabilities"), model_id)
        record = stamped or prompt_render.capabilities_for(model_id)
        if record.effort_verdict(prompt_render.LEGACY_THINKING_EFFORT) == mc.REJECTED:
            # The engines disagree on what a rejected level renders as (this
            # one refuses it before rendering); say nothing rather than guess.
            return None
        return mode, agent_identity.rendered_effort(
            prompt_render.LEGACY_THINKING_EFFORT, model_id, record, prompt_mode=mode), (
            sweep_workflow.RENDERING_FROM_STAMP if stamped is not None
            else sweep_workflow.RENDERING_FROM_MODEL_NAME)
    except Exception:  # never a refusal: the settings are recorded as unknown
        return None


def _sweep_run_continued_level(run_dir: str) -> tuple[str | None, bool] | None:
    """The level every cell of a sweep continued under its checkpoint's
    settings ran at, as a promoted agent spells it (``(reasoningEffort,
    qwenThinkingEnabled)``), when the run's drift record says the whole grid
    ran under settings other than its snapshot's; None otherwise (including a
    mixed grid, whose effort the manifest pins and only its rendering
    differs).

    The level is what the cells' input actually CARRIED, the record's
    ``renderedReasoningEffort`` (``agent_identity.rendered_effort``): a
    checkpoint from before the record ran under the legacy switch, which
    means ``xhigh``, but a template with a thinking switch and no levels
    rendered that as ``on``, and an agent declared at ``xhigh`` there would be
    a level the template ignores. ``off`` (the input carried no thinking)
    gives an agent that does not think. A record with no readable rendered
    value falls back to its ``reasoningEffort``; with neither, None, and the
    certificate says the level could not be read. Never a refusal."""
    from . import prompt_render, sweep_workflow
    whole = [e for e in _sweep_run_generation_drift(run_dir)
             if e.get("kind") in (sweep_workflow.DRIFT_PREDATES_RECORD,
                                  sweep_workflow.DRIFT_RECORDED_KEPT,
                                  sweep_workflow.DRIFT_COMPLETED_BEFORE_RECORD)]
    if not whole:
        return None
    dev = whole[-1]["ranUnder"]["devPrompts"]
    for key in ("renderedReasoningEffort", "reasoningEffort"):
        effort = dev.get(key)
        if isinstance(effort, str) and effort in prompt_render.REASONING_EFFORTS:
            if effort == prompt_render.REASONING_OFF:
                return None, False
            return effort, True
    return None


def _sweep_run_continued_effort(run_dir: str) -> str | None:
    """The thinking level of :func:`_sweep_run_continued_level`, or None."""
    level = _sweep_run_continued_level(run_dir)
    return None if level is None else level[0]


def _stamp_promotion_drift(promotion: dict, root, swept_effort) -> None:
    from . import sweep_workflow
    sweep_run = promotion.get("sweepRun")
    if not isinstance(sweep_run, str) or not sweep_run:
        return
    run_dir = os.path.join(paths.runs_directory(root), sweep_run)
    entries = _sweep_run_generation_drift(run_dir)
    note = sweep_workflow.generation_drift_note(entries)
    if note is None:
        return
    whole = [e for e in entries if e.get("kind") != sweep_workflow.DRIFT_MIXED]
    continued = _sweep_run_continued_level(run_dir)
    if whole and continued is None:
        tail = (" The level its cells ran at could not be read from the "
                "record; the agent takes the level the sweep's snapshot "
                "declares.")
    elif whole and continued == (None, False):
        # The cells' input carried no thinking (a rendered ``off``): the
        # agent does not think, and the certificate says so. Swift twin:
        # ``SweepGenerationDrift.certificateTail``.
        tail = (" The agent does not think: its cells' input carried no "
                "thinking.")
    elif whole and swept_effort:
        shared = not whole[-1]["ranUnder"]["devPrompts"].get("reasoningMaxTokens")
        tail = (f" The agent thinks at reasoning effort {swept_effort}, the "
                "level its cells ran at"
                + ("; in a run of this study it reasons under the study's own "
                   "reasoning budget, where its cells shared one budget "
                   "between reasoning and answer." if shared else "."))
    else:
        tail = (" The agent thinks at the study's level; the winning cell may "
                "have run under either setting.")
    promotion[sweep_workflow.GENERATION_DRIFT_KEY] = entries
    promotion[sweep_workflow.GENERATION_DRIFT_NOTE_KEY] = note + tail


def _promote_command(name: str, concept: str, request: dict | None, *,
                     agent_name: str) -> str:
    """``experiment promote`` as the request was typed, with ``agent_name``:
    every flag the original carried (the cell and its reason, the sweep run
    and its pins, the citation), so following the repair repeats the same
    promotion under the new name."""
    import shlex
    request = request or {}
    words = ["steerlab-server", "experiment", "promote", name, concept,
             "--agent-name", agent_name]
    cell = request.get("cell")
    if cell is not None:
        words += ["--cell", f"{int(cell[0])}:{float(cell[1]):g}"]
        if request.get("override_reason"):
            words += ["--reason", str(request["override_reason"])]
    pins = request.get("pins")
    if request.get("sweep_run"):
        words += ["--sweep-run", str(request["sweep_run"])]
    if pins is not None:
        if pins.winning_cell is not None:
            words += ["--expect-cell",
                      f"{int(pins.winning_cell[0])}:{float(pins.winning_cell[1]):g}"]
        for flag, value in (("--expect-artifact", pins.vector_artifact_id),
                            ("--expect-artifact-hash", pins.vector_artifact_hash),
                            ("--expect-epoch", pins.experiment_hash)):
            if value is not None:
                words += [flag, str(value)]
    if request.get("qualification"):
        words += ["--qualification", str(request["qualification"])]
    return " ".join(shlex.quote(word) for word in words)


def _sweep_again_repair(name: str, concept: str) -> str:
    """Sweep again, then promote that run."""
    from . import command_vocabulary as vocabulary
    return (vocabulary.study_verb("sweep", name) + ", then promote from the new "
            f"sweep run (steerlab-server experiment promote {name} {concept} "
            "--sweep-run <run>)")


def _sweep_run_name_matches(dirname: str, experiment: str) -> bool:
    """True when a run-directory NAME belongs to this experiment's sweep task:
    ``<stamp>-exp-<experiment>-sweep`` plus the collision counter
    (``…-sweep-2``). Mirrors the Swift ``SweepRunCatalog.directoryNameMatches``
    rule exactly — the counter tail must be all digits, so an experiment
    literally named "x-sweep" never captures experiment "x"'s runs."""
    suffix = f"-exp-{experiment}-sweep"
    if dirname.endswith(suffix):
        return True
    _, sep, tail = dirname.rpartition(suffix + "-")
    return bool(sep) and tail.isdigit()


def _newest_sweep_evidence(experiment: str, concept: str, root: str | None):
    """Evidence that a sweep RAN for this concept — the manual-override gate,
    and the criterion path's fallback when the manifest was frozen at sweep
    time (no stamped ``-recommended`` condition exists).

    The newest sweep run directory (mirroring the Swift ``SweepRunCatalog``
    matching rule: name matches, ``sweep.csv`` present, an ``experiment.json``
    snapshot must name this experiment when it exists) whose
    ``recommendations.json`` carries an entry for the concept — either a full
    selection-provenance dict or the failure message the sweep recorded.
    Returns ``(run_dir_basename, entry)`` or ``None``.
    """
    runs_root = paths.runs_directory(root)
    try:
        entries = sorted(os.listdir(runs_root))
    except OSError:
        return None
    # Timestamp-prefixed names: reverse-lexicographic is newest-first.
    for dirname in reversed(entries):
        if not _sweep_run_name_matches(dirname, experiment):
            continue
        run_dir = os.path.join(runs_root, dirname)
        if not os.path.isfile(os.path.join(run_dir, "sweep.csv")):
            continue
        snapshot = os.path.join(run_dir, "experiment.json")
        if os.path.isfile(snapshot):
            try:
                with open(snapshot, encoding="utf-8") as handle:
                    if json.load(handle).get("name") != experiment:
                        continue
            except (OSError, ValueError):
                pass  # unreadable snapshot: fall back to the name match
        try:
            with open(os.path.join(run_dir, "recommendations.json"),
                      encoding="utf-8") as handle:
                recommendations = json.load(handle)
        except (OSError, ValueError):
            continue
        if concept not in recommendations:
            continue
        entry = recommendations[concept]
        if isinstance(entry, dict):
            # Self-identity applies to the AMBIENT fallback too (review
            # 2026-08-03 round 6, P1): a directory whose entry stamps
            # another run refuses LOUDLY here — silently skipping to an
            # older run would promote from different evidence while hiding
            # the corruption. Failure strings carry no stamp to check.
            _require_entry_names_its_run(entry, dirname, concept)
        return dirname, entry
    return None


def _source_text(source) -> str:
    """One source's two hashes, as a refusal names them."""
    source = source if isinstance(source, dict) else {}
    return (f"tensor {recipe_identity._display(source.get('sha256TensorHash'))}, "
            f"sidecar {recipe_identity._display(source.get('sha256SidecarHash'))}")


def _of_the_pinned_source(manifest: Manifest, ref, matches: list, root,
                          root_dir: str, pins: PromotionPins | None) -> list:
    """The ``matches`` made from the artifact ``ref`` is pinned to.

    Each run's copy of a pinned artifact records what it was copied from
    (``pinnedFrom``), and two studies may pin one concept name to different
    artifacts: only a copy that records BOTH hashes of this study's pin is
    this study's vector. A copy that records no source is never chosen among
    others; alone, or named by the caller, it passes when its tensors are the
    pinned source's own (:func:`_equal_to_the_pinned_source`). Empty only when
    ``matches`` is; otherwise a refusal says why none may be used. Swift
    twin: ``AgentPromotion.ofThePinnedSource``."""
    pin = recipe_since_sweep.pinned_source(ref)
    named = pins.vector_artifact_id if pins is not None else None
    if named is not None:
        wanted = os.path.normpath(paths.resolve(named, root))
        matches = [v for v in matches if os.path.normpath(v.id) == wanted]
    if not matches:
        return matches
    ours, others, unsourced = [], [], []
    for v in matches:
        with open(os.path.join(v.runDirectory, f"{v.name}.json"),
                  encoding="utf-8") as handle:
            source = json.load(handle).get("pinnedFrom")
        if not isinstance(source, dict) or not all(
                source.get(key) for key in recipe_since_sweep.PIN_HASHES):
            unsourced.append(v)
        elif all(source[key] == pin[key] for key in recipe_since_sweep.PIN_HASHES):
            ours.append(v)
        else:
            others.append((v, source))
    if ours:
        return ours
    reasons = [f"vector artifact '{os.path.relpath(v.id, root_dir)}' was copied from "
               f"another source ({_source_text(source)})" for v, source in others[-5:]]
    alone = unsourced[0] if len(unsourced) == 1 else None
    if alone is not None:
        problem = _equal_to_the_pinned_source(ref, alone, root)
        if problem is None:
            return [alone]
        reasons.append(f"vector artifact '{os.path.relpath(alone.id, root_dir)}' does "
                       f"not record which vector it was copied from, and {problem}")
    elif unsourced:
        reasons.append(
            f"{len(unsourced)} vector artifacts do not record which vector they were "
            "copied from: " + ", ".join(
                f"'{os.path.relpath(v.id, root_dir)}'" for v in unsourced[-5:]))
    raise PromoteError(
        f"promote: '{ref.name}' is pinned to one vector artifact "
        f"({_source_text(pin)}), and "
        + ("the artifact named is not a copy of it: " if named is not None
           else "no extracted copy of it was found: ") + "; ".join(reasons),
        gate=lifecycle_gates.ARTIFACT_PIN,
        repair=("extract the study again, which writes a copy that records its "
                f"source: steerlab-server experiment extract {manifest.name}. Then "
                "promote again" + (", naming that copy" if named is not None else "")))


def _equal_to_the_pinned_source(ref, artifact, root) -> str | None:
    """None when ``artifact`` holds the tensors and the residual norms of the
    source ``ref`` is pinned to, read from disk; else what is wrong. The
    source must itself still be the pinned one: its tensor file is checked
    against the pin first."""
    from ..steering import vector_store
    block = ref.vector_artifact or {}
    path = paths.resolve_artifact(str(block.get("path") or ""), root)
    unchecked = "the check against the pinned source could not be made: "
    try:
        with open(path + ".safetensors", "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return unchecked + f"'{block.get('path')}' is not in this workspace"
    if digest != block.get("sha256TensorHash"):
        return unchecked + f"'{block.get('path')}' is no longer the tensors the study pinned"
    try:
        source, source_card = vector_store.load(os.path.dirname(path), os.path.basename(path))
        copy, copy_card = vector_store.load(artifact.runDirectory, artifact.name)
        equal = (len(source.per_layer) == len(copy.per_layer) and all(
            list(a) == list(b) for a, b in zip(source.per_layer, copy.per_layer)))
    except Exception as exc:  # noqa: BLE001 — unreadable tensors prove nothing
        return unchecked + f"the tensors could not be read ({type(exc).__name__})"
    if not equal:
        return "its tensors are not the pinned source's"
    if list(source_card.residualNormPerLayer or []) != list(
            copy_card.residualNormPerLayer or []):
        return "its residual norms are not the pinned source's"
    return None


def _checked_against_the_scored(since, manifest, ref, root, pins, sweep_run):
    """``since``, once the vector this promotion would carry has been held to
    the one the sweep scored, and the note where it could not be.

    The recipe can be the sweep's, or not known to be another, and the vector
    another copy: the sweep's own is not usable here (another substrate
    extracted it, or its sidecar cannot prove its identity), so the newest
    match is taken. Its numbers decide: a difference between two vectors that
    can be read outranks a model revision that cannot be told. Where it cannot
    be told and the sweep's own vector is taken, there is nothing to add. A
    copy the promotion names is compared by ``recipe_since_sweep.compare``."""
    if since.outcome == recipe_since_sweep.DIFFERENT \
            or ref.options.method.is_pinned_artifact \
            or not recipe_since_sweep.names_a_run(sweep_run):
        return since, None
    try:
        artifact, _ = _matching_vector_artifact(
            manifest, ref, root, pins=pins, sweep_run=sweep_run, since=since.outcome)
    except PromoteError:  # raised where the promotion itself asks
        return since, None
    if since.outcome == recipe_since_sweep.CANNOT_TELL \
            and os.path.basename(artifact.runDirectory) == sweep_run:
        return since, None
    return recipe_since_sweep.held_to_the_scored(
        since, ref.name, sweep_run, artifact, root)


def _the_sweeps_own(ref, required: dict, matches: list, considered: list,
                    sweep_run: str | None, since: str | None):
    """The vector the sweep run ``sweep_run`` scored, and the identity it
    carries, for a concept whose recipe builds its direction; else None.

    The newest of several copies of one recipe is not always the one the
    sweep scored: a branch can have moved between them. ``since`` is what
    :func:`recipe_since_sweep.compare` answered. :data:`~recipe_since_sweep.SAME`
    makes the sweep's own vector the study's, also where the two spell the
    model revision differently (a sweep on ``main``, then the commit it was).
    :data:`~recipe_since_sweep.CANNOT_TELL` prefers it to another copy, and
    then says the identity it has, not the study's. Swift twin:
    ``AgentPromotion.theSweepsOwn``."""
    if since not in (recipe_since_sweep.SAME, recipe_since_sweep.CANNOT_TELL):
        return None
    for v, sidecar in considered:
        if os.path.basename(v.runDirectory) != sweep_run or v.name != ref.name:
            continue
        if any(v is match for match in matches):
            return v, recipe_identity.identity_hash(required)
        components, _ = recipe_identity.candidate_identity(sidecar)
        if components is None or recipe_identity.diff_fields(
                {**required, "revision": None}, {**components, "revision": None}):
            return None
        own = recipe_identity.identity_hash(components)
        if sidecar.get("recipeIdentityHash") not in (None, own):
            return None
        if since == recipe_since_sweep.SAME:
            return v, recipe_identity.identity_hash(required)
        return (v, own) if matches else None
    return None


def _matching_vector_artifact(manifest: Manifest, ref, root: str | None,
                              pins: PromotionPins | None = None,
                              sweep_run: str | None = None,
                              since: str | None = None):
    """Newest persisted vector artifact matching the experiment's FULL recipe
    identity (:mod:`recipe_identity` — the pinned cross-engine canonical form
    covering concept, model, revision, method, stimulus hash, reading
    position, neutral projection, norm denominator + corpus hash, and the
    complete grand-mean population). Returns ``(artifact, identity_hash)`` or
    raises :class:`PromoteError` naming exactly what failed.

    Match order per candidate: (a) the artifact's stamped
    ``recipeIdentityHash`` when present; else (b) the identity computed from
    its sidecar fields when ALL of them are provable; else (c) the artifact
    is refused with the exact missing fields named — never a silent fallback
    to a partial-field match. Substrate stays OUTSIDE the identity hash but
    remains its own criterion, exactly as before: a foreign-substrate
    artifact never matches, an unstamped-legacy one may.

    For a concept pinned to an artifact the identity says only that it is
    pinned, not to what. Its candidates must also record the pin's own source
    (:func:`_of_the_pinned_source`), and the copy inside ``sweep_run``, the
    run the promotion rests on, is preferred to a newer one. For every other
    concept that copy is taken as :func:`_the_sweeps_own` says, given what the
    comparison with the sweep answered (``since``).
    """
    try:
        required = recipe_identity.required_identity(manifest, ref)
    except ValueError as exc:
        raise PromoteError(str(exc)) from exc
    required_hash = recipe_identity.identity_hash(required)

    root_dir = paths.project_root() if root is None else root
    matches = []
    considered = []  # every candidate with its sidecar, whatever its identity
    unprovable: list[tuple[str, list[str]]] = []
    # Per-candidate ACTIONABLE refusal detail: (artifact id, the differing
    # canonical fields with both values) — never a bare "different identity"
    # counter (the 2026-07-14 lesson: an opaque refusal hid a one-field
    # revision mismatch).
    different: list[tuple[str, str]] = []

    def _note_different(v, sidecar, stamped: str | None) -> None:
        artifact_id = os.path.relpath(v.id, root_dir)
        components, _ = recipe_identity.candidate_identity(sidecar)
        diffs = (recipe_identity.diff_fields(required, components)
                 if components is not None else [])
        if diffs:
            different.append((artifact_id, ", ".join(diffs)))
        elif stamped is not None and components is not None:
            # The recorded fields hash to the required identity but the stamp
            # disagrees: a stale/corrupt stamp, and the stamp is authoritative.
            different.append((
                artifact_id,
                f"stamped recipeIdentityHash {stamped[:12]}… contradicts its "
                "own recorded fields — re-extract to restamp"))
        else:
            different.append((
                artifact_id,
                f"stamped recipeIdentityHash {stamped[:12]}… ≠ required "
                f"{required_hash[:12]}… and the recorded fields cannot be "
                "independently read"))

    for v in catalog.list_vectors(root):
        if v.concept != ref.name or v.modelID != manifest.model_id:
            continue
        if v.substrate is not None and v.substrate != SUBSTRATE:
            continue
        try:
            with open(os.path.join(v.runDirectory, f"{v.name}.json"),
                      encoding="utf-8") as handle:
                sidecar = json.load(handle)
        except (OSError, ValueError):
            continue
        considered.append((v, sidecar))
        stamped = sidecar.get("recipeIdentityHash")
        if stamped is not None:
            if stamped == required_hash:
                matches.append(v)
            else:
                _note_different(v, sidecar, stamped)
            continue
        components, missing = recipe_identity.candidate_identity(sidecar)
        if components is None:
            unprovable.append((os.path.relpath(v.id, root_dir), missing))
        elif recipe_identity.identity_hash(components) == required_hash:
            matches.append(v)
        else:
            _note_different(v, sidecar, None)

    if ref.options.method.is_pinned_artifact:
        matches = _of_the_pinned_source(manifest, ref, matches, root, root_dir, pins)
        if pins is None or pins.vector_artifact_id is None:
            matches = [v for v in matches
                       if os.path.basename(v.runDirectory) == sweep_run] or matches

    # A PINNED artifact is selected by identity, never by recency. Pinning
    # chooses WHICH artifact; it does not waive WHETHER it matches the
    # recipe — a pinned artifact that failed the identity check above is
    # absent from `matches` and refuses below with the usual detail.
    if pins is not None and pins.vector_artifact_id is not None:
        wanted = os.path.normpath(paths.resolve(pins.vector_artifact_id, root))
        pinned = next(
            (v for v in matches if os.path.normpath(v.id) == wanted), None)
        if pinned is not None:
            return pinned, required_hash
        raise PromoteError(
            f"promote: the pinned contract names vector artifact "
            f"'{pins.vector_artifact_id}' for '{ref.name}', but no artifact "
            f"at that path matches this experiment's recipe identity "
            f"({required_hash[:12]}…) on this substrate — it was moved, "
            "re-extracted under different options, or never existed",
            gate=lifecycle_gates.ARTIFACT_PIN,
            repair=("steerlab-server experiment extract <name>, then re-plan "
                    "the promotion against the artifact that extraction "
                    "wrote"))

    if not ref.options.method.is_pinned_artifact:
        own = _the_sweeps_own(ref, required, matches, considered, sweep_run, since)
        if own is not None:
            return own

    # Every match above carries the SAME identity hash, i.e. the same recipe
    # — so "newest wins" here is a freshness tie-break among interchangeable
    # artifacts, never a choice between different recipes (those were
    # counted, not ranked). list_vectors walks runs/ in ascending timestamp
    # order — the last match is the newest extraction of this exact recipe.
    if matches:
        return matches[-1], required_hash

    reason = (f"no extraction artifact for '{ref.name}' matches this "
              f"experiment's full recipe (identity {required_hash[:12]}…, "
              f"model {manifest.model_id}, stimulus hash "
              f"{ref.stimulus_set_hash[:12]}…) on this substrate")
    details = []
    shown = 5  # keep the refusal readable when a workspace holds many misses
    for artifact_id, fields in different[:shown]:
        details.append(
            f"candidate '{artifact_id}' carries a DIFFERENT recipe identity "
            f"(never matched by recency) — {fields}")
    if len(different) > shown:
        details.append(
            f"… and {len(different) - shown} more candidate(s) with a "
            "different recipe identity")
    for artifact_id, missing in unprovable:
        details.append(
            f"artifact '{artifact_id}' cannot prove recipe fields "
            f"[{', '.join(missing)}] — re-extract to stamp the full recipe")
    if details:
        reason += ": " + "; ".join(details)
    reason += " — run extraction first"
    raise PromoteError(
        reason, gate=lifecycle_gates.ARTIFACT_PIN,
        repair=("steerlab-server experiment extract <name> && "
                "steerlab-server experiment promote <name> "
                f"{ref.name}"))
