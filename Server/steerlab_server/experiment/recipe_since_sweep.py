"""Is a concept's recipe still the one a sweep measured?

A sweep scores one direction, built by one recipe. Attaching the concept again
with another method, stimulus set, reading position, or pinned artifact builds
another direction, and the sweep's scores say nothing about it. One comparison
(:func:`compare`) answers for every consumer:

- promotion by the criterion refuses on :data:`DIFFERENT`, whichever way the
  sweep was found (``promote._mint``);
- promotion by hand goes ahead, without the old sweep's scores, and the
  agent's certificate says so (:data:`CERTIFICATE_KEY`);
- freeze's ``selectionEvidence`` gate refuses a draft condition that rests on
  such a sweep, and ``verify`` says that it will.

The sweep-time recipe is read from the sweep run's own ``experiment.json``,
which every sweep of either engine has written. Only the fields of the
concept's recipe (:mod:`recipe_identity`) and, for a concept pinned to an
artifact, the two hashes of the pin are compared: a change to the sampling,
the prompts, or the presentation is no change here. Where the record is
missing or does not say, the answer is :data:`CANNOT_TELL`, which is said and
never refused.

Swift twin: ``RecipeSinceSweep``; shared cases:
``Tests/Fixtures/cross-engine/recipe-since-sweep.json``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from . import command_vocabulary as vocabulary
from . import recipe_identity

SAME = "same"
DIFFERENT = "different"
CANNOT_TELL = "cannotTell"

#: The certificate field (cross-engine): one plain sentence.
CERTIFICATE_KEY = "recipeChangedSinceSweep"

#: What a person writes in place of the reason a promotion by hand asks for.
REASON_PLACEHOLDER = "<why this strength, given the recipe changed>"

#: The two hashes that name a pinned artifact.
PIN_HASHES = ("sha256SidecarHash", "sha256TensorHash")


@dataclass(frozen=True)
class Comparison:
    """``differences`` are the changed fields with both values, for
    :data:`DIFFERENT`; ``reason`` says why, for :data:`CANNOT_TELL`."""
    outcome: str
    differences: tuple[str, ...] = ()
    reason: str | None = None


def _cannot_tell(reason: str) -> Comparison:
    return Comparison(CANNOT_TELL, reason=reason)


def _read_object(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as handle:
            found = json.load(handle)
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def pinned_source(ref) -> dict | None:
    """The two hashes of a pinned concept's source, or None for a concept
    whose recipe builds its own direction."""
    if not ref.options.method.is_pinned_artifact:
        return None
    block = ref.vector_artifact or {}
    return {key: block.get(key) for key in PIN_HASHES}


def _reworded(difference: str) -> str:
    """``diff_fields``' wording, with the two sides this module compares."""
    return difference.replace("(manifest: ", "(now: ", 1).replace(
        ", artifact: ", ", in the sweep: ", 1)


def compare(manifest, concept: str, sweep_run, root) -> Comparison:
    """``concept``'s recipe in ``manifest`` (and its pinned source) against
    the study as the sweep run ``sweep_run`` recorded it."""
    from . import paths
    from .manifest import Manifest
    if not isinstance(sweep_run, str) or not sweep_run \
            or os.path.basename(sweep_run) != sweep_run or sweep_run in (".", ".."):
        return _cannot_tell("the recommendation names no sweep run")
    run_dir = os.path.join(paths.runs_directory(root), sweep_run)
    raw = _read_object(os.path.join(run_dir, "experiment.json"))
    if raw is None:
        return _cannot_tell(f"sweep run '{sweep_run}' has no readable experiment.json "
                            "in this workspace's runs/ folder")
    now = next((c for c in manifest.concepts if c.name == concept), None)
    if now is None:
        return _cannot_tell(f"concept '{concept}' is not attached to the study")
    try:
        then_manifest = Manifest.from_dict(raw)
        then = next((c for c in then_manifest.concepts if c.name == concept), None)
        if then is None:
            return _cannot_tell(f"the experiment.json of sweep run '{sweep_run}' does "
                                f"not describe concept '{concept}'")
        required = recipe_identity.required_identity(manifest, now)
        swept = recipe_identity.required_identity(then_manifest, then)
    except Exception:  # noqa: BLE001 — a record that does not load proves nothing
        return _cannot_tell(f"the recipe of '{concept}' cannot be read from the study "
                            f"and the experiment.json of sweep run '{sweep_run}'")

    # A revision only one side pins: a study may pin its revision after a
    # sweep that ran on that same revision, so a null proves no change. The
    # vector the sweep kept says which revision it was built on.
    unpinned = None
    if required.get("revision") != swept.get("revision") \
            and None in (required.get("revision"), swept.get("revision")):
        pinned = required.get("revision") or swept.get("revision")
        kept = _read_object(os.path.join(run_dir, f"{concept}.json")) or {}
        if kept.get("revision") != pinned:
            unpinned = (f"the model revision is pinned in only one of the study and "
                        f"sweep run '{sweep_run}', and the run holds no vector of "
                        f"'{concept}' that records revision {pinned[:12]}…")
        swept = {**swept, "revision": required.get("revision")}

    differences = [_reworded(d) for d in recipe_identity.diff_fields(required, swept)]
    source_now, source_then = pinned_source(now), pinned_source(then)
    unhashed = False
    if source_now is not None and source_then is not None:
        for key in PIN_HASHES:
            if not source_now[key] or not source_then[key]:
                unhashed = True
            elif source_now[key] != source_then[key]:
                differences.append(
                    f"vectorArtifact.{key} (now: {recipe_identity._display(source_now[key])}, "
                    f"in the sweep: {recipe_identity._display(source_then[key])})")
    if differences:
        return Comparison(DIFFERENT, differences=tuple(differences))
    if unhashed:
        return _cannot_tell(f"the study or sweep run '{sweep_run}' does not record "
                            f"which artifact '{concept}' was pinned to")
    if unpinned is not None:
        return _cannot_tell(unpinned)
    return Comparison(SAME)


# --- what is said ----------------------------------------------------------------


def changed_sentence(concept: str, sweep_run: str, comparison: Comparison) -> str:
    """The certificate's sentence, and the core of every refusal."""
    return (f"the recipe of '{concept}' changed after sweep run '{sweep_run}', whose "
            "scores were earned by a different vector: "
            + ", ".join(comparison.differences))


def cannot_tell_note(concept: str, comparison: Comparison) -> str:
    """The line a promotion's notes carry when the check could not be made."""
    return (f"whether the recipe of '{concept}' is still the one the sweep measured "
            f"is not known: {comparison.reason}")


def _by_hand(name: str, concept: str, layer, alpha) -> str:
    from . import held_sweep_conditions as held
    return held.promote_by_hand(name, concept, layer, alpha).replace(
        held.REASON_PLACEHOLDER, REASON_PLACEHOLDER)


def promotion_refusal(concept: str, sweep_run: str, comparison: Comparison) -> str:
    return (f"promote: {changed_sentence(concept, sweep_run, comparison)}. An agent "
            "promoted by the criterion would carry that sweep's scores with a vector "
            "the sweep never measured")


def promotion_repair(name: str, concept: str, layer, alpha) -> str:
    from . import held_sweep_conditions as held
    return ("choose one: (a) sweep again, so the scores are the new vector's: "
            + held.sweep_again(name)
            + "; or (b) promote the cell by hand, with your reason, and the agent "
            "carries none of the old scores: " + _by_hand(name, concept, layer, alpha))


@dataclass(frozen=True)
class DraftFinding:
    """One condition the draft runs that rests on a sweep of another recipe
    (:data:`DIFFERENT`), or that could not be checked."""
    condition: str
    concept: str
    layer: object
    alpha: object
    sweep_run: str
    comparison: Comparison


def draft_findings(d: dict, root) -> list[DraftFinding]:
    """Every condition of the DRAFT ``d`` that the study runs, carries a
    sweep's ``selection`` block, and is not known to rest on today's recipe,
    in manifest order. Empty for a study that is not a draft."""
    if not isinstance(d, dict) or (d.get("status") or "draft") != "draft":
        return []
    from . import held_sweep_conditions as held
    from .manifest import Manifest
    executed = held._executed_conditions(d)
    if not executed:
        return []
    manifest = Manifest.from_dict(d)
    attached = {c.name for c in manifest.concepts}
    findings: list[DraftFinding] = []
    for condition in d.get("conditions") or []:
        if not isinstance(condition, dict) or condition.get("name") not in executed:
            continue
        selection = condition.get("selection")
        run = selection.get("sweepRun") if isinstance(selection, dict) else None
        if not isinstance(run, str) or not run:
            continue
        concept, layer, alpha = held._condition_cell(condition, selection)
        if concept not in attached:  # verify's own violation
            continue
        found = compare(manifest, concept, run, root)
        if found.outcome != SAME:
            findings.append(DraftFinding(
                condition=str(condition["name"]), concept=concept, layer=layer,
                alpha=alpha, sweep_run=run, comparison=found))
    return findings


def draft_sentence(finding: DraftFinding) -> str:
    from . import held_sweep_conditions as held
    return (f"condition '{finding.condition}' is a sweep's recommendation for "
            f"'{finding.concept}' ({held._cell(finding.layer, finding.alpha)}), and it "
            "was earned by a different recipe: "
            + changed_sentence(finding.concept, finding.sweep_run, finding.comparison))


def draft_choices(name: str, finding: DraftFinding) -> str:
    """The two ways forward for one condition."""
    from . import held_sweep_conditions as held
    return (f"for condition '{finding.condition}', choose one: (a) sweep again, so the "
            "recommendation is the new vector's: " + held.sweep_again(name)
            + "; or (b) declare the strength as your own condition under the same name, "
            "which replaces the sweep's condition and its selection: "
            + held.declare_own(name, finding.concept, finding.layer, finding.alpha))


def freeze_selection(name: str, d: dict, root) -> tuple[str, str] | None:
    """Freeze's ``selectionEvidence`` evidence, ``(refusal, repair)``: the
    conditions the answer rules hold back, and those whose recipe changed
    since their sweep. A condition that is both gets the held one's ways
    forward, which answer both."""
    from . import held_sweep_conditions as held
    kept_back = [f for f in held.draft_findings(d, root) if f.outcome == held.HELD]
    changed = [f for f in draft_findings(d, root) if f.comparison.outcome == DIFFERENT]
    if not changed:
        return (held.refusal(name, kept_back), held.repair(name, kept_back)) \
            if kept_back else None
    said = [held.held_sentence(f) for f in kept_back] + [draft_sentence(f) for f in changed]
    both = {f.condition for f in kept_back}
    ways = [held.choices(name, f) for f in kept_back] + [
        draft_choices(name, f) for f in changed if f.condition not in both]
    freeze_again = vocabulary.authoring(f"experiment freeze {name}")
    return (f"cannot freeze '{name}': " + "; ".join(said),
            "; and ".join(ways) + f". Then {freeze_again}. Freezing with --force "
            "instead records in the frozen study, permanently, that this check was "
            "skipped")


def unchecked_advisory(finding: DraftFinding) -> str:
    """What ``verify`` and freeze say where the check could not be made."""
    return (f"condition '{finding.condition}' is a sweep's recommendation, and "
            + cannot_tell_note(finding.concept, finding.comparison)
            + ". Freeze does not refuse it for this. To check, bring the sweep's "
            "results into runs/ and verify again")


def freeze_advisories(d: dict, root) -> list[str]:
    return [unchecked_advisory(f) for f in draft_findings(d, root)
            if f.comparison.outcome == CANNOT_TELL]


def verify_advisories(name: str, d: dict, root) -> list[tuple[str, str]]:
    """``(code, note)`` for each finding in a draft, as ``verify`` says them:
    never a refusal there (freeze is where the condition is refused), and
    under the two codes a held or unchecked recommendation has."""
    from . import held_sweep_conditions as held
    out: list[tuple[str, str]] = []
    for finding in draft_findings(d, root):
        if finding.comparison.outcome == DIFFERENT:
            out.append((held.HELD_ADVISORY,
                        draft_sentence(finding) + f". Freeze refuses it (gate '{held.GATE}'): "
                        + draft_choices(name, finding)))
        else:
            out.append((held.UNCHECKED_ADVISORY, unchecked_advisory(finding)))
    return out
