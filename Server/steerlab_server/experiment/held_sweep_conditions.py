"""A sweep recommendation the answer rules hold back is never used
automatically.

One decision answers "may this sweep result be used automatically?":
:func:`promote.answer_rules_decision`, the rule that already keeps the
criterion from promoting a reasoning sweep whose grid was scored, in whole or
in part, before the answer rules (an older engine scored whole replies; this
one scores the answer after the reasoning). Every consumer asks it:

- promotion by the criterion (``promote._require_established_answers``);
- the sweep's projection of its winner into a draft as
  ``<concept>-recommended`` (``sweep_workflow``, and a deferred sweep's
  judgment in ``sweep_evidence``): a held result is not written, and a
  projection an earlier sweep left under that name is removed;
- freeze's ``selectionEvidence`` gate, and ``verify``'s advisory, for a draft
  that already holds such a condition (written by an engine from before this
  rule, or carried in from a draft another client saved).

Only a condition the study runs is asked about: in a study with agent arms,
the conditions are carried, not run. Nothing frozen, run, or recorded is
rewritten. Swift twin: ``HeldSweepConditions``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from . import command_vocabulary as vocabulary

#: The freeze gate (cross-engine vocabulary ``FORCED_GATE_IDS`` /
#: ``FreezeGate.selectionEvidence``).
GATE = "selectionEvidence"
#: The draft condition rests on a grid the answer rules hold back.
HELD = "held"
#: The sweep run's own files are not in this workspace, and the condition's
#: block carries neither a marker nor answer counts: nothing can be checked,
#: and nothing is guessed.
UNCHECKED = "unchecked"

#: What a person writes in place of the reason a promotion by hand asks for.
REASON_PLACEHOLDER = "<why accept this cell, given how it was scored>"


def _read_object(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as handle:
            found = json.load(handle)
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def run_snapshot_and_substrate(run_directory: str):
    """A sweep run's manifest snapshot (``experiment.json``; None where it
    cannot be read) and the substrate its ``config.json`` names."""
    snapshot = _read_object(os.path.join(run_directory, "experiment.json"))
    config = _read_object(os.path.join(run_directory, "config.json")) or {}
    return snapshot, config.get("substrate")


def projection_held(block, run_directory: str) -> bool:
    """Whether a sweep's recommendation ``block``, finished in
    ``run_directory``, is held back from automatic use: the decision promotion
    makes, from the block and the run's own snapshot and engine."""
    from . import promote
    snapshot, substrate = run_snapshot_and_substrate(run_directory)
    return bool(promote.answer_rules_decision(block, snapshot, substrate)["scoredBefore"])


@dataclass(frozen=True)
class DraftFinding:
    """One condition of a draft that carries a sweep's selection and is held
    back (:data:`HELD`) or cannot be checked (:data:`UNCHECKED`)."""
    condition: str
    concept: str
    layer: object
    alpha: object
    sweep_run: str | None
    outcome: str


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _condition_cell(condition: dict, selection: dict):
    slots = condition.get("slots") or []
    slot = slots[0] if slots and isinstance(slots[0], dict) else {}
    concept = slot.get("concept")
    if not isinstance(concept, str) or not concept:
        name = str(condition.get("name") or "")
        concept = name[:-len("-recommended")] if name.endswith("-recommended") else name
    cell = selection.get("winningCell") if isinstance(selection.get("winningCell"), dict) else {}
    layer = _number(cell.get("layer"))
    alpha = _number(cell.get("alpha"))
    if layer is None:
        layer = _number(slot.get("layer"))
    if alpha is None:
        alpha = _number(slot.get("alpha"))
    return concept, layer, alpha


def condition_outcome(selection: dict, concept: str, root) -> str | None:
    """:data:`HELD`, :data:`UNCHECKED`, or None (nothing to say) for one
    condition's ``selection`` block.

    The same decision promotion makes. A marker on the block itself (or on
    the sweep run's own entry) holds it wherever the run is. Otherwise the
    sweep run's own entry, snapshot, and engine decide, as they do for
    promotion; where the run's snapshot cannot be read from this workspace (a
    Mac workspace whose sweep ran on a cluster), a block that counted its
    answers (``devAnswers``) needs no snapshot, and any other is unchecked."""
    from . import promote
    run_block, snapshot, substrate = promote.sweep_run_answer_inputs(selection, concept, root)
    marked = promote.answer_rules_decision(selection, None, None)["scoredBefore"] or (
        isinstance(run_block, dict)
        and promote.answer_rules_decision(run_block, None, None)["scoredBefore"])
    if marked:
        return HELD
    if snapshot is None:
        counted = "devAnswers" in selection or (
            isinstance(run_block, dict) and "devAnswers" in run_block)
        return None if counted else UNCHECKED
    block = run_block if isinstance(run_block, dict) else promote.judged_selection(
        selection, concept, root)
    held = promote.answer_rules_decision(block, snapshot, substrate)["scoredBefore"]
    return HELD if held else None


def draft_findings(d: dict, root) -> list[DraftFinding]:
    """Every condition of the DRAFT ``d`` that the study runs, carries a
    sweep's ``selection`` block, and is held back or cannot be checked, in
    manifest order. Empty for a study that is not a draft: a frozen study is
    never re-decided."""
    if not isinstance(d, dict) or (d.get("status") or "draft") != "draft":
        return []
    from .manifest import Manifest, effective_conditions
    try:
        executed = {c.name for c in effective_conditions(Manifest.from_dict(d))}
    except Exception:  # a draft that does not load is refused by verify
        return []
    findings: list[DraftFinding] = []
    for condition in d.get("conditions") or []:
        if not isinstance(condition, dict) or condition.get("name") not in executed:
            continue
        selection = condition.get("selection")
        if not isinstance(selection, dict):
            continue
        concept, layer, alpha = _condition_cell(condition, selection)
        outcome = condition_outcome(selection, concept, root)
        if outcome is None:
            continue
        run = selection.get("sweepRun")
        findings.append(DraftFinding(
            condition=str(condition["name"]), concept=concept, layer=layer,
            alpha=alpha, sweep_run=run if isinstance(run, str) and run else None,
            outcome=outcome))
    return findings


# --- what is said ----------------------------------------------------------------


def _alpha(alpha) -> str:
    return f"{alpha:g}" if isinstance(alpha, (int, float)) else "?"


def _cell(layer, alpha) -> str:
    return f"L{layer if layer is not None else '?'} α{_alpha(alpha)}"


def declare_own(name: str, concept: str, layer, alpha) -> str:
    """Declaring the cell as the researcher's own condition, under the
    projected name: the declaration replaces the sweep's condition and drops
    its selection block."""
    return vocabulary.authoring(
        f"experiment declare-condition {name} {concept}-recommended --slots "
        f"{concept}:{layer if layer is not None else '<layer>'}:"
        f"{_alpha(alpha) if alpha is not None else '<alpha>'} --alpha-units norm")


def promote_by_hand(name: str, concept: str, layer, alpha) -> str:
    """Promoting the cell to an agent by hand, with a reason. The engine that
    holds the sweep's run does this; the Mac's own command line does it for
    its own runs."""
    program = (vocabulary.MAC_PROGRAM if vocabulary.surface() == vocabulary.MAC
               else vocabulary.ENGINE_PROGRAM)
    cell = (f"{layer if layer is not None else '<layer>'}:"
            f"{_alpha(alpha) if alpha is not None else '<alpha>'}")
    command = (f'{program} experiment promote {name} {concept} --cell {cell} '
               f'--reason "{REASON_PLACEHOLDER}"')
    if vocabulary.is_client():
        return f"on the engine that holds the sweep's run: {command}"
    return command


def held_sentence(finding: DraftFinding) -> str:
    run = f", sweep run '{finding.sweep_run}'" if finding.sweep_run else ""
    return (f"condition '{finding.condition}' is a sweep's recommendation for "
            f"'{finding.concept}' ({_cell(finding.layer, finding.alpha)}{run}), and "
            "that sweep's grid was scored, in whole or in part, before the answer "
            "rules: its judge scores and battery accuracies were earned on whole "
            "replies, so its winner is not used automatically")


def choices(name: str, finding: DraftFinding) -> str:
    """The three ways forward for one held condition."""
    return (f"for condition '{finding.condition}', choose one: (a) declare the "
            "cell as your own condition under the same name, which replaces the "
            "sweep's condition and its selection: "
            + declare_own(name, finding.concept, finding.layer, finding.alpha)
            + "; (b) promote the cell to an agent by hand, with your reason, and "
            "run the agent: "
            + promote_by_hand(name, finding.concept, finding.layer, finding.alpha)
            + "; or (c) sweep again on this engine, so the recommendation is "
            "scored wholly on answers: " + vocabulary.study_verb("sweep", name))


def refusal(name: str, held: list[DraftFinding]) -> str:
    return (f"cannot freeze '{name}': "
            + "; ".join(held_sentence(finding) for finding in held))


def repair(name: str, held: list[DraftFinding]) -> str:
    freeze_again = vocabulary.authoring(f"experiment freeze {name}")
    return ("; and ".join(choices(name, finding) for finding in held)
            + f". Then {freeze_again}. Freezing with --force instead records in "
            "the frozen study, permanently, that this check was skipped")


def verify_advisory(name: str, finding: DraftFinding) -> str:
    """What ``verify`` says of a held condition in a draft."""
    return (held_sentence(finding) + f". Freeze refuses it (gate '{GATE}'): "
            + choices(name, finding))


def unchecked_advisory(name: str, finding: DraftFinding) -> str:
    """What ``verify`` and freeze say of a condition whose sweep run is not
    in this workspace."""
    run = f"sweep run '{finding.sweep_run}'" if finding.sweep_run else "a sweep run it does not name"
    return (f"condition '{finding.condition}' is a sweep's recommendation for "
            f"'{finding.concept}' ({_cell(finding.layer, finding.alpha)}) from {run}, "
            "whose recorded settings (its experiment.json) are not in this "
            "workspace's runs/ folder, so whether that sweep's grid was scored "
            "before the answer rules could not be checked. Freeze does not refuse "
            "it for this. To check, bring the sweep's results into runs/ and "
            "verify again; to make the choice your own, declare the cell as your "
            "own condition under the same name: "
            + declare_own(name, finding.concept, finding.layer, finding.alpha))


def not_projected_line(name: str, concept: str, layer, alpha) -> str:
    """The sweep's log line for a held recommendation it did not write."""
    return (f"⚠︎ the sweep's recommendation for '{concept}' ({_cell(layer, alpha)}) "
            f"was not written into the draft as condition '{concept}-recommended': "
            "its grid was scored, in whole or in part, before the answer rules, so "
            "its winner is not used automatically (it stays in "
            "recommendations.json). To use the cell, promote it by hand with your "
            f"reason ({promote_by_hand(name, concept, layer, alpha)}) or declare it "
            f"as your own condition ({declare_own(name, concept, layer, alpha)}); "
            f"or sweep again on this engine ({vocabulary.study_verb('sweep', name)})")


def removed_line(condition: str, concept: str) -> str:
    """The sweep's log line for an earlier projection it removed."""
    return (f"⚠︎ removed condition '{condition}' from the draft: an earlier sweep "
            f"wrote it, and this sweep's recommendation for '{concept}' is held back "
            "by the answer rules, so the earlier winner would otherwise stay "
            "selected without anyone choosing it")


def kept_line(condition: str) -> str:
    """The sweep's log line for a condition of the projected name that a
    person declared."""
    return (f"condition '{condition}' in the draft carries no sweep selection (a "
            "person declared it), so it is left as it is")


#: ``verify``'s advisory codes (cross-engine vocabulary ``ADVISORY_CODES`` /
#: ``CLIAdvisory``).
HELD_ADVISORY = "sweepRecommendationHeld"
UNCHECKED_ADVISORY = "sweepScoringUnchecked"


def verify_advisories(name: str, d: dict, root) -> list[tuple[str, str]]:
    """``(code, note)`` for each finding in a draft, as ``verify`` says them:
    never a refusal there (freeze is where a held condition is refused)."""
    out: list[tuple[str, str]] = []
    for finding in draft_findings(d, root):
        if finding.outcome == HELD:
            out.append((HELD_ADVISORY, verify_advisory(name, finding)))
        else:
            out.append((UNCHECKED_ADVISORY, unchecked_advisory(name, finding)))
    return out
