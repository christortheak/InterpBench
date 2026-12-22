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
  judgment in ``sweep_evidence``): a held result is not written, and nothing
  else in the draft changes;
- freeze's ``selectionEvidence`` gate, and ``verify``'s advisory, for a draft
  that already holds such a condition (written by an engine from before this
  rule, or carried in from a draft another client saved).

Only a condition the study runs is asked about: in a study with agent arms,
the conditions are carried, not run. Nothing frozen, run, or recorded is
rewritten. Swift twin: ``HeldSweepConditions``.

The module also says what a finished sweep left in the draft
(:func:`draft_notes`). A sweep removes nothing it did not write: a condition
a person declared under ``<concept>-recommended`` stays, and so does an
earlier sweep's when this one selected no cell or its result is held back.
Only an earlier sweep's own projection is replaced, by a winner that may be
used, and the run records which one it replaced (:func:`record_replaced`).
Swift twin of that part: ``SweepDraftNotes``.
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
#: The sweep has more than one accepted judgment and they disagree
#: (``judgment_evidence.ConflictingJudgments``).
CONFLICTING = "conflicting"
#: The outcomes freeze refuses.
REFUSED = (HELD, CONFLICTING)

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
    back (:data:`HELD`, or :data:`CONFLICTING` with the ``conflict``) or
    cannot be checked (:data:`UNCHECKED`)."""
    condition: str
    concept: str
    layer: object
    alpha: object
    sweep_run: str | None
    outcome: str
    conflict: object = None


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


def standing_condition(d, condition: str) -> dict | None:
    """The condition named ``condition`` in the manifest ``d``, or None."""
    return next((c for c in (d.get("conditions") if isinstance(d, dict) else None) or []
                 if isinstance(c, dict) and c.get("name") == condition), None)


def record_replaced(run_directory: str, sweep_run: str, conditions: list) -> None:
    """Record, in ``run_directory`` while that run is still being written, the
    earlier sweeps' projections ``conditions`` that the sweep ``sweep_run`` is
    about to replace with its own: each one's name, the sweep it came from,
    and a hash of its content. Written BEFORE the draft changes, so a crash
    between the two leaves an unfinished run naming a change that did not
    happen (never a finished one that hides it), and never into a run that is
    complete. Merged with what the folder already records, so a sweep
    continued after a crash loses no entry. The epoch guard reads it
    (``run_epoch.replaced_conditions``), so promoting from this run is not
    refused for a change the run itself made. A condition with no selection,
    or one this sweep wrote, is not recorded."""
    from . import run_epoch
    entries = []
    for condition in conditions:
        earlier = (condition.get("selection") or {}).get("sweepRun")
        digest = run_epoch.condition_sha256(condition)
        if not isinstance(earlier, str) or earlier == sweep_run or digest is None:
            continue
        entries.append({"condition": str(condition.get("name")),
                        "sweepRun": earlier, "conditionSha256": digest})
    if not entries:
        return
    path = os.path.join(run_directory, run_epoch.REPLACED_FILE)
    listed = (_read_object(path) or {}).get("replaced")
    known = [e for e in listed if isinstance(e, dict)] if isinstance(listed, list) else []
    known += [e for e in entries if e not in known]
    document = {
        "about": ("Earlier sweeps' recommended conditions that this sweep replaced "
                  "in the draft with its own recommendation for the same concept."),
        "sweepRun": sweep_run,
        "replaced": known}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def recorded_predecessors(run_directory: str, sweep_run: str, names) -> dict:
    """What a completed judgment of ``sweep_run`` may still change in the
    draft, for each condition in ``names``: read from the judgment's own
    folder, where it was settled before the judgment was sealed. The folder's
    ``experiment.json`` is the draft as the judgment found it. A name nothing
    stood under maps to None (write it only where still nothing stands); a
    name an earlier sweep's projection stood under maps to the content hash
    the run recorded for it (:func:`record_replaced`). Any other name is left
    out, and is never written."""
    from . import run_epoch
    found = _read_object(os.path.join(run_directory, "experiment.json"))
    if found is None:
        return {}
    recorded = run_epoch.sealed_replaced(
        run_directory, _read_object(os.path.join(run_directory, "judgment-source.json")),
        sweep_run)
    out: dict = {}
    for name in names:
        standing = standing_condition(found, name)
        if standing is None:
            out[name] = None
        elif run_epoch.replaced_match(standing, recorded):
            out[name] = run_epoch.condition_sha256(standing)
    return out


def _draft_reasons(d) -> bool:
    """Whether a draft declares reasoning, by the reading the decision gives a
    run's snapshot (``prompt_render.read_reasoning_effort``)."""
    from . import prompt_render
    return (isinstance(d, dict)
            and prompt_render.read_reasoning_effort(d) != prompt_render.REASONING_OFF)


def _completed_block(selection: dict, concept: str, snapshot: dict, root) -> dict:
    """The block that decides a deferred sweep's condition: that of the
    judgment run that completed the sweep, chosen and verified as promotion
    chooses it (``promote.completed_judgment``, for the study the sweep run's
    ``snapshot`` names), else the condition's own ``selection``. Swift twin:
    in ``HeldSweepConditions.conditionOutcome``."""
    from . import promote
    study = snapshot.get("name")
    if isinstance(study, str) and study:
        try:
            completed = promote.completed_judgment(
                study, concept, selection["sweepRun"], root)
        except promote.PromoteError:  # one that does not verify decides nothing
            completed = None
        if completed is not None and isinstance(completed[1], dict):
            return completed[1]
    return selection


def judgment_conflict(selection: dict, concept: str, root):
    """The ``judgment_evidence.ConflictingJudgments`` of the deferred sweep a
    condition's ``selection`` rests on, for the study the sweep run's snapshot
    names, or None. Swift twin: ``HeldSweepConditions.judgmentConflict``."""
    from . import judgment_evidence, promote
    run_block, snapshot, _ = promote.sweep_run_answer_inputs(selection, concept, root)
    study = (snapshot or {}).get("name")
    if isinstance(run_block, dict) or not isinstance(study, str) or not study:
        return None
    try:
        judgment_evidence.find_judgment_run(study, selection["sweepRun"], root)
    except judgment_evidence.ConflictingJudgments as conflict:
        return conflict
    except ValueError:  # one that does not verify decides nothing here
        return None
    return None


def condition_outcome(selection: dict, concept: str, root, draft=None) -> str | None:
    """:data:`CONFLICTING`, :data:`HELD`, :data:`UNCHECKED`, or None (nothing
    to say) for one condition's ``selection`` block.

    A sweep whose accepted judgments disagree has no recommendation, whatever
    the draft's own block says: that is asked first.

    The same decision promotion makes. A marker on the block itself (or on
    the sweep run's own entry) holds it wherever the run is. Otherwise the
    sweep run's own entry, snapshot, and engine decide, as they do for
    promotion; where the run's snapshot cannot be read from this workspace (a
    Mac workspace whose sweep ran on a cluster), a block that counted its
    answers (``devAnswers``) needs no snapshot, and any other is unchecked,
    unless ``draft`` (the manifest holding the condition) declares no
    reasoning: a study that does not reason was never scored on answers, so
    there is nothing to check."""
    from . import promote
    if judgment_conflict(selection, concept, root) is not None:
        return CONFLICTING
    run_block, snapshot, substrate = promote.sweep_run_answer_inputs(selection, concept, root)
    marked = promote.answer_rules_decision(selection, None, None)["scoredBefore"] or (
        isinstance(run_block, dict)
        and promote.answer_rules_decision(run_block, None, None)["scoredBefore"])
    if marked:
        return HELD
    if snapshot is None:
        counted = "devAnswers" in selection or (
            isinstance(run_block, dict) and "devAnswers" in run_block)
        if counted or (draft is not None and not _draft_reasons(draft)):
            return None
        return UNCHECKED
    block = run_block if isinstance(run_block, dict) else _completed_block(
        selection, concept, snapshot, root)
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
        outcome = condition_outcome(selection, concept, root, d)
        if outcome is None:
            continue
        run = selection.get("sweepRun")
        findings.append(DraftFinding(
            condition=str(condition["name"]), concept=concept, layer=layer,
            alpha=alpha, sweep_run=run if isinstance(run, str) and run else None,
            outcome=outcome, conflict=judgment_conflict(selection, concept, root)
            if outcome == CONFLICTING else None))
    return findings


# --- what is said ----------------------------------------------------------------


def _alpha(alpha) -> str:
    return f"{alpha:g}" if isinstance(alpha, (int, float)) else "?"


def command_alpha(alpha) -> str:
    """Alpha as a command carries it: the shortest text that reads back as
    the same number (``repr`` of the float; Swift's ``description`` of a
    ``Double`` is the same text), so a re-declared or promoted cell is the
    sweep's cell, never one rounded to six digits."""
    return repr(float(alpha)) if _number(alpha) is not None else "<alpha>"


def _command_cell(layer, alpha) -> str:
    return (f"{layer if _number(layer) is not None else '<layer>'}:"
            f"{command_alpha(alpha)}")


def _cell(layer, alpha) -> str:
    return f"L{layer if layer is not None else '?'} α{_alpha(alpha)}"


def declare_own(name: str, concept: str, layer, alpha) -> str:
    """Declaring the cell as the researcher's own condition, under the
    projected name: the declaration replaces the sweep's condition and drops
    its selection block."""
    return vocabulary.authoring(
        f"experiment declare-condition {name} {concept}-recommended --slots "
        f"{concept}:{_command_cell(layer, alpha)} --alpha-units norm")


def promote_by_hand(name: str, concept: str, layer, alpha,
                    sweep_run: str | None = None) -> str:
    """Promoting the cell to an agent by hand, with a reason. The engine that
    holds the sweep's run does this; the Mac's own command line does it for
    its own runs.

    With no run named, promotion takes its evidence from the draft's
    ``<concept>-recommended`` condition: right for a condition that is itself
    the held recommendation (:func:`choices`). Where the draft may hold
    another sweep's, ``sweep_run`` names the run, so the agent's record cites
    the sweep the cell came from; only the engine's command takes a run."""
    on_mac = vocabulary.surface() == vocabulary.MAC and sweep_run is None
    program = vocabulary.MAC_PROGRAM if on_mac else vocabulary.ENGINE_PROGRAM
    command = (f'{program} experiment promote {name} {concept} '
               + (f'--sweep-run {sweep_run} ' if sweep_run is not None else '')
               + f'--cell {_command_cell(layer, alpha)} '
               f'--reason "{REASON_PLACEHOLDER}"')
    if vocabulary.surface() != vocabulary.ENGINE and not on_mac:
        return f"on the engine that holds the sweep's run: {command}"
    return command


def sweep_again(name: str) -> str:
    """Sweeping the draft again, as the reader can do it. The engine and the
    Mac sweep a draft themselves; the cross-platform client sends a runner
    only a draft's extract and validate (``client_cli.DRAFT_STUDY_VERBS``), so
    there the sweep is the engine's."""
    if vocabulary.is_client():
        return (f"on the engine that holds the sweep's run: "
                f"{vocabulary.ENGINE_PROGRAM} experiment sweep {name}")
    return vocabulary.study_verb("sweep", name)


def _for_each(cells: list, command) -> str:
    """``command(layer, alpha)`` for each cell, saying which where there are
    several."""
    if len(cells) == 1:
        return command(*cells[0])
    return ", or ".join(f"for {_cell(layer, alpha)}: {command(layer, alpha)}"
                        for layer, alpha in cells)


def conflict_choices(name: str, concept: str, conflict, root, *,
                     sweep_run: str | None = None, promoting: bool = True) -> str:
    """The ways to settle by hand what disagreeing judgments do not:
    ``sweep_run`` as :func:`promote_by_hand` takes it; ``promoting`` is false
    where a promotion would be refused. A study that is no longer a draft takes
    no condition."""
    cells = conflict.cells(concept) or [(None, None)]
    ways = []
    if promoting:
        ways.append("promote it to an agent by hand, with your reason: "
                    + _for_each(cells, lambda layer, alpha: promote_by_hand(
                        name, concept, layer, alpha, sweep_run)))
    if is_draft(name, root):
        ways.append("declare it as your own condition: "
                    + _for_each(cells, lambda layer, alpha: declare_own(
                        name, concept, layer, alpha)))
    ways.append("sweep again, and judge the new run: " + sweep_again(name))
    return (f"choose the cell for '{concept}' yourself: "
            + "; or ".join(f"({letter}) {way}" for letter, way in zip("abc", ways)))


def is_draft(name: str, root) -> bool:
    """Whether the study still takes a condition; a study that cannot be read
    is not said to be frozen."""
    from . import experiment_store
    try:
        return (experiment_store.load_raw(name, root).get("status") or "draft") == "draft"
    except (OSError, ValueError, RuntimeError):
        return True


def held_sentence(finding: DraftFinding) -> str:
    run = f", sweep run '{finding.sweep_run}'" if finding.sweep_run else ""
    if finding.conflict is not None:
        return (f"condition '{finding.condition}' is a sweep's recommendation for "
                f"'{finding.concept}' ({_cell(finding.layer, finding.alpha)}{run}), and "
                + finding.conflict.sentence("that sweep")
                + ", so its winner is not used automatically")
    return (f"condition '{finding.condition}' is a sweep's recommendation for "
            f"'{finding.concept}' ({_cell(finding.layer, finding.alpha)}{run}), and "
            "that sweep's grid was scored, in whole or in part, before the answer "
            "rules: its judge scores and battery accuracies were earned on whole "
            "replies, so its winner is not used automatically")


def choices(name: str, finding: DraftFinding) -> str:
    """The three ways forward for one held condition."""
    if finding.conflict is not None:
        cells = [(finding.layer, finding.alpha)]
        cells += [c for c in finding.conflict.cells(finding.concept) if c not in cells]
        return (f"for condition '{finding.condition}', choose one: (a) declare the cell "
                "you choose as your own condition under the same name, which replaces the "
                "sweep's condition and its selection: "
                + _for_each(cells, lambda layer, alpha: declare_own(
                    name, finding.concept, layer, alpha))
                + "; (b) promote the cell you choose to an agent by hand, with your "
                "reason, and run the agent: "
                + _for_each(cells, lambda layer, alpha: promote_by_hand(
                    name, finding.concept, layer, alpha))
                + "; or (c) sweep again, and judge the new run: " + sweep_again(name))
    return (f"for condition '{finding.condition}', choose one: (a) declare the "
            "cell as your own condition under the same name, which replaces the "
            "sweep's condition and its selection: "
            + declare_own(name, finding.concept, finding.layer, finding.alpha)
            + "; (b) promote the cell to an agent by hand, with your reason, and "
            "run the agent: "
            + promote_by_hand(name, finding.concept, finding.layer, finding.alpha)
            + "; or (c) sweep again, so the recommendation is scored wholly on "
            "answers: " + sweep_again(name))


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


def run_advisories(d: dict, root) -> list[str]:
    """What a run of the DRAFT ``d`` says of a condition whose sweep has
    judgments that disagree. The run goes ahead: a draft's is exploratory.
    Never raises. Swift twin: ``HeldSweepConditions.runAdvisories``."""
    try:
        name = str(d.get("name") or "?")
        return [held_sentence(finding) + ". This draft's run goes ahead with it, as "
                f"exploration; freeze refuses it (gate '{GATE}'): " + choices(name, finding)
                for finding in draft_findings(d, root) if finding.outcome == CONFLICTING]
    except Exception:  # noqa: BLE001 — a note never stops a run
        return []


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


def not_projected_line(name: str, concept: str, layer, alpha, sweep_run: str,
                       promotable: bool) -> str:
    """The sweep's log line for a held recommendation it did not write.
    ``promotable``: :func:`promotable`; where promoting would be refused, the
    line says why and offers the choices that work."""
    declare = declare_own(name, concept, layer, alpha)
    again = f"or sweep again ({sweep_again(name)})"
    if promotable:
        use = ("To use the cell, promote it by hand with your reason "
               f"({promote_by_hand(name, concept, layer, alpha, sweep_run)}) or "
               f"declare it as your own condition ({declare}); {again}")
    else:
        use = (f"To use the cell, declare it as your own condition ({declare}), {again}. "
               f"Promoting it from sweep run '{sweep_run}' would be refused: the "
               "draft as it is now does not match the study that sweep ran on (a "
               "condition or a setting has changed since, or the match cannot be "
               "checked)")
    return (f"⚠︎ the sweep's recommendation for '{concept}' ({_cell(layer, alpha)}) "
            f"was not written into the draft as condition '{concept}-recommended': "
            "its grid was scored, in whole or in part, before the answer rules, so "
            "its winner is not used automatically (it stays in "
            f"recommendations.json). {use}")


def kept_line(condition: str) -> str:
    """The sweep's log line for a condition of the projected name that a
    person declared."""
    return (f"condition '{condition}' in the draft carries no sweep selection (a "
            "person declared it), so it is left as it is")


def promote_winner(name: str, concept: str, sweep_run: str) -> str:
    """Promoting a sweep's winner by the criterion. The engine that holds the
    sweep's run does this; the Mac's own command line reads its newest sweep."""
    if vocabulary.surface() == vocabulary.MAC:
        return f"{vocabulary.MAC_PROGRAM} experiment promote {name} {concept}"
    command = (f"{vocabulary.ENGINE_PROGRAM} experiment promote {name} {concept} "
               f"--sweep-run {sweep_run}")
    if vocabulary.is_client():
        return f"on the engine that holds the sweep's run: {command}"
    return command


def _take_winner(name: str, concept: str, layer, alpha, sweep_run: str,
                 promotable: bool) -> str:
    return ("To take the winner instead, declare its cell under the same name ("
            + declare_own(name, concept, layer, alpha) + ")"
            + (" or promote it to an agent ("
               + promote_winner(name, concept, sweep_run) + ")" if promotable else ""))


def promotable(name: str, run_directory: str, root) -> bool:
    """Whether promoting from this sweep would pass the epoch guard with the
    draft as it is now. Promoting is offered only then: a draft that changed
    while the sweep ran, or since, is refused."""
    from . import run_epoch
    from .manifest import Manifest
    try:
        live = Manifest.load(name, root)
        return run_epoch.epoch_refusal(
            "promote", name, live.content_hash(), run_directory,
            allow_unverified=False, live_manifest=live)[0] is None
    except Exception:  # noqa: BLE001 — a note never fails a finished sweep
        return False


def _standing_cell(condition: dict, concept: str) -> str:
    slot = next((s for s in condition.get("slots") or []
                 if isinstance(s, dict) and s.get("concept") == concept), {})
    return _cell(_number(slot.get("layer")), _number(slot.get("alpha")))


def own_condition_kept(name: str, concept: str, layer, alpha, sweep_run: str,
                       standing: dict, promotable: bool) -> str:
    """A winner the draft did not take, because a person declared a condition
    under its name. ``promotable``: :func:`promotable`."""
    return (f"⚠︎ the draft kept your own condition '{concept}-recommended' "
            f"({_standing_cell(standing, concept)}), which a person declared. This "
            f"sweep's winner for '{concept}' is {_cell(layer, alpha)}; it is recorded "
            "in recommendations.json and was not written into the draft. "
            + _take_winner(name, concept, layer, alpha, sweep_run, promotable))


def no_replacement_record(name: str, concept: str, layer, alpha, sweep_run: str,
                          standing: dict, promotable: bool) -> str:
    """A completed judgment's winner that the draft did not take although it
    still holds what the judgment found: the judgment recorded no replacement
    of it (one an older engine completed never does), so nothing says the
    judgment may write over it."""
    run = (standing.get("selection") or {}).get("sweepRun")
    return (f"⚠︎ condition '{concept}-recommended' is left as it is: the draft still "
            f"holds {_standing_cell(standing, concept)}"
            + (f" from sweep run '{run}'" if isinstance(run, str) else "")
            + ", as it did when this sweep was judged, but that judgment has no "
            "usable record that it was to replace it (a judgment completed by an "
            f"older engine has none). This sweep's winner for '{concept}' is "
            f"{_cell(layer, alpha)}, recorded in recommendations.json. "
            + _take_winner(name, concept, layer, alpha, sweep_run, promotable))


def changed_since_judged(name: str, concept: str, layer, alpha, sweep_run: str,
                         standing: dict | None, promotable: bool) -> str:
    """A completed judgment's winner that the draft did not take, because the
    draft changed after the sweep was judged."""
    if standing is None:
        now = "no longer holds a condition of that name"
    else:
        run = (standing.get("selection") or {}).get("sweepRun")
        now = (f"now holds {_standing_cell(standing, concept)}"
               + (f" from sweep run '{run}'" if isinstance(run, str) else ""))
    return (f"⚠︎ condition '{concept}-recommended' is left as it is: the draft {now}, "
            f"which is not what this sweep's judgment found. Its winner for "
            f"'{concept}' is {_cell(layer, alpha)}, recorded in recommendations.json. "
            + _take_winner(name, concept, layer, alpha, sweep_run, promotable))


def not_yet_written(name: str, concept: str, layer, alpha, sweep_run: str) -> str:
    """A completed judgment's winner that the draft could still take, but does
    not hold: writing the draft failed after the judgment was sealed."""
    return (f"⚠︎ this sweep's winner for '{concept}', {_cell(layer, alpha)}, is judged "
            "and recorded in recommendations.json, but is not in the draft yet. To write "
            "it, complete the same judgment again; nothing is judged twice: "
            f"steerlab-server experiment complete-sweep-judgment {name} "
            f"--awaiting-run {sweep_run} --judgments <reviewed-file>")


def earlier_choice_stands(concept: str, standing: dict, sweep_run: str,
                          held: bool, conflicting: bool = False) -> str:
    """This sweep gave the draft nothing for ``concept``, and another sweep's
    recommendation is still there."""
    other = (standing.get("selection") or {}).get("sweepRun")
    which = "an earlier" if str(other) < sweep_run else "a later"
    why = ("its accepted judgments disagree" if conflicting
           else "its recommendation is held back by the answer rules" if held
           else "it selected no cell")
    return (f"⚠︎ sweep run '{sweep_run}' gave the draft nothing for '{concept}' "
            f"({why}), so condition '{concept}-recommended' "
            f"({_standing_cell(standing, concept)}) from {which} sweep, run "
            f"'{other}', is still in the draft, and is still the choice a freeze "
            "would use")


#: How the string a deferred sweep leaves in place of a recommendation begins:
#: nothing is decided yet, so nothing is said of the draft.
AWAITING = "awaiting judgment"


def projected_condition(concept: str, block: dict) -> dict:
    """The condition a sweep's recommendation ``block`` is written as."""
    cell = block.get("winningCell") or {}
    return {"name": f"{concept}-recommended",
            "slots": [{"concept": concept, "layer": cell.get("layer"),
                       "alpha": cell.get("alpha")}],
            "bandWidth": 1, "alphaInNormUnits": True, "selection": block}


def _holds(standing: dict | None, condition: dict) -> bool:
    from . import experiment_store, run_epoch
    return standing is not None and run_epoch.condition_sha256(standing) \
        == run_epoch.condition_sha256(experiment_store.condition_entry(condition))


def _executed_conditions(d: dict) -> set:
    from .manifest import Manifest, effective_conditions
    try:
        return {c.name for c in effective_conditions(Manifest.from_dict(d))}
    except Exception:  # a draft that does not load is refused by verify
        return set()


def draft_notes(name: str, recommendations, sweep_run: str, root,
                unwritten: dict | None = None,
                judged_in: str | None = None) -> list[str]:
    """What a finished sweep left standing in the draft in place of its own
    result, one sentence per concept, read from the draft as it is now. Empty
    when every winner is in the draft, when there is nothing standing, and for
    a study that is not a draft. ``unwritten`` is what a completed judgment
    may still write (:func:`recorded_predecessors`): where the draft still
    holds that, the winner is waiting to be written. ``judged_in`` is that
    judgment's folder, whose ``experiment.json`` is the draft as it was
    judged. Swift twin: ``SweepDraftNotes.notes``."""
    from . import experiment_store, paths, run_epoch
    try:
        d = experiment_store.load_raw(name, root)
    except (OSError, ValueError, RuntimeError):  # a note never fails a finished sweep
        return []
    if (d.get("status") or "draft") != "draft" or not isinstance(recommendations, dict):
        return []
    executed = _executed_conditions(d)
    run_directory = os.path.join(paths.runs_directory(root), sweep_run)
    judged = _read_object(os.path.join(judged_in, "experiment.json")) if judged_in else None
    notes: list[str] = []
    for concept, block in sorted(recommendations.items()):
        standing = standing_condition(d, f"{concept}-recommended")
        cell = block.get("winningCell") if isinstance(block, dict) else None
        won = isinstance(cell, dict)
        held = won and projection_held(block, run_directory)
        selection = standing.get("selection") if standing is not None else None
        if won and not held:
            layer, alpha = cell.get("layer"), cell.get("alpha")
            if standing is not None and not isinstance(selection, dict):
                notes.append(own_condition_kept(
                    name, concept, layer, alpha, sweep_run, standing,
                    promotable(name, run_directory, root)))
            elif _holds(standing, projected_condition(concept, block)):
                pass
            elif unwritten and f"{concept}-recommended" in unwritten \
                    and unwritten[f"{concept}-recommended"] \
                    == run_epoch.condition_sha256(standing):
                notes.append(not_yet_written(name, concept, layer, alpha, sweep_run))
            else:
                before = standing_condition(judged, f"{concept}-recommended")
                unchanged = (standing is not None and before is not None
                             and run_epoch.condition_sha256(standing)
                             == run_epoch.condition_sha256(before))
                say = no_replacement_record if unchanged else changed_since_judged
                notes.append(say(
                    name, concept, layer, alpha, sweep_run, standing,
                    promotable(name, run_directory, root)))
            continue
        if isinstance(block, str) and block.startswith(AWAITING):
            continue
        if held and standing is not None and not isinstance(selection, dict):
            notes.append(kept_line(standing["name"]))
        if isinstance(selection, dict) and selection.get("sweepRun") != sweep_run \
                and standing["name"] in executed:
            notes.append(earlier_choice_stands(concept, standing, sweep_run, held))
    return notes


def _later_decision(name: str, concept: str, sweep_run: str, root):
    """``(run, held, conflicting)`` for the newest sweep of study ``name``
    after ``sweep_run`` that decided ``concept``, when it gave the draft
    nothing (it selected no cell, its result is held back, or its accepted
    judgments disagree); else None."""
    from . import judgment_evidence, paths, run_epoch
    runs_root = paths.runs_directory(root)
    try:
        entries = sorted(os.listdir(runs_root), reverse=True)
    except OSError:
        return None
    for run in entries:
        if run <= sweep_run:
            return None
        directory = os.path.join(runs_root, run)
        if "-sweep" not in run or not run_epoch.is_sweep_run(directory):
            continue
        snapshot, _ = run_snapshot_and_substrate(directory)
        if (snapshot or {}).get("name") != name:
            continue
        entry = (_read_object(os.path.join(directory, "recommendations.json"))
                 or {}).get(concept)
        if isinstance(entry, str) and entry.startswith(AWAITING):
            try:
                judged = judgment_evidence.find_judgment_run(name, run, root)
            except judgment_evidence.ConflictingJudgments:
                return run, False, True
            except ValueError:  # an unverified judgment decides nothing
                judged = None
            entry = (_read_object(os.path.join(judged[0], "recommendations.json"))
                     or {}).get(concept) if judged else None
        if isinstance(entry, str):
            return run, False, False
        if isinstance(entry, dict):
            return (run, True, False) if projection_held(entry, directory) else None
    return None


def earlier_choice_advisories(d: dict, root) -> list[str]:
    """What the freeze review says of a draft that still runs an earlier
    sweep's recommendation after a later sweep of the same concept gave the
    draft nothing. Never a refusal. Swift twin:
    ``SweepDraftNotes.earlierChoiceAdvisories``."""
    if not isinstance(d, dict) or (d.get("status") or "draft") != "draft":
        return []
    executed = _executed_conditions(d)
    out: list[str] = []
    for condition in d.get("conditions") or []:
        if not isinstance(condition, dict) or condition.get("name") not in executed:
            continue
        selection = condition.get("selection")
        run = selection.get("sweepRun") if isinstance(selection, dict) else None
        if not isinstance(run, str) or not run:
            continue
        concept, _, _ = _condition_cell(condition, selection)
        if condition["name"] != f"{concept}-recommended":
            continue
        later = _later_decision(str(d.get("name")), concept, run, root)
        if later is not None:
            out.append(earlier_choice_stands(concept, condition, *later))
    return out


#: ``verify``'s advisory codes (cross-engine vocabulary ``ADVISORY_CODES`` /
#: ``CLIAdvisory``).
HELD_ADVISORY = "sweepRecommendationHeld"
UNCHECKED_ADVISORY = "sweepScoringUnchecked"


def verify_advisories(name: str, d: dict, root) -> list[tuple[str, str]]:
    """``(code, note)`` for each finding in a draft, as ``verify`` says them:
    never a refusal there (freeze is where a held condition is refused)."""
    out: list[tuple[str, str]] = []
    for finding in draft_findings(d, root):
        if finding.outcome in REFUSED:
            out.append((HELD_ADVISORY, verify_advisory(name, finding)))
        else:
            out.append((UNCHECKED_ADVISORY, unchecked_advisory(name, finding)))
    return out
