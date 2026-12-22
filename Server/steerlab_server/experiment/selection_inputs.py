"""Are the files a sweep's selection was scored on still the study's?

A draft pins its development prompts and its capability battery only when it is
frozen, and pins whatever the files hold then. A file edited after the sweep
finished would leave the frozen study naming one battery and the winner of
another. One comparison (:func:`compare`) holds what the selection was scored
on to what the draft would be frozen with, for every consumer:

- promotion by the criterion refuses on :data:`DIFFERENT` (``promote._mint``);
- promotion by hand goes ahead without the sweep's scores, and the agent's
  certificate says why (:data:`CERTIFICATE_KEY`);
- freeze's ``selectionEvidence`` gate refuses a draft condition that rests on
  such a selection, and ``verify`` says that it will
  (:mod:`recipe_since_sweep`, which merges this with its own finding).

The sweep's result stays true of the files it ran on: nothing here is asked
when a sweep ends or is adopted, and no recorded evidence changes. What was not
recorded (a sweep of an earlier build, or one whose run is not in this
workspace) is refused by nothing. A frozen study is never decided again.

Swift twin: ``SelectionInputs``; shared cases:
``Tests/Fixtures/cross-engine/selection-inputs.json``.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
from dataclasses import dataclass

from . import command_vocabulary as vocabulary

SAME = "same"
DIFFERENT = "different"
NOT_RECORDED = "notRecorded"

#: The certificate field (cross-engine): one plain sentence.
CERTIFICATE_KEY = "inputsChangedSinceSweep"

#: What a person writes in place of the reason a promotion by hand asks for.
REASON_PLACEHOLDER = "<why this strength, given the files changed>"

#: By its digest key: the ``set-sweep-grid`` flag that names the study's file.
#: The kinds of input themselves are the ones freeze pins
#: (``manifest.sweep_input_pin_surface``).
FLAGS = {"devPromptsHash": "--dev-prompts", "batteryHash": "--battery"}

#: What a per-concept scoring file is called in a sentence.
SCORING_WORDS = "scoring file"


@dataclass(frozen=True)
class Change:
    """One input that is another file now. ``then`` or ``now`` is None where a
    scoring file did not exist; ``file_then`` is None where the sweep's record
    of the path is not here."""
    words: str
    file: str | None
    now: str | None
    file_then: str | None
    then: str | None
    #: The ``set-sweep-grid`` flag that names the study's file again, where
    #: putting the original bytes back is not enough (another path, or a hash
    #: the draft pins).
    flag: str | None = None
    #: The same for choice prompts, which the sweep's selection names: the
    #: ``(mac, client)`` command, or words where neither has one.
    selection_step: tuple[str, str] | str | None = None


@dataclass(frozen=True)
class Comparison:
    outcome: str
    changes: tuple[Change, ...] = ()
    #: The names of the inputs the sweep does not record.
    unrecorded: tuple[str, ...] = ()


def _text(value):
    return value if isinstance(value, str) and value else None


def _file_hash(file: str, root) -> str | None:
    """The digest freeze would pin for ``file``, or None where it is not there
    (freeze itself refuses that)."""
    from . import paths
    try:
        with open(paths.resolve(file, root), "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except (OSError, ValueError):
        return None


def live_scoring(d: dict, concept: str, root) -> dict:
    """What ``concept`` would be scored with today, in the shape a sweep
    records under ``sweepInputs.scoring[concept]``
    (``sweep_inputs.live_scoring``): a flat object whose ``…Hash`` keys pair
    with ``…File`` keys, a null hash meaning no such file. Only the files that
    decide the study's objective are here (``sweep_inputs.SCORING``): every
    sweep reports marker densities, and an edit to a marker file cannot change
    the winner of a sweep that selects by a judge. A recorded key that is not
    in this answer is not compared."""
    from . import sweep_inputs
    block = d.get("sweep") if isinstance(d.get("sweep"), dict) else {}
    objective = (block.get("selection") or {}).get("objective") \
        if isinstance(block.get("selection"), dict) else None
    metric = (objective.get("metric") if isinstance(objective, dict) else None) \
        or "markerDensity"
    try:
        found = sweep_inputs.live_scoring(d, concept, root)
    except (OSError, ValueError):
        return {}
    deciding = {key for _, decides, hash_key, file_key, _ in sweep_inputs.SCORING
                if decides == metric for key in (hash_key, file_key)}
    return {key: value for key, value in found.items() if key in deciding}


def _record(run_directory: str, spec: dict, concept: str) -> dict:
    """The ``sweepInputs`` record ``concept``'s rows were scored under: the one
    written when the run started, replaced by any a resume journaled before
    the first row. Every cell shares the baseline of the development prompts
    and the battery, so for those it is the first row of any concept; for the
    concept's own scoring files it is the concept's own first row, its
    baseline included, as ``sweep_inputs.history`` counts them. A hash the
    sweep's own study pinned was enforced, and so is a record too."""
    from . import sweep_baseline, sweep_evidence, sweep_inputs
    notes = sweep_baseline._object(os.path.join(run_directory, "config.json")).get("notes")
    found = notes.get(sweep_inputs.RECORD_KEY) if isinstance(notes, dict) else None
    record = {**spec, **{k: v for k, v in found.items() if v is not None}} \
        if isinstance(found, dict) else dict(spec)
    scored = False
    for entry in sweep_baseline._lines(sweep_evidence.sweep_progress_path(run_directory)):
        if entry.get("kind") == "row":
            scored, row = True, entry.get("row")
            if isinstance(row, dict) and row.get("concept") == concept:
                break
        elif entry.get("kind") == sweep_inputs.RECORD_KEY:
            if not scored:
                record.update({k: v for k, v in entry.items() if v is not None})
            record[sweep_inputs.SCORING_KEY] = entry.get(sweep_inputs.SCORING_KEY)
    return record


def _scored_on(sweep_run, selection: dict, root, concept: str) -> dict:
    """What the selection was scored on. The development prompts are on the
    selection block itself, wherever the run is."""
    from . import paths, sweep_baseline
    record: dict = {}
    if isinstance(sweep_run, str) and sweep_run not in ("", ".", "..") \
            and os.path.basename(sweep_run) == sweep_run:
        run_directory = os.path.join(paths.runs_directory(root), sweep_run)
        snapshot = sweep_baseline._object(os.path.join(run_directory, "experiment.json"))
        spec = snapshot.get("sweep")
        record = _record(run_directory, spec if isinstance(spec, dict) else {}, concept)
    own = _text(selection.get("devPromptsHash"))
    return {**record, "devPromptsHash": own} if own else record


def _name_choices_again(d: dict, concept: str, recorded: dict, file: str,
                        changes: list[Change]) -> tuple[str, str] | str:
    """How the draft ``d`` comes to name choice prompts ``file`` again, as the
    swept study did: one file for the whole study, or one for each concept,
    which no flag writes. The cross-platform client has no verb for the rule:
    it writes the sweep block whole, so the block holds what the
    ``set-sweep-grid`` step printed before it (``changes``) will have set."""
    from .manifest import sweep_choice_pin_entries
    if any(owner == concept for owner, *_ in sweep_choice_pin_entries(recorded)):
        return (f"name {file} for '{concept}' again under choicePromptsFiles in the "
                "study's sweep selection")
    name, block = d.get("name"), dict(d["sweep"])
    for change in changes:
        for hash_key, flag in FLAGS.items():
            if change.flag == flag:
                block.pop(hash_key, None)
                block[hash_key[:-len("Hash")] + "File"] = change.file_then or change.file
    objective = {k: v for k, v in block["selection"]["objective"].items()
                 if not k.startswith("choicePrompts")}
    sweep = {**block, "selection": {
        **block["selection"], "objective": {**objective, "choicePromptsFile": file}}}
    return vocabulary.protocol_field(
        name, f"experiment set-sweep-selection {name} --objective logprobShift "
              f"--choice-prompts {shlex.quote(file)}",
        shlex.quote("sweep=" + json.dumps(sweep, ensure_ascii=False)))


def as_saved(name: str, d: dict, root) -> dict:
    """``d`` with the sweep block its saved draft has. Freeze pins the files
    before its gates run, and that pin is not the researcher's: it is gone when
    the freeze refuses, so no repair has to undo it."""
    from . import experiment_store
    try:
        saved = experiment_store.load_raw(name, root)
    except (OSError, ValueError):
        return d
    return {**d, "sweep": saved["sweep"]} if isinstance(saved.get("sweep"), dict) else d


def compare(d: dict, concept: str, selection, root, scoring: dict | None = None
            ) -> Comparison:
    """The files ``selection`` (a sweep's block for ``concept``) was scored on
    against those the draft ``d`` would be frozen with: the hash it pins, else
    the file it names. ``scoring`` is :func:`live_scoring`'s answer unless
    given. :data:`SAME` for a study that is not a draft, and for one whose
    freeze pins no sweep file."""
    from .manifest import concept_machinery_operative, sweep_input_pin_surface
    from .sweep_inputs import INPUTS
    block = d.get("sweep")
    if (d.get("status") or "draft") != "draft" or not isinstance(block, dict) \
            or not isinstance(selection, dict) or not concept_machinery_operative(d):
        return Comparison(SAME)
    recorded = _scored_on(selection.get("sweepRun"), selection, root, concept)
    names = {key: words for _, key, _, words in INPUTS}
    changes: list[Change] = []
    unrecorded: list[str] = []
    for file_key, hash_key, default, _ in sweep_input_pin_surface():
        file, pin = _text(block.get(file_key)) or default, _text(block.get(hash_key))
        then, file_then = _text(recorded.get(hash_key)), _text(recorded.get(file_key))
        now = pin or _file_hash(file, root)
        if then is None:
            unrecorded.append(names[hash_key])
        elif now is not None and now != then:
            changes.append(Change(
                names[hash_key], file, now, file_then, then,
                FLAGS[hash_key] if pin or (file_then and file != file_then) else None))
    scored = recorded.get("scoring")
    scored = scored.get(concept) if isinstance(scored, dict) else None
    live = live_scoring(d, concept, root) if scoring is None else scoring
    for hash_key in sorted(scored if isinstance(scored, dict) else ()):
        if not hash_key.endswith("Hash") or hash_key not in live:
            continue
        file_key = hash_key[:-len("Hash")] + "File"
        then, now = _text(scored[hash_key]), _text(live[hash_key])
        file, file_then = _text(live.get(file_key)), _text(scored.get(file_key))
        if then != now:
            changes.append(Change(
                SCORING_WORDS, file, now, file_then, then,
                selection_step=_name_choices_again(
                    d, concept, recorded, file_then, changes)
                if file_key == "choicePromptsFile" and then and file_then
                and file != file_then else None))
    if changes:
        return Comparison(DIFFERENT, tuple(changes), tuple(unrecorded))
    return Comparison(NOT_RECORDED, (), tuple(unrecorded)) if unrecorded \
        else Comparison(SAME)


# --- what is said ----------------------------------------------------------------


def _version(digest: str | None) -> str:
    return f"sha256 {digest[:12]}…" if digest else "no file"


def change_words(change: Change) -> str:
    file, then = change.file, change.file_then
    if file and then and file != then:
        return (f"{change.words} (now {file}, {_version(change.now)}; in the sweep "
                f"{then}, {_version(change.then)})")
    return (f"{change.words} {file or then or ''}".rstrip()
            + f" (now {_version(change.now)}, in the sweep {_version(change.then)})")


def changed_sentence(concept: str, sweep_run: str, comparison: Comparison) -> str:
    """The certificate's sentence, and the core of every refusal."""
    return (f"what sweep run '{sweep_run}' was scored on for '{concept}' has changed "
            "since: " + ", ".join(change_words(c) for c in comparison.changes))


def restore_step(name: str, comparison: Comparison) -> str:
    """How to put the originals back: in words, for no command does it, and
    with the command that names them again where the draft names another."""
    back, gone, flags = [], [], []
    for change in comparison.changes:
        if change.then is None:
            gone.append(str(change.file))
        elif change.file_then is None and change.words != SCORING_WORDS:
            back.append(f"the {change.words} the sweep read (sha256 {change.then})")
        else:
            back.append(f"the original {change.file_then or change.file} "
                        f"(sha256 {change.then})")
        if change.flag is not None:
            flags.append(f"{change.flag} "
                         f"{shlex.quote(str(change.file_then or change.file))}")
    steps = (["restore " + " and ".join(back)] if back else []) + (
        ["remove " + " and ".join(gone) + ", which the sweep did not have"] if gone else [])
    if flags:
        steps.append("name it in the study again: " + vocabulary.authoring(
            f"experiment set-sweep-grid {name} " + " ".join(flags)))
    for step in (change.selection_step for change in comparison.changes):
        if isinstance(step, str):
            steps.append(step)
        elif step is not None:
            steps.append("name it in the sweep's selection again: "
                         + vocabulary.authoring(step))
    return ", and ".join(steps)


def promotion_refusal(concept: str, sweep_run: str, comparison: Comparison) -> str:
    return (f"promote: {changed_sentence(concept, sweep_run, comparison)}. An agent "
            "promoted by the criterion would carry that sweep's scores in a study that "
            "no longer holds the files they were earned on")


def _choose(*ways: str) -> str:
    lettered = [f"({letter}) {way}" for letter, way in zip("abc", ways)]
    return "choose one: " + "; ".join(lettered[:-1]) + "; or " + lettered[-1]


def _again(name: str, what: str) -> str:
    from . import held_sweep_conditions as held
    return f"sweep again, so {what} is made on the present files: {held.sweep_again(name)}"


def promotion_repair(name: str, concept: str, layer, alpha, comparison: Comparison,
                     sweep_run: str | None = None) -> str:
    """The ways forward. ``sweep_run`` where the promotion named one, so the
    commands name it too."""
    from . import held_sweep_conditions as held
    by_hand = held.promote_by_hand(name, concept, layer, alpha, sweep_run)
    criterion = by_hand.split(" --cell ")[0]
    return _choose(
        f"{restore_step(name, comparison)}, then promote again: {criterion}",
        _again(name, "the selection"),
        "promote the cell by hand, with your reason, and the agent carries none of the "
        "old scores: " + by_hand.replace(held.REASON_PLACEHOLDER, REASON_PLACEHOLDER))


def also_changed(name: str, comparison: Comparison | None) -> str:
    """Joined to another check's repair, one of whose ways keeps the sweep's
    scores: that way needs the original files too. Empty where they are the
    study's."""
    if comparison is None or comparison.outcome != DIFFERENT:
        return ""
    return (" (to keep the sweep's scores, also put back what they were earned on: "
            + restore_step(name, comparison) + ")")


@dataclass(frozen=True)
class DraftFinding:
    """One condition the draft runs that rests on a sweep's selection scored on
    other files (:data:`DIFFERENT`), or on files not recorded."""
    condition: str
    concept: str
    layer: object
    alpha: object
    sweep_run: str
    comparison: Comparison


def draft_findings(d: dict, root) -> list[DraftFinding]:
    """Every condition of the DRAFT ``d`` that the study runs, carries a
    sweep's ``selection`` block, and is not known to rest on the study's own
    files, in manifest order."""
    if not isinstance(d, dict) or (d.get("status") or "draft") != "draft":
        return []
    from . import held_sweep_conditions as held
    executed = held._executed_conditions(d)
    findings: list[DraftFinding] = []
    for condition in d.get("conditions") or []:
        if not isinstance(condition, dict) or condition.get("name") not in executed:
            continue
        selection = condition.get("selection")
        run = _text(selection.get("sweepRun")) if isinstance(selection, dict) else None
        if run is None:
            continue
        concept, layer, alpha = held._condition_cell(condition, selection)
        found = compare(d, concept, selection, root)
        if found.outcome != SAME:
            findings.append(DraftFinding(
                str(condition["name"]), concept, layer, alpha, run, found))
    return findings


def draft_sentence(finding: DraftFinding) -> str:
    from . import held_sweep_conditions as held
    return (f"condition '{finding.condition}' is a sweep's recommendation for "
            f"'{finding.concept}' ({held._cell(finding.layer, finding.alpha)}), and "
            + changed_sentence(finding.concept, finding.sweep_run, finding.comparison))


def draft_choices(name: str, finding: DraftFinding) -> str:
    """The ways forward for one condition."""
    from . import held_sweep_conditions as held
    return f"for condition '{finding.condition}', " + _choose(
        restore_step(name, finding.comparison),
        _again(name, "the recommendation"),
        "declare the strength as your own condition under the same name, which replaces "
        "the sweep's condition and its selection: "
        + held.declare_own(name, finding.concept, finding.layer, finding.alpha))


def joined(name: str, d: dict, root, notes: list) -> list[tuple[str, str]]:
    """``verify``'s ``(code, note)`` list with what this module found: one
    refused note and one unchecked note at most for a condition, so what was
    found joins the note of its kind the condition already has. Each note
    opens with its condition's name.

    A file the sweep did not record adds no note of its own. Every sweep of an
    earlier build is such a sweep, there is nothing its researcher did or can
    put right short of sweeping again, and nothing is refused for it: it is
    said only where the condition already has a note that something about its
    sweep could not be checked."""
    from . import held_sweep_conditions as held
    refuses = f". Freeze refuses it (gate '{held.GATE}'): "
    out = list(notes)
    for finding in draft_findings(d, root):
        different = finding.comparison.outcome == DIFFERENT
        mine = {code: index for index, (code, note) in enumerate(out)
                if note.startswith(f"condition '{finding.condition}' is ")}
        refused, unchecked = mine.get(held.HELD_ADVISORY), mine.get(held.UNCHECKED_ADVISORY)
        if different and refused is not None:
            out[refused] = (held.HELD_ADVISORY, out[refused][1].replace(
                refuses, "; " + draft_sentence(finding) + refuses, 1))
        elif different:
            out.append((held.HELD_ADVISORY, draft_sentence(finding) + refuses
                        + draft_choices(name, finding)))
        elif unchecked is not None:
            passes = ". Freeze does not refuse it for this. "
            out[unchecked] = (held.UNCHECKED_ADVISORY, out[unchecked][1].replace(
                passes, ". Nor is it known whether the study still holds the "
                + " and the ".join(finding.comparison.unrecorded)
                + " that sweep was scored on" + passes, 1))
    return out
