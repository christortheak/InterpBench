"""Which development prompts, capability battery, and model a sweep's rows were
scored on, kept across a checkpoint.

A draft may name either file without a hash until it is frozen, so a file can
change while a sweep is parked with nothing in the study to show it. The cells
scored before the pause, and the baseline every later cell is compared with,
would then belong to one test and the rest to another. A branch, a tag, or a
shortened commit can likewise come to name another commit of the model.

A sweep records both digests when it starts (``config.json``'s notes, and the
baseline line of a judge-scored sweep) and the commit its model was loaded
from, where the load can say (``SteeredModel.resolved_revision``). A resume
compares them with its own before it reuses any score:

- the same: the sweep continues as it always did;
- different: the submitted job still completes and keeps every row, but the
  run is marked (:data:`CHANGED_KEY`) and chooses no winner
  (:func:`reason`). Nothing is written into the draft, the criterion does not
  promote from it, and an agent a person promotes by hand carries the mark;
- not recorded (a checkpoint from an earlier build): it cannot be checked, and
  the result says so (:data:`NOT_RECORDED_KEY`).

A full commit the study pins cannot move, so nothing is said where the commit
was not recorded. A hash the study itself pins is checked before any of this,
and refuses (``sweepInputDrift``). Only this engine resumes a sweep; the Mac
reads the mark when it promotes (``SweepInputsChanged``).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

from . import command_vocabulary as vocabulary
from . import sweep_baseline
from . import sweep_evidence

#: The ``config.json`` notes key, and the progress-journal line's ``kind``
#: (which earlier engines pass over), holding a :func:`record`. A journal line
#: is written by a resume whose files are not the last recorded ones.
RECORD_KEY = "sweepInputs"

#: The mark, by concept, in ``config.json``'s notes, and on the certificate of
#: an agent promoted by hand: which input changed (``changed``: ``input``,
#: ``file``, and the digest ``then`` and ``now``; for the model, ``model`` in
#: place of ``file``, and the two commits), and the concept's cells scored
#: before and after (``cellsBefore``, ``cellsAfter``).
CHANGED_KEY = "inputsChangedAtResume"
#: The certificate key carrying the same facts as one sentence.
CHANGED_NOTE_KEY = "inputsChangedAtResumeNote"

#: A sentence, on a recommendation, in the notes, and on the certificate: an
#: input the earlier rows were scored on was not recorded.
NOT_RECORDED_KEY = "inputsNotRecordedBeforeResume"

#: ``input`` value, its digest key, its file key, and its name in a sentence.
INPUTS = (
    ("devPrompts", "devPromptsHash", "devPromptsFile", "development prompts"),
    ("battery", "batteryHash", "batteryFile", "capability battery"))

#: The third input's ``input`` value, and its key in a :func:`record`, which is
#: absent where the load could not say.
MODEL = "model"
COMMIT_KEY = "modelCommit"


def record(dev_file: str, dev_hash: str, battery_file: str, battery_hash: str,
           model=None) -> dict:
    """``model`` is the loaded one the rows are scored with."""
    commit = _text(getattr(model, "resolved_revision", None))
    return {"devPromptsFile": dev_file, "devPromptsHash": dev_hash,
            "batteryFile": battery_file, "batteryHash": battery_hash,
            **({COMMIT_KEY: commit} if commit else {})}


@dataclass
class History:
    """What a checkpointed sweep's rows were scored on. ``changed`` is empty
    unless rows were scored on different files, or the files now differ from
    those; ``boundary`` is then how many rows came before the change."""
    changed: list
    boundary: int
    #: The names of the inputs the first rows' record does not give.
    unrecorded: list
    #: Whether the live inputs are not the last ones recorded.
    record_now: bool
    #: Whether rows after the first were, or will be, scored on a model whose
    #: commit is not known, though the first rows' is.
    commit_lost: bool = False


def _text(value):
    return value if isinstance(value, str) and value else None


def _kept_commit(run_directory: str, concepts) -> str | None:
    """The one commit the vectors this run kept were built on. A sweep writes
    them only when it starts."""
    found = {_text(sweep_baseline._object(os.path.join(
        run_directory, f"{concept}.json")).get("resolvedRevision"))
        for concept in concepts}
    return found.pop() if len(found) == 1 else None


def _recorded(run_directory: str, spec: dict, concepts) -> list:
    """``[(rows before it, record)]``, oldest first."""
    config = sweep_baseline._object(os.path.join(run_directory, "config.json"))
    notes = config.get("notes")
    noted = notes.get(RECORD_KEY) if isinstance(notes, dict) else None
    # A pinned hash was enforced when the first rows were scored, and the
    # study has not changed since (a resume requires it).
    start = {key: _text(noted.get(key) if isinstance(noted, dict) else None)
             or _text(spec.get(key)) for _, key, _, _ in INPUTS}
    start[COMMIT_KEY] = _text(noted.get(COMMIT_KEY) if isinstance(noted, dict) else None) \
        or _kept_commit(run_directory, concepts)
    later, seen = [], 0
    for entry in sweep_baseline._lines(sweep_evidence.sweep_progress_path(run_directory)):
        kind = entry.get("kind")
        if kind == "row":
            seen += 1
        elif kind == RECORD_KEY:
            later.append((seen, {key: _text(entry.get(key)) for key in start}))
        elif kind == sweep_baseline.REFERENCE_KIND and not later \
                and "readFrom" not in entry and "cellsScoredBefore" not in entry:
            # The first baseline's own line, for a run with no other record.
            for _, key, _, _ in INPUTS:
                start[key] = start[key] or _text(entry.get(key))
    return [(0, start), *later]


def history(run_directory: str, spec: dict, live: dict, rows: int, *,
            model_id: str = "", revision: str | None = None, concepts=()) -> History:
    """Compare what the ``rows`` completed rows were scored on with ``live``
    (:func:`record`). ``model_id``, ``revision``, and ``concepts`` are the
    study's own."""
    found = _recorded(run_directory, spec, concepts)
    changed, boundary, unrecorded, record_now = [], rows, [], False
    commit_lost = False
    pinned = re.fullmatch("[0-9a-f]{40}", (revision or "").strip().lower()) is not None
    ends = [start for start, _ in found[1:]] + [rows]
    for name, key, file_key, words in (*INPUTS, (MODEL, COMMIT_KEY, None, "model commit")):
        now = live.get(key)
        # A record no row was scored under says nothing about any score. The
        # first attempt's model does: the run keeps the vectors it built.
        spans = [(start, entry[key]) for (start, entry), end in zip(found, ends)
                 if min(end, rows) > start or (name == MODEL and entry is found[0][1])]
        known = [(start, value) for start, value in spans if value is not None]
        if name != MODEL or not pinned:
            if spans and spans[0][1] is None:
                unrecorded.append(words)
            elif name == MODEL:
                commit_lost = now is None or len(known) < len(spans)
            if found[-1][1][key] != now:
                record_now = True
        if not known:
            continue
        then, said = known[0][1], set()
        for start, value in [*known[1:], (rows, now)]:
            if value is None or value == then:
                continue
            boundary = min(boundary, start)
            if value not in said:
                said.add(value)
                changed.append({"input": name,
                                **({"model": model_id} if name == MODEL
                                   else {"file": live[file_key]}),
                                "then": then, "now": value})
    return History(changed, boundary, unrecorded, record_now, commit_lost)


def _cells(rows: list, concept) -> list:
    return [{"layer": int(r["layer"]), "alpha": float(r["alpha"])} for r in rows
            if r.get("concept") == concept and r.get("layer") != -1]


def changed_mark(found: History | None, rows: list, concept) -> dict | None:
    """The :data:`CHANGED_KEY` mark of one concept, or None."""
    if found is None or not found.changed:
        return None
    return {"changed": found.changed,
            "cellsBefore": _cells(rows[:found.boundary], concept),
            "cellsAfter": _cells(rows[found.boundary:], concept)}


def change_words(change: dict) -> str:
    """One entry of a mark's ``changed``, in a sentence."""
    versions = f"{change['then'][:12]}… before, {change['now'][:12]}… after"
    if change["input"] == MODEL:
        return f"the model ({change['model']}, commit {versions})"
    names = {name: words for name, _, _, words in INPUTS}
    return f"its {names[change['input']]} ({change['file']}, sha256 {versions})"


def reason(mark: dict, *, packets_withheld: bool = False) -> str:
    """What a sweep says in place of a recommendation when it carries ``mark``."""
    changes = " and ".join(change_words(c) for c in mark["changed"])
    before, after = len(mark["cellsBefore"]), len(mark["cellsAfter"])
    if after == 0:
        counts = (f"All {before} of this concept's cell(s) were scored before the "
                  "change, but the sweep as a whole does not rest on one version")
    elif before == 0:
        counts = (f"All {after} of this concept's cell(s) were scored after the "
                  "change, in a sweep that began before it")
    else:
        counts = (f"{before} of this concept's cell(s) were scored before the change "
                  f"and {after} after it, so they are not one comparison")
    return (f"no winner was chosen: this sweep was resumed after a change to {changes}. "
            f"{counts}. Every row is kept in sweep.csv"
            + (". The cells scored after the resume were not judged, and no judging "
               "packet was issued" if packets_withheld and after else ""))


def not_recorded_note(found: History | None) -> str | None:
    """The :data:`NOT_RECORDED_KEY` sentence, or None."""
    if found is None:
        return None
    said = []
    if found.unrecorded:
        said.append("This sweep was resumed from a checkpoint that does not record the "
                    + " or the ".join(found.unrecorded)
                    + " its earlier rows, the baseline included, were scored on, so "
                      "whether that changed during the pause could not be checked.")
    if found.commit_lost:
        said.append("This sweep was resumed, and an attempt after the first could not "
                    "say which model commit it loaded, so whether the model changed "
                    "during the pause could not be checked.")
    return " ".join(said) or None


def with_note(recommendation, note: str | None):
    """``recommendation`` carrying the :data:`NOT_RECORDED_KEY` sentence."""
    if note is None:
        return recommendation
    if isinstance(recommendation, dict):
        return {**recommendation, NOT_RECORDED_KEY: note}
    if isinstance(recommendation, str) and note not in recommendation:
        return f"{recommendation} — note: {note}"
    return recommendation


# --- promotion --------------------------------------------------------------------


def run_mark(run_directory: str, concept: str) -> tuple[dict, str] | None:
    """``(mark, its sentence)`` a finished sweep run records for ``concept``;
    None when it records none, or one that is not of the shape written here."""
    notes = sweep_baseline._object(
        os.path.join(run_directory, "config.json")).get("notes")
    marks = notes.get(CHANGED_KEY) if isinstance(notes, dict) else None
    found = marks.get(concept) if isinstance(marks, dict) else None
    if not isinstance(found, dict) or _text(found.get("note")) is None:
        return None
    changed = found.get("changed")
    if not isinstance(changed, list) or not changed or not all(
            isinstance(c, dict) and all(_text(c.get(k)) for k in (
                "input", "model" if c.get("input") == MODEL else "file", "then", "now"))
            for c in changed):
        return None
    return {k: v for k, v in found.items() if k != "note"}, found["note"]


def promotion_refusal(concept: str, sweep_run: str, note: str) -> str:
    """Why the criterion does not promote from such a run (cross-engine text)."""
    return (f"sweep run '{sweep_run}' has no winner for '{concept}' that the "
            f"criterion could promote: {note}")


def restore_step(mark: dict) -> str:
    """How to put the original inputs back (cross-engine text)."""
    files: list = []
    pin = None
    for change in mark["changed"]:
        if change["input"] == MODEL:
            pin = f"pin the study to commit {change['then']} of {change['model']}"
            continue
        said = f"{change['file']} (sha256 {change['then']})"
        if said not in files:
            files.append(said)
    steps = ["restore " + " and ".join(files)] if files else []
    return ("to score every cell on the original, first "
            + " and ".join([*steps, pin] if pin else steps))


def _pin_command(name: str, mark: dict) -> str:
    commit = next((c["then"] for c in mark["changed"] if c["input"] == MODEL), None)
    if commit is None:
        return ""
    # On the engine the phrase begins with where the command is run.
    return (", " if vocabulary.surface() == vocabulary.ENGINE else ", with ") \
        + vocabulary.authoring(f"experiment pin-revision {name} {commit}")


def promotion_repair(name: str, concept: str, sweep_run: str, mark: dict) -> str:
    engine = vocabulary.ENGINE_PROGRAM
    return (f"sweep again, so every cell is scored on one version ({restore_step(mark)}"
            f"{_pin_command(name, mark)}): "
            f"{engine} experiment sweep {name} && "
            f"{engine} experiment promote {name} {concept}; or promote a cell of this "
            f"sweep by hand, with your reason: {engine} experiment promote {name} "
            f"{concept} --sweep-run {sweep_run} --cell <layer>:<alpha> "
            '--reason "<why this cell>"')


def stamp_notes(run_directory: str, marks: dict, note: str | None) -> None:
    """Record the marks (by concept) and the not-recorded sentence in
    ``config.json``'s notes. Evidence, not a gate: a config that cannot be
    read or written never stops the sweep."""
    if not marks and note is None:
        return
    path = os.path.join(run_directory, "config.json")
    tmp = path + ".tmp"
    try:
        with open(path, encoding="utf-8") as handle:
            config = json.load(handle)
        notes = config.setdefault("notes", {})
        if marks:
            notes[CHANGED_KEY] = marks
        if note is not None:
            notes[NOT_RECORDED_KEY] = note
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError, AttributeError) as exc:
        print(f"warning: could not stamp {CHANGED_KEY}: {exc}")
