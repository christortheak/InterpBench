"""What a sweep's rows were scored on, kept across a checkpoint: which
development prompts, capability battery, and model, in which precision, and by
which marker file or choice prompts.

A draft may name either file without a hash until it is frozen, so a file can
change while a sweep is parked with nothing in the study to show it. The cells
scored before the pause, and the baseline every later cell is compared with,
would then belong to one test and the rest to another. A branch, a tag, or a
shortened commit can likewise come to name another commit of the model.

A sweep records both digests when it starts (``config.json``'s notes, and the
baseline line of a judge-scored sweep), the commit its model was loaded from,
where the load can say (``SteeredModel.resolved_revision``), its tokenizer's, the
precision it ran in, and each concept's scoring files (:data:`SCORING_KEY`). A
resume compares them with its own before it reuses any score, and
adds a direction that is not the one the run kept (``sweep_vectors``):

- the same: the sweep continues as it always did;
- different: the submitted job still completes and keeps every row, but the
  run is marked (:data:`CHANGED_KEY`) and chooses no winner
  (:func:`reason`). Nothing is written into the draft, the criterion does not
  promote from it, and an agent a person promotes by hand carries the mark;
- not recorded (a checkpoint from an earlier build): it cannot be checked, and
  the result says so (:data:`NOT_RECORDED_KEY`).

A change to an input every cell shares marks every concept; one to a single
concept's own marks that concept (:meth:`History.of`). A concept whose winner
was chosen before the pause has no cell left for its own files to change, so
an edit to them is for promotion and freeze to find (``selection_inputs``), as
it is after the sweep's end.

A full commit the study pins cannot move, so nothing is said where the commit
was not recorded; nor can a pinned precision. A hash the study itself pins is
checked before any of this, and refuses (``sweepInputDrift``). Only this engine
resumes a sweep; the Mac reads the mark when it promotes
(``SweepInputsChanged``).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field

from . import command_vocabulary as vocabulary
from . import paths, run_artifacts
from . import sweep_baseline
from . import sweep_evidence

#: The ``config.json`` notes key, and the progress-journal line's ``kind``
#: (which earlier engines pass over), holding a :func:`record`. A journal line
#: is written by a resume whose files are not the last recorded ones.
RECORD_KEY = "sweepInputs"

#: The mark, by concept, in ``config.json``'s notes, and on the certificate of
#: an agent promoted by hand: which input changed (``changed``: ``input``,
#: ``file``, and the digest ``then`` and ``now``; for the model, its tokenizer,
#: and its precision, ``model`` in place of ``file``, and the two commits or
#: precisions), and the concept's cells scored before and after
#: (``cellsBefore``, ``cellsAfter``).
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

#: The precision the model ran in: the ``input`` value and the record's key.
PRECISION = "precision"
#: The commit the tokenizer was read from, where the load can say: the
#: ``input`` value and the record's key. Its entry also gives the model's own
#: commit (:data:`COMMIT_KEY`), which is what a study would pin.
TOKENIZER = "tokenizer"
TOKENIZER_KEY = "tokenizerCommit"
#: The inputs whose entry names the model in place of a file.
OF_THE_MODEL = (MODEL, PRECISION, TOKENIZER)

#: A record's scoring files, an object by concept (:func:`live_scoring`).
SCORING_KEY = "scoring"
#: Each one's ``input`` value, the objective it decides, its digest key, its
#: file key, and its name in a sentence. A marker file is recorded whatever the
#: objective, since every sweep reports marker densities, but only a sweep that
#: selects by them can have its choice changed by it.
SCORING = (
    ("markers", "markerDensity", "markersHash", "markersFile", "marker file"),
    ("choicePrompts", "logprobShift", "choicePromptsHash", "choicePromptsFile",
     "choice prompts"))
#: What a mark's ``then`` or ``now`` says of a scoring file that did not exist.
ABSENT = "absent"

#: A concept's direction: the ``input`` value; the key of a journal line that
#: holds, by concept, the entry of each direction that attempt used in place
#: of the kept one; and ``then`` where the kept one could not be read.
DIRECTION = "direction"
DIRECTIONS_KEY = "directionChanges"
UNREADABLE = "unreadable"


def record(dev_file: str, dev_hash: str, battery_file: str, battery_hash: str,
           model=None, *, directions: dict | None = None,
           scoring: dict | None = None) -> dict:
    """``model`` is the loaded one the rows are scored with; ``directions``
    is a resume's :data:`DIRECTIONS_KEY`, and ``scoring`` a
    :data:`SCORING_KEY`."""
    tokenizer = _text(getattr(model, "resolved_tokenizer_revision", None))
    precision = _text(run_artifacts.actual_dtype(model))
    commit = _text(getattr(model, "resolved_revision", None))
    return {"devPromptsFile": dev_file, "devPromptsHash": dev_hash,
            "batteryFile": battery_file, "batteryHash": battery_hash,
            **({COMMIT_KEY: commit} if commit else {}),
            **({TOKENIZER_KEY: tokenizer} if tokenizer else {}),
            **({PRECISION: precision} if precision else {}),
            **({SCORING_KEY: scoring} if scoring else {}),
            **({DIRECTIONS_KEY: directions} if directions else {})}


def _bytes(path: str) -> bytes | None:
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError:
        return None


def _digest(data: bytes | None) -> str | None:
    return None if data is None else hashlib.sha256(data).hexdigest()


def _markers_path(concept: str, root) -> str:
    return os.path.join(paths.concept_directory(concept, root), "markers.json")


def read_markers(concept: str, root) -> bytes | None:
    """The bytes of a concept's marker file, or None where it has none."""
    return _bytes(_markers_path(concept, root))


def scoring(concept: str, root, markers: bytes | None, choice=None) -> dict:
    """One concept's entry of a :data:`SCORING_KEY`: flat, each key ending in
    ``Hash`` a SHA-256 or null (no such file) beside a ``File`` key with the
    workspace-relative path. ``markers`` is what :func:`read_markers` gave;
    ``choice`` is the ``(file, sha256)`` its cells are scored on, for a sweep
    that selects by them."""
    base = paths.project_root() if root is None else root
    found = {"markersFile": os.path.relpath(_markers_path(concept, root), base),
             "markersHash": _digest(markers)}
    if choice is not None:
        found["choicePromptsFile"], found["choicePromptsHash"] = choice
    return found


def live_scoring(manifest, concept: str, root) -> dict:
    """:func:`scoring` for the files as they are now, to compare with a
    record. ``manifest`` is a loaded study, or its document."""
    from .manifest import sweep_choice_pin_entries
    document = manifest if isinstance(manifest, dict) else manifest.raw
    choice = None
    for owner, file, _, _ in sweep_choice_pin_entries(document.get("sweep")):
        if owner is None or owner == concept:
            choice = (file, _digest(_bytes(paths.resolve(file, root))))
    return scoring(concept, root, read_markers(concept, root), choice)


def _scored_on(entry: dict, concept, key: str) -> str | None:
    """One digest of a record; :data:`ABSENT` for a file that did not
    exist, and None where nothing is recorded."""
    found = (entry.get(SCORING_KEY) or {}).get(concept)
    if not isinstance(found, dict) or key not in found:
        return None
    return _text(found[key]) or ABSENT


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
    #: ``{concept: [(rows before the change, entry)]}`` for an input that is
    #: one concept's own.
    own: dict = field(default_factory=dict)
    #: ``{concept: names}``, as ``unrecorded``, for the same.
    own_unrecorded: dict = field(default_factory=dict)

    def of(self, concept) -> tuple[list, int]:
        """``(changed, boundary)`` for one concept: the shared inputs' and
        its own."""
        own = self.own.get(concept) or []
        return ([*self.changed, *(entry for _, entry in own)],
                min([self.boundary, *(start for start, _ in own)]))

    def every_change(self) -> list:
        return [*self.changed, *(e for own in self.own.values() for _, e in own)]


def _text(value):
    return value if isinstance(value, str) and value else None


def _kept_commit(run_directory: str, concepts) -> str | None:
    """The one commit the vectors this run kept were built on. A sweep writes
    them only when it starts."""
    found = {_text(sweep_baseline._object(os.path.join(
        run_directory, f"{concept}.json")).get("resolvedRevision"))
        for concept in concepts}
    return found.pop() if len(found) == 1 else None


def _with_objects(parsed: dict, entry: dict) -> dict:
    """``parsed`` with the record's two keys that hold an object by concept."""
    return {**parsed, **{key: entry[key] if isinstance(entry.get(key), dict) else {}
                         for key in (DIRECTIONS_KEY, SCORING_KEY)}}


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
    # The run's own stamp is the first attempt's, and older than this record.
    start[PRECISION] = _text(noted.get(PRECISION) if isinstance(noted, dict) else None) \
        or _text(config.get("dtype"))
    start[TOKENIZER_KEY] = _text(
        noted.get(TOKENIZER_KEY) if isinstance(noted, dict) else None)
    start = _with_objects(start, {SCORING_KEY: noted.get(SCORING_KEY)}
                          if isinstance(noted, dict) else {})
    later, seen = [], 0
    for entry in sweep_baseline._lines(sweep_evidence.sweep_progress_path(run_directory)):
        kind = entry.get("kind")
        if kind == "row":
            seen += 1
        elif kind == RECORD_KEY:
            later.append((seen, _with_objects(
                {key: _text(entry.get(key)) for key in start}, entry)))
        elif kind == sweep_baseline.REFERENCE_KIND and not later \
                and "readFrom" not in entry and "cellsScoredBefore" not in entry:
            # The first baseline's own line, for a run with no other record.
            for _, key, _, _ in INPUTS:
                start[key] = start[key] or _text(entry.get(key))
    return [(0, start), *later]


def history(run_directory: str, spec: dict, live: dict, rows: int, *,
            model_id: str = "", revision: str | None = None, concepts=(),
            precision: str | None = None, row_concepts=(),
            metric: str | None = None, markers_pinned: bool = False,
            finished=()) -> History:
    """Compare what the ``rows`` completed rows were scored on with ``live``
    (:func:`record`). ``model_id``, ``revision``, ``precision`` (its pin), and
    ``concepts`` are the study's own, ``metric`` is the sweep's objective,
    and ``markers_pinned`` says that the study pins its marker files;
    ``row_concepts`` names each row's, and a concept in ``finished`` has no
    cell left to score, so its own files are not compared with ``live``."""
    from .manifest import sweep_choice_pin_entries
    found = _recorded(run_directory, spec, concepts)
    changed, boundary, unrecorded, record_now = [], rows, [], False
    commit_lost = False
    pinned = re.fullmatch("[0-9a-f]{40}", (revision or "").strip().lower()) is not None
    ends = [start for start, _ in found[1:]] + [rows]
    for name, key, file_key, words in (
            *INPUTS, (MODEL, COMMIT_KEY, None, "model commit"),
            (PRECISION, PRECISION, None, "precision")):
        now = live.get(key)
        if name == PRECISION and (precision or now is None):
            continue  # it cannot differ, or this attempt cannot say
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
                                **({"model": model_id} if name in OF_THE_MODEL
                                   else {"file": live[file_key]}),
                                "then": then, "now": value})
    if not pinned:
        record_now = record_now or found[-1][1][TOKENIZER_KEY] != live.get(TOKENIZER_KEY)
        for start, entry in _tokenizer_changes(found, ends, live, rows, model_id):
            boundary = min(boundary, start)
            changed.append(entry)
    record_now = record_now or any(
        found[-1][1][key] != (live.get(key) or {}) for key in (SCORING_KEY, DIRECTIONS_KEY))
    pins = {owner: _text(pin) for owner, _, pin, _ in sweep_choice_pin_entries(spec)}
    own, own_unrecorded = {}, {}
    for concept in concepts:
        # What this concept's own rows were scored on.
        mine = [(start, entry) for (start, entry), end in zip(found, ends)
                if concept in row_concepts[start:end]]
        pinned_files = {"markers": markers_pinned,
                        "choicePrompts": bool(pins.get(concept) or pins.get(None))}
        entries, names = _scoring_changes(mine, live, rows, concept, metric, pinned_files,
                                          finished=concept in finished)
        for start, entry in [*mine, (rows, live)]:
            used = (entry.get(DIRECTIONS_KEY) or {}).get(concept)
            if isinstance(used, dict) and used not in [e for _, e in entries]:
                entries.append((start, used))
        if entries:
            own[concept] = entries
        if names:
            own_unrecorded[concept] = names
    return History(changed, boundary, unrecorded, record_now, commit_lost, own, own_unrecorded)


def _tokenizer_changes(found: list, ends: list, live: dict, rows: int, model_id: str) -> list:
    """``[(rows before it, entry)]``. The tokenizer is read apart from the
    weights, so a branch that moves between the two reads gives one commit's
    weights and another's tokenizer. Where each attempt had its own model's,
    the change is the model's and is not said twice."""
    pairs = [pair for pair in (
        *((start, entry[TOKENIZER_KEY], entry[COMMIT_KEY])
          for (start, entry), end in zip(found, ends) if min(end, rows) > start),
        (rows, live.get(TOKENIZER_KEY), live.get(COMMIT_KEY))) if pair[1] and pair[2]]
    changes: dict = {}
    for start, tokenizer, commit in pairs[1:]:
        _, then, model = pairs[0]
        if tokenizer != then and (tokenizer, then) != (commit, model):
            changes.setdefault(tokenizer, (start, {
                "input": TOKENIZER, "model": model_id, "then": then, "now": tokenizer,
                COMMIT_KEY: model}))
    return list(changes.values())


def _scoring_changes(mine: list, live: dict, rows: int, concept, metric,
                     pinned: dict, *, finished: bool) -> tuple[list, list]:
    """``([(rows before it, entry)], names not recorded)`` for the scoring
    files that decide a sweep of objective ``metric``. The files as they are
    now count only for a concept that is not ``finished``."""
    changes, names = [], []
    for name, reads, key, file_key, words in SCORING:
        now = _scored_on(live, concept, key)
        if reads != metric or now is None:
            continue
        spans = [(start, _scored_on(entry, concept, key)) for start, entry in mine]
        if spans and spans[0][1] is None:
            if pinned[name]:
                # A pin was enforced when those rows were scored.
                spans[0] = (spans[0][0], now)
            elif now != ABSENT:
                names.append(words)
        known = [(start, value) for start, value in spans if value is not None]
        found: dict = {}
        ahead = [] if finished else [(rows, now)]
        for start, value in [*known[1:], *ahead] if known else []:
            if value != known[0][1]:
                found.setdefault(value, (start, {
                    "input": name, "file": live[SCORING_KEY][concept][file_key],
                    "then": known[0][1], "now": value}))
        changes.extend(found.values())
    return changes, names


def _cells(rows: list, concept) -> list:
    return [{"layer": int(r["layer"]), "alpha": float(r["alpha"])} for r in rows
            if r.get("concept") == concept and r.get("layer") != -1]


def changed_mark(found: History | None, rows: list, concept) -> dict | None:
    """The :data:`CHANGED_KEY` mark of one concept, or None."""
    changed, boundary = found.of(concept) if found is not None else ([], 0)
    if not changed:
        return None
    return {"changed": changed,
            "cellsBefore": _cells(rows[:boundary], concept),
            "cellsAfter": _cells(rows[boundary:], concept)}


def change_words(change: dict) -> str:
    """One entry of a mark's ``changed``, in a sentence."""
    if change["input"] == PRECISION:
        return (f"the precision the model ran in ({change['model']}, "
                f"{change['then']} before, {change['now']} after)")
    if change["input"] == DIRECTION and change["then"] == UNREADABLE:
        return (f"its steering vector (the copy this run kept, {change['file']}, could "
                "not be used, and nothing shows that the one extracted after the resume "
                "is the same)")
    versions = f"{change['then'][:12]}… before, {change['now'][:12]}… after"
    if change["input"] == TOKENIZER:
        return f"the model's tokenizer ({change['model']}, commit {versions})"
    if change["input"] == MODEL:
        return f"the model ({change['model']}, commit {versions})"
    if change["input"] == DIRECTION:
        return f"its steering vector ({change['file']}, injection sha256 {versions})"
    names = {name: words for name, *_, words in (*INPUTS, *SCORING)}
    before, after = ("no file" if change[k] == ABSENT else f"sha256 {change[k][:12]}…"
                     for k in ("then", "now"))
    if ABSENT not in (change["then"], change["now"]):
        after = after.removeprefix("sha256 ")
    return (f"its {names[change['input']]} ({change['file']}, {before} before, "
            f"{after} after)")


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


def not_recorded_note(found: History | None, concept=None) -> str | None:
    """The :data:`NOT_RECORDED_KEY` sentence, or None: one concept's, or
    (``concept`` None) the whole run's."""
    if found is None:
        return None
    said = []
    own = found.own_unrecorded
    names = list(dict.fromkeys([*found.unrecorded, *(
        own.get(concept, []) if concept is not None else
        [name for names in own.values() for name in names])]))
    if names:
        said.append("This sweep was resumed from a checkpoint that does not record the "
                    + " or the ".join(names)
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
                "input", "model" if c.get("input") in OF_THE_MODEL else "file",
                "then", "now"))
            for c in changed):
        return None
    return {k: v for k, v in found.items() if k != "note"}, found["note"]


def promotion_refusal(concept: str, sweep_run: str, note: str) -> str:
    """Why the criterion does not promote from such a run (cross-engine text)."""
    return (f"sweep run '{sweep_run}' has no winner for '{concept}' that the "
            f"criterion could promote: {note}")


def restore_step(mark: dict) -> str:
    """How to put the original inputs back (cross-engine text); empty where
    there is nothing to put back, since a new sweep extracts one direction."""
    files: list = []
    added: list = []
    precision = None
    for change in mark["changed"]:
        if change["input"] in (MODEL, TOKENIZER):
            continue
        if change["input"] == PRECISION:
            precision = (f"run the sweep at {change['then']}, with --dtype "
                         f"{change['then']} on the Python engine's sweep command")
            continue
        if change["input"] == DIRECTION:
            continue
        if change["then"] == ABSENT:
            said, among = change["file"], added
        else:
            said, among = f"{change['file']} (sha256 {change['then']})", files
        if said not in among:
            among.append(said)
    model, commit = _pin(mark)
    pin = f"pin the study to commit {commit} of {model}" if commit else None
    steps = [*(["restore " + " and ".join(files)] if files else []),
             *(["move away " + " and ".join(added)
                + ", which did not exist when the sweep began"] if added else []),
             *(step for step in (precision, pin) if step)]
    return ("to score every cell on the original, first " + " and ".join(steps)
            if steps else "")


def _pin(mark: dict) -> tuple:
    """``(model, commit)`` a study would pin to have the sweep's first model
    and tokenizer again, or two Nones."""
    for name, key in ((MODEL, "then"), (TOKENIZER, COMMIT_KEY)):
        for change in mark["changed"]:
            if change["input"] == name and _text(change.get(key)):
                return change["model"], change[key]
    return None, None


def _pin_command(name: str, mark: dict) -> str:
    _, commit = _pin(mark)
    if commit is None:
        return ""
    # On the engine the phrase begins with where the command is run.
    return (", " if vocabulary.surface() == vocabulary.ENGINE else ", with ") \
        + vocabulary.authoring(f"experiment pin-revision {name} {commit}")


def promotion_repair(name: str, concept: str, sweep_run: str, mark: dict) -> str:
    engine = vocabulary.ENGINE_PROGRAM
    first = restore_step(mark)
    first = f" ({first}{_pin_command(name, mark)})" if first else ""
    return (f"sweep again, so every cell is scored on one version{first}: "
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
