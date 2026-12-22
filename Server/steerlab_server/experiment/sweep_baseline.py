"""The baseline a judge-scored sweep compares every cell with, kept across a
checkpoint.

A ``judgeScore`` cell is scored by comparing its replies with the baseline's,
so every cell of a grid has to be compared with the SAME baseline replies.
A sweep that parks keeps them in its own progress journal
(``sweep-progress.jsonl``, one :data:`REFERENCE_KIND` line), and a resume
scores the remaining cells against exactly those. A checkpoint an earlier
engine wrote has no such line: there the replies are read from
``dev-generations.jsonl`` and checked against the recorded baseline row.

Where neither gives the whole baseline, the sweep generates one again and
continues (a submitted job always completes), and the result carries
:data:`REGENERATED_KEY`, so nobody reads its scores as one comparison.

An earlier engine that RESUMES a sweep generates the baseline again and keeps
no record of it. Cells it scored are found by what the run does hold (this
module's own marks on the rows, or :func:`_earlier_resume`) and the result
carries the same key, saying how many are known.

A sweep that never parks writes none of this. The Mac engine has no twin: its
sweep always starts in a new run directory (``ExperimentTasks.sweep``).
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field

from . import answer_reading
from . import reasoning_split
from . import scoring
from . import sweep_evidence

#: The progress-journal line's ``kind``. Earlier engines pass over a kind
#: they do not know.
REFERENCE_KIND = "baselineReference"

#: The progress-journal row key (``true``) of a cell a resumed attempt scored
#: against the sweep's :data:`REFERENCE_KIND` line. A cell after that line
#: without it was scored by an engine that does not read the line.
ROW_KEY = "scoredAgainstBaselineReference"

#: The mark, on a recommendation and in ``config.json``'s notes: how many of
#: the concept's cells were scored before and after the baseline was
#: generated again, or by an attempt that did not record the one it used
#: (:func:`regenerated_mark`).
REGENERATED_KEY = "baselineRegeneratedAtResume"
#: The recommendation key carrying the same facts as one sentence.
REGENERATED_NOTE_KEY = "baselineRegeneratedAtResumeNote"


@dataclass
class Reference:
    """The baseline of one sweep. ``replies`` is ``(text, reading)`` per
    development prompt (``reading`` None on a sweep that does not reason).
    ``scored_before`` is empty unless this baseline replaced one that could
    not be recovered: then, per concept unfinished at that resume, how many
    of its cells had been scored against the earlier one."""
    replies: list
    battery_accuracy: float
    scored_before: dict = field(default_factory=dict)
    #: Per concept, its cells known to have been scored by a resumed attempt
    #: that kept no record of the baseline it used. A lower bound (0: a
    #: resume is known, but not which cells it scored) unless ``exact``.
    unrecorded: dict = field(default_factory=dict)
    exact: bool = True
    #: Read from an earlier engine's generation log, not from a journal line.
    from_log: bool = False
    #: The battery ``battery_accuracy`` was scored on; None where the
    #: checkpoint does not record it (``sweep_inputs`` says what follows).
    battery_hash: str | None = None


class NotRecoverable(ValueError):
    """Why the recorded baseline is not reused (a clause for a sentence)."""


def reference_entry(reference: Reference, dev_hash: str) -> dict:
    """The journal line that keeps ``reference``."""
    replies = []
    for index, (text, reading) in enumerate(reference.replies):
        reply = {"promptIndex": index, "text": text}
        if reading is not None:
            reply[answer_reading.STATUS_KEY] = reading.status
            reply[answer_reading.ANSWER_KEY] = reading.answer
        replies.append(reply)
    entry = {"kind": REFERENCE_KIND, "devPromptsHash": dev_hash,
             "replies": replies, "batteryAccuracy": reference.battery_accuracy}
    if reference.battery_hash is not None:
        entry["batteryHash"] = reference.battery_hash
    if reference.scored_before:
        entry["cellsScoredBefore"] = dict(reference.scored_before)
    if reference.unrecorded:
        entry["cellsUnrecorded"] = dict(reference.unrecorded)
        entry["cellsUnrecordedExact"] = reference.exact
    if reference.from_log:
        entry["readFrom"] = sweep_evidence.DEV_GENERATIONS_FILE
    return entry


def recover(run_directory: str, rows: list, *, dev_hash: str,
            prompt_count: int, reasons: bool) -> tuple[Reference, bool]:
    """The baseline this run's completed cells were scored against, and
    whether the journal already keeps it. Raises :class:`NotRecoverable`.
    ``reasons`` is whether the sweep's generations reason (their answers are
    then part of the record)."""
    entry, rows_before = _last_entry(run_directory)
    if entry is not None:
        reference = _from_entry(entry, dev_hash, prompt_count, reasons)
        # An engine that does not know the line resumed after it.
        for concept, count in _cells([r for r in rows[rows_before:]
                                      if r.get(ROW_KEY) is not True]).items():
            reference.unrecorded[concept] = \
                reference.unrecorded.get(concept, 0) + count
        return reference, True
    return _from_generations(run_directory, rows, prompt_count, reasons), False


def _last_entry(run_directory: str) -> tuple[dict | None, int]:
    """The last reference line, and how many rows were journaled before it."""
    found, before, seen = None, 0, 0
    for entry in _lines(sweep_evidence.sweep_progress_path(run_directory)):
        if entry.get("kind") == REFERENCE_KIND:
            found, before = entry, seen
        elif entry.get("kind") == "row":
            seen += 1
    return found, before


def _cells(rows: list) -> dict:
    """How many steered cells each concept has among ``rows``."""
    counts: dict = {}
    for row in rows:
        if isinstance(row.get("concept"), str) and not _is_baseline(row):
            counts[row["concept"]] = counts.get(row["concept"], 0) + 1
    return counts


def _lines(path: str):
    """Every readable JSON object of a journal, in order."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            lines = handle.read().split("\n")
    except OSError:
        return
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            yield entry


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _from_entry(entry: dict, dev_hash: str, prompt_count: int,
                reasons: bool) -> Reference:
    if entry.get("devPromptsHash") != dev_hash:
        raise NotRecoverable("the development prompts are not the ones it was "
                             "generated for")
    replies = entry.get("replies")
    if not isinstance(replies, list) or len(replies) != prompt_count:
        raise NotRecoverable("its record does not hold one reply per "
                             "development prompt")
    damaged = NotRecoverable("its record is damaged")
    pairs = []
    for index, reply in enumerate(replies):
        if (not isinstance(reply, dict) or reply.get("promptIndex") != index
                or not isinstance(reply.get("text"), str)
                or (answer_reading.STATUS_KEY in reply) is not reasons):
            raise damaged
        reading = None
        if reasons:
            status = reply[answer_reading.STATUS_KEY]
            answer = reply.get(answer_reading.ANSWER_KEY)
            if (not isinstance(status, str) or status not in answer_reading.STATUSES
                    or isinstance(answer, str)
                    is not (status == answer_reading.ANSWERED)):
                raise damaged
            reading = answer_reading.AnswerReading(
                answer=answer, reasoning=None, status=status)
        pairs.append((reply["text"], reading))
    accuracy = entry.get("batteryAccuracy")
    before = entry.get("cellsScoredBefore", {})
    unrecorded = entry.get("cellsUnrecorded", {})
    if not _number(accuracy) or not all(
            isinstance(counts, dict) and all(
                isinstance(n, int) and not isinstance(n, bool) for n in counts.values())
            for counts in (before, unrecorded)):
        raise damaged
    return Reference(pairs, float(accuracy), dict(before), dict(unrecorded),
                     exact=entry.get("cellsUnrecordedExact") is not False,
                     from_log="readFrom" in entry,
                     battery_hash=entry.get("batteryHash"))


def _from_generations(run_directory: str, rows: list, prompt_count: int,
                      reasons: bool) -> Reference:
    """The baseline from ``dev-generations.jsonl`` and the recorded baseline
    row: every development prompt's whole reply, once, giving exactly the
    text statistics and the answer count the first row was written with (a
    later concept's row may be a later attempt's: :func:`_earlier_resume`)."""
    from . import sweep_workflow as sw
    baseline_rows = [r for r in rows if _is_baseline(r)]
    if not baseline_rows:
        raise NotRecoverable("no baseline row was recorded")
    texts: dict = {}
    for record in _lines(os.path.join(run_directory,
                                      sweep_evidence.DEV_GENERATIONS_FILE)):
        if record.get("kind") != "baseline":
            continue
        index = record.get("promptIndex")
        if not isinstance(index, int) or isinstance(index, bool):
            raise NotRecoverable("its record is damaged")
        if index in texts and texts[index] != record:
            raise NotRecoverable("its record holds two different replies to "
                                 "one development prompt")
        texts[index] = record
    if sorted(texts) != list(range(prompt_count)):
        raise NotRecoverable("its record does not hold one reply per "
                             "development prompt")
    facts = sweep_evidence.retained_reading_facts(run_directory) if reasons else None
    pairs = [_retained_reply(texts[i], facts) for i in range(prompt_count)]
    distinct = sum(scoring.distinct_bigram_ratio(t) for t, _ in pairs) / prompt_count
    words = sum(scoring.word_count(t) for t, _ in pairs) / prompt_count
    answered = sum(1 for _, r in pairs if r is not None and r.has_answer)
    accuracy = baseline_rows[0].get("batteryAccuracy")

    def matches(row) -> bool:
        return (row.get("distinct2") == distinct and row.get("words") == words
                and row.get("batteryAccuracy") == accuracy
                and (not reasons or row.get(sw.GENERATIONS_KEY) in (None, "")
                     or (row[sw.GENERATIONS_KEY], row.get(sw.ANSWERED_KEY))
                     == (prompt_count, answered)))

    if not _number(accuracy) or not matches(baseline_rows[0]):
        raise NotRecoverable("its recorded replies do not match its "
                             "recorded scores")

    def compared(row) -> bool:
        """Whether a row agrees with having been written against this
        baseline (one that agrees may still have been written against
        another with the same statistics)."""
        return matches(row) if _is_baseline(row) else _compared_with(
            row, distinct, words, answered if reasons else None)

    unrecorded, exact = _earlier_resume(run_directory, rows, compared)
    return Reference(pairs, float(accuracy), unrecorded=unrecorded, exact=exact,
                     from_log=True)


def _compared_with(row: dict, distinct: float, words: float, answered) -> bool:
    """Whether what a cell's row records about its baseline (its distinct-2
    ratio, its length flag, and how many pairs were judged) is what this
    baseline gives. A value the row does not hold says nothing."""
    from . import sweep_selection as sel, sweep_workflow as sw
    if _number(row.get("distinct2")) and "distinct2Ratio" in row:
        ratio = sel.distinct2_ratio(row["distinct2"], distinct)
        if row["distinct2Ratio"] != ("" if ratio is None else ratio):
            return False
    if _number(row.get("words")) and isinstance(row.get("lengthInflated"), bool):
        if row["lengthInflated"] is not sel.length_inflated(row["words"], words):
            return False
    pairs = row.get(sw.JUDGE_SCORED_PAIRS_KEY)
    return answered is None or pairs in (None, "") or pairs == answered


def _object(path: str) -> dict:
    """A JSON file's object; empty when it is missing or cannot be read."""
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _earlier_resume(run_directory: str, rows: list, compared) -> tuple[dict, bool]:
    """``(cells per concept, exact)`` an earlier engine scored after a resume
    of its own, from what such a run holds:

    - ``run-status.json``, written at a job's FIRST park and left as it is by
      later ones, counts the rows of the first attempt;
    - ``sweep.csv``, written by a cancel, and ``config.json``'s generation-drift
      entries, written only by a resume, each count the rows before SOME
      resume;
    - a row whose own comparison columns another baseline gave (``compared``)
      is certainly later than one.

    Only the first gives the exact count; with the others there may be more,
    so every concept with a cell is named, with 0 where none is known. Empty
    when the run holds none of these, which does not prove that there was no
    resume: a park outside a job leaves only the last."""
    from . import sweep_workflow as sw

    def placed(count) -> bool:
        # A park before any row was written left no cell on another baseline.
        return (isinstance(count, int) and not isinstance(count, bool)
                and 0 < count <= len(rows))

    first, some, resumed = None, len(rows), False
    status = _object(os.path.join(run_directory, "run-status.json"))
    if (status.get("stage") == "sweep" and status.get("status") == "checkpointed"
            and placed(status.get("itemsWritten"))):
        first = status["itemsWritten"]
    try:
        with open(os.path.join(run_directory, "sweep.csv"), encoding="utf-8",
                  newline="") as handle:
            count = sum(1 for _ in csv.DictReader(handle))
        if placed(count):
            some = count
    except (OSError, ValueError, csv.Error):
        pass
    notes = _object(os.path.join(run_directory, "config.json")).get("notes")
    drift = notes.get(sw.GENERATION_DRIFT_KEY) if isinstance(notes, dict) else None
    if isinstance(drift, list) and drift:
        # The first entry that names cells names every one written by then.
        named = next((e["cellsUnderPrevious"] for e in drift if isinstance(e, dict)
                      and isinstance(e.get("cellsUnderPrevious"), list)), None)
        if named is not None and placed(len(named)):
            some = min(some, len(named))
        elif named is None:
            resumed = True
    some = min(some, next((i for i, row in enumerate(rows) if not compared(row)),
                          len(rows)))
    if first is not None and first <= some:
        return _cells(rows[first:]), True
    if some == len(rows) and not resumed:
        return {}, True
    return {**dict.fromkeys(_cells(rows), 0), **_cells(rows[some:])}, False


def _is_baseline(row) -> bool:
    return isinstance(row, dict) and row.get("layer") == -1


def _retained_reply(record: dict, facts) -> tuple:
    """One retained reply and, on a sweep that reasons (``facts``), its
    answer. The answer is taken from the text only where the text leaves one
    reading: a single closed reasoning block, then the answer."""
    text = record.get("text")
    if not isinstance(text, str) or record.get("truncated") is True:
        raise NotRecoverable("a recorded reply is not whole")
    status = record.get(answer_reading.STATUS_KEY)
    if facts is None:
        if status is not None:
            raise NotRecoverable("it was generated with reasoning, and this "
                                 "sweep now runs without it")
        return text, None
    if status is None:
        status = answer_reading.of_record({"output": text}, facts).status
    if not isinstance(status, str) or status not in answer_reading.STATUSES:
        raise NotRecoverable("a recorded reply's answer cannot be established")
    if status != answer_reading.ANSWERED:
        return text, answer_reading.AnswerReading(
            answer=None, reasoning=None, status=status)
    found = reasoning_split.split(text)
    if (found.state != reasoning_split.CLOSED
            or not reasoning_split.strip_space(found.answer)
            or reasoning_split.has_tag(found.answer)
            or reasoning_split.has_tag(found.reasoning)):
        raise NotRecoverable("a recorded reply's answer cannot be established")
    return text, answer_reading.AnswerReading(
        answer=found.answer, reasoning=None, status=status)


# --- the mark, where the recorded baseline could not be reused ---------------


def scored_cells(rows: list, concept) -> int:
    return sum(1 for r in rows if r.get("concept") == concept and not _is_baseline(r))


def regenerated_note(before: int, after: int) -> str:
    """What a recommendation says when its baseline was generated again."""
    said = ("This sweep was resumed from a checkpoint, and the baseline replies "
            "recorded before it could not be reused, so the baseline was "
            "generated again. ")
    if before == 0:
        return said + (
            f"All {after} cell(s) were scored against the later baseline; the "
            "recorded baseline row and dev-generations.jsonl may still show "
            "the earlier one.")
    return said + (
        f"{before} cell(s) were scored before the resume and {after} after it, "
        "against separately generated baselines (any matched-norm control was "
        "scored against the later one), so their judge scores do not all rest "
        "on one comparison.")


def _unrecorded_note(mark: dict) -> str:
    count = mark[UNRECORDED_KEY]
    known = (str(count) if not mark.get(LOWER_BOUND_KEY)
             else f"at least {count}" if count
             else "an unknown number (possibly none)")
    scored = ("cell(s) were scored by a resumed attempt that did not record the "
              "baseline replies it used")
    if "cellsBefore" in mark:
        return f" Besides these, {known} of its {scored}."
    return (f"This sweep was resumed more than once, and {known} of this "
            f"concept's {mark['cellsScored']} {scored}. Cells scored since then "
            "were compared with the recorded baseline, so the judge scores may "
            "not all rest on one comparison.")


#: The mark's keys where cells were scored by an attempt that kept no record
#: of its baseline: how many are known, whether there may be more, and the
#: concept's cells in all.
UNRECORDED_KEY = "cellsWithUnrecordedBaseline"
LOWER_BOUND_KEY = "countIsLowerBound"


def mark_note(mark: dict) -> str:
    """``mark`` as the sentence(s) a recommendation carries."""
    said = (regenerated_note(mark["cellsBefore"], mark["cellsAfter"])
            if "cellsBefore" in mark else "")
    return said + (_unrecorded_note(mark) if UNRECORDED_KEY in mark else "")


def regenerated_mark(reference: Reference | None, rows: list, concept, *,
                     controlled: bool) -> dict | None:
    """The mark of a concept whose cells do not all rest on one recorded
    baseline, else None: ``cellsBefore`` and ``cellsAfter`` the baseline was
    generated again here, or :data:`UNRECORDED_KEY` for cells an earlier
    resume scored against one it did not record (both, where both happened).

    A concept whose every cell is on one side, with no control still to score
    on the other (``controlled``), was scored against one baseline."""
    if reference is None:
        return None
    total = scored_cells(rows, concept)
    before = reference.scored_before.get(concept)
    unrecorded = reference.unrecorded.get(concept)
    mark = {}
    if unrecorded is not None and (total > unrecorded or controlled):
        mark = {UNRECORDED_KEY: unrecorded, "cellsScored": total}
        if not reference.exact:
            mark[LOWER_BOUND_KEY] = True
    if before is None or (before == 0 and mark):
        return mark or None
    after = total - before - (unrecorded or 0)
    if after <= 0 and not controlled and not mark:
        return None
    return {"cellsBefore": before, "cellsAfter": max(after, 0), **mark}


def with_mark(recommendation, mark: dict | None):
    """``recommendation`` (a selection block, or a reason string) carrying
    ``mark``; unchanged when there is none or it already carries it."""
    if mark is None:
        return recommendation
    note = mark_note(mark)
    if isinstance(recommendation, dict):
        return {**recommendation, REGENERATED_KEY: mark, REGENERATED_NOTE_KEY: note}
    if isinstance(recommendation, str) and note not in recommendation:
        return f"{recommendation} — note: {note}"
    return recommendation


def stamp_notes(run_directory: str, marks: dict) -> None:
    """Record each marked concept in ``config.json``'s notes. Evidence, not a
    gate: a config that cannot be read or written never stops the sweep."""
    if not marks:
        return
    path = os.path.join(run_directory, "config.json")
    tmp = path + ".tmp"
    try:
        with open(path, encoding="utf-8") as handle:
            config = json.load(handle)
        notes = config.setdefault("notes", {})
        # Kept beside any concept an earlier resume of this run marked.
        notes[REGENERATED_KEY] = {**notes.get(REGENERATED_KEY, {}), **{
            concept: {**mark, "note": mark_note(mark)}
            for concept, mark in marks.items()}}
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError, AttributeError) as exc:
        print(f"warning: could not stamp {REGENERATED_KEY}: {exc}")
