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

A sweep that never parks writes none of this. The Mac engine has no twin: its
sweep always starts in a new run directory (``ExperimentTasks.sweep``).
"""
from __future__ import annotations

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

#: The mark, on a recommendation and in ``config.json``'s notes: how many of
#: the concept's cells were scored before and after the baseline was
#: generated again.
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
    if reference.scored_before:
        entry["cellsScoredBefore"] = dict(reference.scored_before)
    return entry


def recover(run_directory: str, rows: list, *, dev_hash: str,
            prompt_count: int, reasons: bool) -> tuple[Reference, bool]:
    """The baseline this run's completed cells were scored against, and
    whether the journal already keeps it. Raises :class:`NotRecoverable`.
    ``reasons`` is whether the sweep's generations reason (their answers are
    then part of the record)."""
    entry = _last_entry(run_directory)
    if entry is not None:
        return _from_entry(entry, dev_hash, prompt_count, reasons), True
    return _from_generations(run_directory, rows, prompt_count, reasons), False


def _last_entry(run_directory: str) -> dict | None:
    found = None
    for entry in _lines(sweep_evidence.sweep_progress_path(run_directory)):
        if entry.get("kind") == REFERENCE_KIND:
            found = entry
    return found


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
    if not _number(accuracy) or not isinstance(before, dict) or not all(
            isinstance(n, int) and not isinstance(n, bool) for n in before.values()):
        raise damaged
    return Reference(pairs, float(accuracy), dict(before))


def _from_generations(run_directory: str, rows: list, prompt_count: int,
                      reasons: bool) -> Reference:
    """The baseline from ``dev-generations.jsonl`` and the recorded baseline
    row(s): every development prompt's whole reply, once, giving exactly the
    text statistics and the answer count each row was written with."""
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
    for row in baseline_rows:
        if (row.get("distinct2") != distinct or row.get("words") != words
                or not _number(row.get("batteryAccuracy"))
                or row["batteryAccuracy"] != baseline_rows[0]["batteryAccuracy"]
                or (reasons and row.get(sw.GENERATIONS_KEY) not in (None, "")
                    and (row[sw.GENERATIONS_KEY], row.get(sw.ANSWERED_KEY))
                    != (prompt_count, answered))):
            raise NotRecoverable("its recorded replies do not match its "
                                 "recorded scores")
    return Reference(pairs, float(baseline_rows[0]["batteryAccuracy"]))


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


def regenerated_mark(reference: Reference | None, rows: list, concept, *,
                     controlled: bool) -> dict | None:
    """``{"cellsBefore", "cellsAfter"}`` for a concept whose baseline was
    generated again under it, else None. A concept whose every cell was
    scored before the resume, with no control to score after it
    (``controlled``), was scored against one baseline."""
    if reference is None or concept not in reference.scored_before:
        return None
    before = reference.scored_before[concept]
    after = scored_cells(rows, concept) - before
    if after <= 0 and not controlled:
        return None
    return {"cellsBefore": before, "cellsAfter": max(after, 0)}


def with_mark(recommendation, mark: dict | None):
    """``recommendation`` (a selection block, or a reason string) carrying
    ``mark``; unchanged when there is none or it already carries it."""
    if mark is None:
        return recommendation
    note = regenerated_note(mark["cellsBefore"], mark["cellsAfter"])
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
            concept: {**mark, "note": regenerated_note(mark["cellsBefore"],
                                                       mark["cellsAfter"])}
            for concept, mark in marks.items()}}
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError, AttributeError) as exc:
        print(f"warning: could not stamp {REGENERATED_KEY}: {exc}")
