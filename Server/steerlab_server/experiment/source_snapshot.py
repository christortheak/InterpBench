"""Which records of its source run an analysis read.

A run's ``generations.jsonl`` is append-only, and a run parked at a
checkpoint gains records when it is continued. An analysis names its source
run (``source-run.txt``), but a name alone cannot tell an analysis of the
finished run from one made while it was paused: after the continuation both
name the same directory. Review finding (October 23, 2026): a checkpoint's
analysis (6 over two pairs) was exported as the completed run's (3 over four
pairs), with nothing to say so.

So an analysis records the snapshot it read (``source-snapshot.json``): the
source's status at that moment, how many records it held, and the size and
SHA-256 of the exact ``generations.jsonl`` bytes it parsed. A reader compares
that with the run as it stands (:func:`compare`) and says when they differ
instead of presenting the analysis as the run's. An analysis made before the
stamp existed is ``notRecorded``: never assumed to match, and flagged only
when the run itself shows it was paused and continued. A stamp that says
completed beside a run whose records cannot be read where the comparison is
made (a remote view holds only the stamp) is ``notCompared``: nothing was
compared, so it is never called a match, and it is not a warning either.

Swift twin: ``SourceSnapshot`` (Sources/ExperimentKit/SourceSnapshot.swift),
the same keys, statuses, verdicts, and sentences, held to one contract by
``Tests/Fixtures/cross-engine/source-snapshot.json``. Nothing here changes a
statistic: the analysis reads the same records it always read.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re

# Light on purpose: the app-free client's export reads snapshots too.
from . import paths, run_status

STAMP_FILE = "source-snapshot.json"
SCHEMA_VERSION = 1

#: A source run's state as a snapshot records it. ``completed`` means its
#: records are final: the completion report is written, and no status says
#: the run failed or cannot be read. A park left beside a report
#: (``checkpointed`` or ``inProgress``, never settled because the run was
#: continued before 0.9.16 settled parks) is completed too, since a run writes
#: its report only once every record is in. Every other value names why the
#: run is not complete.
COMPLETED = "completed"
NO_COMPLETION_REPORT = "noCompletionReport"
UNREADABLE = "unreadable"

#: How a status reads inside a sentence.
_STATUS_WORDS = {
    "checkpointed": "paused at a checkpoint",
    "inProgress": "still running",
    "failed": "marked failed",
    UNREADABLE: "in an unknown state (its status file could not be read)",
    NO_COMPLETION_REPORT: "without a completion report",
}


def status(run_dir: str) -> str:
    """The run's state now: ``completed``, the status its ``run-status.json``
    records (``checkpointed``, ``inProgress``, ``failed``, …), ``unreadable``
    for a torn status file, or ``noCompletionReport``."""
    recorded = run_status.read_status(run_dir)
    if recorded is run_status.UNREADABLE:
        return UNREADABLE
    reported = os.path.isfile(os.path.join(run_dir, "report.json"))
    if isinstance(recorded, dict):
        value = recorded.get("status")
        if isinstance(value, str) and value and value != COMPLETED and not (
                reported and value in run_status.PARKED_STATUSES):
            return value
    return COMPLETED if reported else NO_COMPLETION_REPORT


def was_continued(run_dir: str) -> bool:
    """Whether the run was parked and then continued: its status records a
    settled park (``resumedFrom``, written by
    ``run_status.settle_after_resumed_completion``), or a park was left beside
    the completion report (continued before parks were settled)."""
    recorded = run_status.read_status(run_dir)
    if not isinstance(recorded, dict):
        return False
    return bool(recorded.get("resumedFrom")) or (
        recorded.get("status") in run_status.PARKED_STATUSES
        and os.path.isfile(os.path.join(run_dir, "report.json")))


def _parse(data: bytes) -> list:
    """The records exactly as the analysis has always read them: text lines
    (universal newlines), stripped, blank lines skipped."""
    records = []
    for line in io.TextIOWrapper(io.BytesIO(data), encoding="utf-8"):
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _count(data: bytes) -> int:
    """Non-blank lines: the record count a snapshot states, read the same way
    on both engines (no JSON decode, so a reader can count any run), one line
    at a time rather than as copies of the whole file."""
    lines = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors="replace")
    return sum(1 for line in lines if line.strip())


def describe(data: bytes) -> dict:
    """Records, size, and SHA-256 of a ``generations.jsonl``'s bytes."""
    return {"records": _count(data), "generationsBytes": len(data),
            "generationsSHA256": hashlib.sha256(data).hexdigest()}


def read_generations(run_dir: str) -> tuple[list, dict]:
    """The source's records and the snapshot they came from, read in ONE
    pass, so the stamp names exactly the bytes that were parsed even while a
    running source keeps appending. The status is read FIRST: a source that
    completes between the two reads is then stamped unfinished, which a
    reader says, never completed over records that were not all there."""
    state = status(run_dir)
    with open(os.path.join(run_dir, "generations.jsonl"), "rb") as handle:
        data = handle.read()
    stamp = {"schemaVersion": SCHEMA_VERSION,
             "sourceRun": os.path.basename(os.path.normpath(run_dir)),
             "status": state, **describe(data)}
    return _parse(data), stamp


def write(out: str, stamp: dict) -> None:
    with open(os.path.join(out, STAMP_FILE), "w", encoding="utf-8") as handle:
        json.dump(stamp, handle, indent=2, sort_keys=True)
        handle.write("\n")


# --- which run of a study is read when none is named ---------------------------
#
# One rule finds a study's runs and orders them, for every reader that is not
# given a run: an analysis (:func:`latest_completed_run`), its fallback and an
# evaluation (``run_artifacts.latest_run``), and a results export
# (``client.results_export``). Review finding (December 2026): the analysis
# admitted only the plain name, the export admitted the numbered ones too, and
# both sorted the names as text, so two standard requests for a study's newest
# completed run read different runs. Swift twin: ``StudyRunName``
# (Sources/ExperimentKit/StudyRunName.swift), held to one contract by
# ``Tests/Fixtures/cross-engine/run-selection.json``.
#
# The stamp is a UTC time to the millisecond, and the two engines spell it
# differently (this engine ``20261004T000000000``, the Mac
# ``2026-10-04T000000000Z``). It is compared as its time (:func:`stamp_time`),
# so a run made here and a run made on the Mac stand in the order they were
# made in. Compared as text, as it was, every run made here stood above
# every run made on the Mac in the same year.

#: The last part of a run folder's name. The one writer
#: (``paths.make_unique_run_directory``; Swift
#: ``VectorCatalog.makeUniqueRunDirectory``) names a folder
#: ``<stamp>-exp-<study>-<kind>`` and adds ``-2``, ``-3``, … when that name is
#: taken in the same millisecond.
#:
#: ``ORDINARY_RUN`` is a study run. This engine names a panel (multi-agent)
#: run the same way (``panel_workflow``), so every reader admits one.
#: ``MAC_PANEL_RUN`` is the name the Mac engine gives a panel run.
ORDINARY_RUN = "run"
MAC_PANEL_RUN = "multi-agent-run"

#: Which kinds each reader admits when no run is named. An analysis, its
#: fallback, and an evaluation admit ordinary runs only, as the Mac engine's
#: ``newestCompletedRun`` does, so a panel run made by the Mac engine is
#: analyzed only when it is named. A results export admits that panel run
#: too. The difference is older than this rule and is kept as it was; it is
#: declared here, and pinned by the shared fixture, so that changing either
#: list is a decision.
RUN_KINDS_ANALYZED = (ORDINARY_RUN,)
RUN_KINDS_EXPORTED = (ORDINARY_RUN, MAC_PANEL_RUN)


def stamp_time(text: str) -> str:
    """``text`` with the stamp it begins with written one way, so that two
    stamps compare as text in the order of their times: the year, month, day,
    hour, minute, second, and millisecond as seventeen digits, for either
    spelling an engine writes (``20261004T000000000``, or the Mac's
    ``2026-10-04T000000000Z``). The stamp must end where the text ends or at
    a hyphen. Text that begins with neither spelling is returned as it is,
    and so is compared as its text. Swift twin: ``StudyRunName.stampTime``."""
    match = re.match(
        r"(?:([0-9]{4})([0-9]{2})([0-9]{2})T([0-9]{9})"
        r"|([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{9})Z)(?=-|\Z)", text)
    if match is None:
        return text
    return "".join(part for part in match.groups() if part is not None) + text[match.end():]


def run_order(entry: str, name: str, kinds=RUN_KINDS_ANALYZED) -> tuple | None:
    """Where a folder name stands among the study's runs, or None when it is
    not the name of one: the time of its stamp (:func:`stamp_time`), then its
    number in the millisecond AS A NUMBER. The plain name is the first folder
    of its millisecond, so it counts as 1, and ``-run-10`` is newer than
    ``-run-2``."""
    admitted = "|".join(re.escape(kind) for kind in kinds)
    match = re.fullmatch(
        rf"(.*)-exp-{re.escape(name)}-(?:{admitted})(?:-([0-9]+))?", entry, re.DOTALL)
    if match is None:
        return None
    return stamp_time(match.group(1)), int(match.group(2) or 1)


def newest_first(entries, name: str, kinds=RUN_KINDS_ANALYZED) -> list:
    """The names among ``entries`` that are runs of the study, newest first
    (:func:`run_order`; two names that stand in the same place are ordered by
    their text, so the answer never depends on how a folder is listed)."""
    found = [(order, entry) for entry in entries
             if (order := run_order(entry, name, kinds)) is not None]
    return [entry for _, entry in sorted(found, reverse=True)]


def run_study(directory: str) -> str | None:
    """The study a run folder's own files say it belongs to
    (``config.json``'s ``experiment``, else ``experiment.json``'s ``name``),
    or None when neither says."""
    for filename, key in (("config.json", "experiment"), ("experiment.json", "name")):
        try:
            with open(os.path.join(directory, filename), "rb") as handle:
                value = json.loads(handle.read().decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        if isinstance(value, dict) and isinstance(value.get(key), str) and value[key]:
            return value[key]
    return None


def study_runs(name: str, runs_root: str, kinds=RUN_KINDS_ANALYZED) -> list:
    """The study's run folder names under ``runs_root``, newest first
    (:func:`newest_first`). A folder whose own files name another study is
    not this study's, whatever it is called: the run of a study named
    ``warm-exp-tone`` ends like a run of ``tone``. What a run must hold is
    the caller's question, not this one's."""
    try:
        entries = os.listdir(runs_root)
    except OSError:
        return []
    found = []
    for entry in newest_first(entries, name, kinds):
        directory = os.path.join(runs_root, entry)
        if os.path.isdir(directory) and run_study(directory) in (None, name):
            found.append(entry)
    return found


def latest_completed_run(name: str, root: str | None) -> str | None:
    """The newest run of the study that has completed (a completion report,
    and no status saying otherwise), by the one order (:func:`study_runs`)."""
    runs = paths.runs_directory(root)
    for entry in study_runs(name, runs):
        directory = os.path.join(runs, entry)
        if (os.path.isfile(os.path.join(directory, "generations.jsonl"))
                and status(directory) == COMPLETED):
            return directory
    return None


def choose_source(name: str, root: str | None, source_run: str | None, *, log) -> str | None:
    """The run an analysis reads: the one named, else the newest COMPLETED
    run, else (none has completed) the newest run with records. An
    unfinished source is analyzed as it stands, never refused, and never
    silently: the warning says so, and the snapshot stamp keeps saying so
    after the run is continued."""
    from .run_artifacts import latest_run
    run_dir = source_run or latest_completed_run(name, root) or latest_run(name, root)
    # A named directory with no records is left to the reader below, which
    # says so; there is no snapshot to warn about.
    if run_dir and os.path.isfile(os.path.join(run_dir, "generations.jsonl")):
        state = status(run_dir)
        if state != COMPLETED:
            why = "" if source_run else f" (no run of '{name}' has completed)"
            log(f"WARNING: source run '{os.path.basename(os.path.normpath(run_dir))}' "
                f"is {status_words(state)}{why} — this analysis reads the records it "
                f"holds now and records that snapshot in {STAMP_FILE}, so it is never "
                "presented as the analysis of the finished run")
    return run_dir


def status_words(state: str) -> str:
    return _STATUS_WORDS.get(state, f"not complete (status: {state})")


def read_stamp(analysis_dir: str) -> dict | None:
    try:
        with open(os.path.join(analysis_dir, STAMP_FILE), encoding="utf-8") as handle:
            stamp = json.load(handle)
    except (OSError, ValueError):
        return None
    # Strict like the Swift twin's decoder: every key, of its type. (That
    # decoder also takes an integral 8.0 where an integer is due; neither
    # engine writes one.)
    typed = (("schemaVersion", int), ("sourceRun", str), ("status", str),
             ("records", int), ("generationsBytes", int), ("generationsSHA256", str))
    if not isinstance(stamp, dict) or any(
            not isinstance(stamp.get(key), kind) or isinstance(stamp.get(key), bool)
            for key, kind in typed):
        return None
    return stamp


def current(run_dir: str) -> dict | None:
    """The run's ``generations.jsonl`` as it stands, described; None when it
    cannot be read."""
    try:
        with open(os.path.join(run_dir, "generations.jsonl"), "rb") as handle:
            return describe(handle.read())
    except OSError:
        return None


#: Verdicts. ``matches`` and ``notRecorded`` say nothing to a reader.
#: ``NOTEWORTHY`` are the warnings: the analysis read an earlier or unfinished
#: state of its run, or may have. ``notCompared`` has a sentence and is not a
#: warning: the stamp says completed, and the run's records could not be read
#: where the comparison was made, so nothing was compared. It is unverified,
#: never a match (review, December 2026) and never a fault of the analysis.
MATCHES = "matches"
NOT_RECORDED = "notRecorded"
NOT_COMPARED = "notCompared"
UNFINISHED_SOURCE = "unfinishedSource"
CHANGED = "changed"
NOT_RECORDED_RUN_CONTINUED = "notRecordedRunContinued"
NOTEWORTHY = (UNFINISHED_SOURCE, CHANGED, NOT_RECORDED_RUN_CONTINUED)


def verdict(stamp: dict | None, now: dict | None, *, continued: bool) -> dict:
    """The comparison of an analysis's stamp with its run as it stands.

    ``now`` is :func:`current` of the run (None: unreadable, so only the
    stamp speaks, and a completed stamp is ``notCompared``); ``continued`` is
    :func:`was_continued`. Pure, so both engines answer the shared fixture's
    cases from the same inputs."""
    if stamp is None:
        return {"state": NOT_RECORDED_RUN_CONTINUED if continued else NOT_RECORDED}
    found = {"analyzedRecords": stamp.get("records"),
             "analyzedStatus": stamp.get("status")}
    if now is not None:
        found["runRecords"] = now["records"]
    if stamp.get("status") != COMPLETED:
        return {"state": UNFINISHED_SOURCE, **found}
    if now is None:
        return {"state": NOT_COMPARED, **found}
    if now["generationsSHA256"] != stamp.get("generationsSHA256"):
        return {"state": CHANGED, **found}
    return {"state": MATCHES, **found}


def compare(analysis_dir: str, run_dir: str) -> dict:
    """:func:`verdict` for an analysis directory and the run it names."""
    return verdict(read_stamp(analysis_dir), current(run_dir),
                   continued=was_continued(run_dir))


def sentence(found: dict, run: str) -> str | None:
    """What a reader is told, or None when there is nothing to say. Only a
    ``NOTEWORTHY`` state's sentence is a warning; ``notCompared`` says what
    the stamp records and that nothing was compared."""
    state = found.get("state")
    analyzed, now = found.get("analyzedRecords"), found.get("runRecords")
    if state == NOT_COMPARED:
        return (f"This analysis read {analyzed} records of run {run} and recorded "
                f"the run as {found.get('analyzedStatus')}. The run's records could "
                "not be read here, so nothing was compared.")
    if state == UNFINISHED_SOURCE:
        held = (f", and the run now holds {now}"
                if isinstance(now, int) and now != analyzed else "")
        return (f"This analysis read run {run} while it was "
                f"{status_words(str(found.get('analyzedStatus')))}, with {analyzed} "
                f"records{held}. Re-analyze the run for effects over all its records.")
    if state == CHANGED:
        return (f"This analysis read {analyzed} records of run {run}, and the run's "
                f"records have changed since (it now holds {now}). Re-analyze the run "
                "for effects over its current records.")
    if state == NOT_RECORDED_RUN_CONTINUED:
        return (f"This analysis does not record which of run {run}'s records it read, "
                "and the run was paused and continued, so it may predate the "
                "continuation. Re-analyze the run to be sure its effects cover every "
                "record.")
    return None
