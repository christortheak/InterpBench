"""Export a completed run's stored results as files a researcher can take elsewhere.

One implementation for both command lines and the app. It reads a study's run,
analysis, and evaluation directories from a workspace and writes a NEW folder
outside ``runs/``: tables that open in R, Stata, SPSS, or a spreadsheet,
transcripts for coding by hand, a plain-language methods summary, a codebook,
and a manifest that traces every file back to the run it came from.

Three rules hold everywhere in this module:

* **A run directory is never modified.** Everything under ``runs/`` is read,
  never written: custody verification re-reads a run's files, and an added
  file would break it. Output lands in a folder this module creates.
* **No statistic is recomputed.** Estimates, intervals, and p-values are
  copied from what the engine stored. Names and labels are normalized so one
  set of columns covers both engines; numbers are not touched.
* **What was not stored is said to be not available.** An empty cell means the
  run did not record the value, and ``methods.md`` lists what is missing.

Standard library only. Nothing here loads a model, imports an engine module at
import time, or needs a GPU, so it works on an authoring-only install.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
from datetime import datetime, timezone

EXPORT_SCHEMA_VERSION = 1
EXPORT_KIND = "steerlab.resultsExport"

#: Where an export lands when no destination is named: a new folder under this
#: directory of the workspace. Never ``runs/``.
EXPORTS_DIRECTORY = "exports"

#: What a line break inside a text cell is written as. Stata and SPSS read a
#: table one line per row, so a response with paragraphs would otherwise break
#: their import. The mark is visible, and replacing it with a line break
#: restores the recorded text.
LINE_BREAK_MARK = " ¶ "

#: Manifest keys that may hold a study's declared primary outcome. One place
#: to change if the declaring stream settles on a different spelling.
PRIMARY_OUTCOME_KEYS = ("primaryOutcome",)

PYTHON_CLIENT = "steerlab"
MAC_CLIENT = "steerlab-cli"
APP_CLIENT = "app"
CLIENTS = (PYTHON_CLIENT, MAC_CLIENT, APP_CLIENT)

NOT_FOUND_CODE = "notFound"
NO_COMPLETED_RUN_CODE = "noCompletedRun"
RUN_NOT_USABLE_CODE = "runNotUsable"
DESTINATION_REFUSED_CODE = "exportDestinationRefused"
USAGE_CODE = "usage"


class ResultsExportRefusal(ValueError):
    """An export that was declined, with a repair the caller can carry out.

    ``state`` uses the command-line envelope's vocabulary: ``notFound`` when
    the named study or run does not exist, ``blocked`` for a malformed
    request, and ``refused`` when a well-formed request cannot be met yet.
    """

    def __init__(self, reason, *, code, repair_action, state="refused"):
        super().__init__(reason)
        self.reason = reason
        self.code = code
        self.repair_action = repair_action
        self.state = state


# --- how a person does each step on the client that asked ----------------------


def _steps(client, study):
    if client == MAC_CLIENT:
        return {
            "list": "steerlab-cli experiment list  (the studies in this workspace)",
            "run": f"steerlab-cli experiment run {study}",
            "analyze": f"steerlab-cli experiment analyze {study}",
            # One named run; "{run}" is its directory name.
            "analyzeRun": f"steerlab-cli experiment analyze {study} --run runs/{{run}}",
            "evaluate": f"steerlab-cli experiment evaluate {study}",
            "export": f"steerlab-cli results export {study}",
            # One named run, as it stands; "{run}" is its directory name.
            "exportRun": f"steerlab-cli results export {study} --run runs/{{run}}",
            "newest": "Leave --run out to export the newest completed run.",
            "destination": "Name a new or empty folder with --out, or leave --out "
                           f"out to write under {EXPORTS_DIRECTORY}/.",
        }
    if client == APP_CLIENT:
        return {
            "list": "Choose a study on the Studies page.",
            "run": "Run the study",
            "analyze": "Analyze the run",
            "analyzeRun": "Analyze the run",
            "evaluate": "Evaluate the run with the study's judges",
            "export": "choose Export Results again",
            "exportRun": "select it in the study's results, then choose Export "
                         "Results again",
            "newest": "Select a completed run in the study's results, or export "
                      "the newest completed run.",
            "destination": "Choose a new or empty folder.",
        }
    return {
        "list": "steerlab experiment list  (the studies in this workspace)",
        "run": f"steerlab run {study} --runner <url>",
        "analyze": f"steerlab run {study} --runner <url> --verb analyze",
        "analyzeRun": f"steerlab run {study} --runner <url> --verb analyze --source runs/{{run}}",
        "evaluate": f"steerlab run {study} --runner <url> --verb evaluate",
        "export": f"steerlab results export {study}",
        "exportRun": f"steerlab results export {study} --run runs/{{run}}",
        "newest": "Leave --run out to export the newest completed run.",
        "destination": "Name a new or empty folder with --out, or leave --out "
                       f"out to write under {EXPORTS_DIRECTORY}/.",
    }


# --- reading, with a record of exactly what was read ---------------------------


class _Sources:
    """Reads files and remembers each one's bytes, so the export's manifest
    names what it was built from."""

    def __init__(self, root):
        self.root = root
        self.entries = []

    def _note(self, path, role, digest, size):
        self.entries.append({"path": _relative(path, self.root), "role": role,
                             "sha256": digest, "bytes": size})

    def read(self, path, role):
        """The file's bytes, or None when it is absent or unreadable."""
        try:
            with open(path, "rb") as handle:
                data = handle.read()
        except OSError:
            return None
        self._note(path, role, hashlib.sha256(data).hexdigest(), len(data))
        return data

    def json(self, path, role):
        data = self.read(path, role)
        if data is None:
            return None
        try:
            return json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None

    def text(self, path, role):
        data = self.read(path, role)
        return None if data is None else data.decode("utf-8", errors="replace")

    def lines(self, path, role):
        """Each line of a large file, hashed as it streams past."""
        digest = hashlib.sha256()
        size = 0
        with open(path, "rb") as handle:
            for raw in handle:
                digest.update(raw)
                size += len(raw)
                yield raw.decode("utf-8", errors="replace")
        self._note(path, role, digest.hexdigest(), size)


def _relative(path, root):
    try:
        relative = os.path.relpath(path, root)
    except ValueError:
        return path
    if relative.startswith(os.pardir):
        return path
    return relative.replace(os.sep, "/")


def _peek_json(path):
    """A small JSON file read for discovery only, not recorded as a source."""
    try:
        with open(path, "rb") as handle:
            value = json.loads(handle.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _peek_line(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.readline().strip()
    except (OSError, UnicodeDecodeError):
        return ""


# --- finding the run, its analysis, and its evaluation -------------------------


def _runs_root(root):
    return os.path.join(root, "runs")


def _directories(runs_root):
    try:
        names = sorted(os.listdir(runs_root), reverse=True)
    except OSError:
        return []
    return [name for name in names
            if os.path.isdir(os.path.join(runs_root, name))]


def _experiment_of(directory):
    """The study a run directory says it belongs to, or None: the reading
    that decides whose run a folder is when no run is named
    (``source_snapshot.run_study``)."""
    from ..experiment import source_snapshot
    return source_snapshot.run_study(directory)


def _analysis_pattern(study):
    return re.compile(r"-exp-" + re.escape(study) + r"-analyze(?:-\d+)?$")


def _evaluation_pattern(study):
    return re.compile(r"-exp-" + re.escape(study) + r"-evaluate(?:-judgment)?(?:-\d+)?$")


def _missing_run_files(directory):
    return [name for name in ("generations.jsonl", "report.json")
            if not os.path.isfile(os.path.join(directory, name))]


def _run_status(directory):
    """The run's state now, by the one rule an analysis uses to choose its
    source (``source_snapshot.status``): ``completed``, or why it is not
    (``failed``, ``unreadable`` for a torn status file, and so on). Its
    records and its report being present do not make a run completed: a run
    can write both and record a failure."""
    from ..experiment import source_snapshot
    return source_snapshot.status(directory)


def run_status_note(state):
    """What every reader of an export is told about a run that is not
    completed, or None for a completed one. Such a run is exported only when
    it is named. The words for each status are the ones an analysis uses
    (``source_snapshot.status_words``)."""
    from ..experiment import source_snapshot
    if state is None or state == source_snapshot.COMPLETED:
        return None
    return (f"This run is {source_snapshot.status_words(state)}, so it is not a "
            "completed run.")


def run_status_answer(context):
    """The run's state as a command's answer carries it: ``runStatus``
    always, and ``runStatusNote`` (the sentence a person is shown) only for a
    run that is not completed."""
    answer = {"runStatus": context.get("runStatus")}
    note = run_status_note(context.get("runStatus"))
    if note:
        answer["runStatusNote"] = note
    return answer


def _study_runs(root, study):
    """A study's run directory names, newest first, in three lists:
    ``completed``, by the rule a bare analyze uses to choose its source, so
    both read the same run; ``stopped``, each with its status, for a run that
    holds its records and its report and is not completed (marked failed, or
    with a status file that cannot be read); and ``unfinished``, for a run
    without one of those files.

    Which folders are the study's runs, and which is newest, is the one rule
    an analysis uses (``source_snapshot.study_runs``). An export admits one
    kind of run an analysis does not: a panel run made by the Mac engine
    (``source_snapshot.RUN_KINDS_EXPORTED``)."""
    from ..experiment import source_snapshot
    runs_root = _runs_root(root)
    completed, stopped, unfinished = [], [], []
    for name in source_snapshot.study_runs(
            study, runs_root, source_snapshot.RUN_KINDS_EXPORTED):
        directory = os.path.join(runs_root, name)
        if _missing_run_files(directory):
            unfinished.append(name)
            continue
        state = _run_status(directory)
        if state == source_snapshot.COMPLETED:
            completed.append(name)
        else:
            stopped.append((name, state))
    return completed, stopped, unfinished


def _analysis_source(directory):
    """The run an analysis directory says it analyzed (a directory name)."""
    named = _peek_line(os.path.join(directory, "source-run.txt"))
    if named:
        return os.path.basename(named.rstrip("/"))
    report = _peek_json(os.path.join(directory, "analysis.json")) or {}
    source = report.get("sourceRun")
    return os.path.basename(source.rstrip("/")) if isinstance(source, str) and source else None


def _find_analysis(root, study, run_name):
    found = _find_analysis_and_snapshot(root, study, run_name)
    return found[0] if found else None


#: Which analysis of a run an export copies, by its snapshot verdict
#: (``source_snapshot``'s states, spelled here so this module imports no
#: engine module when it is loaded): a real match first; then one whose stamp
#: says completed and could not be compared, which is unverified and is said
#: to be; then one that records no snapshot. Anything else (an earlier or
#: unfinished state of the run) comes last.
ANALYSIS_PREFERENCE = (("matches",), ("notCompared",),
                       ("notRecorded", "notRecordedRunContinued"))


def _find_analysis_and_snapshot(root, study, run_name):
    """(analysis directory name, snapshot verdict) for the analysis of
    ``run_name`` an export copies, or None.

    A name alone cannot tell an analysis of the finished run from one made
    while it was paused (source_snapshot), so the newest analysis whose
    snapshot MATCHES the run as it stands wins; then the newest whose stamp
    says completed when the run's records could not be read to compare (not
    called a match); then the newest that records no snapshot (made before
    the stamp existed, never assumed to match); then the newest at all, whose
    verdict the export states."""
    from ..experiment import source_snapshot
    runs_root = _runs_root(root)
    pattern = _analysis_pattern(study)
    run_dir = os.path.join(runs_root, run_name)
    # The run as it stands, read (and hashed) once for every candidate.
    now, continued = None, False
    candidates = []
    for name in _directories(runs_root):
        directory = os.path.join(runs_root, name)
        if (pattern.search(name)
                and os.path.isfile(os.path.join(directory, "effect-sizes.csv"))
                and _analysis_source(directory) == run_name):
            if not candidates:
                now = source_snapshot.current(run_dir)
                continued = source_snapshot.was_continued(run_dir)
            candidates.append((name, source_snapshot.verdict(
                source_snapshot.read_stamp(directory), now, continued=continued)))
    for wanted in ANALYSIS_PREFERENCE:
        for name, verdict in candidates:
            if verdict["state"] in wanted:
                return name, verdict
    return candidates[0] if candidates else None


#: The two shapes an evaluation takes, each with its completion report and its
#: row file. A directory with rows and no report is an unfinished evaluation,
#: which an engine never summarizes, so it is not exported either.
_EVALUATION_KINDS = {
    "paired": ("judge-report.json", "judgments.jsonl"),
    "coding": ("coding-report.json", "codings.jsonl"),
}


def _evaluation_source(report):
    for key in ("sourceRun", "sourceRunDirectory"):
        value = report.get(key)
        if isinstance(value, str) and value:
            return os.path.basename(value.rstrip("/"))
    return None


def _find_evaluation(root, study, run_name, kind):
    runs_root = _runs_root(root)
    pattern = _evaluation_pattern(study)
    report_name, rows_name = _EVALUATION_KINDS[kind]
    for name in _directories(runs_root):
        if not pattern.search(name):
            continue
        directory = os.path.join(runs_root, name)
        if not os.path.isfile(os.path.join(directory, rows_name)):
            continue
        report = _peek_json(os.path.join(directory, report_name))
        if report is not None and _evaluation_source(report) == run_name:
            return name
    return None


def _study_exists(root, study):
    return (os.path.isfile(os.path.join(root, "experiments", study, "experiment.json"))
            or os.path.isfile(os.path.join(root, "experiments", study + ".json")))


def _check_study_name(study, steps):
    if (not isinstance(study, str) or not study.strip() or study != study.strip()
            or "/" in study or "\\" in study or study.startswith(".")):
        raise ResultsExportRefusal(
            f"'{study}' is not a study name.", code=USAGE_CODE, state="blocked",
            repair_action=steps["list"])


def _select_run(root, study, run, steps, client):
    """The run directory name to export, or a refusal that says why not."""
    runs_root = _runs_root(root)
    if run is None:
        completed, stopped, unfinished = _study_runs(root, study)
        if completed:
            return completed[0]
        if not unfinished and not stopped and not _study_exists(root, study):
            raise ResultsExportRefusal(
                f"There is no study named '{study}' in this workspace, and no "
                "run of one.", code=NOT_FOUND_CODE, state="notFound",
                repair_action=steps["list"])
        reason = (f"Study '{study}' has no completed run in this workspace "
                  "yet, so there are no results to export.")
        if unfinished:
            count = len(unfinished)
            reason += (f" {count} run{'s' if count != 1 else ''} of it "
                       f"{'are' if count != 1 else 'is'} unfinished: a run "
                       "writes report.json when it completes, and "
                       f"{'these have' if count != 1 else 'this one has'} "
                       "none.")
        repair = (f"{steps['run']}, then {steps['export']}. A run that "
                  "finished on other hardware has to be brought into "
                  "this workspace before it can be exported.")
        if stopped:
            # Never the default, and never refused when it is named: a
            # researcher may want a failed run's evidence, said to be that.
            from ..experiment import source_snapshot
            count = len(stopped)
            name, state = stopped[0]
            reason += (
                f" {count} runs of it wrote their reports and are not completed "
                f"runs: the newest, {name}, is " if count != 1 else
                " 1 run of it wrote its report and is not a completed run: "
                f"{name} is ") + source_snapshot.status_words(state) + "."
            repair += (" To export that run as it stands, "
                       + steps["exportRun"].replace("{run}", name) + ".")
        raise ResultsExportRefusal(
            reason, code=NO_COMPLETED_RUN_CODE, repair_action=repair)

    candidates = [run] if os.path.isabs(run) else [
        os.path.join(root, run), os.path.join(runs_root, run)]
    directory = next((c for c in candidates if os.path.isdir(c)), None)
    real_runs = os.path.realpath(runs_root)
    if (directory is None
            or os.path.dirname(os.path.realpath(directory)) != real_runs):
        raise ResultsExportRefusal(
            f"'{run}' is not a run directory in this workspace's runs/ folder.",
            code=NOT_FOUND_CODE, state="notFound",
            repair_action="Name a directory under runs/, for example "
                          f"runs/<run-directory>. {steps['newest']}")
    name = os.path.basename(os.path.realpath(directory))
    missing = _missing_run_files(os.path.join(runs_root, name))
    if missing:
        raise ResultsExportRefusal(
            f"Run '{name}' cannot be exported: it has no "
            f"{_and(missing)}. A run writes report.json when it completes.",
            code=RUN_NOT_USABLE_CODE,
            repair_action=f"Export a completed run. {steps['newest']}")
    owner = _experiment_of(os.path.join(runs_root, name))
    if owner is not None and owner != study and not (
            _find_analysis(root, study, name)
            or any(_find_evaluation(root, study, name, kind)
                   for kind in _EVALUATION_KINDS)):
        repair = (f"Export it from the study '{owner}' instead."
                  if client == APP_CLIENT else
                  "Export it under its own study: "
                  f"{_steps(client, owner)['export']} --run runs/{name}")
        raise ResultsExportRefusal(
            f"Run '{name}' belongs to study '{owner}', and study '{study}' "
            "has no analysis or evaluation of it.", code=RUN_NOT_USABLE_CODE,
            repair_action=repair)
    return name


def _destination(root, study, out, steps, now):
    """The folder to create, checked BEFORE anything is read or written."""
    real_runs = os.path.realpath(_runs_root(root))
    if out is None:
        base = os.path.join(root, EXPORTS_DIRECTORY,
                            f"{study}-results-{now.strftime('%Y%m%d-%H%M%S')}")
        target, counter = base, 2
        while os.path.exists(target):
            target = f"{base}-{counter}"
            counter += 1
        return target
    target = out if os.path.isabs(out) else os.path.join(root, out)
    target = os.path.abspath(target)
    real = os.path.realpath(target)
    if real == real_runs or real.startswith(real_runs + os.sep):
        raise ResultsExportRefusal(
            "Results cannot be exported into runs/. Run directories are never "
            "modified, because verifying a run re-reads its files.",
            code=DESTINATION_REFUSED_CODE, repair_action=steps["destination"])
    if os.path.exists(target) and not os.path.isdir(target):
        raise ResultsExportRefusal(
            f"'{out}' is a file, and an export is a folder of files.",
            code=DESTINATION_REFUSED_CODE, repair_action=steps["destination"])
    if os.path.isdir(target) and os.listdir(target):
        raise ResultsExportRefusal(
            f"The folder '{out}' already contains files. An export is always "
            "written to a new or empty folder, so nothing is overwritten.",
            code=DESTINATION_REFUSED_CODE, repair_action=steps["destination"])
    return target


# --- cells and tables ----------------------------------------------------------

#: Every character a program may treat as the end of a line. The two Unicode
#: separators are built with chr() so this source holds no invisible character.
_LINE_BREAKS = re.compile("\r\n|[\n\r\x0b\x0c\x85" + chr(0x2028) + chr(0x2029) + "]")
_REPLACEMENT = chr(0xFFFD)
_NON_FINITE = {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity",
               "+infinity", "-infinity"}


def _one_line(text):
    return _LINE_BREAKS.sub(LINE_BREAK_MARK, text.replace("\x00", _REPLACEMENT))


def _cell(value):
    """One table cell. Empty means the value was not recorded."""
    if value is None:
        return ""
    if value is True:
        return "1"
    if value is False:
        return "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else ""
    if isinstance(value, str):
        return _one_line(value)
    return _one_line(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _stored_number(text):
    """A number copied from an engine's table, unchanged. A value that is not
    a finite number (an undefined statistic) becomes an empty cell, because
    Stata and SPSS would otherwise read the whole column as text."""
    text = (text or "").strip()
    return "" if text.lower() in _NON_FINITE else text


def _column_slug(key):
    return re.sub(r"[^0-9a-z]+", "_", str(key).lower()).strip("_") or "value"


class _Table:
    """One exported table: its columns, what each means, and its rows."""

    def __init__(self, file, title, row_is):
        self.file = file
        self.title = title
        self.row_is = row_is
        self.columns = []       # (name, meaning, getter)
        self.rows = []
        self.notes = []

    def add(self, name, meaning, getter):
        taken = {column[0] for column in self.columns}
        unique, counter = name, 2
        while unique in taken:
            unique = f"{name}_{counter}"
            counter += 1
        self.columns.append((unique, meaning, getter))

    def fill(self, records):
        self.rows = [[_cell(getter(record)) for _, _, getter in self.columns]
                     for record in records]

    @property
    def names(self):
        return [name for name, _, _ in self.columns]

    def csv_text(self):
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(self.names)
        writer.writerows(self.rows)
        return buffer.getvalue()


def _key(name):
    return lambda record: record.get(name)


def _nested(outer, inner):
    def getter(record):
        value = record.get(outer)
        return value.get(inner) if isinstance(value, dict) else None
    return getter


def _parse_failed(name):
    """1 when the engine tried to read the value and could not (the record
    stores null), 0 when it read one, empty when the reading does not apply."""
    def getter(record):
        if name not in record:
            return None
        return record[name] is None
    return getter


def _endpoint_unparsed(record):
    """The engines' own rule for a turn's declared outcome
    (``turn_endpoint.csv_rows``): unparsed when the stamp says so, or when it
    holds no value."""
    endpoint = record.get("endpoint")
    if not isinstance(endpoint, dict) or not endpoint.get("name"):
        return None
    return bool(endpoint.get("unparsed")) or endpoint.get("value") is None


def _dynamic_keys(records, field):
    keys = []
    for record in records:
        value = record.get(field)
        if isinstance(value, dict):
            for key in value:
                if key not in keys:
                    keys.append(key)
    return keys


# --- generations.jsonl ---------------------------------------------------------

#: Record fields the response table carries. Everything else a record holds
#: stays in the run, and the codebook names it.
_RESPONSE_FIELDS = (
    "experiment", "condition", "promptID", "promptIndex", "sampleIndex",
    "seed", "replicateIndex", "turnTitle", "speakerAgentID", "speakerName",
    "prompt", "output", "reasoning", "reasoningStatus", "finishReason",
    "wordCount", "distinct2",
    "parsedChoice", "parsedMonths", "target", "arm", "caseID", "anchorMonths",
    "severity", "factors", "markerDensity", "readerScores", "endpoint",
    "voiceLint", "modelID", "modelRevision",
)
_READOUT_FIELDS = (
    "experiment", "condition", "promptID", "promptIndex", "instrument",
    "target", "targetSource", "selected", "margin", "choiceProbability",
    "logOdds", "ordinalPosition", "arm", "caseID", "anchorMonths", "severity",
    "factors",
)
#: Settings each record repeats. Their distinct values go into the methods
#: summary; they are not outcomes, so they are not table columns.
_OBSERVED_FIELDS = ("modelID", "modelRevision", "device", "dtype", "engine",
                    "temperature", "topP", "topK", "doSample", "promptMode",
                    "seedPolicy", "experimentHash", "taskPromptsFile",
                    "taskPromptsHash")


def _load_generations(path, sources):
    responses, readouts, failed_conditions = [], [], []
    response_fields, readout_fields = set(), set()
    observed = {name: [] for name in _OBSERVED_FIELDS}
    unreadable = other = 0
    for line in sources.lines(path, "run"):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            unreadable += 1
            continue
        if not isinstance(record, dict):
            unreadable += 1
            continue
        if "error" in record:
            failed_conditions.append({"condition": record.get("condition"),
                                      "error": record.get("error")})
            continue
        if "instrument" in record:
            readout_fields.update(record)
            readouts.append({k: record[k] for k in _READOUT_FIELDS if k in record})
            continue
        if "output" not in record:
            other += 1
            continue
        response_fields.update(record)
        for name in _OBSERVED_FIELDS:
            value = record.get(name)
            if isinstance(value, (str, int, float, bool)) and value not in observed[name]:
                observed[name].append(value)
        responses.append({k: record[k] for k in _RESPONSE_FIELDS if k in record})
    return {"responses": responses, "readouts": readouts,
            "failedConditions": failed_conditions,
            "responseFields": response_fields, "readoutFields": readout_fields,
            "observed": observed, "unreadableLines": unreadable,
            "otherRecords": other}


def _is_turn(record):
    return record.get("speakerName") is not None or record.get("turnTitle") is not None


def _item_columns(table, records, fields):
    """Item metadata and factorial cells, shared by both record tables."""
    for name, column, meaning in (
            ("target", "target", "The answer option the item declares as its target, when it declares one."),
            ("arm", "arm", "The item's arm label, as written in the task file."),
            ("caseID", "case_id", "The item's case identifier, as written in the task file."),
            ("anchorMonths", "anchor_months", "The item's anchor value, as written in the task file."),
            ("severity", "severity", "The item's severity value, as written in the task file.")):
        if name in fields:
            table.add(column, meaning, _key(name))
    for factor in _dynamic_keys(records, "factors"):
        table.add("factor_" + _column_slug(factor),
                  f"The item's level on the design factor '{factor}', as written in the task file.",
                  _nested("factors", factor))


def _responses_table(study, run_name, loaded):
    records, fields = loaded["responses"], loaded["responseFields"]
    table = _Table("responses.csv", "Responses", "one response the model generated")
    table.add("study", "The study the response was generated under.",
              lambda r: r.get("experiment") or study)
    table.add("run", "The run directory the response comes from.", lambda r: run_name)
    table.add("condition", "The condition (arm) the response was generated under. "
              "The arm with no intervention is named baseline.", _key("condition"))
    table.add("item", "The identifier of the task item the model answered. In a "
              "multi-agent study it is the identifier of the turn.", _key("promptID"))
    table.add("item_index", "The item's position in the task file, counting from 0.",
              _key("promptIndex"))
    table.add("sample_index", "Which sample of the same condition and item this is, "
              "counting from 0. A response pairs with the baseline response that has "
              "the same item and sample_index.", _key("sampleIndex"))
    table.add("seed", "The random seed the response was generated with. Seeds can be "
              "very large; read this column as text to keep every digit.", _key("seed"))
    if any(_is_turn(record) for record in records):
        table.add("replicate", "Which play-through of the conversation the turn "
                  "belongs to, counting from 0.", _key("replicateIndex"))
        table.add("turn_title", "The title of the turn in the panel's script.",
                  _key("turnTitle"))
        table.add("speaker_seat", "The identifier of the seat that spoke. Two seats "
                  "can share a display name; the seat identifier is unique.",
                  _key("speakerAgentID"))
        table.add("speaker", "The display name of the speaker.", _key("speakerName"))
    table.add("prompt", "The text the model was given for this response.", _key("prompt"))
    # A thinking panel seat's record keeps its answer in `output` and its
    # reasoning beside it (issue #15), so the response column says which it
    # is whenever such a turn is in the table.
    if any("reasoningStatus" in record for record in records):
        table.add("response", "The text the model generated, as recorded. For a "
                  "panel turn whose seat was thinking, it is the answer the seat "
                  "gave after its reasoning, which is what the other seats read; "
                  "the reasoning is in the reasoning column.", _key("output"))
        table.add("reasoning", "The reasoning a thinking panel seat wrote, as "
                  "recorded: before its answer, or, for a cutOff or unfinished turn, "
                  "all it wrote before its reasoning stopped. The other seats did not "
                  "read it. Empty when the seat was not thinking, wrote no reasoning, "
                  "or (an unclear turn) its reasoning could not be told from its "
                  "answer.", _key("reasoning"))
        table.add("withheld_text", "For an unclear turn, the whole text the seat "
                  "wrote: a reasoning tag appeared where its answer should be, so the "
                  "engine could not tell reasoning from answer and passed none of it "
                  "on. Empty for every other turn.", _key("withheldText"))
        table.add("reasoning_status", "How the engine read a thinking panel seat's "
                  "turn: complete (the reasoning finished and the answer followed "
                  "it); notFound (the seat wrote no reasoning, so the whole text is "
                  "its answer); or, for a turn with no answer from which nothing "
                  "was passed on, cutOff (a token limit ended the turn before its "
                  "reasoning finished), unfinished (the seat stopped before its "
                  "reasoning finished), or unclear (a reasoning tag appeared where "
                  "the answer should be). Empty when the seat was not thinking.",
                  _key("reasoningStatus"))
    else:
        table.add("response", "The text the model generated, as recorded.", _key("output"))
    for name, column, meaning in (
            ("finishReason", "finish_reason", "Why generation ended, as the engine "
             "recorded it. A value that names a length or token limit means the "
             "response was cut off rather than finished."),
            ("wordCount", "word_count", "The number of words in the response, as "
             "counted by the engine."),
            ("distinct2", "distinct_2", "The share of two-word sequences in the "
             "response that are distinct (1 means no repetition), as computed by "
             "the engine.")):
        if name in fields:
            table.add(column, meaning, _key(name))
    if "parsedChoice" in fields:
        table.add("parsed_choice", "The answer option the engine read from the "
                  "response.", _key("parsedChoice"))
        table.add("parsed_choice_failed", "1 when the engine looked for an answer "
                  "option and found none, 0 when it found one, and empty when the "
                  "item has no answer options.", _parse_failed("parsedChoice"))
    if "parsedMonths" in fields:
        table.add("parsed_number", "The number the study's parser read from the "
                  "response (stored by the engine as parsedMonths; the unit is the "
                  "one the study's parser declares).", _key("parsedMonths"))
        table.add("parsed_number_failed", "1 when the parser found no number in the "
                  "response, 0 when it found one, and empty when no parser applies.",
                  _parse_failed("parsedMonths"))
    _item_columns(table, records, fields)
    for concept in _dynamic_keys(records, "markerDensity"):
        table.add("marker_density_" + _column_slug(concept),
                  f"The share of the response's words that are marker words for the "
                  f"concept '{concept}', as computed by the engine.",
                  _nested("markerDensity", concept))
    for concept in _dynamic_keys(records, "readerScores"):
        table.add("reader_score_" + _column_slug(concept),
                  f"The reader's score of the response for the concept '{concept}', "
                  "as computed by the engine.", _nested("readerScores", concept))
    if "endpoint" in fields:
        table.add("endpoint_name", "The name of the outcome this turn was declared "
                  "to produce.", _nested("endpoint", "name"))
        thinking = any("reasoningStatus" in record for record in records)
        read_from = ("the turn's text (for a thinking panel seat, its answer alone; "
                     "a turn that passed nothing on has no answer, so its outcome "
                     "is never read)" if thinking else "the turn's text")
        table.add("endpoint_value", "The value the engine read for that outcome from "
                  f"{read_from}.", _nested("endpoint", "value"))
        table.add("endpoint_unparsed", "1 when the engine could not read the declared "
                  f"outcome from {read_from}, 0 when it could, and empty when "
                  "the turn declares no outcome.", _endpoint_unparsed)
    if "voiceLint" in fields:
        table.add("speaks_for_others", "1 when a line of the turn is written as if "
                  "another participant were speaking, as flagged by the engine.",
                  _nested("voiceLint", "speaksForOthers"))
        table.add("third_person_self", "How many times the speaker refers to itself "
                  "by name, as counted by the engine.",
                  _nested("voiceLint", "thirdPersonSelf"))
    if "modelID" in fields:
        table.add("model", "The model that generated the response.", _key("modelID"))
    if "modelRevision" in fields:
        table.add("model_revision", "The exact revision of that model.",
                  _key("modelRevision"))
    table.fill(records)
    left = sorted(fields - set(_RESPONSE_FIELDS))
    if left:
        table.notes.append(
            "Each response record in the run's generations.jsonl also holds these "
            "fields, which are not table columns: " + ", ".join(left) + ".")
    return table


def _readouts_table(study, run_name, loaded):
    records, fields = loaded["readouts"], loaded["readoutFields"]
    table = _Table("choice-readouts.csv", "Answer-option readouts",
                   "one reading of the answer options for a condition and item")
    table.add("study", "The study the reading was taken under.",
              lambda r: r.get("experiment") or study)
    table.add("run", "The run directory the reading comes from.", lambda r: run_name)
    table.add("condition", "The condition (arm) the reading was taken under.",
              _key("condition"))
    table.add("item", "The identifier of the task item.", _key("promptID"))
    table.add("item_index", "The item's position in the task file, counting from 0.",
              _key("promptIndex"))
    table.add("instrument", "The instrument that took the reading. It reads how "
              "likely the model is to give each answer option, without sampling a "
              "response.", _key("instrument"))
    table.add("target", "The answer option the item declares as its target, when it "
              "declares one.", _key("target"))
    table.add("selected", "The answer option the model rated most likely.",
              _key("selected"))
    table.add("margin", "How far the most likely option led the next one, as "
              "recorded by the engine.", _key("margin"))
    table.add("target_probability", "The probability the model gave the target "
              "option, copied from the record. Empty when the item declares no "
              "target.", lambda r: _for_target(r, "choiceProbability"))
    table.add("target_log_odds", "The log-odds of the target option, copied from the "
              "record. Empty when the item declares no target.",
              lambda r: _for_target(r, "logOdds"))
    if "ordinalPosition" in fields:
        table.add("ordinal_position", "The position on the item's rating scale, "
                  "counting from 1, as computed by the engine.", _key("ordinalPosition"))
    _item_columns(table, records, fields - {"target"})
    table.fill(records)
    table.notes.append(
        "The probability and log-odds of every answer option, not only the target, "
        "stay in the run's generations.jsonl.")
    return table


def _for_target(record, field):
    target, values = record.get("target"), record.get(field)
    if target is None or not isinstance(values, dict):
        return None
    return values.get(target)


# --- transcripts ---------------------------------------------------------------


def _file_slug(text):
    return re.sub(r"[^0-9A-Za-z._-]+", "_", str(text)).strip("._") or "condition"


def _conversations(study, run_name, responses):
    """Turn records grouped into conversations: one per condition and
    replicate, baseline first, turns in script order."""
    grouped, order = {}, []
    for position, record in enumerate(responses):
        if not _is_turn(record):
            continue
        key = (str(record.get("condition", "")), record.get("replicateIndex") or 0)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append((position, record))
    conditions = []
    for condition, _ in order:
        if condition not in conditions:
            conditions.append(condition)
    conditions.sort(key=lambda name: name != "baseline")
    conversations, taken = [], set()
    for condition in conditions:
        for replicate in sorted(r for c, r in order if c == condition):
            turns = sorted(grouped[(condition, replicate)], key=lambda entry: (
                entry[1].get("promptIndex") if isinstance(entry[1].get("promptIndex"), int)
                else entry[0], entry[0]))
            base = f"{_file_slug(condition)}-replicate-{replicate}"
            name, counter = base, 2
            while name in taken:
                name = f"{base}-{counter}"
                counter += 1
            taken.add(name)
            numbered = []
            for position, (_, record) in enumerate(turns):
                index = record.get("promptIndex")
                numbered.append((index + 1 if isinstance(index, int) else position + 1,
                                 record))
            conversations.append({"name": name, "condition": condition,
                                  "replicate": replicate, "turns": numbered})
    return conversations


def _transcript_text(study, run_name, conversation):
    lines = [f"Study: {study}", f"Run: {run_name}",
             f"Condition: {conversation['condition']}",
             f"Replicate: {conversation['replicate']}",
             f"Turns: {len(conversation['turns'])}", "",
             "This transcript was rebuilt from the turns the run recorded. The "
             "text of each turn is exactly as recorded.", ""]
    for number, record in conversation["turns"]:
        title = record.get("turnTitle") or record.get("promptID") or ""
        speaker = record.get("speakerName") or "speaker not recorded"
        seat = record.get("speakerAgentID")
        lines.append("-" * 60)
        lines.append(f"Turn {number}" + (f": {title}" if title else ""))
        lines.append(f"Speaker: {speaker}" + (f" (seat {seat})" if seat else ""))
        lines.append("")
        lines.append(str(record.get("output") or ""))
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _turns_table(study, run_name, conversations):
    table = _Table("transcripts/turns.csv", "Conversation turns",
                   "one turn of one conversation")
    rows = [dict(record, _conversation=conversation["name"], _turn=number,
                 _replicate=conversation["replicate"])
            for conversation in conversations
            for number, record in conversation["turns"]]
    table.add("study", "The study the conversation was generated under.",
              lambda r: r.get("experiment") or study)
    table.add("run", "The run directory the conversation comes from.",
              lambda r: run_name)
    table.add("conversation", "The conversation the turn belongs to: one "
              "play-through of the panel under one condition. It is also the name "
              "of the conversation's text file in this folder.", _key("_conversation"))
    table.add("condition", "The condition (arm) the conversation was generated "
              "under.", _key("condition"))
    table.add("replicate", "Which play-through of that condition this is, counting "
              "from 0.", _key("_replicate"))
    table.add("turn", "The turn's place in the conversation, counting from 1.",
              _key("_turn"))
    table.add("turn_id", "The identifier of the turn in the panel's script.",
              _key("promptID"))
    table.add("turn_title", "The title of the turn in the panel's script.",
              _key("turnTitle"))
    table.add("seat", "The identifier of the seat that spoke. Empty when the run "
              "did not record it.", _key("speakerAgentID"))
    table.add("speaker", "The display name of the speaker.", _key("speakerName"))
    table.add("text", "What the speaker said, as recorded.", _key("output"))
    table.add("word_count", "The number of words in the turn, as counted by the "
              "engine.", _key("wordCount"))
    table.fill(rows)
    return table


# --- effect sizes --------------------------------------------------------------

#: Column names each engine writes, mapped to one set. The Mac engine writes
#: ``metric`` and ``meanDiff``; the Python engine writes ``endpoint`` and
#: ``deltaMean`` and adds ``modality``.
_EFFECT_ALIASES = {
    "outcome": ("endpoint", "metric"),
    "condition": ("condition",),
    "estimate": ("deltaMean", "meanDiff"),
    "ci_lower": ("ciLower",),
    "ci_upper": ("ciUpper",),
    "n_pairs": ("n",),
    "test_statistic": ("wilcoxonW",),
    "p_value": ("wilcoxonP",),
    "adjusted_p_value": ("adjustedP",),
    "correction": ("correction",),
    "modality": ("modality",),
    "stratify_by": ("stratifyBy",),
    "stratum": ("stratum",),
    "unit": ("unit",),
    "estimand": ("estimand",),
    "inference": ("inference",),
}
_EFFECT_NUMBERS = ("estimate", "ci_lower", "ci_upper", "n_pairs",
                   "test_statistic", "p_value", "adjusted_p_value")
WILCOXON = "wilcoxon_signed_rank"


def _read_effects(text):
    """The engine's effect table as normalized rows, plus what its header
    could and could not supply."""
    reader = csv.DictReader(io.StringIO(text))
    header = reader.fieldnames or []
    source = {name: next((alias for alias in aliases if alias in header), None)
              for name, aliases in _EFFECT_ALIASES.items()}
    rows = []
    for raw in reader:
        row = {name: (raw.get(column) or "").strip() if column else ""
               for name, column in source.items()}
        for name in _EFFECT_NUMBERS:
            row[name] = _stored_number(row[name])
        rows.append(row)
    return rows, source


def _paired_items(records):
    """Condition -> how many distinct items have a record (a generated response
    or an instrument readout) under both that condition and the baseline in
    the run: the most pairs an item-level row of that condition can count. A
    deterministic choice study records readouts and no responses at all."""
    items = {}
    for record in records:
        items.setdefault(str(record.get("condition", "")), set()).add(str(record.get("promptID", "")))
    baseline = items.get("baseline", set())
    return {condition: len(ids & baseline) for condition, ids in items.items() if condition != "baseline"}


def paired_items(loaded):
    """``_paired_items`` over what ``_load_generations`` read: its responses and
    its readouts. The one entry point, so the reader and the fixture generator
    that pins the Mac app and the explorer to it count the same records."""
    return _paired_items(loaded["responses"] + loaded["readouts"])


def samples_per_item(loaded):
    """Condition -> ``{"responses": n, "readouts": n}``: the most generated
    responses, and the most instrument readouts, that any one item has under
    that condition in the run's records. One of each means every item was
    answered once, so an item and a response are the same thing there."""
    most = {}
    for kind in ("responses", "readouts"):
        counts = {}
        for record in loaded[kind]:
            key = (str(record.get("condition", "")), str(record.get("promptID", "")))
            counts[key] = counts.get(key, 0) + 1
        for (condition, _), count in counts.items():
            entry = most.setdefault(condition, {"responses": 0, "readouts": 0})
            entry[kind] = max(entry[kind], count)
    return most


#: The engines as a directory's ``config.json`` names them (``substrate``).
PYTHON_SUBSTRATE = "python-hf-transformers"
MAC_SUBSTRATE = "swift-mlx"
#: The first Mac engine release that averages an item's samples within each
#: condition. Before it, the Mac engine paired every response of a study with
#: several responses per item with the baseline response to the same item and
#: seed.
MAC_ITEM_PAIRING_VERSION = (0, 9, 7)
#: How the engine that made an effect table paired its pooled rows.
PAIRS_ITEMS = "items"
PAIRED_RESPONSES = "responses"
_MAC_APP_VERSION = re.compile(r"swift-app (\d+)\.(\d+)\.(\d+)(-[^+\s]+)?(\+\S*)?")


def engine_pairing(config):
    """How the engine named by a directory's ``config.json`` paired the pooled
    rows of the effect table beside it: ``PAIRS_ITEMS``, ``PAIRED_RESPONSES``,
    or None when the file does not establish it.

    The Python engine has always averaged an item's samples within each
    condition. The Mac engine has since SteerLab 0.9.7; before that it paired
    responses. Its ``appVersion`` ("swift-app 0.9.6+1a2b3c4d") says which. A
    missing or unreadable stamp, another engine, or a pre-release of 0.9.7
    itself (either side of the change) establishes nothing.

    One known limit: a development build made from the code repository in
    the hours between the item-pairing change and the version reaching 0.9.7
    (2026-10-04 to 10-05) stamped "swift-app 0.9.6+<revision>" and already
    paired items. No release carried that combination; such an analysis
    reads as paired responses here."""
    if not isinstance(config, dict):
        return None
    substrate = config.get("substrate")
    if substrate == PYTHON_SUBSTRATE:
        return PAIRS_ITEMS
    if substrate != MAC_SUBSTRATE or not isinstance(config.get("appVersion"), str):
        return None
    match = _MAC_APP_VERSION.fullmatch(config["appVersion"].strip())
    if not match:
        return None
    version = tuple(int(part) for part in match.group(1, 2, 3))
    if match.group(4) and version == MAC_ITEM_PAIRING_VERSION:
        return None
    return PAIRS_ITEMS if version >= MAC_ITEM_PAIRING_VERSION else PAIRED_RESPONSES


#: The one outcome the Mac engine before 0.9.7 read from instrument readouts,
#: one per item and condition, and so paired by item even then.
_MAC_READOUT_OUTCOMES = ("ordinalPosition",)


def resolve_units(rows, stamped_unit, paired_items, samples=None, pairing=None):
    """Settle each effect row's unit of analysis, once, for every reader: the
    export's tables, its methods summary, and the results page.

    Sets ``unit_resolved``, ``unit_source`` and ``paired_items`` on each row.
    ``paired_items`` and ``samples`` come from the run's records
    (``paired_items``, ``samples_per_item``); ``pairing`` from the analysis's
    ``config.json`` (``engine_pairing``). Each row is settled by the first of
    these that applies, and says only what the files establish:

    1. ``recorded``: the row or its analysis stamped a unit.
    2. ``one_sample_per_item`` -> item: the records hold at most one response
       and one readout per item under the row's condition and the baseline,
       and the row counts no more pairs than the items paired there. Items and
       responses coincide.
    3. ``analysis_engine``, for a pooled row: the Python engine, or the Mac
       engine from 0.9.7, paired items -> item. The Mac engine before 0.9.7
       paired responses -> response, on a run whose records hold several
       responses per item under both the row's condition and the baseline;
       its ordinal readouts, one per item, were items. (Every engine stamps
       its subgroup rows, so an unstamped one is not settled this way.)
    4. ``inferred_from_records`` -> response: the row counts more pairs than
       the items paired in the run (for a subgroup, the run's items are the
       most it can draw on), which no item-level row can.
    5. ``not_established`` -> unknown. The analysis did not record whether its
       pairs count items or responses. Fewer pairs than items does not settle
       it: exclusions, missing values, or a subgroup leave an item-level count
       and a response count looking alike.

    Nothing stored is changed."""
    samples = samples or {}
    for row in rows:
        items = paired_items.get(row["condition"])
        row["paired_items"] = items
        unit, source = _settled_unit(row, stamped_unit, items, samples, pairing)
        row["unit_resolved"], row["unit_source"] = unit, source
    return rows


def _settled_unit(row, stamped_unit, items, samples, pairing):
    if row["unit"] or stamped_unit:
        return row["unit"] or stamped_unit, "recorded"
    try:
        pairs = float(row["n_pairs"]) if row["n_pairs"] != "" else None
    except (TypeError, ValueError):
        pairs = None
    condition = samples.get(row["condition"], {})
    baseline = samples.get("baseline", {})
    if (items and (pairs is None or pairs <= items) and samples
            and all(side.get(kind, 0) <= 1 for side in (condition, baseline)
                    for kind in ("responses", "readouts"))):
        return "item", "one_sample_per_item"
    if row["stratify_by"] in ("", "pooled"):
        if pairing == PAIRS_ITEMS:
            return "item", "analysis_engine"
        if pairing == PAIRED_RESPONSES:
            if row["outcome"] in _MAC_READOUT_OUTCOMES:
                return "item", "analysis_engine"
            if items and condition.get("responses", 0) > 1 and baseline.get("responses", 0) > 1:
                return "response", "analysis_engine"
    if items and pairs is not None and pairs > items:
        return "response", "inferred_from_records"
    return "unknown", "not_established"


def _effects_tables(study, run_name, analysis_label, rows, source, stamped_unit):
    has_test = source["test_statistic"] is not None or source["p_value"] is not None

    def unit(row):
        return row["unit_resolved"]

    def unit_source(row):
        return row["unit_source"]

    def common(table):
        table.add("study", "The study the estimate belongs to.", lambda r: study)
        table.add("run", "The run directory the estimate was computed from.",
                  lambda r: run_name)
        table.add("analysis", "The directory, beside the run under runs/, that holds "
                  "the engine's analysis this row was copied from.",
                  lambda r: analysis_label)
        table.add("outcome", "The outcome that was compared, under the name the "
                  "engine uses. The methods summary says how each was measured.",
                  _key("outcome"))
        table.add("condition", "The condition that was compared with the baseline.",
                  _key("condition"))

    def numbers(table):
        table.add("estimate", "The mean of the paired differences, condition minus "
                  "baseline, as computed by the engine.", _key("estimate"))
        table.add("ci_lower", "The lower end of the engine's bootstrap confidence "
                  "interval for the estimate.", _key("ci_lower"))
        table.add("ci_upper", "The upper end of that interval.", _key("ci_upper"))
        table.add("n_pairs", "How many paired differences the estimate rests on. "
                  "Each pair is one unit of analysis measured under the condition "
                  "and under the baseline.", _key("n_pairs"))
        table.add("unit_of_analysis", "What one paired difference is: an item (its "
                  "samples averaged), a transcript (one play-through of a "
                  "multi-agent conversation), a sample, a response (one response "
                  "paired with the baseline response to the same item and seed; "
                  "responses to the same item are not independent), or unknown "
                  "(the analysis did not record whether n counts items or "
                  "responses, and nothing else settles it).", unit)
        table.add("unit_of_analysis_source", "Where the unit comes from. "
                  "recorded: the analysis stamped it, as both engines now do. "
                  "one_sample_per_item: it did not (an older analysis), but the "
                  "run's records answer each item only once (one response, one "
                  "readout, or one of each) under the row's condition and under the "
                  "baseline, so an item and a response are the same thing here. "
                  "analysis_engine: the "
                  "analysis's config.json names the engine that made it, and how "
                  "that engine paired is known: the Python engine, and the Mac "
                  "engine from SteerLab 0.9.7, pair items; the Mac engine before "
                  "0.9.7 paired responses when a study had several responses per "
                  "item, except its ordinal readouts, one per item. "
                  "inferred_from_records: the row counts more pairs than the items "
                  "paired in the run, so it paired responses. not_established: "
                  "none of these settles it.", unit_source)
        table.add("test", "The significance test the engine ran on the paired "
                  f"differences: {WILCOXON} is the Wilcoxon signed-rank test. Empty "
                  "when the analysis stored no test.",
                  lambda r: WILCOXON if has_test else None)
        table.add("test_statistic", "The test statistic (W for the Wilcoxon "
                  "signed-rank test). Empty when the test is undefined, for example "
                  "when every difference is zero.", _key("test_statistic"))
        table.add("p_value", "The test's p-value before any correction for multiple "
                  "comparisons.", _key("p_value"))
        table.add("adjusted_p_value", "The p-value after the correction named in "
                  "the next column. Empty when the engine did not correct this "
                  "row.", _key("adjusted_p_value"))
        table.add("correction", "The correction for multiple comparisons: bh is "
                  "Benjamini-Hochberg (false discovery rate), and holm is Holm. "
                  "Outcomes are corrected separately, across conditions.",
                  _key("correction"))

    pooled = _Table("effects.csv", "Effects",
                    "one outcome compared between one condition and the baseline, "
                    "over all items")
    common(pooled)
    numbers(pooled)
    pooled.add("modality", "The kind of intervention the condition applies, as "
               "recorded by the engine (for example injection, adapter, or "
               "systemPrompt). Empty when the analysis did not record it.",
               _key("modality"))
    pooled.fill([row for row in rows if row["stratify_by"] in ("", "pooled")])

    strata = _Table("effects-by-stratum.csv", "Effects within subgroups",
                    "one outcome compared between one condition and the baseline, "
                    "within one subgroup of the items")
    common(strata)
    strata.add("stratify_by", "What defines the subgroups: promptID for single "
               "items, or the name of a design factor.", _key("stratify_by"))
    strata.add("stratum", "The subgroup this row covers.", _key("stratum"))
    numbers(strata)
    strata.add("estimand", "What the row estimates: itemLevel is an effect across "
               "the items of the subgroup; withinItemSamples describes the samples "
               "of a single item and supports no claim about other items.",
               _key("estimand"))
    strata.add("inference", "What the row's p-value supports: corrected when the "
               "row belongs to a corrected family of tests, and diagnostic when "
               "the engine deliberately left it out, in which case the p-value is "
               "a description and not a test.", _key("inference"))
    strata.fill([row for row in rows if row["stratify_by"] not in ("", "pooled")])
    return pooled, strata


# --- judgments and codings -----------------------------------------------------

_OUTCOME_LABELS = {"variant": "condition", "condition": "condition",
                   "baseline": "baseline", "tie": "tie"}


def _read_rows(path, sources, role):
    rows, unreadable = [], 0
    for line in sources.lines(path, role):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            unreadable += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            unreadable += 1
    return rows, unreadable


def _judge_details(report):
    """Per-judge facts from an evaluation report, by judge name. The Python
    engine's paired report keeps them in ``judges``; coding reports on both
    engines keep them in ``judgeDetails``."""
    details = {}
    for key in ("judgeDetails", "judges"):
        for entry in report.get(key) or []:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                details.setdefault(entry["name"], {}).update(entry)
    return details


def _judge_columns(table, details):
    def from_report(row, field):
        entry = details.get(row.get("judge")) or {}
        return entry.get(field)

    table.add("judge", "The name of the judge in the study's judge panel. It is a "
              "label, not a model.", _key("judge"))
    table.add("judge_kind", "The kind of judge: local (a model run by the engine), "
              "claude, or openrouter.",
              lambda r: r.get("judgeKind") or from_report(r, "kind"))
    table.add("judge_model", "The model that judged.",
              lambda r: r.get("judgeModel") or from_report(r, "requestedModel"))
    table.add("judge_provider", "The provider that served an openrouter judge.",
              lambda r: r.get("judgeProvider") or from_report(r, "provider"))
    table.add("judge_revision", "The exact revision of a local judge model.",
              lambda r: r.get("judgeRevision") or from_report(r, "revision"))


def _judgments_table(study, run_name, evaluation_label, rows, report):
    details = _judge_details(report)
    table = _Table("judgments.csv", "Paired judgments",
                   "one judge's comparison of a condition's response with the "
                   "baseline's response to the same item")

    def verdict(row, field):
        judgment = row.get("judgment")
        return judgment.get(field) if isinstance(judgment, dict) else None

    def outcome(row):
        return _OUTCOME_LABELS.get(row.get("outcome") or row.get("conditionResult"))

    table.add("study", "The study the judgment belongs to.",
              lambda r: r.get("experiment") or study)
    table.add("run", "The run directory whose responses were judged.",
              lambda r: run_name)
    table.add("evaluation", "The directory, beside the run under runs/, that holds "
              "the evaluation this row was copied from.", lambda r: evaluation_label)
    _judge_columns(table, details)
    table.add("condition", "The condition whose response was compared with the "
              "baseline's.", _key("condition"))
    table.add("item", "The identifier of the task item.", _key("promptID"))
    table.add("sample_index", "Which sample of the item was judged, counting from "
              "0. With item and condition it links the row to responses.csv.",
              _key("sampleIndex"))
    table.add("baseline_seed", "The seed of the baseline response in the pair.",
              _key("baselineSeed"))
    table.add("condition_seed", "The seed of the condition's response in the pair.",
              _key("variantSeed"))
    table.add("baseline_shown_as", "Whether the judge saw the baseline response as "
              "A or as B. The order is varied so the judge cannot tell which is "
              "which.", _key("baselineWas"))
    table.add("judge_choice", "What the judge answered: A, B, or tie.",
              lambda r: verdict(r, "winner"))
    table.add("outcome", "Which response the judge preferred: condition, baseline, "
              "or tie. Empty when the judge gave no verdict.", outcome)
    table.add("confidence", "The judge's stated confidence, from 0 to 1.",
              lambda r: r.get("confidence") if r.get("confidence") is not None
              else verdict(r, "confidence"))
    table.add("reason", "The judge's brief reason, as recorded.",
              lambda r: verdict(r, "brief_reason"))
    table.add("noncompliant", "1 when the judge answered without giving a usable "
              "verdict. Such rows have no outcome, and the engine leaves them out "
              "of every count and agreement statistic.",
              lambda r: bool(r.get("noncompliant")))
    table.add("noncompliance_reason", "Why the judge's answer could not be used.",
              _key("noncomplianceReason"))
    table.add("verdict_salvaged", "1 when the judge's answer was cut off and only "
              "the choice could be read.",
              lambda r: bool(r.get("verdictSalvaged")
                             or verdict(r, "reasoningTruncated")))
    for side, field in (("a", "a_scores"), ("b", "b_scores")):
        names = []
        for row in rows:
            scores = verdict(row, field)
            for name in scores if isinstance(scores, dict) else ():
                if name not in names:
                    names.append(name)
        for name in names:
            table.add(f"score_{side}_{_column_slug(name)}",
                      f"The judge's score for response {side.upper()} on the rubric "
                      f"criterion '{name}'.",
                      lambda r, field=field, name=name: (verdict(r, field) or {}).get(name))
    names = []
    for row in rows:
        structured = verdict(row, "structured_fields")
        for name in structured if isinstance(structured, dict) else ():
            if name not in names:
                names.append(name)
    for name in names:
        table.add(f"field_{_column_slug(name)}",
                  f"The judge's answer to the rubric's structured question '{name}'.",
                  lambda r, name=name: (verdict(r, "structured_fields") or {}).get(name))
    table.fill(rows)
    return table


def _codings_table(study, run_name, evaluation_label, rows, report):
    details = _judge_details(report)
    table = _Table("codings.csv", "Response codings",
                   "one judge's coding of one response")
    table.add("study", "The study the coding belongs to.",
              lambda r: r.get("experiment") or study)
    table.add("run", "The run directory whose responses were coded.",
              lambda r: run_name)
    table.add("evaluation", "The directory, beside the run under runs/, that holds "
              "the evaluation this row was copied from.", lambda r: evaluation_label)
    _judge_columns(table, details)
    table.add("condition", "The condition the coded response was generated under. "
              "The judge did not see it.", _key("condition"))
    table.add("item", "The identifier of the task item.", _key("promptID"))
    table.add("sample_index", "Which sample of the item was coded, counting from 0. "
              "With item and condition it links the row to responses.csv.",
              _key("sampleIndex"))
    table.add("seed", "The seed of the coded response.", _key("seed"))
    table.add("word_count", "The number of words in the coded response, as counted "
              "by the engine.", _key("wordCount"))
    declared = [field.get("name") for field in report.get("fields") or []
                if isinstance(field, dict) and isinstance(field.get("name"), str)]
    kinds = {field.get("name"): field for field in report.get("fields") or []
             if isinstance(field, dict)}
    for row in rows:
        for name in row.get("codes") if isinstance(row.get("codes"), dict) else ():
            if name not in declared:
                declared.append(name)
    for name in declared:
        field = kinds.get(name) or {}
        detail = f" ({field['type']})" if isinstance(field.get("type"), str) else ""
        values = field.get("values")
        allowed = (" Allowed values: " + ", ".join(str(v) for v in values) + "."
                   if isinstance(values, list) and values else "")
        table.add(f"code_{_column_slug(name)}",
                  f"The judge's code for the rubric field '{name}'{detail}. True and "
                  f"false are written as 1 and 0.{allowed}",
                  _nested("codes", name))
    table.add("reason", "The judge's brief reason, as recorded.", _key("briefReason"))
    table.add("noncompliant", "1 when the judge answered without giving usable "
              "codes. Such rows have no codes, and the engine leaves them out of "
              "every count and agreement statistic.",
              lambda r: bool(r.get("noncompliant")))
    table.add("noncompliance_reason", "Why the judge's answer could not be used.",
              _key("noncomplianceReason"))
    table.fill(rows)
    if any(isinstance(row.get("undeclaredCodes"), dict) for row in rows):
        table.notes.append(
            "Fields a judge added that the rubric does not declare are not "
            "exported. They stay in the evaluation's codings.jsonl.")
    return table


# --- the methods summary -------------------------------------------------------

_ENGINES = {
    "python-hf-transformers": "the Python engine (Hugging Face Transformers)",
    "swift-mlx": "the Mac engine (MLX)",
}
_GATES = {
    "revision": "the check that the model revision is pinned",
    "validateEvidence": "the check that the steering directions were validated",
    "batteryEvidence": "the check that capability battery evidence exists",
    "judgeValidity": "the check on the judge panel",
    "variantValidity": "the check on the study's agents",
    "gitClean": "the check that the pinned inputs are committed",
    "measurementPins": "the check on the measurement settings",
    "selectionEvidence": "the check on how a sweep recommendation was scored",
}
_OUTCOMES = {
    "wordCount": "the number of words in the response",
    "distinct2": "the share of two-word sequences in the response that are distinct, a measure of repetition",
    "choiceLogOdds": "the log-odds the model gave the item's declared target option, read from the answer options without sampling",
    "choiceRate": "whether the sampled response chose the item's declared target option",
    "ordinalPosition": "the position on the item's rating scale, read from the answer options without sampling",
    "meanMonths": "the mean of the numbers the study's parser read from an item's responses",
    "monthsSpread": "the spread of the numbers the study's parser read from an item's responses",
    "parsedValueMean": "the mean of the numbers the study's parser read from an item's responses",
    "parsedValueSpread": "the spread of the numbers the study's parser read from an item's responses",
}


def _describe_outcome(name):
    if name in _OUTCOMES:
        return _OUTCOMES[name]
    if name.startswith("readerScore:"):
        return f"the reader's score of the response for the concept '{name.split(':', 1)[1]}'"
    if name.startswith("rs_"):
        return f"the reasoning-style feature '{name[3:]}', scored from the response text with the study's pinned taxonomy"
    if name.endswith("MarkerDensity"):
        return f"the share of the response's words that are marker words for the concept '{name[:-len('MarkerDensity')]}'"
    return "recorded by the engine under this name; this version has no description for it"


def _and(items):
    items = [str(item) for item in items]
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _number(value):
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _code(value):
    return f"`{value}`"


def _samples_text(samples, snapshot) -> str:
    """The sampling settings' per-item count, as stated. A study of
    answer-token readouts alone writes one readout per item whatever its
    declared samplesPerItem, so its methods line says so beside the declared
    count rather than implying samples were drawn (review round 4 of public
    issue #9). Read from the run's settings snapshot (its instruments), the
    stored fact; nothing is recomputed."""
    from ..experiment import execution_plan
    text = f"{samples} sample{'s' if samples != 1 else ''} for each item"
    readout_only = (snapshot.get("studyKind") != "multiAgent"
                    and not execution_plan.resolve(
                        snapshot.get("outcomeInstruments")).generates_sampled_text)
    if readout_only and snapshot.get("outcomeInstruments"):
        text += " declared (the answer-token readout reads each item once)"
    return text


def _seed_policy_text(config, snapshot, observed, code=_code):
    """The seed policy the responses were generated with, for the sampling
    summary of methods.md and the results page.

    The responses' own records are the authority: each sampled record stamps
    the policy its seed came from. A run's settings can say otherwise. A
    Python-engine run made before the declared policy was honored at one
    sample per item (issue #3) stamped the DECLARED derivedSHA256 in
    config.json while every record says manifestSeeds, so the settings are
    read only when no record says, and a disagreement is stated, never
    resolved by picking one."""
    recorded = list(observed.get("seedPolicy") or [])
    stated = config.get("seedPolicy") or snapshot.get("seedPolicy")
    if not recorded:
        return f"seed policy {code(stated)}" if stated else None
    if set(recorded) == {"greedy", "derivedSHA256"} and stated == "derivedSHA256":
        # A panel whose seats run at different temperatures (issue #15): its
        # warm turns derived a seed each, and its greedy turns drew none.
        return (f"seed policy {code('derivedSHA256')} for the turns generated "
                "above temperature 0, and no seed for the greedy turns at "
                "temperature 0")
    if stated == "manifestSeeds" and set(recorded) == {"greedy"}:
        # A Mac panel at temperature 0 stamps its turns "greedy" and its
        # settings manifestSeeds, as the Python engine's run_seed_policy
        # does: no seed is drawn either way, so the two agree.
        return f"seed policy {code(stated)}"
    names = _and(code(policy) for policy in recorded)
    if len(recorded) > 1:
        text = (f"seed policies {names}: the responses' records do not all "
                "state the same one")
    elif stated and stated != recorded[0]:
        text = f"seed policy {names}, as every response's record states it"
    else:
        return f"seed policy {names}"
    if stated and stated not in recorded:
        text += (f" (the run's settings say {code(stated)}, which is not the "
                 "policy the responses were generated with)")
    return text


def _strength(value, norm_units):
    if norm_units is True:
        return f"{_number(value)} (in units of the typical activation size at that layer)"
    if norm_units is False:
        return f"{_number(value)} (in raw activation units)"
    return f"{_number(value)} (units not recorded)"


def _injection(slot, norm_units, layer_key="layer"):
    concept = slot.get("concept")
    if slot.get("mode") == "ablate":
        # An ablation covers every layer unless it lists some, and then exactly
        # those, once each: the run's own rule on both engines. Its strength is
        # the fraction of the direction removed, never scaled by a unit.
        layers = slot.get("layers")
        listed = (sorted(set(layers)) if isinstance(layers, list) and layers
                  and all(isinstance(layer, int) and not isinstance(layer, bool)
                          for layer in layers) else None)
        where = f"layers {_and(listed)}" if listed else "every layer"
        return (f"removes the direction for the concept '{concept}' at {where}, "
                f"with strength {_number(slot.get('alpha'))} (the fraction of the "
                f"direction removed)")
    return (f"adds the direction for the concept '{concept}' at "
            f"layer {slot.get(layer_key)}, with strength "
            f"{_strength(slot.get('alpha'), norm_units)}")


def _describe_condition(name, snapshot):
    """What one condition applied, from the run's settings snapshot."""
    for condition in snapshot.get("conditions") or []:
        if not isinstance(condition, dict) or condition.get("name") != name:
            continue
        slots = [s for s in condition.get("slots") or [] if isinstance(s, dict)]
        if not slots:
            return _baseline_arm(snapshot)
        parts = [_injection(slot, condition.get("alphaInNormUnits")) for slot in slots]
        text = _and(parts)
        width = condition.get("bandWidth")
        if isinstance(width, int) and width > 1:
            text += f", applied across {width} layers"
        control = condition.get("controlType")
        if control:
            text += f". This is a control arm of the type {_code(control)}"
        return "steering: " + text + "."
    for variant in snapshot.get("variantConditions") or []:
        if not isinstance(variant, dict) or variant.get("name") != name:
            continue
        artifact = variant.get("artifact") if isinstance(variant.get("artifact"), dict) else {}
        parts = [f"the saved agent {_code(artifact.get('name') or variant.get('name'))}"]
        if variant.get("artifactPath"):
            parts.append(f"file {_code(variant['artifactPath'])}")
        if variant.get("artifactHash"):
            parts.append(f"SHA-256 {_code(variant['artifactHash'])}")
        text = "an agent arm, " + ", ".join(parts) + "."
        carried = []
        injections = [i for i in artifact.get("injections") or [] if isinstance(i, dict)]
        if injections:
            carried.append("steering that " + _and(
                _injection(i, artifact.get("alphaInNormUnits")) for i in injections))
        adapters = [a.get("name") or a.get("adapterDirectory")
                    for a in artifact.get("adapters") or [] if isinstance(a, dict)]
        if adapters:
            carried.append("the fine-tuned adapter" + ("s " if len(adapters) > 1 else " ")
                           + _and(_code(a) for a in adapters))
        if artifact.get("systemPrompt"):
            carried.append("its own system prompt")
        policies = artifact.get("interventionPolicies")
        if isinstance(policies, list) and policies:
            carried.append(f"{len(policies)} intervention polic"
                           + ("ies" if len(policies) != 1 else "y"))
        if isinstance(variant.get("fromPromotion"), dict):
            carried.append("settings chosen by a sweep and promoted before the run")
        text += (" The agent carries " + _and(carried) + "." if carried
                 else " The settings snapshot records no intervention for this agent.")
        if artifact:
            # How the agent was made and how hard it thinks, as its own file
            # states them (public issues #16 and #17): read, never inferred.
            from ..experiment.agent_identity import agent_origin
            origin = agent_origin(artifact)
            text += (f" How it was made ({_code(origin['kind'])}): {origin['summary']}"
                     + (f" Its file declares reasoning effort {_code(origin['reasoningEffort'])}."
                        if origin["reasoningEffortSource"] == "agent" else
                        f" Its file's thinking switch reads as reasoning effort "
                        f"{_code(origin['reasoningEffort'])}."))
        return text
    latent = snapshot.get("saeLatentConditions")
    entries = latent if isinstance(latent, list) else []
    for entry in entries:
        if isinstance(entry, dict) and entry.get("name") == name:
            settings = ", ".join(f"{key} {_code(json.dumps(value, ensure_ascii=False))}"
                                 for key, value in sorted(entry.items()) if key != "name")
            return ("a latent arm, which edits one feature of a sparse autoencoder. "
                    "Declared settings: " + (settings or "none recorded") + ".")
    if name == "baseline":
        return _baseline_arm(snapshot)
    return ("not described in the run's settings snapshot, so what it applied is "
            "not available here.")


def _baseline_arm(snapshot):
    """What the baseline applied: nothing. It is the comparison arm, except
    in a study that measures the baseline agent alone, where it is the only
    arm."""
    if is_baseline_only(snapshot):
        return BASELINE_ONLY_ARM
    return "no intervention (the comparison arm)."


def is_baseline_only(snapshot):
    """Whether the run's settings snapshot is a study that measures the
    baseline agent alone (``manifest.baseline_only_study``). Its analysis has
    no effects by design, and every reader says so in those words."""
    from ..experiment.study_shape import baseline_only_study
    return baseline_only_study(snapshot)


#: How the methods summary, the results page, and effects.csv describe the
#: analysis of a study that measures the baseline agent alone: no effects is
#: what the design produces, not a missing analysis or an empty result.
BASELINE_ONLY_EFFECTS = (
    "Baseline only: this study measures the baseline agent alone, so it has "
    "no comparison arm and its analysis has no effects.")

#: The baseline's description in such a study.
BASELINE_ONLY_ARM = ("no intervention (the only arm: this study measures the "
                     "baseline agent alone).")

#: Why such a study has no capability control: the battery checks steering,
#: and freeze asks for none when nothing is steered.
BASELINE_ONLY_BATTERY = (
    "The capability battery checks whether steering changed the model's other "
    "abilities. This study steers nothing, so freeze asked for no battery "
    "evidence.")


#: How the methods summary and the results page describe a row whose unit
#: the run's records show to be responses (``resolve_units``).
RESPONSE_UNIT_EXPLANATION = (
    "These rows count more pairs than the run has paired items, so the analysis "
    "paired responses, not items: each response with the baseline response to the "
    "same item and seed. That is how the Mac engine paired a study with several "
    "samples per item before SteerLab 0.9.7, and it stamped no unit. Responses to "
    "the same item are not independent, so these intervals and tests are likely to "
    "understate the uncertainty, and they are not findings about items. The stored "
    "numbers are copied unchanged; analyzing the run again computes item-level rows.")


#: What a row whose unit nothing settles says, after its sentence, on every
#: surface (pinned in the cross-engine effect-units fixture).
UNKNOWN_UNIT_NOTE = ("The analysis that made this row did not record whether its pairs count items or "
                     "responses")


def unit_groups(context):
    """The pooled rows' resolved units, grouped by how each is known, in the
    order they first appear: ``[(key, [unit, ...]), ...]``. The key is the
    row's ``unit_source``, except that a unit the analysis's engine settles is
    keyed by its unit too (``analysis_engine_item``,
    ``analysis_engine_response``): one Mac analysis from before 0.9.7 can hold
    both."""
    rows = context.get("effectRows") or []
    pooled = [row for row in rows if row["stratify_by"] in ("", "pooled")] or rows
    groups = {}
    for row in pooled:
        key = row["unit_source"]
        if key == "analysis_engine":
            key = f"{key}_{row['unit_resolved']}"
        units = groups.setdefault(key, [])
        if row["unit_resolved"] not in units:
            units.append(row["unit_resolved"])
    return list(groups.items())


#: What a recorded unit means, in the words every reader uses: this export,
#: the results page, the Mac app, and the explorer (pinned in the cross-engine
#: effect-units fixture). A unit with no entry is named as recorded.
RECORDED_UNIT_LINES = {
    "item": "the item, with an item's samples averaged within each condition, as the analysis recorded.",
    "transcript": ("the transcript, as the analysis recorded: one play-through of a multi-agent "
                   "conversation, with its turns reduced to their average difference before any test, "
                   "because turns in the same conversation depend on each other."),
}


#: What a unit the analysis did not record is, and how it is known, keyed as
#: ``unit_groups`` keys it. Every reader uses these words (pinned in the
#: cross-engine effect-units fixture).
UNSTAMPED_UNIT_LINES = {
    "one_sample_per_item": (
        "the item. The analysis did not record its unit, but the run's records answer each item only "
        "once in each condition compared, so here an item and a response are the same thing."),
    "analysis_engine_item": (
        "the item, with an item's samples averaged within each condition. The analysis did not record "
        "its unit, but its config.json names the engine that made it, and that engine paired these rows "
        "by item."),
    "analysis_engine_response": (
        "the response, not the item. The analysis did not record its unit, but its config.json names the "
        "Mac engine from before SteerLab 0.9.7, which paired each response with the baseline response to "
        "the same item and seed when a study had several responses per item, as this run does. Responses "
        "to the same item are not independent, so these intervals and tests are likely to understate the "
        "uncertainty, and they are not findings about items. The stored numbers are copied unchanged; "
        "analyzing the run again computes item-level rows."),
    "inferred_from_records": "the response, not the item. " + RESPONSE_UNIT_EXPLANATION,
    "not_established": (
        "not established. The analysis that made these rows did not record whether their pairs count "
        "items or responses, and neither its config.json nor the run's records settle it: fewer pairs "
        "than items can mean items, or responses from fewer items. The numbers are shown as stored; "
        "analyzing the run again with this version records the unit."),
}


#: What a reader adds to the not-established line when it could not check
#: the run's records itself: none were there to read, or (the Mac app's
#: preview of a remote run) only their first part was read. The line itself
#: speaks of the files; these say what this reading saw of them. Pinned in
#: the cross-engine effect-units fixture.
UNIT_RECORDS_UNAVAILABLE = "The run's records are not available here, so they could not be checked."
UNIT_RECORDS_PARTIAL = "Only the first part of the run's records was read here; reading the whole file may settle it."


def recorded_unit_line(units):
    """The definition of a single recorded unit, or None to name the units."""
    return RECORDED_UNIT_LINES.get(units[0]) if len(units) == 1 else None


def unstamped_unit_line(key, context):
    """The line for a unit the analysis did not record, keyed as
    ``unit_groups`` keys it, with what this reading saw of the records when
    the unit is not established and there were none to check."""
    said = UNSTAMPED_UNIT_LINES.get(key, UNSTAMPED_UNIT_LINES["not_established"])
    loaded = context.get("loaded") or {}
    if key not in UNSTAMPED_UNIT_LINES or key == "not_established":
        if not (loaded.get("responses") or loaded.get("readouts")):
            said += " " + UNIT_RECORDS_UNAVAILABLE
    return said


def unit_lines(context):
    """The methods summary's unit-of-analysis lines."""
    groups = unit_groups(context)
    lines = []
    for key, units in groups:
        marked = f" for the rows marked {_and(_code(u) for u in units)}" if len(groups) > 1 else ""
        if key == "recorded":
            said = recorded_unit_line(units) or f"{_and(_code(u) for u in units)}, as the analysis recorded."
        else:
            said = unstamped_unit_line(key, context)
        lines.append(f"- Unit of analysis{marked}: {said}")
    return lines


# -- the software that made a run, and the software that merged it ---------
#
# A run's ``config.json`` states the engine build, the platform, and the
# Python libraries of the process that wrote it. For a run made in one job
# that is the software that made the observations. For a run merged from
# shards it is the merge, which generates nothing and may be another build on
# another machine; what the shards ran under is in ``notes.shardSoftware``
# (``sharding._shard_software``). A run merged by an earlier release has no
# such note: its stamp holds the merger's software alone. Its
# ``substrate.json`` is its shards' own (a merge refuses shards whose copies
# differ, and copies one), so the platform, Python, torch, and transformers
# are read from there, and the engine build and the other libraries are said
# to be not available. These were all printed as "Software that made the run".

#: Why a run merged by an earlier release cannot say what its shards ran under.
MERGED_BY_AN_EARLIER_RELEASE = (
    "this run was merged from shards by a release that recorded only the "
    "software that merged them")
#: Why a merged run with no stamp at all cannot.
MERGED_WITHOUT_A_STAMP = "this merged run has no readable config.json stamp"
#: Why a merged run whose shards' stamps name no software cannot either.
NO_SHARD_RECORDED_IT = "no shard of this merged run recorded it"
#: Why a note that is not in the form a merge writes cannot.
SHARD_RECORD_UNREADABLE = "the run's record of what its shards ran under cannot be read"
#: Said once wherever any of the three differs between shards.
MIXED_SOFTWARE = (
    "the shards of this run did not all run under the same software. Results "
    "made under different software or library versions can differ in their "
    "numbers. Say so wherever these results are reported.")
#: Said wherever the shards' environments differ in more than the operating
#: system's build.
MIXED_ENVIRONMENT = (
    "Results made under different software or hardware can differ in their "
    "numbers. Say so wherever these results are reported.")
_SOFTWARE_FIELDS = (("appVersion", str), ("platform", str), ("pythonEnvironment", dict))
#: The libraries a methods section names; others are named where shards differ on them.
_NAMED_LIBRARIES = ("torch", "transformers", "numpy", "scipy")


def shards_phrase(shards):
    """``shard 1``, ``shards 0 and 2``, ``shards 0, 1, and 3``."""
    if not shards:
        return "shards not recorded"
    return ("shard " if len(shards) == 1 else "shards ") + _and(shards)


def library_names(environment, also=()):
    """``["Python 3.12.0", "torch 2.8.0", ...]`` from a ``pythonEnvironment``."""
    packages = environment.get("packages") if isinstance(environment.get("packages"), dict) else {}
    named = [f"Python {environment['python']}"] if isinstance(environment.get("python"), str) else []
    return named + [f"{name} {packages[name]}" for name in (*_NAMED_LIBRARIES, *also)
                    if isinstance(packages.get(name), str)]


def _differing_libraries(environments):
    """Libraries outside the named ones whose version is not the same in every
    environment given, so that two environments called mixed are not shown alike."""
    packages = [env.get("packages") if isinstance(env.get("packages"), dict) else {}
                for env in environments if isinstance(env, dict)]
    return sorted(name for name in {name for found in packages for name in found}
                  if name not in _NAMED_LIBRARIES
                  and len({json.dumps(found.get(name)) for found in packages}) > 1)


def stamp_time_label(config, report) -> str:
    """What a stamp's ``createdAt`` is the time of."""
    return "Shards merged" if run_software(config, report)["merged"] else "Run started"


def merged_without_a_shard_record(config, report) -> bool:
    """A run assembled from shards whose stamp has no note of what they ran
    under (an earlier release's merge, or no stamp at all): the one case in
    which a run's ``substrate.json`` is read."""
    software = run_software(config, report)
    return software["merged"] and software["appVersion"] in (
        ("unrecorded", MERGED_BY_AN_EARLIER_RELEASE),
        ("unrecorded", MERGED_WITHOUT_A_STAMP))


def run_software(config, report, substrate=None):
    """What made a run's observations and what assembled them, from its stamp.

    ``appVersion``, ``platform``, and ``pythonEnvironment`` are each one of:
    ``("one", value)``; ``("mixed", [(value or None, [shard, ...]), ...])``
    for shards that did not all state one value; ``("unrecorded", why)`` for a
    merged run that does not hold what its shards ran under; ``("absent",
    None)`` for a stamp that does not carry the field; and, for the libraries
    of a run merged by an earlier release whose ``substrate`` is given,
    ``("partial", (environment, why))``: what that file names, and why the
    rest is not known. ``merged`` says the run was assembled from shards, and
    ``merger`` is then the three as the merging process stated its own.
    Nothing is read but the documents given, and none of them can make this
    raise."""
    config = config if isinstance(config, dict) else {}
    notes = config.get("notes") if isinstance(config.get("notes"), dict) else {}
    block = notes.get("shardSoftware")
    block = block if isinstance(block, dict) else None
    merged = block is not None or (
        isinstance(report, dict) and isinstance(report.get("sharded"), dict))

    def stated(kind, value):
        return value if isinstance(value, kind) and value else None

    if not merged:
        # One job's stamp is printed as it always was, whatever it holds.
        environment = config.get("pythonEnvironment")
        return {"merged": False, "merger": None, "mixed": False,
                **{field: ("one", config[field]) if config.get(field) else ("absent", None)
                   for field in ("appVersion", "platform")},
                "pythonEnvironment": (("one", environment) if isinstance(environment, dict)
                                      else ("absent", None))}
    own = {field: stated(kind, config.get(field)) for field, kind in _SOFTWARE_FIELDS}
    facts = {}
    if block is None:
        why = MERGED_BY_AN_EARLIER_RELEASE if config else MERGED_WITHOUT_A_STAMP
        facts = {field: ("unrecorded", why) for field, _ in _SOFTWARE_FIELDS}
        substrate = substrate if isinstance(substrate, dict) else {}
        if stated(str, substrate.get("platform")):
            facts["platform"] = ("one", substrate["platform"])
        environment = {"python": stated(str, substrate.get("python")),
                       "packages": {name: substrate[name] for name in ("torch", "transformers")
                                    if stated(str, substrate.get(name))}}
        if library_names(environment):
            facts["pythonEnvironment"] = ("partial", (environment, why))
        return {"merged": True, "merger": own, "mixed": False, **facts}
    differing = block.get("mixed") if isinstance(block.get("mixed"), dict) else {}
    for field, kind in _SOFTWARE_FIELDS:
        value, groups = stated(kind, block.get(field)), differing.get(field)
        if value is not None:
            facts[field] = ("one", value)
        elif not isinstance(groups, list) or not groups:
            facts[field] = ("unrecorded", NO_SHARD_RECORDED_IT)
        elif not all(isinstance(group, dict) and isinstance(group.get("shards"), list)
                     for group in groups):
            facts[field] = ("unrecorded", SHARD_RECORD_UNREADABLE)
        else:
            facts[field] = ("mixed", [
                (stated(kind, group.get("value")),
                 [shard for shard in group["shards"]
                  if isinstance(shard, int) and not isinstance(shard, bool)])
                for group in groups])
    return {"merged": True, "merger": own,
            "mixed": any(kind == "mixed" for kind, _ in facts.values()), **facts}


def environment_phrase(config, *, code, join):
    """What a merged run's stamp records of a difference between its shards'
    environments (``notes.shardEnvironment``, written by
    ``sharding._held_unless_accepted``): what differed, which conditions
    each shard ran, and the researcher's acceptance. None when the shards ran
    under one environment. One wording for the Methods summary and the
    results page; no shape of the note can make it raise."""
    config = config if isinstance(config, dict) else {}
    notes = config.get("notes") if isinstance(config.get("notes"), dict) else {}
    note = notes.get("shardEnvironment")
    differs = note.get("differs") if isinstance(note, dict) else None
    if not isinstance(differs, dict) or not differs:
        return None

    def whole(values):
        return [value for value in (values if isinstance(values, list) else [])
                if isinstance(value, int) and not isinstance(value, bool)]

    def shown(value):
        if value is None:
            return "not recorded"
        return code(value if isinstance(value, str)
                    else json.dumps(value, sort_keys=True, ensure_ascii=False))

    parts = ["the shards of this run did not all run under one environment."]
    for fact, groups in differs.items():
        groups = [group for group in groups if isinstance(group, dict)] if isinstance(
            groups, list) else []
        if groups:
            parts += [f" {fact}: ", join(*[
                join(shown(group.get("value")), " (",
                     shards_phrase(whole(group.get("shards"))), ")")
                for group in groups], sep="; "), "."]
    ran = []
    for entry in note.get("shardConditions") if isinstance(
            note.get("shardConditions"), list) else []:
        conditions = entry.get("conditions") if isinstance(entry, dict) else None
        conditions = [found for found in conditions if isinstance(found, dict)] if isinstance(
            conditions, list) else []
        if conditions:
            ran.append(join(f"shard {entry.get('shard')} ran ", join(*[
                join(code(found.get("condition")), f" ({found.get('records')} "
                     f"record{'' if found.get('records') == 1 else 's'})")
                for found in conditions], sep=", ")))
    if ran:
        parts += [" Conditions by shard: ", join(*ran, sep="; "), "."]
    needs = note.get("needsAcceptance")
    if isinstance(needs, list) and not needs:
        parts.append(" Only the operating system's build differs, which the merge "
                     "records without asking.")
        return join(*parts)
    parts.append(" Shards are consecutive slices of the run, in condition order, so "
                 "a comparison that sets one shard's records against another's "
                 "carries this difference, whether the two shards ran different "
                 "conditions or parts of one.")
    accepted = note.get("accepted")
    if isinstance(accepted, dict):
        at = accepted.get("at")
        parts.append(" The researcher accepted this before the shards were merged"
                     + (f" ({at})" if isinstance(at, str) and at else "") + ".")
    parts.append(" " + MIXED_ENVIRONMENT)
    return join(*parts)


def software_phrases(software, *, code, strong, join, unavailable):
    """The sentences a reader is given about a run's software, in the caller's
    markup: ``platform``, ``made`` (the software that made the run),
    ``libraries``, ``mixed``, and ``merged`` (the software that merged the
    shards). None where there is nothing to say. One wording for the Methods
    summary and the results page."""
    def groups(found, show):
        return join(strong("mixed across shards"), ": ", join(*[
            join((show(value) if value is not None else None) or "not recorded",
                 " (", shards_phrase(shards), ")")
            for value, shards in found], sep="; "))

    def said(field, show, what):
        kind, found = software[field]
        if kind == "one":
            return show(found)
        if kind == "mixed":
            return groups(found, show)
        if kind == "unrecorded":
            return unavailable(what, found)
        return None

    kind, found = software["pythonEnvironment"]
    also = _differing_libraries([value for value, _ in found]) if kind == "mixed" else ()

    def libraries(environment):
        return ", ".join(library_names(environment, also)) or None

    def run_libraries():
        if kind != "partial":
            return said("pythonEnvironment", libraries, "the libraries the run used")
        environment, why = found
        return join(libraries(environment), ", as its shards recorded them in ",
                    code("substrate.json"), ". Other libraries: ",
                    unavailable("the versions of the run's other libraries", why))

    # In this order: `unavailable` lists what is missing as it is asked.
    platform = said("platform", code, "the platform the run was made on")
    made = said("appVersion", code, "the software that made the run")
    phrases = {
        "platform": platform,
        "made": made,
        "libraries": run_libraries(),
        "mixed": MIXED_SOFTWARE if software["mixed"] else None,
        "merged": None}
    if software["merged"]:
        merger = software["merger"]
        parts = [code(merger["appVersion"]) if merger["appVersion"] else "not recorded"]
        if merger["platform"]:
            parts += [", on platform ", code(merger["platform"])]
        named = library_names(merger["pythonEnvironment"]) if merger["pythonEnvironment"] else []
        if named:
            parts += [", with ", ", ".join(named)]
        phrases["merged"] = join(*parts, ". The merge assembled the shards' records "
                                         "and generated none of them.")
    return phrases


def _methods(context):
    """methods.md, built only from stored facts."""
    study, run_name = context["study"], context["runName"]
    snapshot, config, report = context["snapshot"], context["config"], context["report"]
    loaded, observed = context["loaded"], context["loaded"]["observed"]
    missing = context["missing"]
    lines = []

    def say(text=""):
        lines.append(text)

    def unavailable(what, why):
        missing.append({"what": what, "why": why})
        return f"not available ({why})"

    # A run that is not completed is exported only when it is named, and is
    # never called completed: its status is said here, first.
    run_note = run_status_note(context.get("runStatus"))
    built_from = "completed run"
    if run_note:
        from ..experiment import source_snapshot
        built_from = (f"run that is {source_snapshot.status_words(context['runStatus'])}, "
                      "not a completed run")

    say(f"# Methods summary: {study}")
    say()
    say(f"Written by SteerLab {context['version']} on {context['date']} from one "
        f"{built_from}. Every statement below is taken from files that the run, "
        "its analysis, and its evaluation stored. Nothing was recalculated. Where "
        "a fact was not stored, this summary says it is not available. Adapt the "
        "wording for your own paper, and check it against your own records.")
    say()

    # -- what a reader must not miss, said first and again in its own section
    notices = []
    if snapshot.get("freezeForced"):
        notices.append("This study was frozen with force: some freeze checks were "
                       "skipped.")
    elif snapshot.get("status") not in (None, "frozen", "complete"):
        notices.append("This study was not frozen when the run was made.")
    exempt = [entry.get("condition") for entry in snapshot.get("capabilityBatteryNotApplied") or []
              if isinstance(entry, dict)]
    if exempt:
        notices.append("The capability battery was not applied to "
                       + _and(exempt) + ".")
    if notices:
        notices.append("The section \"Freeze status and identifying hashes\" below "
                       "gives the details.")
    if run_note:
        notices.insert(0, run_note)
    if notices:
        say("**Read this first.** " + " ".join(notices))
        say()

    # -- sources
    say("## What this export was built from")
    say()
    say(f"- Run: {_code('runs/' + run_name)}")
    owner = context["runStudy"]
    if owner and owner != study:
        say(f"- The run was generated under the study {_code(owner)}. It is "
            f"exported here with the analysis and evaluation made under {_code(study)}.")
    if context["analysisLabel"]:
        say(f"- Analysis: {_code(context['analysisLabel'])}")
    else:
        say("- Analysis: none found for this run, so effects.csv was not written.")
    if context["pairedName"]:
        say(f"- Paired judging: {_code('runs/' + context['pairedName'])}")
    if context["codingName"]:
        say(f"- Response coding: {_code('runs/' + context['codingName'])}")
    if not context["pairedName"] and not context["codingName"]:
        say("- Evaluation by judges: none found for this run.")
    say("- manifest.json in this folder lists every file that was read, with its "
        "SHA-256 hash.")
    say()

    # -- model and software
    say("## Model and software")
    say()
    models = observed["modelID"] or ([snapshot.get("modelID")] if snapshot.get("modelID") else [])
    revisions = observed["modelRevision"] or (
        [snapshot.get("modelRevision")] if snapshot.get("modelRevision") else [])
    if models:
        say(f"- Model: {_and(_code(m) for m in models)}")
    else:
        say("- Model: " + unavailable("the model", "the run does not name it"))
    if revisions:
        say(f"- Model revision: {_and(_code(r) for r in revisions)}")
    else:
        say("- Model revision: " + unavailable(
            "the model revision", "the run did not record one"))
    substrate = config.get("substrate") or (observed["engine"][0] if observed["engine"] else None)
    if substrate:
        say(f"- Engine: {_ENGINES.get(substrate, 'an engine this version does not know')} "
            f"(recorded as {_code(substrate)})")
    else:
        say("- Engine: " + unavailable("the engine", "the run has no config.json stamp"))
    backend = []
    if observed["device"]:
        backend.append("device " + _and(_code(d) for d in observed["device"]))
    precision = config.get("dtype") or (observed["dtype"][0] if observed["dtype"] else None)
    if precision:
        backend.append(f"numeric precision {_code(precision)}")
    # The software that made the run. For a run merged from shards that is
    # what the shards ran under, not the process that merged them, whose
    # stamp these three lines used to print (`run_software`).
    software = software_phrases(
        run_software(config, report, context.get("shardSubstrate")),
        code=_code, strong=lambda text: f"**{text}**",
        join=lambda *parts, sep="": sep.join(str(part) for part in parts),
        unavailable=unavailable)
    if software["platform"]:
        backend.append(f"platform {software['platform']}")
    say("- Back end: " + (", ".join(backend) if backend else unavailable(
        "the back end", "the run recorded no device, precision, or platform")))
    say("- Software that made the run: " + (software["made"] or unavailable(
        "the software version", "the run has no config.json stamp")))
    if software["libraries"]:
        say("- Libraries the run used: " + software["libraries"])
    # What differed between the shards' environments and that it was
    # accepted, where the merge recorded that; the plainer line otherwise.
    environment = environment_phrase(
        config, code=_code,
        join=lambda *parts, sep="": sep.join(str(part) for part in parts))
    if environment:
        say("- Mixed environment: " + environment)
    elif software["mixed"]:
        say("- Mixed software: " + software["mixed"])
    if software["merged"]:
        say("- Software that merged the shards: " + software["merged"])
    say()

    # -- design
    say("## Design")
    say()
    kind = snapshot.get("studyType") or snapshot.get("studyKind")
    if kind:
        say(f"- Kind of study: {_code(kind)}"
            + (" (baseline only)" if context.get("baselineOnly") else ""))
    if snapshot.get("experimentDescription"):
        say(f"- Description, as the researcher wrote it: {_one_line(str(snapshot['experimentDescription']))}")
    if snapshot.get("taskDescription"):
        say(f"- Task, as the researcher wrote it: {_one_line(str(snapshot['taskDescription']))}")
    responses = loaded["responses"]
    items = []
    per_condition, per_cell = {}, {}
    for record in responses:
        item = record.get("promptID")
        if item not in items:
            items.append(item)
        condition = str(record.get("condition", ""))
        per_condition[condition] = per_condition.get(condition, 0) + 1
        per_cell[(condition, item)] = per_cell.get((condition, item), 0) + 1
    prompts_file = snapshot.get("taskPromptsFile") or (
        observed["taskPromptsFile"][0] if observed["taskPromptsFile"] else None)
    prompts_hash = snapshot.get("taskPromptsHash") or (
        observed["taskPromptsHash"][0] if observed["taskPromptsHash"] else None)
    panel = any(_is_turn(record) for record in responses)
    if panel:
        say("- This is a multi-agent study: several seats speak in turn, and each "
            "response is one turn of a conversation.")
        if snapshot.get("multiAgentScenarioPath"):
            say(f"- Panel script: {_code(snapshot['multiAgentScenarioPath'])}"
                + (f", SHA-256 {_code(snapshot['multiAgentScenarioHash'])}"
                   if snapshot.get("multiAgentScenarioHash") else ""))
        say(f"- Turns in the script: {len(items)}. The text each speaker was given "
            "is in the prompt column of responses.csv.")
    elif prompts_file:
        say(f"- Task items: {len(items)}, from {_code(prompts_file)}"
            + (f", SHA-256 {_code(prompts_hash)}" if prompts_hash else "")
            + ". The text of every item is in the prompt column of responses.csv.")
    else:
        say(f"- Task items: {len(items)}. The task file is "
            + unavailable("the task file's name", "the run's settings do not name it")
            + "; the text of every item is in the prompt column of responses.csv.")
    counts = ", ".join(f"{name} {count}" for name, count in per_condition.items())
    say(f"- Responses: {len(responses)} in total" + (f" ({counts})" if counts else "") + ".")
    if panel:
        say(f"- Conversations: {context['conversations']}, one for each condition "
            "and play-through (transcripts/).")
    elif per_cell:
        low, high = min(per_cell.values()), max(per_cell.values())
        say("- Samples for each condition and item: "
            + (str(low) if low == high else f"between {low} and {high}") + ".")
    if loaded["readouts"]:
        say(f"- Readings of the answer options, taken without sampling: {len(loaded['readouts'])} "
            "(choice-readouts.csv).")
    for failure in loaded["failedConditions"]:
        say(f"- The condition {_code(failure.get('condition'))} produced no responses. "
            f"The run recorded this error: {_one_line(str(failure.get('error')))}")
    sampling = []
    temperatures = observed["temperature"] or (
        [snapshot["temperature"]] if "temperature" in snapshot else [])
    if temperatures:
        sampling.append("temperature " + _and(_number(t) for t in temperatures))
    for key, label in (("topP", "top-p"), ("topK", "top-k")):
        if observed[key]:
            sampling.append(f"{label} " + _and(_number(v) for v in observed[key]))
    if "maxTokens" in snapshot:
        sampling.append(f"at most {snapshot['maxTokens']} new tokens for each response")
    samples = config.get("samplesPerItem") or snapshot.get("samplesPerItem")
    if samples:
        sampling.append(_samples_text(samples, snapshot))
    policy = _seed_policy_text(config, snapshot, observed)
    if policy:
        sampling.append(policy)
    if snapshot.get("seeds"):
        sampling.append("declared seeds " + _and(snapshot["seeds"]))
    if snapshot.get("reasoningEffort"):
        sampling.append(f"reasoning effort {_code(snapshot['reasoningEffort'])}")
    if snapshot.get("reasoningMaxTokens"):
        sampling.append(f"at most {snapshot['reasoningMaxTokens']} reasoning tokens")
    mode = snapshot.get("promptMode") or (observed["promptMode"][0] if observed["promptMode"] else None)
    if mode:
        sampling.append(f"prompt mode {_code(mode)}")
    say("- Sampling settings: " + ("; ".join(sampling) if sampling else unavailable(
        "the sampling settings", "the run has no settings snapshot")) + ".")
    if snapshot.get("systemPrompt"):
        say(f"- System prompt for every condition: \"{_one_line(str(snapshot['systemPrompt']))}\"")
    elif snapshot:
        say("- System prompt: none declared for the study.")
    truncation = report.get("truncation") if isinstance(report.get("truncation"), dict) else None
    if truncation and truncation.get("classified") is not None:
        say(f"- Responses cut off at a token limit: {truncation.get('lengthStopped')} of "
            f"{truncation.get('classified')}, as the engine counted them.")
    say()

    # -- conditions
    say("## Conditions")
    say()
    declared = [c.get("name") for key in ("conditions", "variantConditions")
                for c in snapshot.get(key) or [] if isinstance(c, dict)]
    latent = snapshot.get("saeLatentConditions")
    declared += [c.get("name") for c in (latent if isinstance(latent, list) else [])
                 if isinstance(c, dict)]
    names = list(per_condition)
    names.sort(key=lambda name: name != "baseline")
    for name in names:
        say(f"- **{name}**: {_describe_condition(name, snapshot)}")
    for name in declared:
        if name and name not in per_condition and not any(
                f.get("condition") == name for f in loaded["failedConditions"]):
            say(f"- **{name}**: declared for the study, and the run holds no "
                "responses for it.")
    if not names:
        say("- " + unavailable("the conditions", "the run holds no responses"))
    shown, scored, unscored = battery_findings(names, report, snapshot)
    if shown:
        say()
        say("Capability battery (a set of unrelated questions, scored under each "
            "condition to check that the intervention did not damage other abilities):")
        say()
        for name, block in scored.items():
            say(f"- {name}: accuracy {_number(block.get('accuracy'))} on "
                f"{block.get('itemCount')} items, as the engine scored it.")
        for line in unscored:
            say("- " + line)
    else:
        # The same fact the results page states for such a run.
        say()
        say("No capability battery was run for this study."
            + (" " + BASELINE_ONLY_BATTERY if context.get("baselineOnly") else ""))
    say()

    # -- outcomes
    say("## Outcomes and how each was measured")
    say()
    primary = next((snapshot[key] for key in PRIMARY_OUTCOME_KEYS if snapshot.get(key)), None)
    if isinstance(primary, dict):
        primary = primary.get("name") or primary.get("outcome") or json.dumps(primary, sort_keys=True)
    if primary:
        say(f"- Primary outcome, declared by the researcher before the run: {_code(primary)}.")
    else:
        say("- Primary outcome: the study's settings declare none.")
    instruments = snapshot.get("outcomeInstruments")
    if instruments:
        say("- Instruments declared for the study: " + _and(_code(i) for i in instruments) + ".")
    if snapshot.get("numericParser"):
        say(f"- Numbers were read from responses with the parser {_code(snapshot['numericParser'])}"
            + (f" (parser registry SHA-256 {_code(snapshot['parserRegistryHash'])})"
               if snapshot.get("parserRegistryHash") else "") + ".")
    if snapshot.get("reasoningStyleTaxonomyPath"):
        say(f"- Reasoning-style features use the taxonomy {_code(snapshot['reasoningStyleTaxonomyPath'])}"
            + (f" (SHA-256 {_code(snapshot['reasoningStyleTaxonomyHash'])})"
               if snapshot.get("reasoningStyleTaxonomyHash") else "") + ".")
    outcomes = context["outcomes"]
    if outcomes:
        say("- Outcomes in effects.csv:")
        for name in outcomes:
            say(f"  - {_code(name)}: {_describe_outcome(name)}.")
    elif context.get("baselineOnly") and context["effectsSource"] is not None:
        say("- Outcomes compared between conditions: none. " + BASELINE_ONLY_EFFECTS
            + " responses.csv holds the outcomes the run recorded for each response.")
    else:
        say("- Outcomes compared between conditions: " + NOT_AVAILABLE_NO_ANALYSIS)
    if context["pairedName"]:
        say("- Judged outcome: which response each judge preferred, the condition's "
            "or the baseline's (the outcome column of judgments.csv).")
    if context["codingName"]:
        coded = [field.get("name") for field in context["codingReport"].get("fields") or []
                 if isinstance(field, dict) and field.get("name")]
        say("- Coded outcomes: the rubric's fields, coded by the judges for each "
            "response (codings.csv)" + (": " + _and(_code(name) for name in coded) if coded else "") + ".")
    say("- codebook.md describes every column of every table, including the "
        "outcomes recorded for each response.")
    say()

    # -- judging
    say("## Judges and rubric")
    say()
    if not context["pairedName"] and not context["codingName"]:
        say("No evaluation by judges was found for this run, so this export has no "
            "judgments. If the study was meant to be judged, evaluate the run and "
            "export again.")
        if snapshot.get("judges"):
            say()
            say("The study's settings declare these judges: "
                + _and(_code(j.get("name")) for j in snapshot["judges"] if isinstance(j, dict)) + ".")
    for kind, name, rows_key, label in (
            ("paired", context["pairedName"], "judgmentRows", "judgments.csv"),
            ("coding", context["codingName"], "codingRows", "codings.csv")):
        if not name:
            continue
        evaluation = context[kind + "Report"]
        rows = context[rows_key]
        if kind == "paired":
            say("Paired judging: each judge saw a condition's response and the "
                "baseline's response to the same item, in varied order and without "
                "being told which was which, and chose the one that better met the "
                "rubric, or a tie.")
        else:
            say("Response coding: each judge coded one response at a time against "
                "the rubric's fields, without being told its condition.")
        say()
        details = _judge_details(evaluation)
        judge_names = [j["name"] if isinstance(j, dict) else j for j in evaluation.get("judges") or []]
        for judge in judge_names:
            entry = details.get(judge, {})
            row = next((r for r in rows if r.get("judge") == judge), {})
            facts = [f"kind {_code(entry.get('kind') or row.get('judgeKind'))}"
                     if (entry.get("kind") or row.get("judgeKind")) else None,
                     f"model {_code(entry.get('requestedModel') or row.get('judgeModel'))}"
                     if (entry.get("requestedModel") or row.get("judgeModel")) else None,
                     f"revision {_code(entry.get('revision') or row.get('judgeRevision'))}"
                     if (entry.get("revision") or row.get("judgeRevision")) else None,
                     f"provider {_code(entry.get('provider') or row.get('judgeProvider'))}"
                     if (entry.get("provider") or row.get("judgeProvider")) else None]
            facts = [fact for fact in facts if fact]
            say(f"- Judge {_code(judge)}: " + (", ".join(facts) if facts else "details not recorded") + ".")
        if not judge_names and evaluation.get("judgeModel"):
            say(f"- Judge model: {_code(evaluation['judgeModel'])}.")
        rubric = evaluation.get("judgeRubricFile") or evaluation.get("rubricFile")
        rubric_hash = evaluation.get("judgeRubricHash") or evaluation.get("rubricHash")
        if rubric:
            say(f"- Rubric: {_code(rubric)}" + (f", SHA-256 {_code(rubric_hash)}" if rubric_hash else "") + ".")
        else:
            say("- Rubric: " + unavailable("the rubric file", "the evaluation does not name one") + ".")
        noncompliant = sum(1 for row in rows if row.get("noncompliant"))
        say(f"- Rows in {label}: {len(rows)}, of which {noncompliant} "
            f"{'is' if noncompliant == 1 else 'are'} marked noncompliant (the judge "
            "answered without a usable result).")
        subsample = evaluation.get("sampling")
        if isinstance(subsample, dict):
            say(f"- The judges coded a seeded subsample, not every response: "
                f"{subsample.get('sampledRecords')} of {subsample.get('sourceRecords')} "
                f"responses, {subsample.get('samplePerCondition')} for each condition, "
                f"drawn with seed {_code(subsample.get('sampleSeed'))}.")
        for entry in evaluation.get("agreement") or evaluation.get("judgeAgreement") or []:
            if not isinstance(entry, dict):
                continue
            pair = entry.get("judges") or [entry.get("judgeA"), entry.get("judgeB")]
            say(f"- Agreement between {_and(_code(j) for j in pair)}, as the engine "
                f"computed it over {entry.get('n', entry.get('items'))} shared pairs: "
                f"proportion in agreement {_stored(entry.get('percentAgreement'))}, "
                f"Cohen's kappa {_stored(entry.get('kappa'))}.")
        agreement = evaluation.get("fieldAgreement")
        if isinstance(agreement, list) and agreement:
            say("- Agreement between judges on each rubric field, as the engine computed it:")
            for entry in agreement:
                if isinstance(entry, dict):
                    parts = [f"{label} {_stored(entry[key])}" for key, label in
                             (("percentAgreement", "proportion in agreement"),
                              ("kappa", "Cohen's kappa"),
                              ("meanAbsoluteDifference", "mean absolute difference"))
                             if entry.get(key) is not None]
                    say(f"  - {_code(entry.get('field'))}, {entry.get('judgeA')} and "
                        f"{entry.get('judgeB')}, over {entry.get('n')} shared responses: "
                        + (", ".join(parts) if parts else "no statistic recorded") + ".")
        elif evaluation.get("fieldAgreementAbsentReason"):
            say("- Agreement between judges: not available. "
                + _one_line(str(evaluation["fieldAgreementAbsentReason"])))
        for flag, text in (("epochUnverified", "The evaluation accepted a run that carries no stamp of the study's settings, so it could not confirm the run matches them."),
                           ("measurementDrift", None)):
            if evaluation.get(flag):
                say("- " + (text or "The study's judging settings changed after the run was "
                            f"generated. The evaluation recorded: {_one_line(str(evaluation[flag]))}"))
        say()
    if not context["pairedName"] and not context["codingName"]:
        say()

    # -- exclusions
    say("## Exclusions")
    say()
    stamps = [(label, stamp) for label, stamp in context["exclusions"] if isinstance(stamp, dict)]
    rules = snapshot.get("exclusionRules")
    if stamps:
        for label, stamp in stamps:
            say(f"{label} applied the study's declared exclusion rules and removed "
                f"{stamp.get('excludedRecords')} record{'s' if stamp.get('excludedRecords') != 1 else ''}.")
            say()
            for rule in stamp.get("rules") or []:
                if isinstance(rule, dict):
                    described = _one_line(str(rule.get("description") or "no description recorded"))
                    say(f"- Rule {_code(rule.get('rule'))}: {described}"
                        + ("" if described.endswith((".", "!", "?")) else "."))
            for condition, by_rule in (stamp.get("excludedByRule") or {}).items():
                if isinstance(by_rule, dict):
                    removed = ", ".join(f"{rule} {count}" for rule, count in by_rule.items())
                    kept = (stamp.get("survivingN") or {}).get(condition)
                    considered = (stamp.get("consideredN") or {}).get(condition)
                    say(f"- {condition}: {considered} records considered; removed by rule: "
                        f"{removed or 'none'}; {kept} kept.")
            if stamp.get("note"):
                say(f"- The engine's note: {_one_line(str(stamp['note']))}")
            say()
        say("Excluded records stay in the run and in responses.csv. The engine does "
            "not record which individual records it excluded, only the counts above.")
    elif rules:
        say("The study declares exclusion rules ("
            + _and(_code(r.get("rule")) for r in rules if isinstance(r, dict))
            + "), and how many records they removed is "
            + unavailable("the exclusion counts", "no analysis or evaluation of this run "
                          "recorded them") + ".")
    elif snapshot:
        say("The study declares no exclusion rules, so no records were excluded.")
    else:
        say("Whether the study declares exclusion rules is "
            + unavailable("the exclusion rules", "the run has no settings snapshot")
            + ". No analysis or evaluation of this run recorded an exclusion.")
    say()

    # -- statistics
    say("## Statistics")
    say()
    if context["effectsSource"] is None:
        say("No analysis of this run was found, so this export has no effect "
            "estimates. Analyze the run, then export again.")
    elif context.get("baselineOnly") and not context["effectRows"]:
        say(BASELINE_ONLY_EFFECTS + " Nothing was compared, so no estimate, "
            "interval, or test applies. effects.csv has its columns and no rows.")
    else:
        source = context["effectsSource"]
        say("The engine compared each condition with the baseline on each outcome. "
            "effects.csv copies its results without recalculating them.")
        say()
        say("- Estimate: the mean of the paired differences, condition minus "
            "baseline, where a pair is the same unit of analysis measured under "
            "both.")
        for line in unit_lines(context):
            say(line)
        say("- Interval: a bootstrap confidence interval for the estimate. The "
            "number of bootstrap resamples, the random seed, and the confidence "
            "level are " + unavailable(
                "the bootstrap settings", "the analysis files do not record them; "
                "they are fixed by the software version named above") + ".")
        if source["p_value"] or source["test_statistic"]:
            say("- Test: the Wilcoxon signed-rank test on the paired differences.")
        else:
            say("- Test: " + unavailable("the significance test", "the analysis stored none") + ".")
        corrections = context["corrections"]
        if corrections:
            named = {"bh": "Benjamini-Hochberg (false discovery rate)", "holm": "Holm"}
            say("- Correction for multiple comparisons: "
                + _and(named.get(c, c) for c in corrections)
                + ", applied to each outcome separately, across conditions.")
        else:
            say("- Correction for multiple comparisons: none recorded.")
        if context["strataRows"]:
            say(f"- effects-by-stratum.csv holds {context['strataRows']} further rows, "
                "one for each subgroup of the items. Rows marked diagnostic describe "
                "the samples of one item and are not tests.")
        if context.get("choiceReread"):
            from ..experiment import choice_reread
            say("- Choices: " + choice_reread.sentence(context["choiceReread"])
                + " Every choice outcome and exclusion in effects.csv uses the re-read "
                "choices; responses.csv shows them as the run stored them.")
        for flag, text in (("epochUnverified", "The analysis accepted a run that carries no stamp of the study's settings, so it could not confirm the run matches them."),):
            if context["analysisFlags"].get(flag):
                say("- " + text)
        if context["analysisFlags"].get("measurementDrift"):
            say("- The study's measurement settings changed after the run was "
                "generated. The analysis recorded: "
                + _one_line(str(context["analysisFlags"]["measurementDrift"])))
        if context["analysisFlags"].get("sourceSnapshot"):
            from ..experiment import source_snapshot
            say("- Source records: " + source_snapshot.sentence(
                context["analysisFlags"]["sourceSnapshot"], context["runName"]))
    say()

    # -- freeze and integrity
    say("## Freeze status and identifying hashes")
    say()
    status = snapshot.get("status")
    if snapshot.get("freezeForced"):
        skipped = recorded_gates_skipped(snapshot)
        say("- **This study was frozen with force.** Freezing fixes a study's "
            "settings before any behavior is measured, and it normally requires "
            "every check to pass. Here these checks were skipped: "
            + (_and(f"{_GATES.get(g, 'a check')} ({_code(g)})" for g in skipped)
               if skipped else "none (every check would have passed)"
               if skipped == [] else "not available (the settings do not list them)")
            + ". The study's settings record the forced freeze and the skipped "
            "checks permanently. Report which checks were skipped wherever you "
            "report these results.")
    elif status in ("frozen", "complete"):
        say("- The study was frozen before this run, with " + clean_freeze_phrase(snapshot)
            + (f" (frozen at {snapshot['frozenAt']})" if snapshot.get("frozenAt") else "") + ".")
    elif status:
        say(f"- **The study was not frozen when this run was made** (its status was "
            f"{_code(status)}). Its settings were not fixed before behavior was measured.")
    else:
        say("- Freeze status: " + unavailable(
            "the freeze status", "the run's settings snapshot does not record it"
            if snapshot else "the run has no settings snapshot"))
    for entry in snapshot.get("capabilityBatteryNotApplied") or []:
        if isinstance(entry, dict):
            say("- **Capability battery exemption.** " + _battery_sentence(entry))
    stamped = context["experimentHash"]
    say("- Hash of the study's settings, as stamped on the run: "
        + (_code(stamped) if stamped else unavailable(
            "the run's settings hash", "the run carries no stamp")))
    for key, label in (("freezeHash", "Freeze hash"), ("gitCommit", "Workspace git commit at freeze"),
                       ("appVersion", "Software that froze the study")):
        if snapshot.get(key):
            say(f"- {label}: {_code(snapshot[key])}")
    if config.get("createdAt"):
        # A merged run's stamp is written by the merge, after every shard has
        # finished: its time is the merge's, and was printed as the run's start.
        say(f"- {stamp_time_label(config, report)}: {config['createdAt']}")
    say()

    # -- not available
    say("## What is not available")
    say()
    seen, unique = set(), []
    for entry in missing:
        if entry["what"] not in seen:
            seen.add(entry["what"])
            unique.append(entry)
    if unique:
        for entry in unique:
            say(f"- {entry['what']}: {entry['why']}.")
    else:
        say("Nothing this summary looks for was missing from the run.")
    say()
    return "\n".join(lines)


NOT_AVAILABLE_NO_ANALYSIS = "not available (no analysis of this run was found)."


def _stored(value):
    return "not recorded" if value is None else _number(value)


def _battery_sentence(entry):
    """The engines' own sentence for a battery exemption, so the export says
    exactly what freeze said."""
    condition, reason = str(entry.get("condition", "?")), str(entry.get("reason", ""))
    try:
        from ..experiment import freeze_policy
        return freeze_policy.battery_not_applied_sentence(condition, reason)
    except Exception:  # noqa: BLE001 - the summary must not fail on an import
        return (f"The capability battery was not applied to {condition} (recorded "
                f"reason: {reason}). This study has no capability control for that agent.")


def recorded_gates_skipped(snapshot):
    """The gates a forced freeze skipped, exactly as the settings record them:
    a list (empty when force skipped nothing that would have failed), or
    None when the settings carry no list at all."""
    value = snapshot.get("forcedGatesSkipped")
    return [str(gate) for gate in value] if isinstance(value, list) else None


def _battery_exemptions(report, snapshot):
    """The battery-not-applied entries the run's own files record: the run's
    report.json first, then the study's settings snapshot. Never inferred: a
    run whose files stamp no exemption is said to have none."""
    battery = report.get("capabilityBatteryNotApplied") or snapshot.get("capabilityBatteryNotApplied")
    return [entry for entry in (battery if isinstance(battery, list) else [])
            if isinstance(entry, dict)]


def clean_freeze_phrase(snapshot):
    """How a study frozen without force is described: every freeze check
    passed, or, when a check did not apply to part of the study (a stamped
    battery exemption), every check that applies."""
    if _battery_exemptions({}, snapshot):
        return "every freeze check that applies passed"
    return "every freeze check passed"


def no_battery_reading_sentence(condition, entry=None):
    """The line for an executed condition the run's battery did not score,
    with the recorded reason when the run's files carry one."""
    said = f"No capability battery reading was recorded for {condition}."
    return said + " " + _battery_sentence(entry) if isinstance(entry, dict) else said


def battery_findings(executed, report, snapshot):
    """What the run's own files say about the capability battery, for the
    export and the results page alike: ``(shown, scored, lines)``.

    ``shown`` is whether there is a battery section at all: the run's battery
    scored some condition, or the study stamps a condition it was not applied
    to. ``scored`` maps each condition the battery scored to its block.
    ``lines`` holds one sentence for every EXECUTED condition with no scored
    row — "No capability battery reading was recorded for X", followed by the
    engines' own sentence when an exemption is recorded for it — and then the
    sentence for any stamped condition the run did not execute. Derived from
    the run's report and settings snapshot alone, so an older run (one frozen
    with force before the exemption existed, say) gains the lines without any
    claim that a newer exemption applied to it."""
    conditions = report.get("conditions") if isinstance(report.get("conditions"), dict) else {}
    scored = {name: block["capabilityBattery"] for name, block in conditions.items()
              if isinstance(block, dict) and isinstance(block.get("capabilityBattery"), dict)}
    exemptions = _battery_exemptions(report, snapshot)
    shown = bool(scored or exemptions)
    if not shown:
        return False, scored, []
    by_condition = {str(entry.get("condition", "?")): entry for entry in exemptions}
    lines = [no_battery_reading_sentence(name, by_condition.get(name))
             for name in executed if name not in scored]
    lines += [_battery_sentence(entry) for name, entry in by_condition.items()
              if name not in scored and name not in executed]
    return True, scored, lines


# --- the codebook --------------------------------------------------------------


def _codebook(study, tables, transcripts):
    lines = [f"# Codebook: {study}", "",
             "Every column of every table in this folder, in a sentence each.", "",
             "## Reading the tables", "",
             "- The tables are comma-separated text in UTF-8, with one header row and "
             "no comment lines. They open in R, Stata, SPSS, and spreadsheet programs. "
             "In a spreadsheet, import the file as UTF-8 text if accented characters "
             "look wrong.",
             "- An empty cell means the run did not record the value. It never means zero.",
             "- Yes and no are written as 1 and 0.",
             f"- A line break inside a text cell is written as{LINE_BREAK_MARK}(a "
             "paragraph mark with a space on each side), so that every row stays on "
             "one line. Replace the mark with a line break to restore the text as "
             "recorded. The run's own files hold the text unchanged.",
             "- Text is otherwise written as recorded. A spreadsheet may read a cell "
             "that begins with =, +, -, or @ as a formula; import the column as text "
             "if that matters.",
             "- Numbers are copied from what the engine stored. Nothing in these "
             "tables was recalculated.", ""]
    for table in tables:
        lines += [f"## {table.file}", "",
                  f"{table.title}. Each row is {table.row_is}. Rows: {len(table.rows)}.", "",
                  "| Column | Meaning |", "|---|---|"]
        lines += [f"| `{name}` | {meaning} |" for name, meaning, _ in table.columns]
        lines.append("")
        for note in table.notes:
            lines += [note, ""]
    if transcripts:
        lines += ["## transcripts/", "",
                  f"One text file for each of the {transcripts} conversations, named "
                  "after the condition and the replicate. Each file gives the turns in "
                  "order, with the speaker and the text exactly as recorded, line "
                  "breaks included. transcripts/turns.csv holds the same turns as a "
                  "table.", ""]
    lines += ["## Other files", "",
              "- `methods.md`: a plain-language account of how the results were "
              "produced, built from the run's stored facts.",
              f"- `{REPORT_PAGE}`: the same results as one readable page, which "
              "opens in any web browser and can be sent to a colleague as it "
              "is. It holds no response text.",
              "- `manifest.json`: every file this export was built from, with its "
              "SHA-256 hash, and every file it wrote.", ""]
    return "\n".join(lines)


#: The readable page an export carries, drawn by ``reports.study_results``
#: from the same reading as every other file here.
REPORT_PAGE = "report.html"


# --- reading a study's stored results once -------------------------------------


def selected_run(root, study, *, run=None, client=PYTHON_CLIENT):
    """The run a request names, after the checks every reader makes: the
    workspace's absolute path, the run's directory name, and the steps for
    the client that asked. Raises :class:`ResultsExportRefusal`."""
    if client not in CLIENTS:
        client = PYTHON_CLIENT
    root = os.path.abspath(root)
    steps = _steps(client, study)
    _check_study_name(study, steps)
    return root, _select_run(root, study, run, steps, client), steps


def read_results(root, study, *, run=None, client=PYTHON_CLIENT, now=None):
    """Everything a completed run, its analysis, and its evaluation stored,
    read once, for any reader that shows it (the export, the results page).

    Nothing is written and nothing is recalculated. ``run`` is chosen exactly
    as :func:`export_results` chooses it. The answer is a dictionary: the
    tables and summaries the export writes, the facts they were built from
    (``context``), the normalized effect rows, what was read with its hashes
    (``sources``), and what the run did not store (``missing``).
    """
    root, run_name, steps = selected_run(root, study, run=run, client=client)
    now = (now or datetime.now(timezone.utc)).astimezone()
    return _collect(root, study, run_name, steps, now)


def _collect(root, study, run_name, steps, now):
    """Read one run with its newest analysis and evaluation. The one reader."""
    runs_root = _runs_root(root)
    run_directory = os.path.join(runs_root, run_name)
    sources = _Sources(root)
    missing = []

    # The run's state, read BEFORE its records, as an analysis reads it: a
    # run that completes between the two reads is then said to be unfinished,
    # never completed over records that were not all there.
    run_state = _run_status(run_directory)

    # The run.
    loaded = _load_generations(os.path.join(run_directory, "generations.jsonl"), sources)
    report = sources.json(os.path.join(run_directory, "report.json"), "run") or {}
    config = sources.json(os.path.join(run_directory, "config.json"), "run") or {}
    snapshot = sources.json(os.path.join(run_directory, "experiment.json"), "run")
    if not isinstance(snapshot, dict):
        snapshot = {}
        missing.append({"what": "the study's settings as the run saw them",
                        "why": "the run directory has no experiment.json snapshot"})
    if not isinstance(report, dict):
        report = {}
    if not isinstance(config, dict):
        config = {}
    # Read for no other run, so that no other run's list of sources changes.
    shard_substrate = (
        sources.json(os.path.join(run_directory, "substrate.json"), "run")
        if merged_without_a_shard_record(config, report) else None)
    stamp = sources.text(os.path.join(run_directory, "experiment-hash.txt"), "run")
    experiment_hash = (stamp or "").strip() or config.get("experimentHash") or (
        loaded["observed"]["experimentHash"][0] if loaded["observed"]["experimentHash"] else None)

    tables = [_responses_table(study, run_name, loaded)]
    if loaded["readouts"]:
        tables.append(_readouts_table(study, run_name, loaded))
    if loaded["unreadableLines"]:
        missing.append({"what": f"{loaded['unreadableLines']} line(s) of generations.jsonl",
                        "why": "they could not be read as JSON records"})

    # The analysis: the newest analysis directory of this run whose snapshot
    # matches it (_find_analysis_and_snapshot), or the run's own effect table
    # (the Mac engine writes one beside the generations).
    found = _find_analysis_and_snapshot(root, study, run_name)
    analysis_name, snapshot_verdict = found if found else (None, None)
    effects_directory = None
    if analysis_name:
        effects_directory = os.path.join(runs_root, analysis_name)
    elif os.path.isfile(os.path.join(run_directory, "effect-sizes.csv")):
        effects_directory = run_directory
    analysis_label = _relative(effects_directory, root) if effects_directory else None
    effects_source, outcomes, corrections, units = None, [], [], []
    unit_recorded, strata_rows, analysis_flags, unit_sources = False, 0, {}, set()
    exclusions, effect_rows, stamped_unit = [], [], None
    # Light, and read only when an analysis re-read the run's choices.
    from ..experiment import choice_reread
    choice_reread_stamp = None
    if effects_directory:
        role = "analysis" if analysis_name else "run"
        text = sources.text(os.path.join(effects_directory, "effect-sizes.csv"), role) or ""
        rows, effects_source = _read_effects(text)
        effect_rows = rows
        # The engine that made the table, as the directory holding it names
        # it: the analysis's own config.json, or the run's.
        effects_config = config
        if analysis_name:
            effects_config = sources.json(os.path.join(effects_directory, "config.json"), role)
            unit_stamp = sources.json(os.path.join(effects_directory, "unit-of-analysis.json"), role)
            if isinstance(unit_stamp, dict):
                stamped_unit = unit_stamp.get("unitOfAnalysis")
            analysis_report = sources.json(os.path.join(effects_directory, "analysis.json"), role)
            if isinstance(analysis_report, dict):
                analysis_flags = {k: analysis_report[k] for k in ("epochUnverified", "measurementDrift")
                                  if analysis_report.get(k)}
            for flag, file in (("epochUnverified", "epoch-unverified.json"),
                               ("measurementDrift", "measurement-drift.json")):
                stamp_file = sources.json(os.path.join(effects_directory, file), role)
                if isinstance(stamp_file, dict) and stamp_file.get(flag):
                    analysis_flags[flag] = stamp_file[flag]
            # An analysis of an earlier snapshot of this run (a checkpoint's,
            # before the run was continued) is copied as it is, and said so:
            # in the flags, beside the effects, and as what is not available.
            # One that could not be compared with the run's records is said
            # to be that in the same places, and is not a fault of the
            # analysis: nothing is listed as missing, and no re-analysis is
            # asked for.
            from ..experiment import source_snapshot
            snapshot_line = source_snapshot.sentence(snapshot_verdict or {}, run_name)
            if snapshot_line:
                analysis_flags["sourceSnapshot"] = snapshot_verdict
            if snapshot_line and snapshot_verdict["state"] in source_snapshot.NOTEWORTHY:
                missing.append({
                    "what": "effects over the run's current records",
                    "why": snapshot_line,
                    "repair": steps["analyzeRun"].replace("{run}", run_name)
                              + f", then {steps['export']}"})
            stamp_file = sources.json(os.path.join(effects_directory, "exclusions.json"), role)
            if stamp_file is None and isinstance(analysis_report, dict):
                stamp_file = analysis_report.get("exclusions")
            exclusions.append(("The analysis", stamp_file))
            # `analyze --reread-choices`: the analysis read every stored
            # choice again; shown as stored, never recounted here.
            reread = sources.json(os.path.join(effects_directory, choice_reread.STAMP_FILE), role)
            if isinstance(reread, dict) and isinstance(reread.get("total"), dict):
                choice_reread_stamp = reread
                tables[0].notes.append(
                    "parsed_choice and parsed_choice_failed hold the choices as the run stored "
                    "them. The analysis whose effects this export copies read them again: "
                    + choice_reread.sentence(reread) + " Its effects use the re-read choices; "
                    "choice-reread.json in the analysis directory counts the changes per "
                    "condition and lists a few of the records that changed.")
        else:
            stamped_unit = report.get("unitOfAnalysis")
            exclusions.append(("The run's own analysis", report.get("exclusions")))
        if not isinstance(stamped_unit, str) or not stamped_unit:
            stamped_unit = None
        resolve_units(rows, stamped_unit, paired_items(loaded), samples_per_item(loaded),
                      engine_pairing(effects_config))
        pooled, strata = _effects_tables(
            study, run_name, os.path.basename(effects_directory), rows,
            effects_source, stamped_unit)
        if analysis_flags.get("sourceSnapshot"):
            pooled.notes.append(snapshot_line)
        if is_baseline_only(snapshot) and not rows:
            pooled.notes.append(BASELINE_ONLY_EFFECTS + " This table has no rows; "
                                "responses.csv holds what the run recorded for the "
                                "baseline.")
        tables.append(pooled)
        if strata.rows:
            tables.append(strata)
        strata_rows = len(strata.rows)
        pooled_rows = [row for row in rows if row["stratify_by"] in ("", "pooled")]
        for row in pooled_rows:
            if row["outcome"] and row["outcome"] not in outcomes:
                outcomes.append(row["outcome"])
            if row["correction"] and row["correction"] not in corrections:
                corrections.append(row["correction"])
            if row["unit_resolved"] not in units:
                units.append(row["unit_resolved"])
            unit_sources.add(row["unit_source"])
        unit_recorded = bool(units) and unit_sources == {"recorded"}
    else:
        missing.append({"what": "effects.csv",
                        "why": "no analysis of this run was found; analyze the run, "
                               "then export again",
                        # Named: a bare analyze reads the newest COMPLETED run,
                        # which need not be this one.
                        "repair": steps["analyzeRun"].replace("{run}", run_name)
                                  + f", then {steps['export']}"})

    # The evaluations: the newest completed one of each kind for this run.
    context_rows = {"judgmentRows": [], "codingRows": []}
    reports = {"paired": {}, "coding": {}}
    names = {}
    for kind, (report_name, rows_name) in _EVALUATION_KINDS.items():
        name = _find_evaluation(root, study, run_name, kind)
        names[kind] = name
        if not name:
            continue
        directory = os.path.join(runs_root, name)
        evaluation = sources.json(os.path.join(directory, report_name), "evaluation")
        evaluation = evaluation if isinstance(evaluation, dict) else {}
        rows, unreadable = _read_rows(os.path.join(directory, rows_name), sources, "evaluation")
        if unreadable:
            missing.append({"what": f"{unreadable} line(s) of {rows_name}",
                            "why": "they could not be read as JSON records"})
        reports[kind] = evaluation
        if kind == "paired":
            context_rows["judgmentRows"] = rows
            tables.append(_judgments_table(study, run_name, name, rows, evaluation))
        else:
            context_rows["codingRows"] = rows
            tables.append(_codings_table(study, run_name, name, rows, evaluation))
        stamp_file = sources.json(os.path.join(directory, "exclusions.json"), "evaluation")
        if stamp_file is None:
            stamp_file = evaluation.get("exclusions")
        exclusions.append(("The evaluation", stamp_file))
    if not any(names.values()) and (snapshot.get("judges") or snapshot.get("judgeRubricFile")):
        missing.append({"what": "judgments.csv",
                        "why": "the study declares judges, and no completed evaluation "
                               "of this run was found; evaluate the run, then export again",
                        "repair": f"{steps['evaluate']}, then {steps['export']}"})

    # Transcripts, for a multi-agent study.
    conversations = _conversations(study, run_name, loaded["responses"])
    if conversations:
        tables.append(_turns_table(study, run_name, conversations))

    from .. import __version__
    context = {
        "study": study, "runName": run_name, "runStudy": _experiment_of(run_directory),
        "runStatus": run_state,
        "snapshot": snapshot, "config": config, "report": report, "loaded": loaded,
        "shardSubstrate": shard_substrate if isinstance(shard_substrate, dict) else None,
        "missing": missing, "version": __version__, "date": now.strftime("%Y-%m-%d"),
        "conversations": len(conversations),
        "analysisLabel": analysis_label, "pairedName": names["paired"],
        "codingName": names["coding"], "pairedReport": reports["paired"],
        "codingReport": reports["coding"], "outcomes": outcomes,
        "corrections": corrections, "units": units, "unitRecorded": unit_recorded,
        "unitSources": sorted(unit_sources),
        "strataRows": strata_rows, "effectsSource": effects_source,
        "analysisFlags": analysis_flags, "exclusions": exclusions,
        "analysisSourceSnapshot": snapshot_verdict,
        "choiceReread": choice_reread_stamp,
        "experimentHash": experiment_hash, "effectRows": effect_rows,
        "stampedUnit": stamped_unit,
        "baselineOnly": is_baseline_only(snapshot), **context_rows,
    }
    # Writing the summary also completes ``missing``: every fact it looks
    # for and does not find is added there, so any reader that shows
    # ``missing`` lists exactly what the summary says is not available.
    methods = _methods(context)
    seen, not_available = set(), []
    for entry in missing:
        if entry["what"] not in seen:
            seen.add(entry["what"])
            not_available.append(entry)
    return {"study": study, "runName": run_name, "context": context, "methods": methods,
            "tables": tables, "conversations": conversations, "sources": sources.entries,
            "notAvailable": not_available, "names": names, "version": __version__}


def export_results(root, study, *, run=None, out=None, client=PYTHON_CLIENT, now=None):
    """Export ``study``'s results from the workspace at ``root``.

    ``run`` names a run directory (absolute, relative to the workspace, or a
    bare directory name under ``runs/``); absent, the newest completed run is
    used, with its newest analysis (one of its current records first) and
    evaluation. ``out`` names a new or
    empty destination folder; absent, a new folder under ``exports/`` in the
    workspace. A relative ``out`` is taken from the workspace root.

    Returns a JSON-ready description of what was written. Raises
    :class:`ResultsExportRefusal` before anything is written when the request
    cannot be met.
    """
    # The folder's name and the summary's date are for a person, so they use
    # the local calendar; the manifest's timestamp is UTC.
    now = (now or datetime.now(timezone.utc)).astimezone()
    root, run_name, steps = selected_run(root, study, run=run, client=client)
    target = _destination(root, study, out, steps, now)

    stored = _collect(root, study, run_name, steps, now)
    context, tables, conversations = stored["context"], stored["tables"], stored["conversations"]
    snapshot, config = context["snapshot"], context["config"]
    names, not_available = stored["names"], stored["notAvailable"]
    analysis_label, experiment_hash = context["analysisLabel"], context["experimentHash"]
    __version__ = stored["version"]
    codebook = _codebook(study, tables, len(conversations))

    files = {table.file: table.csv_text() for table in tables}
    for conversation in conversations:
        files[f"transcripts/{conversation['name']}.txt"] = _transcript_text(
            study, run_name, conversation)
    files["methods.md"] = stored["methods"]
    files["codebook.md"] = codebook
    # The readable page, drawn from this same reading: byte for byte the page
    # `results report` writes for the same run, analysis, and evaluation.
    from .reports import study_results
    files[REPORT_PAGE] = study_results.render(stored)

    written = []
    row_counts = {table.file: table for table in tables}
    for name, text in files.items():
        data = text.encode("utf-8")
        entry = {"file": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        if name in row_counts:
            entry["rows"] = len(row_counts[name].rows)
            entry["columns"] = row_counts[name].names
        written.append(entry)
    # The files stay neutral about which client made them: a repair that
    # names a command goes only into the answer returned to the caller.
    recorded = [{"what": entry["what"], "why": entry["why"]} for entry in not_available]
    manifest = {
        "schemaVersion": EXPORT_SCHEMA_VERSION,
        "kind": EXPORT_KIND,
        "study": study,
        "createdAt": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exporter": f"steerlab {__version__}",
        "engine": config.get("substrate"),
        "run": "runs/" + run_name,
        # Additive: the run's state when it was exported, by the rule an
        # analysis uses to choose its source. Anything but "completed" is a
        # run that was named.
        "runStatus": context["runStatus"],
        "analysis": analysis_label,
        # Additive: which records of the run the copied analysis read, compared
        # with the run as it stands (source_snapshot); null with no analysis.
        "analysisSourceSnapshot": context.get("analysisSourceSnapshot"),
        "evaluations": {kind: ("runs/" + name if name else None) for kind, name in names.items()},
        "experimentHash": experiment_hash,
        "freezeForced": bool(snapshot.get("freezeForced")),
        # Always a list, as before (empty when nothing was skipped or the
        # settings carry no list); whether the settings carry one at all is
        # its own additive key, because "skipped nothing" and "not recorded"
        # are two different facts about a forced freeze.
        "forcedGatesSkipped": recorded_gates_skipped(snapshot) or [],
        "forcedGatesSkippedRecorded": recorded_gates_skipped(snapshot) is not None,
        "capabilityBatteryNotApplied": list(snapshot.get("capabilityBatteryNotApplied") or []),
        "lineBreakMark": LINE_BREAK_MARK,
        "sources": stored["sources"],
        "files": written,
        "notAvailable": recorded,
    }
    files["manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    created = not os.path.isdir(target)
    try:
        os.makedirs(target, exist_ok=True)
        for name, text in files.items():
            path = os.path.join(target, *name.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write(text)
    except OSError:
        if created:
            shutil.rmtree(target, ignore_errors=True)
        raise

    return {
        "changed": True,
        "study": study,
        "exportDirectory": target,
        "run": "runs/" + run_name,
        **run_status_answer(context),
        "analysis": analysis_label,
        "evaluations": manifest["evaluations"],
        "engine": manifest["engine"],
        "files": [{k: entry[k] for k in ("file", "rows", "columns") if k in entry}
                  for entry in written] + [{"file": "manifest.json"}],
        "notAvailable": not_available,
        "freezeForced": manifest["freezeForced"],
        "forcedGatesSkipped": manifest["forcedGatesSkipped"],
        "forcedGatesSkippedRecorded": manifest["forcedGatesSkippedRecorded"],
        "capabilityBatteryNotApplied": manifest["capabilityBatteryNotApplied"],
    }
