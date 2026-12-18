"""``runner status`` and ``runner logs --tail`` (issue #7): reads that return.

Twins of the Mac client's ``remote status`` and ``remote logs --tail``
(``RemoteJobStatusReport.swift``). The runner answers both in fixed fields
(``api/job_status.py``); the envelope carries its document as it arrived, and
the lines printed here are a summary for a person.
"""
from __future__ import annotations

import re
import time

from ..cli_envelope import CLIResult

#: The most lines ``--tail`` asks for; the runner's own cap.
MAX_TAIL_LINES = 1000

#: A job id: letters, digits, ``.``, ``_``, and ``-``, at most 128
#: characters. Twin of ``RemoteJobStatusText.isJobID``.
_JOB_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

LACKS_JOB_READS_CODE = "jobStatusUnsupported"

#: What a part SteerLab holds says when the runner sent no sentence (issue
#: #12). Twin literal of ``api/jobs.HELD_PART_NOTE`` (this module does not
#: import the engine's job code) and of the Mac client's
#: ``RemoteJobStatusText.heldPartNote``.
HELD_PART_NOTE = ("held by SteerLab: the cluster's job limit is reached; it "
                  "is submitted when a slot frees")


def _refusal(**kwargs):
    from ..client_cli import ClientRefusal
    return ClientRefusal(**kwargs)


def job_id(value: str, verb: str, common: dict) -> str:
    if not _JOB_ID.match(value or "") or value in (".", ".."):
        raise _refusal(
            code="usage",
            reason=(f"{value!r} is not a job id: a job id is letters, digits, "
                    "'.', '_', and '-' only"),
            repair_action=("steerlab runner jobs --runner <url> lists the "
                           f"runner's job records; run runner {verb} with an "
                           "id from it"),
            payload=dict(common))
    return value


def tail_count(raw: str, common: dict) -> int:
    try:
        value = int(str(raw).strip())
    except ValueError:
        value = 0
    if not 1 <= value <= MAX_TAIL_LINES:
        raise _refusal(
            code="usage",
            reason=(f"--tail expects a whole number from 1 to {MAX_TAIL_LINES}"
                    f" — got {raw!r}"),
            repair_action="--tail 50", payload=dict(common))
    return value


def reach(invocation, base_url, *, timeout_flag: str = "--timeout") -> str:
    """How a command this client prints reaches the runner its own command
    reached: ``--runner <url>``, then each connection option ``invocation``
    was given (the token file, the CA bundle, and the request timeout), each
    word quoted for a shell.

    A printed command is one that can be run. Without these, a command
    copied from an answer that needed ``--token-file`` was refused at the
    runner's door, and one that needed ``--ca-bundle`` never got that far.
    What is carried is WHERE the credential is, as it was typed, and never
    the credential: this client takes a token by path or from the
    environment, and a token from the environment is in no command (the
    command that follows finds it where this one did).

    ``timeout_flag`` is the caller's own spelling of the per-request budget:
    ``steerlab run`` calls it ``--request-timeout``, because its
    ``--timeout`` is how long it watches a job. Every runner verb, which is
    what these commands are, calls it ``--timeout``."""
    import shlex
    words = ["--runner", str(base_url)]
    for printed, given in (("--token-file", "--token-file"),
                           ("--ca-bundle", "--ca-bundle"),
                           ("--timeout", timeout_flag)):
        value = invocation.one(given)
        if value is not None:
            words += [printed, str(value)]
    return " ".join(shlex.quote(word) for word in words)


def require(client, flag: str, verb: str, common: dict) -> None:
    """Refuse, with an update repair, when the runner predates the read: its
    route would answer 404, which reads like "no such job"."""
    capabilities = client.capabilities()
    cluster = capabilities.get("cluster") if isinstance(capabilities, dict) else None
    if not (isinstance(cluster, dict) and cluster.get(flag) is True):
        raise _refusal(
            code=LACKS_JOB_READS_CODE, state="refused",
            reason=(f"this runner's engine predates runner {verb}: it cannot "
                    "report a job's scheduler view or log tail"),
            repair_action=("ask whoever operates the runner to update its "
                           "engine; meanwhile `steerlab runner jobs <job-id> "
                           "--runner <url>` reads the job's record"),
            payload=dict(common))


def status(client, invocation, common: dict) -> CLIResult:
    args = invocation.positionals
    if len(args) != 1:
        raise _refusal(code="usage", reason="runner status needs one job id",
                       repair_action="steerlab runner status <job-id> --runner <url>",
                       payload=dict(common))
    asked = job_id(args[0], "status", common)
    require(client, "jobStatus", "status", common)
    document = client.job_status(asked)
    for line in status_lines(document):
        print(line)
    held = document.get("mergeHeld") if isinstance(document, dict) else None
    if isinstance(held, dict):
        # Every part finished and the merge waits for the researcher. The
        # review is this client's own command, which changes nothing.
        from ..cli_envelope import next_action
        review = (f"steerlab runner merge {asked} "
                  f"{reach(invocation, client.base_url)}")
        print(f"  to see what would be accepted: {review}")
        return CLIResult(
            message=(f"job {asked}: every part finished, and the merge is held "
                     "for your acceptance (the parts did not all run under one "
                     "environment)"),
            payload={**common, "jobId": asked, "response": document},
            next_action=next_action(
                review, detail="shows what differs and which conditions each "
                               "part ran; nothing changes without "
                               "--accept-mixed-environment"))
    return CLIResult(message=status_message(document),
                     payload={**common, "jobId": asked, "response": document})


def merge(client, invocation, common: dict) -> CLIResult:
    """``runner merge <job-id> [--accept-mixed-environment]``: a split run
    whose shards did not all run under one environment waits for the
    researcher (the job's record carries ``result.mergeHeld``). Without the
    flag this shows what would be accepted and sends nothing; with it, the
    runner merges the kept shards and records the difference and the
    acceptance in the run. A job that is not waiting is never asked about,
    so a runner that predates the request cannot answer "not found"."""
    from ..cli_envelope import next_action
    from ..experiment import sharding
    args = invocation.positionals
    if len(args) != 1:
        raise _refusal(code="usage", reason="runner merge needs one job id",
                       repair_action="steerlab runner merge <job-id> --runner <url>",
                       payload=dict(common))
    asked = job_id(args[0], "merge", common)
    # Every command this answer prints reaches the runner as this one did.
    runner = reach(invocation, client.base_url)
    accepting = invocation.has(sharding.ACCEPT_FLAG)
    reviewed = invocation.one(sharding.REVIEW_FLAG)
    if reviewed is not None:
        # Before anything is asked of the runner: what is wrong is in the
        # command itself, whatever the job turns out to be.
        unusable = (
            sharding.REVIEW_GIVEN_TWICE
            if len(invocation.all(sharding.REVIEW_FLAG)) > 1 else
            sharding.REVIEW_UNUSABLE if not sharding.is_review(reviewed) else
            "--review names the review an acceptance is for; it goes with "
            f"{sharding.ACCEPT_FLAG}. Without either, runner merge shows "
            "what would be accepted" if not accepting else None)
        if unusable:
            raise _refusal(
                code="usage", reason=unusable,
                repair_action=f"steerlab runner merge {asked} {runner}",
                payload=dict(common))
    record = client.job(asked)
    result = record.get("result") if isinstance(record, dict) else None
    held = result.get("mergeHeld") if isinstance(result, dict) else None
    watch = f"steerlab runner status {asked} {runner}"
    if not isinstance(held, dict):
        status = record.get("status") if isinstance(record, dict) else None
        raise _refusal(
            code="mergeNotHeld", state="refused",
            reason=(f"job {asked} is not waiting for an acceptance (it is "
                    f"{status or 'unknown'}): there is no held merge to accept"),
            repair_action=watch, payload={**common, "jobId": asked})
    needs = sharding.needs_named(held)
    # The command names the review this answer shows, so running it later
    # accepts that and nothing the merge has come to wait on since.
    named = sharding.review_named(held)
    accept = (f"steerlab runner merge {asked} {sharding.accept_flags(held)} "
              f"{runner}")
    if reviewed is not None and reviewed != named:
        raise _refusal(
            code="mergeReviewChanged", state="needsApproval",
            reason=(sharding.review_changed_account(asked, reviewed, held)
                    + " Nothing was sent. To accept what it waits on now, "
                      "run the command this answer names."),
            repair_action=accept,
            payload={**common, "jobId": asked, "mergeHeld": held})
    if not accepting:
        raise _refusal(
            code="mergeNeedsAcceptance", state="needsApproval",
            reason=(f"the merge of job {asked} is held for your acceptance: its "
                    "shards did not all run under one environment — "
                    + sharding.held_account(held.get("differences"), needs,
                                            held.get("shardConditions"))
                    + " Nothing was sent. With --accept-mixed-environment the "
                      "runner merges the kept shards and records what differed "
                      "and your acceptance in the run and its methods."),
            repair_action=accept,
            payload={**common, "jobId": asked, "mergeHeld": held})
    # With the review the command names, which is the record's just read
    # (checked above). With none named: the record's own, so what is
    # accepted is what this command would have shown.
    review = held.get("review")
    document = client.accept_mixed_merge(
        asked, review=reviewed if reviewed is not None
        else review if isinstance(review, str) and review else None)
    line = (f"accepted ({', '.join(needs)}): the runner is merging the kept "
            f"shards of job {asked}, and records what differed and your "
            "acceptance in the run")
    print(line)
    return CLIResult(
        message=line, changed=True,
        payload={**common, "jobId": asked, "accepted": needs, "response": document},
        next_action=next_action(watch, detail="the merged run is ready when "
                                               "this job is succeeded"))


def log_tail(client, invocation, common: dict) -> CLIResult:
    args = invocation.positionals
    asked = job_id(args[0], "logs", common)
    if invocation.has("--follow"):
        raise _refusal(
            code="usage",
            reason="--tail reads the last lines and returns; --follow streams "
                   "to the end. Choose one",
            repair_action=f"steerlab runner logs {asked} --tail 50 --runner <url>",
            payload=dict(common))
    lines = tail_count(invocation.one("--tail"), common)
    require(client, "jobLogTail", "logs --tail", common)
    document = client.job_log_tail(asked, lines)
    for line in tail_lines(document):
        print(line)
    shown = document.get("lines") if isinstance(document, dict) else None
    return CLIResult(
        message=(f"last {len(shown or [])} log line(s) of job {asked} "
                 f"[{(document or {}).get('status')}]"),
        payload={**common, "jobId": asked, "tailLines": lines,
                 "response": document})


def held_parts_summary(submission: dict) -> tuple[str, str] | None:
    """``(phrase, note)`` for a submission whose split run has parts held by
    SteerLab because the cluster's job limit was reached (issue #12), or
    None. The phrase rides the one-line message; the note is the runner's own
    sentence, printed as it is. Twin of the Mac client's
    ``ShardedSubmission.heldParts``."""
    held = submission.get("shardsHeld") if isinstance(submission, dict) else None
    if not isinstance(held, dict):
        return None
    count, parts = held.get("count"), held.get("partCount")
    if not isinstance(count, int) or count < 1:
        return None
    phrase = (f"{count} of {parts} parts held by SteerLab until slots free"
              if isinstance(parts, int) else
              f"{count} part(s) held by SteerLab until slots free")
    note = held.get("message") if isinstance(held.get("message"), str) else (
        f"{phrase}; the controller submits each, in order, when a slot frees")
    return phrase, note


# --- plain text ------------------------------------------------------------------

_ENDED_SCHEDULER_STATES = frozenset({"succeeded", "failed", "cancelled",
                                     "checkpointed"})


def scheduler_ahead(entry: dict) -> str | None:
    """What the scheduler reports, when it is ahead of SteerLab's record.

    The record moves only when the controller's own check of the scheduler
    sees a change, and that check reads accounting, while a status read also
    asks the live queue. So the record can still say ``submitted`` of a job
    the scheduler runs, or ``running`` of one it has ended or queued again:
    usually for one check, and longer when accounting is slow (seen live
    2026-11-03). None when they agree, when the record has already ended
    (its word is final), or when the scheduler did not answer. Twin of the
    Mac client's ``RemoteJobStatusText.schedulerAhead``."""
    status = entry.get("status")
    view = entry.get("scheduler")
    if not isinstance(view, dict) or view.get("queryOk") is False:
        return None
    raw, state = view.get("rawState"), view.get("state")
    if not (isinstance(status, str) and isinstance(raw, str) and raw
            and isinstance(state, str)):
        return None
    started = status == "submitted" and state == "running"
    ended = (status in ("submitted", "running")
             and state in _ENDED_SCHEDULER_STATES)
    queued_again = status == "running" and state == "submitted"
    if not (started or ended or queued_again):
        return None
    # A checkpoint exit reads FAILED to the scheduler, but it parks a run to
    # resume; the record will say "checkpointed", not "failed".
    if state == "checkpointed":
        return f"{raw} with the checkpoint exit, which parks the run to resume"
    return raw


def status_message(document: dict) -> str:
    text = f"job {document.get('jobId')} is {document.get('status') or 'unknown'}"
    ahead = scheduler_ahead(document)
    if ahead:
        # The scheduler's own state already names an outcome it decided.
        text += (f" (the scheduler already reports {ahead}; SteerLab's record "
                 f"has not caught up yet)")
    elif document.get("schedulerOutcome"):
        text += f" (the scheduler recorded {document['schedulerOutcome']})"
    elif document.get("held"):
        text += " (held by SteerLab until the cluster's job limit frees a slot)"
    records = _records_phrase(document.get("progress"))
    text += f"; {records}" if records else ""
    shards = document.get("shards") or []
    held = sum(1 for shard in shards if shard.get("held"))
    if held:
        text += (f"; {held} of {len(shards)} parts held by SteerLab until "
                 "slots free")
    return text


def status_lines(document: dict) -> list[str]:
    head = f"job {document.get('jobId')} [{document.get('status') or 'unknown'}]"
    if document.get("executorJobID"):
        head += f" — scheduler job {document['executorJobID']}"
    lines = [head, *_body(document, "  ")]
    for shard in document.get("shards") or []:
        index = shard.get("shardIndex")
        count = shard.get("shardCount")
        line = (f"  part {index + 1 if isinstance(index, int) else '?'}"
                + (f" of {count}" if count else "")
                + f": job {shard.get('jobId')}")
        if shard.get("found") is False:
            lines.append(f"{line} — {shard.get('detail') or 'not found'}")
            continue
        line += f" [{shard.get('status') or 'unknown'}]"
        if shard.get("executorJobID"):
            line += f" — scheduler job {shard['executorJobID']}"
        if shard.get("shardJob"):
            line += f" (continues job {shard['shardJob']})"
        lines.append(line)
        lines.extend(_body(shard, "    "))
    return lines


def tail_lines(document: dict) -> list[str]:
    lines = list(document.get("lines") or [])
    if document.get("truncated"):
        lines.insert(0, "(earlier controller lines not shown)")
    output = document.get("schedulerOutput")
    if isinstance(output, dict):
        if output.get("available") is False:
            lines.append(f"--- scheduler output: "
                         f"{output.get('detail') or 'not available'} ---")
        for key in ("stdout", "stderr"):
            entry = output.get(key)
            if not isinstance(entry, dict):
                continue
            name = entry.get("name") or "scheduler output"
            if not entry.get("exists"):
                lines.append(f"--- {name}: {entry.get('detail') or 'does not exist'} ---")
                continue
            shown = entry.get("lines") or []
            heading = f"--- {name}: last {len(shown)} line(s)"
            if entry.get("truncated"):
                heading += ", earlier lines not shown"
            lines.append(heading + " ---")
            lines.extend(shown)
            if entry.get("detail"):
                lines.append(f"({entry['detail']})")
    lines.extend(f"note: {note}" for note in document.get("notes") or [])
    return lines


def _body(entry: dict, indent: str) -> list[str]:
    lines = []
    if entry.get("held"):
        # Issue #12: a part SteerLab holds has no scheduler job yet.
        line = entry.get("heldNote") or HELD_PART_NOTE
        since = (entry.get("held") or {}).get("since")
        if isinstance(since, (int, float)) and not isinstance(since, bool):
            line += f" (held since {_stamp(since)})"
        lines.append(indent + line)
    view = entry.get("scheduler")
    if isinstance(view, dict):
        lines.append(f"{indent}scheduler: {_scheduler_phrase(view)}")
    if scheduler_ahead(entry) and entry.get("status"):
        lines.append(f"{indent}SteerLab's record still says {entry['status']}; "
                     f"the controller updates it when its own check of the "
                     f"scheduler sees the change.")
    if entry.get("schedulerOutcome"):
        # The runner's sentence names a cancel SteerLab asked for and never
        # says "ended" of a job that waits to run again.
        lines.append(indent + (entry.get("schedulerOutcomeNote")
                               or f"The scheduler recorded "
                                  f"{entry['schedulerOutcome']}."))
    progress = entry.get("progress") or {}
    records = _records_phrase(progress)
    if records:
        if progress.get("lastRecordAt") is not None:
            records += f"; last written {_stamp(progress['lastRecordAt'])}"
        lines.append(f"{indent}records: {records}")
    elif progress.get("detail"):
        lines.append(f"{indent}records: {progress['detail']}")
    if entry.get("deathDetail"):
        lines.append(f"{indent}{entry['deathDetail']}")
    if entry.get("continuedAs"):
        lines.append(f"{indent}continued as job {entry['continuedAs']}")
    for note in entry.get("notes") or []:
        if not str(note).startswith("this job's run continues as"):
            lines.append(f"{indent}note: {note}")
    return lines


def _scheduler_phrase(view: dict) -> str:
    if view.get("queryOk") is False:
        return "did not answer" + (f" ({view['detail']})" if view.get("detail") else "")
    raw = view.get("rawState")
    if not raw:
        return view.get("detail") or "has no record of this job"
    text = str(raw)
    if view.get("reason"):
        text += f" ({view['reason']})"
    if view.get("expectedStartAt") is not None:
        text += f"; expected to start {_stamp(view['expectedStartAt'])}"
    if view.get("nodeList"):
        text += f" on {view['nodeList']}"
    if view.get("startedAt") is not None:
        text += f"; started {_stamp(view['startedAt'])}"
    if view.get("elapsed"):
        text += f"; elapsed {view['elapsed']}"
        if view.get("timeLimit"):
            text += f" of {view['timeLimit']}"
    elif view.get("timeLimit"):
        text += f"; time limit {view['timeLimit']}"
    remaining = view.get("walltimeRemainingSeconds")
    if isinstance(remaining, (int, float)):
        text += f" ({_duration(remaining)} left)"
    if view.get("endedAt") is not None:
        text += f"; ended {_stamp(view['endedAt'])}"
        if view.get("exitCode"):
            text += f"; exit {view['exitCode']}"
    return text


def _records_phrase(progress) -> str | None:
    if not isinstance(progress, dict):
        return None
    written = progress.get("recordsWritten")
    if not isinstance(written, int):
        return None
    unit = "turn" if progress.get("unit") == "turn" else "record"
    expected = progress.get("recordsExpected")
    if isinstance(expected, int):
        text = f"{written} of {expected} {unit}s written"
        if progress.get("recordsExpectedSource") == "preflightEstimate":
            text += " (the total is the submission's planning estimate)"
    else:
        text = f"{written} {unit}{'' if written == 1 else 's'} written"
    if progress.get("tornTail"):
        text += ", plus one incomplete line that is not counted"
    return text


def _stamp(epoch) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(float(epoch)))
    except (TypeError, ValueError, OverflowError):
        return str(epoch)


def _duration(seconds) -> str:
    total = max(0, int(round(float(seconds))))
    hours, minutes = total // 3600, (total % 3600) // 60
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m"
    return f"{total}s"
