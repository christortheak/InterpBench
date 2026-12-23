"""Durable job model for long server tasks.

Local development still runs callables in daemon threads. The difference from
the first-pass in-memory manager is that status and logs are also written to a
SQLite store under ``STEERLAB_METADATA_ROOT``/``.steerlab`` so clients can
reconnect by job id after a server restart.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import sqlite3
import sys
import threading
import time
import traceback
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

from . import job_ownership
from .profile import ServerProfile, capability_snapshot
from .workspace_lock import submitting as _submitting_workspace


# "prepared" is the completed outcome of a dry-run submission: the bundle was
# staged and nothing executed. It is deliberately NOT rebranded "succeeded"
# (clients must be able to tell "ran" from "only prepared"), but it is terminal
# — nothing will ever advance a prepared job, so SSE streams must close on it.
#
# "cancelling" is deliberately NOT terminal: it means a cancel was requested on
# a RUNNING local job whose worker thread has not yet observed the flag — the
# work is still executing. The terminal "cancelled" stamp happens only where
# the worker acknowledges (its runner's return/raise path), so job status never
# claims the GPU is idle while a generation loop is still burning. SSE streams
# stay open through "cancelling" and close on the acknowledged "cancelled".
#
# "checkpointed" (a Slurm child that exited with the checkpoint code, 85) is
# also NOT terminal: the run directory is durably parked and resumable, and a
# requeue/resubmit continues it — the reconciler must keep following the job
# rather than declaring it dead. When auto-resubmit is enabled for the job
# (stamped requestedResources, else STEERLAB_AUTO_RESUBMIT), the reconciler
# resubmits the SAME sbatch script itself — bounded by the resubmit-chain cap,
# at most once per checkpoint, and never for a job whose cancellation was
# requested (cancelled beats checkpointed). A PERSON may still resume a
# cancelled job, through the manual verb and its own gate (``resubmit``).
#
# "parked" is the completed outcome of a worker that STOPPED SHORT on purpose:
# the work could not continue here, the state is durable on disk, and a
# recovery action (named in `result["reason"]`) is waiting for the researcher.
# It is terminal — nothing will advance a parked job — but it is deliberately
# NOT "succeeded" (2026-08-06 review round 2, P1). The orphan-pipeline
# reconciler's `_park` returns normally, so before this the generic runner
# stamped it succeeded and every client painted it green: a chain that needs
# a human read as a finished one, which is the 2026-08-06 replication-run
# failure mode wearing a checkmark. Clients classify it as its own attention
# state.
TERMINAL = {"succeeded", "failed", "cancelled", "cancelledResumable",
            "prepared", "parked"}

#: What a part SteerLab holds says, in a person's words (issue #12). A held
#: part is a "pending" shard record carrying ``result.held``: an existing
#: status every reader already treats as waiting, never a new value. Twin of
#: the Mac and Python clients' fallback when a server sends no note.
HELD_PART_NOTE = ("held by SteerLab: the cluster's job limit is reached; it "
                  "is submitted when a slot frees")

#: How long a held part waits after each refusal that gave no reason (the
#: general accounting/QOS sentence alone, for a request the cluster has not
#: accepted for any part of the run): 1, 2, 4, 8, 16, then 30 minutes. A
#: walltime above the cluster's maximum under a QOS that denies on limit
#: reads exactly this way, so asking every minute for ever would never end
#: (review round 6).
HELD_UNEXPLAINED_FIRST_DELAY_SECONDS = 60.0
HELD_UNEXPLAINED_MAX_DELAY_SECONDS = 1800.0

#: How long refusals that give no reason may go on before the run is failed
#: with the scheduler's words and the walltime repair (resumably). A day,
#: measured from the first such refusal of the request rather than counted in
#: attempts: a person reads it as "a day", it outlasts an ordinary busy
#: queue, and it means the same whether or not the controller was running
#: for all of it.
HELD_UNEXPLAINED_BOUND_SECONDS = 24 * 3600.0

#: The held stamp's record of a run of unexplained refusals, cleared by any
#: answer that explains itself (a named job count) and by a submission.
UNEXPLAINED_STAMP_KEYS = ("lastRefusalUnexplained", "unexplainedRefusals",
                          "unexplainedSince", "nextAttemptAt")


def same_walltime(a: str | None, b: str | None) -> bool:
    """Whether two walltimes name the same length, in any of Slurm's
    spellings (``1-00:00:00`` is ``24:00:00``; review round 8)."""
    from .executors import _parse_slurm_duration
    left, right = _parse_slurm_duration(a), _parse_slurm_duration(b)
    return left is not None and left == right


def refused_walltime_choices(job_id: str, walltime: str | None = None) -> str:
    """The two ways on from a run that gave up after a day of refusals that
    gave no reason, on both clients (review round 8). The retry asks for
    ``walltime``, the one refused, again (review round 9)."""
    same = f"walltime {walltime}" if walltime else "the same walltime"
    return (
        "Choose one: resume it with a walltime within the cluster's limit "
        f"for one job (steerlab-cli remote resubmit {job_id} --walltime "
        f"HH:MM:SS, or steerlab runner resubmit {job_id} --walltime "
        "HH:MM:SS --runner <url>), or, if the cause was the job limit and "
        f"slots have freed, retry {same} (steerlab-cli remote "
        f"resubmit {job_id} --retry-refused-walltime, or steerlab runner "
        f"resubmit {job_id} --retry-refused-walltime --runner <url>)")


def unreadable_walltime_repair(job_id: str) -> str:
    """The way on when SteerLab cannot read a walltime it would ask for
    (review round 10): name one explicitly, on either client."""
    return (
        "resume it with an explicit walltime within the cluster's limit for "
        f"one job (steerlab-cli remote resubmit {job_id} --walltime "
        f"HH:MM:SS, or steerlab runner resubmit {job_id} --walltime HH:MM:SS "
        "--runner <url>)")


def unreadable_walltime_submit_again_repair() -> str:
    """The way on when the held pass cannot read a part's stored walltime:
    the run fails outright (it did not give up), so it cannot be resumed;
    submit the study again with a walltime SteerLab can read."""
    return ("submit the study again with a walltime within the cluster's limit "
            "for one job, written as HH:MM:SS (--walltime HH:MM:SS)")


def held_unexplained_delay(count: int) -> float:
    """The wait after the ``count``-th unexplained refusal in a row."""
    return min(HELD_UNEXPLAINED_FIRST_DELAY_SECONDS * 2 ** max(0, count - 1),
               HELD_UNEXPLAINED_MAX_DELAY_SECONDS)


#: What a held part says when the scheduler's last refusal gave no reason
#: (only the general accounting/QOS sentence; review round 5).
HELD_PART_UNEXPLAINED_NOTE = (
    "held by SteerLab: the scheduler refused it without saying why; it may "
    "be the cluster's job limit or a limit on this request, so SteerLab "
    "tries again; if it stays held, check its walltime against the "
    "cluster's limit for one job")


def is_parked_result(result) -> bool:
    """Whether a worker's return value says it PARKED rather than completed.

    The marker is the ``parked: true`` key the parking helpers already stamp
    on both the returned result and the on-disk ledger, so the job status and
    the ledger can never disagree about what happened."""
    return isinstance(result, dict) and result.get("parked") is True

# "merging" is the sharded parent's post-shards state: every shard child
# succeeded and the reconciler is assembling the merged run directory. It is
# NOT terminal (the merge can refuse) and, like "running", it means work is
# in flight.


def derive_shard_parent_state(child_states: list[str]) -> str:
    """The sharded parent's derived state from its shards' EFFECTIVE states
    (resubmit chains already collapsed by the caller). Pure and unit-tested:

    - any terminal non-success (failed / cancelled / prepared-after-start
      anomalies) → "failed" — the fan-out cannot complete;
    - a cancelled shard reports "cancelled" (whole-fan-out stop);
    - all succeeded → "succeeded" (the caller then merges);
    - any checkpointed (and none failed) → "checkpointed" (resumable);
    - any running → "running"; else "submitted".
    """
    states = [s or "" for s in child_states]
    if any(s == "cancelled" for s in states):
        return "cancelled"
    if any(s == "failed" for s in states):
        return "failed"
    if states and all(s == "succeeded" for s in states):
        return "succeeded"
    if any(s == "checkpointed" for s in states):
        return "checkpointed"
    if any(s in ("running", "cancelling") for s in states):
        return "running"
    return "submitted"


def _resumable_directory_in(result: dict) -> str | None:
    """The run directory a cancelled worker's result points at, when that
    directory actually parked with resume state (its own stamped verb is the
    authority) — else None. Decides "cancelled" vs "cancelledResumable"."""
    run_dir = result.get("runDirectory")
    if not isinstance(run_dir, str) or not run_dir:
        return None
    from ..experiment import resume as resume_mod
    state = resume_mod.read_state(run_dir)
    verb = state.get("verb") if isinstance(state, dict) else None
    if verb and resume_mod.is_resumable(run_dir, verb):
        return run_dir
    return None


def _kept_record_count(run_dir: str, saved: dict, verb: str):
    """How many completed records a continuation of a PARKED run keeps.

    Read from the record lines on disk, which is what the continuation
    itself loads, rather than from the saved place: a continuation stopped
    while saving its own place (killed inside the state write) leaves the
    PREVIOUS place, and its records beyond it are kept too. Observed live
    (2026-10-23): the saved place said 15, the run folder held 18, the
    continuation resumed 18, and the resume message said 15. The saved count
    stands only where the records cannot be counted (a sweep, a panel's
    turns, a folder that no longer qualifies)."""
    from ..experiment import resume as resume_mod
    basis = resume_mod.records_basis(run_dir, verb=verb)
    if basis["qualifies"] and basis.get("unit") == "response":
        return basis["completedRecords"]
    return saved.get("completedRecords")


class MergeAcceptRefused(Exception):
    """A request to merge a fan-out's shards with their mixed environment
    accepted, refused with a plain-language reason: the job is not a split
    run, is not waiting for an acceptance, or has had one. Raised only by
    ``JobManager.accept_mixed_merge``; the API maps it to HTTP 409."""


class ContinuationUnconfirmed(Exception):
    """A pipeline continuation's submission may have reached the scheduler,
    which has not yet said whether it did. Nothing is submitted on that
    answer, and the split run's job is not failed on it: its record keeps
    the attempt (``result.continuationAttempt``), and the next pass asks the
    scheduler for the submission by name before anything else
    (``JobManager._resume_continuation_attempt``)."""


class ContinuationWithdrawn(Exception):
    """A pipeline continuation was not handed to the scheduler, because a
    cancel is on the split run's record. Raised once the run is marked
    cancelled and its attempt is taken off the record: nothing was
    submitted, and there is nothing in the scheduler to stop
    (``JobManager._hand_over_continuation``)."""


class ResubmitRefused(Exception):
    """A manual resume request refused with a plain-language reason.

    Raised only by ``JobManager.resubmit`` (the Resume button's verb) for
    states that cannot be resumed — already running, already finished,
    already resubmitted, cancelled without a kept state, or missing its
    sbatch script. The message is the actionable text; the API maps it to
    HTTP 409.

    ``wait`` marks the one refusal that time alone repairs: a cancelled job
    the scheduler has not yet confirmed as ended. A sharded parent uses it
    to tell "try again in a moment" from "submit the study again"."""

    def __init__(self, message: str, *, wait: bool = False,
                 code: str | None = None, repair: str | None = None):
        super().__init__(message)
        self.wait = wait
        # Review round 9: a refusal whose way on is known names it, typed,
        # so a client's repairAction is the server's and not a guess (the
        # route sends both beside the plain ``detail``).
        self.code = code
        self.repair = repair


# --- resume after a cancel (2026-10-04) ------------------------------------------
#
# A person may resume a run they cancelled. The cancelled job's child parks the
# run exactly as it does for a walltime checkpoint (the cancel's SIGTERM sets
# the same flag), so the same sbatch script continues it. Only the MANUAL verb
# may do this, and only once the scheduler confirms the cancelled job has
# ended: the automatic path never revives a cancelled job.

#: Job kinds whose cancelled run can continue from its kept responses.
CANCEL_RESUMABLE_KINDS = frozenset({
    "study-submit", "study-submit-bundle", "study-submit-bundle-shard"})

_CANCEL_RESUME_OFFER = (
    "Resume continues this run from the responses it had already completed. "
    "The server first checks that the cancelled job has fully stopped.")
_CANCEL_RESUME_LOCAL = (
    "This local run cannot be resumed yet; submit it again.")
_CANCEL_RESUME_LATER_STAGE = (
    "This run was cancelled after its responses were generated, while a "
    "later stage (judging or analysis) was running. That stage cannot be "
    "resumed after a cancel yet. The generated responses are kept on the "
    "server; to finish the study, submit it again.")
_CANCEL_RESUME_JUDGE_WORKER = (
    "This is a judging job. It keeps no partial progress, so it cannot be "
    "resumed after a cancel; submit the study again.")


def cancel_resume_hint(job: "Job") -> dict | None:
    """What a client should offer on a cancelled job's row, decided from the
    record alone (no file or scheduler access, so the jobs list stays cheap).

    None when the job carries no cancellation, or is not a study job at all.
    Otherwise ``{"offered": bool, "explanation": str}``, plus
    ``"continuation"`` once the job has been resumed. ``offered`` means the
    Resume control should be shown; the deciding checks (the scheduler
    confirms the cancelled job ended, the run kept a state to continue from)
    run when the person asks, and their refusals are plain sentences."""
    status = job.status
    cancel_on_record = status in ("cancelled", "cancelling") or (
        job.cancelled and status == "checkpointed")
    if (status == "failed" and isinstance(job.result, dict)
            and isinstance(job.result.get("heldGaveUp"), dict)
            and (job.requested_resources or {}).get("shardChildren")):
        # Issue #12, review rounds 6 and 7: failed after a day of refusals
        # that gave no reason, before its held parts were submitted. Resume
        # at the same walltime is refused, and the app's Resume sends none,
        # so it is not offered there: the line names the command that helps.
        # Round 8: the cause may have been the job limit, so retrying the
        # same walltime is a choice, acknowledged (``refusedWalltime`` lets
        # an app that can send the acknowledgement offer it, after a plain
        # confirmation).
        refused = job.result["heldGaveUp"].get("walltime")
        return {"offered": False, "needsWalltime": True,
                **({"refusedWalltime": str(refused)} if refused else {}),
                "explanation": (
                    "This run stopped because the scheduler refused its "
                    "parts"
                    + (f" at walltime {refused}" if refused else "")
                    + ", without a reason, for a day. The cause may have been "
                    "the cluster's job limit, which frees as jobs end, or a "
                    "limit on that walltime, which does not. "
                    + refused_walltime_choices(
                        job.id, str(refused) if refused else None)
                    + ". The responses it completed are kept.")}
    if not cancel_on_record:
        return None
    kind = str(job.kind or "")
    if not (kind.startswith("study-") or kind.startswith("experiment:")):
        return None
    rr = job.requested_resources or {}
    result = job.result if isinstance(job.result, dict) else {}
    continuation = result.get("resubmittedAs")
    if continuation:
        return {"offered": False, "continuation": str(continuation),
                "explanation": ("This cancelled run was resumed as job "
                                f"{continuation}. Follow that job; this "
                                "record stays cancelled.")}
    if status == "cancelling":
        return {"offered": False,
                "explanation": ("This run is still stopping. Responses it "
                                "has already completed are kept.")}
    if rr.get("shardChildren"):
        if (rr.get("continuationJob") or isinstance(rr.get("judgeFanout"), dict)
                or result.get("mergedRunDirectory")
                or result.get("pipelineDirectory")):
            return {"offered": False, "explanation": _CANCEL_RESUME_LATER_STAGE}
        return {"offered": True,
                "explanation": ("Resume continues every part of this run "
                                "from the responses already completed. The "
                                "server first checks that each cancelled job "
                                "has fully stopped.")}
    if rr.get("judgeWorker"):
        return {"offered": False, "explanation": _CANCEL_RESUME_JUDGE_WORKER}
    if rr.get("parentJob") and isinstance(result.get("heldWhenCancelled"), dict):
        # Issue #12: a held part never reached the scheduler; its run's
        # Resume holds it again.
        return {"offered": False,
                "explanation": ("This part was held for the cluster's job "
                                "limit and cancelled before it was "
                                "submitted. Resume the whole run from job "
                                f"{rr['parentJob']}.")}
    if job.executor != "slurm" or not job.executor_job_id:
        return {"offered": False, "explanation": _CANCEL_RESUME_LOCAL}
    if kind not in CANCEL_RESUMABLE_KINDS:
        return {"offered": False, "explanation": _CANCEL_RESUME_LATER_STAGE}
    parent = rr.get("parentJob")
    if parent:
        return {"offered": False,
                "explanation": ("This job is one part of a larger run. "
                                f"Resume the whole run from job {parent}.")}
    if not JobManager._resubmit_script_candidate(job):
        return {"offered": False,
                "explanation": ("This job's submission script is not on "
                                "record, so it cannot be resumed; submit the "
                                "study again.")}
    return {"offered": True, "explanation": _CANCEL_RESUME_OFFER}


class EvidenceOnDemandRefused(Exception):
    """No archive is given for a request to package a run on demand:
    ``readiness`` is the account, in the shape a record carries
    (``experiment.evidence_readiness``)."""

    def __init__(self, message: str, readiness: dict, *, settle: bool = False):
        super().__init__(message)
        self.readiness = readiness
        #: The records that name the run say more than this refusal found:
        #: the controller is to decide their evidence again.
        self.settle = settle


def _last_word_still_speaks(said) -> bool:
    """Whether a record that names no archive now is still spoken for by
    the one it named last (``evidence_decision.survey``, ``unsettled``).
    ``retrying``: a decision could not be made, or its archive could not
    be written. Nothing was found against the archive that was withheld
    meanwhile, and without it a retry went by the directory as it was by
    then: a file lost in between was dropped from a new archive (an
    independent review, 2026-12-19). ``unconfirmed`` by the rule: the
    archive could not be read, and is still the only earlier word."""
    from ..experiment import evidence_readiness
    return isinstance(said, dict) and (
        said.get("state") == evidence_readiness.RETRYING
        or (said.get("state") == evidence_readiness.UNCONFIRMED
            and said.get("comparedWith") == "lastVerified"))


def _is_on_a_word(said, reference) -> bool:
    """Whether a record's account says a person took the run as it stands
    in exactly the archive ``reference`` names."""
    took = said.get("acceptedAsItStands") if isinstance(said, dict) else None
    return (isinstance(took, dict) and isinstance(reference, dict)
            and bool(took.get("bundleSha256"))
            and took.get("bundleSha256") == reference.get("bundleSha256")
            and os.path.realpath(str(took.get("bundlePath")))
            == os.path.realpath(str(reference.get("bundlePath"))))


def _word_stands(accepted: dict, packaged: str):
    """The archive a person was given when they packaged the run at
    ``packaged`` as it stands (``accepted``: ``bundlePath``,
    ``bundleSha256``, ``runID``), read as it is now, and why it is not to
    be adopted: ``(archive, None)`` when it is exactly the bytes they were
    given, in the run, under an archive name of the run; else ``(None,
    why)``. A word is for those bytes and for no others."""
    from ..experiment import evidence_archives, evidence_decision
    path = str(accepted.get("bundlePath") or "")
    digest = accepted.get("bundleSha256")
    real = os.path.realpath(packaged)
    run_id = os.path.basename(real.rstrip(os.sep))
    name = evidence_archives.evidence_archive_name(os.path.basename(path))
    one = evidence_decision._Archive(path) if path else None
    if one is None or not digest:
        return None, "the request names no archive"
    if (os.path.dirname(os.path.realpath(path)) != real or not name
            or name["partial"] or name["runId"] != run_id):
        return None, (f"{path} is not, by its name and its place, an "
                      "archive of this run")
    if one.missing:
        return None, f"the archive {path} is not there any more"
    if one.error is not None:
        return None, f"the archive {path} cannot be read ({one.error})"
    if one.sha256 != digest:
        return None, (f"the archive {path} does not have the digest the "
                      "person was given for it")
    if not one.is_of(run_id) or (
            accepted.get("runID") and accepted["runID"] != run_id):
        return None, f"the archive {path} is not an archive of this run"
    return one, None


def _evidence_discrepancy(decision, packaged: str, *, since: float | None = None
                          ) -> dict:
    """What a record, or an answer on demand, says of an archive that
    stays a run's evidence while the run directory no longer holds what it
    holds (``experiment.evidence_decision``, rule 2)."""
    files = [str(one) for one in decision.affected_files]
    said = {
        "since": time.time() if since is None else since,
        "reason": ("The run directory no longer holds what this archive "
                   "holds. The archive was verified as the run's evidence "
                   "and still is; no archive of the directory as it is now "
                   "was made."),
        "reasons": [str(one) for one in decision.reasons][:50],
        "affectedFiles": files[:200],
        "repair": ({
            "action": "inspectFiles",
            "message": (
                "Nothing needs doing to use the archive: it imports as it "
                "was verified. To bring the run directory back into line, "
                "put the named files back as the archive holds them. The "
                "directory as it is now makes no complete archive, so it "
                "cannot be packaged as it stands.")}
            if getattr(decision, "no_word_packages", False) else {
            "action": "inspectFiles",
            "message": (
                "Nothing needs doing to use the archive: it imports as it "
                "was verified. To bring the run directory back into line, "
                "put the named files back as the archive holds them. If "
                "the files as they are now are the ones to keep, package "
                "the run as it stands with the command, on the server; the "
                "record then names that archive."),
            "command": f"steerlab-server bundle evidence {packaged} --as-it-stands"})}
    if len(files) > 200:
        said["affectedFilesTruncated"] = True
    return said


def _evidence_not_ready(decision, packaged: str, place: dict | None = None,
                        **more) -> dict:
    """Write a decision that is not ready into ``place`` (or a new
    account), in the shape a record carries."""
    from ..experiment import evidence_readiness
    changed = decision.state == evidence_readiness.UNCONFIRMED
    if not decision.affected_files and changed:
        reason = ("The archive the record names cannot be consulted, and "
                  "nothing else on record says what the run held: the run "
                  "as it is now cannot be confirmed to be the run that was "
                  "verified, so no archive of it is offered as its evidence.")
    elif changed:
        reason = ("The run holds files that are not what was verified as "
                  "its evidence, and no archive on this server holds the "
                  "verified ones: no archive of the run as it is now is "
                  "made without a person's word.")
    else:
        reason = ("The run no longer holds files that were verified as its "
                  "evidence, and no archive on this server holds them: no "
                  "archive of what is left is offered as the run's "
                  "evidence.")
    plain = f"steerlab-server bundle evidence {packaged}"
    if changed and not decision.affected_files:
        repair = {
            "action": "inspectFiles",
            "message": (
                "If the archive can be put back at its path as it was, put "
                f"it back, and package the run with `{plain}`. Otherwise "
                "look at the run's files: if they are the ones to keep, "
                "package the run as it stands with the command, on the "
                "server; the record then names that archive."),
            "command": f"{plain} --as-it-stands"}
    elif changed:
        repair = {
            "action": "inspectFiles",
            "message": (
                "Compare the named files with what the run wrote. If the "
                "files as they are now are the ones to keep, package the "
                "run as it stands with the command, on the server; the "
                "record then names that archive. If they are not, put the "
                f"verified files back, and package the run with `{plain}`."),
            "command": f"{plain} --as-it-stands"}
    else:
        # A directory whose own ledger makes no archive is packaged on no
        # word: that command would be refused, and is not advised.
        repair = {
            "action": "inspectFiles",
            "message": (
                "Put the named files back as the run wrote them; the "
                "record of what was verified says when they are right. "
                "Then package the run with the command, on the server; "
                "the record then names that archive."
                + ("" if getattr(decision, "no_word_packages", False) else
                   " If the files are gone for good, package what is left "
                   f"on your own word with `{plain} --as-it-stands`.")),
            "command": plain}
    said = evidence_readiness.set_not_ready(
        {} if place is None else place, decision.state, packaged,
        reason=reason, reasons=decision.reasons,
        affected_files=decision.affected_files, repair=repair, **more)
    # Decided against what was verified, not against retained parts: it is
    # decided again by the same rule whenever it is asked.
    said["comparedWith"] = "lastVerified"
    return said


def package_evidence_on_demand(run_directory: str, records, *,
                               output_path: str | None = None,
                               as_it_stands: bool = False,
                               listed_under=(), store=None
                               ) -> tuple[dict, bool]:
    """A run's archive for whoever asks (``POST /api/bundles/evidence``,
    ``steerlab-server bundle evidence``), by the one decision every path
    takes (``experiment.evidence_decision``): the run's verified archive as
    it is, else a new one beside it. Nothing is written over. Returns the
    packager's receipt with ``reused`` (whether the archive was already
    there), and whether records that name the run are to be brought into
    line with it (``DurableJobStore.request_evidence_check``, with this
    receipt).

    ``records``: the jobs of the store, as the caller has them. They say
    what the archive must hold: a run a record says succeeded gets a
    complete archive or none, and a split pipeline's archive holds its
    merged run. ``store``: where what was last verified as the run's
    evidence is kept. A directory that no longer holds it is not packaged:
    the archive that does is answered, with ``discrepancy``; where there is
    none, the request is refused, and the files are named. A run whose
    record says its evidence is unconfirmed is packaged only
    ``as_it_stands``, on a person's word, and that word is for the archive
    this call returns and no other. ``output_path``: an archive at a path
    of the caller's own, which is nobody's evidence by name; never over a
    file that is there, never under a name and in a place a listing would
    find it (``listed_under``: the server's runs directory), and no way
    round the word.

    Raises :class:`EvidenceOnDemandRefused` when no archive is given. A
    record is not changed by a refusal."""
    from ..experiment import (evidence_decision, evidence_publication,
                              evidence_readiness)
    real = os.path.realpath(run_directory)
    naming = [job for job in records if JobManager._speaks_for(job, real)]
    must_hold: list[str] = []
    named, named_is_current, withheld, unsettled = None, True, [], False
    on_a_word = False
    # A word a person gave for an archive of this run that the controller
    # has not taken up yet. It will be: that archive is the run's evidence
    # as soon as the controller comes to it, whatever this request finds,
    # so this request is decided as the controller will decide the next
    # one, against that archive. Before, a plain request made between the
    # word and the pass was answered with another archive, which the
    # record never came to name (an independent review, 2026-12-19).
    word = None
    if store is not None and not as_it_stands and naming:
        try:
            waiting = [one for one in store.evidence_check_requests()
                       if one.get("asItStands") and os.path.realpath(
                           str(one.get("runDirectory"))) == real]
        except Exception:  # noqa: BLE001 - then no word is known of here
            waiting = []
        for request in reversed(waiting):
            archive, _why = _word_stands(request, real)
            if archive is not None:
                word = (request, archive)
                break
    for job in naming:
        said = evidence_readiness.of(job.result)
        unsettled = unsettled or _last_word_still_speaks(said)
        if (isinstance(said, dict) and not as_it_stands and word is None
                and said.get("state") == evidence_readiness.UNCONFIRMED
                and said.get("comparedWith") != "lastVerified"):
            raise EvidenceOnDemandRefused(
                f"the evidence of {run_directory} is unconfirmed: "
                f"{said.get('reason')} {(said.get('repair') or {}).get('message')}",
                said)
        rr = job.requested_resources or {}
        merge_cfg = rr.get("shardMerge") or {}
        merged = (job.result or {}).get("mergedRunDirectory")
        if (rr.get("shardChildren") and merge_cfg.get("verb") == "pipeline"
                and isinstance(merged, str) and merged):
            must_hold.append(merged)
        place, _directory = JobManager._evidence_place(job.result or {})
        if place is None:
            continue
        if isinstance(said, dict):
            withheld.extend(one for one in (said.get("withheld") or [])
                            if isinstance(one, dict))
        current = isinstance(place.get(evidence_readiness.REFERENCE), dict)
        if named is None or (current and not named_is_current):
            reference = evidence_readiness.with_its_receipt(
                evidence_readiness.last_named(place), job.result)
            if reference is not None:
                named, named_is_current = reference, current
                on_a_word = current and _is_on_a_word(said, reference)
    baseline = None
    if store is not None:
        try:
            baseline = store.evidence_baseline(real)
        except Exception:  # noqa: BLE001 - then nothing is established here
            baseline = None
    if word is not None:
        request, archive = word
        named = {"bundlePath": archive.path, "bundleSha256": archive.sha256}
        named_is_current, withheld, unsettled, on_a_word = True, [], False, True
        baseline = evidence_decision.Baseline(
            members=evidence_decision.run_members(archive.carried),
            basis=evidence_decision.ACCEPTED, bundle_path=archive.path,
            bundle_sha256=archive.sha256)
    def looked_for(reference: dict) -> dict:
        # No file can be at a path with a NUL in it, or one that is no
        # text the filesystem takes (a lone surrogate), and nothing can
        # even look for one: the record names an archive that is not
        # there. It is spelled so that it is looked for, and not found,
        # like any other (this raised ``ValueError`` or
        # ``UnicodeEncodeError`` out of the request; two independent
        # reviews, 2026-12-19). The spelling is this request's alone: it
        # is written to no record and to no account.
        path = reference.get("bundlePath")
        if not isinstance(path, str):
            return reference
        spelled = path
        try:
            os.fsencode(spelled)
        except (UnicodeError, ValueError):
            spelled = spelled.encode("utf-8", "backslashreplace").decode("utf-8")
        spelled = spelled.replace("\0", "\\x00")
        return reference if spelled == path else {**reference, "bundlePath": spelled}
    if named is not None:
        named = looked_for(named)
    withheld = [looked_for(one) for one in withheld]
    found = evidence_decision.survey(
        real, baseline=baseline, named=named, named_is_current=named_is_current,
        withheld=withheld, as_it_stands=as_it_stands, first_word=not naming,
        unsettled=unsettled, on_a_word=on_a_word)
    on_record = next((said for said in (
        evidence_readiness.not_ready(job.result) for job in naming)
        if said is not None), None)

    def refused(decision) -> EvidenceOnDemandRefused:
        account = _evidence_not_ready(decision, real)
        shown = "; ".join(decision.reasons[:3]) + (
            f"; and {len(decision.reasons) - 3} more"
            if len(decision.reasons) > 3 else "")
        if (on_record or {}).get("state") == evidence_readiness.RETRYING:
            # The record says the server is trying again, and its retry
            # does more than this request can: for a run that was split it
            # first puts back what the retained parts prove. Telling the
            # person to put the files back was advice for work the server
            # is about to do itself (an independent review, 2026-12-19).
            return EvidenceOnDemandRefused(
                f"no archive of {run_directory} is given yet: {shown}. The "
                "run's record says the server is trying again on its own, "
                "and for a run that was split its retry first puts back "
                "what the run's retained parts prove. Nothing needs doing "
                "now: ask again after its next attempt, which the record "
                "gives the time of, or after the server next starts. If "
                "the files are still missing then, put them back as the "
                "run wrote them. No new archive was made, and the "
                "archives that are there are as they were",
                on_record, settle=False)
        return EvidenceOnDemandRefused(
            f"no archive of {run_directory} is given: {shown}. "
            f"{account['repair']['message']} No new archive was made, and "
            "the archives that are there are as they were",
            on_record or account, settle=bool(naming) and on_record is None)

    if output_path:
        # After the records were read: a path of the caller's own is not
        # a way to have a run packaged without the word, or to have a
        # directory that lost verified files packaged as the run.
        if found.lost or found.nothing_to_go_by:
            reasons, files = found.account()
            raise refused(evidence_decision.Decision(
                state=(evidence_readiness.UNCONFIRMED
                       if found.nothing_to_go_by or "changed" in found.lost.values()
                       else evidence_readiness.INCOMPLETE),
                outcome="refused",
                reasons=reasons or [found.nothing_to_go_by],
                affected_files=files))
        return {**evidence_publication.publish_at(
            run_directory, output_path, listed_under=listed_under,
            must_hold=must_hold), "reused": False}, False
    def log(line: str) -> None:
        # What a settlement did to an interrupted publication is said
        # here too, where no job is at hand: in the logs of the jobs that
        # speak for the run, and on the error output, which is the
        # server's log and the command's.
        print(f"[evidence] {line}", file=sys.stderr, flush=True)
        for job in naming:
            try:
                job.log(line)
            except Exception:  # noqa: BLE001 - said above all the same
                pass

    try:
        decision = evidence_decision.decide(
            found, must_hold=must_hold, must_be_complete=bool(naming), log=log)
    except evidence_publication.EvidenceNotPublished as exc:
        raise EvidenceOnDemandRefused(str(exc), on_record or (
            evidence_readiness.set_not_ready(
                {}, evidence_readiness.INCOMPLETE, real,
                reason=("The run's files do not make a complete archive: "
                        + exc.reasons[0] + "."),
                reasons=exc.reasons, affected_files=exc.affected_files,
                repair={"action": "inspectFiles",
                        "message": ("Put the named files back as the run "
                                    "wrote them, then package the run with "
                                    "the command, on the server."),
                        "command": f"steerlab-server bundle evidence {real}"}))
        ) from exc
    if decision.state != evidence_readiness.READY:
        raise refused(decision)
    evidence = decision.evidence

    def in_line(job) -> bool:
        place, _directory = JobManager._evidence_place(job.result or {})
        reference = (place or {}).get(evidence_readiness.REFERENCE)
        said = (place or {}).get(evidence_readiness.KEY)
        said = said if isinstance(said, dict) else {}
        # An archive is its path and its digest together, in EVERY place a
        # record names one and in its account (a fourth review of the
        # controller, 2026-12-19, D5: by path alone, and by the first
        # place alone, a record that named this path under another digest
        # anywhere was never brought into line; an import by its receipt
        # failed, and both clients refuse one path under two digests).
        took = said.get("acceptedAsItStands")
        return (isinstance(reference, dict)
                and evidence_readiness.names_only(job.result, evidence)
                and bool(said.get("discrepancy")) == bool(decision.discrepancy)
                and bool(said.get("departsFromVerified")) == bool(decision.over)
                and all(bool(said.get(key)) == bool(answer.get(key))
                        for key in HISTORY_NOTES)
                # A person's word on a run whose record asks for that review
                # (an archive put in place of the recorded one) is recorded,
                # once, for this archive.
                and not (as_it_stands
                         and any(said.get(key) for key in HISTORY_NOTES)
                         and not (isinstance(took, dict) and took.get(
                             "bundleSha256") == evidence.get("bundleSha256"))))
    answer = {**evidence, "reused": decision.reused}
    # An archive put at the recorded path in place of the one the record
    # named, that could not be compared with it, or that held more than
    # the record's list: said in the answer exactly as the controller
    # writes it on the record (``JobManager._name_as_evidence``), from what
    # a ready record already says, whichever route decides first and in
    # whichever order (the answer and the record differed by route; a
    # second independent review, 2026-12-19).
    earlier_notes: dict = {}
    for job in naming:
        try:
            place, _directory = JobManager._evidence_place(job.result or {})
            said = (place or {}).get(evidence_readiness.KEY)
            if not evidence_readiness.is_ready(said):
                continue
            for key in HISTORY_NOTES:
                if key not in earlier_notes and isinstance(said.get(key), dict):
                    earlier_notes[key] = said[key]
        except Exception:  # noqa: BLE001 - then it is said as of now
            continue
    note = evidence_readiness.replacement_not_compared(
        decision.uncompared, earlier_notes.get("replacementNotCompared"),
        now=time.time())
    if note is not None:
        answer["replacementNotCompared"] = note
    gained = evidence_readiness.gained_since_recorded(
        decision.gained, earlier_notes.get("gainedSinceRecorded"), now=time.time())
    if gained is not None:
        answer["gainedSinceRecorded"] = gained
    if decision.discrepancy:
        answer["discrepancy"] = _evidence_discrepancy(decision, real)
    over = decision.over
    if over:
        # Nothing is refused for it: the later archive is the answer, and
        # the answer says what it does not hold of the earlier one. With
        # ONE time, kept with the account: the time it was first said,
        # by a request or by the controller, and not a new one at every
        # request (an independent review, 2026-12-19). Where the account
        # has none yet, a record that already says it of this archive
        # gives it.
        since = _a_time(over.get("since"))
        for job in naming if since is None else ():
            try:
                place, _directory = JobManager._evidence_place(job.result or {})
                said = ((place or {}).get(evidence_readiness.KEY) or {}).get(
                    "departsFromVerified")
                if (in_line(job) and isinstance(said, dict)
                        and said.get("earlier") == over.get("earlier")
                        and _a_time(said.get("since")) is not None):
                    since = said["since"]
                    break
            except Exception:  # noqa: BLE001 - then it is said as of now
                continue
        over = {**over, "since": time.time() if since is None else since}
        answer["departsFromVerified"] = evidence_readiness.departure(
            over, since=over["since"])
    if (store is not None and decision.members is not None and naming
            and not as_it_stands and word is None):
        # What this archive holds is what the run's evidence holds, where
        # a record says the run is finished: a run no record speaks for
        # may still be being written. A person's word is the controller's
        # to adopt, with the record.
        try:
            store.set_evidence_baseline(
                real, decision.members,
                basis=(evidence_decision.ACCEPTED
                       if decision.basis == evidence_decision.ACCEPTED
                       and decision.members == decision.established
                       else evidence_decision.ARCHIVE),
                bundle_path=evidence.get("bundlePath"),
                bundle_sha256=evidence.get("bundleSha256"),
                over=over)
        except Exception:  # noqa: BLE001 - the answer does not depend on it
            pass
    return answer, any(not in_line(job) for job in naming)


#: The notes of a run's history that a ready record keeps whatever archive
#: it names since (``evidence_readiness.replacement_not_compared`` and
#: ``gained_since_recorded``).
HISTORY_NOTES = ("replacementNotCompared", "gainedSinceRecorded")


def _is_a_possible_path(path: str) -> bool:
    """Whether a file can be at ``path`` and a record can say so: no NUL
    in it, and text (a lone surrogate is not, and no JSON answer holds
    one)."""
    try:
        path.encode("utf-8")
    except UnicodeError:
        return False
    return "\0" not in path


def _a_word_ends_the_note(store, packaged: str, baseline, reference):
    """The account of the run at ``packaged``, for a record that is on a
    person's word for the archive ``reference``: without the note of what
    that archive departs from, which the word ends, and with the store
    told so. The write at the adoption alone could fail, and the note
    then came back on the job's next archive (a third independent
    review, 2026-12-19). Only where the account is of that very archive:
    a word for one archive says nothing of a later one, whose note
    another record of the run may be carrying (a fourth review, the same
    day: it was cleared)."""
    if baseline is None or not baseline.over or not baseline.bundle_path:
        return baseline
    try:
        same = os.path.realpath(str(baseline.bundle_path)) == os.path.realpath(
            str((reference or {}).get("bundlePath")))
    except (ValueError, OSError):
        same = False
    if not same or (baseline.bundle_sha256 and (reference or {}).get(
            "bundleSha256") not in (None, baseline.bundle_sha256)):
        return baseline
    try:
        store.set_evidence_baseline(
            packaged, baseline.members, basis=baseline.basis,
            bundle_path=baseline.bundle_path,
            bundle_sha256=baseline.bundle_sha256, over=False)
    except Exception:  # noqa: BLE001 - it is tried at the next decision
        pass
    return dataclasses.replace(baseline, over=None)


def _a_time(value) -> float | None:
    """``value`` where it is a time a record or an account can give: a
    number a clock gives. One that is not finite raised out of the
    request, which no JSON holds, and went to the record (a second
    independent review, 2026-12-19)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def jobs_named_against_the_disk(run_directory: str, records) -> list["Job"]:
    """The jobs that ended WITHOUT succeeding whose record names an archive
    in ``run_directory`` otherwise than it is on disk
    (``evidence_readiness.off_the_disk``): a failure's partial archive is
    written again under one path, so its record can name that path under
    the digest of an earlier writing, or under two. The controller brings
    such a record to the bytes on disk (``request_evidence_check``); it is
    never given the archive a request made of the run's files, which is
    not that job's. A job that has not ended writes its own record."""
    from ..experiment import bundles, evidence_readiness

    def in_doubt(job) -> bool:
        if job.status not in TERMINAL or job.status == "succeeded":
            return False
        try:
            return bool(evidence_readiness.off_the_disk(
                job.result, within=run_directory,
                digest_of=bundles.sha256_file))
        except (ValueError, TypeError, AttributeError):
            # A record whose path cannot be a path names nothing that is
            # on a disk, and does not stop the others from being read.
            return False
    return [job for job in records if in_doubt(job)]


class DurableJobStore:
    def __init__(self, path: str | None = None):
        profile = ServerProfile.from_env()
        self.path = path or os.environ.get(
            "STEERLAB_JOBS_DB",
            os.path.join(profile.metadata_root, "jobs.sqlite"),
        )
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._lock = threading.RLock()
        self._init()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        # An ordered read of the whole job list sorts more than SQLite keeps
        # in memory by default, and SQLite puts the rest in a file in the
        # machine's temporary folder. On a node where that file cannot be
        # made, the read fails with "unable to open database file" although
        # the database is open, and a controller exits at start. The sort
        # stays in memory instead. Reading the whole list already holds every
        # row there; the one read that returns less than it sorts, the tail
        # of each job's log, was measured at 26 MB over a 173 MB store.
        conn.execute("PRAGMA temp_store = MEMORY")
        return conn

    def _init(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            job_ownership.initialize(conn)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL,
                    result_json TEXT,
                    error TEXT,
                    requested_resources_json TEXT,
                    output_artifacts_json TEXT,
                    executor TEXT,
                    executor_job_id TEXT,
                    cancellation_requested INTEGER NOT NULL DEFAULT 0,
                    capability_snapshot_json TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS job_logs (
                    job_id TEXT NOT NULL,
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    message TEXT NOT NULL
                )
            """)
            # Without this, every per-job log read scans the whole table —
            # and the jobs list reads a tail for EVERY job, over a database
            # that typically lives on NFS.
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_job_logs_job_seq
                ON job_logs(job_id, seq)
            """)
            # A researcher's acceptance of a held merge, asked for by a
            # process that is not the controller (`steerlab-server jobs
            # merge`). The controller holds its jobs in memory and is the
            # one writer of their rows, so such a process records the
            # request here and the controller applies it on its next pass
            # (`JobManager._apply_merge_acceptance_requests`).
            conn.execute("""
                CREATE TABLE IF NOT EXISTS merge_acceptance_requests (
                    job_id TEXT PRIMARY KEY,
                    requested_at REAL NOT NULL,
                    review TEXT
                )
            """)
            # ``review``: what the accepting process was shown
            # (``sharding.review_of``). A table made before it has no such
            # column.
            if "review" not in {row["name"] for row in conn.execute(
                    "PRAGMA table_info(merge_acceptance_requests)")}:
                conn.execute(
                    "ALTER TABLE merge_acceptance_requests ADD COLUMN review TEXT")
            # A run whose archive was published by a process that is not
            # the controller (`steerlab-server bundle evidence`), for the
            # same reason as above: the controller is the one writer of its
            # jobs' records, so it is asked here to hold the records that
            # name the run to the archive that is there now
            # (`JobManager._apply_evidence_check_requests`).
            conn.execute("""
                CREATE TABLE IF NOT EXISTS evidence_check_requests (
                    run_directory TEXT PRIMARY KEY,
                    requested_at REAL NOT NULL,
                    as_it_stands INTEGER NOT NULL DEFAULT 0
                )
            """)
            # One row a request, each with the exact archive it is about
            # (a fourth review of the controller, 2026-12-19, D3). The
            # table above kept one row a directory and combined the flags,
            # so a person's word for one archive passed to whatever the
            # directory held when the controller came to it, and to any
            # later request. Rows an earlier release left there are moved
            # here as plain checks: a word with no archive named is a word
            # for none.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS evidence_requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_directory TEXT NOT NULL,
                    requested_at REAL NOT NULL,
                    as_it_stands INTEGER NOT NULL DEFAULT 0,
                    bundle_path TEXT,
                    bundle_sha256 TEXT,
                    run_id TEXT
                )
            """)
            conn.execute(
                "INSERT INTO evidence_requests (run_directory, requested_at, "
                "as_it_stands) SELECT run_directory, requested_at, "
                "as_it_stands FROM evidence_check_requests")
            conn.execute("DELETE FROM evidence_check_requests")
            # What was last established as a run's evidence: member names
            # and hashes, by the run's real path (the same review, D1 and
            # D2; ``experiment.evidence_decision``). Outside the run, and
            # not in the job's result, which every listing reads.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS evidence_baselines (
                    run_directory TEXT PRIMARY KEY,
                    updated_at REAL NOT NULL,
                    basis TEXT NOT NULL,
                    bundle_path TEXT,
                    bundle_sha256 TEXT,
                    members_json TEXT NOT NULL
                )
            """)
            if "over_json" not in {row["name"] for row in conn.execute(
                    "PRAGMA table_info(evidence_baselines)")}:
                # What the account's archive departs from, where it was
                # taken as the later word over an earlier one (a third
                # independent review, 2026-12-19).
                conn.execute(
                    "ALTER TABLE evidence_baselines ADD COLUMN over_json TEXT")

    def request_merge_acceptance(self, job_id: str, review: str | None = None) -> bool:
        """Record that the held merge of ``job_id`` is accepted, for the
        controller to apply, with the ``review`` the accepting process read.
        False when one is already on record."""
        with self._lock, self._connect() as conn:
            return conn.execute(
                "INSERT OR IGNORE INTO merge_acceptance_requests "
                "(job_id, requested_at, review) VALUES (?, ?, ?)",
                (job_id, time.time(), review)).rowcount == 1

    def merge_acceptance_requests(self) -> list[tuple[str, float, str | None]]:
        """``(job id, when it was recorded, the review it was given for)``,
        oldest first."""
        with self._lock, self._connect() as conn:
            return [(row["job_id"], float(row["requested_at"]), row["review"])
                    for row in conn.execute(
                        "SELECT job_id, requested_at, review FROM "
                        "merge_acceptance_requests ORDER BY requested_at")]

    def clear_merge_acceptance(self, job_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM merge_acceptance_requests WHERE job_id = ?",
                         (job_id,))

    def request_evidence_check(self, run_directory: str, *,
                               as_it_stands: bool = False,
                               receipt: dict | None = None) -> None:
        """Ask the controller to decide again the evidence of every record
        that names ``run_directory``. ``receipt``: the archive the asking
        process was given (``bundlePath``, ``bundleSha256``, ``runID``).
        ``as_it_stands``: a person packaged the run as it is, on purpose;
        that word is for the archive in ``receipt`` and for no other, and
        each request is a row of its own."""
        receipt = receipt if isinstance(receipt, dict) else {}
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO evidence_requests (run_directory, requested_at, "
                "as_it_stands, bundle_path, bundle_sha256, run_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (os.path.realpath(run_directory), time.time(),
                 int(bool(as_it_stands)), receipt.get("bundlePath"),
                 receipt.get("bundleSha256"), receipt.get("runID")))

    def evidence_check_requests(self) -> list[dict]:
        """The requests not yet answered, oldest first: ``id``,
        ``runDirectory``, ``requestedAt``, ``asItStands``, and the archive
        each is about (``bundlePath``, ``bundleSha256``, ``runID``)."""
        with self._lock, self._connect() as conn:
            return [{"id": int(row["id"]),
                     "runDirectory": row["run_directory"],
                     "requestedAt": float(row["requested_at"]),
                     "asItStands": bool(row["as_it_stands"]),
                     "bundlePath": row["bundle_path"],
                     "bundleSha256": row["bundle_sha256"],
                     "runID": row["run_id"]}
                    for row in conn.execute(
                        "SELECT * FROM evidence_requests ORDER BY id")]

    def clear_evidence_check(self, request_id: int) -> None:
        """Clear one request that was answered."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM evidence_requests WHERE id = ?",
                         (int(request_id),))

    def evidence_baseline(self, run_directory: str):
        """What was last established as the evidence of ``run_directory``
        (``experiment.evidence_decision.Baseline``), or None."""
        from ..experiment.evidence_decision import Baseline
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM evidence_baselines WHERE run_directory = ?",
                (os.path.realpath(run_directory),)).fetchone()
        if row is None:
            return None
        try:
            members = json.loads(row["members_json"])
        except ValueError:
            return None
        if not isinstance(members, dict):
            return None
        try:
            over = json.loads(row["over_json"]) if row["over_json"] else None
        except (ValueError, RecursionError):
            over = None
        return Baseline(members=members, basis=row["basis"],
                        bundle_path=row["bundle_path"],
                        bundle_sha256=row["bundle_sha256"],
                        updated_at=float(row["updated_at"]),
                        over=over if self._is_a_departure(over) else None)

    @staticmethod
    def _is_a_departure(over) -> bool:
        """Whether a stored value has the shape of what is kept of a
        departure (``evidence_decision.Baseline.over``): anything else is
        no note, and says nothing (a value of another shape raised
        ``TypeError`` out of a request; an independent review,
        2026-12-19)."""
        if not isinstance(over, dict):
            return False
        earlier = over.get("earlier")
        return (isinstance(earlier, dict)
                and isinstance(earlier.get("bundlePath"), str)
                and _is_a_possible_path(earlier["bundlePath"])
                and isinstance(earlier.get("bundleSha256"), (str, type(None)))
                and all(isinstance(over.get(key), list)
                        and all(isinstance(one, str) for one in over[key])
                        for key in ("missing", "changed"))
                and bool(over["missing"] or over["changed"])
                # What each listed file was verified as, where it is
                # kept: every listed file, and nothing else.
                and ("held" not in over or (
                    isinstance(over["held"], dict)
                    and all(isinstance(name, str) and isinstance(digest, str)
                            for name, digest in over["held"].items())
                    and set(over["held"]) == {*over["missing"],
                                              *over["changed"]})))

    def forget_evidence_baseline(self, run_directory: str) -> None:
        """Drop what is kept as established for ``run_directory``: for a
        directory that is no longer the run it was (one removed and made
        again under the same name). The next decision then goes by the
        archive the run's record names, as for a record written before
        anything was kept."""
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM evidence_baselines WHERE run_directory = ?",
                         (os.path.realpath(run_directory),))

    def set_evidence_baseline(self, run_directory: str, members: dict, *,
                              basis: str, bundle_path: str | None = None,
                              bundle_sha256: str | None = None,
                              over: dict | bool | None = None) -> None:
        """``over``: what this account's archive departs from
        (``evidence_decision.Baseline.over``). Where none is given, what
        is on record of it stays for as long as the account is of the
        same archive, and goes when the account moves to another.
        ``False``: it goes now, whatever the archive (a person took the
        archive as it stands, which is said in its own place)."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO evidence_baselines (run_directory, updated_at, "
                "basis, bundle_path, bundle_sha256, members_json, over_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(run_directory) DO "
                "UPDATE SET updated_at = excluded.updated_at, "
                "basis = excluded.basis, members_json = excluded.members_json, "
                "over_json = CASE WHEN ? THEN NULL "
                "WHEN excluded.over_json IS NOT NULL THEN excluded.over_json "
                "WHEN evidence_baselines.bundle_path IS excluded.bundle_path "
                "AND (evidence_baselines.bundle_sha256 IS NULL OR "
                "evidence_baselines.bundle_sha256 IS excluded.bundle_sha256) "
                "THEN evidence_baselines.over_json ELSE NULL END, "
                "bundle_path = excluded.bundle_path, "
                "bundle_sha256 = excluded.bundle_sha256",
                (os.path.realpath(run_directory), time.time(), basis,
                 bundle_path, bundle_sha256,
                 json.dumps(members, sort_keys=True, separators=(",", ":")),
                 json.dumps(over, sort_keys=True) if over else None,
                 int(over is False)))

    def change_if_still(self, job_id: str, decide) -> dict | None:
        """Change a job's record only as the store holds it NOW, in one
        transaction: ``decide(record)`` is given the durable ``status``,
        ``error``, ``result``, and ``requestedResources``, and returns the
        fields to write (any of ``status``, ``error``, ``finishedAt``,
        ``result``, ``requestedResources``), or raises to leave the record
        as it is. Returns the fields written, or None for an unknown job.

        For a change asked for from outside the monitor's pass (external
        review 2026-12-18, F2): what such a caller read from the
        controller's memory a moment ago may no longer be the job's state,
        and a whole record written back from that reading undoes whatever
        the job has become since. The decision is made on the stored
        record, and the write lands only on those same bytes."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, error, finished_at, result_json, "
                "requested_resources_json FROM jobs WHERE id = ?",
                (job_id,)).fetchone()
            if row is None:
                return None
            result = _loads(row["result_json"])
            resources = _loads(row["requested_resources_json"])
            changed = decide({
                "status": row["status"], "error": row["error"],
                "result": result if isinstance(result, dict) else {},
                "requestedResources": (resources if isinstance(resources, dict)
                                       else {})})
            written = {
                "status": changed.get("status", row["status"]),
                "error": changed.get("error", row["error"]),
                "finishedAt": changed.get("finishedAt", row["finished_at"]),
                "result": changed.get("result", result),
                "requestedResources": changed.get("requestedResources",
                                                  resources)}
            cur = conn.execute(
                "UPDATE jobs SET status = ?, error = ?, finished_at = ?, "
                "result_json = ?, requested_resources_json = ? WHERE id = ? "
                "AND status IS ? AND result_json IS ? "
                "AND requested_resources_json IS ?",
                (written["status"], written["error"], written["finishedAt"],
                 _dumps(written["result"]),
                 _dumps(written["requestedResources"]), job_id,
                 row["status"], row["result_json"],
                 row["requested_resources_json"]))
            if cur.rowcount != 1:
                raise sqlite3.OperationalError(
                    f"job {job_id} changed while it was being changed")
            return written

    def insert(self, job: "Job") -> None:
        allocation = job_ownership.current_allocation()
        with self._lock, self._connect() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO jobs (
                    id, kind, status, created_at, started_at, finished_at,
                    result_json, error, requested_resources_json,
                    output_artifacts_json, executor, executor_job_id,
                    cancellation_requested, capability_snapshot_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                job.id, job.kind, job.status, job.created_at, job.started_at,
                job.finished_at, _dumps(job.result), job.error,
                _dumps(job.requested_resources), _dumps(job.output_artifacts),
                job.executor, job.executor_job_id, int(job.cancelled),
                _dumps(job.capability_snapshot),
            ))

            job_ownership.record(conn, job.id, allocation)

    @staticmethod
    def recovery_token(row: sqlite3.Row, owner: dict | None) -> str:
        return hashlib.sha256(json.dumps(
            {"job": dict(row), "owner": owner}, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def recovery_eligible(row: sqlite3.Row) -> bool:
        return (row["executor"] == "local" and row["status"] in {
            "running", "pending", "cancelling"}) or (
            row["executor"] == "slurm" and row["status"] == "pending"
            and bool(json.loads(row["requested_resources_json"] or "{}").get("parallelJobs")))

    def recovery_report(self, job_id: str, *, allocation_states: dict | None = None) -> dict:
        """Observe one record. Scheduler queries hold no SQLite transaction."""
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN")
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            owner = job_ownership.read(conn, job_id)
        if row is None:
            raise ValueError("job not found")
        return {"jobID": job_id, "status": row["status"], "owner": owner,
                "eligible": self.recovery_eligible(row),
                "ownerState": job_ownership.owner_state(owner, allocation_states),
                "reviewToken": self.recovery_token(row, owner),
                "repairAction": "Inspect the original controller and establish that it has exited; "
                    "then use jobs recover with this review token, --confirm-owner-exited and --reason. "
                    "Do not recover while controller liveness remains uncertain."}

    def claim_orphan(self, job_id: str, *, review_token: str | None = None,
                     reason: str = "", allocation_states: dict | None = None) -> "Job | None":
        """Prove exit or audit explicit operator attestation, then claim once.

        All scheduler I/O precedes the write transaction. The complete job and
        owner snapshot is checked again under the lock, including the unique
        owner instance, so an intervening writer or recoverer invalidates proof.
        """
        report = self.recovery_report(job_id, allocation_states=allocation_states)
        explicit = review_token is not None
        if explicit and (review_token != report["reviewToken"] or not reason.strip()):
            raise ValueError("stale recovery review or missing reason; inspect recovery again")
        if not report["eligible"] or report["ownerState"] == "live":
            if explicit:
                raise ValueError("job is not recoverable or its controller is still live")
            return None
        if not explicit and report["ownerState"] != "exited":
            return None
        allocation = job_ownership.current_allocation()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            owner = job_ownership.read(conn, job_id)
            if row is None or self.recovery_token(row, owner) != report["reviewToken"]:
                if explicit:
                    raise ValueError("job changed since recovery review; inspect recovery again")
                return None
            job_ownership.record(conn, job_id, allocation)
            job_ownership.audit(conn, job_id, owner,
                                "operator-attested-exit" if explicit else "proven-exit",
                                reason, report["reviewToken"])
        return self._from_row(row)

    def update(self, job: "Job") -> None:
        with self._lock, self._connect() as conn:
            conn.execute("""
                UPDATE jobs SET
                    status = ?, started_at = ?, finished_at = ?,
                    result_json = ?, error = ?, requested_resources_json = ?,
                    output_artifacts_json = ?, executor = ?, executor_job_id = ?,
                    cancellation_requested = ?, capability_snapshot_json = ?
                WHERE id = ?
            """, (
                job.status, job.started_at, job.finished_at, _dumps(job.result),
                job.error, _dumps(job.requested_resources), _dumps(job.output_artifacts),
                job.executor, job.executor_job_id, int(job.cancelled),
                _dumps(job.capability_snapshot), job.id,
            ))

    def append_log(self, job_id: str, message: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO job_logs (job_id, timestamp, message) VALUES (?, ?, ?)",
                (job_id, time.time(), message),
            )

    def log_tails(self, limit: int = 50) -> dict[str, list[str]]:
        """The last ``limit`` log lines of EVERY job, one query, one connection.

        The jobs list needs a tail for every job at once; calling ``logs()``
        per job opens a fresh connection each time — over an NFS-resident
        database that turned GET /api/jobs into a minutes-long request
        (344 jobs ≈ 100 s measured on the cluster, 2026-08-09)."""
        sql = ("SELECT job_id, message FROM ("
               "SELECT job_id, message, seq, ROW_NUMBER() OVER ("
               "PARTITION BY job_id ORDER BY seq DESC) AS rn FROM job_logs) "
               "WHERE rn <= ? ORDER BY job_id, seq")
        tails: dict[str, list[str]] = {}
        with self._lock, self._connect() as conn:
            for row in conn.execute(sql, (limit,)):
                tails.setdefault(row["job_id"], []).append(row["message"])
        return tails

    def logs(self, job_id: str, limit: int | None = None) -> list[str]:
        sql = "SELECT message FROM job_logs WHERE job_id = ? ORDER BY seq"
        params: tuple = (job_id,)
        if limit is not None:
            sql = ("SELECT message FROM job_logs WHERE job_id = ? "
                   "ORDER BY seq DESC LIMIT ?")
            params = (job_id, limit)
        with self._lock, self._connect() as conn:
            rows = [row["message"] for row in conn.execute(sql, params)]
        return list(reversed(rows)) if limit is not None else rows

    def last_log_timestamp(self, job_id: str, *,
                           before: float | None = None) -> float | None:
        """The epoch second of the job's newest log line — optionally only
        among lines written strictly BEFORE ``before``. The auto-resubmit
        staleness guard reads the lines written before the current
        controller instance started: a controller's own transition notes are
        written by the very tick that evaluates the guard and cannot count as
        the run's activity."""
        sql = "SELECT MAX(timestamp) AS ts FROM job_logs WHERE job_id = ?"
        params: tuple = (job_id,)
        if before is not None:
            sql += " AND timestamp < ?"
            params = (job_id, before)
        with self._lock, self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        value = row["ts"] if row is not None else None
        return float(value) if value is not None else None

    def mark_cancel_requested(self, job_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE jobs SET cancellation_requested = 1 WHERE id = ?", (job_id,))
            return cur.rowcount > 0

    def cancel_requested(self, job_id: str) -> bool:
        """Whether a cancel is on record for the job, as the store holds it
        now."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT cancellation_requested FROM jobs WHERE id = ?",
                (job_id,)).fetchone()
        return bool(row is not None and row["cancellation_requested"])

    #: A resubmission claim older than this is treated as abandoned (the
    #: claimant crashed between claiming and sbatch). Long enough that no
    #: live sbatch call outlasts it; short enough that a crash does not
    #: park a resumable run for good.
    RESUBMIT_CLAIM_STALE_SECONDS = 600.0

    def claim_resubmit(self, job_id: str, claimant: str,
                       token: str | None = None) -> tuple[bool, dict]:
        """Atomically claim the right to resubmit ``job_id`` (external review
        2026-07-22, finding 1: the manual Resume verb and the auto-resubmit
        tick both ran check-then-sbatch with no shared claim, so a double
        click or a manual-overlapping-auto could launch two Slurm processes
        appending to the same run directory).

        The claim is a durable compare-and-set on the job record's
        ``result_json``: a ``resubmitClaim`` stamp lands only when (a) no
        ``resubmittedAs`` stamp exists, (b) no claim exists at all,
        and (c) the row's bytes are exactly the bytes just read — so two
        claimants (threads OR processes over the same store) can never both
        win. Returns ``(claimed, result_after)``; on a lost race
        ``result_after`` is the current result, whose ``resubmittedAs`` (if
        already stamped) is the honest "already resumed as" answer.

        ``token`` is the durable, scheduler-findable submission token the
        winner will sbatch under (``--job-name``). It lands IN the claim
        BEFORE any sbatch, so a claimant that dies between sbatch and its
        continuation record leaves a searchable trail.

        A STALE claim is deliberately NOT taken over here (resume
        crash-safety, 2026-07-23): the claimant may have died AFTER sbatch
        with the continuation record unwritten, and blind takeover would
        double-submit. The manager resolves stale claims by searching the
        scheduler for the claim's token first
        (``JobManager._resolve_stale_claim``); only a proven-absent
        submission reclaims (``takeover_stale_claim``)."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT result_json FROM jobs WHERE id = ?",
                               (job_id,)).fetchone()
            if row is None:
                return False, {}
            current = row["result_json"]
            result = _loads(current)
            result = result if isinstance(result, dict) else {}
            if result.get("resubmittedAs"):
                return False, result
            if isinstance(result.get("resubmitClaim"), dict):
                return False, result
            new_result = {k: v for k, v in result.items() if k != "resubmitClaim"}
            claim: dict = {"claimant": claimant, "at": time.time()}
            if token:
                claim["token"] = token
            new_result["resubmitClaim"] = claim
            cur = conn.execute(
                "UPDATE jobs SET result_json = ? WHERE id = ? "
                "AND result_json IS ?",
                (_dumps(new_result), job_id, current))
            if cur.rowcount != 1:
                # A concurrent writer changed the row between read and CAS —
                # treated as a lost race; the caller re-reads on its side.
                return False, result
            return True, new_result

    @classmethod
    def claim_is_stale(cls, result: dict) -> bool:
        """Whether ``result`` carries a resubmission claim older than the
        stale window — the claimant is presumed dead, and the claim needs
        RESOLUTION (scheduler search), never blind takeover."""
        claim = (result or {}).get("resubmitClaim")
        if not isinstance(claim, dict):
            return False
        age = time.time() - float(claim.get("at") or 0)
        return age >= cls.RESUBMIT_CLAIM_STALE_SECONDS

    def takeover_stale_claim(self, job_id: str, claimant: str,
                             token: str | None = None) -> tuple[bool, dict]:
        """Replace a STALE claim with ``claimant``'s own — legal only after
        the manager proved (scheduler search by the old claim's token, or a
        human's explicit Resume consent where no token exists) that the dead
        claimant's sbatch never happened. Same CAS discipline as
        ``claim_resubmit``; refuses when the claim is live, absent, or a
        ``resubmittedAs`` stamp landed meanwhile."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT result_json FROM jobs WHERE id = ?",
                               (job_id,)).fetchone()
            if row is None:
                return False, {}
            current = row["result_json"]
            result = _loads(current)
            result = result if isinstance(result, dict) else {}
            if result.get("resubmittedAs"):
                return False, result
            if not self.claim_is_stale(result):
                return False, result
            new_result = {k: v for k, v in result.items() if k != "resubmitClaim"}
            claim: dict = {"claimant": claimant, "at": time.time()}
            if token:
                claim["token"] = token
            new_result["resubmitClaim"] = claim
            cur = conn.execute(
                "UPDATE jobs SET result_json = ? WHERE id = ? "
                "AND result_json IS ?",
                (_dumps(new_result), job_id, current))
            if cur.rowcount != 1:
                return False, result
            return True, new_result

    def stamp_claim_reconciliation_required(self, job_id: str,
                                            message: str) -> dict | None:
        """Durably mark a stale claim ``reconciliationRequired`` with a
        plain-language operator message: the scheduler could not be searched
        for the claim's submission token, so NOTHING may be resubmitted
        automatically (at-most-once beats liveness). The claim keeps its
        claimant/at/token so a later tick — or an operator — can still
        resolve it once the scheduler answers. Idempotent; returns the
        result after stamping, or None when nothing changed."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT result_json FROM jobs WHERE id = ?",
                               (job_id,)).fetchone()
            if row is None:
                return None
            result = _loads(row["result_json"])
            if not isinstance(result, dict):
                return None
            claim = result.get("resubmitClaim")
            if not isinstance(claim, dict):
                return None
            if (claim.get("reconciliationRequired")
                    and claim.get("operatorMessage") == message):
                return result
            new_claim = dict(claim)
            new_claim["reconciliationRequired"] = True
            new_claim["operatorMessage"] = message
            new_result = {**result, "resubmitClaim": new_claim}
            conn.execute(
                "UPDATE jobs SET result_json = ? WHERE id = ? "
                "AND result_json IS ?",
                (_dumps(new_result), job_id, row["result_json"]))
            return new_result

    def read_result(self, job_id: str) -> dict:
        """The DURABLE result for ``job_id``, straight from SQLite — what
        another process's writes look like. The in-memory catalog only sees
        this process's own updates (finding: the manual loser-wait polled
        memory and missed a sibling process's continuation)."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT result_json FROM jobs WHERE id = ?",
                               (job_id,)).fetchone()
        if row is None:
            return {}
        result = _loads(row["result_json"])
        return result if isinstance(result, dict) else {}

    def find_resubmissions_of(self, job_id: str) -> list["Job"]:
        """Every job in the DURABLE store born as a resubmission of
        ``job_id`` (``requestedResources.resubmitOf``), loaded fresh from
        SQLite so continuations written by another process are visible."""
        with self._lock, self._connect() as conn:
            rows = list(conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC"))
        out: list[Job] = []
        for row in rows:
            if row["id"] == job_id:
                continue
            rr = _loads(row["requested_resources_json"])
            if isinstance(rr, dict) and rr.get("resubmitOf") == job_id:
                out.append(self._from_row(row))
        return out

    def release_resubmit_claim(self, job_id: str, claimant: str) -> dict | None:
        """Drop ``claimant``'s resubmission claim (sbatch failed — a later
        tick or click must be able to retry). Only the claim's own claimant
        may release it. Returns the result after release, or None when
        nothing changed."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT result_json FROM jobs WHERE id = ?",
                               (job_id,)).fetchone()
            if row is None:
                return None
            result = _loads(row["result_json"])
            if not isinstance(result, dict):
                return None
            claim = result.get("resubmitClaim")
            if not (isinstance(claim, dict) and claim.get("claimant") == claimant):
                return None
            new_result = {k: v for k, v in result.items() if k != "resubmitClaim"}
            conn.execute(
                "UPDATE jobs SET result_json = ? WHERE id = ? "
                "AND result_json IS ?",
                (_dumps(new_result), job_id, row["result_json"]))
            return new_result

    @contextmanager
    def exclusive_snapshot(self):
        """Hold durable job registration/updates while consuming a fresh snapshot.

        Used by bounded artifact removal. A second controller cannot register
        work between dependency admission and removal, and its existing jobs
        are visible even when this manager's in-memory list predates them.
        The consumer must not mutate this store within the transaction.
        """
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = list(conn.execute("SELECT * FROM jobs ORDER BY created_at DESC"))
            yield {row["id"]: self._from_row(row) for row in rows}

    def load_all(self) -> dict[str, "Job"]:
        try:
            with self._lock, self._connect() as conn:
                rows = list(conn.execute(
                    "SELECT * FROM jobs ORDER BY created_at DESC"))
        except sqlite3.OperationalError as exc:
            # This is the read a controller makes first. SQLite's own words
            # name no file, so the job's output says which store it was.
            raise sqlite3.OperationalError(
                f"{exc}: the job list could not be read from {self.path}"
            ) from exc
        return {row["id"]: self._from_row(row) for row in rows}

    def _from_row(self, row: sqlite3.Row) -> "Job":
        job = Job(
            id=row["id"],
            kind=row["kind"],
            status=row["status"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            result=_loads(row["result_json"]),
            error=row["error"],
            requested_resources=_loads(row["requested_resources_json"]) or {},
            output_artifacts=_loads(row["output_artifacts_json"]) or [],
            executor=row["executor"] or "local",
            executor_job_id=row["executor_job_id"],
            capability_snapshot=_loads(row["capability_snapshot_json"]) or {},
            _store=self,
        )
        if row["cancellation_requested"]:
            job._cancel.set()
        for line in self.logs(job.id, limit=2000):
            job._logs.append(line)
        return job


def _dumps(value: object) -> str | None:
    if value is None:
        return None
    return json.dumps(value, sort_keys=True)


def _loads(value: str | None) -> object | None:
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


@dataclass
class Job:
    id: str
    kind: str
    status: str = "pending"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result: dict | None = None
    error: str | None = None
    requested_resources: dict = field(default_factory=dict)
    output_artifacts: list[dict] = field(default_factory=list)
    executor: str = "local"
    executor_job_id: str | None = None
    capability_snapshot: dict = field(default_factory=dict)
    _logs: deque = field(default_factory=lambda: deque(maxlen=2000))
    _cancel: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _store: DurableJobStore | None = None

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def finished_before_cancel(self, message: str) -> None:
        """Withdraw a cancel that arrived after the work had already finished.

        A worker whose own durable record says the work succeeded calls this
        before it returns, so a cancel that lost the race does not relabel a
        finished result as cancelled. It says so in the job's log."""
        if self._cancel.is_set():
            self._cancel.clear()
            self.log(message)

    def log(self, message: str) -> None:
        with self._lock:
            self._logs.append(message)
        if self._store is not None:
            self._store.append_log(self.id, message)

    def log_tail(self, n: int = 50) -> list[str]:
        if self._store is not None:
            return self._store.logs(self.id, limit=n)
        with self._lock:
            return list(self._logs)[-n:]

    def all_logs(self) -> list[str]:
        if self._store is not None:
            return self._store.logs(self.id)
        with self._lock:
            return list(self._logs)

    def to_dict(self, *, log_tail: list[str] | None = None) -> dict:
        # ``log_tail`` lets a bulk caller (the jobs list) supply tails it
        # fetched in one batched query instead of one store round-trip per job.
        hint = cancel_resume_hint(self)
        return {
            # Present only on a cancelled study job: whether a client should
            # offer Resume, and the sentence that says why or why not.
            **({"cancelResume": hint} if hint is not None else {}),
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "createdAt": self.created_at,
            "startedAt": self.started_at,
            "finishedAt": self.finished_at,
            "result": self.result,
            "error": self.error,
            "logTail": self.log_tail() if log_tail is None else log_tail,
            "requestedResources": self.requested_resources,
            "outputArtifacts": self.output_artifacts,
            "executor": self.executor,
            "executorJobID": self.executor_job_id,
            "cancellationRequested": self.cancelled,
            "capabilitySnapshot": self.capability_snapshot,
        }


def _retain_partial_evidence(job, exc: BaseException) -> None:
    """Mark and package whatever a failed in-process job produced.

    The bundle executor does this for BUNDLED work; this is the same
    contract for jobs that run tasks in-process — which is how the direct
    ``/api/experiment/{name}/{verb}`` route executes, and how a paired
    server runs everything the app asks of it.

    Folds the bundle into ``job.result`` with ``partialEvidence: True``,
    because that is exactly what the Mac's retrieval affordance keys on: a
    failed job with a packaged bundle becomes a "Retrieve partial data"
    row instead of a dead end.

    Best-effort throughout. A job that produced no run directory records
    nothing (honest — there is nothing to retrieve), and a packaging
    failure is recorded without displacing the real error, which the
    researcher actually needs to see.
    """
    try:
        from ..experiment import bundles, run_status
        # A DELEGATED failure carries the worker's own pointer. The run
        # directory was created in the WORKER's process, so this controller
        # can neither observe nor package it — but the bundle already sits
        # on the shared workspace, so relaying the pointer is all the app
        # needs to retrieve it.
        from .gpu_session import worker_partial_evidence
        delegated = worker_partial_evidence(exc)
        if delegated:
            result = job.result if isinstance(job.result, dict) else {}
            result["evidenceBundle"] = {
                "bundlePath": delegated.get("bundlePath"),
                "bundleSha256": delegated.get("bundleSha256"),
                "evidenceComplete": False,
            }
            result["partialEvidence"] = True
            result["runDirectory"] = delegated.get("runDirectory")
            result["experiment"] = delegated.get("experiment")
            result["verb"] = delegated.get("verb")
            result["partialRunID"] = delegated.get("partialRunID")
            job.result = result
            job.log(
                "partial evidence packaged by the GPU session worker at "
                f"{delegated.get('partialRunID')} — on the shared workspace, "
                "retrievable from the app")
            return
        directory = run_status.partial_run_directory(exc)
        if not directory:
            return
        verb = str(job.kind or "").split(":")[-1] or "job"
        # Derived from the DIRECTORY, not from the job's verb: those differ
        # whenever the failing stage is not the job's own kind (a pipeline
        # job's `run` stage), and the hand-rolled trim then kept the stage
        # in the name.
        name = bundles.experiment_name_of_run_directory(directory, verb)
        try:
            bundles._mark_partial_run(directory, verb=verb, name=name, exc=exc)
        except Exception:  # noqa: BLE001 - a marker must not mask the error
            pass
        meta = bundles.package_evidence(
            directory,
            failure={"error": f"{type(exc).__name__}: {exc}",
                     "errorType": type(exc).__name__,
                     "verb": verb, "jobID": job.id,
                     "traceback": traceback.format_exc()})
        result = job.result if isinstance(job.result, dict) else {}
        result["evidenceBundle"] = meta
        result["partialEvidence"] = True
        result["runDirectory"] = directory
        # Enough for a client to offer a targeted RETRY without parsing a
        # run id: which experiment, which verb, and which partial to resume.
        result["experiment"] = name
        result["verb"] = verb
        result["partialRunID"] = os.path.basename(directory.rstrip(os.sep))
        job.result = result
        job.log(
            f"partial evidence packaged from {os.path.basename(directory)} "
            "— retrievable from the app as a failure record")
    except Exception as pack_exc:  # noqa: BLE001
        try:
            job.log(f"partial-evidence packaging failed: "
                    f"{type(pack_exc).__name__}: {pack_exc}")
        except Exception:  # noqa: BLE001
            pass


class JobManager:
    def __init__(self, store: DurableJobStore | None = None, capability_provider=None,
                 *, sweep_orphans: bool = True, slurm_executor=None,
                 reconcile_pipelines: bool = False):
        self.store = store or DurableJobStore()
        self._jobs: dict[str, Job] = self.store.load_all()
        self._lock = threading.Lock()
        self._capability_provider = capability_provider
        self._slurm_executor = slurm_executor
        self._monitor_stop = threading.Event()
        # --- monitor liveness (open-issues §2) -------------------------------
        # The shard merge has exactly ONE driver: `_reconcile_shard_parents`,
        # reached from `poll_slurm`, reached from the monitor thread. There is
        # no separate boot-time merge — "a fresh boot merges in seconds" is the
        # SAME code on a new thread in a new process. So a merge that never
        # happens means the monitor thread stopped ticking, and nothing here
        # used to notice: the loop swallowed every exception with a bare
        # `pass`, and every scheduler call underneath it was an unbounded
        # `subprocess.run` that a wedged sacct/squeue could block forever.
        # These three fields make the tick OBSERVABLE and the watchdog below
        # makes a stall recoverable without a daemon cycle.
        self._monitor_started_at: float | None = None
        self._monitor_last_tick: float | None = None
        self._monitor_ticks = 0
        self._monitor_stalls = 0
        self._monitor_last_error: str | None = None
        #: Serialises the shard-merge pass so the watchdog (and the reconcile
        #: endpoint) can never run it alongside the monitor thread.
        self._merge_lock = threading.Lock()
        #: Terminal sharded parents whose merged run has been checked for its
        #: completion marker in THIS process (``_repair_half_merged_parents``):
        #: a parent is examined once, not stat'ed every 15 s tick for ever.
        self._merge_verified: set[str] = set()
        #: Target roots whose stale merge-staging residue has been swept in
        #: this process (``_sweep_merge_staging_once``).
        self._staging_swept: set[str] = set()
        #: Jobs whose unwritten archive has been tried in THIS process
        #: (``_retry_unwritten_evidence``): a controller that starts tries
        #: each once at once, and after that waits for the time on record.
        self._evidence_tried: set[str] = set()
        # Per-job auto-resubmit note dedup (in-memory only): a deferred or
        # refused resubmit is logged loudly ONCE per distinct situation, not
        # once per 15 s reconcile tick — a 4 h maintenance window must not
        # write a thousand identical log lines. Restarts may re-log once.
        self._resubmit_notes: dict[str, tuple[str, str]] = {}
        # --- held parts of split runs (issue #12) ----------------------------
        #: Serialises every hand-off of a held part to the scheduler with
        #: every cancel of one, so a cancel can never land between sbatch
        #: accepting a part and its record saying so. Re-entrant: failing a
        #: fan-out from inside the held pass cancels its other held parts.
        self._held_lock = threading.RLock()
        #: When the held pass may next ask the scheduler, after it last said
        #: "not now". In-memory on purpose: a fresh controller asks at once.
        self._held_retry_after = 0.0
        #: Per-run pause, for a "not now" that is one run's own (its
        #: walltime meets a maintenance window): that run waits, and the
        #: runs behind it are still asked about.
        self._held_deferred_until: dict[str, float] = {}
        #: Per-part note dedup, as ``_resubmit_notes``: a part that waits for
        #: days logs each distinct situation once, not once a minute.
        self._held_notes: dict[str, tuple[str, str]] = {}
        #: Per-run note dedup for a continuation whose submission is not yet
        #: confirmed (``_resume_continuation_attempt``): said once, not once
        #: a pass.
        self._continuation_notes: dict[str, tuple[str, str]] = {}
        self._evidence_check_failures: dict[int, int] = {}
        self._records_in_doubt_asked = False
        #: The files a merge completion held byte for byte in a directory
        #: an earlier controller wrote, until the parts' word is recorded.
        self._parts_proved: dict[str, set] = {}
        # This manager's identity on durable resubmission claims (finding 1):
        # distinguishes claims across restarts/processes so a claim is only
        # ever released by the actor that took it.
        self._claimant = uuid.uuid4().hex[:8]
        # --- auto-resubmit provenance (live controller incident, 2026-09-13) --
        # A controller that had just started auto-resubmitted a seven-week-old
        # checkpointed record it merely ADOPTED from the store, after an
        # unrelated fold resurrected its "checkpointed" status over the
        # scheduler's own "cancelled". The automatic path now fires only for
        # checkpoints THIS instance witnessed: ``_checkpoint_witnessed`` maps a
        # job id to the epoch second this instance saw the record become
        # checkpointed (a poll transition, a fold, or its own creation of a
        # checkpointed record). Adopted checkpointed records are surfaced for
        # a manual Resume instead. In-memory on purpose — the point is what
        # THIS process saw.
        self._instance_started_at = time.time()
        self._checkpoint_witnessed: dict[str, float] = {}
        # Child-record folds are idempotent by content: ``reconcile`` skips a
        # record file whose bytes it already folded in this process (digest
        # by path), so an unrelated job's terminal transition can no longer
        # re-fold a months-old sibling record in the same directory — and a
        # fold no longer re-appends the child's log lines every time.
        self._folded_record_digests: dict[str, str] = {}
        if sweep_orphans:
            self._sweep_orphans()
        if reconcile_pipelines:
            # Opt-in (the daemon's ServiceState passes True): a scan of the
            # ambient runs root would surprise bare test constructions. A
            # failing scan must never take the daemon down with it.
            try:
                self._reconcile_orphaned_pipelines()
            except Exception as exc:  # noqa: BLE001
                print("[jobs] startup pipeline reconcile failed: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr)

    def _slurm(self):
        if self._slurm_executor is None:
            from .executors import SlurmExecutor
            self._slurm_executor = SlurmExecutor()
        return self._slurm_executor

    def _sweep_orphans(self, *, recovery: tuple[str, str, str] | None = None) -> int:
        """Recover work whose recorded controller process demonstrably exited.

        Constructing another manager is not evidence of a crash. Unknown or
        live ownership is left intact, including legacy and foreign-host jobs.
        Scheduler-owned jobs remain the poller's responsibility.
        """
        swept = 0
        unknown = 0
        allocation_states: dict = {}  # One accounting query per allocation in this pass.
        for candidate in list(self._jobs.values()):
            if recovery is not None and candidate.id != recovery[0]:
                continue
            local = candidate.executor == "local" and candidate.status in {
                "running", "pending", "cancelling"}
            fanout = (candidate.executor == "slurm" and candidate.status == "pending"
                      and candidate.requested_resources.get("parallelJobs"))
            if not (local or fanout):
                continue
            job = self.store.claim_orphan(
                candidate.id, review_token=recovery[1] if recovery else None,
                reason=recovery[2] if recovery else "", allocation_states=allocation_states)
            if job is None:
                if recovery is None and self.store.recovery_report(candidate.id, allocation_states=allocation_states)["ownerState"] == "unknown":
                    unknown += 1
                continue
            self._jobs[job.id] = job
            # A sharded parent still "pending" was orphaned mid fan-out (the
            # submit loop creates the parent first, attaches shards as they
            # submit, and flips the status itself — finding 3): the loop's
            # thread is gone, so the fan-out will never complete. Honest
            # terminal failure — and the already-submitted shards are
            # actively CANCELLED here (fan-out cleanup honesty, 2026-07-23),
            # with per-shard outcomes recorded; any shard whose cancel did
            # not go through is stamped ``cleanupIncomplete`` so the
            # reconciler keeps retrying until the scheduler confirms.
            if (job.executor == "slurm" and job.status == "pending"
                    and (job.requested_resources or {}).get("parallelJobs")):
                attached = [str(c) for c in
                            (job.requested_resources or {}).get("shardChildren")
                            or []]
                job.status = "failed"
                job.error = (
                    "sharded submission orphaned by server restart mid "
                    "fan-out — "
                    + (self.cancel_shards_honestly(job, attached)
                       if attached else
                       "no shard had been submitted; submit the study again"))
                job.finished_at = time.time()
                job.log(job.error)
                self.store.update(job)
                swept += 1
                continue
            if job.executor != "local" or job.status not in {"running", "pending",
                                                             "cancelling"}:
                continue
            if job.status == "cancelling":
                # The worker died before acknowledging, but the work IS
                # stopped (the thread is gone) and a cancel was requested —
                # "cancelled" is the honest terminal state.
                job.status = "cancelled"
                job.log("marked cancelled: cancel was pending when the server restarted")
            else:
                job.status = "failed"
                job.error = "orphaned by server restart"
                job.log("marked failed: worker thread lost on server restart")
            job.finished_at = time.time()
            self.store.update(job)
            swept += 1
        if unknown:
            sys.stderr.write(f"jobRecoveryRequired: {unknown} nonterminal job(s) have unknown controller "
                             "ownership; left unchanged. Use jobs list, then jobs recovery <job-id> "
                             "to review the owner and repair instructions.\n")
        return swept

    def recover_orphan(self, job_id: str, review_token: str, reason: str) -> bool:
        """Explicit recovery shares startup finalization and honest shard cleanup."""
        return self._sweep_orphans(recovery=(job_id, review_token, reason)) == 1

    def _live_pipeline_directories(self) -> set[str]:
        """Realpaths of every pipeline/run directory a NON-terminal job is
        following — job results (``pipelineDirectory``/``runDirectory``) plus
        every resume pointer in a live job's records directory. Biased WIDE
        on purpose: an extra path here only makes the orphan scan skip a
        ledger, never park a live one."""
        from ..experiment import resume as resume_mod
        live: set[str] = set()
        for job in list(self._jobs.values()):
            if job.status in TERMINAL:
                continue
            result = job.result if isinstance(job.result, dict) else {}
            for key in ("pipelineDirectory", "runDirectory",
                        "mergedRunDirectory"):
                value = result.get(key)
                if isinstance(value, str) and value:
                    live.add(os.path.realpath(value))
            resources = job.requested_resources or {}
            requested_pipeline = resources.get("pipelineDirectory")
            if isinstance(requested_pipeline, str) and requested_pipeline:
                live.add(os.path.realpath(requested_pipeline))
            records_dir = resources.get("recordsDirectory")
            if isinstance(records_dir, str) and os.path.isdir(records_dir):
                for entry in os.listdir(records_dir):
                    if not entry.endswith(resume_mod.POINTER_SUFFIX):
                        continue
                    pointer = resume_mod.read_pointer(
                        os.path.join(records_dir, entry))
                    pointed = (pointer or {}).get("runDirectory")
                    if isinstance(pointed, str) and pointed:
                        live.add(os.path.realpath(pointed))
        return live

    def _reconcile_orphaned_pipelines(self) -> int:
        """Startup pass (2026-08-06 replication-run incident): find
        pipeline ledgers with completed stages, a null disposition, and no
        live job following them, then RESUME each in-process when its
        remainder needs no model load, else stamp it ``parked`` with a
        reason the app can show. Never leaves a ledger silently orphaned —
        the failure mode where a controller restart made finished cluster
        results invisible in every UI."""
        from ..experiment import paths, pipeline_reconcile
        orphans = pipeline_reconcile.scan(
            paths.runs_directory(None), self._live_pipeline_directories())
        for orphan in orphans:
            if not orphan.resumable_schema:
                parked = pipeline_reconcile.park(
                    orphan.run_directory,
                    reason=(f"ledger schema {orphan.schema!r} predates the "
                            "resume contract — not resumable; import the "
                            "completed stage runs (evidence bundle) and "
                            "start a fresh pipeline for the rest"))
                print(f"[jobs] parked orphaned pipeline "
                      f"{os.path.basename(orphan.run_directory)} "
                      f"(schema {orphan.schema!r})"
                      if parked is not None else
                      f"[jobs] orphaned pipeline "
                      f"{os.path.basename(orphan.run_directory)} has an "
                      "unreadable ledger — could not park it",
                      file=sys.stderr)
                continue
            self._dispatch_orphaned_pipeline(orphan)
        return len(orphans)

    def _dispatch_orphaned_pipeline(self, orphan) -> Job:
        """One orphan → one durable job (visible in the app's job list, with
        logs): resume the remainder in-process when it needs no model and no
        judge fan-out, else park with the reason. A refused resume (e.g.
        genuine manifest drift) parks too — the refusal string IS the
        parked reason, so the outcome is loud either way. So does a resume
        that COMPLETED but could not package its evidence: reaching the
        researcher is the invariant, and a plain success with no bundle is
        the original incident wearing a green checkmark.

        Every one of those parks returns ``{"parked": True, …}``, which the
        generic runner stamps as the terminal ``parked`` STATUS — not
        ``succeeded`` (2026-08-06 review round 2). The job row and the
        ledger then say the same thing, and neither says "done"."""
        name = orphan.experiment
        pipeline_dir = orphan.run_directory
        remaining = list(orphan.remaining)

        def work(job: Job) -> dict:
            from ..experiment import pipeline_reconcile, pipeline_policy, judge_dispatch
            from ..experiment import tasks as tasks_mod
            from ..experiment.manifest import Manifest

            def _park(reason: str, **extra) -> dict:
                parked = pipeline_reconcile.park(pipeline_dir, reason=reason)
                job.log(f"parked orphaned pipeline "
                        f"{os.path.basename(pipeline_dir)}: {reason}"
                        if parked is not None else
                        f"could not stamp parked on {pipeline_dir} — "
                        f"ledger unreadable; reason was: {reason}")
                return {"parked": True, "reason": reason,
                        "pipelineDirectory": pipeline_dir,
                        "experiment": name, "verb": "pipeline", **extra}

            job.log(f"orphaned pipeline {os.path.basename(pipeline_dir)} "
                    f"(experiment '{name}'): completed stage(s) with no "
                    "live job — reconciling")
            try:
                manifest = Manifest.load(name)
            except Exception as exc:  # noqa: BLE001
                return _park("experiment manifest could not be loaded "
                             f"({type(exc).__name__}: {exc}) — the workspace "
                             "moved or the study was deleted; import the "
                             "completed stage runs if they are still needed")
            try:
                needs_model = pipeline_policy.pipeline_needs_model(
                    remaining, manifest)
                evaluate_fresh = (
                    "evaluate" in remaining
                    and orphan.stage_status.get("evaluate")
                    != "awaitingJudgment")
                needs_fanout = bool(
                    evaluate_fresh
                    and judge_dispatch.evaluate_fanout_judge_models(manifest))
            except Exception as exc:  # noqa: BLE001
                return _park("could not classify the remaining stages "
                             f"({type(exc).__name__}: {exc})")
            if needs_model or needs_fanout:
                return _park(
                    "remaining stage(s) " + ", ".join(remaining)
                    + (" need the study model"
                       if needs_model else
                       " need the judge fan-out (worker jobs)")
                    + " — resubmit the pipeline to continue, or import the "
                    "completed stage runs (evidence bundle)")
            try:
                out = tasks_mod.pipeline(
                    name, pipeline_run_directory=pipeline_dir,
                    should_cancel=lambda: job.cancelled, log=job.log)
            except Exception as exc:  # noqa: BLE001
                return _park(f"in-process resume refused: {exc}")
            job.log(f"orphaned pipeline resumed to completion → {out}")
            result = {"runDirectory": out, "experiment": name,
                      "verb": "pipeline"}
            # Package evidence like the bundle-execute path would have —
            # the whole point of the reconcile is that the finished chain's
            # results REACH the researcher.
            #
            # Packaging is a SUCCESS INVARIANT, not a nice-to-have (2026-08-06
            # review, P1): a healed ledger whose evidence never travels is
            # exactly the 2026-08-06 replication-run failure this feature
            # exists to close — completed cluster evidence sitting on the
            # server, unreachable from the Mac, with a job reporting plain
            # success.
            # A packaging failure therefore PARKS the chain, with the run
            # directory and the recovery action in the reason: the app's
            # awaiting-import surface reads `parked.reason` off the ledger and
            # offers the one-click import that packages on demand. The result
            # is additionally stamped ``evidenceMissing`` so the job row says
            # the same thing the ledger does.
            try:
                from ..experiment import evidence_readiness
                # By the one decision every path takes (`_settle_place`):
                # an archive that is there and holds the chain is taken,
                # none is written over, and what it holds goes on record
                # as what the run's evidence is held to. (Until 2026-12-19
                # this path published and named an archive of its own
                # accord, with no account kept; an independent review.)
                settled: dict = dict(result)
                self._settle_place(job, settled, out, must_hold=[],
                                   first_word=True)
                said = settled.get(evidence_readiness.KEY)
                if not evidence_readiness.is_ready(said):
                    raise RuntimeError(str((said or {}).get("reason")
                                           or "no archive was published"))
                result = settled
                job.log("evidence bundle packaged → "
                        f"{result['evidenceBundle'].get('bundlePath')}")
            except Exception as pack_exc:  # noqa: BLE001
                return _park(
                    "the chain finished but its evidence could not be "
                    f"packaged ({type(pack_exc).__name__}: {pack_exc}) — the "
                    f"completed stage runs are on this server under {out}; "
                    "use Import evidence to package and bring them home, or "
                    "package by hand with POST /api/bundles/evidence",
                    evidenceMissing=True,
                    runDirectory=out,
                    evidencePackagingError=f"{type(pack_exc).__name__}: "
                                           f"{pack_exc}")
            return result

        return self.submit(
            "pipeline-orphan-reconcile", work,
            requested_resources={"pipelineDirectory": pipeline_dir,
                                 "experiment": name,
                                 "remainingStages": remaining})

    def submit(self, kind: str, fn: Callable[[Job], dict | None], *,
               requested_resources: dict | None = None,
               executor: str = "local") -> Job:
        snapshot = (
            self._capability_provider()
            if self._capability_provider is not None
            else capability_snapshot()
        )
        job = Job(
            id=uuid.uuid4().hex[:12],
            kind=kind,
            requested_resources=requested_resources or {},
            executor=executor,
            capability_snapshot=snapshot,
            _store=self.store,
        )
        # Shared workspace-root hold across REGISTRATION only (workspace_lock):
        # a job that exists is a job POST /api/workspace/switch must see and
        # refuse over. Outside it, the worker below resolves paths on its own
        # thread — by then the switch has already been refused.
        with _submitting_workspace(), self._lock:
            self._jobs[job.id] = job
            self.store.insert(job)

        def runner():
            if job.cancelled:
                # Cancelled before the worker picked it up: the work never
                # ran, so cancel()'s immediate terminal stamp was honest.
                job.status = "cancelled"
                job.finished_at = job.finished_at or time.time()
                job.log("cancelled before start — work never ran")
                self.store.update(job)
                return
            job.status = "running"
            job.started_at = time.time()
            self.store.update(job)
            # Any run directory stamped by this in-process worker carries the
            # job id (Slurm children get theirs from SLURM_JOB_ID instead).
            from ..experiment.run_config import current_job_id
            from ..experiment.run_status import current_run_directory
            token = current_job_id.set(job.id)
            # Scoped per job, like the job id: a worker thread is reused
            # across jobs in some paths, and inheriting a previous job's
            # run directory would package the wrong run on failure.
            run_dir_token = current_run_directory.set(None)
            try:
                result = fn(job)
                if job.cancelled:
                    # The one place a live worker's cancel becomes terminal:
                    # the work has actually returned, so "cancelled" is true.
                    # The RESULT is retained (review 2026-08-03 round 3, P1:
                    # dropping it orphaned cancel-parked sweep directories
                    # from the app — resumable on disk, invisible in the
                    # UI), and a run directory that parked with resume state
                    # stamps the resumable variant so the Resume affordance
                    # can find it. Auto-resubmit never touches this status —
                    # the user asked the run to stop; resuming is a
                    # deliberate act.
                    job.result = (result if isinstance(result, dict)
                                  else {"value": result})
                    parked = _resumable_directory_in(job.result)
                    if parked is not None:
                        job.finished_at = time.time()
                        job.status = "cancelledResumable"
                        job.log("cancellation observed — the run parked "
                                f"resumably at {parked}; Resume continues it")
                    else:
                        job.finished_at = time.time()
                        job.status = "cancelled"
                        job.log("cancellation observed")
                else:
                    job.result = result if isinstance(result, dict) else {"value": result}
                    # A worker that PARKED returned normally, but it did not
                    # finish the work — it stopped with durable state and a
                    # recovery action. Stamping that "succeeded" is how a
                    # chain needing a human came to render green in every
                    # client (2026-08-06 review round 2, P1).
                    if is_parked_result(job.result):
                        job.finished_at = time.time()
                        job.status = "parked"
                        job.log("parked — terminal, but NOT a completion: "
                                + str(job.result.get("reason")
                                      or "no reason recorded"))
                    else:
                        job.finished_at = time.time()
                        job.status = "succeeded"
                    if isinstance(job.result, dict):
                        artifacts = job.result.get("outputArtifacts")
                        if isinstance(artifacts, list):
                            job.output_artifacts = artifacts
            except Exception as exc:  # noqa: BLE001 - surfaced to the job
                if job.cancelled:
                    # Work aborted by (or during) a cancel: the user asked for
                    # this stop — report it as the cancel it is, keeping the
                    # abort reason on record instead of masquerading as a bug.
                    job.finished_at = time.time()
                    job.status = "cancelled"
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.log(f"cancellation observed (work stopped: {job.error})")
                else:
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.log(f"ERROR: {job.error}")
                    # Retention for DIRECT jobs (external review
                    # 2026-07-24, finding 2). `execute_run_bundle` already
                    # packages failed BUNDLED work, but the direct
                    # /api/experiment/{name}/{verb} route runs tasks
                    # inline right here — so a failed server-resident
                    # evaluate/sweep/run recorded the error and stranded
                    # its output. Centralised in the durable-job layer, so
                    # every job kind is covered rather than one route.
                    #
                    # Runs BEFORE the terminal status flip: "failed" is the
                    # signal clients poll for, so the result must already be
                    # final when it appears — packaging after it left a
                    # window where a fast poller read the job without its
                    # partialEvidence stamp (visible whenever the handler's
                    # imports were cold).
                    _retain_partial_evidence(job, exc)
                    job.finished_at = time.time()
                    job.status = "failed"
            finally:
                current_job_id.reset(token)
                current_run_directory.reset(run_dir_token)
                # Every terminal flip above stamps finished_at FIRST; this is
                # the fallback for a path that did not reach one.
                job.finished_at = job.finished_at or time.time()
                self.store.update(job)

        threading.Thread(target=runner, name=f"job-{job.id}", daemon=True).start()
        return job

    def record_external(self, kind: str, *, status: str, executor: str,
                        executor_job_id: str | None = None,
                        requested_resources: dict | None = None,
                        result: dict | None = None,
                        log: str | None = None,
                        job_id: str | None = None) -> Job:
        snapshot = (
            self._capability_provider()
            if self._capability_provider is not None
            else capability_snapshot()
        )
        now = time.time()
        job = Job(
            id=job_id or uuid.uuid4().hex[:12],
            kind=kind,
            status=status,
            created_at=now,
            # A job handed to the scheduler has not started: it may wait in
            # the queue for an hour. Its start is the scheduler's own, stamped
            # when the controller first sees it running (``poll_slurm``,
            # issue #7); the submission time is ``created_at``.
            started_at=(now if status == "running"
                        or (status == "submitted" and executor != "slurm")
                        else None),
            # A job recorded terminal-at-birth (e.g. "prepared" dry runs) is
            # already finished; stamping finished_at keeps clients that key on
            # it (fallback polls, snapshots) from treating it as in-flight.
            finished_at=(now if status in TERMINAL else None),
            result=result,
            requested_resources=requested_resources or {},
            executor=executor,
            executor_job_id=executor_job_id,
            capability_snapshot=snapshot,
            _store=self.store,
        )
        # Same registration barrier as ``submit`` — an externally executed job
        # (sbatch) is just as much a claim on the current root.
        with _submitting_workspace(), self._lock:
            self._jobs[job.id] = job
            self.store.insert(job)
        if status == "checkpointed":
            # A record THIS instance created already checkpointed is its own
            # lineage — the auto-resubmit provenance guard treats it like a
            # checkpoint it witnessed.
            self._checkpoint_witnessed[job.id] = now
        if log:
            job.log(log)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def cancel(self, job_id: str) -> bool:
        """Cancel a job (and its auto-resubmit descendants). Returns whether
        the cancellation was ACHIEVED or honestly accepted — a cooperative
        local-flag cancel counts (the worker observes it), but a Slurm scancel
        that exited nonzero returns False: the allocation may still be running
        and the caller must not report success (live shakedown 2026-07-16 —
        an ok-on-found answer hid exactly that). False also when the job id is
        unknown; callers who need to distinguish check ``get()`` first."""
        job = self.get(job_id)
        if job is None:
            return False
        # Sharded parent: cancelling it must stop the WHOLE fleet — every
        # shard child (each with its own resubmit chain) plus any pipeline
        # continuation. The parent itself owns no scheduler allocation, so
        # its terminal stamp is honest exactly when every child cancel was.
        rr = job.requested_resources or {}
        shard_children = rr.get("shardChildren") or []
        if shard_children:
            targets = [str(cid) for cid in shard_children]
            if rr.get("continuationJob"):
                targets.append(str(rr["continuationJob"]))
            # Judge fan-out workers (2026-07-23) are siblings too: stopping
            # the fan-out must stop every judging allocation.
            for worker in (rr.get("judgeFanout") or {}).get("workers") or []:
                if isinstance(worker, dict) and worker.get("jobId"):
                    targets.append(str(worker["jobId"]))
            attempt = (job.result or {}).get("continuationAttempt")
            if (isinstance(attempt, dict) and not rr.get("continuationJob")
                    and job.status not in TERMINAL):
                # The pipeline's remaining stages may be in the scheduler
                # under a job this record does not link yet: "nothing is
                # running" cannot be said, and there is no id to stop. The
                # request is recorded, and the pass that settles the attempt
                # stops what it finds and submits nothing
                # (``_resume_continuation_attempt``).
                job._cancel.set()
                self.store.mark_cancel_requested(job.id)
                job.log("cancel requested while it is not yet known whether "
                        "the pipeline's remaining stages were submitted — "
                        "SteerLab asks the scheduler for that job first, "
                        "stops it if it is there, and submits nothing more; "
                        "the run is marked cancelled once that is settled")
                return False
            unsettled = self._judges_unsettled(job)
            if unsettled and job.status not in TERMINAL:
                # A judge worker may be in the scheduler under a job this
                # record does not name yet (external review 2026-12-18,
                # C1): there is no id to stop it by. The request is
                # recorded; the judges that are named are stopped now, and
                # the pass that settles the rest stops what it finds and
                # submits nothing (``_settle_judge_slots``).
                job._cancel.set()
                self.store.mark_cancel_requested(job.id)
                job.log("cancel requested while the judge worker(s) for "
                        + ", ".join(f"'{slot.get('model')}'"
                                    for slot in unsettled)
                        + " are not yet jobs this run names (still to be "
                        "handed to the scheduler, or handed over and not "
                        "yet known to have been taken) — SteerLab asks the "
                        "scheduler for each by name, stops what is there, "
                        "and submits nothing more; the run is marked "
                        "cancelled once that is settled")
                unconfirmed = []
                for cid in targets:
                    child = self.get(cid)
                    if (child is not None and self._chain_is_live(child)
                            and not self.cancel(cid)):
                        unconfirmed.append(cid)
                if unconfirmed:
                    job.result = {**(job.result or {}),
                                  "cleanupIncomplete": {
                                      "pendingCancel": unconfirmed}}
                self.store.update(job)
                return False
            if self._fanout_has_finished(job, targets):
                # Nothing is running: every shard has already succeeded and no
                # continuation or judge worker is in flight. What remains is
                # the merge — a deterministic fold of finished, immutable
                # evidence that the reconciler completes in seconds. Stamping
                # this parent "cancelled" would strand that evidence for ever
                # (a cancelled parent is terminal, so the reconciler never
                # merges it) while making a finished fan-out read as stopped;
                # a controller cycle between the stamp and the merge did
                # exactly that. So the cancel is accepted as the no-op it is,
                # and says so.
                if isinstance((job.result or {}).get("mergeHeld"), dict):
                    job.log("cancel requested, but every shard has already "
                            "succeeded and nothing is running — there is "
                            "nothing to stop; the merge is held for an "
                            "acceptance, and the shards are kept")
                    return True
                if (rr.get("shardMerge") or {}).get("verb") == "pipeline":
                    # A pipeline has more to submit: its remaining stages,
                    # or its judges. "Nothing to stop" is true and is not
                    # the whole answer: the cancel is kept, and whoever
                    # would submit next reads it and submits nothing
                    # (``_hand_over_continuation``, ``_follow_continuation``;
                    # external review 2026-12-18, R1). The merge of the
                    # finished parts is still completed.
                    job._cancel.set()
                    self.store.mark_cancel_requested(job.id)
                    job.log("cancel requested: every part has finished and "
                            "nothing is running, so there is nothing to "
                            "stop. The finished parts are merged and kept, "
                            "and the pipeline's remaining stages are not "
                            "submitted")
                    return True
                job.log("cancel requested, but every shard has already "
                        "succeeded and nothing is running — there is nothing "
                        "to stop; the reconciler completes the merge of the "
                        "finished shards (a fan-out that has finished cannot "
                        "be un-finished)")
                return True
            job._cancel.set()
            self.store.mark_cancel_requested(job.id)
            job.log("cancel requested for sharded parent — cancelling every "
                    "shard job")
            achieved = True
            unconfirmed: list[str] = []
            for cid in targets:
                child = self.get(cid)
                # Liveness is the CHAIN's, not the child record's: a shard
                # that was cancelled and then resumed by a person stays
                # cancelled while its continuation runs, and stopping the
                # fleet must stop that continuation too.
                if child is not None and self._chain_is_live(child):
                    one = self.cancel(cid)
                    achieved = one and achieved
                    if not one:
                        unconfirmed.append(cid)
            if achieved and job.status not in TERMINAL:
                job.status = "cancelled"
                job.finished_at = time.time()
            elif not achieved:
                # Uncertainty is STAMPED (finding 3, 2026-07-23): the
                # reconciler retries these cancellations every tick until
                # the scheduler confirms — the parent never quietly forgets
                # a possibly-still-billing shard.
                if unconfirmed:
                    job.result = {**(job.result or {}),
                                  "cleanupIncomplete": {
                                      "pendingCancel": unconfirmed}}
                job.log("shard cancel did not go through for "
                        f"{', '.join(unconfirmed) or 'one or more shards'} — "
                        "the parent stays non-terminal; the reconciler "
                        "retries until confirmed (or retry the cancel)")
            self.store.update(job)
            return achieved
        achieved = self._cancel_one(job)
        # Auto-resubmit chains (WS2): cancelling the ORIGINAL job must not
        # leave its resubmitted continuation running. Walk result.resubmittedAs
        # to the newest descendant and cancel every non-terminal link — each
        # gets the persisted cancel flag too, so none of them can ever be
        # auto-resubmitted after this. A cycle in corrupt data is bounded by
        # ``seen``. One failed scancel anywhere in the chain fails the verb:
        # "ok" must mean the WHOLE chain is stopped.
        seen = {job.id}
        current = job
        while True:
            next_id = (current.result or {}).get("resubmittedAs")
            if not next_id or next_id in seen:
                break
            child = self.get(str(next_id))
            if child is None:
                break
            seen.add(child.id)
            if child.status not in TERMINAL:
                child.log(f"cancelled with ancestor {job.id} (auto-resubmit chain)")
                achieved = self._cancel_one(child) and achieved
            current = child
        return achieved

    def cancel_answer(self, job_id: str) -> dict:
        """What an ACCEPTED cancel tells the person who asked: that the
        responses already completed are kept, and whether (and how) the run
        can be resumed. Read from the record after the cancel; the sentence
        is plain and names no client, so each client adds its own "how"."""
        answer: dict = {"ok": True}
        job = self.get(job_id)
        hint = cancel_resume_hint(job) if job is not None else None
        if hint is None:
            return answer
        answer["cancelResume"] = hint
        if hint.get("offered"):
            answer["message"] = (
                "Cancel requested. Responses this run has already completed "
                "are kept. Once the scheduler confirms the job has stopped, "
                f"you can resume job {job_id} and it continues from there; "
                "nothing resumes it automatically.")
        elif job is not None and job.status == "cancelling":
            answer["message"] = (
                "Cancel requested. The run is stopping; responses it has "
                "already completed are kept. If it can be continued, its "
                "status will read cancelled (resumable) and Resume continues "
                "it.")
        else:
            answer["message"] = "Cancel requested. " + str(
                hint.get("explanation") or "")
        return answer

    def cancel_waiting(self, job_id: str) -> dict | None:
        """The answer for a cancel that is on record and cannot be carried
        out yet, or None when that is not the job's state.

        A split run whose remaining pipeline stages are on their way to the
        scheduler has no scheduler job that could be stopped, and may be
        about to have one (``continuationAttempt``). The cancel is carried
        out by the pass that learns what the scheduler did
        (``_resume_continuation_attempt``, ``_hand_over_continuation``):
        until then the honest answer is neither "cancelled" nor "the stop
        failed". It names the run and where to look, and no scheduler job:
        none is known (external review 2026-12-18, R1)."""
        job = self.get(job_id)
        if job is None or job.status in TERMINAL or not self._cancel_asked(job):
            return None
        rr = job.requested_resources or {}
        attempt = (job.result or {}).get("continuationAttempt")
        unsettled = (self._judges_unsettled(job) if rr.get("shardChildren")
                     else [])
        if unsettled:
            return {
                "ok": True, "pending": True, "jobId": job.id,
                "message": (
                    f"Cancel recorded for run {job.id}; it is waiting. The "
                    "run's judge workers were being handed to the "
                    "scheduler, and the one(s) for "
                    + ", ".join(f"'{slot.get('model')}'" for slot in unsettled)
                    + " are not yet jobs this run names (still to be handed "
                    "over, or not yet known to have been taken), so there "
                    "is no scheduler job to stop for them yet. "
                    "SteerLab asks the scheduler for each by name, stops it "
                    "if it is there, stops the judge workers it knows, and "
                    "submits nothing more. Check the run's status "
                    f"(GET /api/jobs/{job.id}) until it reads cancelled; "
                    "the run's log says what was found.")}
        if not (rr.get("shardChildren") and isinstance(attempt, dict)
                and not rr.get("continuationJob")):
            return None
        return {
            "ok": True, "pending": True, "jobId": job.id,
            "message": (
                f"Cancel recorded for run {job.id}; it is waiting. The "
                "run's remaining pipeline stages were being handed to the "
                "scheduler, and it is not yet known whether the scheduler "
                "took them, so there is no scheduler job to stop yet. "
                "SteerLab asks the scheduler for that job, stops it if it "
                "is there, and submits nothing more. Check the run's status "
                f"(GET /api/jobs/{job.id}) until it reads cancelled; the "
                "run's log says what was found.")}

    def cancel_unconfirmed(self, job_id: str) -> str:
        """The sentence for a cancel whose stop the scheduler did not
        confirm, naming the scheduler job(s) to chase. A job with its own
        allocation names that one. A split run holds none: it names the
        parts and continuations whose stop is outstanding
        (``cleanupIncomplete``), and never an id it does not have."""
        job = self.get(job_id)
        own = job.executor_job_id if job is not None else None
        if own:
            return (f"scancel {own} did not confirm — the Slurm allocation "
                    f"may still be running; retry the cancel, or run "
                    f"`scancel {own}` on the cluster and check "
                    f"`sacct -j {own}`")
        outstanding: list[tuple[str, str]] = []
        pending = (((job.result or {}).get("cleanupIncomplete") or {})
                   .get("pendingCancel") if job is not None else None)
        for cid in [str(c) for c in pending or []]:
            seen: set[str] = set()
            current = self.get(cid)
            while current is not None and current.id not in seen:
                seen.add(current.id)
                if (current.status not in TERMINAL
                        and current.executor_job_id):
                    outstanding.append((current.id,
                                        str(current.executor_job_id)))
                following = (current.result or {}).get("resubmittedAs")
                current = self.get(str(following)) if following else None
        if not outstanding:
            return (f"the cancel of run {job_id} is not confirmed, and "
                    "SteerLab has no scheduler job id to name for it. Check "
                    f"the run's status (GET /api/jobs/{job_id}) and its "
                    "log, then retry the cancel")
        named = ", ".join(f"{cid} (Slurm {slurm_id})"
                          for cid, slurm_id in outstanding)
        ids = ",".join(slurm_id for _, slurm_id in outstanding)
        return (f"the cancel of run {job_id} is not confirmed: scancel did "
                f"not confirm for its job(s) {named} — those Slurm "
                "allocations may still be running. SteerLab keeps asking "
                "until the scheduler confirms; retry the cancel, or run "
                f"`scancel {ids}` on the cluster and check `sacct -j {ids}`")

    def _cancel_asked(self, job: Job) -> bool:
        """Whether a cancel is on record for ``job`` NOW: the store is read,
        not only this controller's memory of it, and what the store says is
        kept. Read again after every exchange with the scheduler that a
        submission depends on: a cancel can arrive while the scheduler is
        answering (external review 2026-12-18, R1)."""
        if job.cancelled:
            return True
        try:
            asked = self.store.cancel_requested(job.id)
        except Exception:  # noqa: BLE001 - memory is then all there is
            return False
        if asked:
            job._cancel.set()
        return asked

    def _cancel_one(self, job: Job) -> bool:
        if self.is_held(job):
            # A part SteerLab holds for the cluster's job limit (issue #12)
            # has no scheduler job to stop: it is withdrawn, so it is never
            # submitted. Under the held lock, a part the held pass is handing
            # to the scheduler right now is cancelled after it lands, through
            # the scheduler, by the ordinary path below.
            with self._held_lock:
                if self.is_held(job):
                    return self._withdraw_held_part(
                        job, "a cancel was requested")
        job._cancel.set()
        self.store.mark_cancel_requested(job.id)
        job.log("cancel requested")
        achieved = True
        # Scheduler-owned work must be cancelled through the scheduler; setting a
        # cooperative flag alone would leave the Slurm allocation running.
        if job.executor == "slurm" and job.executor_job_id and job.status not in TERMINAL:
            try:
                ok = self._slurm().cancel(job.executor_job_id)
            except Exception as exc:  # noqa: BLE001 - report, don't crash the API
                job.log(f"scancel failed: {exc}")
                ok = False
            if ok:
                job.log(f"scancel {job.executor_job_id}")
                # scancel kills the allocation itself, so terminal is honest here.
                job.status = "cancelled"
                job.finished_at = time.time()
                if (cancel_resume_hint(job) or {}).get("offered"):
                    job.log("responses this run has already completed are "
                            "kept; once the scheduler confirms the job has "
                            "stopped, a person can resume it and it "
                            "continues from there (nothing resumes it "
                            "automatically)")
            else:
                # A nonzero scancel is NOT a cancellation: the allocation may
                # still be running/queued (live shakedown 2026-07-16 — a stop
                # that stamps terminal here hides a billed orphan). Status
                # stays non-terminal so the reconciler keeps following the
                # job and the caller can retry or scancel by hand.
                job.log(f"scancel {job.executor_job_id} exited nonzero — the "
                        "allocation may still be running; retry the cancel or "
                        f"run `scancel {job.executor_job_id}` on the cluster")
                achieved = False
        elif job.status == "pending":
            # The worker never started this job; the runner's started-check
            # guarantees the work will not run, so terminal is honest.
            job.status = "cancelled"
            job.finished_at = time.time()
        elif job.status == "running":
            # Honest lifecycle: the worker thread is still executing and only
            # polls the flag cooperatively. Non-terminal "cancelling" keeps
            # SSE streams open and the UI truthful until the worker actually
            # exits and its runner stamps the terminal "cancelled". This IS
            # an accepted cancel: the flag is persisted and the worker will
            # observe it — unlike a refused scancel, nothing was lost.
            job.status = "cancelling"
        self.store.update(job)
        return achieved

    def poll_slurm(self) -> int:
        """Reconcile non-terminal Slurm jobs against the scheduler. Updates each
        job's status from ``sacct``/``squeue`` and, on reaching a terminal state,
        folds any child JSON records (the run directory + artifacts) into the
        store. Checkpointed jobs (whether observed via the sacct exit-code
        mapping or via a folded child record stamped "checkpointed") then pass
        through the auto-resubmit gate every tick — that is what lets a resubmit
        deferred by a maintenance window fire on a later tick, and what repairs
        a missing resubmittedAs stamp after a crash/restart. Returns the number
        of jobs whose status changed or that were resubmitted/repaired.

        Quiescence (live controller incident, 2026-09-13): when a child-record
        fold restores ``checkpointed`` over a terminal scheduler state, the
        scheduler keeps answering that same state every tick. The observed
        scheduler state is stamped on the record (``result.lastSchedulerState``,
        preserved across folds) and the transition is handled ONCE — a later
        tick that sees the same state again writes nothing."""
        changed = 0
        pending = [j for j in self.list()
                   if j.executor == "slurm" and j.executor_job_id and j.status not in TERMINAL]
        for job in pending:
            try:
                observation = self._observe_scheduler(job.executor_job_id)
            except Exception:  # noqa: BLE001 - a flaky sacct must not kill the loop
                continue
            state = observation.get("state")
            status_before = job.status
            already_seen = ((job.result or {}).get("lastSchedulerState") or {})
            # The real start (issue #7): the scheduler's own record of when
            # the job began running. Before, ``startedAt`` was the submission
            # time, and a job that waited 65 minutes in the queue read as
            # running all along.
            scheduler_start = self._scheduler_start_to_stamp(job, observation)
            start_stamped = scheduler_start is not None
            if start_stamped:
                job.started_at = scheduler_start
            if (state is not None and state != job.status
                    and job.status == "checkpointed"
                    and already_seen.get("state") == state):
                # Handled on an earlier tick: the fold restored "checkpointed"
                # over this very scheduler state. Re-logging it every ~15 s
                # was the thrash; the record stays as it is.
                pass
            elif state is not None and state != job.status:
                job.status = state
                job.log(f"slurm {job.executor_job_id} → {state}")
                if state == "checkpointed" or state in TERMINAL:
                    if state == "checkpointed":
                        # Checkpoint exit (85): NOT a failure and NOT finished —
                        # the run directory holds a flushed generations.jsonl
                        # plus resume-state.json, and a requeue/resubmit of the
                        # same submission continues it record-by-record. Fold
                        # the child record now so the resumable run directory
                        # is visible.
                        job.log("child exited with the checkpoint code (85): run is "
                                "resumable — press Resume in the app or run the "
                                f"remote resubmit verb (POST /api/jobs/{job.id}"
                                "/resubmit, optionally with a longer walltime) to "
                                "continue it, or auto-resume (autoResubmit) "
                                "re-submits it automatically when enabled")
                    terminal_stamp: float | None = None
                    if state != "checkpointed":
                        terminal_stamp = time.time()
                        job.finished_at = terminal_stamp
                    # The child record replaces job.result on fold, so later
                    # transitions fall back to the stamped requestedResources
                    # copy of the records directory.
                    records_dir = ((job.result or {}).get("recordsDirectory")
                                   or (job.requested_resources or {}).get("recordsDirectory"))
                    if records_dir:
                        self.reconcile(records_dir)
                    # The fold may have CORRECTED the status from the child
                    # record — e.g. a checkpoint the wrapper reported as plain
                    # FAILED, or a completed continuation folding back over a
                    # checkpointed original. Keep the non-terminal/finished_at
                    # invariant honest either way.
                    if job.status == "checkpointed":
                        # WHEN the checkpoint happened — the record's activity
                        # clock for the staleness guard: the child record's
                        # own finishedAt (the moment it parked), else the
                        # scheduler's recorded end, else now. Never the
                        # terminal stamp this tick wrote a moment ago.
                        child_finished = (job.finished_at
                                          if job.finished_at not in (None, terminal_stamp)
                                          else None)
                        checkpointed_at = (child_finished
                                           or observation.get("endedAt")
                                           or time.time())
                        job.result = {**(job.result or {}),
                                      "checkpointedAt": checkpointed_at}
                        job.finished_at = None
                    elif job.status in TERMINAL and job.finished_at is None:
                        job.finished_at = time.time()
                    # A terminal FAILURE whose child wrote NO record died
                    # before it could say why (walltime kill, preemption,
                    # OOM) — the app then showed a bare "failed" with no
                    # reason at all (field incident 2026-08-02: a sweep hit
                    # its 30-minute walltime invisibly). Ask sacct HOW the
                    # scheduler ended it and stamp that as the error.
                    if (job.status in TERMINAL and job.status != "succeeded"
                            and not (job.result or {}).get("error")):
                        try:
                            detail = self._slurm().death_detail(
                                job.executor_job_id)
                        except Exception:  # noqa: BLE001 - best-effort forensics
                            detail = None
                        if detail:
                            message = (
                                f"{detail} — the job wrote no completion "
                                "record, so it was killed before finishing; "
                                "if elapsed matches the walltime limit, "
                                "raise the submission's walltime")
                            job.result = {**(job.result or {}),
                                          "error": message}
                            job.log(message)
                # Stamp the scheduler state this transition was handled for
                # (AFTER the fold, which replaces the result). A later tick
                # that observes the same state over a fold-restored
                # "checkpointed" is quiescent; a DIFFERENT state is handled
                # afresh.
                job.result = {**(job.result or {}),
                              "lastSchedulerState": self._scheduler_stamp(
                                  observation)}
                # The scheduler's own word for an ending, or interruption,
                # that came from outside the job's code: a time limit,
                # memory, a preemption, a node failure, or a cancel (by a
                # person, SteerLab, or an administrator). A field beside the
                # status, never a new status value: the job vocabulary has
                # no "timed out", and clients that decode the status must
                # not meet a value they do not know (issue #7). Cleared when
                # a later state is not one, and never kept on a success.
                from .executors import scheduler_outcome
                outcome = (scheduler_outcome(observation.get("rawState"))
                           if job.status != "succeeded" else None)
                if outcome:
                    job.result = {**(job.result or {}),
                                  "schedulerOutcome": outcome}
                elif "schedulerOutcome" in (job.result or {}):
                    job.result = {key: value for key, value
                                  in (job.result or {}).items()
                                  if key != "schedulerOutcome"}
                self.store.update(job)
                changed += 1
                start_stamped = False   # persisted with the transition
            if start_stamped:
                # No transition was written this tick, but the start became
                # known (a job already running when this controller took it
                # on).
                self.store.update(job)
            if job.status == "checkpointed" and status_before != "checkpointed":
                # THIS instance saw the record become checkpointed (a sacct
                # 85 exit, or a fold correcting a masked one): provenance the
                # automatic resubmit path requires.
                self._checkpoint_witnessed[job.id] = time.time()
            if job.status == "checkpointed":
                try:
                    if self._maybe_auto_resubmit(job, observation=observation):
                        changed += 1
                except Exception as exc:  # noqa: BLE001 - one job must not kill the loop
                    self._resubmit_note(
                        job, "error",
                        f"auto-resubmit error: {type(exc).__name__}: {exc}")
        # Sharded parents derive their state from their shard children (and
        # run the merge when every shard has succeeded) on the same tick.
        try:
            changed += self.run_merge_pass()
        except Exception as exc:  # noqa: BLE001 - never let the monitor die
            # …but never let it die SILENTLY either (open-issues §2): a
            # swallowed exception here is indistinguishable from a healthy
            # tick that found nothing to merge.
            self._monitor_note(f"shard-merge pass failed: "
                               f"{type(exc).__name__}: {exc}")
        # Held parts of split runs (issue #12): submitted in order as the
        # scheduler accepts them, after the merge pass so a run that ended
        # on this tick withdraws its held parts instead of submitting them.
        try:
            changed += self._submit_held_parts()
        except Exception as exc:  # noqa: BLE001 - never let the monitor die
            self._monitor_note(f"held-part pass failed: "
                               f"{type(exc).__name__}: {exc}")
        # Unconfirmed fan-out cleanups (finding 3, 2026-07-23): keep
        # retrying shard cancellations until the scheduler confirms them.
        try:
            changed += self._retry_incomplete_cleanups()
        except Exception as exc:  # noqa: BLE001 - never let the monitor die
            self._monitor_note(f"cleanup retry pass failed: "
                               f"{type(exc).__name__}: {exc}")
        return changed

    # --- fan-out cleanup honesty (external review, 2026-07-23) ----------------

    def cancel_shards_honestly(self, parent: "Job",
                               shard_ids: list[str]) -> str:
        """Attempt to cancel every shard in ``shard_ids``, RECORDING the
        per-shard outcome instead of assuming success (finding 3: the abort
        path reported "were cancelled" without reading ``cancel()``'s
        boolean, so a failed scancel read as a clean stop while the
        allocation kept billing). Returns the honest plain-language account
        for the parent's error message; any shard whose cancellation is
        uncertain is stamped ``cleanupIncomplete`` on the parent's result,
        which the reconciler retries every tick until the scheduler
        confirms (``_retry_incomplete_cleanups``)."""
        cancelled: list[str] = []
        failed: list[tuple[str, str | None]] = []
        for cid in [str(c) for c in shard_ids]:
            ok = False
            try:
                ok = self.cancel(cid)
            except Exception:  # noqa: BLE001 - an errored cancel is a failed cancel
                ok = False
            if ok:
                cancelled.append(cid)
            else:
                child = self.get(cid)
                failed.append((cid, child.executor_job_id if child else None))
        if failed:
            parent.result = {**(parent.result or {}),
                             "cleanupIncomplete": {
                                 "pendingCancel": [cid for cid, _ in failed]}}
        parts: list[str] = []
        if cancelled:
            n = len(cancelled)
            parts.append(f"shard job(s) {', '.join(cancelled)} "
                         f"{'were' if n != 1 else 'was'} cancelled (confirmed)")
        if failed:
            named = ", ".join(
                f"{cid} (Slurm {slurm_id or 'id unknown'})"
                for cid, slurm_id in failed)
            parts.append(
                f"cancel FAILED for shard job(s) {named} — their "
                "allocations may still be running; the reconciler keeps "
                "retrying the cancellation until the scheduler confirms, "
                "or run scancel by hand")
        return "; ".join(parts) if parts else "no shards had been submitted"

    def _retry_incomplete_cleanups(self) -> int:
        """Reconciler pass over every job stamped ``cleanupIncomplete``:
        retry the pending shard cancellations (a parent may already be
        terminal — its own state never changes here) and clear the stamp
        only when every shard's stop is scheduler-confirmed. Returns the
        number of jobs whose cleanup state changed."""
        changed = 0
        for job in self.list():
            stamp = (job.result or {}).get("cleanupIncomplete")
            pending = (stamp or {}).get("pendingCancel")
            if not pending:
                continue
            still: list[str] = []
            for cid in [str(c) for c in pending]:
                child = self.get(cid)
                # "Stopped" means no link of its resubmit chain is live (a
                # cancelled shard a person resumed has a running
                # continuation behind a terminal record).
                if child is not None and not self._chain_is_live(child):
                    continue  # confirmed stopped (or never ran)
                ok = False
                try:
                    ok = self.cancel(cid)
                except Exception:  # noqa: BLE001 - retried next tick
                    ok = False
                child = self.get(cid)
                if ok and (child is None or not self._chain_is_live(child)):
                    continue
                still.append(cid)
            if still == [str(c) for c in pending]:
                continue  # nothing moved this tick
            if still:
                job.result = {**(job.result or {}),
                              "cleanupIncomplete": {"pendingCancel": still}}
                job.log("cleanup retry: shard cancellation still unconfirmed "
                        f"for {', '.join(still)} — will retry next tick")
            else:
                job.result = {k: v for k, v in (job.result or {}).items()
                              if k != "cleanupIncomplete"}
                job.log("cleanup complete: every previously-unconfirmed shard "
                        "cancellation is now scheduler-confirmed")
            self.store.update(job)
            changed += 1
        return changed

    # --- held parts of a split run (issue #12) ---------------------------------
    #
    # A part the scheduler refused for its job limit is a "pending" shard
    # record that carries ``result.held`` and no scheduler id
    # (``submissions._submit_sharded_bundle``). This controller submits held
    # parts, oldest split run first and each run's parts in order, as the
    # scheduler accepts them. Nothing else submits one: resubmit refuses it,
    # and auto-resubmit only ever sees checkpointed records. The record is in
    # the job store, so a held part survives a restart; while no controller
    # runs, it waits.

    #: Seconds between attempts after the scheduler said "not now". A refused
    #: sbatch is cheap, but a controller asking every 15 s tick would be the
    #: busiest client of a scheduler that has just said its queue is full.
    HELD_RETRY_SECONDS = 60.0

    @staticmethod
    def is_held(job: "Job | None") -> bool:
        """Whether ``job`` is a part SteerLab holds and has not submitted."""
        return (job is not None and job.status == "pending"
                and job.executor == "slurm" and not job.executor_job_id
                and isinstance((job.result or {}).get("held"), dict))

    def _held_note(self, job: "Job", key: str, message: str) -> None:
        if self._held_notes.get(job.id) == (key, message):
            return
        self._held_notes[job.id] = (key, message)
        job.log(message)

    def _held_parts_of(self, parent: "Job") -> list["Job"]:
        """The held parts of a split run, in part order. A part is read at
        the end of its chain: a part resumed after a cancel continues as a
        new record."""
        parts = []
        for cid in (parent.requested_resources or {}).get("shardChildren") or []:
            child = self.get(str(cid))
            if child is None:
                continue
            tail = self._shard_chain_tail(child)
            if self.is_held(tail):
                parts.append(tail)
        return sorted(parts, key=lambda job: int(
            (job.requested_resources or {}).get("shardIndex") or 0))

    def _submit_held_parts(self) -> int:
        """One pass over every split run with held parts. Returns the number
        of records it changed."""
        if time.time() < self._held_retry_after:
            return 0
        if not self._held_lock.acquire(blocking=False):
            return 0
        try:
            changed = 0
            waiting = False
            now = time.time()
            # "pending" parents are still attaching their parts (the fan-out
            # loop owns them), and a restart sweeps an orphaned one.
            parents = sorted(
                (job for job in self.list()
                 if (job.requested_resources or {}).get("shardChildren")
                 and job.status != "pending"),
                key=lambda job: job.created_at)
            for parent in parents:
                parts = self._held_parts_of(parent)
                if not parts:
                    self._held_deferred_until.pop(parent.id, None)
                    continue
                if parent.status in TERMINAL or parent.cancelled:
                    for part in parts:
                        if self._withdraw_held_part(
                                part, f"its split run {parent.id} ended "
                                      f"({parent.status}) first"):
                            changed += 1
                    continue
                if waiting or now < self._held_deferred_until.get(parent.id, 0.0):
                    continue
                # The run's first held part carries its own next attempt
                # after refusals that gave no reason (review round 6), on
                # record, so the wait outlasts a controller restart.
                next_at = self._first_time(
                    ((parts[0].result or {}).get("held") or {})
                    .get("nextAttemptAt"))
                if next_at is not None and now < next_at:
                    continue
                for part in parts:
                    outcome = self._submit_held_part(parent, part)
                    if outcome == "submitted":
                        changed += 1
                        continue
                    if outcome == "failed":
                        # Refused for good: this run is failed, and the
                        # next run's held parts are asked about now.
                        changed += 1
                    elif outcome == "deferred":
                        # Not now, for a reason that may be this run's own
                        # (its walltime meets a maintenance window, or the
                        # scheduler refused without a reason): later runs
                        # are not kept waiting behind it.
                        self._held_deferred_until[parent.id] = (
                            time.time() + self.HELD_RETRY_SECONDS)
                    else:
                        # The scheduler's queue is full for this user, or
                        # the scheduler could not answer: a later part, or a
                        # later run, never jumps the queue.
                        waiting = True
                    break
            if waiting:
                self._held_retry_after = time.time() + self.HELD_RETRY_SECONDS
            return changed
        finally:
            self._held_lock.release()

    @staticmethod
    def _part_label(part: "Job") -> str:
        rr = part.requested_resources or {}
        index, count = rr.get("shardIndex"), rr.get("shardCount")
        if isinstance(index, int) and isinstance(count, int):
            return f"part {index + 1} of {count}"
        return f"part {part.id}"

    @staticmethod
    def _first_time(*candidates) -> float | None:
        """The first candidate that is a real epoch time, else None."""
        for value in candidates:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
        return None

    def _search_submission_name(self, name: str, since: float | None
                                ) -> tuple[bool, str | None, str]:
        """``(known, slurm_id, why)`` for a submission token: ``(True, id,
        "")`` the scheduler knows it, ``(True, None, "")`` the scheduler
        answered and does not, ``(False, None, why)`` it cannot be said, and
        nothing may be resubmitted on that answer.

        The accounting search runs from ``since``, the earliest time the
        submission could have happened, as the caller's record states it
        (issue #12, review rounds 2 and 3): ``sacct --name`` alone searches
        from today's midnight, so a submission made yesterday whose job also
        ended before midnight would read as absent and run twice. With no
        time to search from, a way to search that cannot take one, or no way
        to search at all, the answer is "cannot say"."""
        find = getattr(self._slurm(), "find_job_by_name", None)
        if not callable(find):
            return False, None, ("this executor cannot search the scheduler "
                                 "by submission name")
        if since is None:
            return False, None, ("the record carries no time to search the "
                                 "scheduler's accounting from")
        try:
            found = find(str(name), since=float(since))
        except Exception as exc:  # noqa: BLE001 - "cannot say" is the answer
            return False, None, f"{type(exc).__name__}: {exc}"
        return True, (str(found) if found else None), ""

    def _find_held_attempt(self, part: "Job",
                           held: dict) -> tuple[bool, str | None]:
        """``(known, slurm_id)`` for the held part's last attempt that may
        have landed: ``(True, id)`` it did, ``(True, None)`` the scheduler
        says it did not (or there was none), ``(False, None)`` the scheduler
        cannot say yet, and nothing is submitted. The search runs from the
        attempt's own time, else the hold's, else the part's creation."""
        attempt = held.get("attempt")
        name = attempt.get("submissionName") if isinstance(attempt, dict) else None
        if not name:
            return True, None
        known, found, _why = self._search_submission_name(
            str(name), self._first_time(attempt.get("at"), held.get("since"),
                                        part.created_at))
        return known, found

    def _submit_held_part(self, parent: "Job", part: "Job", *,
                          report_permanent: bool = False) -> str:
        """Hand one held part to the scheduler: ``"submitted"``,
        ``"waiting"`` (the job limit is reached, or the scheduler could not
        answer: it stays held, and so does every run behind it),
        ``"deferred"`` (not now for this run's own reason, a maintenance
        window: it stays held, and later runs are still asked about), or
        ``"failed"`` (refused for a reason waiting would not fix, such as a
        walltime above the cluster's maximum: the run is cancelled and
        failed with the scheduler's words and a repair, as a fan-out refused
        at submission is).

        With ``report_permanent`` (a person's Resume, which answers them
        now), a refusal waiting would not fix returns ``"refused"`` instead,
        with the scheduler's words in ``result.held.lastRefusal``, and a part
        whose script is gone returns ``"unsubmittable"``; the run is left as
        it is for the caller to refuse.

        sbatch's general accounting/QOS sentence with no reason code, for a
        request no other part of the run has had accepted, is ambiguous: the
        job count, which frees, or a limit on this request, which does not.
        That is not enough to fail on (review round 5): the part stays held
        (``"deferred"``, so other runs are not kept waiting), with a note
        that says the scheduler gave no reason.

        At most once: the attempt's job name is recorded BEFORE sbatch runs,
        and an attempt whose outcome was never learned (sbatch timed out, or
        this controller stopped mid-call) is searched for by that name
        before anything is submitted again."""
        import inspect
        from .executors import JobBundle, SlurmResources, submit_refusal_kind
        held = dict((part.result or {}).get("held") or {})
        label = self._part_label(part)
        known, found = self._find_held_attempt(part, held)
        if not known:
            self._held_note(
                part, "unconfirmed",
                f"still held: an earlier attempt to submit {label} may have "
                "reached the scheduler, which has not yet said whether it "
                "did; SteerLab checks again before it submits anything")
            return "waiting"
        if found:
            self._mark_held_part_submitted(parent, part, found, adopted=True)
            return "submitted"
        held.pop("attempt", None)
        rr = part.requested_resources or {}
        script = rr.get("scriptPath")
        if not isinstance(script, str) or not os.path.isfile(script):
            # Not a scheduler refusal: nothing was asked of it (review round
            # 5), so the repair is a fresh submission, not "correct what the
            # scheduler said".
            why = f"its sbatch script is not on disk ({script!r})"
            if report_permanent:
                part.result = {**(part.result or {}),
                               "held": {**held, "lastRefusal": why}}
                self.store.update(part)
                return "unsubmittable"
            return self._fail_fanout_from_held_part(
                parent, part, why, repair="submit the study again")
        override = rr.get("walltimeOverride")
        if override:
            # Review round 10: read before anything is asked of the
            # scheduler, in the form sbatch's override takes. A walltime
            # SteerLab cannot read is its own to say, never reported as the
            # scheduler's refusal.
            from .executors import normalized_walltime
            readable = normalized_walltime(str(override))
            if readable is None:
                why = (f"SteerLab could not read its walltime ({override!r}), "
                       "so nothing was asked of the scheduler")
                if report_permanent:
                    part.result = {**(part.result or {}),
                                   "held": {**held, "lastRefusal": why}}
                    self.store.update(part)
                    return "unreadableWalltime"
                return self._fail_fanout_from_held_part(
                    parent, part, why,
                    repair=unreadable_walltime_submit_again_repair())
            override = readable
        token = f"slhd-{part.id}-{uuid.uuid4().hex[:8]}"
        now = time.time()
        held["attempt"] = {"submissionName": token, "at": now}
        part.result = {**(part.result or {}), "held": held}
        self.store.update(part)
        bundle_dir = os.path.dirname(script)
        bundle = JobBundle(
            bundle_dir=bundle_dir, command=[], env={},
            resources=SlurmResources(
                job_name=str(rr.get("job_name") or "steerlab"),
                walltime=str(rr.get("walltime") or "04:00:00")),
            stdout_path=os.path.join(bundle_dir, "slurm-%j.out"),
            stderr_path=os.path.join(bundle_dir, "slurm-%j.err"),
            script_path=script,
            manifest_path=os.path.join(bundle_dir, "bundle.json"))
        executor = self._slurm()
        try:
            parameters = inspect.signature(executor.submit).parameters
        except (TypeError, ValueError):
            parameters = {}
        submit_kwargs: dict = {}
        if "job_name" in parameters:
            submit_kwargs["job_name"] = token
        if override and "walltime" in parameters:
            # A person resumed the run with a longer limit; it rides sbatch's
            # command line, as a resubmission's does.
            submit_kwargs["walltime"] = override
        try:
            slurm_id = executor.submit(bundle, **submit_kwargs)
        except Exception as exc:  # noqa: BLE001 - classified below
            message = str(exc).strip() or type(exc).__name__
            kind = submit_refusal_kind(message)
            answered = getattr(exc, "answered", True)
            held["lastAttemptAt"] = now
            held["lastRefusal"] = message[:300]
            # Only a job-count limit means "wait": its reason code, or the
            # general accounting/QOS sentence once this very request was
            # accepted for another part of the run. Any other limit (a
            # walltime above the cluster's maximum, say) never frees, and is
            # failed below with its repair (review round 2).
            if answered and (kind == "jobLimit" or (
                    kind == "policy"
                    and self._same_request_accepted(parent, part))):
                # The scheduler refused it outright: nothing landed. A named
                # job count ends any run of unexplained refusals.
                held.pop("attempt", None)
                for key in UNEXPLAINED_STAMP_KEYS:
                    held.pop(key, None)
                held["lastHoldReason"] = "jobLimit"
                part.result = {**(part.result or {}), "held": held}
                self.store.update(part)
                self._held_note(
                    part, "limit",
                    f"still held: the cluster's job limit is reached "
                    f"(the scheduler said: {message[:200]}); SteerLab asks "
                    "again when a slot may have freed")
                return "waiting"
            if answered and kind == "policy":
                # The general sentence alone, for a request no other part
                # has had accepted: ambiguous (review round 5). Held, never
                # failed on it at once, and asked about again after this
                # run's own pause, so a limit on this request never stalls
                # other runs. Each such refusal of this request waits longer
                # than the last, and a day of them fails the run, resumably
                # (review round 6): a walltime above the cluster's maximum
                # under a QOS that denies on limit reads exactly this way.
                held.pop("attempt", None)
                count = int(held.get("unexplainedRefusals") or 0) + 1
                first = self._first_time(held.get("unexplainedSince")) or now
                held.update({"lastRefusalUnexplained": True,
                             "unexplainedRefusals": count,
                             "unexplainedSince": first,
                             "lastHoldReason": "unexplained"})
                bound_reached = now - first >= HELD_UNEXPLAINED_BOUND_SECONDS
                live = (self._live_parts_of(parent, excluding=part.id)
                        if bound_reached else [])
                if bound_reached and not live:
                    part.result = {**(part.result or {}), "held": held}
                    self.store.update(part)
                    return self._give_up_unexplained(parent, part, message,
                                                     count, first, now)
                delay = held_unexplained_delay(count)
                held["nextAttemptAt"] = now + delay
                part.result = {**(part.result or {}), "held": held}
                self.store.update(part)
                if live:
                    # Review round 7: never give up on a run while a part
                    # of it is with the scheduler. Stopping would cancel
                    # work that is running; the part keeps waiting, and its
                    # log says so (review round 8), not that the run stops.
                    ending = (f"It has been refused this way for a day, but "
                              "other parts of its run are with the scheduler "
                              f"({', '.join(live)}), so SteerLab keeps "
                              "waiting rather than stop them")
                else:
                    ending = ("SteerLab stops the run after "
                              f"{round(HELD_UNEXPLAINED_BOUND_SECONDS / 3600)} "
                              "hours of such refusals")
                self._held_note(
                    part, f"unexplained-{count}",
                    f"still held: the scheduler refused {label} without "
                    f"saying why (it said only: {message[:200]}). It may be "
                    "the cluster's job limit, which frees as jobs end, or a "
                    "limit on this request, which does not: if it stays "
                    "held, check its walltime against the cluster's limit "
                    f"for one job. Refusal {count} of this kind; SteerLab "
                    f"asks again in {round(delay / 60)} minute(s). {ending}")
                return "deferred"
            if answered and kind == "maintenanceWindow":
                # SteerLab's own check, before sbatch: nothing landed, and
                # the window is this run's walltime's business alone.
                held.pop("attempt", None)
                held["lastHoldReason"] = "maintenanceWindow"
                part.result = {**(part.result or {}), "held": held}
                self.store.update(part)
                self._held_note(
                    part, "maintenance",
                    f"still held: {label}'s walltime would cross a "
                    "maintenance window; SteerLab submits it once the window "
                    "no longer stands in the way")
                return "deferred"
            if not answered or kind == "retryLater":
                # Not now, rather than never. The attempt stays on record:
                # the next one first asks whether this one landed.
                held["lastHoldReason"] = "schedulerUnanswered"
                part.result = {**(part.result or {}), "held": held}
                self.store.update(part)
                # Unanswered is not "not taken" (review round 8): sbatch may
                # have accepted it before the wait ran out.
                self._held_note(
                    part, "later",
                    f"still held: the scheduler did not answer about {label} "
                    f"just now ({message[:200]}); SteerLab tries again, and "
                    "first checks whether this attempt landed")
                return "waiting"
            held.pop("attempt", None)
            part.result = {**(part.result or {}), "held": held}
            self.store.update(part)
            if report_permanent:
                return "refused"
            from .executors import refusal_repair
            return self._fail_fanout_from_held_part(
                parent, part, f"the scheduler refused it: {message[:300]}",
                repair=refusal_repair(message))
        part.requested_resources = {**rr, "submissionToken": token}
        self._mark_held_part_submitted(parent, part, str(slurm_id))
        return "submitted"

    @staticmethod
    def _request_signature(job: "Job") -> tuple:
        """What a part asks the scheduler for, as far as a limit can see it:
        its walltime (a person's override first) and its resources."""
        rr = job.requested_resources or {}
        return (str(rr.get("walltimeOverride") or rr.get("walltime") or ""),
                *(str(rr.get(key) or "") for key in (
                    "gres", "scratch_gres", "gpus", "memory", "cpus_per_task",
                    "partition", "account")))

    def _same_request_accepted(self, parent: "Job", part: "Job") -> bool:
        """Whether the scheduler has accepted, for another part of this run,
        exactly what ``part`` asks for. Only a job count can then refuse
        ``part`` with the general accounting/QOS sentence."""
        wanted = self._request_signature(part)
        for cid in (parent.requested_resources or {}).get("shardChildren") or []:
            link = self.get(str(cid))
            seen: set[str] = set()
            while link is not None and link.id not in seen:
                seen.add(link.id)
                if (link.id != part.id and link.executor_job_id
                        and self._request_signature(link) == wanted):
                    return True
                next_id = (link.result or {}).get("resubmittedAs")
                link = self.get(str(next_id)) if next_id else None
        return False

    def _mark_held_part_submitted(self, parent: "Job", part: "Job",
                                  slurm_id: str, *,
                                  adopted: bool = False) -> None:
        held = {key: value for key, value
                in ((part.result or {}).get("held") or {}).items()
                if key != "attempt"}
        now = time.time()
        part.executor_job_id = slurm_id
        part.status = "submitted"
        part.result = {**{key: value for key, value in (part.result or {}).items()
                          if key != "held"},
                       # Provenance: how long the part waited, and why.
                       "heldBeforeSubmit": {**held, "submittedAt": now}}
        how = ("found already submitted, by its submission name, as"
               if adopted else "submitted as")
        part.log(f"held {self._part_label(part)} {how} Slurm job {slurm_id}: "
                 "a slot freed under the cluster's job limit")
        self.store.update(part)
        self._held_notes.pop(part.id, None)
        parent.log(f"{self._part_label(part)} ({part.id}) was held for the "
                   f"cluster's job limit and is now Slurm job {slurm_id}")

    def _withdraw_held_part(self, part: "Job", why: str) -> bool:
        """Cancel a held part so it is never submitted. True when it is
        stopped; False when an earlier attempt to submit it may have reached
        the scheduler and the scheduler cannot yet say (the caller's cancel
        is then unconfirmed and retried, as a refused scancel is)."""
        held = dict((part.result or {}).get("held") or {})
        known, found = self._find_held_attempt(part, held)
        if not known:
            part.log("cancel of this held part waits: an earlier attempt to "
                     "submit it may have reached the scheduler, which has not "
                     "yet said whether it did; checked again on the next pass")
            return False
        if found:
            parent = self.get(str((part.requested_resources or {})
                                  .get("parentJob") or ""))
            self._mark_held_part_submitted(parent or part, part, found,
                                           adopted=True)
            return self._cancel_one(part)
        held.pop("attempt", None)
        now = time.time()
        part._cancel.set()
        self.store.mark_cancel_requested(part.id)
        part.status = "cancelled"
        part.finished_at = now
        part.result = {**{key: value for key, value in (part.result or {}).items()
                          if key != "held"},
                       "heldWhenCancelled": {**held, "cancelledAt": now}}
        part.log(f"cancelled before it was submitted ({why}): this part was "
                 "held for the cluster's job limit and never reached the "
                 "scheduler")
        self.store.update(part)
        self._held_notes.pop(part.id, None)
        return True

    def _hold_cancelled_part_again(self, part: "Job", *,
                                   walltime: str | None = None) -> dict:
        """A person resumes a cancelled split run, and ``part`` was held when
        it was cancelled, so it never reached the scheduler: it continues as
        a new held record, which the controller submits as any held part.
        The cancelled record stays cancelled and links to it, as every
        resumed part's does (``resumedAfterCancel``, which is also where the
        part's records fold from now on)."""
        now = time.time()
        rr = dict(part.requested_resources or {})
        chain = [str(x) for x in (rr.get("resubmitChain") or [])] + [part.id]
        rr.pop("submissionToken", None)
        rr.update({"resubmitOf": part.id, "resubmitChain": chain,
                   "resubmitCount": int(rr.get("resubmitCount") or 0) + 1,
                   "resumedAfterCancel": True, "manualResubmit": True})
        if walltime:
            rr["walltime"] = walltime
            rr["walltimeOverride"] = walltime
        elif rr.pop("walltimeOverride", None) is not None:
            # A Resume without --walltime runs the script's own limit, as a
            # resubmission does: an earlier Resume's override (perhaps the
            # one the scheduler refused) is not carried on.
            original = self.get(chain[0])
            if original is not None and (original.requested_resources
                                         or {}).get("walltime"):
                rr["walltime"] = original.requested_resources["walltime"]
        was = (part.result or {}).get("heldWhenCancelled") or {}
        held = {"reason": was.get("reason") or "clusterJobLimit", "since": now}
        if was.get("schedulerMessage"):
            held["schedulerMessage"] = was["schedulerMessage"]
        result = {key: value for key, value in (part.result or {}).items()
                  if key in ("runBundle", "slurmBundle", "recordsDirectory",
                             "submissionDirectory", "parentJob", "shard")}
        result["held"] = held
        child = self.record_external(
            part.kind, status="pending", executor="slurm",
            requested_resources=rr, result=result,
            log=(f"resumed after a cancel: {part.id} was held for the "
                 "cluster's job limit and never reached the scheduler, so "
                 "this part starts from the beginning. " + HELD_PART_NOTE[0]
                 .upper() + HELD_PART_NOTE[1:]))
        part.result = {**(part.result or {}), "resubmittedAs": child.id,
                       "resumedAfterCancel": {
                           "continuation": child.id, "at": now,
                           "cancelledSchedulerJobID": None,
                           "state": "unstarted", "endProof": None,
                           "runDirectory": None, "completedRecords": None,
                           "recordSha256": None}}
        part.log(f"cancelled — resumed by a person as {child.id}, held "
                 "again until the controller submits it. This record stays "
                 "cancelled; the continuation carries the part")
        self.store.update(part)
        return {"ok": True, "jobId": child.id, "resubmitOf": part.id,
                "slurmJobID": None, "held": True, "manualResubmit": True,
                **({"walltime": walltime} if walltime else {})}

    @staticmethod
    def _held_gave_up(job: "Job") -> bool:
        """Whether ``job`` is a split run failed after a day of refusals that
        gave no reason (``_give_up_unexplained``), which a Resume continues."""
        return (job.status == "failed"
                and isinstance((job.result or {}).get("heldGaveUp"), dict)
                and bool((job.requested_resources or {}).get("shardChildren")))

    def _refuse_the_refused_walltime(self, parent: "Job",
                                     walltime: str | None, *,
                                     acknowledged: bool = False) -> None:
        """Review rounds 7 and 8: a run failed after a day of refusals that
        gave no reason is not resumed at the walltime those refusals met
        unless the request says so (``acknowledged``): the cause may have
        been the job limit, which frees, or a limit on the walltime, which
        does not, and the scheduler did not say which. A Resume without
        ``--walltime`` asks for the parts' own walltime again."""
        stamp = (parent.result or {}).get("heldGaveUp")
        if (acknowledged or not self._held_gave_up(parent)
                or not isinstance(stamp, dict)):
            return
        refused = str(stamp.get("walltime") or "")
        if not refused:
            return
        asked = walltime
        if not asked:
            part = self.get(str(stamp.get("part") or ""))
            rr = (part.requested_resources or {}) if part is not None else {}
            chain = [str(x) for x in (rr.get("resubmitChain") or [])]
            root = self.get(chain[0]) if chain else part
            asked = str(((root.requested_resources or {}) if root else {})
                        .get("walltime") or rr.get("walltime") or "")
        if not same_walltime(asked, refused):
            return
        raise ResubmitRefused(
            f"run {parent.id} was not resumed: the scheduler refused its parts "
            f"at walltime {refused}, without a reason, for a day "
            f"({str(stamp.get('schedulerMessage') or '')[:200]}), and this "
            "Resume would ask for that walltime again. The cause may have "
            "been the cluster's job limit, which frees as jobs end, or a "
            "limit on that walltime, which does not. "
            + refused_walltime_choices(parent.id, refused)
            + ". Nothing was submitted, and the responses it completed are "
            "kept", code="refusedWalltime",
            repair=refused_walltime_choices(parent.id, refused))

    def _cancelled_while_held(self, tail: "Job") -> bool:
        """Whether ``tail`` is a part cancelled while SteerLab held it, never
        submitted, and not yet held again by a Resume (it would then link to
        its continuation)."""
        result = tail.result or {}
        return (self._cancel_on_record(tail) and not tail.executor_job_id
                and isinstance(result.get("heldWhenCancelled"), dict)
                and not result.get("resubmittedAs"))

    def _first_held_part_now(self, parent: "Job",
                             entries: list[dict]) -> dict:
        """Hand the first part a Resume held again to the scheduler now, in
        the person's request, through the held pass's own at-most-once path.

        Returns ``{"refused": None | "scheduler" | "missingScript", "why":
        text, "note": text}``. ``refused`` is set only for a definite answer:
        the scheduler refused for a reason waiting would not fix, or the
        part's script is gone. Submitted, or still held for the controller
        (the job limit, an answer that gave no reason, or the scheduler not
        answering), it is None, and ``note`` says what a person should know.
        The caller holds ``_held_lock``."""
        first = self.get(str(entries[0].get("jobId") or ""))
        if first is None or not self.is_held(first):
            return {"refused": None, "why": "", "note": ""}
        outcome = self._submit_held_part(parent, first, report_permanent=True)
        held = (first.result or {}).get("held") or {}
        if outcome == "submitted":
            entries[0] = {**entries[0], "held": False,
                          "slurmJobID": first.executor_job_id}
            return {"refused": None, "why": "", "note": ""}
        if outcome in ("refused", "unsubmittable", "unreadableWalltime"):
            return {"refused": {"refused": "scheduler",
                                "unsubmittable": "missingScript"}.get(
                                    outcome, outcome),
                    "why": str(held.get("lastRefusal")
                               or "the scheduler refused it"),
                    "note": ""}
        # Still held (review round 7): why, so the answer says the parts
        # are held, and until what, never that they continue.
        reason = held.get("lastHoldReason") or "schedulerUnanswered"
        return {"refused": None, "held": reason,
                "unexplained": reason == "unexplained",
                "why": str(held.get("lastRefusal") or ""), "note": ""}

    def _give_up_unexplained(self, parent: "Job", part: "Job", message: str,
                             count: int, first: float, now: float) -> str:
        """A day of refusals that gave no reason (review round 6): fail the
        run with the scheduler's words and the walltime repair. The run stays
        resumable (``result.heldGaveUp``): its unsubmitted parts are held
        again by a Resume, perhaps with a walltime within the limit."""
        why = (f"the scheduler refused it {count} time(s) over "
               f"{(now - first) / 3600:.0f} hours without saying why (it said "
               f"only: {message[:300]})")
        # Both ways on (review round 8): the cause may have been the job
        # limit, and then the same walltime runs once slots free.
        rr = part.requested_resources or {}
        # The walltime the scheduler kept refusing (review round 7): a Resume
        # that would ask for it again is refused unless it says so, and one
        # that says so asks for exactly it (review round 9).
        refused = str(rr.get("walltimeOverride") or rr.get("walltime") or "")
        outcome = self._fail_fanout_from_held_part(
            parent, part, why,
            repair=(refused_walltime_choices(parent.id, refused or None)
                    + "; the responses it completed are kept"))
        parent.result = {**(parent.result or {}), "heldGaveUp": {
            "at": now, "part": part.id, "refusals": count, "since": first,
            "schedulerMessage": message[:300], "walltime": refused}}
        self.store.update(parent)
        return outcome

    #: The statuses of a part whose scheduler job has not ended: submitted
    #: (waiting in the queue), running, or being cancelled. ``checkpointed``
    #: is not one (review round 8): its job exited with the checkpoint code,
    #: and it waits for a Resume, not for the scheduler.
    LIVE_PART_STATES = frozenset({"submitted", "running", "cancelling"})

    def _live_parts_of(self, parent: "Job", *, excluding: str) -> list[str]:
        """The parts of ``parent`` with the scheduler now (submitted or
        running, at the end of their chain), other than ``excluding``."""
        live = []
        for cid in (parent.requested_resources or {}).get("shardChildren") or []:
            child = self.get(str(cid))
            if child is None:
                continue
            tail = self._shard_chain_tail(child)
            if (tail.id != excluding and tail.executor_job_id
                    and tail.status in self.LIVE_PART_STATES):
                live.append(tail.id)
        return live

    def _fail_fanout_from_held_part(self, parent: "Job", part: "Job",
                                    why: str, *,
                                    repair: str = ("correct what the "
                                                   "scheduler said, then "
                                                   "submit the study again")
                                    ) -> str:
        """A held part that cannot be submitted for a reason waiting would
        not fix: the run cannot complete, so its parts are cancelled and the
        parent fails with a plain account and ``repair``, exactly as a
        fan-out refused at submission does."""
        live = []
        for cid in (parent.requested_resources or {}).get("shardChildren") or []:
            child = self.get(str(cid))
            if child is not None and self._chain_is_live(child):
                live.append(str(cid))
        note = (self.cancel_shards_honestly(parent, live) if live
                else "no other part was running")
        parent.status = "failed"
        parent.error = (
            f"{self._part_label(part)} ({part.id}) was held for the cluster's "
            f"job limit and could not be submitted: {why} — {note}. "
            f"{repair[:1].upper()}{repair[1:]}")
        parent.finished_at = time.time()
        parent.log(parent.error)
        self.store.update(parent)
        return "failed"

    # --- sharded parents (multi-GPU fan-out, 2026-07-22) ----------------------

    def _shard_chain_tail(self, job: "Job") -> "Job":
        """Follow a shard child's auto/manual-resubmit chain to the newest
        continuation record (cycles in corrupt data bounded by ``seen``)."""
        seen = {job.id}
        current = job
        while True:
            next_id = (current.result or {}).get("resubmittedAs")
            if not next_id or next_id in seen:
                return current
            child = self.get(str(next_id))
            if child is None:
                return current
            seen.add(child.id)
            current = child

    def _earliest_part_start(self, children: list["Job"]) -> float | None:
        """The earliest recorded start across a split run's parts and their
        resume chains, or None while no part has started."""
        starts = []
        for child in children:
            seen = {child.id}
            current = child
            while current is not None:
                if current.started_at is not None:
                    starts.append(float(current.started_at))
                next_id = (current.result or {}).get("resubmittedAs")
                current = self.get(str(next_id)) if next_id else None
                if current is not None:
                    if current.id in seen:
                        break
                    seen.add(current.id)
        return min(starts) if starts else None

    def _chain_is_live(self, job: "Job") -> bool:
        """Whether ``job`` or any continuation in its resubmit chain is still
        non-terminal. For a job with no chain this is just its own status;
        it differs for a record that stays terminal while a continuation
        carries the run (a cancelled job a person resumed)."""
        seen = {job.id}
        current = job
        while True:
            if current.status not in TERMINAL:
                return True
            next_id = (current.result or {}).get("resubmittedAs")
            following = self.get(str(next_id)) if next_id else None
            if following is None or following.id in seen:
                return False
            seen.add(following.id)
            current = following

    def _fanout_has_finished(self, parent: "Job", targets: list[str]) -> bool:
        """Whether a sharded parent has nothing left that a cancel could
        stop: every shard child effectively succeeded (resubmit chains
        collapsed) and no target — shard, continuation, judge worker — is
        still non-terminal. A parent that has already lost a child record
        answers False: the reconciler's own path fails it honestly."""
        children = [self.get(str(cid)) for cid in
                    (parent.requested_resources or {}).get("shardChildren")
                    or []]
        if not children or any(child is None for child in children):
            return False
        if any(self._shard_effective(child)[0] != "succeeded"
               for child in children):
            return False
        for cid in targets:
            target = self.get(cid)
            if target is not None and target.status not in TERMINAL:
                return False
        return True

    def _shard_effective(self, child: "Job") -> tuple[str, str | None]:
        """One shard's effective ``(state, run_directory)`` with its resubmit
        chain collapsed: a succeeded link anywhere wins (the child record
        folds back onto the ORIGINAL id, so success can appear on either
        end); otherwise the newest link speaks."""
        seen = {child.id}
        links = [child]
        current = child
        while True:
            next_id = (current.result or {}).get("resubmittedAs")
            if not next_id or next_id in seen:
                break
            nxt = self.get(str(next_id))
            if nxt is None:
                break
            seen.add(nxt.id)
            links.append(nxt)
            current = nxt
        for link in links:
            if link.status == "succeeded":
                run_dir = (link.result or {}).get("runDirectory")
                if not run_dir:
                    inner = (link.result or {}).get("result")
                    if isinstance(inner, dict):
                        run_dir = inner.get("runDirectory")
                return "succeeded", run_dir
        return links[-1].status, None

    def _continuation_evidence(self, continuation: "Job") -> dict | None:
        """The evidence bundle the pipeline continuation's bundle-execute
        child packaged over the finished pipeline directory (folded into its
        result by the reconciler, in either record shape), walking its
        resubmit chain to the succeeded link exactly like
        ``_shard_effective``."""
        seen: set[str] = set()
        current: Job | None = continuation
        while current is not None and current.id not in seen:
            seen.add(current.id)
            if current.status == "succeeded":
                result = current.result or {}
                evidence = result.get("evidenceBundle")
                if not isinstance(evidence, dict):
                    inner = result.get("result")
                    evidence = (inner.get("evidenceBundle")
                                if isinstance(inner, dict) else None)
                return evidence if isinstance(evidence, dict) else None
            next_id = (current.result or {}).get("resubmittedAs")
            current = self.get(str(next_id)) if next_id else None
        return None

    # --- judge fan-out (post-generation judging stage, 2026-07-23) ------------

    def _continuation_fanout_request(self, continuation: "Job") -> dict | None:
        """The judge fan-out request the pipeline continuation's child
        record carried (the chain stopped at the evaluate stage after
        emitting packets), walking the resubmit chain to the succeeded link
        exactly like ``_continuation_evidence``."""
        seen: set[str] = set()
        current: Job | None = continuation
        while current is not None and current.id not in seen:
            seen.add(current.id)
            if current.status == "succeeded":
                result = current.result or {}
                request = result.get("awaitingJudgeFanout")
                if not isinstance(request, dict):
                    inner = result.get("result")
                    request = (inner.get("awaitingJudgeFanout")
                               if isinstance(inner, dict) else None)
                return request if isinstance(request, dict) else None
            next_id = (current.result or {}).get("resubmittedAs")
            current = self.get(str(next_id)) if next_id else None
        return None

    @staticmethod
    def _judge_model_slug(model: str) -> str:
        return "".join(ch if ch.isalnum() or ch in "-_." else "-"
                       for ch in model)

    def _start_judge_fanout(self, parent: "Job", continuation_id: str,
                            request: dict) -> bool:
        """Submit ONE worker job per distinct local judge model (sibling
        jobs under the pipeline parent, exactly like shard siblings —
        records, resume, cancel, and honest states all reuse the sibling
        machinery). The generation continuation is retired into the
        ``judgeFanout`` block; the merge submits the FINAL continuation."""
        rr = parent.requested_resources or {}
        merge_cfg = rr.get("shardMerge") or {}
        name = str(request.get("experiment") or merge_cfg.get("experiment")
                   or "")
        evaluate_run = str(request.get("evaluateRun") or "")
        judge_models = [m for m in (request.get("judgeModels") or [])
                        if isinstance(m, dict) and m.get("model")]
        if not (name and evaluate_run and judge_models):
            parent.status = "failed"
            parent.error = ("judge fan-out request from continuation "
                            f"{continuation_id} is malformed (experiment/"
                            "evaluateRun/judgeModels) — judge manually via "
                            "the deferred-judgment flow and resume")
            parent.finished_at = time.time()
            parent.log(parent.error)
            self.store.update(parent)
            return True
        records_dir = str(rr.get("recordsDirectory") or "")
        submission_dir = str(merge_cfg.get("submissionDirectory")
                             or os.path.dirname(records_dir))
        artifacts_dir = os.path.join(submission_dir, "judge-artifacts")
        # One slot per judge, written on the run's record BEFORE the
        # scheduler is asked for any of them (external review 2026-12-18,
        # C1). A slot says which run, which judging step, which packets,
        # and which model as it was resolved; its job's id and the name it
        # is submitted under follow from that, so whoever comes back after
        # a stop finds the same slot and the same job, never a second one.
        earlier = self._earlier_judge_workers(parent, evaluate_run)
        slots: list[dict] = []
        taken: set[str] = set()
        now = time.time()
        for index, entry in enumerate(judge_models):
            key = self._judge_slot_key(parent.id, continuation_id,
                                       request.get("packetsSha256"), entry)
            if any(slot["slot"] == key for slot in slots):
                continue  # the same judge named twice is one worker
            model = str(entry["model"])
            slug = self._judge_model_slug(model)
            # An output of its own, whatever two models' names reduce to.
            file_name = (f"{slug}.json" if slug not in taken
                         else f"{slug}-{key[:8]}.json")
            taken.add(slug)
            slot = {"slot": key, "jobId": key[:12],
                    "submissionName": f"{self.JUDGE_WORKER_NAME_PREFIX}{key[:12]}",
                    "index": index, "model": model,
                    "revision": entry.get("revision"),
                    "dtype": entry.get("dtype"),
                    "judges": entry.get("judges"),
                    "artifactPath": os.path.join(artifacts_dir, file_name),
                    "bundleDirectory": os.path.join(
                        submission_dir, f"slurm-judge-{index}-{slug}"),
                    "at": now}
            left = [job for job in earlier
                    if self._is_that_judge(job, slot)]
            if len(left) > 1:
                return self._judges_need_review(parent, model, left)
            if left:
                # A worker an older controller submitted for this judge and
                # never named on the run's record (up to release 0.9.26 the
                # workers were named once, after the last): it is this
                # slot's job, under the id and the output it already has.
                spec = (left[0].requested_resources or {}).get("judgeWorker") or {}
                slot.update({"jobId": left[0].id, "recorded": True,
                             "adopted": True,
                             "artifactPath": str(spec.get("artifactPath")
                                                 or slot["artifactPath"])})
            slots.append(slot)
        new_rr = dict(rr)
        new_rr.pop("continuationJob", None)
        new_rr["judgeFanout"] = {
            "evaluateRun": evaluate_run,
            "experiment": name,
            "packetsSha256": request.get("packetsSha256"),
            "generationContinuation": continuation_id,
            "workers": slots,
            "merged": False,
        }
        parent.requested_resources = new_rr
        parent.status = "running"
        parent.log(
            f"generation finished; evaluate emitted "
            f"{request.get('packetCount')} blinded packet(s) — judging fans "
            f"out to {len(slots)} judge-model worker job(s), each on this "
            "record before the scheduler is asked for it: "
            + ", ".join(f"{slot['model']} ({slot['jobId']}"
                        + (", found already submitted" if slot.get("adopted")
                           else "") + ")" for slot in slots))
        self.store.update(parent)
        self._settle_judge_slots(parent)
        # A cancel that arrived while the scheduler was taking a judge is
        # carried out on the judges just named.
        self._stop_outstanding_jobs(parent, self._judges_named(parent),
                                    "judge worker")
        return True

    # --- one job per judge (external review 2026-12-18, C1) -------------------
    #
    # Each worker was given a fresh random id inside the loop that submitted
    # it, and the run's record named its workers once, after the last. A
    # controller that stopped in between came back to a run that named none
    # and submitted them all again (three and four allocations for two
    # judges, the duplicates writing one file); a cancel that arrived while
    # the first was on its way was read by nobody; a reply the scheduler
    # never gave was followed by another submission.
    #
    # A worker is now a slot on the run's record (``judgeFanout.workers``),
    # written before the first hand-over, and each slot is an attempt of the
    # kind a pipeline continuation is (``_locate_attempt``,
    # ``_submit_under_name``, ``_stop_outstanding_jobs``): the record first,
    # then the scheduler by name, and a submission only where the scheduler
    # has no such job. What a slot's keys say:
    #
    #   ``lastSubmitAt``  it was handed to the scheduler (written BEFORE
    #                     sbatch runs, so a slot without it never was);
    #   ``recorded``      its job's record is stored and named here;
    #   ``refused``       the scheduler's words: nothing was submitted, and
    #                     nothing is again;
    #   ``withdrawn``     a cancel was on record: it was never submitted.
    #
    # A slot with no ``submissionName`` was written by release 0.9.26 or
    # earlier, which named a worker only once its record was stored.

    JUDGE_WORKER_NAME_PREFIX = "sljw-"

    @staticmethod
    def _judge_slot_key(parent_id: str, step: str, packets_sha,
                        entry: dict) -> str:
        """Which worker this is: the run, the judging step (the continuation
        that stopped at it), the packets, and the model as resolved."""
        said = json.dumps(
            {"run": parent_id, "judgingStep": step,
             "packets": packets_sha or "", "model": str(entry.get("model")),
             "revision": entry.get("revision"), "dtype": entry.get("dtype"),
             "judges": sorted(str(j) for j in entry.get("judges") or [])},
            sort_keys=True)
        return hashlib.sha256(said.encode("utf-8")).hexdigest()

    #: How long a judge the scheduler would not take, for a reason that
    #: clears on its own, waits before it is handed over again.
    JUDGE_HOLD_SECONDS = 120.0

    #: How long the general accounting refusal, which names no limit, holds
    #: a judge before it is taken for a refusal that will not clear.
    JUDGE_POLICY_HOLD_SECONDS = 86400.0
    #: How long a judge's own record may be awaited, after the scheduler
    #: says its job completed, before the run says the record is overdue.
    #: The run waits on after that: see ``_await_judge_records``.
    JUDGE_RECORD_OVERDUE_SECONDS = 3600.0

    @staticmethod
    def _judge_slot_state(slot) -> str:
        """``recorded``, ``refused``, ``withdrawn``, ``handed`` (to the
        scheduler, and not yet known to have landed), or ``waiting`` (never
        handed over)."""
        if not isinstance(slot, dict) or not slot.get("submissionName"):
            return "recorded"
        for state in ("recorded", "refused", "withdrawn"):
            if slot.get(state):
                return state
        return "handed" if slot.get("lastSubmitAt") else "waiting"

    def _judge_fanout_cannot_finish(self, parent: "Job") -> str | None:
        """Why this fan-out can no longer complete whatever is handed over
        now, or None: a judge that is a job ended without success, its
        record is gone, or a judge was refused or withdrawn. A judge
        submitted for such a fan-out would run under a run that is marked
        failed in the same pass, and is not looked at again."""
        withdrawn = None
        for slot in self._judge_slots(parent):
            state, model = self._judge_slot_state(slot), slot.get("model")
            if state == "refused":
                return ("the scheduler refused the judge worker for model "
                        f"'{model}'")
            if state == "withdrawn" and withdrawn is None:
                # Said last: the judge that ended the fan-out is the
                # reason, where there is one, and a judge withdrawn for it
                # carries that reason.
                withdrawn = str(slot.get("withdrawnBecause") or (
                    f"the judge worker for model '{model}' was not "
                    "submitted"))
            if state != "recorded":
                continue
            record = self.get(str(slot.get("jobId")))
            if record is None:
                return (f"the record of judge worker {slot.get('jobId')} "
                        f"for model '{model}' is gone")
            if self._shard_effective(record)[0] in ("failed", "cancelled"):
                return (f"judge worker {record.id} for model '{model}' "
                        "ended without success")
        return withdrawn

    def _judge_slots(self, parent: "Job") -> list[dict]:
        fanout = (parent.requested_resources or {}).get("judgeFanout")
        workers = fanout.get("workers") if isinstance(fanout, dict) else None
        return [slot for slot in workers or [] if isinstance(slot, dict)]

    def _judges_named(self, parent: "Job") -> list["Job"]:
        """The records of the judges this run's record names."""
        records = [self.get(str(slot.get("jobId")))
                   for slot in self._judge_slots(parent)
                   if self._judge_slot_state(slot) == "recorded"]
        return [record for record in records if record is not None]

    def _judges_unsettled(self, parent: "Job") -> list[dict]:
        """The judges that are not yet a job this run's record can stop:
        handed to the scheduler and not known to have landed (there is no
        id to stop them by), or still to be handed over, which the pass may
        be doing at this moment. A run with one of these is never marked
        cancelled by the request itself: the pass that settles them reads
        the cancel, submits nothing more, and stops what landed (an
        independent review of this change, 2026-12-18: a cancel between a
        judge's "no cancel on record" and its hand-over stopped the judges
        already named, marked the run cancelled, and left the next one
        running under it)."""
        return [slot for slot in self._judge_slots(parent)
                if self._judge_slot_state(slot) in ("handed", "waiting")
                and self.get(str(slot.get("jobId"))) is None]

    @staticmethod
    def _judge_slot_name(slot: dict) -> str:
        """What one slot of a run's record is told from the others by: its
        own key, or the job it names where an earlier release wrote it
        with none."""
        return str(slot.get("slot") or slot.get("jobId") or "")

    def _judge_slot_set(self, parent: "Job", key: str, **said) -> dict:
        """Write ``said`` on one slot of the run's record, in one write.

        A cancel the store holds is read first: a record is written with
        the cancel its controller knows of, and one put on record by
        another hand since the last read would be written over."""
        self._cancel_asked(parent)
        rr = dict(parent.requested_resources or {})
        fanout = dict(rr.get("judgeFanout") or {})
        written: dict = {}
        workers = []
        for slot in fanout.get("workers") or []:
            if isinstance(slot, dict) and self._judge_slot_name(slot) == key:
                slot = written = {**slot, **said}
            workers.append(slot)
        fanout["workers"] = workers
        rr["judgeFanout"] = fanout
        parent.requested_resources = rr
        self.store.update(parent)
        return written

    def _earlier_judge_workers(self, parent: "Job",
                               evaluate_run: str) -> list["Job"]:
        """Worker records in the store that name this run and that it does
        not name, oldest first: what a controller of release 0.9.26 or
        earlier left when it stopped before naming its workers."""
        named = {str(slot.get("jobId")) for slot in self._judge_slots(parent)}
        found = []
        for job in self.list():
            rr = job.requested_resources or {}
            if (job.kind != "study-judge-worker" or job.id in named
                    or str(rr.get("parentJob") or "") != parent.id
                    or not isinstance(rr.get("judgeWorker"), dict)
                    or rr.get("resubmitOf")):
                continue
            script = str(rr.get("scriptPath") or "")
            try:
                with open(script, encoding="utf-8") as handle:
                    if evaluate_run not in handle.read():
                        continue
            except OSError:
                continue
            found.append(job)
        return sorted(found, key=lambda job: job.created_at)

    @staticmethod
    def _is_that_judge(job: "Job", slot: dict) -> bool:
        spec = (job.requested_resources or {}).get("judgeWorker") or {}
        return (str(spec.get("model")) == slot["model"]
                and (spec.get("revision") or None) == (slot.get("revision") or None)
                and (spec.get("dtype") or None) == (slot.get("dtype") or None))

    def _judges_need_review(self, parent: "Job", model: str,
                            left: list["Job"]) -> bool:
        """More than one worker of an older controller for one judge: which
        of them holds the judgments cannot be said here, so none is taken,
        none is stopped, and nothing is submitted."""
        named = ", ".join(f"{job.id} ({self._scheduler_job_words(job)}, "
                          f"{job.status})" for job in left)
        parent.status = "failed"
        parent.error = (
            f"judge_review: {len(left)} judge worker jobs were submitted for "
            f"judge model '{model}' of this run before the controller "
            f"stopped: {named}. SteerLab cannot tell which of them holds "
            "this run's judgments, so it named none of them and stopped "
            "none of them. Nothing was submitted. To repair: cancel each "
            "one that should not run (cancel that job by its id), then "
            "judge the awaiting run by hand with the deferred-judgment "
            "flow. The stages that ran are kept")
        parent.finished_at = time.time()
        parent.log(parent.error)
        self.store.update(parent)
        return True

    def _judge_worker_bundle(self, parent: "Job", fanout: dict, slot: dict):
        """The worker's sbatch script, written again as it was when asked
        again: nothing here reaches the scheduler."""
        from .executors import SlurmResources
        rr = parent.requested_resources or {}
        merge_cfg = rr.get("shardMerge") or {}
        name = str(fanout.get("experiment") or "")
        evaluate_run = str(fanout.get("evaluateRun") or "")
        records_dir = str(rr.get("recordsDirectory") or "")
        child_id = str(slot["jobId"])
        model = str(slot["model"])
        python = os.environ.get("STEERLAB_PYTHON") or sys.executable or "python"
        command = [python, "-m", "steerlab_server.cli", "experiment",
                   "judge-worker", name,
                   "--awaiting-run", evaluate_run,
                   "--model", model,
                   "--out", str(slot["artifactPath"]),
                   "--record", os.path.join(records_dir, f"{child_id}.json"),
                   "--root", str(merge_cfg.get("targetRoot") or "")]
        if slot.get("revision"):
            command += ["--revision", str(slot["revision"])]
        if slot.get("dtype"):
            command += ["--dtype", str(slot["dtype"])]
        if merge_cfg.get("device"):
            command += ["--device", str(merge_cfg["device"])]
        resource_fields = {f.name for f in
                           SlurmResources.__dataclass_fields__.values()}
        resources = SlurmResources(**{k: v for k, v in rr.items()
                                      if k in resource_fields})
        return self._slurm().create_bundle(
            str(slot["bundleDirectory"]), command,
            env={"STEERLAB_JOB_ID": child_id}, resources=resources,
            metadata={"kind": "judgeWorker", "experiment": name,
                      "evaluateRun": evaluate_run, "judgeModel": model,
                      "parentJob": parent.id,
                      "recordsDirectory": records_dir})

    def _record_judge_worker(self, parent: "Job", fanout: dict, slot: dict,
                             slurm_id: str, *, adopted: bool = False) -> "Job":
        """Store the worker's record, under its slot's id."""
        rr = parent.requested_resources or {}
        records_dir = str(rr.get("recordsDirectory") or "")
        stamped = dict(rr)
        for drop in ("shardChildren", "shardMerge", "parallelJobs",
                     "continuationJob", "judgeFanout"):
            stamped.pop(drop, None)
        stamped.update({"scriptPath": slot.get("scriptPath"),
                        "recordsDirectory": records_dir,
                        "parentJob": parent.id,
                        "submissionToken": slot.get("submissionName"),
                        "judgeWorker": {"model": slot["model"],
                                        "revision": slot.get("revision"),
                                        "dtype": slot.get("dtype"),
                                        "judges": slot.get("judges"),
                                        "artifactPath": slot["artifactPath"],
                                        "slot": slot["slot"]}})
        how = ("found already submitted, by its submission name, as"
               if adopted else "as")
        return self.record_external(
            "study-judge-worker", status="submitted", executor="slurm",
            executor_job_id=str(slurm_id), job_id=str(slot["jobId"]),
            requested_resources=stamped,
            result={"recordsDirectory": records_dir, "parentJob": parent.id},
            log=(f"judge worker for model '{slot['model']}' (judges "
                 f"{', '.join(str(j) for j in slot.get('judges') or [])}) "
                 f"over awaiting run {fanout.get('evaluateRun')}, {how} "
                 f"Slurm job {slurm_id}"))

    def _settle_judge_slots(self, parent: "Job") -> bool:
        """Finish every judge that is not yet a job named on the run's
        record, one by one and in order. Returns whether anything changed.

        A slot whose record is stored is named. One that was handed to the
        scheduler is looked for there by its name: found, it is taken under
        the slot's id (which its script already writes its record as);
        while the scheduler cannot say, or too soon after the hand-over for
        "no such job" to be final, it waits, and the other judges go ahead.
        Only a slot the scheduler does not have is handed over. A cancel on
        the run's record is read just before each hand-over, after whatever
        the scheduler answered: the slot is then withdrawn."""
        changed = False
        for listed in self._judge_slots(parent):
            key = listed.get("slot")
            slot = next((one for one in self._judge_slots(parent)
                         if one.get("slot") == key), listed)
            state = self._judge_slot_state(slot)
            if state not in ("handed", "waiting"):
                continue
            model = slot.get("model")
            fanout = (parent.requested_resources or {}).get("judgeFanout") or {}
            stored = self.get(str(slot.get("jobId")))
            if stored is not None:
                self._judge_slot_set(parent, key, recorded=True, held=None)
                parent.log(f"judge worker {stored.id} for model '{model}' "
                           f"({self._scheduler_job_words(stored)}) was "
                           "submitted before the controller stopped; it is "
                           "named here now, and nothing was submitted again")
                changed = True
                continue
            if state == "handed":
                where, value = self._locate_attempt(
                    {"childId": slot.get("jobId"),
                     "submissionName": slot.get("submissionName"),
                     "at": slot.get("at"),
                     "lastSubmitAt": slot.get("lastSubmitAt")},
                    parent.created_at)
                if where == "found":
                    worker = self._record_judge_worker(
                        parent, fanout, slot, str(value), adopted=True)
                    self._judge_slot_set(parent, key, recorded=True, held=None)
                    parent.log(f"judge worker {worker.id} for model "
                               f"'{model}' found already submitted, by its "
                               f"submission name, as Slurm job {value}; "
                               "nothing was submitted again")
                    changed = True
                    continue
                if where == "unknown":
                    self._continuation_note(
                        parent, "unconfirmed",
                        f"waiting: the judge worker for model '{model}' may "
                        f"already have been submitted (as "
                        f"{slot.get('submissionName')}), and the scheduler "
                        f"has not yet said whether it was ({value}); "
                        "SteerLab checks again before it submits anything "
                        "for that judge", about=str(key))
                    continue
                if where == "settling":
                    self._continuation_note(
                        parent, "settling",
                        "waiting: the scheduler has no job named "
                        f"{slot.get('submissionName')} yet, but the judge "
                        f"worker for model '{model}' was handed to it too "
                        "recently for that to be final. SteerLab asks "
                        "again, and submits only if the scheduler still has "
                        "no such job "
                        f"{int(self.CONTINUATION_SETTLE_SECONDS // 60)} "
                        "minutes after the hand-over", about=str(key))
                    continue
            if self._cancel_asked(parent):
                self._judge_slot_set(parent, key, withdrawn=True)
                parent.log("a cancel is on record for this run: the judge "
                           f"worker for model '{model}' is not submitted")
                changed = True
                continue
            moot = self._judge_fanout_cannot_finish(parent)
            if moot:
                # Read after whatever the scheduler answered, as the cancel
                # is (a third review of this change, 2026-12-18: a judge
                # whose lost reply turned out to be "never taken", or whose
                # hold cleared, was submitted after another had failed).
                self._judge_slot_set(parent, key, withdrawn=True,
                                     withdrawnBecause=moot)
                parent.log(f"the judge worker for model '{model}' is not "
                           "submitted: this fan-out can no longer complete "
                           f"({moot})")
                changed = True
                continue
            held = slot.get("held") if isinstance(slot.get("held"), dict) else {}
            if time.time() < float(held.get("notBefore") or 0):
                continue
            changed = self._hand_over_judge_worker(parent, fanout, slot) or changed
        return changed

    def _judge_hold(self, slot: dict, kind: str, message: str) -> dict:
        """What a held judge's slot says of the wait. ``since`` and
        ``attempts`` are of this ``kind`` of hold alone: a judge that
        waited a day for the job limit, which it may, has not thereby had
        a day of some other trouble (an independent review of this
        change, 2026-12-18: its first failure of another kind refused
        it)."""
        held = slot.get("held") if isinstance(slot.get("held"), dict) else {}
        kinds = held.get("kinds") if isinstance(held.get("kinds"), dict) else {}
        mine = kinds.get(kind) if isinstance(kinds.get(kind), dict) else {}
        now = time.time()
        mine = {"since": mine.get("since") or now,
                "attempts": int(mine.get("attempts") or 0) + 1}
        # ``kinds`` keeps each kind's first time and count while the judge
        # waits, whatever else is said in between (a reading of this
        # change, 2026-12-19: a change of kind started the day again, so a
        # refusal that never cleared was never a day old).
        return {"kind": kind, **mine, "kinds": {**kinds, kind: mine},
                "lastAttemptAt": now,
                "notBefore": now + self.JUDGE_HOLD_SECONDS,
                "lastRefusal": message[:300]}

    def _judge_held_for(self, slot: dict, kind: str) -> float:
        """Seconds this slot has been held for ``kind``; 0 when it is not."""
        held = slot.get("held") if isinstance(slot.get("held"), dict) else {}
        kinds = held.get("kinds") if isinstance(held.get("kinds"), dict) else {}
        mine = kinds.get(kind) if isinstance(kinds.get(kind), dict) else {}
        if not mine.get("since"):
            return 0.0
        return time.time() - float(mine["since"])

    def _hand_over_judge_worker(self, parent: "Job", fanout: dict,
                                slot: dict) -> bool:
        """sbatch one judge under its slot's name, then store its record and
        name it. That it is being handed over goes on the run's record
        first. Returns whether the slot was settled."""
        from .executors import submit_refusal_kind
        key, model = slot["slot"], slot.get("model")
        try:
            bundle = self._judge_worker_bundle(parent, fanout, slot)
        except Exception as exc:  # noqa: BLE001 - held, or refused
            # Nothing was handed over. What stops a script being written
            # (no room, a directory that does not answer) can pass: the
            # judge is held with a pause, and refused when a day of it has
            # passed. Anything else is a fault in the judge's own settings,
            # which waiting does not mend: it is refused at once. Either
            # used to be tried on every pass, for ever, with a line in the
            # log each time.
            message = f"{type(exc).__name__}: {exc}"
            passes = isinstance(exc, OSError)
            if not passes or (self._judge_held_for(slot, "preparing")
                              >= self.JUDGE_POLICY_HOLD_SECONDS):
                self._judge_slot_set(parent, key, refused=(
                    "its submission could not be prepared: " + message)[:500])
                parent.log("the judge worker for model "
                           f"'{model}' could not be prepared"
                           + (" for a day" if passes else "")
                           + f" ({message[:300]}): it is not submitted")
                return True
            self._judge_slot_set(
                parent, key,
                held=self._judge_hold(slot, "preparing", message))
            self._continuation_note(
                parent, "held",
                f"held: the submission of the judge worker for model "
                f"'{model}' could not be prepared ({message[:200]}). Nothing "
                "was submitted for it; SteerLab tries again after a pause. "
                "Cancel this run to stop waiting", about=str(key))
            return False
        slot = self._judge_slot_set(parent, key, lastSubmitAt=time.time(),
                                    scriptPath=bundle.script_path)
        if self._cancel_asked(parent):
            # Read again with "being handed over" on record: a cancel that
            # came while the judge was prepared is met here.
            self._judge_slot_set(parent, key, withdrawn=True)
            parent.log("a cancel is on record for this run: the judge "
                       f"worker for model '{model}' is not submitted")
            return True
        try:
            slurm_id = self._submit_under_name(
                bundle, str(slot.get("submissionName") or ""))
        except Exception as exc:  # noqa: BLE001 - classified below
            message = str(exc).strip() or type(exc).__name__
            kind = submit_refusal_kind(message)
            answered = getattr(exc, "answered", True) and kind != "retryLater"
            # The general accounting sentence may be the job limit: held,
            # as a shard part is, and refused only when a day of it has
            # passed.
            waits = kind in ("jobLimit", "maintenanceWindow") or (
                kind == "policy" and self._judge_held_for(slot, "policy")
                < self.JUDGE_POLICY_HOLD_SECONDS)
            if answered and waits:
                # Refused outright, so nothing landed, for a reason that
                # frees by itself (jobs leave the queue; the window
                # passes): the judge is held, as a shard part is, and
                # handed over again after a pause.
                self._judge_slot_set(
                    parent, key, lastSubmitAt=None,
                    held=self._judge_hold(slot, str(kind), message))
                self._continuation_note(
                    parent, "held",
                    f"held: the judge worker for model '{model}' was not "
                    "taken ("
                    + {"jobLimit": "the cluster's job limit is reached",
                       "policy": "the cluster's accounting policy refused "
                                 "it, which is most often its job limit"}.get(
                        kind, "its walltime crosses a maintenance window")
                    + f"; the scheduler said: {message[:200]}). Nothing was "
                    "submitted for it; SteerLab asks again when that may "
                    "have cleared. Cancel this run to stop waiting",
                    about=str(key))
                return False
            if answered:
                # A refusal is an answer: nothing landed for this judge,
                # and nothing is submitted for it again.
                self._judge_slot_set(
                    parent, key,
                    refused=f"{type(exc).__name__}: {message}"[:500])
                parent.log("the scheduler refused the judge worker for "
                           f"model '{model}': {message[:300]}")
                return True
            # Unanswered is not "not taken": the slot stays handed over,
            # and is looked for by name before anything is submitted.
            self._continuation_note(
                parent, "unanswered",
                "the scheduler did not answer when the judge worker for "
                f"model '{model}' was submitted ({message[:200]}); the job "
                "may have been taken. SteerLab asks the scheduler for it by "
                "name before it submits anything for that judge, and "
                "submits again only if the scheduler has no such job",
                about=str(key))
            return False
        self._record_judge_worker(parent, fanout, slot, str(slurm_id))
        self._judge_slot_set(parent, key, recorded=True, held=None)
        return True

    def _reconcile_judge_fanout(self, parent: "Job") -> bool:
        """Derive the judge fan-out's state from its worker jobs (resubmit
        chains collapsed exactly like shard children); when EVERY worker
        succeeded, merge their judgment artifacts through
        ``complete_evaluate_judgment`` — which refuses unless every judge ×
        response-pair cell appears exactly once — and submit the FINAL
        pipeline continuation for the remaining stages."""
        changed = False
        if any(self._judge_slot_state(slot) in ("handed", "waiting")
               for slot in self._judge_slots(parent)):
            changed = self._settle_judge_slots(parent)
        rr = parent.requested_resources or {}
        fanout = rr.get("judgeFanout") or {}
        slots = self._judge_slots(parent)
        states = [self._judge_slot_state(slot) for slot in slots]
        workers = [slot for slot, state in zip(slots, states)
                   if state == "recorded"]
        records = [self.get(str(w.get("jobId"))) for w in workers]
        # A cancel on the run's record is carried out on every judge that
        # is named here, by whoever finds the two together.
        if self._stop_outstanding_jobs(
                parent, [record for record in records if record is not None],
                "judge worker"):
            return True
        if parent.status in TERMINAL:
            return changed
        if any(record is None for record in records):
            missing = [str(w.get("jobId")) for w, record
                       in zip(workers, records) if record is None]
            waited_for = [slot for slot, state in zip(slots, states)
                          if state == "handed"]
            if waited_for:
                # The run is not ended over this while a judge may be in
                # the scheduler unnamed: it is looked for first, as below.
                self._continuation_note(
                    parent, "unnamed",
                    f"the record(s) of judge worker job(s) {missing} are "
                    "gone, so this run cannot complete. It is not ended "
                    "yet: the judge worker(s) for "
                    + ", ".join(f"'{slot.get('model')}'" for slot in waited_for)
                    + " were handed to the scheduler and it has not said "
                    "whether it took them. SteerLab asks for each by name "
                    "first", about="lost")
                return changed
            if parent.status != "failed":
                running = [record.id for record in records
                           if record is not None and self._chain_is_live(record)]
                parent.status = "failed"
                parent.error = ("judge fan-out lost track of worker job "
                                f"record(s) {missing} — cannot derive state"
                                + (". Judge worker job(s) "
                                   + ", ".join(running)
                                   + " are still running: cancel this run "
                                   "to stop them" if running else ""))
                parent.finished_at = time.time()
                parent.log(parent.error)
                self.store.update(parent)
                return True
            return False
        effective = [self._shard_effective(record) for record in records]
        live = [record for record in records if self._chain_is_live(record)]
        refused = [slot for slot, state in zip(slots, states)
                   if state == "refused"]
        # Withdrawn for a cancel, or because the fan-out could no longer
        # complete: only the first is a stop somebody asked for.
        moot = [slot for slot, state in zip(slots, states)
                if state == "withdrawn" and slot.get("withdrawnBecause")]
        never = [slot for slot, state in zip(slots, states)
                 if state == "withdrawn" and not slot.get("withdrawnBecause")]
        # A judge handed to the scheduler and not yet known to have landed
        # may be running: it counts as live, and the run is not ended over
        # it. An ended run is never looked at again, so that judge would
        # never be looked for by name, and never stopped (a second review
        # of this change, 2026-12-18).
        unnamed = [slot for slot, state in zip(slots, states)
                   if state == "handed"]
        derived = derive_shard_parent_state(
            [state for state, _ in effective]
            # A judge the scheduler may hold is not finished.
            + ["submitted" for state in states if state in ("handed", "waiting")]
            + ["failed" for _ in refused]
            # Withdrawn because the fan-out could no longer complete: one
            # judge short, whatever the others come to read.
            + ["failed" for _ in moot]
            # A judge that was never submitted ends the fan-out once no
            # judge that was is still running: until then the run is not
            # stopped, and does not read as stopped.
            + ["cancelled" for _ in never if not live and not unnamed])
        if derived in TERMINAL and unnamed:
            self._continuation_note(
                parent, "unnamed",
                f"this run would read {derived}, and does not yet: the "
                "judge worker(s) for "
                + ", ".join(f"'{slot.get('model')}'" for slot in unnamed)
                + " were handed to the scheduler and it has not said "
                "whether it took them. SteerLab asks for each by name "
                "first, so that none is left running under a run nobody "
                "looks at again", about="ending")
            return changed
        if derived == "succeeded":
            if self._await_judge_records(parent, workers, records):
                return True
            fanout = (parent.requested_resources or {}).get("judgeFanout") or {}
            workers = [slot for slot in self._judge_slots(parent)
                       if self._judge_slot_state(slot) == "recorded"]
            records = [self.get(str(slot.get("jobId"))) for slot in workers]
            return self._merge_judge_fanout(parent, fanout, workers, records)
        if derived != parent.status:
            parent.status = derived
            if derived in TERMINAL:
                parent.finished_at = time.time()
                bad = [record.id for record, (state, _)
                       in zip(records, effective)
                       if state in ("failed", "cancelled")]
                said = []
                if bad:
                    said.append(f"judge worker job(s) {', '.join(bad)} ended "
                                "without success")
                for slot in refused:
                    said.append("the scheduler refused the judge worker for "
                                f"model '{slot.get('model')}' "
                                f"({slot.get('refused')})")
                if never:
                    said.append(
                        "the judge worker(s) for "
                        + ", ".join(f"'{slot.get('model')}'" for slot in never)
                        + " were not submitted (a cancel was on record)")
                if moot:
                    said.append(
                        "the judge worker(s) for "
                        + ", ".join(f"'{slot.get('model')}'" for slot in moot)
                        + " were not submitted (the fan-out could no longer "
                        "complete by then)")
                if derived == "cancelled" and self._cancel_asked(parent):
                    # The stop a person asked for, carried out: not an error.
                    parent.log("cancelled: " + "; ".join(said)
                               + ". Finished workers' judgment artifacts "
                               "and the stages that ran are kept")
                    self.store.update(parent)
                    return True
                parent.error = (
                    "; ".join(said) + " — the judge fan-out cannot complete; "
                    "finished workers' judgment artifacts are intact"
                    + (". Judge worker job(s) "
                       + ", ".join(record.id for record in live)
                       + " are still running: cancel this run to stop them"
                       if live else "") if said else parent.error)
                parent.log(f"judge fan-out {derived}"
                           + (f": {parent.error}" if parent.error else ""))
            elif derived == "checkpointed":
                parent.log("one or more judge workers checkpointed "
                           "(resumable) — Resume on this parent resumes "
                           "them")
            else:
                parent.log(f"judge workers → {derived}")
            self.store.update(parent)
            return True
        return changed

    def _judge_succeeded_link(self, record: "Job") -> "Job | None":
        """The job of a worker's resubmit chain that succeeded."""
        seen: set[str] = set()
        current: Job | None = record
        while current is not None and current.id not in seen:
            seen.add(current.id)
            if current.status == "succeeded":
                return current
            following = (current.result or {}).get("resubmittedAs")
            current = self.get(str(following)) if following else None
        return None

    @staticmethod
    def _judge_own_record(link: "Job | None") -> dict | None:
        """What the worker's own process recorded when it ended, as folded
        onto its job, or None while no such record has been read. A job the
        scheduler alone has called done carries what it was submitted with,
        and nothing the worker wrote."""
        result = (link.result or {}) if link is not None else {}
        for said in (result, result.get("result")):
            if isinstance(said, dict) and any(
                    key in said for key in ("artifactSha256", "judgments",
                                            "judgeModel")):
                return said
        return None

    @staticmethod
    def _judge_digest_is_owed(slot: dict) -> bool:
        """Whether a record of this slot's worker that names NO digest is
        refused: every worker this release submits records the digest of
        what it wrote, so one that names none is not its record. A slot
        release 0.9.26 or earlier wrote, and a worker that release
        submitted and this one found and named (``adopted``), is not held
        to that. Its worker recorded a digest too, and its record is
        waited for and read like any other (``_await_judge_records``):
        only a record that ARRIVED and names none is taken without one.
        (Until 2026-12-19 these slots were merged without waiting for the
        record or reading it, on the false ground that their workers
        recorded no digest; a second independent review.)"""
        return bool(slot.get("submissionName")) and not slot.get("adopted")

    @staticmethod
    def _judge_records_place(record: "Job") -> str:
        """The directory a worker's own record is written to, as its job
        says, or "" where the job names none."""
        return str((record.requested_resources or {}).get("recordsDirectory")
                   or (record.result or {}).get("recordsDirectory") or "")

    @staticmethod
    def _judge_record_is_there(path: str, job_id: str) -> bool:
        """Whether a whole record of the job ``job_id`` that says the
        worker succeeded is at ``path`` AND carries no result of the
        worker's: it arrived, and names no digest. A file that is not
        there, is cut short, or is another job's has not arrived.

        One that carries the worker's result has arrived and is not this:
        it names what the worker wrote, and is to be folded onto the job
        and read there. The answer comes from one reading of the file, so
        a record that lands after the controller looked for it is never
        taken for one that names nothing (a second independent review,
        2026-12-19: the record was absent when it was folded and whole
        when this asked, and changed judgments were merged without the
        digest the record on disk named)."""
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError, RecursionError):
            return False
        if not (isinstance(data, dict) and data.get("status") == "succeeded"
                and str(data.get("id") or data.get("jobID") or "") == job_id):
            return False
        result = data.get("result")
        result = result if isinstance(result, dict) else {}
        # As `_judge_own_record` reads a record once it is folded.
        return not any(
            isinstance(said, dict) and any(
                key in said for key in ("artifactSha256", "judgments",
                                        "judgeModel"))
            for said in (result, result.get("result")))

    def _await_judge_records(self, parent: "Job", workers: list[dict],
                             records: list["Job"]) -> bool:
        """Whether the merge still waits for a worker's own record.

        Every judge is done by the scheduler's word here. That word is the
        scheduler's alone: the worker's own record, which names the digest
        of the judgments it wrote, is what the merge holds its file to, and
        it is read from a file that can be shown late, or be lost (a fourth
        review of the controller, 2026-12-19, D4: with no record to read,
        the file was merged as it stood, changed verdicts included).

        So the record is read again, on every pass and by every controller,
        and until it is there nothing is merged and nothing is submitted.
        The slot says since when and where the record should be; the log
        says it once, and once more when ``JUDGE_RECORD_OVERDUE_SECONDS``
        have passed, with what a person can do. The run is not failed over
        it: the judgments are written, and a record that comes merges them.
        """
        now = time.time()
        waiting: list[tuple[dict, str, bool]] = []
        for slot, record in zip(workers, records):
            # Every slot, whichever release wrote it: an earlier release's
            # worker recorded its digest too.
            link = self._judge_succeeded_link(record)
            where = self._judge_records_place(record)
            # The record is written under the id the script was made for,
            # whichever link of the chain ran it.
            path = os.path.join(where, f"{record.id}.json") if where else ""
            if self._judge_own_record(link) is None and where:
                self.reconcile(where, only={f"{record.id}.json"})
                link = self._judge_succeeded_link(record)
                if link is None:
                    # What was read says the worker did not succeed: the
                    # next pass derives the run's state from that.
                    return True
            there = False
            if self._judge_own_record(link) is None:
                owed = self._judge_digest_is_owed(slot)
                there = bool(path) and self._judge_record_is_there(path, record.id)
                # Nothing more is to come for a slot an earlier release
                # wrote whose record arrived and carries nothing of the
                # worker's, or whose job names no directory a record is
                # written to: the merge takes its judgments without a
                # digest, and says which and why. A worker of this release
                # always has a place and always records a digest.
                if owed or not (there or not where):
                    waiting.append((slot, path, there))
                    continue
            if slot.get("awaitingRecord"):
                self._judge_slot_set(parent, self._judge_slot_name(slot),
                                     awaitingRecord=None)
        if not waiting:
            return False
        if self._cancel_asked(parent):
            # Every judge has ended, so there is no job to stop, and the
            # merge that would have read the cancel is not reached.
            parent.status = "cancelled"
            parent.finished_at = now
            parent.log("cancelled: a cancel is on record, and the judgments "
                       "were not merged (the own record of a judge worker "
                       "had not been read). The judgment artifacts and the "
                       "stages that ran are kept")
            self.store.update(parent)
            return True
        overdue = []
        for slot, path, there in waiting:
            was = slot.get("awaitingRecord")
            was = was if isinstance(was, dict) else {}
            since = float(was.get("since") or now)
            late = now - since >= self.JUDGE_RECORD_OVERDUE_SECONDS
            if late:
                overdue.append((slot, path, there))
            said = {"since": since, "recordPath": path, "overdue": late,
                    **({"present": True} if there else {})}
            if said != was:
                self._judge_slot_set(parent, self._judge_slot_name(slot),
                                     awaitingRecord=said)

        def one(slot, path, there, *, late=False) -> str:
            who = f"{slot.get('jobId')} for model '{slot.get('model')}'"
            if there:
                # The words are about what is so: the file is at its path,
                # and what it lacks is the worker's result (a second
                # independent review, 2026-12-19: it was said to be
                # unreadable, and to be put back where it already was).
                return (f"the record of {who} is there ({path}) and "
                        "carries no result of the worker's, so it names no "
                        "digest")
            return (f"the own record of {who} has not been at {path}" if late
                    else f"the own record of {who} cannot be read yet ({path})")

        absent = [entry for entry in waiting if not entry[2]]
        present = [entry for entry in waiting if entry[2]]
        if overdue:
            hours = self.JUDGE_RECORD_OVERDUE_SECONDS / 3600.0
            self._continuation_note(
                parent, "record-overdue",
                "overdue: the scheduler says every judge worker completed, "
                f"and for more than {hours:g} hour(s) "
                + "; ".join(one(*entry, late=True) for entry in overdue)
                + ". That record names the digest of the judgments the "
                "worker wrote, and the judgments are not merged without "
                "it. They are intact, and this run stays as it is and "
                "keeps looking: if the worker's own record is put where "
                "it belongs, the run goes on by itself, and to end the "
                "run instead, cancel it", about="judge-records")
        else:
            self._continuation_note(
                parent,
                "record-awaited" if absent else "record-says-nothing",
                "waiting: the scheduler says every judge worker completed, "
                "and " + "; ".join(one(*entry) for entry in waiting) + ". "
                "That record names the digest of the judgments the worker "
                "wrote; the judgments are merged once "
                + ("it is here" if not present else
                   "the worker's own record, with its result, is at that "
                   "path") + ", and not before. Nothing is submitted again "
                "meanwhile", about="judge-records")
        return True

    def _judge_worker_said(self, fanout: dict, slot: dict,
                           record: "Job") -> dict:
        """What a worker's records say its artifact is: whose it is, what it
        was asked to judge, and the digest the worker itself recorded for
        the bytes it wrote (on the succeeded link of its resubmit chain)."""
        own = self._judge_own_record(self._judge_succeeded_link(record)) or {}
        digest = own.get("artifactSha256")
        # A slot of this release says how its judge was resolved. One an
        # earlier release wrote names the job, the model, and the output
        # alone: the worker's own record says the rest, and what neither
        # says is left out, so it is not held against the artifact.
        spec = (record.requested_resources or {}).get("judgeWorker")
        source = slot if slot.get("submissionName") else (
            spec if isinstance(spec, dict) else {})
        return {"jobId": record.id, "model": slot.get("model"),
                **{key: source.get(key) for key in ("revision", "dtype", "judges")
                   if key in source},
                "experiment": fanout.get("experiment"),
                "evaluateRun": fanout.get("evaluateRun"),
                "artifactSha256": digest}

    def _merge_judge_fanout(self, parent: "Job", fanout: dict,
                            workers: list[dict],
                            records: list["Job"]) -> bool:
        from ..experiment import tasks as tasks_mod
        rr = parent.requested_resources or {}
        merge_cfg = rr.get("shardMerge") or {}
        name = str(fanout.get("experiment") or "")
        evaluate_run = str(fanout.get("evaluateRun") or "")
        target = str(merge_cfg.get("targetRoot") or "")
        parent.log(f"all {len(workers)} judge worker(s) succeeded — merging "
                   "judgment artifacts")
        try:
            rows: list[dict] = []
            undigested: list[str] = []
            no_place: list[str] = []
            for worker, record in zip(workers, records):
                # Held to its worker before a row of it is taken: the model
                # and judges it was written for, the run and packets it
                # judged, and the digest its worker recorded.
                said = self._judge_worker_said(fanout, worker, record)
                if not said.get("artifactSha256"):
                    if self._judge_digest_is_owed(worker):
                        raise ValueError(
                            f"the record of judge worker {record.id} (judge "
                            f"model '{worker.get('model')}') names no digest "
                            "for the judgments it wrote, and a worker of "
                            "this release always records one: its file "
                            "cannot be held to it")
                    undigested.append(record.id)
                    if not self._judge_records_place(record):
                        no_place.append(record.id)
                artifact = tasks_mod.read_judge_worker_artifact(
                    str(worker.get("artifactPath")),
                    expected_packets_sha=fanout.get("packetsSha256"),
                    worker=said)
                rows.extend(artifact.get("rows") or [])
            if undigested:
                # Said, not passed over: these judgments were checked for
                # whose they are and what they judged, and not for their
                # bytes, because their workers recorded no digest.
                arrived = [one for one in undigested if one not in no_place]
                parent.log(
                    "judgments merged without a digest to hold them to "
                    "(the model, the judges, the run, and the packets each "
                    "file names were checked): "
                    + "; ".join(part for part in (
                        ("the own record of judge worker(s) "
                         + ", ".join(arrived) + ", which an earlier "
                         "release submitted, is there and names no digest "
                         "of the judgments the worker wrote") if arrived
                        else "",
                        ("the job of judge worker(s) " + ", ".join(no_place)
                         + ", which an earlier release submitted, names no "
                         "directory a worker's own record is written to, so "
                         "there is no record to wait for") if no_place
                        else "") if part))
            completion_dir = tasks_mod.complete_evaluate_judgment(
                name, evaluate_run, rows, root=target, log=parent.log)
            # Mark the pipeline ledger's evaluate stage completed so the
            # final continuation resumes straight into the remaining
            # CPU-only stages without reloading the model.
            pipeline_dir = ((parent.result or {}).get("pipelineDirectory")
                            or "")
            if pipeline_dir:
                self._mark_pipeline_evaluate_completed(
                    pipeline_dir, completion_dir, log=parent.log)
            new_rr = dict(parent.requested_resources or {})
            new_rr["judgeFanout"] = {
                **fanout, "merged": True, "completionRun": completion_dir,
                **({"mergedWithoutWorkerDigest": undigested}
                   if undigested else {})}
            parent.requested_resources = new_rr
            # The merge above is its own record: asked again after a stop, it
            # returns the judged run it already wrote, and the ledger is
            # folded once. The submission is at most once by its attempt,
            # stored with ``merged`` in one write.
            parent.log(f"judge merge complete → {completion_dir}")
            # A last continuation an older controller submitted and never
            # linked: linked with ``merged`` in one write, or the run is
            # stopped for a person. Never the earlier continuation, which
            # stopped at the judging step.
            if self._adopt_earlier_continuation(
                    parent, self.CONTINUATION_AFTER_JUDGING,
                    pipeline_dir=pipeline_dir):
                return True
            continuation = self._submit_pipeline_continuation(
                parent, pipeline_dir, name, merge_cfg,
                bundle_subdir=self.CONTINUATION_AFTER_JUDGING,
                log_line=(f"post-judging continuation of {parent.id}: "
                          "remaining pipeline stage(s) after the judge "
                          "merge"))
            parent.log(f"final pipeline continuation submitted as "
                       f"{continuation.id} (Slurm "
                       f"{continuation.executor_job_id})")
            return True
        except ContinuationUnconfirmed:
            # Said on the record where it was raised; the job waits.
            return True
        except ContinuationWithdrawn:
            # A cancel was on record: nothing was submitted, and the run is
            # cancelled, as its log says.
            return True
        except Exception as exc:  # noqa: BLE001 - surfaced on the parent
            parent.status = "failed"
            parent.error = (f"judge fan-out merge refused: "
                            f"{type(exc).__name__}: {exc} — worker judgment "
                            "artifacts are intact under the submission "
                            "directory")
            parent.finished_at = time.time()
            parent.log(parent.error)
            self.store.update(parent)
            return True

    @staticmethod
    def _mark_pipeline_evaluate_completed(pipeline_dir: str,
                                          completion_dir: str, log) -> None:
        """Fold the judge merge's completion run into the pipeline ledger:
        evaluate → completed. Best-effort — the pipeline's own resume also
        adopts a completed judgment run, so a failed write only costs one
        redundant model-free adoption pass."""
        from ..experiment.pipeline_ledger import workspace_reference
        path = os.path.join(pipeline_dir, "pipeline.json")
        try:
            with open(path, encoding="utf-8") as handle:
                ledger = json.load(handle)
            stage = (ledger.get("stageResults") or {}).get("evaluate") or {}
            if stage.get("status") == "awaitingJudgment":
                # Relative to the workspace, as the chain writes its own
                # references: the ledger travels in the chain's bundles.
                ledger["stageResults"]["evaluate"] = {
                    "status": "completed",
                    "runDirectory": workspace_reference(completion_dir,
                                                        pipeline_dir),
                    "judgedVia": "judgeWorkerFanout"}
                tmp = path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as handle:
                    json.dump(ledger, handle, indent=2, sort_keys=True)
                os.replace(tmp, path)
        except (OSError, ValueError) as exc:
            log(f"could not fold the judge merge into the pipeline ledger "
                f"({exc}) — the continuation adopts the completed judgment "
                "run itself")

    def _reconcile_shard_parents(self) -> int:
        """Derive every sharded parent's state from its shard children; when
        every shard has succeeded, run the merge (completeness-refusing) and,
        for a run-first pipeline, submit the continuation job. Returns the
        number of parents whose state changed."""
        changed = self._apply_merge_acceptance_requests()
        changed += self._apply_evidence_check_requests()
        self._sweep_merge_staging_once()
        # "pending" parents are still ATTACHING their shard children (the
        # fan-out submit loop creates the parent first, finding 3) — deriving
        # state from a partial child list would try to merge a half-submitted
        # fan-out. The submit loop flips them to submitted/failed itself; a
        # crash mid-loop is swept at restart (_sweep_orphans).
        parents = [j for j in self.list()
                   if j.status not in TERMINAL and j.status != "pending"
                   and (j.requested_resources or {}).get("shardChildren")]
        for parent in parents:
            try:
                if self._reconcile_one_shard_parent(parent):
                    changed += 1
            except Exception as exc:  # noqa: BLE001 - one parent must not kill the loop
                parent.log(f"shard reconcile error: {type(exc).__name__}: {exc}")
        changed += self._repair_half_merged_parents()
        changed += self._retry_unwritten_evidence()
        # Last, so that a record the repair or a retry above still owed a
        # decision has had it, and is noted as that decision notes it.
        if self._ask_about_records_in_doubt():
            changed += self._apply_evidence_check_requests()
        return changed

    def _sweep_merge_staging_once(self) -> None:
        """Once per process per target root: clear the residue of merges whose
        controller died mid-assembly (hidden staging directories and empty
        name reservations under ``runs/``). Loud on stderr, never a
        monitor-health error — this is housekeeping, not a fault."""
        from ..experiment import sharding
        roots: set[str] = set()
        for job in self.list():
            rr = job.requested_resources or {}
            if not rr.get("shardChildren"):
                continue
            root = (rr.get("shardMerge") or {}).get("targetRoot")
            if isinstance(root, str) and root:
                roots.add(root)
        for root in sorted(roots - self._staging_swept):
            self._staging_swept.add(root)
            try:
                sharding.sweep_stale_merge_staging(
                    root, log=lambda message: print(f"[jobs] {message}",
                                                    file=sys.stderr, flush=True))
            except Exception as exc:  # noqa: BLE001 - housekeeping never kills the tick
                print(f"[jobs] merge-staging sweep failed for {root}: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    def _repair_half_merged_parents(self) -> int:
        """Finish merged parents whose run directory exists WITHOUT its
        ``report.json``.

        Such a directory is half-written: the merge that produced it died
        between the record stream and the report (before 2026-09-05 the merge
        wrote straight into the final directory, and a ``cluster controller
        stop`` is a bare ``scancel`` — SIGTERM with no handler), or the
        report was lost afterwards. Whatever the parent record says, the
        directory is what the app and the Mac's import read, and a run with
        records and no report is exactly what every reader took for a
        finished run on 2026-09-05. The state derivation above only looks at
        NON-terminal parents, so a parent already stamped ``succeeded`` was
        never examined again — this pass is the one that looks.

        The repair only ADDS the missing files (the run directory stays
        immutable) and refuses, failing the parent loudly, when the directory
        cannot be completed in place: its records, or any other file a merge
        writes, are not what the shard partials rebuild. A directory that
        HAS its report is not opened: the report is the last file a merge or
        a repair puts in. Each terminal parent is examined once
        per process — a stat per tick per historical parent would be wasted
        Lustre metadata traffic.

        Two kinds of directory that have their report ARE opened.

        One, once ever: the run of a parent whose record carries a finished
        repair (``result.mergeRepaired``) and no note that its archive was
        compared with it since (``mergeRepaired.evidenceChecked``). A repair
        of an earlier release could give a run its report without its
        weights and leave the record naming an archive made before. The
        note is on the record, so no later start checks again, and no run
        without a repair on record is ever opened for this (external review
        2026-12-18, R3).

        Two: the run of a parent whose record carries a repair that never
        finished (a ``mergeRepaired`` with no ``repairedAt``). The repair
        goes on record BEFORE it can add the report, and the report is the
        last file it adds, so such a report is whatever that repair had
        written when it stopped: all of it, or the first bytes of a copy on
        a filesystem that refuses hard links. It certifies nothing until
        the run, report included, has been held to its parts (external
        review 2026-12-18, C3). Returns the number of parents changed."""
        from ..experiment import evidence_readiness
        from ..experiment import resume as resume_mod
        repaired = 0
        for parent in self.list():
            rr = parent.requested_resources or {}
            if parent.status != "succeeded" or not rr.get("shardChildren"):
                continue
            if parent.id in self._merge_verified or rr.get("judgeFanout"):
                # A judge fan-out parent's runDirectory is the judged
                # pipeline, whose completion is the continuation's story.
                continue
            merge_cfg = rr.get("shardMerge") or {}
            result = parent.result or {}
            said = evidence_readiness.of(result)
            if isinstance(said, dict) and said.get(
                    "state") == evidence_readiness.RETRYING:
                # The run was finished; only its archive is owed, and that
                # is tried again by `_retry_unwritten_evidence`.
                continue
            # The merged RUN: for a run-first pipeline the parent's
            # runDirectory is the pipeline directory; the merge's own output
            # is mergedRunDirectory.
            merged = (result.get("mergedRunDirectory")
                      if merge_cfg.get("verb") == "pipeline"
                      else result.get("runDirectory"))
            if not isinstance(merged, str) or not merged or not os.path.isdir(merged):
                self._merge_verified.add(parent.id)
                continue
            stamp = result.get("mergeRepaired")
            unfinished = (isinstance(stamp, dict) and "repairedAt" not in stamp
                          and not isinstance(stamp.get("evidenceChecked"), dict))
            has_report = resume_mod.is_complete(merged) and not unfinished
            if has_report:
                if not isinstance(stamp, dict) or isinstance(
                        stamp.get("evidenceChecked"), dict):
                    self._merge_verified.add(parent.id)
                    continue
                # Looked at once per process whatever happens below; once
                # ever when the check can be finished and put on record.
                self._merge_verified.add(parent.id)
            try:
                if self._complete_half_merged_parent(
                        parent, merged, merge_cfg, has_report=has_report,
                        resumed=unfinished and resume_mod.is_complete(merged)):
                    repaired += 1
            except Exception as exc:  # noqa: BLE001 - one parent must not kill the loop
                parent.log(f"half-merged parent repair error: "
                           f"{type(exc).__name__}: {exc}")
        return repaired

    def _complete_half_merged_parent(self, parent: "Job", merged: str,
                                     merge_cfg: dict, *,
                                     has_report: bool = False,
                                     resumed: bool = False) -> bool:
        """One merged run to finish from its shard partials
        (``sharding.complete_merged_run``): everything a merge writes is
        rebuilt, what the run lacks is added, and what was added goes on
        record; or the parent is failed with the refusal's own words.

        The completion adds the report last and refuses a directory that
        holds anything its shards contradict: a run that lost its weights
        with its report is given both or is not marked finished (external
        review 2026-12-18, F3).

        The archive the record names is then held to the finished run
        (``_settle_repaired_evidence``), and what that shows goes on the
        record as its evidence readiness. The repair itself goes on record
        BEFORE the completion can add the report, so a controller that
        stops in between leaves a run that is still checked (external
        review 2026-12-18, R3).

        ``has_report``: the one-time check of a run an earlier repair
        marked finished. It is completed and compared like any other, but a
        run that has been recorded succeeded since then is not failed by a
        check that cannot confirm it: the record says its evidence is
        unconfirmed, which files, and what a person does.

        ``resumed``: the run has a report that an unfinished repair wrote.
        It is opened, report and all, and held to its parts exactly as a
        run without a report is; one that is not what they rebuild fails
        the parent, as a run that could not be given its report does. A
        partly written report is never taken for a finished run."""
        from ..experiment import evidence_readiness, sharding
        rr = parent.requested_resources or {}
        children = [self.get(str(cid)) for cid in rr.get("shardChildren") or []]
        effective = [self._shard_effective(child) if child is not None
                     else (None, None) for child in children]
        # What was verified of the run, where its evidence was decided
        # before (an account that is of an archive): the completion adds
        # nothing that is not that.
        before_repair = (parent.result or {}).get("mergeRepaired")
        packaged_now = self._packaged_directory(
            parent.result or {}, merged, merge_cfg)
        account = (self._evidence_baseline(packaged_now)
                   if merge_cfg.get("packageEvidence", True) else None)
        decided = account is not None and bool(account.bundle_path)
        verified, _lost, taken_with = (self._verified_files_of(
            self._evidence_place(parent.result or {})[0] or {},
            packaged_now, merged) if decided else ({}, {}, None))
        cannot = None
        if any(child is None for child in children):
            cannot = "shard job record(s) are missing"
        elif not all(state == "succeeded" and run_dir
                     for state, run_dir in effective):
            cannot = ("not every shard child is succeeded with a run "
                      "directory")
        elif has_report and not all(os.path.isdir(str(run_dir))
                                    for _, run_dir in effective):
            cannot = "a shard partial is no longer on this server"
        if cannot is not None:
            self._merge_verified.add(parent.id)
            if has_report:
                # Nothing to rebuild from, so the run cannot be held to its
                # parts, and the record says so, once. Its archive can
                # still be held to the run as it stands: that needs only
                # the two of them.
                parent.log(f"merged run {merged} was repaired earlier; it "
                           f"cannot be rebuilt from its parts ({cannot}), "
                           "so the run is taken as it stands, and the "
                           "archive its record names is compared with it")
                result = dict(parent.result or {})
                outcome = self._settle_repaired_evidence(
                    parent, merged, merge_cfg, result)
                stamp = {**(result.get("mergeRepaired") or {}),
                         "runNotRebuilt": cannot}
                if outcome != "retrying":
                    stamp["evidenceChecked"] = {
                        "at": time.time(), "outcome": outcome,
                        "runNotRebuilt": cannot}
                result["mergeRepaired"] = stamp
                parent.result = result
                self.store.update(parent)
                return True
            parent.log(f"merged run {merged} has no report.json"
                       + (" that a finished repair wrote" if resumed else "")
                       + f", but {cannot} — it cannot be rebuilt"
                       + ("" if "missing" in cannot else " from the partials"))
            return False
        if has_report:
            parent.log(f"merged run {merged} was repaired earlier, and its "
                       "archive has not been compared with it since: "
                       "checking the run against the shard partials, and "
                       "the archive against the run (once)")
        elif resumed:
            parent.log(f"a repair of merged run {merged} stopped before it "
                       "was recorded finished, and left a report.json: "
                       "that report certifies nothing until the run, the "
                       "report included, is held to its shard partials")
        else:
            parent.log(f"merged run {merged} has its records but no "
                       "report.json — "
                       + ("its evidence was decided before, so the run "
                          "lost it; putting back from the shard partials "
                          "what they prove and was verified" if decided else
                          "an interrupted merge left it half-written; "
                          "finishing it from the shard partials")
                       + " (adding only the missing files)")
            # On record before the report can be added: the report marks
            # the run finished, and a finished run is opened again only for
            # a repair its record carries.
            pending = dict(parent.result or {})
            pending["mergeRepaired"] = {"runDirectory": merged,
                                        "startedAt": time.time()}
            parent.result = pending
            self.store.update(parent)
        proved: set = set()
        try:
            added = sharding.complete_merged_run(
                str(merge_cfg.get("experiment") or ""), merged,
                [str(run_dir) for _, run_dir in effective],
                root=str(merge_cfg.get("targetRoot") or ""),
                shard_job_ids=[child.id for child in children],
                log=parent.log, even_if_complete=has_report or resumed,
                proved=proved, expected=verified or None, only=taken_with)
        except sharding.ShardMergeError as exc:
            self._merge_verified.add(parent.id)
            if decided and ((not has_report and not resumed)
                            or isinstance(exc, sharding.NotAsVerified)):
                # The run's evidence was decided before: it was finished,
                # and an archive was verified as its evidence. That it
                # lacks its report now, or a file the parts rebuild
                # otherwise than it was verified (a person took the run
                # as it stood), is a run that lost verified files, and
                # not a merge that never completed. Nothing was added,
                # the parent is not failed, and the decision says what
                # the directory lost beside the archive that holds it.
                # (Until 2026-12-19 the shards' copy of an accepted file
                # was put into the run and a new archive superseded the
                # accepted one, or the parent was failed; an independent
                # review.) A report an unfinished repair left is another
                # matter: it certifies nothing until it is held to the
                # parts, and one they contradict fails the parent as it
                # always did.
                restored = dict(parent.result or {})
                if before_repair is None:
                    restored.pop("mergeRepaired", None)
                else:
                    restored["mergeRepaired"] = before_repair
                parent.result = restored
                self.store.update(parent)
                parent.log(f"merged run {merged} was verified before and "
                           f"is not completed from its parts ({exc}): "
                           "nothing was added to it, and its evidence is "
                           "decided against what was verified")
                self._settle_evidence(parent)
                return True
            if has_report:
                from ..experiment import bundles as bundles_mod
                result = dict(parent.result or {})
                reference = evidence_readiness.last_named(result)
                packaged = self._packaged_directory(result, merged, merge_cfg)
                # The archive is compared with the run all the same, and
                # what that shows is said with the rest. No corrected
                # archive is made of a run that is not confirmed.
                beside: list[tuple[str | None, str]] = []
                if reference is not None:
                    try:
                        beside = bundles_mod.evidence_archive_differences(
                            str(reference["bundlePath"]), merged,
                            expected_sha256=reference.get("bundleSha256"))
                    except Exception as compare_exc:  # noqa: BLE001
                        beside = [(None,
                                   "the archive could not be compared with "
                                   f"the run ({type(compare_exc).__name__}: "
                                   f"{compare_exc})")]
                said = self._say_parts_contradict(
                    result, packaged, merged, exc,
                    [str(run_dir) for _, run_dir in effective], beside)
                result["mergeRepaired"] = {
                    **(result.get("mergeRepaired") or {}),
                    "evidenceChecked": {"at": time.time(),
                                        "outcome": "notConfirmed"}}
                result.pop("evidenceIncomplete", None)
                parent.result = result
                parent.log(
                    f"the evidence of merged run {merged} could not be "
                    f"confirmed: {exc}. The run was recorded succeeded by an "
                    "earlier repair and stays so; nothing in it was changed, "
                    "and no archive of it is offered as its evidence. To "
                    f"repair: {said['repair']['message']} "
                    f"({said['repair']['command']})")
                self.store.update(parent)
                return True
            # The parent said succeeded over a run that never got its report
            # and cannot be given one. That is a failed contract, reported as
            # one (the evidence_missing precedent), with the recovery named.
            parent.status = "failed"
            parent.error = (
                f"merge_incomplete: {exc}. This parent was stamped succeeded "
                f"although its merged run {merged} "
                + ("holds a report.json that an interrupted repair left, "
                   "and that is not the run's report" if resumed
                   else "never received its report.json")
                + "; the shard partials are intact — resubmit the "
                "same study bundle to fan out and merge again, or merge the "
                "partials by hand")
            parent.finished_at = time.time()
            parent.log(parent.error)
            self.store.update(parent)
            return True
        result = dict(parent.result or {})
        stamp = dict(result.get("mergeRepaired") or {})
        checked: dict = {"at": time.time()}
        if has_report:
            # The earlier repair's own note is kept as it was written.
            checked["added"] = added
        else:
            stamp.update({"runDirectory": merged, "added": added,
                          "repairedAt": time.time()})
            if resumed:
                # What the interrupted pass had added is not known here.
                stamp["resumedAfterInterruption"] = True
        # The run is finished and recorded so BEFORE its archive is settled:
        # a controller that stops while packaging leaves a finished repair,
        # whose archive the next one still compares (no ``evidenceChecked``).
        result["mergeRepaired"] = stamp
        parent.result = result
        self.store.update(parent)
        result = dict(result)
        stamp = dict(stamp)
        # What the parts just proved of the run goes on record, outside the
        # run, before its archive is attempted: a write that fails now is
        # tried again against this, not against whatever the directory
        # holds then (a fourth review of the controller, 2026-12-19, D2).
        self._establish_from_parts(
            self._packaged_directory(result, merged, merge_cfg), merged,
            proved=proved, place=self._evidence_place(result)[0])
        checked["outcome"] = self._settle_repaired_evidence(
            parent, merged, merge_cfg, result)
        if checked["outcome"] != "retrying":
            # A failure that can pass is not noted as checked: it is tried
            # again (`_retry_unwritten_evidence`), and noted when it ends.
            stamp["evidenceChecked"] = checked
        result["mergeRepaired"] = stamp
        parent.result = result
        parent.log(("checked the earlier repair of" if has_report
                    else "half-merged parent repaired:") + " "
                   + (f"{merged}: " if has_report else "")
                   + f"added {', '.join(added) or 'nothing (already complete)'}"
                   + ("" if has_report else f" to {merged}"))
        self.store.update(parent)
        self._merge_verified.add(parent.id)
        return True

    # --- evidence readiness (external review 2026-12-18, C2 to C4) -------------
    #
    # How a run ended and whether a verified archive of it is ready are two
    # facts (``experiment.evidence_readiness``). Everything below writes the
    # second, through one decision: the archive a record names is kept when
    # it holds the run; otherwise the run's verified archive is published
    # by the one rule (``experiment.evidence_publication``), which reuses
    # one that is there and never replaces any; and when there is none, the
    # record stops naming an archive and says why.

    #: How long after a failed attempt to write a run's archive the next
    #: one waits, attempt by attempt; the last value repeats. A controller
    #: that starts tries once at once, whatever the record says.
    EVIDENCE_RETRY_DELAYS = (60.0, 300.0, 900.0, 3600.0)

    #: How long a decision inside the controller's pass waits for another
    #: publisher of the same run that is alive on this machine
    #: (``evidence_publication.publish``). The pass holds the merge lock
    #: while it waits, so this is seconds: enough for a request that is
    #: linking the same archive, and not the minutes a copy can take.
    PUBLICATION_PATIENCE_IN_A_PASS = 10.0

    #: How many passes try a check another process asked for before its
    #: request is dropped, with a note.
    EVIDENCE_CHECK_ATTEMPTS = 5

    #: What a researcher is told wherever a corrected archive is reported.
    CORRECTED_ARCHIVE_ADVICE = (
        "A workspace that already imported the superseded archive keeps "
        "that import, and the corrected archive is not imported over it. To "
        "verify the corrected archive, import it into a new workspace of "
        "its own (`steerlab-cli --workspace <new-directory> remote import "
        "<path> --sha256 <digest>`), then compare the two workspaces' "
        "custody receipts for the run (`steerlab-cli --workspace "
        "<directory> data custody <run-id>`): the files named in the "
        "reasons differ, and every other file carries the same hash. "
        "docs/EVIDENCE-CUSTODY.md, \"Verifying a corrected archive beside "
        "an earlier import\", has the steps")

    @staticmethod
    def _packaged_directory(result: dict, merged: str, merge_cfg: dict) -> str:
        """The directory a split run's archive is OF: the pipeline's, for a
        pipeline (its archive holds every stage); else the merged run."""
        if merge_cfg.get("verb") == "pipeline":
            return str(result.get("pipelineDirectory")
                       or result.get("runDirectory") or merged)
        return merged

    @staticmethod
    def _within(packaged: str, run_directory: str) -> str:
        """The prefix that makes a file of ``run_directory`` a path relative
        to ``packaged``: empty for the run itself, ``../<run>/`` for another
        run of a pipeline."""
        if os.path.realpath(packaged) == os.path.realpath(run_directory):
            return ""
        return f"../{os.path.basename(os.path.normpath(run_directory))}/"

    def _say_parts_contradict(self, place: dict, packaged: str, merged: str,
                              exc: Exception, partials: list[str],
                              beside=()) -> dict:
        """``place`` says the run's evidence is unconfirmed: the merged
        run holds files that are not what its retained parts rebuild."""
        from ..experiment import evidence_readiness
        within = self._within(packaged, merged)
        return evidence_readiness.set_not_ready(
            place, evidence_readiness.UNCONFIRMED, packaged,
            reason=("The run holds files that are not what its "
                    "retained parts rebuild, so no archive of it is "
                    "offered as its evidence."),
            reasons=[str(exc), *(sentence for _file, sentence in beside)],
            affected_files=[
                *(within + one for one in getattr(exc, "affected_files", ())),
                *(within + one for one, _sentence in beside if one)],
            repair={
                "action": "inspectFiles",
                "message": (
                    "Compare the named files in the run with the "
                    f"same files in its retained parts ({', '.join(partials)}). "
                    "If the run's files are the ones to keep, "
                    "package the run as it stands with the command, "
                    "on the server; the record then names that "
                    "archive. If they are not, leave this run as it "
                    "is: its parts are intact, and can be merged "
                    "again into a new run."),
                "command": ("steerlab-server bundle evidence "
                            f"{packaged} --as-it-stands")},
            why_withheld=("made of a run that is not what its "
                          "retained parts rebuild"))

    def _verified_files_of(self, place: dict, packaged: str, merged: str, *,
                           hashed: dict | None = None
                           ) -> tuple[dict, dict, set | None]:
        """What is established of the merged run ``merged`` for the record
        object ``place`` (the stored account, and the archive the record
        names where that speaks: ``_survey``), by path in the run, and
        which of it the run does not hold now (``missing`` or
        ``changed``). Both empty where nothing is established, or where
        that cannot be read now.

        Third: where a person took the run as it stood, the paths it was
        taken WITH, which are all a repair from the parts may add (a file
        the person accepted as absent is not put back from them). None
        where the run's evidence rests on no person's word."""
        from ..experiment import evidence_decision
        prefix = f"runs/{os.path.basename(os.path.normpath(merged))}/"
        try:
            found, _baseline = self._survey(place, packaged, hashed=hashed)
        except Exception:  # noqa: BLE001 - then nothing is known of here
            return {}, {}, None
        verified = {member[len(prefix):]: digest
                    for member, digest in found.established.items()
                    if member.startswith(prefix)}
        return (verified,
                {member[len(prefix):]: kind for member, kind in found.lost.items()
                 if member.startswith(prefix)},
                set(verified) if found.basis == evidence_decision.ACCEPTED
                else None)

    def _hold_to_parts(self, job: "Job", place: dict, merged: str,
                       merge_cfg: dict, packaged: str, *,
                       hashed: dict | None = None
                       ) -> tuple[str, Exception | None, list[str]]:
        """Before a split run's evidence is decided again (a retry, a check
        that was asked for): hold the merged run to its retained parts
        where what is on record does not already settle it. A file the
        parts prove and the run lost is added back, by the repair that
        only adds; nothing in the run is changed. A file is added back
        only when the parts rebuild exactly the bytes that were verified:
        what a person accepted in place of the parts' is not replaced
        from them (an independent review, 2026-12-19: the shards' weights
        were put into a run whose accepted weights were lost, and a new
        archive superseded the accepted one).

        ``notNeeded``: the run holds what was established, or holds some
        of it with other bytes, or lacks a file the parts rebuild
        otherwise than it was verified: none of which the parts can mend.
        ``unavailable``: the parts are not all on this server. ``held``:
        the run is what its parts rebuild, and that is on record.
        ``contradicted``: it is not; the error says how."""
        from ..experiment import evidence_readiness, sharding
        evidence_readiness.share_receipts(job.result)
        baseline = self._evidence_baseline(packaged)
        verified, lost, taken_with = self._verified_files_of(
            place, packaged, merged, hashed=hashed)
        if baseline is not None and (not lost or "changed" in lost.values()):
            return "notNeeded", None, []
        rr = job.requested_resources or {}
        children = [self.get(str(cid)) for cid in rr.get("shardChildren") or []]
        effective = [self._shard_effective(child) if child is not None
                     else (None, None) for child in children]
        partials = [str(run_dir) for _state, run_dir in effective]
        if not children or not all(
                state == "succeeded" and run_dir and os.path.isdir(str(run_dir))
                for state, run_dir in effective):
            return "unavailable", None, partials
        proved: set = set()
        try:
            added = sharding.complete_merged_run(
                str(merge_cfg.get("experiment") or ""), merged, partials,
                root=str(merge_cfg.get("targetRoot") or ""),
                shard_job_ids=[child.id for child in children],
                log=job.log, even_if_complete=True, proved=proved,
                expected=verified or None, only=taken_with)
        except sharding.NothingToComplete as exc:
            # The run lacks what a completion starts from: its parts do not
            # contradict it, they have nothing to complete. What the run is
            # held to is what its record says, by the rule.
            job.log(f"{exc}. The run's parts are not consulted further: "
                    "its evidence is decided by what its record says")
            return "notNeeded", None, partials
        except sharding.NotAsVerified as exc:
            job.log(f"{exc}. The run's parts are not consulted further: "
                    "what was verified as its evidence is not what they "
                    "make, and the run directory is as it was")
            return "notNeeded", None, partials
        except sharding.ShardMergeError as exc:
            return "contradicted", exc, partials
        if added and hashed is not None:
            hashed.clear()
        self._establish_from_parts(packaged, merged, proved=proved,
                                   place=place, hashed=hashed)
        job.log(f"merged run {merged} was held to its shard partials before "
                "its evidence was decided again: "
                + (f"added {', '.join(added)}" if added
                   else "it is what they rebuild"))
        return "held", None, partials

    def _settle_repaired_evidence(self, parent: "Job", merged: str,
                                  merge_cfg: dict, result: dict, *,
                                  hashed: dict | None = None) -> str:
        """Hold the archive a split run's record names to its merged run,
        and write what that shows into ``result`` as its evidence readiness
        (``_settle_place``). Returns the outcome in a word.

        A pipeline's archive is its continuation's, over the pipeline
        directory, and holds the later stages too. Only its members that
        are the merged run are compared with the run; an archive made anew
        is the whole pipeline's, and must hold the merged run; and where
        the record names none, none is made here (``noArchive``)."""
        from ..experiment import evidence_readiness
        if not merge_cfg.get("packageEvidence", True):
            return "notRequested"
        pipeline = merge_cfg.get("verb") == "pipeline"
        if (pipeline and evidence_readiness.last_named(result) is None
                and evidence_readiness.of(result) is None):
            # Its archive is its continuation's to make. A record that
            # states a readiness is one the controller owes an archive
            # (a pipeline whose only stage is the run): that one is made.
            return "noArchive"
        return self._settle_place(
            parent, result, self._packaged_directory(result, merged, merge_cfg),
            must_hold=[merged] if pipeline else [], hashed=hashed)

    def _evidence_baseline(self, packaged: str):
        try:
            return self.store.evidence_baseline(packaged)
        except Exception:  # noqa: BLE001 - then nothing is established
            return None

    def _establish_from_parts(self, packaged: str, merged: str, *,
                              proved: set | None = None,
                              place: dict | None = None,
                              hashed: dict | None = None) -> None:
        """The merged run was held to its retained parts, now: the files
        the parts prove go on record as established for the run
        ``packaged`` (itself, or the pipeline it is the run of), and win
        over what was there for the same files
        (``experiment.evidence_decision``).

        ``proved``: the files a completion held byte for byte
        (``sharding.complete_merged_run``), by path in the run. Only those
        are recorded: ``config.json`` is held by three fields it states
        and ``experiment.json`` by a hash, and a file a merge does not
        write is not held at all, so the parts say nothing of the bytes
        of any of them. None: a merge has only now written the directory,
        and all of it is what the parts made. ``place``: the record
        object that names the run's archive, where there is a record
        already: what the parts prove is added to what is established AS
        THE RECORD HAS IT (``_survey``), so an account that was behind
        the record is brought to the record's archive first, and is not
        taken for a later word than that archive because the parts were
        written into it. (Until 2026-12-19 every
        file of the run as it was at that moment was recorded, and
        outranked the archive the record names: an edited ``config.json``
        went on record as verified; an independent review.)"""
        from ..experiment import evidence_decision
        try:
            baseline = self._evidence_baseline(packaged)
            members = dict(baseline.members) if baseline is not None else {}
            basis = baseline.basis if baseline is not None else None
            of_path = baseline.bundle_path if baseline is not None else None
            of_sha256 = baseline.bundle_sha256 if baseline is not None else None
            over = None
            if place is not None:
                found, _stored = self._survey(place, packaged, hashed=hashed)
                if found.nothing_to_go_by:
                    # The record's archive cannot be read, and what is on
                    # record is not of it: only the parts speak, for what
                    # they prove, and the decision says the rest is
                    # unconfirmed.
                    members, basis, of_path, of_sha256 = {}, None, None, None
                else:
                    members, basis = dict(found.established), found.basis
                    of_path, of_sha256 = found.of_path, found.of_sha256
                    # Where the account was behind the record, what the
                    # record's archive does not hold of it goes with the
                    # account: the next decision is not behind any more,
                    # and would have nothing to say it by.
                    over = found.over
            now = evidence_decision.directory_members(
                packaged, only=merged, hashed=hashed)
            if proved is not None:
                prefix = f"runs/{os.path.basename(os.path.normpath(merged))}/"
                now = {member: digest for member, digest in now.items()
                       if member[len(prefix):] in proved}
            members.update(now)
            kept = basis in (evidence_decision.ARCHIVE,
                             evidence_decision.ACCEPTED)
            self.store.set_evidence_baseline(
                packaged, members,
                basis=basis if kept else evidence_decision.PARTS,
                bundle_path=of_path, bundle_sha256=of_sha256, over=over)
        except Exception as exc:  # noqa: BLE001 - the run is not failed over it
            # The run merged, and is what its parts made. That this could
            # not be put on record fails nothing: the parts are consulted
            # again when the run's evidence is next decided.
            self._monitor_note(
                f"what the parts of {merged} proved could not be put on "
                f"record ({type(exc).__name__}: {exc}): the run is not "
                "failed over it, and its parts are consulted again when "
                "its evidence is next decided")

    def _survey(self, place: dict, packaged: str, *, first_word: bool = False,
                hashed: dict | None = None, settling: bool = False):
        """The run at ``packaged`` and what speaks for its evidence, for
        the record object ``place``: the stored account, and the archive
        the record names. Returns the survey and the stored account.
        ``settling``: this is the decision of the record's evidence, the
        one place where a person's word for the record's archive ends a
        note the account still keeps (:func:`_a_word_ends_the_note`);
        every other survey only reads."""
        from ..experiment import evidence_decision, evidence_readiness
        # With the record's own list of what that archive held, wherever on
        # the record it is kept: the earlier word does not rest on the
        # store's account alone.
        reference = evidence_readiness.with_its_receipt(
            evidence_readiness.last_named(place), place)
        earlier = place.get(evidence_readiness.KEY)
        earlier = earlier if isinstance(earlier, dict) else {}
        referenced = isinstance(place.get(evidence_readiness.REFERENCE), dict)
        baseline = self.store.evidence_baseline(packaged)
        if (first_word and baseline is not None
                and baseline.basis != evidence_decision.PARTS):
            # The run has only now ended. What an archive held while it
            # was still being written (its ledger, its records) is not
            # what the finished run is held to; what its parts proved of
            # the merged run is.
            baseline = None
        on_a_word = referenced and _is_on_a_word(earlier, reference)
        if on_a_word and settling:
            baseline = _a_word_ends_the_note(
                self.store, packaged, baseline, reference)
        return evidence_decision.survey(
            packaged, baseline=baseline, named=reference,
            named_is_current=referenced,
            withheld=earlier.get("withheld") or [], first_word=first_word,
            unsettled=_last_word_still_speaks(earlier),
            on_a_word=on_a_word, hashed=hashed), baseline

    def _settle_place(self, job: "Job", place: dict, packaged: str, *,
                      must_hold: list[str], first_word: bool = False,
                      hashed: dict | None = None) -> str:
        """Decide the evidence of the run at ``packaged`` for the record
        object ``place``, and write the decision into it. The decision is
        the one every path takes (``experiment.evidence_decision``): the
        run is held to what was last verified as its evidence, which is
        kept in the store, outside the run.

        ``kept``: the archive the record names is the run's evidence, with
        the digest on record. ``reconciled``: the same path holds the same
        evidence under another digest; the record names the digest that is
        there, and lists the pair it named as unavailable.
        ``corrected``: another archive is; the one the record named is
        left where it is, exactly as it is, and listed as superseded.
        ``packaged``: the record named none. ``keptAgainstTheRun``: the
        directory no longer holds what was verified, an archive that does
        is there, and it stays the run's evidence; the record says what
        the directory lost (``discrepancy``). ``incomplete`` and
        ``unconfirmed``: the directory lost verified files, or holds them
        with other bytes, and no archive holds them: nothing is published,
        the record names no archive, and says which files and what repairs
        it. ``retrying``: the archive could not be written for a reason
        that can pass; it is tried again. An archive is never replaced,
        referenced or not, and nothing is ever published from a directory
        that lost what was verified.

        ``first_word``: the run has only now ended."""
        from ..experiment import (evidence_decision, evidence_publication,
                                  evidence_readiness)
        evidence_readiness.share_receipts(job.result)
        reference = evidence_readiness.last_named(place)
        named = reference.get("bundlePath") if reference else None
        referenced = isinstance(place.get(evidence_readiness.REFERENCE), dict)
        try:
            os.stat(packaged)
            gone = False
        except (FileNotFoundError, NotADirectoryError):
            gone = True
        except OSError:
            # The filesystem did not answer: that can pass, and is tried
            # again with the write below.
            gone = False
        if gone:
            # Not a write that can pass: trying again every hour would
            # never end.
            evidence_readiness.set_not_ready(
                place, evidence_readiness.INCOMPLETE, packaged,
                reason=(f"The run directory is not on this server "
                        f"({packaged}): no archive of it can be made here."),
                reasons=[f"the run directory {packaged} is not there"],
                affected_files=[],
                repair={
                    "action": "inspectFiles",
                    "message": (
                        "Put the run directory back where it was, as the "
                        "run wrote it. Then package the run with the "
                        "command, on the server; the record then names "
                        "that archive."),
                    "command": f"steerlab-server bundle evidence {packaged}"},
                why_withheld="the run it was made of is not on this server")
            job.log(f"the run directory {packaged} is not on this server: "
                    "the record names no archive of it, and says the "
                    "evidence is incomplete")
            return "incomplete"
        earlier = place.get(evidence_readiness.KEY)
        earlier = earlier if isinstance(earlier, dict) else {}
        command = f"steerlab-server bundle evidence {packaged}"
        found = None

        def stale_now() -> tuple[list[str], list[str], str, str]:
            try:
                differences = (found.stale(must_hold=must_hold,
                                           must_be_complete=True)
                               if found is not None and named else [])
            except Exception as exc:  # noqa: BLE001 - not confirmed is not kept
                differences = [(None,
                                f"the archive {named} could not be compared "
                                f"with the run ({type(exc).__name__}: {exc})")]
            reasons = [sentence for _file, sentence in differences]
            files = [file for file, _sentence in differences if file]
            shown = "; ".join(reasons[:5]) + (
                f"; and {len(reasons) - 5} more" if len(reasons) > 5 else "")
            stale = (f"The archive the record named ({named}) does not hold "
                     f"the run ({shown}), and is left as it is. "
                     if reasons else "")
            return reasons, files, shown, stale

        try:
            found, baseline = self._survey(
                place, packaged, first_word=first_word, hashed=hashed,
                settling=True)
            if found.established and (
                    baseline is None or baseline.members != found.established
                    or baseline.bundle_path != found.of_path
                    or baseline.bundle_sha256 != found.of_sha256):
                # On record before anything is written: what the record's
                # own archive says the run held is not lost with a write
                # that fails, to be decided next time by the directory
                # alone. And an account that was behind the record is
                # brought to the archive the record names.
                try:
                    self.store.set_evidence_baseline(
                        packaged, found.established, basis=found.basis,
                        bundle_path=found.of_path, bundle_sha256=found.of_sha256,
                        over=found.over)
                except Exception as exc:  # noqa: BLE001 - decided all the same
                    # The decision below is made against it whether or not
                    # the store took it, and a record that ends up naming
                    # no archive is still spoken for by the one it named
                    # last (`_last_word_still_speaks`).
                    job.log("what the run's evidence is held to could not "
                            "be put on record beside the job store "
                            f"({type(exc).__name__}: {exc}): it is decided "
                            "against it all the same, and read again next "
                            "time")
            decision = evidence_decision.decide(
                found, must_hold=must_hold, must_be_complete=True, log=job.log,
                patience=self.PUBLICATION_PATIENCE_IN_A_PASS)
        except evidence_publication.EvidenceNotPublished as exc:
            reasons, files, shown, stale = stale_now()
            evidence_readiness.set_not_ready(
                place, evidence_readiness.INCOMPLETE, packaged,
                reason=("The run's files do not make a complete archive: "
                        + exc.reasons[0] + "."),
                reasons=[*exc.reasons, *reasons],
                affected_files=[*exc.affected_files, *files],
                repair={
                    "action": "inspectFiles",
                    "message": (
                        "Put the named files back as the run wrote them (a "
                        "pipeline's ledger, pipeline.json, is written by "
                        "the pipeline and names each stage's run). Then "
                        "package the run with the command, on the server; "
                        "the record then names that archive."),
                    "command": command},
                why_withheld=(shown or "it is not a verified archive of the "
                              "run as it is now"))
            place.pop("evidenceIncomplete", None)
            job.log(f"{exc}. {stale}The record names no archive, and says "
                    f"the evidence is incomplete. To repair: {command}")
            return "incomplete"
        except Exception as exc:  # noqa: BLE001 - a write that can pass
            reasons, files, shown, stale = stale_now()
            retried = earlier.get("retry")
            attempts = int((retried or {}).get("attempts") or 0) + 1
            delays = self.EVIDENCE_RETRY_DELAYS
            now = time.time()
            evidence_readiness.set_not_ready(
                place, evidence_readiness.RETRYING, packaged,
                reason=("An archive of the run could not be written "
                        f"({type(exc).__name__}: {exc}). The server tries "
                        "again on its own."),
                reasons=reasons or ["the record names no archive of the run"],
                affected_files=files,
                repair={
                    "action": "wait",
                    "message": (
                        "Nothing needs doing: the server tries again on its "
                        "own, and again whenever it starts. To try now, run "
                        "the command on the server."),
                    "command": command},
                why_withheld=(shown or "a verified archive of the run is "
                              "still to be written"),
                retry={"automatic": True, "attempts": attempts,
                       "lastAttemptAt": now,
                       "nextAttemptAfter": now + float(
                           delays[min(attempts, len(delays)) - 1])},
                now=now)
            place.pop("evidenceIncomplete", None)
            self._evidence_tried.add(job.id)
            job.log("an archive of the run could not be written: "
                    f"{type(exc).__name__}: {exc}. {stale}The record names "
                    f"no archive until one is written; attempt {attempts}, "
                    "and it is tried again")
            return "retrying"
        reasons = [sentence for _file, sentence in decision.stale]
        shown = "; ".join(reasons[:5]) + (
            f"; and {len(reasons) - 5} more" if len(reasons) > 5 else "")
        stale = (f"The archive the record named ({named}) does not hold the "
                 f"run ({shown}), and is left as it is. " if reasons else "")
        if decision.state != evidence_readiness.READY:
            # The directory lost what was verified, and no archive holds
            # it: nothing is published from what is left.
            said = _evidence_not_ready(
                decision, packaged, place,
                why_withheld=("; ".join(decision.reasons[:5])
                              or "it could not be held to what was verified"))
            place.pop("evidenceIncomplete", None)
            lost = "; ".join(decision.reasons[:5]) + (
                f"; and {len(decision.reasons) - 5} more"
                if len(decision.reasons) > 5 else "")
            job.log(f"the evidence of {packaged} is {decision.state}: {lost}. "
                    f"{stale_now()[3]}"
                    "Nothing was published from the run as it is now, and "
                    "the record names no archive. To repair: "
                    f"{said['repair']['message']} ({said['repair']['command']})")
            return decision.state
        return self._name_as_evidence(
            job, place, packaged, decision, stale=stale, reasons=reasons)

    def _name_as_evidence(self, job: "Job", place: dict, packaged: str,
                          decision, *, stale: str = "", reasons=(),
                          accepted: dict | None = None) -> str:
        """``place`` names the archive of a ready ``decision`` as the
        run's evidence: what it supersedes and what is no longer to be
        had are listed, and what the archive holds becomes what the run's
        evidence is held to from here on. ``accepted``: a person's word
        for exactly this archive."""
        from ..experiment import bundles, evidence_decision, evidence_readiness
        reference = evidence_readiness.last_named(place)
        named = reference.get("bundlePath") if reference else None
        referenced = isinstance(place.get(evidence_readiness.REFERENCE), dict)
        earlier = place.get(evidence_readiness.KEY)
        earlier = earlier if isinstance(earlier, dict) else {}
        evidence = decision.evidence
        now = time.time()

        def same(one: dict, other: dict) -> bool:
            # An archive is its path and its digest together.
            return (os.path.realpath(str(one.get("bundlePath")))
                    == os.path.realpath(str(other.get("bundlePath")))
                    and (not one.get("bundleSha256")
                         or not other.get("bundleSha256")
                         or one.get("bundleSha256") == other.get("bundleSha256")))

        if referenced and same(place[evidence_readiness.REFERENCE], evidence) \
                and place[evidence_readiness.REFERENCE].get("bundleSha256"):
            # The receipt the record already carries for this archive.
            evidence = place[evidence_readiness.REFERENCE]
        # What the record named before, and whatever was withheld since, is
        # superseded where it is another file, and unavailable where its
        # path now holds other bytes.
        set_aside = [one for one in (earlier.get("withheld") or [])
                     if isinstance(one, dict)]
        # Each pair with the list of what its archive held, where the
        # record has one: it goes with the pair (``receipt_of``).
        if referenced and not any(same(one, reference) for one in set_aside):
            set_aside.append({"bundlePath": named,
                              "bundleSha256": reference.get("bundleSha256"),
                              **evidence_readiness.receipt_of(reference)})
        if decision.unavailable and not any(
                same(one, decision.unavailable) for one in set_aside):
            set_aside.append({**decision.unavailable, **(
                evidence_readiness.receipt_of(reference)
                if reference and reference.get("bundleSha256")
                == decision.unavailable.get("bundleSha256") else {})})
        over = getattr(decision, "over", None)
        if over and (over.get("earlier") or {}).get("bundlePath") and not any(
                same(one, over["earlier"]) for one in set_aside):
            # The earlier archive the evidence was taken as the later
            # word over stays on disk, and is listed as superseded.
            set_aside.append({**over["earlier"], "beside": True,
                              "why": "a later archive of the run is its "
                                     "evidence, and does not hold all this "
                                     "one holds"})
        listed = [one for one in (place.get("supersededEvidenceBundles") or [])
                  if isinstance(one, dict)]
        gone = [one for one in (place.get("unavailableEvidenceBundles") or [])
                if isinstance(one, dict)]
        # ``beside``: listed as superseded, and no correction: the record
        # already named its archive, and nothing it named was replaced.
        superseded, unavailable, beside = [], [], []
        # Whether a receipt the RECORD named is among the ones not to be
        # had. The earlier archive of a departure note is not one: that
        # it has gone says nothing of the archive the record names.
        renamed = []

        def not_to_be_had(one: dict, why: str) -> None:
            # History: never offered, and never called superseded, which
            # says a file is there to be left alone.
            if one.get("bundleSha256") and not any(
                    same(had, one) and had.get("bundleSha256")
                    == one.get("bundleSha256") for had in [*gone, *unavailable]):
                if not one.get("beside"):
                    renamed.append(one)
                unavailable.append({
                    "bundlePath": one.get("bundlePath"),
                    "bundleSha256": one.get("bundleSha256"),
                    "since": now, "why": why,
                    **evidence_readiness.receipt_of(one)})

        def on_disk(path) -> str | None:
            try:
                return (bundles.sha256_file(str(path))
                        if os.path.isfile(str(path)) else None)
            except OSError:
                return None

        for one in set_aside:
            if same(one, evidence):
                continue
            if os.path.realpath(str(one.get("bundlePath"))) == os.path.realpath(
                    str(evidence.get("bundlePath"))):
                # The bytes this pair names are not at its path any more.
                not_to_be_had(one, "the file at this path now has another "
                                   "digest: the bytes this receipt names "
                                   "are not on this server, and cannot be "
                                   "downloaded")
                continue
            there = on_disk(one.get("bundlePath"))
            if one.get("bundleSha256") and there != one.get("bundleSha256"):
                # Another path than the evidence, and the same is true of
                # it: the pair is gone. What is superseded is the file
                # that is there, under the digest it has (an independent
                # review, 2026-12-19: the pair was listed as superseded
                # under a digest no file had).
                not_to_be_had(one, (
                    "the file at this path now has another digest"
                    if there else "no file is at this path")
                    + ": the bytes this receipt names are not on this "
                    "server, and cannot be downloaded")
                if there is None:
                    continue
                one = {**one, "bundleSha256": there}
            if any(had.get("bundlePath") == one.get("bundlePath")
                   for had in [*listed, *superseded, *beside]):
                continue
            (beside if one.get("beside") else superseded).append({
                "bundlePath": one.get("bundlePath"),
                "bundleSha256": one.get("bundleSha256"),
                "supersededAt": now,
                "reasons": (list(reasons)[:50] if one.get("bundlePath") == named
                            and reasons else [str(one.get("why") or
                                                  "a later archive of the "
                                                  "run is its evidence")])})
        # A record never lists, as superseded or as gone, the archive it
        # names: an archive that is the evidence again (a later one was
        # not adopted; the job's own later archive is the record's) comes
        # off both lists (an independent review, 2026-12-19).
        at_evidence = os.path.realpath(str(evidence.get("bundlePath")))
        for one in listed:
            # "Superseded" says a file is there to be left alone. An entry
            # at the path of the archive the record names, under another
            # digest, is no such file: the bytes it names are gone.
            if (os.path.realpath(str(one.get("bundlePath"))) == at_evidence
                    and one.get("bundleSha256")
                    and one.get("bundleSha256") != evidence.get("bundleSha256")):
                not_to_be_had(one, "the file at this path now has another "
                                   "digest: the bytes this receipt names "
                                   "are not on this server, and cannot be "
                                   "downloaded")
        for key, had in (("supersededEvidenceBundles", listed),
                         ("unavailableEvidenceBundles", gone)):
            still = [one for one in had if not (
                (key == "supersededEvidenceBundles" and os.path.realpath(
                    str(one.get("bundlePath"))) == at_evidence)
                or (same(one, evidence) and one.get("bundleSha256")
                    in (None, evidence.get("bundleSha256"))))]
            if len(still) != len(had):
                had[:] = still
                if still:
                    place[key] = list(still)
                else:
                    place.pop(key, None)
        said: dict = {}
        if superseded or beside:
            place["supersededEvidenceBundles"] = [*listed, *superseded, *beside]
        if superseded:
            # Said where the correction is reported (external review
            # 2026-12-18, C7): a workspace that holds the earlier archive
            # keeps it, and the two are compared, never merged.
            said["correction"] = {
                "supersedes": [one["bundlePath"] for one in superseded],
                "message": self.CORRECTED_ARCHIVE_ADVICE}
        if unavailable:
            place["unavailableEvidenceBundles"] = [*gone, *unavailable]
        members = decision.members or {}
        basis = (evidence_decision.ACCEPTED if accepted is not None or (
            decision.basis == evidence_decision.ACCEPTED
            and members == decision.established) else evidence_decision.ARCHIVE)
        said["verified"] = evidence_decision.verified(members, basis, now=now)
        if decision.discrepancy:
            before = earlier.get("discrepancy")
            still = (isinstance(before, dict) and evidence_readiness.is_ready(earlier)
                     and same(earlier, evidence))
            said["discrepancy"] = _evidence_discrepancy(
                decision, packaged,
                since=before.get("since") if still else now)
        departs = None
        if over:
            before = earlier.get("departsFromVerified")
            still = (isinstance(before, dict) and evidence_readiness.is_ready(earlier)
                     and same(earlier, evidence)
                     and before.get("earlier") == over.get("earlier")
                     and _a_time(before.get("since")) is not None)
            # One time for the note, kept with the account: the record's
            # own where it already says this of this archive, else the
            # time it was first said (by a request, or of the archive
            # this one followed), else now.
            kept = _a_time(over.get("since"))
            departs = said["departsFromVerified"] = evidence_readiness.departure(
                over, since=(before["since"] if still
                             else now if kept is None else kept))
            over = {**over, "since": departs["since"]}
        # An archive put at the recorded path in place of the one the
        # record named, with nothing to compare it with: said, and kept
        # on the record for as long as it is ready, as a fact of the run's
        # history (``evidence_decision``, E4). A person who then takes the
        # run as it stands gives the review the note asks for: that is
        # recorded beside it (``acceptedAsItStands``), and the note stays.
        uncompared = evidence_readiness.replacement_not_compared(
            getattr(decision, "uncompared", None),
            earlier.get("replacementNotCompared")
            if evidence_readiness.is_ready(earlier) else None, now=now)
        if uncompared is not None:
            said["replacementNotCompared"] = uncompared
            if uncompared["since"] == now:
                job.log(f"the archive at {evidence.get('bundlePath')} has "
                        "another digest than the record named, and the record "
                        "lists no members for the archive it named: the one "
                        "that is there could not be compared with it. Nothing "
                        "contradicts it, and it is taken; the record says so "
                        "(evidenceReadiness.replacementNotCompared)")
        # An archive put at the recorded path in place of the one the
        # record named, holding all the record's receipt lists and more:
        # taken, as a later archive that holds more is, and what it holds
        # beyond the receipt is said, for as long as the record names it.
        gained = evidence_readiness.gained_since_recorded(
            getattr(decision, "gained", None),
            earlier.get("gainedSinceRecorded")
            if evidence_readiness.is_ready(earlier) else None, now=now)
        if gained is not None:
            said["gainedSinceRecorded"] = gained
            if gained["since"] == now:
                job.log(f"the archive at {evidence.get('bundlePath')} has "
                        "another digest than the record named, and holds "
                        "every file the record's receipt lists and "
                        f"{gained['gainedCount']} more: it is taken, and the "
                        "record names the files it holds beyond the receipt "
                        "(evidenceReadiness.gainedSinceRecorded)")
        if accepted is not None:
            said["acceptedAsItStands"] = {
                "at": now, "bundlePath": evidence.get("bundlePath"),
                "bundleSha256": evidence.get("bundleSha256"),
                **({"decidedAt": accepted["decidedAt"]}
                   if accepted.get("decidedAt") else {})}
        evidence_readiness.set_ready(place, packaged, evidence, now=now, **said)
        place.pop("evidenceIncomplete", None)
        try:
            # A person's word for the archive is the whole of what is
            # said of it: a note the account still kept came back on the
            # archive that followed, or not, by whether a decision had
            # failed once on the way (a second independent review,
            # 2026-12-19).
            self.store.set_evidence_baseline(
                packaged, members, basis=basis,
                bundle_path=evidence.get("bundlePath"),
                bundle_sha256=evidence.get("bundleSha256"),
                over=False if accepted is not None else over)
        except Exception as exc:  # noqa: BLE001 - the archive is named all the same
            # The archive is verified and the record names it. Its members
            # are read from it again when the evidence is next decided,
            # which is what the store would have said.
            job.log(f"what the archive {evidence.get('bundlePath')} holds "
                    "could not be put on record beside the job store "
                    f"({type(exc).__name__}: {exc}): the archive is the "
                    "run's evidence all the same, and is read again when "
                    "the evidence is next decided")
        where = (f"{evidence.get('bundlePath')} (sha256 "
                 f"{evidence.get('bundleSha256')})")
        if departs is not None:
            self._say_departure_once(job, where, departs, over)
        if decision.discrepancy:
            lost = "; ".join(decision.reasons[:5]) + (
                f"; and {len(decision.reasons) - 5} more"
                if len(decision.reasons) > 5 else "")
            job.log(f"the run directory {packaged} no longer holds what its "
                    f"verified evidence holds ({lost}). Nothing was published "
                    f"from the directory as it is now: {where} was verified "
                    "as the run's evidence, still holds it, and stays the "
                    "run's evidence. "
                    + said["discrepancy"]["repair"]["message"])
        if accepted is not None:
            job.log("a person packaged the run as it stands: exactly that "
                    f"archive ({where}) is taken as its evidence, and the "
                    "record says on whose word")
            return "accepted"
        if unavailable and renamed and not superseded:
            job.log(f"the archive at {evidence.get('bundlePath')} has "
                    "another digest than the record named, and holds the "
                    "run's verified evidence: the record now names the "
                    f"digest that is there ({evidence.get('bundleSha256')}), "
                    "and lists the receipt it named as unavailable")
            return "reconciled"
        if decision.outcome == "kept" and not superseded:
            job.log(f"the archive this run's record names ({named}) "
                    "holds the run; it is kept")
            return "kept"
        if decision.discrepancy and not superseded:
            return "keptAgainstTheRun"
        if not superseded:
            job.log(("the run's verified archive is " if decision.reused
                     else "evidence bundle packaged for the run → ") + where)
            return "packaged" if not reasons else "corrected"
        job.log(f"{stale}It is superseded. The run's verified archive is "
                f"{where}, " + ("which was already there, " if decision.reused
                                else "")
                + "and the record now names it: import that one. "
                + self.CORRECTED_ARCHIVE_ADVICE)
        return "corrected"

    @staticmethod
    def _say_departure_once(job: "Job", where: str, departs: dict,
                            over: dict) -> None:
        """Say in the job's log, once for the two archives, that the
        run's evidence is a later archive that does not hold all the
        earlier verified one holds. The log itself is what remembers that
        it was said: a record can be folded again from the file its job
        wrote, and then carries nothing a second saying could go by."""
        earlier = over.get("earlier") or {}
        told = (f"than one that was verified before it "
                f"({earlier.get('bundlePath')} (sha256 "
                f"{earlier.get('bundleSha256')}))")
        line = f"the run's evidence, {where}, is a later archive of the run {told}"
        try:
            if any(line in logged for logged in job.all_logs()):
                return
        except Exception:  # noqa: BLE001 - then it is said again
            pass

        def some(files: list, count: int) -> str:
            return ", ".join(f"'{one}'" for one in files[:5]) + (
                f", and {count - 5} more" if count > 5 else "")
        parts = []
        if departs["missingCount"]:
            parts.append(f"it does not hold {some(departs['missing'], departs['missingCount'])}")
        if departs["changedCount"]:
            parts.append("it holds "
                         f"{some(departs['changed'], departs['changedCount'])}"
                         " with other bytes")
        job.log(f"{line}, and does not hold everything that was verified "
                "of the run in that archive and since: "
                + "; ".join(parts) + ". It is the later word and is taken "
                "as the run's evidence: nothing is refused or put back. The "
                "record says so (evidenceReadiness.departsFromVerified), and "
                "the earlier archives are left where they are, listed as "
                "superseded. If the files were not meant to change, compare "
                "the archives")

    @staticmethod
    def _evidence_place(result: dict) -> tuple[dict | None, str | None]:
        """Where a record's result keeps its archive reference, and the run
        directory that archive is of: the first of its three places that
        states a readiness or names an archive kept in the run it is of."""
        from ..experiment import evidence_readiness
        return evidence_readiness.place_of(result)

    def jobs_naming_run(self, run_directory: str) -> list["Job"]:
        """The succeeded jobs whose record speaks for the evidence of
        ``run_directory``."""
        real = os.path.realpath(run_directory)
        return [job for job in self.list() if self._speaks_for(job, real)]

    @staticmethod
    def _speaks_for(job, real: str) -> bool:
        """Whether a succeeded job's record speaks for the evidence of the
        run at the real path ``real``. A record that cannot be read (a
        run directory with a NUL in it, a path that is no text) speaks
        for no run, and does not stop the others from being read: one
        such record raised out of every request for an archive, of any
        run (an independent review, 2026-12-19)."""
        if getattr(job, "status", None) != "succeeded":
            return False
        try:
            directory = JobManager._evidence_place(job.result or {})[1]
            return bool(directory) and os.path.realpath(directory) == real
        except (ValueError, TypeError, AttributeError, OSError):
            return False

    def _settle_evidence(self, job: "Job", *, accepted: dict | None = None) -> bool:
        """Decide a succeeded job's evidence again and put the decision on
        its record. For a retry, and for a record to be brought into line
        with an archive another process published. Returns whether the
        record was written.

        ``accepted``: a person packaged the run as it stands, and this is
        the receipt they were given (``bundlePath``, ``bundleSha256``,
        ``runID``). Exactly that archive is adopted, or nothing is. Without
        it the decision is the rule's (``experiment.evidence_decision``),
        and a run its parts contradict stays unconfirmed."""
        import copy
        from ..experiment import evidence_readiness
        result = copy.deepcopy(job.result or {})
        place, directory = self._evidence_place(result)
        if place is None or directory is None:
            return False
        before = place.get(evidence_readiness.KEY)
        before = before if isinstance(before, dict) else {}
        rr = job.requested_resources or {}
        merge_cfg = rr.get("shardMerge") or {}
        split = bool(rr.get("shardChildren")) and place is result
        merged = ((result.get("mergedRunDirectory")
                   if merge_cfg.get("verb") == "pipeline"
                   else result.get("runDirectory")) if split else None)
        split = split and isinstance(merged, str) and bool(merged)
        packaged = (self._packaged_directory(result, merged, merge_cfg)
                    if split else directory)
        if accepted is not None:
            outcome = self._adopt_as_it_stands(job, place, packaged, accepted)
            if outcome is None:
                return False
        elif (before.get("state") == evidence_readiness.UNCONFIRMED
                and before.get("comparedWith") != "lastVerified"):
            job.log("the run's evidence is unconfirmed (the run is not what "
                    "its retained parts rebuild): an archive of it is taken "
                    "only when a person packages it as it stands ("
                    f"{(before.get('repair') or {}).get('command')})")
            return False
        elif split:
            outcome = None
            # One reading of the run's files for the whole decision: the
            # hold to the parts, the account, and the decision itself each
            # survey the directory, and a run's records run to gigabytes.
            hashed: dict = {}
            if (merge_cfg.get("packageEvidence", True) and os.path.isdir(merged)
                    and not rr.get("judgeFanout")):
                held, exc, partials = self._hold_to_parts(
                    job, place, merged, merge_cfg, packaged, hashed=hashed)
                if held == "contradicted" and self._evidence_baseline(
                        packaged) is None:
                    # Nothing on record says what the run held, and its
                    # parts say it is not this.
                    said = self._say_parts_contradict(
                        result, packaged, merged, exc, partials)
                    job.log(f"the evidence of merged run {merged} could not "
                            f"be confirmed: {exc}. Nothing in the run was "
                            "changed, and no archive of it is offered as "
                            f"its evidence. To repair: {said['repair']['message']} "
                            f"({said['repair']['command']})")
                    outcome = "notConfirmed"
                elif held == "contradicted":
                    job.log(f"merged run {merged} is not what its shard "
                            f"partials rebuild ({exc}): nothing was added "
                            "to it")
            if outcome is None:
                outcome = self._settle_repaired_evidence(
                    job, merged, merge_cfg, result, hashed=hashed)
        else:
            outcome = self._settle_place(job, place, directory, must_hold=[])
        if outcome in ("noArchive", "notRequested"):
            # Nothing was decided: nothing is written.
            return False
        # Every other place is about to name what this one names. A pair
        # another place named for the same path under another digest is
        # history, and is listed as such, not written over without a word
        # (an independent review, 2026-12-19: the stale digest one level
        # down went, and nothing said it had been named).
        decided = place.get(evidence_readiness.REFERENCE)
        ready = isinstance(decided, dict) and bool(decided.get("bundlePath"))
        # Where the decision named no archive, the pair this place named
        # last is what the others are held beside, and a pair is called
        # gone only when the file at its path does not have its digest
        # (an independent review, 2026-12-19: where the decision was not
        # ready, the other pair still went without a word).
        said_now = place.get(evidence_readiness.KEY)
        beside = [decided] if ready else [
            one for one in ((said_now if isinstance(said_now, dict) else {})
                            .get("withheld") or [])
            if isinstance(one, dict) and one.get("bundlePath")]
        if beside:
            from ..experiment import bundles as bundles_mod
            gone = [one for one in (place.get(evidence_readiness.UNAVAILABLE) or [])
                    if isinstance(one, dict)]
            now, there = time.time(), {}

            def is_there(path: str, digest: str) -> bool:
                if path not in there:
                    try:
                        there[path] = (bundles_mod.sha256_file(path)
                                       if os.path.isfile(path) else None)
                    except OSError:
                        there[path] = None
                return there[path] == digest

            for _holder, path, digest in evidence_readiness.named(result):
                if (digest and any(
                        digest != one.get("bundleSha256")
                        and os.path.realpath(path) == os.path.realpath(
                            str(one["bundlePath"])) for one in beside)
                        and not any(digest == one.get("bundleSha256")
                                    and os.path.realpath(path) == os.path.realpath(
                                        str(one["bundlePath"])) for one in beside)
                        and (ready or not is_there(path, digest))
                        and not any(one.get("bundleSha256") == digest
                                    and one.get("bundlePath") == path
                                    for one in gone)):
                    gone.append({
                        "bundlePath": path, "bundleSha256": digest, "since": now,
                        "why": ("the file at this path has another digest: "
                                "the bytes this receipt names are not on "
                                "this server, and cannot be downloaded")})
            if gone:
                place[evidence_readiness.UNAVAILABLE] = gone
        evidence_readiness.align(result, place)
        stamp = result.get("mergeRepaired")
        if split and isinstance(stamp, dict) and outcome != "retrying":
            result["mergeRepaired"] = {
                **stamp, "evidenceChecked": {
                    **(stamp.get("evidenceChecked")
                       if isinstance(stamp.get("evidenceChecked"), dict) else {}),
                    "at": time.time(), "outcome": outcome}}
        job.result = result
        self.store.update(job)
        return True

    def _adopt_as_it_stands(self, job: "Job", place: dict, packaged: str,
                            accepted: dict) -> str | None:
        """A person packaged the run at ``packaged`` as it stands and was
        given the receipt ``accepted``. That archive, with that digest, is
        named as the run's evidence, on their word; or nothing is adopted
        and the record stays as it was (None). Whatever the directory
        holds by now is not looked to: the word was for those bytes (a
        fourth review of the controller, 2026-12-19, D3: the directory was
        packaged again when the controller came to it, and the word passed
        to an archive nobody had seen)."""
        from ..experiment import (evidence_decision, evidence_publication,
                                  evidence_readiness)
        path = str(accepted.get("bundlePath") or "")
        digest = accepted.get("bundleSha256")
        real = os.path.realpath(packaged)
        run_id = os.path.basename(real.rstrip(os.sep))
        one, refused = _word_stands(accepted, packaged)
        if refused is not None:
            job.log(f"a person packaged {packaged} as it stands, and that "
                    f"archive is not adopted: {refused}. The record is as it "
                    "was, and no other archive is taken on that word. To "
                    "decide again: steerlab-server bundle evidence "
                    f"{packaged} --as-it-stands")
            return None
        reference = place.get(evidence_readiness.REFERENCE)
        said = place.get(evidence_readiness.KEY)
        took = said.get("acceptedAsItStands") if isinstance(said, dict) else None
        if (isinstance(reference, dict) and isinstance(took, dict)
                and os.path.realpath(str(reference.get("bundlePath")))
                == os.path.realpath(path)
                and reference.get("bundleSha256") == digest
                and took.get("bundleSha256") == digest):
            return None       # adopted already
        members = evidence_decision.run_members(one.carried)
        decision = evidence_decision.Decision(
            state=evidence_readiness.READY, outcome="accepted",
            evidence=evidence_publication._receipt_of(path, real), reused=True,
            members=members, established=members,
            basis=evidence_decision.ACCEPTED)
        lost = evidence_decision.lost_from(
            members, evidence_decision.directory_members(real))
        if lost:
            reasons, files = evidence_decision._sentences(lost, run_id)
            decision.reasons, decision.affected_files = reasons, files
            decision.discrepancy = {"reasons": reasons, "affectedFiles": files}
        return self._name_as_evidence(
            job, place, packaged, decision,
            accepted={"decidedAt": accepted.get("requestedAt")})

    def _retry_unwritten_evidence(self) -> int:
        """Try again the archives that could not be written
        (``evidenceReadiness.state == "retrying"``): each once when this
        controller first sees it, then not before the time its record
        names. Returns the number of records written."""
        from ..experiment import evidence_readiness
        changed = 0
        for job in self.list():
            if job.status != "succeeded":
                continue
            said = evidence_readiness.of(job.result)
            if not isinstance(said, dict) or said.get(
                    "state") != evidence_readiness.RETRYING:
                continue
            due = float((said.get("retry") or {}).get("nextAttemptAfter") or 0)
            if job.id in self._evidence_tried and time.time() < due:
                continue
            self._evidence_tried.add(job.id)
            try:
                if self._settle_evidence(job):
                    changed += 1
            except Exception as exc:  # noqa: BLE001 - one job must not kill the pass
                job.log("evidence retry error: "
                        f"{type(exc).__name__}: {exc}")
        return changed

    def _apply_evidence_check_requests(self) -> int:
        """Answer what other processes asked of the evidence of a run
        (``DurableJobStore.request_evidence_check``), oldest first, each
        on its own: a plain request has the records that name the run
        decided again by the rule; a person's "as it stands" has exactly
        the archive it names adopted, or nothing. A request never lends
        its word to another. Each is cleared once it is answered; one
        whose check could not be made is kept for the next pass,
        ``EVIDENCE_CHECK_ATTEMPTS`` times over. Nothing here stops the
        pass."""
        try:
            requests = self.store.evidence_check_requests()
        except Exception as exc:  # noqa: BLE001 - the merge pass goes on
            self._monitor_note("recorded evidence checks could not be read: "
                               f"{type(exc).__name__}: {exc}")
            return 0
        changed = 0
        for request in requests:
            directory, key = request["runDirectory"], request["id"]
            accepted = None
            if request.get("asItStands"):
                if request.get("bundlePath") and request.get("bundleSha256"):
                    accepted = request
                else:
                    self._monitor_note(
                        f"a request to take {directory} as it stands names "
                        "no archive, so it is no one's word for any: it is "
                        "answered as a plain check. To decide: "
                        f"steerlab-server bundle evidence {directory} "
                        "--as-it-stands")
            try:
                for job in self.jobs_naming_run(directory):
                    if self._settle_evidence(job, accepted=accepted):
                        changed += 1
                # A job that did not succeed has no evidence to decide: what
                # its record names in this run is brought to the bytes that
                # are on disk, and is never given another job's archive.
                for job in jobs_named_against_the_disk(directory, self.list()):
                    if self._bring_record_to_the_disk(job, directory):
                        changed += 1
            except Exception as exc:  # noqa: BLE001 - one request, not the pass
                # Not answered, so not cleared: it is made again by the
                # next pass, a few times over.
                failed = self._evidence_check_failures.get(key, 0) + 1
                self._evidence_check_failures[key] = failed
                self._monitor_note(
                    f"the evidence check asked for {directory} could not be "
                    f"made (attempt {failed}): {type(exc).__name__}: {exc}")
                if failed < self.EVIDENCE_CHECK_ATTEMPTS:
                    continue
                self._monitor_note(
                    f"the evidence check asked for {directory} is given up "
                    f"after {failed} attempts: the records that name the "
                    "run are as they were. Ask again with `steerlab-server "
                    f"bundle evidence {directory}`")
            self._evidence_check_failures.pop(key, None)
            try:
                self.store.clear_evidence_check(key)
            except Exception as exc:  # noqa: BLE001
                self._monitor_note(
                    f"the evidence check asked for {directory} could "
                    f"not be cleared: {type(exc).__name__}: {exc}")
        return changed

    def _bring_record_to_the_disk(self, job: "Job", directory: str) -> bool:
        """The record of a job that did not succeed names the archives in
        ``directory`` as they are on disk, under one digest each
        (``evidence_readiness.bring_to_the_disk``). Returns whether the
        record was written."""
        import copy
        from ..experiment import bundles, evidence_readiness
        result = copy.deepcopy(job.result) if isinstance(job.result, dict) else None
        if result is None or not evidence_readiness.bring_to_the_disk(
                result, within=directory, digest_of=bundles.sha256_file):
            return False
        job.result = result
        job.log(
            "this job did not succeed, and its record named an "
            f"archive in {directory} under a digest the file there does not "
            "have, or under two. The record now names what is on disk, "
            "under one digest in every place, and what is no longer to be "
            "had is listed under unavailableEvidenceBundles. No archive was "
            "written or changed")
        self.store.update(job)
        return True

    def _ask_about_records_in_doubt(self) -> bool:
        """Once for a controller: every finished job whose record names
        one archive path under two digests has its run's evidence checked,
        as though asked (``request_evidence_check``). Nothing on such a
        record says which bytes are meant, both clients refuse it, and
        nobody should have to find the command first. Reading the records
        is all this costs; no file is hashed here."""
        if self._records_in_doubt_asked:
            return False
        self._records_in_doubt_asked = True
        from ..experiment import evidence_readiness
        asked: set[str] = set()
        try:
            for job in self.list():
                if job.status not in TERMINAL:
                    continue
                doubted = evidence_readiness.conflicts(job.result)
                if not doubted:
                    continue
                placed = (self._evidence_place(job.result or {})[1]
                          if job.status == "succeeded" else None)
                for directory in ([placed] if placed else sorted(
                        {os.path.dirname(path) for path in doubted})):
                    if directory not in asked:
                        asked.add(directory)
                        self.store.request_evidence_check(directory)
        except Exception as exc:  # noqa: BLE001 - the pass goes on
            self._monitor_note("records that name one archive under two "
                               "digests could not be looked for: "
                               f"{type(exc).__name__}: {exc}")
        return bool(asked)

    def evidence_published(self, run_directory: str, *,
                           as_it_stands: bool = False,
                           receipt: dict | None = None) -> None:
        """The evidence of ``run_directory`` was decided in THIS process,
        outside a pass (the route): the records that name the run are
        brought into line by the pass, now when no pass is running, else by
        the next one. ``receipt``: the archive that was answered."""
        self.store.request_evidence_check(
            run_directory, as_it_stands=as_it_stands, receipt=receipt)
        if self._merge_lock.acquire(blocking=False):
            try:
                self._apply_evidence_check_requests()
            finally:
                self._merge_lock.release()

    @staticmethod
    def _publish_archive_of_its_own(directory: str) -> dict:
        """The verified archive of ``directory``, by the one publication
        rule (``evidence_publication.publish``): the one that is there
        when it holds the run, else a new one beside the ones it has,
        replacing none. Returns the packager's receipt for it."""
        from ..experiment import evidence_publication
        return evidence_publication.publish(
            directory, patience=JobManager.PUBLICATION_PATIENCE_IN_A_PASS)[0]

    def _reconcile_one_shard_parent(self, parent: "Job") -> bool:
        rr = parent.requested_resources or {}
        attempt = (parent.result or {}).get("continuationAttempt")
        if isinstance(attempt, dict) and not rr.get("continuationJob"):
            # A continuation was about to be submitted, or was, and its
            # record is not linked here: the controller stopped in between,
            # or the scheduler did not answer. That attempt is finished
            # before anything else is derived, and nothing is merged, seeded,
            # or submitted beside it.
            return self._resume_continuation_attempt(parent, attempt)
        fanout = rr.get("judgeFanout")
        if isinstance(fanout, dict) and not fanout.get("merged"):
            # Judge fan-out phase (2026-07-23): worker jobs are judging;
            # the merge (and the final continuation) happen here.
            return self._reconcile_judge_fanout(parent)
        continuation_id = rr.get("continuationJob")
        if continuation_id:
            return self._follow_continuation(parent, str(continuation_id))
        children = [self.get(str(cid)) for cid in rr.get("shardChildren") or []]
        if any(child is None for child in children):
            missing = [cid for cid, child
                       in zip(rr.get("shardChildren") or [], children)
                       if child is None]
            if parent.status != "failed":
                parent.status = "failed"
                parent.error = ("sharded parent lost track of shard job "
                                f"record(s) {missing} — cannot derive state")
                parent.finished_at = time.time()
                parent.log(parent.error)
                self.store.update(parent)
                return True
            return False
        if parent.started_at is None:
            # A split run starts when its first part starts (issue #7): the
            # parent holds no scheduler job of its own, and its submission
            # time is ``created_at``.
            started = self._earliest_part_start(children)
            if started is not None:
                parent.started_at = started
                self.store.update(parent)
        effective = [self._shard_effective(child) for child in children]
        derived = derive_shard_parent_state([state for state, _ in effective])
        if derived == "succeeded":
            run_dirs = [run_dir for _, run_dir in effective]
            return self._merge_shard_parent(parent, children, run_dirs)
        if derived != parent.status:
            parent.status = derived
            if derived in TERMINAL:
                parent.finished_at = time.time()
                bad = [child.id for child, (state, _) in zip(children, effective)
                       if state in ("failed", "cancelled")]
                parent.error = (
                    f"shard job(s) {', '.join(bad)} ended without success — "
                    "the fan-out cannot complete; the other shards' partials "
                    "are intact" if bad else parent.error)
                parent.log(f"sharded run {derived}"
                           + (f": {parent.error}" if parent.error else ""))
            elif derived == "checkpointed":
                parent.log(
                    "one or more shards checkpointed (resumable) — Resume on "
                    "this parent resumes every checkpointed shard, or "
                    "auto-resume continues them when enabled")
            else:
                parent.log(f"shards → {derived}")
            self.store.update(parent)
            return True
        return False

    def _follow_continuation(self, parent: "Job", continuation_id: str) -> bool:
        """A run-first pipeline's post-merge continuation job carries the
        remaining stages; the parent adopts its terminal outcome — including
        the continuation's evidence bundle (external review 2026-07-22,
        finding 2): the app imports the PARENT's bundle, so the parent must
        carry the final pipeline evidence (judge outputs, analysis, ledger),
        not a run-only snapshot from merge time."""
        continuation = self.get(continuation_id)
        if continuation is None:
            return False
        if self._stop_outstanding(parent, continuation):
            return True
        state, run_dir = self._shard_effective(continuation)
        mapped = state if state in ("succeeded", "failed", "cancelled",
                                    "checkpointed") else "running"
        if mapped == "succeeded":
            # Judge fan-out handshake (2026-07-23): a pipeline continuation
            # that STOPPED at the evaluate stage carries the fan-out request
            # in its child record — the parent does not succeed; it submits
            # one worker job per distinct judge model and waits for the
            # merge.
            request = self._continuation_fanout_request(continuation)
            if request is not None:
                if self._cancel_asked(parent):
                    # The stages before the judging ran to their end under
                    # a cancel that was on record (the controller that
                    # linked their job stopped before it stopped the job,
                    # or the stop was never confirmed), or the cancel came
                    # once they had ended. Judges are fresh submissions:
                    # none is made (external review 2026-12-18, R1).
                    parent.status = "cancelled"
                    parent.finished_at = time.time()
                    parent.result = {
                        key: value for key, value
                        in (parent.result or {}).items()
                        if key != "cleanupIncomplete"}
                    parent.log(
                        "cancelled: a cancel is on record for this run, so "
                        "its judging step is not submitted. The stages "
                        f"that ran (continuation {continuation_id}) and "
                        "the merged run are kept")
                    self.store.update(parent)
                    return True
                return self._start_judge_fanout(parent, continuation_id,
                                                request)
            result = dict(parent.result or {})
            evidence = self._continuation_evidence(continuation)
            merge_cfg = (parent.requested_resources or {}).get("shardMerge") or {}
            if merge_cfg.get("packageEvidence", True) and evidence is None:
                # Evidence-as-success invariant (finding 4, 2026-07-23):
                # evidence packaging was REQUESTED, and the app imports the
                # PARENT's bundle — a parent stamped "succeeded" with no
                # evidence block looks imported while the pipeline outputs
                # stay on the cluster. That is a failed contract, reported
                # as one, with the recovery spelled out.
                pipeline_dir = (result.get("pipelineDirectory") or run_dir
                                or result.get("mergedRunDirectory")
                                or "<pipeline directory unknown>")
                parent.status = "failed"
                parent.error = (
                    "evidence_missing: the pipeline continuation "
                    f"{continuation_id} finished but returned no evidence "
                    "bundle, and evidence packaging was requested for this "
                    "submission. The pipeline outputs are intact on the "
                    f"cluster at {pipeline_dir} — package and import them "
                    "manually: on the server run `steerlab-server bundle "
                    f"evidence {pipeline_dir}`, then import the produced "
                    "bundle from the app (Runs → import evidence bundle)")
                parent.finished_at = time.time()
                result["continuationJob"] = continuation_id
                result["evidenceMissing"] = True
                if run_dir:
                    result["runDirectory"] = run_dir
                parent.result = result
                parent.log(parent.error)
                self.store.update(parent)
                return True
            parent.status = "succeeded"
            parent.finished_at = time.time()
            if run_dir:
                result["runDirectory"] = run_dir
            if evidence is not None:
                result["evidenceBundle"] = evidence
            result["continuationJob"] = continuation_id
            parent.result = result
            parent.log(f"pipeline continuation {continuation_id} succeeded"
                       + (f" → {run_dir}" if run_dir else "")
                       + (" — pipeline evidence bundle folded onto this parent"
                          if evidence is not None else ""))
            if evidence is not None and merge_cfg.get("packageEvidence", True):
                # The archive its job made is held to the pipeline as it is
                # before this record names it as evidence: a usable ledger
                # that says how the chain ended, every declared stage, and
                # the merged run, file by file. One that does not hold is
                # left where it is, and the record says what stands
                # instead (an independent review of this change,
                # 2026-12-18: only a replacement was checked, and the
                # first archive was taken as it came).
                merged = result.get("mergedRunDirectory")
                self._settle_place(
                    parent, result,
                    str(run_dir or self._packaged_directory(
                        result, str(merged or ""), merge_cfg)),
                    must_hold=[merged] if isinstance(merged, str) and merged else [],
                    first_word=True)
            self.store.update(parent)
            return True
        if mapped != parent.status:
            parent.status = mapped
            if mapped in TERMINAL:
                parent.finished_at = time.time()
                parent.error = continuation.error or parent.error
            parent.log(f"pipeline continuation {continuation_id} → {mapped}")
            self.store.update(parent)
            return True
        return False

    def _merge_shard_parent(self, parent: "Job", children: list["Job"],
                            run_dirs: list[str | None]) -> bool:
        """All shards succeeded: assemble the merged run. The merge REFUSES
        (loudly, partials intact) on any missing/duplicated cell; a refusal
        fails the parent with the merge's own words."""
        from ..experiment import sharding
        rr = parent.requested_resources or {}
        merge_cfg = rr.get("shardMerge") or {}
        if (parent.result or {}).get("runDirectory"):
            return False  # already merged (idempotency across ticks)
        parent.status = "merging"
        parent.log(f"all {len(children)} shard(s) succeeded — merging partials")
        self.store.update(parent)
        try:
            missing = [child.id for child, run_dir
                       in zip(children, run_dirs) if not run_dir]
            if missing:
                raise sharding.ShardMergeError(
                    "shard merge refused: shard job(s) "
                    f"{', '.join(missing)} recorded no run directory — "
                    "reconcile their child records first")
            merged = self._adopt_or_finish_prior_merge(
                parent, children, [str(d) for d in run_dirs], merge_cfg)
            if merged is None:
                # Only a literal true, set by `accept_mixed_merge`, which
                # also wrote the acceptance the run then carries: when it
                # was given, what it named, and what it was given for. A
                # mark with no acceptance beside it accepts nothing (it
                # would merge whatever the shards show), and the merge is
                # held again.
                accepted = (parent.result or {}).get("mergeAccepted")
                if not (merge_cfg.get("acceptMixedEnvironment") is True
                        and isinstance(accepted, dict) and accepted):
                    accepted = False
                merged = sharding.merge_shard_runs(
                    str(merge_cfg.get("experiment") or ""),
                    [str(d) for d in run_dirs],
                    root=str(merge_cfg.get("targetRoot") or ""),
                    accept_mixed_environment=accepted,
                    shard_job_ids=[child.id for child in children],
                    # The parent record's id, explicitly: the merge runs on
                    # the controller's monitor thread, where the env fallback
                    # would stamp the CONTROLLER's own Slurm allocation into
                    # every merged run's config.json (the stale-jobId bug,
                    # 2026-08-06). It is also how a later controller finds
                    # this parent's directory again (above).
                    job_id=parent.id,
                    log=parent.log)
            if merge_cfg.get("verb") == "pipeline":
                # Evidence packaging is DEFERRED for pipelines (external
                # review 2026-07-22, finding 2): the bundle the app imports
                # must be the FINAL pipeline evidence (judge outputs,
                # analysis, ledger), which exists only after the remaining
                # stages complete — a merged-RUN bundle stored here would
                # look imported while the judgments stayed on the cluster.
                return self._start_pipeline_continuation(
                    parent, merged, merge_cfg)
            result = dict(parent.result or {})
            result["runDirectory"] = merged
            if merge_cfg.get("packageEvidence", True):
                # By the one publication rule, validated before it has a
                # name (`_settle_place`): an archive an earlier controller
                # made of this run and never recorded is taken when it
                # holds the run, and never written over. The run is merged
                # either way; an archive that cannot be written is owed,
                # said on the record, and tried again.
                # The run is what its parts just made: that is on record
                # before its archive is attempted.
                self._establish_from_parts(
                    merged, merged,
                    proved=self._parts_proved.pop(os.path.realpath(merged), None))
                self._settle_place(parent, result, merged, must_hold=[],
                                   first_word=True)
            parent.status = "succeeded"
            parent.finished_at = time.time()
            parent.result = result
            parent.log(f"sharded run complete → {merged}")
            self.store.update(parent)
            return True
        except ContinuationUnconfirmed:
            # The merge is done and recorded; whether its continuation was
            # submitted is not known yet. Said on the record where it was
            # raised; the job waits, ``merging``, for the scheduler's answer.
            return True
        except ContinuationWithdrawn:
            # A cancel was on record before the hand-over: nothing was
            # submitted, and the run is cancelled, as its log says.
            return True
        except sharding.ShardEnvironmentHeld as exc:
            # Not a fault: the shards ran under different environments and
            # the merge waits for the researcher. The job stops with what it
            # waits for ON THE RECORD (``result.mergeHeld``), which is what a
            # client reads to offer the acceptance, and is not looked at
            # again until one arrives (`accept_mixed_merge`).
            parent.status = "failed"
            parent.error = str(exc)
            parent.finished_at = time.time()
            result = dict(parent.result or {})
            # An acceptance already on the record did not cover this (the
            # shards' files changed since, or the record named less): it is
            # no longer the job's, and the next one answers what is shown
            # now.
            earlier = result.pop("mergeAccepted", None)
            if merge_cfg.pop("acceptMixedEnvironment", None) is not None:
                parent.requested_resources = {**rr, "shardMerge": merge_cfg}
            if earlier is not None:
                parent.log(
                    "the difference accepted earlier ("
                    + (", ".join(sharding.needs_named(
                        {"needsAcceptance": earlier.get("differences")})
                        if isinstance(earlier, dict) else []) or "none named")
                    + ") does not cover what the shards now show; the merge "
                    "is held again")
            result["mergeHeld"] = {
                "reason": "mixedShardEnvironment",
                "differences": exc.differences,
                "needsAcceptance": exc.needs_acceptance,
                "shardConditions": exc.shard_conditions,
                "repairAction": exc.repair_action,
                # What an acceptance is given for (`sharding.review_of`).
                "review": exc.review}
            parent.result = result
            parent.log(str(exc))
            self.store.update(parent)
            return True
        except sharding.ShardMergeError as exc:
            parent.status = "failed"
            parent.error = str(exc)
            parent.finished_at = time.time()
            parent.log(str(exc))
            self.store.update(parent)
            return True
        except Exception as exc:  # noqa: BLE001 - surfaced on the parent
            parent.status = "failed"
            parent.error = f"shard merge failed: {type(exc).__name__}: {exc}"
            parent.finished_at = time.time()
            parent.log(parent.error)
            self.store.update(parent)
            return True

    def accept_mixed_merge(self, job_id: str, *, at: float | None = None,
                           review: str | None = None) -> dict:
        """The researcher accepts that a fan-out's shards ran under
        different environments: its parent job, stopped by a held merge
        (``result.mergeHeld``), goes back to ``merging`` with the acceptance
        on its record, and the monitor merges the kept shards on its next
        pass (``_reconcile_shard_parents``), recording what differed and the
        acceptance in the run. Nothing is merged here.

        The acceptance is for what the held record shows
        (``mergeHeld.review``, ``sharding.review_of``), and is recorded with
        it: the merge is held again if the shards show something else by
        then. ``review`` is what the accepting client was shown, when it
        says; one that is not what the merge waits on now is refused.

        The change is conditional (``DurableJobStore.change_if_still``): the
        stored record is moved to ``merging`` only while it still waits on
        that review, and it is the stored record that is changed, never one
        read earlier and written back. Two acceptances at once are one
        acceptance and one refusal, and an acceptance that arrives after the
        monitor has merged the job changes nothing. This takes no lock of
        the monitor's (the pass that applies a recorded acceptance already
        holds ``_merge_lock``, which is not re-entrant), so an acceptance
        over the route never waits for a pass.

        Raises ``KeyError`` for an unknown job and :class:`MergeAcceptRefused`
        for one that is not waiting for this."""
        from ..experiment import sharding
        parent, held = self.held_merge(job_id)
        shown = self._review_shown(held)
        needs = sharding.needs_named(held)
        if review is not None and review != shown:
            raise MergeAcceptRefused(
                f"what the merge of job {job_id} waits on is not what was "
                "reviewed: it has changed since. Nothing was accepted; read "
                "what the merge is held on now, and accept that")
        accepted_at = time.strftime(
            # ``at`` is when another process recorded the acceptance.
            "%Y-%m-%dT%H:%M:%SZ",
            time.gmtime(at) if at is not None else time.gmtime())

        def accept(record: dict) -> dict:
            # The record as the store holds it now. Another acceptance, or
            # the monitor's pass, may have moved the job on since it was
            # read above (external review 2026-12-18, F2): it is accepted
            # only while it still waits, on the same review, and whatever
            # else the record has gained is kept.
            waiting = self._held_or_refuse(
                job_id, record["status"], record["error"], record["result"],
                record["requestedResources"])
            if self._review_shown(waiting) != shown:
                raise MergeAcceptRefused(
                    f"what the merge of job {job_id} waits on is not what "
                    "was reviewed: it has changed since. Nothing was "
                    "accepted; read what the merge is held on now, and "
                    "accept that")
            resources = record["requestedResources"]
            result = {key: value for key, value in record["result"].items()
                      if key != "mergeHeld"}
            result["mergeAccepted"] = {
                "at": accepted_at, "differences": needs, "review": shown}
            return {"status": "merging", "error": None, "finishedAt": None,
                    "result": result,
                    "requestedResources": {
                        **resources,
                        "shardMerge": {**(resources.get("shardMerge") or {}),
                                       "acceptMixedEnvironment": True}}}

        written = self.store.change_if_still(parent.id, accept)
        if written is None:
            raise KeyError(job_id)
        # What the store now holds, in memory, the status last: the
        # monitor's pass looks at a job only once it is no longer terminal,
        # and then finds the whole acceptance.
        parent.requested_resources = written["requestedResources"]
        parent.result = written["result"]
        parent.error = None
        parent.finished_at = None
        parent.status = "merging"
        parent.log("the researcher accepted that the shards ran under different "
                   f"environments ({', '.join(needs)}) — merging the kept shards")
        return {"ok": True, "jobId": parent.id, "status": "merging",
                "accepted": needs}

    @staticmethod
    def _review_shown(held: dict) -> str:
        """The review a held merge's record names; one written before the
        review was named is named from what it shows."""
        from ..experiment import sharding
        shown = held.get("review")
        if isinstance(shown, str) and shown:
            return shown
        return sharding.review_of(held.get("differences"),
                                  sharding.needs_named(held),
                                  held.get("shardConditions"))

    def _apply_merge_acceptance_requests(self) -> int:
        """Apply the acceptances another process recorded in the store
        (``DurableJobStore.request_merge_acceptance``) to the held merges
        this controller knows. Every request is answered once and then
        cleared: one for a job whose merge is not held, or that cannot be
        applied, is dropped with a line in that job's log (the monitor's,
        for a job this controller does not know), and never kept for a later
        hold of the same job. Nothing here stops the pass that follows."""
        try:
            requests = self.store.merge_acceptance_requests()
        except Exception as exc:  # noqa: BLE001 - the merge pass goes on
            self._monitor_note("recorded merge acceptances could not be read: "
                               f"{type(exc).__name__}: {exc}")
            return 0
        applied = 0
        for job_id, requested_at, review in requests:
            try:
                self.accept_mixed_merge(job_id, at=requested_at, review=review)
                applied += 1
            except KeyError:
                self._monitor_note("a recorded merge acceptance names job "
                                   f"{job_id}, which this controller does "
                                   "not know; dropped")
            except Exception as exc:  # noqa: BLE001 - answered, then cleared
                said = (str(exc) if isinstance(exc, MergeAcceptRefused)
                        else f"{type(exc).__name__}: {exc}")
                try:
                    job = self.get(job_id)
                    if job is not None:
                        job.log(f"a recorded acceptance was not applied: {said}")
                except Exception:  # noqa: BLE001 - the log is a store write
                    pass
            try:
                self.store.clear_merge_acceptance(job_id)
            except Exception as exc:  # noqa: BLE001 - answered again next pass
                self._monitor_note(
                    f"the recorded merge acceptance for job {job_id} could "
                    f"not be cleared: {type(exc).__name__}: {exc}")
        return applied

    def held_merge(self, job_id: str) -> tuple["Job", dict]:
        """The split run's job whose merge waits for an acceptance, and what
        it waits on (``result.mergeHeld``). Changes nothing. Raises
        ``KeyError`` for an unknown job and :class:`MergeAcceptRefused` for
        one that is not waiting."""
        parent = self.get(job_id)
        if parent is None:
            raise KeyError(job_id)
        return parent, self._held_or_refuse(
            job_id, parent.status, parent.error, parent.result or {},
            parent.requested_resources or {})

    @staticmethod
    def _held_or_refuse(job_id: str, status: str, error: str | None,
                        result: dict, rr: dict) -> dict:
        """What a job's record says its merge waits on, or the refusal for
        one that is not waiting. One reading for the controller's memory
        (``held_merge``) and for the stored record an acceptance is made to
        (``accept_mixed_merge``)."""
        merge_cfg = dict(rr.get("shardMerge") or {})
        if not rr.get("shardChildren"):
            raise MergeAcceptRefused(
                f"job {job_id} is not a run that was split into parts, so "
                "there is no merge to accept; give the id of the split run's "
                "own job")
        held = result.get("mergeHeld")
        if not isinstance(held, dict):
            if result.get("runDirectory"):
                raise MergeAcceptRefused(
                    f"job {job_id} is already merged ({result['runDirectory']})")
            if merge_cfg.get("acceptMixedEnvironment") is True:
                raise MergeAcceptRefused(
                    f"the mixed environment of job {job_id} has already been "
                    f"accepted, and the job is {status}")
            raise MergeAcceptRefused(
                f"job {job_id} is not waiting for an acceptance (it is "
                f"{status}"
                + (f": {error}" if error else "") + ")")
        return held

    def _adopt_or_finish_prior_merge(self, parent: "Job", children: list["Job"],
                                     run_dirs: list[str],
                                     merge_cfg: dict) -> str | None:
        """A parent still non-terminal with every shard succeeded may already
        HAVE a merged run: a controller that died after assembling it but
        before recording it (``merging`` is what the store still says), or —
        the 2026-09-05 case, under the pre-staging merge — one that died with
        the records written and the report not. The merge stamps the parent's
        id into every run it assembles, so those directories are findable.
        Adopt a complete one; finish a half-written one in place (adding only
        the missing files); fall back to a fresh merge only when neither is
        possible, leaving a torn directory as it is and saying so. Returns the
        merged run directory, or None for "merge afresh"."""
        from ..experiment import sharding
        name = str(merge_cfg.get("experiment") or "")
        root = str(merge_cfg.get("targetRoot") or "")
        candidates = sharding.find_merged_runs_for_job(name, root, parent.id)
        refused: set[str] = set()
        for path, complete in candidates:
            if not complete:
                continue
            # A report is there. It is the run's only where that was
            # verified: a merge renames a whole directory into place, but a
            # controller that died while FINISHING a half-written one may
            # have left the report's name over the first bytes of a copy
            # (a filesystem that refuses hard links). The whole directory,
            # report included, is held to the shards before it is adopted,
            # and whatever it lacks is added (external review 2026-12-18,
            # C3).
            proved: set = set()
            try:
                added = sharding.complete_merged_run(
                    name, path, run_dirs, root=root,
                    shard_job_ids=[child.id for child in children],
                    log=parent.log, even_if_complete=True, proved=proved)
            except sharding.ShardMergeError as exc:
                refused.add(path)
                parent.log(f"{path} is a previous merge of this parent with "
                           "a report.json, and it is not what the shards "
                           f"rebuild: {exc} — that directory is left exactly "
                           "as it is (it is not taken for a finished run)")
                continue
            # An earlier controller wrote this directory: what is put on
            # record as the parts' word is what was held to them just now.
            self._parts_proved[os.path.realpath(path)] = proved
            parent.log(f"adopting {path}: a previous merge of this parent "
                       "completed, but the controller died before it was "
                       "recorded here — nothing is merged twice"
                       + (f" (added what it lacked: {', '.join(added)})"
                          if added else ""))
            if added:
                result = dict(parent.result or {})
                result["mergeRepaired"] = {
                    "runDirectory": path, "added": added,
                    "repairedAt": time.time(),
                    "evidenceChecked": {"at": time.time(),
                                        "outcome": "packagedAfterRepair"}}
                parent.result = result
            return path
        for path, _complete in candidates:
            if path in refused:
                continue
            parent.log(f"{path} is a previous merge of this parent that the "
                       "controller died under (records written, no "
                       "report.json) — finishing it in place rather than "
                       "merging again beside it")
            proved = set()
            try:
                added = sharding.complete_merged_run(
                    name, path, run_dirs, root=root,
                    shard_job_ids=[child.id for child in children],
                    log=parent.log, proved=proved)
            except sharding.ShardMergeError as exc:
                parent.log(f"{exc} — that directory is left exactly as it is "
                           "(it is not a run) and a fresh merge is assembled")
                continue
            self._parts_proved[os.path.realpath(path)] = proved
            result = dict(parent.result or {})
            # This parent has no archive yet: the merge that called this
            # packages the finished run next (a pipeline's continuation
            # packages its own), so there is none from before the repair to
            # compare with it, and the record says so.
            result["mergeRepaired"] = {
                "runDirectory": path, "added": added,
                "repairedAt": time.time(),
                "evidenceChecked": {"at": time.time(),
                                    "outcome": "packagedAfterRepair"}}
            parent.result = result
            return path
        return None

    def _start_pipeline_continuation(self, parent: "Job", merged: str,
                                     merge_cfg: dict) -> bool:
        """Seed a pipeline directory whose run stage is the merged run and
        submit ONE ordinary continuation job (`bundle execute --verb
        pipeline`) for the remaining stages — the pipeline's own resume
        machinery skips the completed run stage. No remaining stages: the
        seeded pipeline directory IS the final artifact, so its evidence is
        packaged here and the parent succeeds. With remaining stages the
        evidence is packaged by the continuation over the finished pipeline
        directory and folded onto this parent when it completes
        (``_follow_continuation``) — never the merged run's partial story.

        One pipeline directory per run, whenever the controller stops
        (external review 2026-12-18, F1): the directory is reserved and
        recorded on the parent BEFORE it is filled, so a controller that
        comes back fills or adopts that one. Before, each return seeded
        another, and a run was left with two."""
        from ..experiment import sharding
        name = str(merge_cfg.get("experiment") or "")
        target = str(merge_cfg.get("targetRoot") or "")
        # A continuation an older controller submitted and never linked is
        # looked for before a pipeline directory is made: it has its own.
        if self._adopt_earlier_continuation(
                parent, self.CONTINUATION_AFTER_MERGE, merged=merged):
            return True
        result = dict(parent.result or {})
        recorded = result.get("pipelineDirectory")
        if (isinstance(recorded, str) and recorded and os.path.isdir(recorded)
                and result.get("mergedRunDirectory") == merged):
            pipeline_dir = recorded
            parent.log(f"continuing with the pipeline directory {pipeline_dir}, "
                       "recorded for this run before the controller stopped: "
                       "no second one is made")
        else:
            pipeline_dir = sharding.reserve_pipeline_directory(name, target)
            result["mergedRunDirectory"] = merged
            # The pipeline directory is stamped up front (finding 4,
            # 2026-07-23) so an evidence_missing failure can name the exact
            # path an operator packages by hand.
            result["pipelineDirectory"] = pipeline_dir
            parent.result = result
            self.store.update(parent)
        _dir, remaining = sharding.seed_pipeline_directory(
            name, target, merged, job_id=parent.id, log=parent.log,
            into=pipeline_dir)
        if merge_cfg.get("packageEvidence", True) and self._evidence_baseline(
                pipeline_dir) is None:
            # The merged run is what its parts just made: on record before
            # the later stages run, so the pipeline's archive is held to it
            # when the chain ends.
            self._establish_from_parts(
                pipeline_dir, merged,
                proved=self._parts_proved.pop(os.path.realpath(merged), None))
        if not remaining:
            if merge_cfg.get("packageEvidence", True):
                # The pipeline's archive holds its merged run, or it is not
                # published (`_settle_place`).
                self._settle_place(parent, result, pipeline_dir,
                                   must_hold=[merged], first_word=True)
            parent.status = "succeeded"
            parent.finished_at = time.time()
            result["runDirectory"] = pipeline_dir
            parent.result = result
            parent.log(f"sharded pipeline complete (run only) → {pipeline_dir}")
            self.store.update(parent)
            return True
        parent.log(f"merge complete → {merged}")
        continuation = self._submit_pipeline_continuation(
            parent, pipeline_dir, name, merge_cfg,
            bundle_subdir=self.CONTINUATION_AFTER_MERGE,
            log_line=(f"pipeline continuation of sharded run {parent.id}: "
                      f"remaining stage(s) {', '.join(remaining)} over the "
                      "merged run"))
        parent.log(f"remaining pipeline stage(s) {', '.join(remaining)} "
                   f"submitted as {continuation.id} "
                   f"(Slurm {continuation.executor_job_id})")
        return True

    # --- a continuation an older controller left (review 2026-12-18, R2) ------
    #
    # Up to release 0.9.26 a continuation was submitted, its record stored,
    # and the link written on the split run's record last, with no attempt
    # on record. A controller of that release that stopped between the
    # record and the link left a job in the scheduler whose record names its
    # split run (``parentJob``), and a split run that names nothing. The
    # attempt machinery below finds no attempt there, so before anything is
    # submitted for a split run with neither attempt nor link the store is
    # searched for such a record.

    #: The submission subdirectory of each step's continuation: where its
    #: sbatch script is written, and so what a stored record's
    #: ``scriptPath`` says about which step it belongs to.
    CONTINUATION_AFTER_MERGE = "slurm-continuation"
    CONTINUATION_AFTER_JUDGING = "slurm-continuation-postjudge"

    def _earlier_continuations(self, parent: "Job", step: str) -> list["Job"]:
        """The continuation records in the store that name ``parent``, that
        it does not link, and that belong to ``step``, oldest first.

        A split run has at most two generations of continuation: the one
        after the merge and, when that one stopped at a judging step, the
        one after the judge merge. A record belongs to the step its script
        was written for; one whose script is not on record could belong to
        either, and counts. The earlier generation a judging run already
        names (``judgeFanout.generationContinuation``) is never a
        candidate, and neither is a resubmission, which is a link in the
        chain of the record it continues."""
        rr = parent.requested_resources or {}
        fanout = rr.get("judgeFanout")
        known = {str(value) for value in (
            (fanout.get("generationContinuation")
             if isinstance(fanout, dict) else None),
            rr.get("continuationJob"),
            (parent.result or {}).get("continuationJob")) if value}
        steps = {self.CONTINUATION_AFTER_MERGE, self.CONTINUATION_AFTER_JUDGING}
        found: list[Job] = []
        for job in self.list():
            if (job.kind != "study-submit-bundle-continuation"
                    or job.id in known or job.id == parent.id):
                continue
            resources = job.requested_resources or {}
            if parent.id not in (resources.get("parentJob"),
                                 (job.result or {}).get("parentJob")):
                continue
            if resources.get("resubmitOf"):
                continue
            script = resources.get("scriptPath")
            written_for = (os.path.basename(os.path.dirname(script))
                           if isinstance(script, str) and script else None)
            if written_for in steps and written_for != step:
                continue
            found.append(job)
        return sorted(found, key=lambda job: (job.created_at, job.id))

    def _continuation_works_in(self, parent: "Job",
                               continuation: "Job") -> str | None:
        """The pipeline directory a stored continuation works in, where its
        records say: its own result once it has reported, else the resume
        pointer written for it before it was submitted."""
        from ..experiment import resume as resume_mod
        for source in (continuation.result or {},
                       (continuation.result or {}).get("result") or {}):
            value = source.get("runDirectory") if isinstance(source, dict) else None
            if isinstance(value, str) and value:
                return value
        records_dir = str((continuation.requested_resources or {}).get(
            "recordsDirectory") or (parent.requested_resources or {}).get(
            "recordsDirectory") or "")
        if not records_dir:
            return None
        try:
            pointer = resume_mod.read_pointer(resume_mod.pointer_path_for_record(
                os.path.join(records_dir, f"{continuation.id}.json")))
        except Exception:  # noqa: BLE001 - unreadable is "not on record"
            return None
        value = (pointer or {}).get("runDirectory")
        return value if isinstance(value, str) and value else None

    def _adopt_earlier_continuation(self, parent: "Job", step: str, *,
                                    merged: str | None = None,
                                    pipeline_dir: str | None = None) -> bool:
        """Before a continuation is submitted for a split run that has
        neither an attempt nor a link: link the one the store already holds
        for this step, or stop the run for a person when it holds several.
        Returns False when it holds none, and the step goes on as a first
        one.

        One record that fits is the run's continuation: it is linked, and
        nothing is submitted. Several, or one that works in another
        pipeline directory than the run's own, cannot be told apart here:
        which of them holds the run's evidence is a person's to say, so
        nothing is linked, submitted, or stopped, and the run fails with
        the jobs named and what to do about them."""
        earlier = self._earlier_continuations(parent, step)
        if not earlier:
            return False
        works_in = {job.id: self._continuation_works_in(parent, job)
                    for job in earlier}
        [only] = earlier if len(earlier) == 1 else [None]
        elsewhere = (
            only is not None and pipeline_dir and works_in[only.id]
            and os.path.realpath(works_in[only.id])
            != os.path.realpath(pipeline_dir))
        if only is not None and not elsewhere:
            result = dict(parent.result or {})
            if merged and not result.get("mergedRunDirectory"):
                result["mergedRunDirectory"] = merged
            if works_in[only.id] and not result.get("pipelineDirectory"):
                result["pipelineDirectory"] = works_in[only.id]
            parent.result = result
            self._link_continuation(parent, only)
            parent.log(
                f"pipeline continuation {only.id} "
                f"({self._scheduler_job_words(only)}) is in the job store, "
                "submitted for "
                "this run by an earlier controller that stopped before it "
                "linked it; its record is linked here, and nothing was "
                "submitted")
            self._stop_outstanding(parent, only)
            return True
        jobs = [{"jobId": job.id,
                 "schedulerJobId": (str(job.executor_job_id)
                                    if job.executor_job_id else None),
                 "status": job.status,
                 "pipelineDirectory": works_in[job.id]}
                for job in earlier]
        named = ", ".join(
            f"{entry['jobId']} (Slurm {entry['schedulerJobId'] or 'id not on record'}"
            + (f", working in {entry['pipelineDirectory']}"
               if entry["pipelineDirectory"] else "") + ")"
            for entry in jobs)
        ids = ",".join(entry["schedulerJobId"] for entry in jobs
                       if entry["schedulerJobId"])
        look = (f"look at them in the scheduler (`sacct -j {ids}`)" if ids
                else "look for them in the scheduler")
        why = ("more than one job in the job store was submitted for this "
               "run's remaining pipeline stages"
               if len(jobs) > 1 else
               "the job in the job store that was submitted for this run's "
               "remaining pipeline stages works in another pipeline "
               f"directory than the run's own ({pipeline_dir})")
        parent.status = "failed"
        parent.error = (
            f"continuation_review: {why}: {named}. SteerLab cannot tell "
            "which of them holds this run's results, so it linked none of "
            "them and stopped none of them. Nothing was submitted. To "
            f"repair: {look}, cancel each one that should not run (cancel "
            "that job by its id), and let the one you keep finish; its "
            "results are in the pipeline directory named above, which "
            "`steerlab-server bundle evidence <that directory>` packages "
            "for import. Or cancel them all and submit the study again. "
            "The merged run and the shard partials are kept")
        parent.finished_at = time.time()
        result = dict(parent.result or {})
        if merged and not result.get("mergedRunDirectory"):
            result["mergedRunDirectory"] = merged
        result["continuationReview"] = {"step": step, "jobs": jobs}
        parent.result = result
        parent.log(parent.error)
        self.store.update(parent)
        return True

    def _stop_outstanding(self, parent: "Job", continuation: "Job") -> bool:
        return self._stop_outstanding_jobs(parent, [continuation],
                                           "pipeline continuation")

    def _stop_outstanding_jobs(self, parent: "Job", jobs: list["Job"],
                               what: str) -> bool:
        """Carry out a cancel that is on the run's record while a job it
        links (its continuation, a judge worker) is still live. Returns
        whether a stop was asked for.

        The cancel arrived while the continuation was on its way to the
        scheduler, when there was nothing to stop, and the controller that
        linked the job may have stopped before it stopped the job. Whoever
        finds the two together stops the job: the record is the request, so
        it survives a restart (external review 2026-12-18, R1). A stop the
        scheduler did not confirm is on record too (``cleanupIncomplete``),
        and is asked again by ``_retry_incomplete_cleanups`` until it is:
        nothing is asked twice in one pass."""
        if parent.status in TERMINAL or not self._cancel_asked(parent):
            return False
        pending = [str(cid) for cid in
                   (((parent.result or {}).get("cleanupIncomplete") or {})
                    .get("pendingCancel") or [])]
        ask = [job for job in jobs
               if self._chain_is_live(job) and job.id not in pending]
        if not ask:
            return False
        parent.log(f"a cancel is on record for this run, and its {what} "
                   + ", ".join(f"{job.id} ({self._scheduler_job_words(job)})"
                               for job in ask)
                   + (" is" if len(ask) == 1 else " are")
                   + " still in the scheduler: stopping it")
        try:
            self.cancel(parent.id)
        except Exception as exc:  # noqa: BLE001 - asked again, see below
            # The job is linked and running. A caller that let this out
            # would mark the run failed over it, and a failed run is not
            # looked at again. The cancel is still on record and the link
            # is written, so the next pass comes here and asks again.
            parent.log("the stop could not be asked for "
                       f"({type(exc).__name__}: {str(exc)[:200]}); it is "
                       "asked again on the next pass")
        return True

    @staticmethod
    def _scheduler_job_words(job: "Job") -> str:
        """``Slurm <id>``, or words for a record that holds no id."""
        return (f"Slurm {job.executor_job_id}" if job.executor_job_id
                else "no scheduler id on its record")

    def _withdraw_continuation(self, parent: "Job", why: str) -> None:
        """A cancel is on record and the scheduler has no job for the run's
        remaining stages: none is submitted, and the run is cancelled."""
        parent.result = {key: value for key, value
                         in (parent.result or {}).items()
                         if key != "continuationAttempt"}
        parent.status = "cancelled"
        parent.finished_at = time.time()
        parent.log(f"cancelled: {why}, and none is submitted. The merged "
                   "run and the shard partials are kept")
        self.store.update(parent)
        self._continuation_notes.pop(parent.id, None)

    # --- one continuation per pipeline step (external review 2026-12-18, F1) --
    #
    # A continuation was submitted, its record stored, and only then linked
    # on the split run's record, in three steps with nothing on record
    # between them. A controller that stopped after the scheduler took the
    # job, or after the record was stored, came back and submitted another.
    #
    # The attempt is now on the split run's record BEFORE the scheduler is
    # asked (``result.continuationAttempt``): the continuation's id, and the
    # job name it is submitted under, which the scheduler can be searched
    # for. Whoever finds an attempt with no link finishes it
    # (``_resume_continuation_attempt``), as a held part's attempt is
    # (``_submit_held_part``) and a resubmission's claim is
    # (``_resolve_stale_claim``).

    def _submit_pipeline_continuation(self, parent: "Job", pipeline_dir: str,
                                      name: str, merge_cfg: dict, *,
                                      bundle_subdir: str,
                                      log_line: str) -> "Job":
        """Submit ONE ordinary `bundle execute --verb pipeline` continuation
        for ``pipeline_dir``'s remaining stages, attach it as the parent's
        ``continuationJob``, store the parent, and return the continuation's
        record. Shared by the post-merge continuation and the
        post-judge-merge continuation.

        Raises :class:`ContinuationUnconfirmed` when the scheduler did not
        answer: the attempt stays on the parent's record, and nothing more is
        submitted until the scheduler says whether that one landed. Any other
        failure to submit is the scheduler's answer, and is raised as it
        was."""
        child_id = uuid.uuid4().hex[:12]
        attempt = {
            "childId": child_id,
            # Findable in the scheduler's own records (``--job-name``).
            "submissionName": f"slct-{child_id}",
            "at": time.time(),
            "pipelineDirectory": pipeline_dir,
            "experiment": name,
            "bundleSubdirectory": bundle_subdir,
            "logLine": log_line,
        }
        bundle = self._prepare_continuation_bundle(parent, attempt, merge_cfg)
        attempt["scriptPath"] = bundle.script_path
        # On record BEFORE sbatch runs, with everything the caller changed
        # (a judge merge's ``merged`` mark) in the same write.
        parent.result = {**(parent.result or {}), "continuationAttempt": attempt}
        self.store.update(parent)
        return self._hand_over_continuation(parent, attempt, bundle)

    def _prepare_continuation_bundle(self, parent: "Job", attempt: dict,
                                     merge_cfg: dict):
        """The attempt's resume pointer and sbatch script, written again as
        they were when asked again: nothing here reaches the scheduler."""
        from ..experiment import resume as resume_mod
        from .executors import SlurmResources
        from .submissions import _bundle_execute_command
        name = str(attempt.get("experiment") or "")
        pipeline_dir = str(attempt.get("pipelineDirectory") or "")
        child_id = str(attempt.get("childId") or "")
        target = str(merge_cfg.get("targetRoot") or "")
        rr = parent.requested_resources or {}
        records_dir = str(rr.get("recordsDirectory") or "")
        record_path = os.path.join(records_dir, f"{child_id}.json")
        resume_mod.write_pointer(
            resume_mod.pointer_path_for_record(record_path), pipeline_dir,
            verb="pipeline", experiment=name)
        # The submission's prompt reading (issue #6), as the shards ran it:
        # the continuation is a job of the same submission, never re-planned.
        plan = merge_cfg.get("promptReadingPlan")
        command = _bundle_execute_command(
            str(merge_cfg.get("bundlePath") or ""), verb="pipeline",
            target_root=target, dtype=str(merge_cfg.get("dtype") or "auto"),
            device=merge_cfg.get("device"),
            prompts_path=merge_cfg.get("promptsPath"), source_path=None,
            package_evidence=bool(merge_cfg.get("packageEvidence", True)),
            record_path=record_path,
            prompt_reading_plan=plan if isinstance(plan, dict) else None)
        resource_fields = {f.name for f in
                           SlurmResources.__dataclass_fields__.values()}
        resources = SlurmResources(**{k: v for k, v in rr.items()
                                      if k in resource_fields})
        return self._slurm().create_bundle(
            os.path.join(str(merge_cfg.get("submissionDirectory")
                             or os.path.dirname(records_dir)),
                         str(attempt.get("bundleSubdirectory") or "")),
            command, env={"STEERLAB_JOB_ID": child_id}, resources=resources,
            metadata={"kind": "studyBundleSubmission", "experiment": name,
                      "verb": "pipeline", "parentJob": parent.id,
                      "continuationOf": "shardedRun",
                      "recordsDirectory": records_dir})

    #: How long after a continuation was last handed to the scheduler its
    #: absence there is not yet believed. An sbatch that was abandoned, or
    #: whose controller stopped under it, can still be taken afterwards, and
    #: a scheduler too slow to answer it is too slow to list it: accounting
    #: then answers "no such job" about one that is on its way. The same
    #: length as a resubmission claim's (``RESUBMIT_CLAIM_STALE_SECONDS``):
    #: no live sbatch call outlasts it.
    CONTINUATION_SETTLE_SECONDS = DurableJobStore.RESUBMIT_CLAIM_STALE_SECONDS

    def _hand_over_continuation(self, parent: "Job", attempt: dict,
                                bundle) -> "Job":
        """sbatch the attempt under its name, then store and link its
        record. The attempt is on the parent's record already.

        The cancel on the run's record is read on both sides of the
        scheduler (external review 2026-12-18, R1). Before: a hand-over is
        made only when the scheduler has no job for this attempt (the first
        one, or one the scheduler said it never took), so a cancel that is
        on record by then means nothing is submitted, and
        :class:`ContinuationWithdrawn` is raised over a run marked
        cancelled. After: a cancel that arrived while the scheduler was
        taking the job is carried out on the job just linked."""
        if self._cancel_asked(parent):
            self._withdraw_continuation(
                parent, "a cancel was asked for before the pipeline's "
                        "remaining stages were handed to the scheduler")
            raise ContinuationWithdrawn(parent.id)
        try:
            slurm_id = self._submit_under_name(
                bundle, str(attempt.get("submissionName") or ""))
        except Exception as exc:  # noqa: BLE001 - classified below
            from .executors import submit_refusal_kind
            # sbatch that could not reach the scheduler has said nothing
            # about the job, as for a judge worker (a third review of this
            # change, 2026-12-18: a run whose judges had merged was failed
            # as "merge refused" on it).
            if (getattr(exc, "answered", True) and submit_refusal_kind(
                    str(exc)) != "retryLater"):
                # A refusal is an answer: nothing landed, and the attempt is
                # over. The caller fails the run with the scheduler's words,
                # as it did.
                parent.result = {key: value for key, value
                                 in (parent.result or {}).items()
                                 if key != "continuationAttempt"}
                self.store.update(parent)
                raise
            # Unanswered is not "not taken": sbatch may have accepted it
            # before the wait ran out. The attempt stays on record.
            message = str(exc).strip() or type(exc).__name__
            self._continuation_note(
                parent, "unanswered",
                "the scheduler did not answer when the pipeline's remaining "
                f"stages were submitted ({message[:200]}); the job may have "
                "been taken. SteerLab asks the scheduler for it by name "
                "before it submits anything, and submits again only if the "
                "scheduler has no such job")
            raise ContinuationUnconfirmed(message) from exc
        continuation = self._record_continuation(parent, attempt, str(slurm_id))
        self._link_continuation(parent, continuation)
        self._stop_outstanding(parent, continuation)
        return continuation

    # --- an attempt, whoever it is for ----------------------------------------
    #
    # A pipeline continuation and a judge worker are submitted by the same
    # rules (external review 2026-12-18, C1): the attempt is on the run's
    # record before sbatch runs, with the id its job will have, the name it
    # is submitted under, and when it was handed over; sbatch is given that
    # name; and whoever finds an attempt with no job named for it looks for
    # the job by identity before anything is submitted.

    def _submit_under_name(self, bundle, name: str) -> str:
        """sbatch ``bundle`` under ``name``, which the scheduler can be
        searched for. Raises what the executor raised: an exception whose
        ``answered`` is false means the scheduler did not answer, and the
        job may have been taken."""
        import inspect
        executor = self._slurm()
        try:
            parameters = inspect.signature(executor.submit).parameters
        except (TypeError, ValueError):
            parameters = {}
        submit_kwargs: dict = {}
        if "job_name" in parameters or any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in parameters.values()):
            submit_kwargs["job_name"] = name
        return str(executor.submit(bundle, **submit_kwargs))

    def _locate_attempt(self, attempt: dict, created_at) -> tuple[str, object]:
        """Where an attempt's job is, by identity. One of:

        ``("recorded", job)``   a record is stored under the attempt's id;
        ``("found", slurm_id)`` the scheduler has a job of its name;
        ``("unknown", why)``    the scheduler could not say;
        ``("settling", None)``  the scheduler has no such job, and the
                                attempt was handed over too recently for
                                that to be final
                                (``CONTINUATION_SETTLE_SECONDS``);
        ``("absent", None)``    the scheduler has no such job.

        Nothing may be submitted on anything but ``absent``."""
        stored = self.get(str(attempt.get("childId") or ""))
        if stored is not None:
            return "recorded", stored
        known, found, why = self._search_submission_name(
            str(attempt.get("submissionName")),
            self._first_time(attempt.get("at"), created_at))
        if not known:
            return "unknown", why
        if found:
            return "found", found
        handed = self._first_time(attempt.get("lastSubmitAt"), attempt.get("at"))
        settled_in = (0.0 if handed is None else
                      self.CONTINUATION_SETTLE_SECONDS - (time.time() - handed))
        return ("settling", None) if settled_in > 0 else ("absent", None)

    def _record_continuation(self, parent: "Job", attempt: dict,
                             slurm_id: str, *, adopted: bool = False) -> "Job":
        """Store the continuation's record, under the attempt's id."""
        rr = parent.requested_resources or {}
        records_dir = str(rr.get("recordsDirectory") or "")
        stamped = dict(rr)
        for drop in ("shardChildren", "shardMerge", "parallelJobs",
                     "judgeFanout", "continuationJob"):
            stamped.pop(drop, None)
        stamped.update({"scriptPath": attempt.get("scriptPath"),
                        "recordsDirectory": records_dir,
                        "parentJob": parent.id,
                        "submissionToken": attempt.get("submissionName")})
        how = ("found already submitted, by its submission name, as"
               if adopted else "as")
        return self.record_external(
            "study-submit-bundle-continuation", status="submitted",
            executor="slurm", executor_job_id=str(slurm_id),
            job_id=str(attempt.get("childId")), requested_resources=stamped,
            result={"recordsDirectory": records_dir, "parentJob": parent.id},
            log=f"{attempt.get('logLine') or 'pipeline continuation'}, {how} "
                f"Slurm job {slurm_id}")

    def _link_continuation(self, parent: "Job", continuation: "Job") -> None:
        """The last step, in one write: the parent names its continuation,
        and the attempt is over."""
        parent.result = {key: value for key, value
                         in (parent.result or {}).items()
                         if key != "continuationAttempt"}
        parent.requested_resources = {**(parent.requested_resources or {}),
                                      "continuationJob": continuation.id}
        parent.status = "running"
        self.store.update(parent)
        self._continuation_notes.pop(parent.id, None)

    def _continuation_note(self, parent: "Job", key: str, message: str, *,
                           about: str = "") -> None:
        """Say ``message`` on the run's log once, not on every pass.
        ``about`` keeps the notes of a run's several attempts (its judge
        workers) apart."""
        noted = parent.id + (f":{about}" if about else "")
        if self._continuation_notes.get(noted) == (key, message):
            return
        self._continuation_notes[noted] = (key, message)
        parent.log(message)

    def _resume_continuation_attempt(self, parent: "Job", attempt: dict) -> bool:
        """Finish a continuation attempt its parent does not yet link.

        The record first: a continuation stored under the attempt's id is
        the one, and only the link was missing. With no record, the
        scheduler is asked for the submission by its name. A job it knows is
        adopted, under the attempt's id, which the job's own script already
        writes its record under. A job it does not know was never taken, and
        is submitted, once. While the scheduler cannot say, nothing is
        submitted and the parent waits (at most once, before liveness).

        "It does not know" is believed only ``CONTINUATION_SETTLE_SECONDS``
        after the last hand-over: until then a job the scheduler took late
        may still appear, and the parent waits for it.

        A cancel asked for meanwhile (``cancel`` records it and stops
        nothing, having no id to stop) is carried out here: a job that is
        found is linked and cancelled with the run, and when there is none
        the run is marked cancelled and nothing is submitted. The cancel is
        read from the record AFTER the scheduler has answered, each time:
        read before, a cancel that arrived while the scheduler was asked
        was followed by a submission (external review 2026-12-18, R1)."""
        child_id = str(attempt.get("childId") or "")
        name = attempt.get("submissionName")
        if not child_id or not name:
            # Not an attempt this controller can finish or search for. The
            # run is failed with what is known, never submitted on a guess.
            parent.status = "failed"
            parent.error = (
                "the record of this run's pipeline continuation is "
                "incomplete, so it cannot be said whether one was submitted; "
                "nothing was submitted again. The merged run is intact"
                + (f" at {(parent.result or {}).get('mergedRunDirectory')}"
                   if (parent.result or {}).get("mergedRunDirectory") else "")
                + ": check the scheduler for a job of this run, then submit "
                "the study again")
            parent.finished_at = time.time()
            parent.log(parent.error)
            self.store.update(parent)
            return True
        where, value = self._locate_attempt(attempt, parent.created_at)
        if where == "recorded":
            stored = value
            self._link_continuation(parent, stored)
            parent.log(f"pipeline continuation {stored.id} (Slurm "
                       f"{stored.executor_job_id}) was submitted before the "
                       "controller stopped; its record is linked here, and "
                       "nothing was submitted again")
            self._stop_outstanding(parent, stored)
            return True
        if where == "unknown":
            self._continuation_note(
                parent, "unconfirmed",
                "waiting: the pipeline's remaining stages may already have "
                f"been submitted (as {name}), and the scheduler has not yet "
                f"said whether they were ({value}); SteerLab checks again "
                "before it submits anything")
            return False
        if where == "found":
            found = str(value)
            continuation = self._record_continuation(parent, attempt, found,
                                                     adopted=True)
            self._link_continuation(parent, continuation)
            parent.log(f"pipeline continuation {continuation.id} found "
                       f"already submitted, by its submission name, as Slurm "
                       f"job {found}; nothing was submitted again")
            # A cancel that was asked for while this was unsettled: the job
            # is linked now, and is stopped with the run.
            self._stop_outstanding(parent, continuation)
            return True
        # The scheduler answered, and has no such job. That is believed only
        # once the last hand-over is old enough to have shown up. Whether a
        # cancel is on record is read now, after that answer.
        stopping = self._cancel_asked(parent)
        if where == "settling":
            self._continuation_note(
                parent, "settling",
                "waiting: the scheduler has no job named "
                f"{name} yet, but the pipeline's remaining stages were handed "
                "to it too recently for that to be final (a submission it "
                "takes late appears late). SteerLab asks again, and "
                + ("marks the run cancelled" if stopping else "submits")
                + " only if the scheduler still has no such job "
                f"{int(self.CONTINUATION_SETTLE_SECONDS // 60)} minutes after "
                "the hand-over")
            return False
        if stopping:
            # Never taken, and a cancel is asked for: nothing is submitted.
            self._withdraw_continuation(
                parent, "the scheduler has no job for the pipeline's "
                        "remaining stages")
            return True
        merge_cfg = (parent.requested_resources or {}).get("shardMerge") or {}
        # When this hand-over is made goes on the record first: if it too
        # goes unanswered, the wait above is counted from it.
        attempt = {**attempt, "lastSubmitAt": time.time()}
        parent.result = {**(parent.result or {}), "continuationAttempt": attempt}
        self.store.update(parent)
        try:
            bundle = self._prepare_continuation_bundle(parent, attempt, merge_cfg)
            continuation = self._hand_over_continuation(parent, attempt, bundle)
        except ContinuationUnconfirmed:
            return False
        except ContinuationWithdrawn:
            # A cancel arrived after the scheduler's answer and before the
            # hand-over: the run is cancelled, and nothing was submitted.
            return True
        except Exception as exc:  # noqa: BLE001 - surfaced on the parent
            parent.status = "failed"
            parent.error = ("the pipeline's remaining stages could not be "
                            f"submitted: {type(exc).__name__}: {exc}")
            parent.finished_at = time.time()
            parent.log(parent.error)
            self.store.update(parent)
            return True
        parent.log(f"the scheduler had no job named {name}: the pipeline's "
                   "remaining stages were not submitted before the "
                   f"controller stopped, and are now, as {continuation.id} "
                   f"(Slurm {continuation.executor_job_id})")
        return True

    # --- auto-resubmit on checkpoint (WS2) -----------------------------------

    def _maybe_auto_resubmit(self, job: Job, *,
                             observation: dict | None = None) -> bool:
        """Resubmit a checkpointed Slurm job's OWN sbatch script so the resume
        pointer continues the run — at most once per checkpoint, bounded by the
        chain cap, never for cancelled jobs, and deferred (not dropped) across
        maintenance windows. Returns True when it submitted or repaired.

        Crash-safety ordering: sbatch FIRST, stamp second. Stamping first and
        crashing before sbatch would mark the run continued when nothing runs;
        the reverse crash (submitted, not yet stamped) is repaired here on a
        later tick by finding the live child whose resubmitOf points at us.

        Staleness and provenance guards (live controller incident,
        2026-09-13 — a just-started controller re-ran a seven-week-old test
        record's sbatch script verbatim), applied to the AUTOMATIC path only;
        the manual Resume verb is explicit consent and keeps its own gate:

        1. the scheduler's recorded state for the original job is
           ``cancelled`` (this tick's ``observation`` or the stamped
           ``lastSchedulerState``) — cancelled beats checkpointed on the
           OBSERVED scheduler state, not only on the record's own cancel flag;
        2. the record's last activity is older than the bound
           (``autoResubmitMaxAgeSeconds`` on the request, else
           ``STEERLAB_AUTO_RESUBMIT_MAX_AGE``, else 48 hours);
        3. this controller instance did not witness the checkpoint (it adopted
           the record already checkpointed from the store) — adopted records
           are surfaced for a manual Resume; only the missing-stamp repair
           above still runs for them.

        Each refusal is a deduplicated ``_resubmit_note`` and leaves the record
        exactly as it was."""
        if job.status != "checkpointed":
            return False
        if job.cancelled:
            # Cancelled beats checkpointed: a user-cancelled job is never
            # auto-resubmitted, even if a late child-record fold resurrected a
            # "checkpointed" status around the cancel stamp.
            self._resubmit_note(
                job, "cancelled",
                "not auto-resubmitting: cancellation was requested "
                "(cancelled beats checkpointed)")
            return False
        result = job.result or {}
        if result.get("resubmittedAs"):
            return False
        if job.kind == "study-submit-bundle-continuation":
            # The run's cancel, not only the job's own: a continuation
            # linked under a cancel that the controller did not live to
            # carry out has no flag of its own yet, and submitting it again
            # to stop it afterwards is a submission after a cancel
            # (external review 2026-12-18, R1). A run that a person resumed
            # has no cancel on record: the resume clears it.
            owner_id = ((job.requested_resources or {}).get("parentJob")
                        or result.get("parentJob"))
            owner = self.get(str(owner_id)) if owner_id else None
            if (owner is not None and owner.status not in TERMINAL
                    and self._cancel_asked(owner)):
                self._resubmit_note(
                    job, "runCancelled",
                    "not auto-resubmitting: a cancel is on record for its "
                    f"run {owner.id}, which stops this job instead")
                return False
        existing = self._existing_resubmission(job)
        if existing is not None:
            # Submit-then-stamp crash repair: the child exists in the store but
            # the marker is missing (crash/restart between sbatch and stamp, or
            # a fold replaced the result). Restore the stamp; NEVER submit a
            # second time.
            job.result = {**{k: v for k, v in result.items()
                             if k != "resubmitClaim"},
                          "resubmittedAs": existing.id}
            job.log(f"auto-resubmit: found existing resubmission {existing.id} "
                    "— repaired the resubmittedAs stamp (no new submission)")
            self.store.update(job)
            self._resubmit_notes.pop(job.id, None)
            return True
        from .executors import _env_truthy, first_crossing_window
        rr = job.requested_resources or {}
        enabled = rr.get("auto_resubmit", rr.get("autoResubmit"))
        if enabled is None:
            # No stamp on the record (legacy/external jobs): the env decides,
            # read at reconcile time.
            enabled = _env_truthy(os.environ.get("STEERLAB_AUTO_RESUBMIT"))
        if not enabled:
            return False
        # --- staleness / provenance guards (2026-09-13) ----------------------
        scheduler_state = ((observation or {}).get("state")
                           or (result.get("lastSchedulerState") or {}).get("state"))
        if scheduler_state == "cancelled":
            self._resubmit_note(
                job, "schedulerCancelled",
                f"not auto-resubmitting: the scheduler recorded Slurm job "
                f"{job.executor_job_id} as cancelled (cancelled beats "
                "checkpointed) — resubmit manually if it should continue")
            return False
        max_age = self._resubmit_max_age(rr)
        last_activity = self._last_activity(job, observation=observation)
        idle = time.time() - last_activity
        if idle > max_age:
            self._resubmit_note(
                job, "stale",
                f"auto-resubmit skipped: record inactive for {idle / 3600:.1f} "
                f"hours (bound {max_age / 3600:g} hours) — resubmit manually "
                "if it should continue")
            return False
        if job.id not in self._checkpoint_witnessed:
            self._resubmit_note(
                job, "adopted",
                "auto-resubmit skipped: this controller adopted the record "
                "already checkpointed (the checkpoint happened before it "
                "started) — press Resume in the app or run the remote "
                f"resubmit verb (POST /api/jobs/{job.id}/resubmit) to "
                "continue it")
            return False
        limit = self._resubmit_limit(rr)
        count = int(rr.get("resubmitCount") or 0)
        if count >= limit:
            self._resubmit_note(
                job, "limit",
                f"auto-resubmit limit reached ({limit}) — resubmit manually")
            return False
        script = self._resubmit_script_candidate(job)
        if not script or not os.path.isfile(script):
            self._resubmit_note(
                job, "script",
                "auto-resubmit unavailable: the submission's sbatch script is "
                f"not on record or not on disk ({script!r}) — resubmit manually")
            return False
        walltime = str(rr.get("walltime") or "04:00:00")
        executor = self._slurm()
        calendar = getattr(getattr(executor, "profile", None),
                           "maintenance_calendar_path", None)
        window = first_crossing_window(walltime, calendar)
        if window is not None:
            # Deferred, not dropped: the job stays checkpointed and this gate
            # re-runs every reconcile tick until the window clears.
            self._resubmit_note(
                job, "window",
                f"auto-resubmit deferred: walltime {walltime} crosses the "
                f"maintenance window {window['start']} – {window['end']} — "
                "will retry on the next reconcile tick after it clears")
            return False
        # Atomic per-job claim (finding 1, 2026-07-22): the manual Resume
        # verb and this tick both land in _perform_resubmit — the durable
        # claim guarantees only one of them ever reaches sbatch. The claim
        # carries a scheduler-findable submission token BEFORE any sbatch
        # (resume crash-safety, 2026-07-23).
        claimant = f"auto:{self._claimant}"
        token = self._new_resubmit_token(job)
        claimed, result_now = self.store.claim_resubmit(job.id, claimant,
                                                        token=token)
        if not claimed:
            stamped = result_now.get("resubmittedAs")
            if stamped:
                # Someone else (a manual Resume, or a sibling process over
                # the same store) already resumed it: sync the in-memory
                # record — the honest outcome, not an error.
                job.result = {**(job.result or {}), **result_now}
                self._resubmit_notes.pop(job.id, None)
                return False
            if DurableJobStore.claim_is_stale(result_now):
                # The claimant died mid-resubmit — possibly AFTER sbatch.
                # Resolve by scheduler search (adopt / reclaim /
                # reconciliationRequired); never blind takeover.
                outcome, _payload = self._resolve_stale_claim(
                    job, result_now, limit=limit, manual=False)
                return outcome in ("adopted", "resubmitted")
            self._resubmit_note(
                job, "claim",
                "auto-resubmit skipped: another resubmission of this job "
                "is in flight (claimed) — will re-check next tick")
            return False
        job.result = {**(job.result or {}), **result_now}
        try:
            self._perform_resubmit(job, limit=limit, token=token)
        except Exception as exc:  # noqa: BLE001 - surfaced on the job, retried next tick
            released = self.store.release_resubmit_claim(job.id, claimant)
            if released is not None:
                job.result = released
            self._resubmit_note(
                job, "submit",
                f"auto-resubmit failed: {type(exc).__name__}: {exc} — will "
                "retry on the next reconcile tick")
            return False
        return True

    def _new_resubmit_token(self, job: "Job") -> str:
        """A fresh durable submission token: unique per resubmission attempt,
        prefixed so an operator can recognize it in ``squeue`` output, and
        carrying the job id so a found submission names its original."""
        return f"slre-{job.id}-{uuid.uuid4().hex[:8]}"

    def _resolve_stale_claim(self, job: "Job", result_now: dict, *,
                             limit: int, manual: bool,
                             walltime: str | None = None,
                             after_cancel: dict | None = None
                             ) -> tuple[str, dict]:
        """Resolve a STALE resubmission claim (resume crash-safety,
        2026-07-23): the claimant died between claiming and stamping, and
        the crash window includes "sbatch succeeded, continuation record
        unwritten" — so resubmitting without looking would double-run the
        checkpointed run's directory. Returns ``(outcome, payload)``:

        - ``("adopted", {…})`` — the scheduler KNOWS the claim's token: the
          continuation is real; its missing job record is written now and
          ``resubmittedAs`` repaired. Nothing resubmitted.
        - ``("resubmitted", {…})`` — the scheduler positively does NOT know
          the token: the claimant died before sbatch; the claim is taken
          over and exactly one new submission happens.
        - ``("blocked", {"message": …})`` — the scheduler could not be
          searched (unreachable, or a legacy claim with no token on the
          auto path): the claim is durably stamped ``reconciliationRequired``
          with a plain-language operator message and NOTHING is resubmitted
          — at-most-once beats liveness. A later tick (or Resume click)
          retries the resolution; it heals on its own once the scheduler
          answers.

        On the MANUAL path a token-less claim may still be reclaimed: a
        human clicking Resume after checking the queue is explicit consent,
        logged loudly (there is no token to search for — pre-token claims
        only)."""
        claim = (result_now or {}).get("resubmitClaim") or {}
        stale_token = claim.get("token")
        # Cheap repair first: the continuation record may exist in the
        # DURABLE store (written by the dead claimant, or another process).
        existing = self._existing_resubmission(job)
        if existing is not None:
            job.result = {**{k: v for k, v in (job.result or {}).items()
                             if k != "resubmitClaim"},
                          "resubmittedAs": existing.id}
            job.log(f"stale resubmission claim resolved: found existing "
                    f"resubmission {existing.id} — repaired the "
                    "resubmittedAs stamp (no new submission)")
            self.store.update(job)
            self._resubmit_notes.pop(job.id, None)
            return "adopted", {"jobId": existing.id}
        finder = getattr(self._slurm(), "find_job_by_name", None)
        if stale_token and finder is not None:
            # The search runs from the claim's own time (issue #12, review
            # round 3): the claim is stale by definition, and a controller
            # started on demand may resolve it days later, when a
            # continuation that ran and ended before midnight is outside
            # sacct's default window. Without a claim time, the record's own
            # creation is never later than any claim on it.
            known, found, why = self._search_submission_name(
                stale_token, self._first_time(claim.get("at"),
                                              job.created_at))
            if not known:
                message = (
                    "resume reconciliation required: a resubmission claim "
                    f"for job {job.id} went stale (claimant "
                    f"{claim.get('claimant')!r} died mid-resubmit) and the "
                    "scheduler could not be searched for its submission "
                    f"token '{stale_token}' ({why}). "
                    "Nothing was resubmitted automatically — a blind "
                    "resubmit could double-run the checkpointed run. "
                    f"Operator: run `squeue --name {stale_token}` or `sacct "
                    f"--name {stale_token}` on the cluster; the reconciler "
                    "retries this search every tick and resolves it on its "
                    "own once the scheduler answers")
                updated = self.store.stamp_claim_reconciliation_required(
                    job.id, message)
                if updated is not None:
                    job.result = updated
                self._resubmit_note(job, "reconciliationRequired", message)
                return "blocked", {"message": message}
            if found:
                child = self._adopt_found_resubmission(
                    job, claim, str(found), limit=limit,
                    after_cancel=after_cancel)
                return "adopted", {"jobId": child.id,
                                   "slurmJobID": child.executor_job_id}
        elif not (manual and stale_token is None):
            # Auto path with no token (legacy claim) or no scheduler search
            # available: absence cannot be proven — reconciliation required.
            missing = ("carries no scheduler-findable submission token "
                       "(written before tokens existed)"
                       if stale_token is None else
                       "cannot be searched on this executor")
            message = (
                "resume reconciliation required: a resubmission claim for "
                f"job {job.id} went stale (claimant "
                f"{claim.get('claimant')!r} died mid-resubmit) and it "
                f"{missing}. Nothing was resubmitted automatically — a "
                "blind resubmit could double-run the checkpointed run. "
                "Operator: check the cluster queue for a continuation of "
                "this submission by hand; if none is running, press Resume "
                "in the app — a human's click is explicit consent to "
                "reclaim")
            updated = self.store.stamp_claim_reconciliation_required(
                job.id, message)
            if updated is not None:
                job.result = updated
            self._resubmit_note(job, "reconciliationRequired", message)
            return "blocked", {"message": message}
        # Positive absence (or a human's explicit consent on a token-less
        # manual Resume): the dead claimant never reached sbatch — reclaim.
        new_claimant = (f"manual:{self._claimant}:{uuid.uuid4().hex[:6]}"
                        if manual else f"auto:{self._claimant}")
        new_token = self._new_resubmit_token(job)
        taken, result_after = self.store.takeover_stale_claim(
            job.id, new_claimant, token=new_token)
        if not taken:
            # Someone else resolved it between our search and the CAS.
            job.result = {**(job.result or {}), **result_after}
            return "blocked", {"message": "the stale claim was resolved by "
                               "another actor — re-check the job"}
        if manual and stale_token is None:
            job.log("stale token-less resubmission claim reclaimed by a "
                    "manual Resume — a human's click is explicit consent "
                    "(no scheduler token existed to search for)")
        else:
            job.log(f"stale resubmission claim resolved: the scheduler does "
                    f"not know token '{stale_token}' (positive absence) — "
                    "the dead claimant never submitted; reclaiming")
        job.result = {**(job.result or {}), **result_after}
        try:
            child = self._perform_resubmit(job, limit=limit, manual=manual,
                                           token=new_token, walltime=walltime,
                                           after_cancel=after_cancel)
        except Exception as exc:  # noqa: BLE001 - surfaced; retried next tick
            released = self.store.release_resubmit_claim(job.id, new_claimant)
            if released is not None:
                job.result = released
            if manual:
                raise
            self._resubmit_note(
                job, "submit",
                f"auto-resubmit failed after stale-claim takeover: "
                f"{type(exc).__name__}: {exc} — will retry next tick")
            return "blocked", {"message": str(exc)}
        return "resubmitted", {"jobId": child.id,
                               "slurmJobID": child.executor_job_id}

    def _adopt_found_resubmission(self, job: "Job", claim: dict,
                                  slurm_id: str, *, limit: int,
                                  after_cancel: dict | None = None) -> "Job":
        """The crash window's repair (sbatch succeeded, record unwritten):
        the scheduler KNOWS the stale claim's token, so the continuation is
        already running — write the job record the dead claimant never got
        to, stamp ``resubmittedAs``, and submit NOTHING."""
        rr = job.requested_resources or {}
        count = int(rr.get("resubmitCount") or 0)
        next_count = count + 1
        chain = [str(x) for x in (rr.get("resubmitChain") or [])] + [job.id]
        child_resources = dict(rr)
        # Each continuation's stamp describes its OWN birth, never its
        # ancestor's.
        child_resources.pop("resumedAfterCancel", None)
        child_resources.update({"resubmitOf": job.id, "resubmitChain": chain,
                                "resubmitCount": next_count,
                                "submissionToken": claim.get("token"),
                                "adoptedFromToken": True})
        if after_cancel is not None:
            # Only the manual verb ever claims a cancelled job, so the dead
            # claimant was a person's resume.
            child_resources["manualResubmit"] = True
            child_resources["resumedAfterCancel"] = True
        records_dir = (rr.get("recordsDirectory")
                       or (job.result or {}).get("recordsDirectory"))
        child = self.record_external(
            job.kind, status="submitted", executor="slurm",
            executor_job_id=str(slurm_id),
            requested_resources=child_resources,
            result=({"recordsDirectory": records_dir} if records_dir else None),
            log=(f"adopted a live resubmission of {job.id} found by its "
                 f"submission token {claim.get('token')!r} (Slurm job "
                 f"{slurm_id}): the original claimant died before writing "
                 "the continuation record — record repaired, NOTHING "
                 "resubmitted"))
        job.result = {**{k: v for k, v in (job.result or {}).items()
                         if k != "resubmitClaim"},
                      "resubmittedAs": child.id}
        job.log(f"{'cancelled' if after_cancel is not None else 'checkpointed'}"
                f" — resubmission adopted as {child.id} "
                f"({next_count}/{limit}), already running as Slurm job "
                f"{slurm_id} (crash-window repair, no second submission)")
        if after_cancel is not None:
            self._stamp_resumed_after_cancel(job, child, after_cancel)
        self.store.update(job)
        self._resubmit_notes.pop(job.id, None)
        return child

    @staticmethod
    def _resubmit_script_candidate(job: "Job") -> str | None:
        """The submission's own ``run.sbatch`` path, from the durable
        requestedResources stamp (survives child-record folds) or, failing
        that, the original result's bundle blocks. Not existence-checked —
        callers validate and word their own refusal."""
        rr = job.requested_resources or {}
        result = job.result or {}
        return (rr.get("scriptPath")
                or (result.get("slurmBundle") or {}).get("script_path")
                or (result.get("bundle") or {}).get("script_path"))

    @staticmethod
    def _resubmit_limit(rr: dict) -> int:
        """The resolved auto-resubmit chain cap for a job record: per-request
        stamp first, env second, shipped default last."""
        from .executors import _parse_resubmit_limit
        limit = rr.get("auto_resubmit_limit", rr.get("autoResubmitLimit"))
        if limit is None:
            limit = _parse_resubmit_limit(
                os.environ.get("STEERLAB_AUTO_RESUBMIT_LIMIT"))
        return int(limit)

    @staticmethod
    def _resubmit_max_age(rr: dict) -> float:
        """The auto-resubmit staleness bound (seconds) for a job record:
        per-request stamp first (``autoResubmitMaxAgeSeconds`` /
        ``auto_resubmit_max_age_seconds``), env
        (``STEERLAB_AUTO_RESUBMIT_MAX_AGE``) second, shipped 48 h default
        last. A malformed per-request value refuses loudly like the env
        parser — a swallowed typo would unbound the guard."""
        from .executors import AUTO_RESUBMIT_MAX_AGE_ENV, _parse_resubmit_max_age
        pinned = rr.get("auto_resubmit_max_age_seconds",
                        rr.get("autoResubmitMaxAgeSeconds"))
        if pinned is None:
            return _parse_resubmit_max_age(os.environ.get(AUTO_RESUBMIT_MAX_AGE_ENV))
        value = float(pinned)
        if value <= 0:
            raise ValueError(
                f"autoResubmitMaxAgeSeconds {pinned!r} must be a positive "
                "number of seconds")
        return value

    def _last_activity(self, job: Job, *, observation: dict | None = None) -> float:
        """The epoch second of the record's most recent RUN activity, for the
        staleness guard: the newest of its creation, start, and finish
        stamps, the checkpoint moment (``result.checkpointedAt`` — the child
        record's own finishedAt when it wrote one), the scheduler's recorded
        end time (this tick's observation or the stamped
        ``lastSchedulerState``), and the newest log line written before THIS
        controller instance started. Lines this instance wrote are excluded
        on purpose: the tick evaluating the guard writes its own transition
        notes, and a controller observing a months-old record late is not
        the record becoming active."""
        result = job.result or {}
        stamped = result.get("lastSchedulerState") or {}
        candidates = [job.created_at, job.started_at, job.finished_at,
                      result.get("checkpointedAt"), stamped.get("endedAt"),
                      (observation or {}).get("endedAt")]
        try:
            candidates.append(self.store.last_log_timestamp(
                job.id, before=self._instance_started_at))
        except Exception:  # noqa: BLE001 - a log-table hiccup must not decide the guard
            pass
        times = []
        for value in candidates:
            try:
                if value is not None:
                    times.append(float(value))
            except (TypeError, ValueError):
                continue
        return max(times) if times else float(job.created_at)

    def _observe_scheduler(self, slurm_job_id: str) -> dict:
        """One poll of the scheduler for ``slurm_job_id`` as a plain dict:
        ``state`` (mapped status or None), ``endedAt`` (sacct's recorded end,
        epoch seconds, when known), ``rawState``. Executors that only offer
        ``poll_state`` (test doubles, older site wrappers) answer state
        alone."""
        executor = self._slurm()
        observe = getattr(executor, "poll_observation", None)
        if callable(observe):
            found = observe(slurm_job_id)
            return {"state": getattr(found, "state", None),
                    "endedAt": getattr(found, "ended_at", None),
                    "startedAt": getattr(found, "started_at", None),
                    "rawState": getattr(found, "raw_state", None)}
        return {"state": executor.poll_state(slurm_job_id),
                "endedAt": None, "startedAt": None, "rawState": None}

    @staticmethod
    def _scheduler_start_to_stamp(job: "Job", observation: dict) -> float | None:
        """The scheduler start time to stamp as ``job.started_at`` on this
        tick, or None to leave it (issue #7).

        - Seen RUNNING: the scheduler's start, whenever it differs from the
          record's (a record written before this rule carried its
          submission time; a requeued job that runs again takes its new
          start).
        - Seen in any other state that is not waiting (it ran, or is
          starting, between ticks, or while no controller watched): the
          scheduler's start, when the record has none yet, or still carries
          its submission time.
        - Waiting (PENDING, REQUEUED, …): nothing. A requeued job keeps the
          start of its previous run until it runs again.
        - CANCELLED with a start equal to its end: nothing, because it was
          cancelled before it ran."""
        from .executors import _slurm_state_token
        start = observation.get("startedAt")
        if start is None:
            return None
        token = _slurm_state_token(observation.get("rawState"))
        if token in ("PENDING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED"):
            return None
        if observation.get("state") == "running":
            return start if job.started_at != start else None
        if token == "CANCELLED" and observation.get("endedAt") == start:
            return None
        if job.started_at is None or job.started_at == job.created_at:
            return start
        return None

    @staticmethod
    def _scheduler_stamp(observation: dict) -> dict:
        """The durable ``result.lastSchedulerState`` entry for an observation:
        the state a transition was handled for, when it was observed, and the
        scheduler's own end time when it reported one."""
        stamp = {"state": observation.get("state"), "observedAt": time.time()}
        if observation.get("endedAt") is not None:
            stamp["endedAt"] = observation["endedAt"]
        if observation.get("rawState"):
            stamp["rawState"] = observation["rawState"]
        return stamp

    def _perform_resubmit(self, job: Job, *, limit: int,
                          manual: bool = False,
                          token: str | None = None,
                          walltime: str | None = None,
                          after_cancel: dict | None = None) -> Job:
        """THE SAME sbatch script, verbatim, through the executor's normal
        submit path (which re-checks the maintenance window itself): the
        script re-executes and the resume pointer continues the parked run.
        The ONE resubmit implementation — the reconciler's auto-resubmit and
        the manual Resume verb both land here, differing only in their gates
        and the ``manualResubmit`` stamp on the continuation record.

        ``after_cancel`` is the admission a person's resume of a CANCELLED
        job passed (``_cancel_resume_admission``). It is the only way a job
        with a cancellation on record gets through here: without it this
        raises, so no automatic caller can revive a cancelled job even if
        its own gate were ever bypassed.

        Crash-safety ordering: sbatch FIRST, stamp second (the reverse crash
        is repaired by ``_existing_resubmission`` on a later tick — and,
        cross-process, by the scheduler search for ``token``, which the
        durable claim already carries and which sbatch runs under as the
        job name). Raises on sbatch failure; callers own turning that into
        a reconcile note (auto) or an HTTP error (manual).

        ``walltime`` (manual only; field incident 2026-08-29: a shard that
        checkpointed AT its walltime would only checkpoint again under the
        same limit) rides sbatch's command line, never the script — the
        rendered script is re-submitted byte-for-byte, and sbatch's
        flag-beats-header precedence is what applies the longer limit."""
        import inspect
        from .executors import JobBundle, SlurmResources
        if after_cancel is None and (job.cancelled or job.status == "cancelled"):
            raise RuntimeError(
                f"job {job.id} has a cancellation on record; only a person's "
                "resume, after the cancelled job is confirmed ended, may "
                "continue it")
        if after_cancel is not None and not manual:
            raise RuntimeError(
                "a cancelled job is resumed through the manual verb only")
        rr = job.requested_resources or {}
        script = self._resubmit_script_candidate(job)
        effective_walltime = walltime or str(rr.get("walltime") or "04:00:00")
        bundle_dir = os.path.dirname(script)
        bundle = JobBundle(
            bundle_dir=bundle_dir, command=[], env={},
            resources=SlurmResources(job_name=str(rr.get("job_name") or "steerlab"),
                                     walltime=effective_walltime),
            stdout_path=os.path.join(bundle_dir, "slurm-%j.out"),
            stderr_path=os.path.join(bundle_dir, "slurm-%j.err"),
            script_path=script,
            manifest_path=os.path.join(bundle_dir, "bundle.json"))
        executor = self._slurm()
        try:
            submit_params = inspect.signature(executor.submit).parameters
        except (TypeError, ValueError):
            submit_params = {}
        submit_kwargs = {}
        if token and "job_name" in submit_params:
            submit_kwargs["job_name"] = token
        if walltime:
            if "walltime" not in submit_params:
                # Loud, never silent: an executor that cannot carry the
                # override must not run the continuation under the old limit
                # while the caller believes it raised it.
                raise RuntimeError(
                    "this executor cannot override walltime on resubmission")
            submit_kwargs["walltime"] = walltime
        if after_cancel is not None and after_cancel.get("state") == "records":
            # BEFORE sbatch: the re-executed script continues a run only
            # from a saved place, so a submission without one would start
            # the study over in a fresh directory.
            self._save_place_from_records(job, after_cancel)
        slurm_id = executor.submit(bundle, **submit_kwargs)
        count = int(rr.get("resubmitCount") or 0)
        next_count = count + 1
        chain = [str(x) for x in (rr.get("resubmitChain") or [])] + [job.id]
        child_resources = dict(rr)
        # Each continuation's stamp describes its OWN birth, never its
        # ancestor's.
        child_resources.pop("resumedAfterCancel", None)
        child_resources.update({"resubmitOf": job.id, "resubmitChain": chain,
                                "resubmitCount": next_count})
        if after_cancel is not None:
            # Resumed by a person after a cancel. The continuation is an
            # ordinary job from here on: it carries no cancellation, and the
            # automatic path treats it like any other.
            child_resources["resumedAfterCancel"] = True
        if walltime:
            # The continuation's durable record prices the limit it actually
            # runs under (window math, walltime forensics), plus a provenance
            # stamp saying the limit was a caller's override, not the
            # script's own header.
            child_resources["walltime"] = walltime
            child_resources["walltimeOverride"] = walltime
        if token:
            # The durable token the claim carried and sbatch ran under —
            # provenance for the adopt-on-crash search.
            child_resources["submissionToken"] = token
        if manual:
            # A human clicking Resume is explicit consent — recorded on the
            # continuation's own resubmit entry, distinct from reconciler acts.
            child_resources["manualResubmit"] = True
        records_dir = (rr.get("recordsDirectory")
                       or (job.result or {}).get("recordsDirectory"))
        how = "manual resubmission" if manual else "auto-resubmission"
        what = "resumes the checkpointed run via its pointer"
        if after_cancel is not None:
            how = "manual resume after a cancel"
            what = {
                "parked": "continues the cancelled run from the responses "
                          "it kept",
                "records": "continues the cancelled run from its completed "
                           "response records (it was stopped in the middle "
                           "of a response, before it could save its place; "
                           "that response is generated again)",
                "complete": "reports and packages the run, which had already "
                            "finished when the cancel arrived",
                "empty": "starts the cancelled job from the beginning; it "
                         "had begun, and completed no response",
            }.get(str(after_cancel.get("state")),
                  "starts the cancelled job, which had not begun, from the "
                  "beginning")
        child = self.record_external(
            job.kind, status="submitted", executor="slurm",
            executor_job_id=str(slurm_id),
            requested_resources=child_resources,
            result=({"recordsDirectory": records_dir} if records_dir else None),
            log=(f"{how} of {job.id} ({next_count}/{limit}): the same "
                 f"sbatch script re-executes as Slurm job {slurm_id} and {what}"
                 + (f" (walltime raised to {walltime} on the sbatch command "
                    "line; the script is unchanged)" if walltime else "")))
        # The stamp CONSUMES the resubmission claim: resubmittedAs is now the
        # durable "this checkpoint was continued exactly once" marker.
        job.result = {**{k: v for k, v in (job.result or {}).items()
                         if k != "resubmitClaim"},
                      "resubmittedAs": child.id}
        if after_cancel is not None:
            self._stamp_resumed_after_cancel(job, child, after_cancel)
        elif manual:
            job.log(f"checkpointed — manually resubmitted as {child.id} "
                    f"({next_count}/{limit}) — continuing as Slurm job {slurm_id}")
        else:
            job.log(f"checkpointed — auto-resubmitted as {child.id} ({next_count}/{limit})")
        self.store.update(job)
        self._resubmit_notes.pop(job.id, None)
        return child

    def resubmit(self, job_id: str, *, walltime: str | None = None,
                 retry_refused_walltime: bool = False,
                 _from_parent: bool = False) -> dict:
        """Manual resume of a CHECKPOINTED job — the app's Resume button and
        the CLI's resubmit verb (``POST /api/jobs/{id}/resubmit``). Live
        incident 2026-07-22: a frozen pipeline checkpointed cleanly at the
        walltime margin (exit 85), the app relayed "requeue or resubmit to
        continue it" — and offered neither. This verb is the resubmit half.

        Reuses ``_perform_resubmit`` (never a forked implementation): the
        job's OWN ``run.sbatch`` re-executes and the resume pointer
        continues the parked run. Differences from the reconciler's auto
        path are exactly the human's click: the auto-resubmit toggle is
        ignored, the chain cap may be EXCEEDED (explicit consent, logged),
        and the continuation record is stamped ``manualResubmit``. Every
        non-resumable state refuses with a plain-language
        ``ResubmitRefused``; sbatch failures raise through untouched.

        A CANCELLED job is resumable here too (2026-10-04), and only here:
        the cancel parks the run the way a checkpoint does, so the same
        script continues it and every completed response is kept. Two things
        must hold first (``_cancel_resume_admission``): the scheduler
        confirms the cancelled job has ended, because two processes must
        never write to one run directory, and the run kept a state to
        continue from. The continuation is a new, ordinary job stamped
        ``manualResubmit`` and ``resumedAfterCancel``; the cancelled record
        stays cancelled and links to it. The automatic path is unchanged and
        never revives a cancelled job.

        ``walltime`` (field incident 2026-08-29: a shard that checkpointed
        AT its limit would only checkpoint again under the same one) raises
        the scheduler limit for the continuation — on sbatch's command
        line, never by editing the script.

        ``_from_parent`` is set only by a sharded parent's own fan-out: it
        lets one cancelled shard be resumed as part of resuming the whole
        run, which a direct request for the shard alone is refused."""
        if walltime is not None:
            from .executors import validated_walltime
            try:
                walltime = validated_walltime(walltime)
            except ValueError as exc:
                raise ResubmitRefused(str(exc)) from None
        job = self.get(job_id)
        if job is None:
            raise ResubmitRefused(
                f"no job {job_id!r} on this server — check the id")
        # Sharded parent: Resume fans out to every checkpointed,
        # not-yet-resubmitted shard child — and judge fan-out worker
        # (2026-07-23) — each through the one shared resubmit
        # implementation. The parent itself has no sbatch script.
        shard_children = (job.requested_resources or {}).get("shardChildren")
        if shard_children:
            if (job.status == "cancelled" or job.cancelled
                    or self._held_gave_up(job)):
                # A cancelled fan-out: resume every cancelled shard, then
                # let the parent follow its shards again. A run failed after
                # a day of refusals that gave no reason resumes the same way
                # (review round 6): its held parts were withdrawn, and its
                # running parts cancelled.
                return self._resume_sharded_parent_after_cancel(
                    job, walltime=walltime,
                    retry_refused_walltime=retry_refused_walltime)
            if job.status in TERMINAL:
                raise ResubmitRefused(
                    f"sharded run {job_id} already finished ({job.status}) — "
                    "nothing to resume")
            resumed: list[dict] = []
            refusals: list[str] = []
            resumable = [str(c) for c in shard_children]
            for worker in ((job.requested_resources or {})
                           .get("judgeFanout") or {}).get("workers") or []:
                if isinstance(worker, dict) and worker.get("jobId"):
                    resumable.append(str(worker["jobId"]))
            for cid in resumable:
                child = self.get(cid)
                if child is None or child.status != "checkpointed":
                    continue
                try:
                    resumed.append(self.resubmit(cid, walltime=walltime))
                except ResubmitRefused as exc:
                    refusals.append(f"{cid}: {exc}")
            if not resumed:
                raise ResubmitRefused(
                    "no shard of this run is resumable right now — "
                    + ("; ".join(refusals) if refusals
                       else "no shard is checkpointed (they are running, "
                            "finished, or already resubmitted)"))
            job.log(f"resume fanned out to {len(resumed)} checkpointed "
                    "shard(s)"
                    + (f"; refused: {'; '.join(refusals)}" if refusals else ""))
            self.store.update(job)
            return {"ok": True, "resubmitOf": job.id,
                    "resumedShards": resumed, "manualResubmit": True}
        if (job.status != "checkpointed" and job.executor_job_id
                and job.status not in ("succeeded", "cancelled")):
            # The record is the gate, but the SCHEDULER is the truth about
            # the exit code (field incident 2026-08-29): a job whose child
            # exited with the checkpoint code (85) may still be recorded
            # "running" (no reconciler tick yet) or "failed" (a wrapper that
            # reported the checkpoint as a plain failure). Re-ask before
            # refusing — sacct's ExitCode is what ``poll_state`` keys the
            # ``checkpointed`` answer on. Never for succeeded or cancelled:
            # those are decided, and cancelled beats checkpointed.
            try:
                polled = self._slurm().poll_state(job.executor_job_id)
            except Exception:  # noqa: BLE001 - silence must not block the gate check
                polled = None
            if polled == "checkpointed":
                job.status = "checkpointed"
                job.finished_at = None
                job.log("resume request: the scheduler reports the "
                        "checkpoint exit code (85) for this job — record "
                        "corrected to checkpointed, resume proceeds")
                self.store.update(job)
        # A cancellation on record sends the request down the cancel-resume
        # path: the cancelled status itself, or the cancel flag beside a
        # "checkpointed" that a late child-record fold restored. The
        # automatic path keeps refusing both (cancelled beats checkpointed).
        after_cancel_request = self._cancel_on_record(job)
        if after_cancel_request:
            self._refuse_unresumable_cancelled_job(job, from_parent=_from_parent)
        elif job.status in TERMINAL:
            raise ResubmitRefused(
                f"job {job_id} already finished ({job.status}) — a terminal "
                "job has nothing to resume; submit the study again for a "
                "fresh run")
        elif self.is_held(job):
            # Issue #12: the controller submits a held part itself; a second
            # submission here would run the same part twice.
            raise ResubmitRefused(
                f"job {job_id} is held by SteerLab: the cluster's job limit "
                "is reached, so it has not been submitted yet. The controller "
                "submits it on its own when a slot frees; there is nothing to "
                "resume")
        elif job.status != "checkpointed":
            raise ResubmitRefused(
                f"job {job_id} is {job.status} — resume applies only to a "
                "checkpointed or cancelled job; this one is still with the "
                "scheduler (wait for it to finish or checkpoint, or cancel "
                "it)")
        stamped = (job.result or {}).get("resubmittedAs")
        if not stamped:
            prior = self._existing_resubmission(job)
            if prior is not None:
                # Same submit-then-stamp repair the reconciler performs:
                # restore the marker, NEVER submit a second time.
                job.result = {**{k: v for k, v in (job.result or {}).items()
                                 if k != "resubmitClaim"},
                              "resubmittedAs": prior.id}
                job.log(f"resume request: found existing resubmission "
                        f"{prior.id} — repaired the resubmittedAs stamp "
                        "(no new submission)")
                self.store.update(job)
                stamped = prior.id
        if stamped:
            raise ResubmitRefused(
                f"job {job_id} was already resubmitted as {stamped} — that "
                "continuation is carrying the run; follow it instead")
        script = self._resubmit_script_candidate(job)
        if not script or not os.path.isfile(script):
            raise ResubmitRefused(
                "the submission's sbatch script is not on record or not on "
                f"disk ({script!r}) — this job cannot be resumed from here; "
                "submit the study again")
        # The cancel-resume admission: the scheduler confirms the cancelled
        # job ended, and the run kept a state to continue from. Raises the
        # plain refusal otherwise; nothing has been claimed or submitted.
        after_cancel = (self._cancel_resume_admission(
                            job, script, allow_unstarted=_from_parent)
                        if after_cancel_request else None)
        from .executors import first_crossing_window
        effective_walltime = walltime or str(
            (job.requested_resources or {}).get("walltime") or "04:00:00")
        calendar = getattr(getattr(self._slurm(), "profile", None),
                           "maintenance_calendar_path", None)
        window = first_crossing_window(effective_walltime, calendar)
        if window is not None:
            raise ResubmitRefused(
                f"resume refused for now: walltime {effective_walltime} "
                f"crosses the maintenance window {window['start']} – "
                f"{window['end']} — try again after it clears (auto-resume, "
                "when enabled, retries on its own)")
        limit = self._resubmit_limit(job.requested_resources or {})
        count = int((job.requested_resources or {}).get("resubmitCount") or 0)
        if count >= limit:
            job.log(f"manual resubmit past the auto-resubmit limit "
                    f"({count} of {limit} used) — allowed: a human clicking "
                    "Resume is explicit consent")
        # Atomic per-job claim (finding 1, 2026-07-22): a double click, or a
        # click overlapping the auto-resubmit tick, must produce exactly ONE
        # sbatch. The loser of the race waits for the winner's stamp and
        # returns the honest "already resumed as <id>" outcome, not an error.
        claimant = f"manual:{self._claimant}:{uuid.uuid4().hex[:6]}"
        token = self._new_resubmit_token(job)
        claimed, result_now = self.store.claim_resubmit(job.id, claimant,
                                                        token=token)
        if not claimed:
            if DurableJobStore.claim_is_stale(result_now):
                # A dead claimant's stale claim: resolve it (scheduler
                # search → adopt / reclaim / refuse), never blind takeover
                # and never a spurious wait on a claimant that no longer
                # exists (resume crash-safety, 2026-07-23).
                outcome, payload = self._resolve_stale_claim(
                    job, result_now, limit=limit, manual=True,
                    walltime=walltime, after_cancel=after_cancel)
                if outcome == "blocked":
                    raise ResubmitRefused(str(payload.get("message")))
                child = self.get(str(payload.get("jobId") or ""))
                return {
                    "ok": True,
                    "jobId": payload.get("jobId"),
                    "resubmitOf": job.id,
                    "slurmJobID": (payload.get("slurmJobID")
                                   or (child.executor_job_id if child else None)),
                    "resubmitCount": int(
                        ((child.requested_resources if child else None) or {})
                        .get("resubmitCount") or 0),
                    "autoResubmitLimit": limit,
                    "manualResubmit": True,
                    **({"alreadyResumed": True} if outcome == "adopted" else {}),
                    # Echoed only when a NEW submission carried the override
                    # — an adopted continuation runs under its own limit.
                    **({"walltime": walltime}
                       if walltime and outcome == "resubmitted" else {}),
                    **self._after_cancel_answer(job, payload.get("jobId"),
                                                after_cancel),
                }
            return self._await_concurrent_resubmission(job, result_now)
        job.result = {**(job.result or {}), **result_now}
        try:
            child = self._perform_resubmit(job, limit=limit, manual=True,
                                           token=token, walltime=walltime,
                                           after_cancel=after_cancel)
        except Exception:
            released = self.store.release_resubmit_claim(job.id, claimant)
            if released is not None:
                job.result = released
            raise
        return {
            "ok": True,
            "jobId": child.id,
            "resubmitOf": job.id,
            "slurmJobID": child.executor_job_id,
            "resubmitCount": int(
                (child.requested_resources or {}).get("resubmitCount") or 0),
            "autoResubmitLimit": limit,
            "manualResubmit": True,
            # The override, echoed only when a NEW submission carried it —
            # the caller's proof the server understood the request (an older
            # server ignores the field and omits the echo).
            **({"walltime": walltime} if walltime else {}),
            **self._after_cancel_answer(job, child.id, after_cancel),
        }

    # --- resume after a cancel: the manual verb's own gate (2026-10-04) --------

    @staticmethod
    def _cancel_on_record(job: Job) -> bool:
        """Whether ``job`` is a cancelled job as far as the resume verb is
        concerned: its status reads cancelled, or it carries the cancel flag
        beside a ``checkpointed`` status that a child-record fold restored
        around the cancel."""
        return job.status == "cancelled" or (
            job.cancelled and job.status == "checkpointed")

    @staticmethod
    def _refuse_unresumable_cancelled_job(job: Job, *, from_parent: bool) -> None:
        """Refuse, in plain words, the cancelled jobs that have nothing the
        resume verb can continue: a job that never went through the
        scheduler, a judging worker, a later pipeline stage, and one shard
        asked for on its own."""
        rr = job.requested_resources or {}
        if job.executor != "slurm":
            raise ResubmitRefused(
                f"job {job.id} ran on this machine, not through the "
                "scheduler, and it did not keep a state it could continue "
                "from when it was cancelled — this local run cannot be "
                "resumed yet; submit it again")
        if not job.executor_job_id:
            raise ResubmitRefused(
                f"job {job.id} was cancelled before it was handed to the "
                "scheduler, so there is nothing to resume; submit the study "
                "again")
        if rr.get("judgeWorker"):
            raise ResubmitRefused(
                f"job {job.id} is a judging job, and a judging job keeps no "
                "partial progress — it cannot be resumed after a cancel; "
                "submit the study again")
        if str(job.kind) == "study-submit-bundle-continuation":
            raise ResubmitRefused(
                f"job {job.id} ran a later stage of its study (judging or "
                "analysis), and that stage cannot be resumed after a cancel "
                "yet — the responses already generated are kept on the "
                "server; to finish the study, submit it again")
        if str(job.kind) not in CANCEL_RESUMABLE_KINDS:
            raise ResubmitRefused(
                f"job {job.id} ({job.kind}) is not a study run, and resume "
                "after a cancel applies to study runs only — start it again "
                "the way it was first started")
        parent = rr.get("parentJob")
        if parent and not from_parent:
            raise ResubmitRefused(
                f"job {job.id} is one part of a larger run — resume the "
                f"whole run from job {parent} instead, so its parts are "
                "merged when they finish")

    def _cancelled_job_end_proof(self, job: Job, script: str) -> tuple[bool, str]:
        """``(ended, why)``: whether the cancelled scheduler job behind
        ``job`` has ENDED, by content first and the scheduler second.

        The exit marker (``slurm-<id>.exit``, written last by the script's
        own EXIT trap) proves it without a scheduler round trip. A job the
        scheduler killed outright writes no marker, so the scheduler's own
        record is asked next (``SlurmExecutor.job_end_evidence``, queue
        first, because accounting reads CANCELLED while the job's processes
        are still being stopped). Anything short of a positive answer is
        ``False``: the caller refuses with "wait, then try again"."""
        from .executors import job_end_marker_path
        slurm_id = str(job.executor_job_id)
        marker = job_end_marker_path(os.path.dirname(script), slurm_id)
        if os.path.isfile(marker):
            return True, "its exit marker is on disk"
        probe = getattr(self._slurm(), "job_end_evidence", None)
        if not callable(probe):
            return False, ("it left no exit marker, and this scheduler "
                           "connection cannot report whether a job has ended")
        try:
            evidence = probe(slurm_id)
        except Exception as exc:  # noqa: BLE001 - silence is not an ended job
            return False, ("the scheduler could not be asked "
                           f"({type(exc).__name__}: {exc})")
        return bool(evidence.ended is True), str(evidence.detail)

    def _cancel_parked_state(self, job: Job) -> dict:
        """What a cancelled scheduler job left on disk, read through its
        resume pointer (``<records>/<chain root>.resume``, the same file the
        re-executed script consults). Pure file reads. ``state`` is one of:

        - ``parked``: the run kept a state the script will continue from;
        - ``complete``: the run had already finished when the cancel landed
          (the script then only reports and packages it);
        - ``unstarted``: no pointer, so no run directory was ever created;
        - ``records``: it was stopped before it could save its place (in
          the middle of a response that outlasted the cancel's grace
          period), but its run directory holds completed response records
          it can be continued from. ``recordsRunDirectory`` is the directory
          whose place the resume saves, ``completedRecords`` how many
          records it keeps;
        - ``unparked``: it was stopped before it could save its place and
          cannot be continued from its records either (``detail`` says
          why, ``code`` names the reason), so re-executing would generate
          every response again;
        - ``mismatch``: the directory belongs to a different part of a
          sharded run than this job (``detail`` says which).
        """
        from ..experiment import resume as resume_mod
        from ..experiment import sharding as sharding_mod
        rr = job.requested_resources or {}
        records_dir = (rr.get("recordsDirectory")
                       or (job.result or {}).get("recordsDirectory"))
        if not isinstance(records_dir, str) or not records_dir:
            return {"state": "unstarted"}
        chain = [str(x) for x in (rr.get("resubmitChain") or [])]
        root_id = chain[0] if chain else job.id
        record_path = os.path.join(records_dir, f"{root_id}.json")
        found: dict = {"recordPath": record_path}
        pointer_path = resume_mod.pointer_path_for_record(record_path)
        pointer = resume_mod.read_pointer(pointer_path)
        if not pointer or not pointer.get("runDirectory"):
            return {**found, "state": "unstarted"}
        verb = str(pointer.get("verb") or "run")
        directory = str(pointer["runDirectory"])
        found.update({"verb": verb, "runDirectory": directory})
        if verb == "pipeline":
            return {**found, **self._cancel_parked_pipeline(directory)}
        disposition, _resolved = resume_mod.resolve_pointer(pointer_path,
                                                            verb=verb)
        if disposition == "complete":
            return {**found, "state": "complete"}
        saved = resume_mod.read_state(directory) or {}
        from_records = None
        if (disposition != "resume"
                or saved.get("reason") == resume_mod.RECORDS_REASON):
            # No place saved by the run itself: none at all, or one saved
            # FOR it from its records by an earlier resume, which a
            # continuation may have outrun before it was stopped the same
            # way. Either way the records on disk are what there is to
            # continue from, so they are read (and counted) afresh.
            from_records = resume_mod.records_basis(directory, verb=verb)
            if not from_records["qualifies"]:
                if disposition != "resume":
                    return {**found, "state": "unparked",
                            "code": from_records["code"],
                            "detail": from_records["reason"]}
                from_records = None     # the saved place still stands
        # Shard identity, as the run's own resume admission checks it: the
        # directory must be this job's shard of the run, or no shard at all.
        def _shard(index, count) -> str | None:
            try:
                return f"{int(index)}/{int(count)}"
            except (TypeError, ValueError):
                return None

        stamp = sharding_mod.read_shard_stamp(directory)
        expected = _shard(rr.get("shardIndex"), rr.get("shardCount"))
        on_disk = (_shard(stamp.get("shardIndex"), stamp.get("shardCount"))
                   if stamp is not None else None)
        if expected != on_disk:
            return {**found, "state": "mismatch",
                    "detail": ("its run folder holds "
                               + (f"part {on_disk}" if on_disk
                                  else "a whole run, not one part")
                               + " but the job is "
                               + (f"part {expected}" if expected
                                  else "a whole run"))}
        if from_records is not None:
            return {**found, "state": "records",
                    "recordsRunDirectory": directory,
                    "completedRecords": from_records["completedRecords"]}
        return {**found, "state": "parked",
                "completedRecords": _kept_record_count(directory, saved,
                                                       verb)}

    @staticmethod
    def _cancel_parked_pipeline(pipeline_directory: str) -> dict:
        """A cancelled PIPELINE job's kept state, from its ledger: finished
        stages are skipped on resume, and the run stage continues response
        by response when it parked. ``records`` when the run stage was
        stopped before it could save its place but holds completed response
        records to continue from (``recordsRunDirectory`` is the run
        stage's own directory, not the pipeline's), ``unparked`` when it
        holds none it can use (resuming would generate every response
        again), ``unstarted`` when no stage had finished."""
        from ..experiment import resume as resume_mod
        from ..experiment.pipeline_ledger import resolve_reference
        try:
            with open(os.path.join(pipeline_directory, "pipeline.json"),
                      encoding="utf-8") as handle:
                ledger = json.load(handle)
        except (OSError, ValueError):
            return {"state": "unstarted"}
        if not isinstance(ledger, dict):
            return {"state": "unstarted"}
        if ledger.get("disposition"):
            return {"state": "complete"}
        stages = ledger.get("stageResults") or {}
        run_stage = stages.get("run") if isinstance(stages, dict) else None
        run_stage = run_stage if isinstance(run_stage, dict) else {}
        run_dir = resolve_reference(run_stage.get("runDirectory"),
                                    pipeline_directory)
        if not (isinstance(run_dir, str) and run_dir and os.path.isdir(run_dir)):
            run_dir = None
        run_done = run_stage.get("status") == "completed" or (
            run_dir is not None and resume_mod.is_complete(run_dir, "run"))
        if run_dir is not None and not run_done:
            state = resume_mod.read_state(run_dir) or {}
            parked = resume_mod.is_resumable(run_dir, "run")
            if parked and state.get("reason") != resume_mod.RECORDS_REASON:
                return {"state": "parked",
                        "completedRecords": _kept_record_count(
                            run_dir, state, "run")}
            # No place saved by the run stage itself (see
            # ``_cancel_parked_state``): its records are read afresh.
            basis = resume_mod.records_basis(run_dir, verb="run")
            if basis["qualifies"]:
                return {"state": "records", "recordsRunDirectory": run_dir,
                        "completedRecords": basis["completedRecords"]}
            if parked:
                return {"state": "parked",
                        "completedRecords": state.get("completedRecords")}
            return {"state": "unparked", "code": basis["code"],
                    "detail": basis["reason"]}
        finished = sorted(
            name for name, entry in (stages.items()
                                     if isinstance(stages, dict) else [])
            if isinstance(entry, dict) and entry.get("status") == "completed")
        if not finished and not run_done:
            return {"state": "unstarted"}
        return {"state": "parked", "completedRecords": None,
                "finishedStages": finished}

    def _cancel_resume_admission(self, job: Job, script: str, *,
                                 allow_unstarted: bool = False) -> dict:
        """The gate a person's resume of a cancelled job must pass. Returns
        the admission (what was verified, stamped onto the record) or raises
        the plain refusal. No side effects.

        1. The scheduler confirms the cancelled job has ended. If that
           cannot be established the refusal says "wait, then try again":
           two processes must never write to one run directory. Asked FIRST,
           because a job still winding down may be about to save its place.
        2. The run kept something to continue from: a state it saved as it
           parked, or, when it was stopped in the middle of a response
           before it could save one, the completed response records in its
           run directory (state ``records``; the place is saved from them
           when the resume is carried out, never here). With neither,
           re-executing the script would start over, so the refusal says
           why and "submit the study again". A run that had already
           FINISHED when the cancel landed is admitted too: the script
           recognises a complete run and only reports and packages it,
           generating nothing.
           ``allow_unstarted`` (a sharded parent's fan-out only) lets a
           shard that never began start from the beginning, which loses
           nothing and lets the run's other parts be merged. The same goes
           for a shard that had begun but completed no response (state
           ``empty``): it has nothing to lose either, and refusing it would
           throw away every response the run's other parts completed.

        The run's own admission checks (manifest content hash, shard
        identity) are unchanged: the continuation re-executes the same
        script and runs them before it loads a model."""
        ended, why = self._cancelled_job_end_proof(job, script)
        if not ended:
            raise ResubmitRefused(
                f"job {job.id} was cancelled, but the scheduler has not yet "
                f"confirmed that it stopped ({why}). Two jobs must never "
                "write to the same run folder, so it cannot be resumed yet — "
                "wait a minute, then try again", wait=True)
        parked = self._cancel_parked_state(job)
        state = parked["state"]
        if (state == "unparked" and allow_unstarted
                and parked.get("code") == "noRecords"):
            state = "empty"
            parked = {**parked, "state": state}
        if state in ("parked", "complete", "records", "empty") or (
                state == "unstarted" and allow_unstarted):
            digest = None
            try:
                with open(parked.get("recordPath") or "", "rb") as handle:
                    digest = hashlib.sha256(handle.read()).hexdigest()
            except OSError:
                pass
            return {**parked, "endProof": why, "recordSha256": digest}
        if state == "mismatch":
            raise ResubmitRefused(
                f"job {job.id} cannot be resumed: {parked.get('detail')} — "
                "submit the study again")
        if state == "unparked":
            why = str(parked.get("detail")
                      or "its run folder holds no completed response")
            raise ResubmitRefused(
                f"job {job.id} was stopped before it could save its place, "
                f"and {why}, so there is nothing to resume; submit the "
                "study again")
        raise ResubmitRefused(
            f"job {job.id} was cancelled before it had started generating "
            "responses, so there is nothing to resume; submit the study "
            "again")

    def _save_place_from_records(self, job: Job, after_cancel: dict) -> None:
        """Carry out the ``records`` admission: save the place of a run that
        was stopped before it could save its own, from the completed
        response records in its run directory
        (``resume.adopt_records``: a line cut off in mid-write is dropped,
        anything the cut-off response left in a side stream is removed, and
        ``resume-state.json`` is written). The re-executed script then
        continues the run through its pointer exactly as it continues a
        parked one.

        Reached only after the admission, so the scheduler has already
        confirmed the cancelled job ended: nothing else is writing to the
        directory. Runs before sbatch, and raises the plain refusal when the
        directory no longer qualifies, so nothing is submitted that would
        start the study over. Repeating it is harmless: a crash between this
        and the submission leaves a saved place the next resume finds."""
        from ..experiment import resume as resume_mod
        directory = str(after_cancel.get("recordsRunDirectory") or "")
        try:
            adopted = resume_mod.adopt_records(directory, verb="run",
                                               log=job.log)
        except (resume_mod.ResumeError, OSError) as exc:
            raise ResubmitRefused(
                f"job {job.id} cannot be resumed: the place of its run could "
                f"not be saved from its response records ({exc}). Nothing "
                "was submitted; submit the study again") from exc
        kept = adopted.get("completedRecords")
        if isinstance(kept, int):
            after_cancel["completedRecords"] = kept
        job.log(
            "the cancelled run was stopped before it could save its place; "
            f"saved it from the {kept} completed response record(s) in "
            f"{directory}. A response that was still being generated when "
            "the run stopped has no record and is generated again")

    def _stamp_resumed_after_cancel(self, job: Job, child: Job,
                                    after_cancel: dict) -> None:
        """Record, on the CANCELLED job, that a person resumed it: the link
        to its continuation and what the admission verified. The record
        stays cancelled (a fold-restored ``checkpointed`` is set back), so
        the history reads cancel, then resume, in that order. The caller
        persists the record."""
        job.result = {**(job.result or {}), "resumedAfterCancel": {
            "continuation": child.id,
            "at": time.time(),
            "cancelledSchedulerJobID": (str(job.executor_job_id)
                                        if job.executor_job_id else None),
            "endProof": after_cancel.get("endProof"),
            "runDirectory": after_cancel.get("runDirectory"),
            "completedRecords": after_cancel.get("completedRecords"),
            # parked | records | complete | unstarted | empty: what the
            # cancelled job had left. Additive, 2026-10-04: ``records`` (it
            # saved no place, and was continued from its completed response
            # records) and ``empty`` (one part of a sharded run that had
            # begun, completed no response, and starts from the beginning).
            "state": after_cancel.get("state"),
            "recordSha256": after_cancel.get("recordSha256"),
        }}
        if job.status != "cancelled":
            job.status = "cancelled"
        job.finished_at = job.finished_at or time.time()
        kept = after_cancel.get("completedRecords")
        job.log(
            f"cancelled — resumed by a person as {child.id} (Slurm job "
            f"{child.executor_job_id}); the cancelled job was confirmed "
            f"ended first ({after_cancel.get('endProof')})"
            + (f"; {kept} completed response record(s) are kept and will "
               "not be generated again" if isinstance(kept, int) else "")
            + ("; the response in progress when the run stopped will be "
               "generated again" if after_cancel.get("state") == "records"
               else "")
            + ". This record stays cancelled; the continuation carries the "
              "run")

    @staticmethod
    def _after_cancel_answer(job: Job, continuation_id, after_cancel) -> dict:
        """The extra fields a resume-after-cancel answers with: the stamp,
        what was kept, and one sentence a client can show as it is."""
        if after_cancel is None:
            return {}
        kept = after_cancel.get("completedRecords")
        state = after_cancel.get("state")
        if state == "unstarted":
            sentence = (f"Job {job.id} was cancelled before it began, so it "
                        f"starts from the beginning as job {continuation_id}.")
        elif state == "empty":
            sentence = (f"Job {job.id} was cancelled before it had completed "
                        "a response, so it starts from the beginning as job "
                        f"{continuation_id}.")
        elif state == "complete":
            sentence = (f"Job {job.id} had already finished its run when the "
                        f"cancel arrived; job {continuation_id} now reports "
                        "and packages it. Nothing is generated again.")
        elif isinstance(kept, int):
            sentence = (f"Job {job.id} was cancelled; it now continues as "
                        f"job {continuation_id}. The {kept} response "
                        f"record{'' if kept == 1 else 's'} it had completed "
                        f"{'is' if kept == 1 else 'are'} kept and will not "
                        "be generated again.")
        else:
            sentence = (f"Job {job.id} was cancelled; it now continues as "
                        f"job {continuation_id}. Everything it had completed "
                        "is kept and will not be generated again.")
        from_records = state == "records"
        if from_records:
            # The run saved no place: it was stopped in the middle of a
            # response. Say so, and say what happens to that response.
            sentence += (" The run was stopped while a response was still "
                         "being generated; that response has no record, so "
                         "it will be generated again.")
        return {"resumedAfterCancel": True,
                "completedRecords": kept if isinstance(kept, int) else None,
                **({"resumedFromRecords": True} if from_records else {}),
                "message": sentence + " The cancelled job's record stays "
                                      "cancelled."}

    def _resume_sharded_parent_after_cancel(
            self, parent: Job, *, walltime: str | None,
            retry_refused_walltime: bool = False) -> dict:
        """Resume a CANCELLED sharded run: each cancelled shard continues
        through the one shared resubmit implementation (its own record stays
        cancelled and links to its continuation), and the parent, whose
        state is only ever derived from its shards, follows them again so
        the finished parts are merged.

        Admission is all-or-nothing and has no side effects: if any
        cancelled shard is not yet confirmed ended the answer is "wait, then
        try again"; if any cannot be continued the answer is "submit the
        study again". Nothing is submitted for a run that could never be
        merged. A shard that had not begun when it was cancelled, or had
        begun and completed no response, starts from the beginning (it has
        no responses to lose). A shard stopped in the middle of a response
        continues from its completed response records.

        A run cancelled AFTER its shards were merged (during judging or a
        later pipeline stage) is refused plainly: those stages keep no
        state this verb can continue."""
        rr = parent.requested_resources or {}
        result = parent.result or {}
        if (rr.get("continuationJob") or isinstance(rr.get("judgeFanout"), dict)
                or result.get("mergedRunDirectory")
                or result.get("pipelineDirectory")):
            kept = result.get("mergedRunDirectory") or result.get(
                "pipelineDirectory")
            raise ResubmitRefused(
                f"run {parent.id} was cancelled after its responses were "
                "generated, while a later stage (judging or analysis) was "
                "running. That stage cannot be resumed after a cancel yet. "
                "The generated responses are kept on the server"
                + (f" in {kept}" if kept else "")
                + "; to finish the study, submit it again")
        if ((result.get("cleanupIncomplete") or {}).get("pendingCancel")):
            raise ResubmitRefused(
                f"run {parent.id} is still being cancelled: the scheduler "
                "has not confirmed that every part stopped. Wait a minute, "
                "then try again", wait=True)
        self._refuse_the_refused_walltime(
            parent, walltime, acknowledged=retry_refused_walltime)
        # Review round 9: a Resume that acknowledges the refused walltime
        # retries THAT walltime. It is the one the person was shown (the
        # app's "Retry at <walltime>", the status line), and it may be an
        # earlier Resume's --walltime, which a Resume without one would
        # otherwise drop for the script's own. As an explicit --walltime, it
        # hands the first part to the scheduler in this request, so the
        # answer says what the scheduler did with it.
        was_given_up = self._held_gave_up(parent)
        retried_walltime: str | None = None
        if retry_refused_walltime and was_given_up:
            refused = str(((parent.result or {}).get("heldGaveUp") or {})
                          .get("walltime") or "")
            if refused and not walltime:
                # Review round 10: the stamp is the parts' own spelling (a
                # site default may be in days, 1-00:00:00) and was never
                # validated as a request is. Asked for in the form sbatch's
                # override takes, or refused plainly: a walltime SteerLab
                # cannot read is SteerLab's to say, never the scheduler's.
                from .executors import normalized_walltime
                readable = normalized_walltime(refused)
                if readable is None:
                    raise ResubmitRefused(
                        f"run {parent.id} was not resumed: SteerLab could "
                        "not read the walltime its parts were refused at "
                        f"({refused!r}), so it cannot ask the scheduler for "
                        "it again. Nothing was submitted, and the responses "
                        "it completed are kept. "
                        + unreadable_walltime_repair(parent.id)[:1].upper()
                        + unreadable_walltime_repair(parent.id)[1:],
                        code="unreadableWalltime",
                        repair=unreadable_walltime_repair(parent.id))
                walltime = readable
            if refused and same_walltime(walltime, refused):
                retried_walltime = refused
        stays = "stopped" if was_given_up else "cancelled"
        children = [(str(cid), self.get(str(cid)))
                    for cid in rr.get("shardChildren") or []]
        missing = [cid for cid, child in children if child is None]
        if missing:
            raise ResubmitRefused(
                f"run {parent.id} has lost the record of its part(s) "
                f"{', '.join(missing)}, so it cannot be resumed; submit the "
                "study again")
        after_cancel_tails: list[Job] = []
        checkpointed_tails: list[Job] = []
        held_tails: list[Job] = []
        waits: list[str] = []
        blockers: list[str] = []
        for _cid, child in children:
            if self._shard_effective(child)[0] == "succeeded":
                continue
            tail = self._shard_chain_tail(child)
            if self._cancelled_while_held(tail):
                # Issue #12: a part that was held for the cluster's job limit
                # and cancelled never reached the scheduler. It is held
                # again, and starts from the beginning when it is submitted.
                held_tails.append(tail)
            elif self._cancel_on_record(tail):
                script = self._resubmit_script_candidate(tail)
                try:
                    self._refuse_unresumable_cancelled_job(tail, from_parent=True)
                    if not script or not os.path.isfile(script):
                        raise ResubmitRefused(
                            f"job {tail.id}'s submission script is not on "
                            "record or not on disk")
                    self._cancel_resume_admission(tail, script,
                                                  allow_unstarted=True)
                except ResubmitRefused as exc:
                    (waits if exc.wait else blockers).append(str(exc))
                else:
                    after_cancel_tails.append(tail)
            elif tail.status == "checkpointed":
                checkpointed_tails.append(tail)
            elif tail.status in TERMINAL:
                blockers.append(f"job {tail.id} ended as {tail.status}")
        if blockers:
            raise ResubmitRefused(
                f"run {parent.id} cannot be resumed: " + "; ".join(blockers)
                + " — without every part the run cannot be merged; submit "
                "the study again")
        if waits:
            raise ResubmitRefused(
                f"run {parent.id} cannot be resumed yet: " + "; ".join(waits),
                wait=True)
        if not after_cancel_tails and not checkpointed_tails and not held_tails:
            raise ResubmitRefused(
                f"run {parent.id} has no cancelled part left to resume — "
                "its parts are finished or already running again; check the "
                "job list")
        from .executors import refusal_repair, submit_refusal_kind
        resumed: list[dict] = []
        not_resumed: list[str] = []
        # The scheduler's own refusals of this Resume for a limit that never
        # frees (a --walltime above the cluster's maximum for one job).
        limit_refusals: list[str] = []
        for tail in after_cancel_tails + checkpointed_tails:
            try:
                resumed.append(self.resubmit(tail.id, walltime=walltime,
                                             _from_parent=True))
            except Exception as exc:  # noqa: BLE001 - reported per part
                not_resumed.append(f"{tail.id}: {exc}")
                if submit_refusal_kind(str(exc)) == "otherLimit":
                    limit_refusals.append(str(exc))
        if held_tails and limit_refusals:
            # Review round 3: the scheduler has just refused exactly what a
            # held part would ask for (every part of a run asks for the same
            # resources, and this Resume's walltime). Holding it again would
            # only meet the same refusal on the next tick.
            not_resumed.extend(
                f"{tail.id}: not held again: the scheduler refused the same "
                "request for another part of this run" for tail in held_tails)
            held_tails = []
        # Under the held lock until the parent follows its parts again, so
        # the controller's held pass never sees these parts held under a
        # parent that still reads cancelled.
        # The scheduler's sentence when it refused the first part this Resume
        # holds again without saying why (review round 6): the answer then
        # says the parts are held, not that they continue.
        unexplained: str | None = None
        # Review round 7: why the first part is still held when it was handed
        # to the scheduler in this request (a named job count, no answer, a
        # maintenance window), so the answer never says the parts continue.
        held_reason: str | None = None
        held_why = ""
        with self._held_lock:
            # Re-checked under the lock (review round 5): two Resumes at once
            # each found these tails before either held them, and a tail held
            # twice leaves one continuation pending for ever. The first to
            # get here links the tail to its continuation; the other skips it.
            had_held = bool(held_tails)
            held_tails = [tail for tail in held_tails
                          if self._cancelled_while_held(tail)]
            if had_held and not held_tails and not resumed and not not_resumed:
                raise ResubmitRefused(
                    f"run {parent.id} has no cancelled part left to resume — "
                    "its parts are finished or already running again; check "
                    "the job list")
            held_entries = [self._hold_cancelled_part_again(tail,
                                                            walltime=walltime)
                            for tail in held_tails]
            if held_entries and walltime and not resumed:
                # Nothing of this Resume has reached the scheduler, and its
                # walltime is new to this run: the first held part is handed
                # to the scheduler now, so a definite refusal answers the
                # person here rather than failing the run on the next tick.
                # An answer that gives no reason is not one (review round 5):
                # the parts stay held, and the answer says so.
                first = self._first_held_part_now(parent, held_entries)
                if first.get("unexplained"):
                    unexplained = first["why"]
                elif first.get("held"):
                    held_reason, held_why = first["held"], first["why"]
                if first["refused"] is not None:
                    for entry in held_entries:
                        child = self.get(str(entry.get("jobId") or ""))
                        if child is not None and self.is_held(child):
                            self._withdraw_held_part(
                                child, "the Resume that held it again was "
                                       "refused")
                    if first["refused"] == "missingScript":
                        # Nothing was asked of the scheduler: say what is
                        # missing, and the repair is a fresh submission.
                        raise ResubmitRefused(
                            f"run {parent.id} was not resumed: "
                            f"{self._part_label(held_tails[0])} cannot be "
                            f"submitted, because {first['why']}. Nothing is "
                            f"running and the run stays {stays}; submit the "
                            "study again")
                    if first["refused"] == "unreadableWalltime":
                        # Review round 10: SteerLab's own reading failed;
                        # nothing was asked of the scheduler.
                        raise ResubmitRefused(
                            f"run {parent.id} was not resumed: "
                            f"{self._part_label(held_tails[0])} cannot be "
                            f"submitted, because {first['why']}. Nothing is "
                            f"running and the run stays {stays}. "
                            + unreadable_walltime_repair(parent.id)[:1].upper()
                            + unreadable_walltime_repair(parent.id)[1:],
                            code="unreadableWalltime",
                            repair=unreadable_walltime_repair(parent.id))
                    limit_refusals.append(first["why"])
                    not_resumed.extend(
                        f"{entry.get('resubmitOf')}: the scheduler refused "
                        "the request" for entry in held_entries)
                    held_entries = []
            resumed.extend(held_entries)
            if not resumed and limit_refusals:
                repair = refusal_repair(limit_refusals[0],
                                        then="resume the run again")
                raise ResubmitRefused(
                    f"run {parent.id} was not resumed: the scheduler refuses "
                    f"what it asks for ({limit_refusals[0][:300]}). "
                    f"{repair[:1].upper()}{repair[1:]}. Nothing is running, "
                    f"the run stays {stays}, and the responses it completed "
                    "are kept", code="schedulerRefused", repair=repair)
            if not resumed:
                raise ResubmitRefused(
                    f"no part of run {parent.id} could be resumed — "
                    + "; ".join(not_resumed))
            # The parent follows its shards again. Its state is derived, so
            # this is the same record going back to deriving; the cancel and
            # the resume both stay on its log and in the stamp.
            now = time.time()
            parent._cancel.clear()
            parent.status = "running"
            parent.finished_at = None
            parent.error = None
            # A run failed after a day of unexplained refusals is resumed
            # once: its stamp moves to history.
            gave_up = (parent.result or {}).get("heldGaveUp")
            parent.result = {**{key: value
                                for key, value in (parent.result or {}).items()
                                if key != "heldGaveUp"},
                             **({"heldGaveUpBefore": gave_up} if gave_up
                                else {}),
                             "resumedAfterCancel": {
                "at": now,
                "resumed": [{"job": entry.get("resubmitOf"),
                             "continuation": entry.get("jobId")}
                            for entry in resumed]}}
            self.store.update(parent)
        parent.log(
            ("run that gave up" if gave_up else "cancelled run")
            + f" resumed by a person: {len(resumed)} part(s) "
            "continue as "
            + ", ".join(str(entry.get("jobId")) for entry in resumed)
            + "; each cancelled part's own record stays cancelled, and this "
              "run follows its parts again so they are merged when they "
              "finish"
            + (f"; NOT resumed: {'; '.join(not_resumed)} — press Resume "
               "again for those" if not_resumed else ""))
        self.store.update(parent)
        # A part that was stopped in the middle of a response saved no
        # place and continues from its completed response records.
        from_records = any(entry.get("resumedFromRecords")
                           for entry in resumed)
        # Review round 9: a retry of the refused walltime says which it asked
        # for, typed and in words, whatever the scheduler did with it.
        retried = ({"retriedRefusedWalltime": retried_walltime}
                   if retried_walltime else {})
        at = f" at walltime {retried_walltime}" if retried_walltime else ""
        if unexplained is not None:
            # Review round 6: nothing of this Resume is running. The answer
            # says so, and why, with a typed field a client can act on.
            parent.log("its resumed parts are held, not running: the "
                       "scheduler refused the first without saying why "
                       f"({unexplained[:200]})")
            return {"ok": True, "resubmitOf": parent.id,
                    "resumedShards": resumed, "manualResubmit": True,
                    "resumedAfterCancel": True, "heldUnexplained": True,
                    "schedulerMessage": unexplained[:300], **retried,
                    **({"notResumed": not_resumed} if not_resumed else {}),
                    "message": (
                        f"Run {parent.id} was resumed{at}, but its "
                        f"{len(resumed)} part{'' if len(resumed) == 1 else 's'} "
                        f"{'is' if len(resumed) == 1 else 'are'} held, not "
                        "running: the scheduler refused the first without "
                        f"saying why ({unexplained[:200]}). It may be the "
                        "cluster's job limit, which frees as jobs end, or a "
                        "limit on this request, such as a walltime above the "
                        "cluster's limit for one job, which does not. "
                        "SteerLab asks again, waiting longer each time, and "
                        "stops the run after "
                        f"{round(HELD_UNEXPLAINED_BOUND_SECONDS / 3600)} hours "
                        "of such refusals, unless another part of it is with "
                        "the scheduler. Check the run's status; if its "
                        "parts stay held, check the walltime against the "
                        "cluster's limit for one job. Responses already "
                        "completed are kept.")}
        if held_reason is not None:
            # Review round 7: held for a reason that frees (a named job
            # count, a scheduler that did not answer, a maintenance window).
            # A success, as a hold at submission is, worded as held.
            until = {
                "jobLimit": ("until the cluster's job limit frees a slot "
                             f"(the scheduler said: {held_why[:200]}); "
                             "SteerLab submits them, in order, as slots free"),
                "maintenanceWindow": ("until the maintenance window no longer "
                                      "stands in the way of their walltime"),
            }.get(held_reason,
                  # Unanswered is not "not taken" (review round 8).
                  "until the scheduler answers: it did not answer about the "
                  f"first just now ({held_why[:200]}); SteerLab tries again, "
                  "and first checks whether that attempt landed")
            parent.log(f"its resumed parts are held {until}")
            return {"ok": True, "resubmitOf": parent.id,
                    "resumedShards": resumed, "manualResubmit": True,
                    "resumedAfterCancel": True, "heldReason": held_reason,
                    **({"schedulerMessage": held_why[:300]} if held_why
                       else {}), **retried,
                    **({"notResumed": not_resumed} if not_resumed else {}),
                    "message": (
                        f"Run {parent.id} was resumed{at}; its {len(resumed)} "
                        f"part{'' if len(resumed) == 1 else 's'} "
                        f"{'is' if len(resumed) == 1 else 'are'} held {until}. "
                        "Responses already completed are kept.")}
        waiting = sum(1 for entry in resumed if entry.get("held"))
        # Worded by what happened (review round 8): a run that gave up was
        # failed, not cancelled.
        stopped = ("stopped after a day of refusals that gave no reason"
                   if gave_up else "was cancelled")
        return {"ok": True, "resubmitOf": parent.id,
                "resumedShards": resumed, "manualResubmit": True,
                "resumedAfterCancel": True, **retried,
                **({"resumedFromRecords": True} if from_records else {}),
                **({"notResumed": not_resumed} if not_resumed else {}),
                "message": (
                    f"Run {parent.id} {stopped}; "
                    + (f"retried{at}, " if retried_walltime else "")
                    + f"{len(resumed)} of its "
                    f"part{'' if len(resumed) == 1 else 's'} now "
                    f"continue{'s' if len(resumed) == 1 else ''}"
                    + (f" ({waiting} held by SteerLab until the controller "
                       "submits them, in order)" if waiting else "")
                    + ". Responses already completed are kept and will not "
                    "be generated again."
                    + (" A response that was still being generated when its "
                       "part stopped has no record, so it will be generated "
                       "again." if from_records else ""))}

    def _await_concurrent_resubmission(self, job: Job, result_now: dict,
                                       timeout: float = 10.0) -> dict:
        """The race loser's coherent answer: another actor holds (or just
        consumed) the resubmission claim for ``job``. Wait briefly for the
        winner's ``resubmittedAs`` stamp — sbatch is seconds, the claim is
        already ours to lose — and report the continuation it launched. Only
        if the winner is still mid-flight after the wait does this refuse,
        and then with the situation, not a spurious failure.

        The wait re-reads the DURABLE store every pass (resume crash-safety,
        2026-07-23): the winner may be a sibling PROCESS over the same
        SQLite store, whose stamp and continuation record never appear in
        this process's in-memory catalog."""
        deadline = time.time() + timeout
        while True:
            durable = self.store.read_result(job.id)
            stamped = (durable.get("resubmittedAs")
                       or (job.result or {}).get("resubmittedAs")
                       or result_now.get("resubmittedAs"))
            if stamped:
                # Sync the in-memory record with the durable truth — WITHOUT
                # resurrecting the claim the stamp consumed. The hazard (CI
                # caught it on a slow runner, 2026-08-20): this durable read
                # can predate the same-process winner's stamp WRITE while the
                # shared in-memory job already carries the stamp, so `durable`
                # still holds the claim and a plain merge produces
                # {resubmittedAs, resubmitClaim} — a poisoned record that any
                # later store.update() would persist. Once a resubmittedAs
                # stamp exists ANYWHERE (durable, in-memory, or the CAS
                # answer), the claim is consumed by definition.
                merged = {**(job.result or {}), **durable}
                merged.pop("resubmitClaim", None)
                job.result = merged
            if not stamped:
                existing = self._existing_resubmission(job)
                if existing is not None:
                    stamped = existing.id
            if stamped:
                child = self.get(str(stamped))
                job.log(f"resume request raced a concurrent resubmission — "
                        f"already resumed as {stamped} (no second submission)")
                return {
                    "ok": True,
                    "jobId": str(stamped),
                    "resubmitOf": job.id,
                    "slurmJobID": child.executor_job_id if child else None,
                    "resubmitCount": int(
                        ((child.requested_resources if child else None) or {})
                        .get("resubmitCount") or 0),
                    "autoResubmitLimit": self._resubmit_limit(
                        job.requested_resources or {}),
                    "manualResubmit": True,
                    "alreadyResumed": True,
                }
            if time.time() >= deadline:
                raise ResubmitRefused(
                    f"job {job.id} is being resumed by another request right "
                    "now — nothing was double-submitted; check the job list "
                    "in a moment for the continuation")
            time.sleep(0.05)

    def _existing_resubmission(self, job: Job) -> "Job | None":
        """The newest job born as a resubmission of ``job``, or None.
        Existence alone counts — live or finished — because a resubmit
        happened exactly once regardless of how its continuation fared.

        Reads the DURABLE store, not the in-memory catalog (resume
        crash-safety, 2026-07-23): a sibling process over the same SQLite
        file may have written the continuation, and missing it here was
        exactly the double-submission window. Rows found durably are folded
        into this process's catalog (the already-live in-memory instance
        wins — it carries worker/cancel state)."""
        candidates: list[Job] = []
        for fresh in self.store.find_resubmissions_of(job.id):
            with self._lock:
                current = self._jobs.get(fresh.id)
                if current is None:
                    self._jobs[fresh.id] = fresh
                    current = fresh
            candidates.append(current)
        if not candidates:
            return None
        return max(candidates, key=lambda j: j.created_at)

    def _resubmit_note(self, job: Job, key: str, message: str) -> None:
        """Log an auto-resubmit situation loudly but once: repeat ticks with the
        identical situation stay silent; a CHANGED situation logs again."""
        if self._resubmit_notes.get(job.id) == (key, message):
            return
        self._resubmit_notes[job.id] = (key, message)
        job.log(message)

    def start_monitor(self, interval: float = 15.0,
                      housekeeping_interval: float = 3600.0,
                      watchdog_interval: float = 60.0,
                      stall_after: float | None = None) -> None:
        """Background reconciler: polls Slurm state so clients reconnecting by job
        id see live status and SSE streams close when the scheduler job ends.

        A second, low-frequency housekeeping tick (WS3) rides the same
        stop-event: it refreshes the expensive scans (purge risk, HF-cache
        inventory, evidence bundles) and folds throughput from terminal job
        records, persisting the snapshot so restarts serve stale-but-honest
        data. It never touches the reconcile cadence. Pass
        ``housekeeping_interval=0`` to disable it.

        **Open-issues §2.** Three changes make a stalled reconciler survivable:
        the stop event is CLEARED (it was never cleared, so a manager whose
        monitor had been stopped once could never be restarted — the new thread
        exited on its first ``wait``); every tick stamps ``_monitor_last_tick``
        so a stall is observable; and a watchdog thread re-runs the merge pass
        when the monitor has gone quiet for ``stall_after`` seconds. Pass
        ``watchdog_interval=0`` to disable the watchdog."""
        self._monitor_stop.clear()
        self._monitor_started_at = time.time()
        self._monitor_last_tick = self._monitor_started_at

        def loop():
            while not self._monitor_stop.wait(interval):
                # Stamp BEFORE the poll: the field means "the tick that is
                # running now started here", so a poll wedged inside an
                # unbounded scheduler call ages it just like a dead thread.
                self._monitor_last_tick = time.time()
                try:
                    self.poll_slurm()
                except Exception as exc:  # noqa: BLE001 - never let the monitor die
                    self._monitor_note(
                        f"poll failed: {type(exc).__name__}: {exc}")
                self._monitor_ticks += 1
        threading.Thread(target=loop, name="slurm-monitor", daemon=True).start()
        if watchdog_interval and watchdog_interval > 0:
            threading.Thread(
                target=lambda: self._watchdog_loop(
                    watchdog_interval, stall_after or max(10 * interval, 600.0)),
                name="slurm-monitor-watchdog", daemon=True).start()
        if housekeeping_interval and housekeeping_interval > 0:
            def housekeeping_loop():
                while True:
                    try:
                        from .housekeeping import refresh
                        refresh(jobs=self)
                    except Exception:  # noqa: BLE001 - never let the tick die
                        pass
                    if self._monitor_stop.wait(housekeeping_interval):
                        return
            threading.Thread(target=housekeeping_loop, name="housekeeping-tick",
                             daemon=True).start()

    def stop_monitor(self) -> None:
        self._monitor_stop.set()

    # --- monitor liveness, watchdog, and the operator's merge pass (§2) -------

    def _monitor_note(self, message: str) -> None:
        """One loud line on stderr, remembered for ``monitor_health``. The
        historical bare ``except … pass`` made a broken reconciler and an idle
        one look identical from outside the process."""
        self._monitor_last_error = message
        print(f"[jobs] monitor: {message}", file=sys.stderr, flush=True)

    def monitor_health(self) -> dict:
        """What the reconciler is doing, for the operator and for tests.

        ``stalledSeconds`` is the age of the tick currently in flight — the
        number that stayed at 0 in a healthy daemon and grew without bound in
        the two observed stalls."""
        now = time.time()
        last = self._monitor_last_tick
        return {
            "running": self._monitor_started_at is not None
                       and not self._monitor_stop.is_set(),
            "startedAt": self._monitor_started_at,
            "lastTickAt": last,
            "stalledSeconds": None if last is None else max(0.0, now - last),
            "ticks": self._monitor_ticks,
            "stalls": self._monitor_stalls,
            "lastError": self._monitor_last_error,
        }

    def _watchdog_loop(self, interval: float, stall_after: float) -> None:
        """Detect a monitor that has stopped ticking and run the merge pass on
        this thread instead.

        This is a WATCHDOG, not a cure. The root cause we can name and have
        fixed is the unbounded scheduler subprocess (``executors.py`` now
        passes a timeout everywhere); the watchdog covers the residual — any
        other way the single monitor thread can wedge — so that completed
        shards merge without a daemon cycle. It deliberately does NOT restart
        the monitor thread: a wedged thread is stuck in a syscall we cannot
        interrupt, and spawning a second poller would double-submit
        resubmissions. It runs the merge pass only, which is idempotent
        (``_merge_shard_parent`` returns early once ``runDirectory`` is
        stamped) and guarded by ``_merge_lock``."""
        while not self._monitor_stop.wait(interval):
            last = self._monitor_last_tick
            if last is None:
                continue
            stalled = time.time() - last
            if stalled < stall_after:
                continue
            self._monitor_stalls += 1
            self._monitor_note(
                f"WATCHDOG: no reconcile tick for {int(stalled)}s "
                f"(threshold {int(stall_after)}s) — the poll loop is wedged, "
                "very likely inside a scheduler command. Running the "
                "shard-merge pass here so completed shards still merge; "
                "cycle serverd to restore full reconciliation.")
            try:
                merged = self.run_merge_pass(blocking=False)
            except Exception as exc:  # noqa: BLE001 - the watchdog outlives it
                self._monitor_note(
                    f"WATCHDOG merge pass failed: {type(exc).__name__}: {exc}")
                continue
            self._monitor_note(f"WATCHDOG merge pass changed {merged} parent(s)")

    def run_merge_pass(self, *, blocking: bool = True) -> int:
        """The shard-parent reconciliation + merge pass, serialised.

        The one entry point to ``_reconcile_shard_parents`` for every caller —
        monitor tick, watchdog, and ``POST /api/jobs/reconcile`` — so two
        threads can never merge the same parent concurrently. A non-blocking
        caller that loses the race returns 0 rather than queueing behind a
        wedged holder."""
        if not self._merge_lock.acquire(blocking=blocking):
            return 0
        try:
            return self._reconcile_shard_parents()
        finally:
            self._merge_lock.release()

    def known_records_directories(self) -> list[str]:
        """Every records directory this store knows about, deduplicated and in
        a stable order. Both places a job can carry one (the live ``result``
        and the submit-time ``requestedResources`` stamp) are read, exactly as
        ``poll_slurm`` reads them."""
        seen: dict[str, None] = {}
        for job in self.list():
            for source in (job.result or {}, job.requested_resources or {}):
                value = source.get("recordsDirectory")
                if isinstance(value, str) and value.strip():
                    seen.setdefault(value, None)
        return list(seen)

    def reconcile_all(self, *, force: bool = False) -> tuple[int, list[str]]:
        """Fold child records from every known records directory.

        This is what an operator means by "reconcile everything": the
        single-directory verb requires knowing which submission is stuck,
        which is precisely what a stalled daemon makes hard to see.
        ``force`` re-folds record files this process already folded (see
        ``reconcile``)."""
        total = 0
        visited: list[str] = []
        for directory in self.known_records_directories():
            if not os.path.isdir(directory):
                continue
            visited.append(directory)
            try:
                total += self.reconcile(directory, force=force)
            except Exception as exc:  # noqa: BLE001 - one bad dir is not the set
                self._monitor_note(
                    f"reconcile of {directory} failed: "
                    f"{type(exc).__name__}: {exc}")
        return total, visited

    def reconcile(self, records_dir: str, *, force: bool = False,
                  only: set[str] | None = None) -> int:
        """Fold child-job JSON records into the single-writer store.

        Slurm child processes should write one JSON record per job into their
        scratch directory instead of opening ``jobs.sqlite`` directly.

        Idempotent by content (live controller incident, 2026-09-13): a
        records directory is shared by every submission of a workspace, and
        the poll loop folds the WHOLE directory whenever any one job reaches a
        terminal state — which re-folded a months-old sibling's record and
        resurrected its "checkpointed" status over the scheduler's
        "cancelled". A record file whose bytes this process already folded is
        skipped (and its child log lines are no longer re-appended on every
        fold); a rewritten file folds again. ``force`` (the operator's
        explicit reconcile verbs) folds everything regardless.
        """
        count = 0
        if not os.path.isdir(records_dir):
            return 0
        for name in sorted(os.listdir(records_dir)):
            if not name.endswith(".json"):
                continue
            if only is not None and name not in only:
                # A caller that waits for one job's record reads that file,
                # and folds no other job's.
                continue
            path = os.path.join(records_dir, name)
            try:
                with open(path, "rb") as handle:
                    raw = handle.read()
                data = json.loads(raw.decode("utf-8"))
            except (OSError, ValueError):
                continue
            digest = hashlib.sha256(raw).hexdigest()
            if not force and self._folded_record_digests.get(path) == digest:
                continue
            job_id = str(data.get("id") or data.get("jobID") or "")
            if not job_id:
                continue
            named = self.get(job_id)
            if named is not None:
                # A job resumed after a cancel STAYS cancelled: its record
                # file is still written under its id (the same script
                # re-executes), so what the continuation writes is folded
                # onto the continuation instead, and the record the
                # cancelled job itself left is not folded again.
                named = self._record_fold_target(named, data, digest)
                if named is None:
                    self._folded_record_digests[path] = digest
                    continue
            job = named or Job(id=job_id, kind=data.get("kind", "slurm-child"),
                               _store=self.store)
            # Reconciler bookkeeping the child cannot know must survive the
            # result replacement below: losing resubmittedAs would make the
            # auto-resubmit gate fall back to the (idempotent, but noisier)
            # repair scan on every subsequent tick; losing parentJob/shard
            # would orphan a shard child from its sharded parent's display
            # grouping (the child stamps its own "shard" when it ran with
            # --shard, but parentJob only the submitter knows). The
            # reconciler's own scheduler-state and checkpoint-time stamps are
            # what keep the poll loop quiescent and the staleness guard
            # honest across folds.
            preserved = {key: (job.result or {}).get(key)
                         for key in ("resubmittedAs", "parentJob", "shard",
                                     "lastSchedulerState", "checkpointedAt",
                                     "schedulerOutcome")}
            status_before_fold = job.status
            own_scheduler_job = (job.executor_job_id is not None
                                 and data.get("executorJobID")
                                 == job.executor_job_id)
            job.status = data.get("status", job.status)
            job.executor = data.get("executor", job.executor)
            job.executor_job_id = data.get("executorJobID", job.executor_job_id)
            from ..experiment import evidence_readiness
            decided = job.result
            written = data.get("result", job.result)
            if written is not None and not isinstance(written, dict):
                # Not an object: no result. A string here used to raise
                # out of the pass that polls the scheduler.
                written = None
            if written is None and evidence_readiness.of(decided) is not None:
                # A file with no result says nothing about the run's
                # evidence: what the controller decided stays, with the
                # result it is in.
                written = decided
            job.result = written
            if job.result is not decided:
                # What the controller decided about the run's evidence is
                # not in the file the job wrote (a third review of this
                # change, 2026-12-18: a fold put back an archive that was
                # superseded, or withheld, and dropped the readiness).
                evidence_readiness.carry_through_fold(decided, job.result)
            # The scheduler's word for how a run ended belongs to the state
            # it was recorded with. A record that folds in a DIFFERENT status
            # (a resumed run's continuation finishing under the chain's
            # first id, say) or a success drops it: "succeeded, but the
            # scheduler recorded TIMEOUT" describes an earlier attempt.
            if job.status == "succeeded" or job.status != status_before_fold:
                preserved["schedulerOutcome"] = None
            if job.started_at is None and own_scheduler_job:
                # No scheduler start was seen (accounting never answered
                # while the job was known): the record its own process wrote
                # says when the run began on the node.
                child_start = (job.result or {}).get("startedAt")
                if isinstance(child_start, (int, float)) and not isinstance(
                        child_start, bool):
                    job.started_at = float(child_start)
            # Throughput/provenance stamps from the WS2 child-record contract;
            # folded into the result so preflight estimators can read them
            # from the job store without re-opening scratch directories.
            for key in ("elapsedSeconds", "recordCount"):
                if key in data:
                    job.result = {**(job.result or {}), key: data[key]}
            for key, value in preserved.items():
                if value and not (job.result or {}).get(key):
                    job.result = {**(job.result or {}), key: value}
            job.error = data.get("error", job.error)
            job.output_artifacts = data.get("outputArtifacts", job.output_artifacts)
            job.finished_at = data.get("finishedAt", job.finished_at)
            with self._lock:
                self._jobs[job.id] = job
            self.store.insert(job)
            for line in data.get("logs", []):
                job.log(str(line))
            # Deliberately NOT a checkpoint witness: the poll loop decides
            # provenance from the status it held BEFORE its tick began, so a
            # fold restoring "checkpointed" over a terminal scheduler state
            # (the incident's shape) never counts as this instance seeing
            # the run checkpoint. A record an operator's explicit reconcile
            # verb moves into "checkpointed" is surfaced for a manual Resume.
            self._folded_record_digests[path] = digest
            count += 1
        return count

    def _record_fold_target(self, job: Job, data: dict,
                            digest: str) -> "Job | None":
        """Which job a child record written under ``job``'s id folds onto.

        Ordinarily ``job`` itself: a resubmitted run re-executes the same
        script, writes the same record file, and the first record of the
        chain keeps folding the run's progress. A job that a person resumed
        AFTER A CANCEL is the exception (``result.resumedAfterCancel``): it
        stays cancelled, so everything written after that resume folds onto
        the continuation it started. The whole resubmit chain is walked,
        because the cancelled link need not be the first one (a run that
        checkpointed, was resubmitted, and was then cancelled). The record
        the cancelled job itself left (matched by content, or by the
        scheduler job that wrote it) answers None: it is stale, and folding
        it onto the continuation would misreport a job that has only just
        been submitted."""
        seen = {job.id}
        current = job
        target = job
        writer = str(data.get("executorJobID") or "")
        while True:
            result = current.result or {}
            stamp = result.get("resumedAfterCancel")
            crossed = isinstance(stamp, dict) and bool(stamp.get("continuation"))
            if crossed:
                if digest and digest == stamp.get("recordSha256"):
                    return None
                if writer and writer == str(
                        stamp.get("cancelledSchedulerJobID") or ""):
                    return None
                # The continuation may have been written by another process
                # over the same store: look there before giving up on it.
                following = (self.get(str(stamp["continuation"]))
                             or self._existing_resubmission(current))
                if following is None or following.id in seen:
                    return None
                target = following
            else:
                next_id = result.get("resubmittedAs")
                following = self.get(str(next_id)) if next_id else None
                if following is None or following.id in seen:
                    return target
            seen.add(following.id)
            current = following

    def stream(self, job_id: str):
        job = self.get(job_id)
        if job is None:
            return
        sent = 0
        while True:
            logs = job.all_logs()
            for line in logs[sent:]:
                yield line
            sent = len(logs)
            if job.status in TERMINAL:
                yield f"[{job.status}]"
                return
            time.sleep(0.2)
