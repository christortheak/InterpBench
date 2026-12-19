"""Whether a run's evidence is ready to import, as a job's record says it.

How a run ended (``status``) and whether a verified archive of it is ready
are two facts. The second is ``evidenceReadiness``, beside the
``evidenceBundle`` it speaks for, in whichever of the three places a record
keeps that reference (``result``, ``result.runResult``, ``result.result``).

**The one invariant: ``evidenceBundle`` is on a record if, and only if, a
verified archive of the run is ready.** When the evidence is known
incomplete or unconfirmed the reference is taken off the record and named
under ``withheld``, so a reader that knows nothing of readiness finds no
archive, never an old one. A record with no ``evidenceReadiness`` is one
nothing has examined, and its reference means what it always did.

States: ``ready``; ``retrying`` (an archive is needed and could not be
written for a reason that can pass; the engine tries again);
``incomplete`` (the run's files do not make a complete archive; a person
repairs, then packages); ``unconfirmed`` (the run holds files its retained
parts do not rebuild; a person decides). A reader treats any other value
as not ready.

Standard library only: the listings and both clients read this shape, and
the engine writes it only through the functions here.
"""
from __future__ import annotations

import os
import time

SCHEMA = 1
KEY = "evidenceReadiness"
REFERENCE = "evidenceBundle"
READY = "ready"
RETRYING = "retrying"
INCOMPLETE = "incomplete"
UNCONFIRMED = "unconfirmed"

#: How much of an account is put on a record. The whole of it is in the
#: job's log; a record is read by every listing.
MAX_REASONS = 50
MAX_AFFECTED_FILES = 200


def places(result) -> list[dict]:
    """The objects of a record's result that may hold an archive reference,
    outermost first."""
    if not isinstance(result, dict):
        return []
    found = [result]
    for key in ("runResult", "result"):
        inner = result.get(key)
        if isinstance(inner, dict):
            found.append(inner)
    return found


def of(result) -> dict | None:
    """The readiness a record states, or None for a record nothing has
    examined."""
    for place in places(result):
        said = place.get(KEY)
        if isinstance(said, dict):
            return said
    return None


def is_ready(said) -> bool:
    return isinstance(said, dict) and said.get("state") == READY


def not_ready(result) -> dict | None:
    """A record's readiness when it says the evidence is NOT ready; None
    when it is ready, or nothing has examined the record."""
    said = of(result)
    return said if said is not None and not is_ready(said) else None


def withheld_paths(result) -> set[str]:
    """The archives a record says are on the server and are not the run's
    evidence, as real paths."""
    said = not_ready(result)
    return {os.path.realpath(str(one["bundlePath"]))
            for one in ((said or {}).get("withheld") or [])
            if isinstance(one, dict) and one.get("bundlePath")}


def _run(run_directory: str) -> dict:
    return {"schema": SCHEMA,
            "runId": os.path.basename(str(run_directory).rstrip(os.sep)),
            "runDirectory": run_directory}


def set_ready(place: dict, run_directory: str, evidence: dict, *,
              now: float | None = None, **said) -> dict:
    """``place`` names ``evidence`` as the run's verified archive. Whatever
    was withheld is no longer: the caller lists what the archive supersedes
    (``supersededEvidenceBundles``). ``said``: anything more to state."""
    # What was said of this same archive when it was first named (that it
    # corrects an earlier one; that a person took the run as it stands)
    # stays said when a later check finds the archive still holds.
    earlier = place.get(KEY)
    kept = ({key: earlier[key] for key in ("correction", "acceptedAsItStands")
             if key in earlier}
            if is_ready(earlier) and earlier.get("bundlePath") == evidence.get(
                "bundlePath") else {})
    place[REFERENCE] = evidence
    place[KEY] = {**_run(run_directory), "state": READY,
                  "checkedAt": time.time() if now is None else now,
                  "bundlePath": evidence.get("bundlePath"),
                  "bundleSha256": evidence.get("bundleSha256"),
                  **kept, **said}
    return place[KEY]


def set_not_ready(place: dict, state: str, run_directory: str, *,
                  reason: str, reasons=(), affected_files=(), repair: dict,
                  why_withheld: str | None = None, retry: dict | None = None,
                  now: float | None = None) -> dict:
    """``place`` says the run's evidence is not ready, and no longer names
    an archive: the one it named is listed under ``withheld``, with those
    withheld before it, each once."""
    now = time.time() if now is None else now
    earlier = place.get(KEY) if isinstance(place.get(KEY), dict) else {}
    withheld = [one for one in (earlier.get("withheld") or [])
                if isinstance(one, dict) and one.get("bundlePath")]
    reference = place.pop(REFERENCE, None)
    if isinstance(reference, dict) and reference.get("bundlePath") and not any(
            one["bundlePath"] == reference["bundlePath"] for one in withheld):
        withheld.append({"bundlePath": reference["bundlePath"],
                         "bundleSha256": reference.get("bundleSha256"),
                         "why": why_withheld or reason, "since": now})
    files = sorted({str(one) for one in affected_files if one})
    account = {**_run(run_directory), "state": state, "checkedAt": now,
               "reason": reason,
               "reasons": [str(one) for one in reasons][:MAX_REASONS],
               "affectedFiles": files[:MAX_AFFECTED_FILES],
               "repair": {"action": repair["action"],
                          "message": repair["message"],
                          "command": repair.get("command")},
               "withheld": withheld}
    if len(files) > MAX_AFFECTED_FILES:
        account["affectedFilesTruncated"] = True
    if retry is not None:
        account["retry"] = retry
    place[KEY] = account
    return account


def align(result, place: dict) -> None:
    """After a decision was written to ``place``: no other place of the
    record names an archive that decision does not. A record can name one
    archive in two places (a study run on the server names it in its
    child's result, and its submission lifts the reference to the root),
    and a reader released before readiness looks in all three: a reference
    left one level down would still be fetched. Where the decision names
    an archive, every place that named one names that one; where it names
    none, none does."""
    current = place.get(REFERENCE)
    for other in places(result):
        if other is place or REFERENCE not in other:
            continue
        if isinstance(current, dict):
            other[REFERENCE] = dict(current)
        else:
            other.pop(REFERENCE)


def last_named(place: dict) -> dict | None:
    """The archive ``place`` names, or, where the evidence is not ready,
    the one it named last: what a new check compares with the run."""
    reference = place.get(REFERENCE)
    if isinstance(reference, dict) and reference.get("bundlePath"):
        return reference
    said = place.get(KEY) if isinstance(place.get(KEY), dict) else {}
    withheld = [one for one in (said.get("withheld") or [])
                if isinstance(one, dict) and one.get("bundlePath")]
    return withheld[-1] if withheld else None


def for_listing(said: dict) -> dict:
    """What a listing of runs carries of a record's readiness."""
    return {key: said[key] for key in ("schema", "state", "reason", "repair",
                                       "checkedAt") if key in said}
