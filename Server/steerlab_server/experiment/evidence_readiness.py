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

import hashlib
import os
import time

SCHEMA = 1
KEY = "evidenceReadiness"
REFERENCE = "evidenceBundle"
SUPERSEDED = "supersededEvidenceBundles"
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
            if is_ready(earlier) and _same_archive(earlier, evidence) else {})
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


def _positions(result) -> dict[str, dict]:
    """:func:`places`, each under where it is: ``""`` for the result."""
    if not isinstance(result, dict):
        return {}
    found = {"": result}
    for key in ("runResult", "result"):
        if isinstance(result.get(key), dict):
            found[key] = result[key]
    return found


def _same_archive(one, other) -> bool:
    if not (isinstance(one, dict) and isinstance(other, dict)
            and one.get("bundlePath") and other.get("bundlePath")):
        return False
    if os.path.realpath(str(one["bundlePath"])) != os.path.realpath(
            str(other["bundlePath"])):
        return False
    digests = (one.get("bundleSha256"), other.get("bundleSha256"))
    return not all(digests) or digests[0] == digests[1]


def _is_on_disk(reference) -> bool:
    """Whether the bytes at a reference's path have the digest it names."""
    try:
        digest = hashlib.sha256()
        with open(str(reference["bundlePath"]), "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except (OSError, KeyError, TypeError):
        return False
    return digest.hexdigest() == reference.get("bundleSha256")


def carry_through_fold(before, after) -> None:
    """A record's result (``before``) is being replaced by the one its own
    job wrote to its record file (``after``, changed in place). What the
    controller decided about the run's evidence is not the job's to say,
    and is not in that file: it is carried over.

    Where a place of ``before`` states a readiness, the same place of
    ``after`` gets that readiness, the reference as it was decided (there
    or not), and the list of superseded archives; every other place is
    then brought into line (:func:`align`). Without this a file folded
    again (after a restart every file in a records directory is, and an
    operator can force it) put back the archive the job first made: one a
    correction had superseded, or one that was withheld.

    One case is the job's to say: its file names an archive the decision
    never saw (the job ran on and packaged itself again). That reference
    stands, nothing has examined it, and what the record named or
    withheld before is listed as superseded, so no listing offers it.
    A path the decision knows under another digest is such news only when
    the bytes there have the digest the file names: an archive written
    over in place after the job ended (release 0.9.26 did so on demand) is
    named by the file with the digest it used to have, and that is the
    older word, at every restart.

    A decision one level down goes to the result itself where the file's
    result has no such level."""
    was, now = _positions(before), _positions(after)
    for position, earlier in was.items():
        said = earlier.get(KEY)
        place = now.get(position, now.get(""))
        if not isinstance(said, dict) or place is None or (
                place is not now.get(position) and isinstance(
                    (was.get("") or {}).get(KEY), dict)):
            continue
        directories = (earlier.get("runDirectory"), place.get("runDirectory"))
        if all(isinstance(one, str) and one for one in directories) and (
                os.path.realpath(directories[0]) != os.path.realpath(directories[1])):
            continue    # the file speaks of another run than the decision
        seen = [earlier.get(REFERENCE), said,
                *(said.get("withheld") or []), *(earlier.get(SUPERSEDED) or [])]
        incoming = next((one.get(REFERENCE) for one in now.values()
                         if isinstance(one.get(REFERENCE), dict)
                         and one[REFERENCE].get("bundlePath")), None)
        known = any(_same_archive(incoming, one) for one in seen)
        if incoming is not None and not known and any(
                isinstance(one, dict) and one.get("bundlePath")
                and os.path.realpath(str(one["bundlePath"])) == os.path.realpath(
                    str(incoming["bundlePath"])) for one in seen):
            # The same path, under another digest than the decision's.
            known = not _is_on_disk(incoming)
        if incoming is not None and not known:
            # The archive the file names is the record's: it is not also
            # listed as superseded, whatever was at that path before.
            aside = [one for one in (earlier.get(SUPERSEDED) or [])
                     if isinstance(one, dict) and one.get("bundlePath")
                     and one["bundlePath"] != incoming["bundlePath"]]
            for one in (earlier.get(REFERENCE), *(said.get("withheld") or [])):
                if isinstance(one, dict) and one.get("bundlePath") and not any(
                        other["bundlePath"] == one["bundlePath"]
                        for other in (*aside, incoming)):
                    aside.append({"bundlePath": one["bundlePath"],
                                  "bundleSha256": one.get("bundleSha256")})
            if aside:
                place[SUPERSEDED] = aside
            continue
        place[KEY] = said
        for key in (REFERENCE, SUPERSEDED):
            if key in earlier:
                place[key] = earlier[key]
            else:
                place.pop(key, None)
        align(after, place)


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
