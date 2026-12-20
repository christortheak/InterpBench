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
UNAVAILABLE = "unavailableEvidenceBundles"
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


def named(result) -> list[tuple[dict, str, str | None]]:
    """Every archive a record's result names, as ``(holder, path, digest)``:
    the reference in each of its places, and each place's account where it
    says ready and repeats the pair. ``holder`` is the object that carries
    ``bundlePath`` and ``bundleSha256``."""
    found = []
    for place in places(result):
        for holder in (place.get(REFERENCE), place.get(KEY)):
            if not isinstance(holder, dict) or not holder.get("bundlePath"):
                continue
            if holder is place.get(KEY) and holder.get("state") != READY:
                continue
            found.append((holder, str(holder["bundlePath"]),
                          holder.get("bundleSha256") or None))
    return found


def place_of(result) -> tuple[dict | None, str | None]:
    """Where a record's result keeps its archive reference, and the run
    directory that archive is of: the first of its three places that
    states a readiness or names an archive kept in the run it is of."""
    from . import evidence_archives
    for place in places(result):
        said = place.get(KEY)
        if isinstance(said, dict) and isinstance(said.get("runDirectory"), str) \
                and said["runDirectory"]:
            return place, said["runDirectory"]
        reference = last_named(place)
        if reference is None or not isinstance(reference["bundlePath"], str):
            continue
        path = reference["bundlePath"]
        directory = os.path.dirname(path)
        name = evidence_archives.evidence_archive_name(os.path.basename(path))
        if (name and not name["partial"] and name["runId"] == os.path.basename(
                os.path.normpath(directory))):
            return place, directory
    return None, None


def named_for_runs(records, resolved: dict | None = None
                   ) -> dict[str, list[str] | None]:
    """For each run a succeeded job's record names an archive of, by the
    run directory's real path: the file names of those archives, where
    they are kept in the run, later generation first; None where the
    records' archives are kept elsewhere. This is what a listing follows
    for the run's evidence (``evidence_archives.followed``), in place of
    the name rule, which knows nothing of a record: a record does not
    always end on the highest generation (an archive a person asked for
    that was altered before it was adopted; a directory that lost what
    was verified keeps the earlier archive). A record that says its
    evidence is not ready names none, and is the listing's to withhold.

    No file is opened, and each run directory the records name is
    resolved once for a call, however many records name it: an archive
    path that is spelled inside its run directory is taken by its name
    (two full resolutions for each record cost ten times the listing; a
    third independent review, 2026-12-19). ``resolved``: the caller's
    own paths as it has resolved them already, by spelling, which this
    adds to: a listing that resolves each run's directory anyway pays for
    a record's only where the record spells it differently. A record that
    cannot be read says nothing, and does not stop the others from being
    read."""
    from . import evidence_archives
    found: dict[str, list[str] | None] = {}
    resolved = {} if resolved is None else resolved

    def real(path: str) -> str:
        if path not in resolved:
            resolved[path] = os.path.realpath(path)
        return resolved[path]

    for job in records:
        if getattr(job, "status", None) != "succeeded":
            continue
        try:
            place, directory = place_of(getattr(job, "result", None) or {})
            reference = (place or {}).get(REFERENCE)
            if (not directory or not isinstance(reference, dict)
                    or not isinstance(reference.get("bundlePath"), str)
                    or not reference["bundlePath"]):
                continue
            path = os.path.normpath(reference["bundlePath"])
            key = real(directory)
            if os.path.dirname(path) == os.path.normpath(directory):
                name = os.path.basename(path)
            else:
                path = real(path)
                name = os.path.basename(path) if os.path.dirname(path) == key else None
        except (ValueError, TypeError, AttributeError, OSError):
            continue             # a record that cannot be read says nothing
        if name is None:
            found.setdefault(key, None)
        elif not found.get(key):
            found[key] = [name]
        elif name not in found[key]:
            found[key].append(name)
    for names in found.values():
        if names:
            names.sort(key=lambda name: -int((
                evidence_archives.evidence_archive_name(name) or {}
            ).get("generation", 0)))
    return found


def names_only(result, evidence: dict) -> bool:
    """Whether a record names ``evidence`` and nothing else: every place
    that names an archive, and every ready account, gives this path AND
    this digest. An archive is the two together; a record that names the
    path under another digest anywhere is not in line with it (a fourth
    review of the controller, 2026-12-19, D5: the first place alone was
    compared, by path, so a record that named one path under two digests
    was never brought into line, and both clients refuse such a record)."""
    said = named(result)
    return bool(said) and all(
        os.path.realpath(path) == os.path.realpath(str(evidence.get("bundlePath")))
        and digest is not None and digest == evidence.get("bundleSha256")
        for _holder, path, digest in said)


def conflicts(result) -> dict[str, list[str]]:
    """The paths a record names under more than one digest, each with the
    digests: nothing on such a record says which bytes are meant."""
    digests: dict[str, list[str]] = {}
    for _holder, path, digest in named(result):
        known = digests.setdefault(os.path.realpath(path), [])
        if digest is not None and digest not in known:
            known.append(digest)
    return {path: known for path, known in digests.items() if len(known) > 1}


def off_the_disk(result, *, within: str, digest_of) -> dict[str, str | None]:
    """The archives in the directory ``within`` that a record names
    otherwise than they are on disk: under a digest the file at the path
    does not have, or under two digests where no file is. By path, with
    the digest on disk (``None`` where there is no file). A path named
    under one digest whose file is gone is left out: the record is not in
    doubt about it. ``digest_of``: the SHA-256 of a file, by its path."""
    within = os.path.realpath(within)
    said: dict[str, set] = {}
    for _holder, path, digest in named(result):
        real = os.path.realpath(path)
        if os.path.dirname(real) == within:
            said.setdefault(real, set()).add(digest)
    off: dict[str, str | None] = {}
    for real, digests in said.items():
        try:
            there = digest_of(real) if os.path.isfile(real) else None
        except OSError:
            continue                    # cannot be read now: nothing is said
        if (there is None and len(digests) > 1) or (
                there is not None and digests != {there}):
            off[real] = there
    return off


def bring_to_the_disk(result, *, within: str, digest_of,
                      now: float | None = None) -> bool:
    """Bring what a record names in ``within`` to the bytes that are on
    disk (:func:`off_the_disk`), for a job that did not succeed, whose
    archive is a failure's record and is written again under one path.
    Where a file is at the path, every place names it under the digest it
    has. Where none is and the record gave two digests, no place names it.
    Each pair that is not to be had is kept under :data:`UNAVAILABLE`, at
    the root: history, never offered. No readiness is stated: nothing here
    is anybody's verified evidence. Returns whether the record changed."""
    off = off_the_disk(result, within=within, digest_of=digest_of)
    if not off:
        return False
    now = time.time() if now is None else now
    gone = [one for one in (result.get(UNAVAILABLE) or []) if isinstance(one, dict)]

    def note(path: str, digest: str | None, why: str, holder: dict) -> None:
        # The receipt of the bytes that are gone goes with them: it is
        # never left beside a digest it does not describe.
        receipt = receipt_of(holder)
        holder.pop(ENTRIES, None)
        if digest is None:
            return
        for one in gone:
            if one.get("bundlePath") == path and one.get("bundleSha256") == digest:
                if receipt and ENTRIES not in one:
                    one.update(receipt)
                return
        gone.append({"bundlePath": path, "bundleSha256": digest,
                     "since": now, "why": why, **receipt})
    for place in places(result):
        for key in (REFERENCE, KEY):
            holder = place.get(key)
            if not isinstance(holder, dict) or not holder.get("bundlePath"):
                continue
            if key == KEY and holder.get("state") != READY:
                continue
            real = os.path.realpath(str(holder["bundlePath"]))
            if real not in off:
                continue
            there, digest = off[real], holder.get("bundleSha256") or None
            if there is None:
                note(str(holder["bundlePath"]), digest,
                     "no file is at this path, and the record named it "
                     "under more than one digest: the bytes are not on "
                     "this server, and cannot be downloaded", holder)
                if key == REFERENCE:
                    place.pop(REFERENCE)
            elif digest != there:
                note(str(holder["bundlePath"]), digest,
                     "the file at this path now has another digest (a "
                     "later failure of the run wrote its archive again): "
                     "the bytes this receipt names are not on this "
                     "server, and cannot be downloaded", holder)
                holder["bundleSha256"] = there
    if gone:
        result[UNAVAILABLE] = gone
    return True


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
    withheld = (said or {}).get("withheld")
    return {os.path.realpath(one["bundlePath"])
            for one in (withheld if isinstance(withheld, list) else [])
            if isinstance(one, dict) and isinstance(one.get("bundlePath"), str)
            and one["bundlePath"]}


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
                         "why": why_withheld or reason, "since": now,
                         **receipt_of(reference)})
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
    _keep_what_is_gone(was, now)


def _keep_what_is_gone(was: dict, now: dict) -> None:
    """The pairs a record lists as no longer to be had (:data:`UNAVAILABLE`)
    are the controller's to say, like its decision, and are not in the
    job's file: they are carried over, place by place. And a record never
    names, as its archive, a pair it lists as gone: where the file names
    one (a job that did not succeed names its partial archive under the
    digest of an earlier writing, at every restart), the reference takes
    the digest the bytes at that path have, or goes where no file is."""
    listed: list[dict] = []
    for position, earlier in was.items():
        gone = [one for one in (earlier.get(UNAVAILABLE) or [])
                if isinstance(one, dict) and one.get("bundlePath")]
        place = now.get(position, now.get(""))
        if not gone or place is None:
            continue
        have = [one for one in (place.get(UNAVAILABLE) or [])
                if isinstance(one, dict)]
        place[UNAVAILABLE] = have + [
            one for one in gone
            if not any(had.get("bundlePath") == one["bundlePath"]
                       and had.get("bundleSha256") == one.get("bundleSha256")
                       for had in have)]
        listed.extend(gone)
    if not listed:
        return
    for place in now.values():
        reference = place.get(REFERENCE)
        if not isinstance(reference, dict) or not any(
                one["bundlePath"] == reference.get("bundlePath")
                and one.get("bundleSha256") == reference.get("bundleSha256")
                for one in listed):
            continue
        # The reference is brought to other bytes, or goes: the receipt of
        # the bytes that are gone goes with the pair listed as gone, and is
        # never left beside a digest it does not describe.
        receipt = receipt_of(reference)
        reference.pop(ENTRIES, None)
        if receipt:
            for one in [*listed, *(had for other in now.values()
                                   for had in (other.get(UNAVAILABLE) or []))]:
                if (isinstance(one, dict) and ENTRIES not in one
                        and one.get("bundlePath") == reference.get("bundlePath")
                        and one.get("bundleSha256") == reference.get("bundleSha256")):
                    one.update(receipt)
        try:
            digest = hashlib.sha256()
            with open(str(reference["bundlePath"]), "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
        except FileNotFoundError:
            place.pop(REFERENCE)
            continue
        except OSError:
            continue              # cannot be read now: nothing is said
        reference["bundleSha256"] = digest.hexdigest()


#: The packager's per-file list on a receipt: what the archive whose digest
#: it sits beside holds.
ENTRIES = "entries"


def receipt_of(pair) -> dict:
    """``{"entries": [...]}`` where ``pair`` carries the packager's list of
    what its archive held, else nothing. Wherever a record moves a pair it
    named (withheld, gone), the list goes with it: it is the record's own
    word on what those bytes held, and nothing else keeps it for certain
    (the store's account can fail to be written, or be lost)."""
    entries = pair.get(ENTRIES) if isinstance(pair, dict) else None
    return {ENTRIES: [dict(one) if isinstance(one, dict) else one
                      for one in entries]} if isinstance(entries, list) and entries else {}


def with_its_receipt(reference, result) -> dict | None:
    """``reference``, with the list of what its archive held where it has
    none and the record keeps one for the same pair elsewhere: under
    ``withheld``, :data:`UNAVAILABLE`, or :data:`SUPERSEDED`, in any place.
    A list is only ever borrowed for the same path AND digest."""
    if not isinstance(reference, dict) or receipt_of(reference) or not (
            reference.get("bundlePath") and reference.get("bundleSha256")):
        return reference
    try:
        at = os.path.realpath(str(reference["bundlePath"]))
    except (ValueError, OSError):
        return reference
    for place in places(result):
        said = place.get(KEY) if isinstance(place.get(KEY), dict) else {}
        for one in (place.get(REFERENCE), *_listed(said.get("withheld")),
                    *_listed(place.get(UNAVAILABLE)), *_listed(place.get(SUPERSEDED))):
            if not isinstance(one, dict) or one.get("bundleSha256") != reference[
                    "bundleSha256"] or not receipt_of(one):
                continue
            try:
                same = os.path.realpath(str(one.get("bundlePath"))) == at
            except (ValueError, OSError):
                same = False
            if same:
                return {**reference, **receipt_of(one)}
    return reference


def _listed(value) -> list:
    return value if isinstance(value, list) else []


def share_receipts(result) -> None:
    """Every place of ``result`` that names an archive without the list of
    what it held gets the list another place keeps for the same path and
    digest (a record names one archive in up to three places, and a list
    left on one of them is still the record's word on those bytes)."""
    for place in places(result):
        reference = place.get(REFERENCE)
        if isinstance(reference, dict) and not receipt_of(reference):
            found = with_its_receipt(reference, result)
            if found is not reference and receipt_of(found):
                reference.update(receipt_of(found))


def gained_since_recorded(gained: dict | None, before, *, now: float,
                          same_archive: bool = False) -> dict | None:
    """What a record says where its evidence rests on an archive put at
    the recorded path in place of the one the record named, which holds
    every file the record's receipt lists, as it lists it, and more
    (``evidence_decision.Survey.gained``), as ``gainedSinceRecorded``:
    ``recorded`` (the pair the record named), ``gained`` (the files beyond
    the receipt, capped like every list on a record), ``gainedCount``, and
    ``since``. ``before``: what the record already says, kept while the
    record is ready and this decision found nothing new, or found the same
    recorded pair again. It is a fact of the run's history, as
    ``replacementNotCompared`` is: an archive packed again (the same
    members, another digest) does not end it (it did, and the other note
    stayed; a second independent review, 2026-12-19). ``same_archive`` is
    no longer consulted, and is accepted for the callers that pass it."""
    del same_archive
    if gained:
        recorded = gained.get("recorded") or {}
        names = [str(one) for one in (gained.get("gained") or [])]
        if isinstance(before, dict) and before.get(
                "recorded") == {"bundlePath": recorded.get("bundlePath"),
                                "bundleSha256": recorded.get("bundleSha256")}:
            return before
        said = {"recorded": {"bundlePath": recorded.get("bundlePath"),
                             "bundleSha256": recorded.get("bundleSha256")},
                "gained": names[:MAX_AFFECTED_FILES], "gainedCount": len(names),
                "since": now}
        if len(names) > MAX_AFFECTED_FILES:
            said["truncated"] = True
        return said
    if isinstance(before, dict) and isinstance(before.get("recorded"), dict):
        return before
    return None


def last_named(place: dict) -> dict | None:
    """The archive ``place`` names, or, where the evidence is not ready,
    the one it named last: what a new check compares with the run."""
    reference = place.get(REFERENCE)
    if isinstance(reference, dict) and reference.get("bundlePath"):
        return reference
    said = place.get(KEY) if isinstance(place.get(KEY), dict) else {}
    withheld = said.get("withheld")
    withheld = [one for one in (withheld if isinstance(withheld, list) else [])
                if isinstance(one, dict) and one.get("bundlePath")]
    return withheld[-1] if withheld else None


def departure(over: dict, *, since: float) -> dict:
    """What a record says where the archive it names was taken as the
    later word over an earlier verified one and does not hold all of it
    (``evidence_decision.Baseline.over``), as ``departsFromVerified``:
    the earlier archive, the files missing and changed, capped like every
    list on a record, with the count of each."""
    missing = [str(one) for one in (over.get("missing") or [])]
    changed = [str(one) for one in (over.get("changed") or [])]
    earlier = over.get("earlier") or {}
    said = {"earlier": {"bundlePath": earlier.get("bundlePath"),
                        "bundleSha256": earlier.get("bundleSha256")},
            "since": since,
            "missing": missing[:MAX_AFFECTED_FILES],
            "changed": changed[:MAX_AFFECTED_FILES],
            "missingCount": len(missing), "changedCount": len(changed)}
    if max(len(missing), len(changed)) > MAX_AFFECTED_FILES:
        said["truncated"] = True
    return said


def replacement_not_compared(uncompared: dict | None, before, *,
                             now: float) -> dict | None:
    """What a record says where its evidence rests on an archive that was
    put at the recorded path in place of the one the record named, and
    could not be compared with it (``evidence_decision.Survey.uncompared``),
    as ``replacementNotCompared``: ``recorded`` (the pair the record named,
    which is not on the server), ``reason``, and ``since``, the time it was
    first said. ``before``: what the record already says, which is kept
    where it is of the same recorded pair, or where this decision found
    nothing new to say."""
    if isinstance(before, dict) and isinstance(before.get("recorded"), dict) and (
            uncompared is None or before["recorded"] == uncompared.get("recorded")):
        return before
    if not uncompared:
        return None
    recorded = uncompared.get("recorded") or {}
    said = {"recorded": {"bundlePath": recorded.get("bundlePath"),
                         "bundleSha256": recorded.get("bundleSha256")},
            "reason": str(uncompared.get("reason") or ""),
            "since": now}
    if uncompared.get("listUnusable"):
        # The record has a list for the archive it named, and it could not
        # be used: why, distinct from a record that lists nothing.
        said["listUnusable"] = str(uncompared["listUnusable"])
    return said


def for_listing(said: dict) -> dict:
    """What a listing of runs carries of a record's readiness."""
    return {key: said[key] for key in ("schema", "state", "reason", "repair",
                                       "checkedAt") if key in said}
