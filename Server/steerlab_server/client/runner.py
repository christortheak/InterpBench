"""The runner HTTP adapter — Phase 2 of the portability program.

A **runner** is an engine serving ``steerlab_server.api`` over HTTP: it
executes what this client authored. :class:`RunnerClient` is the whole surface
the client uses to reach one, and it is deliberately small — six concerns, in
the order a study travels:

===========================  ==================================================
concern                      route(s) it speaks
===========================  ==================================================
capabilities / identity      ``GET  /api/info``, ``GET /api/capabilities``
upload a run bundle          ``POST /api/bundles/upload``
submit an uploaded bundle    ``POST /api/bundles/inspect`` (the pre-check),
                             ``POST /api/studies/submit-bundle``
job get / list / cancel      ``GET  /api/jobs/{id}``, ``GET /api/jobs``,
                             ``POST /api/jobs/{id}/cancel``
job logs                     ``GET  /api/jobs/{id}`` (``logTail``),
                             ``GET  /api/jobs/{id}/stream`` (follow),
                             ``GET  /api/jobs/{id}/log-tail`` (``--tail``)
job status                   ``GET  /api/jobs/{id}/status``
evidence bundle download     ``GET  /api/bundles/download?path=…``
===========================  ==================================================

Every route above **already exists**. Nothing here asks the engine for a new
endpoint, a ``v2`` of an old one, or a shape it does not already return: the
payload keys below were transcribed out of ``api/routes.py`` and
``api/submissions.py``, not designed. That is the same discipline Phase 1b
applied to the authoring verbs, and for the same reason — an adapter that
invents a wire format makes the engine's tests stop being the client's tests.

Two integrity checks are the point of this module
--------------------------------------------------

Everything else here is plumbing; these two are why the adapter exists rather
than a `curl` in a shell script.

1. **Upload is verified against the runner's own digest.** The client hashes
   the file it sends; the runner hashes the bytes it received
   (``upload_bundle`` in ``api/routes.py`` streams into a SHA-256 as it
   writes). :meth:`RunnerClient.upload_run_bundle` refuses when the two
   disagree — a truncated or mangled upload must never become a submitted
   study, because everything downstream (the run's manifest snapshot, the
   evidence, the citation) inherits that bundle's identity.

2. **Evidence is verified before the caller can import it.**
   :meth:`RunnerClient.download_bundle` streams to a caller-supplied TEMP path,
   hashing as it goes, and only moves the file to its destination once the
   digest matches what the runner reported. A mismatch leaves the destination
   untouched and the temp file deleted. This is the client half of contract
   ``evidence-outer-hash-pre-extraction`` (§3, Phase 1a's G3): the outer digest
   travels out of band and the recipient checks it BEFORE opening the archive.
   The adapter deliberately stops there — it does not import. Importing is
   ``steerlab bundle import --sha256 <digest>``, a separate, explicit act
   against a named workspace.

Retries and idempotency
-----------------------

**No retry policy in this phase beyond idempotent GETs**, and no automatic
retry at all — the adapter makes one attempt and reports what happened. What a
CALLER may safely retry, stated so nobody has to guess:

* ``info`` / ``capabilities`` / ``job`` / ``jobs`` / ``job_logs`` / ``inspect``
  — plain reads. Retry freely.
* ``upload_run_bundle`` — **idempotent to retry.** Each upload lands in its own
  server-minted staging directory (``make_unique_run_directory``), so a retry
  costs disk and produces a second path, but never a second *effect*. The sha
  check makes a partial first attempt visible rather than silent.
* ``download_bundle`` — **idempotent to retry.** It is a GET, and the write is
  temp-then-verify-then-move.
* ``cancel_job`` — idempotent in effect (cancelling a cancelled job is a
  no-op), though the route answers 502 when ``scancel`` does not confirm; that
  is a real state to report, not a state to retry blindly.
* ``submit_uploaded_bundle`` — **NOT idempotent. Never retry it automatically.**
  Each call creates a job and may spend a scheduler allocation. A timeout on
  submit is genuinely ambiguous (the job may exist), and the repair is to LOOK
  — ``runner jobs`` — not to submit again. That is why the sha pre-check
  happens on a separate, idempotent ``inspect`` call *before* the submit: the
  one thing worth verifying is verified while verifying is still free.
  Since public issue #11 every submit carries a ``submissionKey``
  (:func:`submission_key`), and a runner that advertises
  ``cluster.submissionKey`` answers a repeat with the job the first request
  created while that job is being prepared or has not ended. That makes a
  repeat by a PERSON harmless there; this adapter still never repeats one
  itself, and a submit that was sent and never answered raises
  :class:`SubmitOutcomeUnknown` (``pending``), never a failure.

The token
---------

The bearer token is an explicit constructor input and is never written
anywhere. It is not in the envelope, not in a log line, not in an exception
message, not in a ``repr``, and not in a URL (it rides an ``Authorization``
header). :meth:`RunnerClient.scrub` is applied to every message this module
raises, so even an upstream string that happened to contain the token comes
out redacted. The CLI never accepts a bare ``--token`` flag — argv is world
readable in a process listing — only ``$STEERLAB_RUNNER_TOKEN`` or
``--token-file``.

Why httpx and not stdlib ``urllib``
-----------------------------------

``httpx`` is a declared client dependency (``pyproject.toml``
``[project] dependencies``) and it is imported LAZILY, inside the adapter's
methods' module, never by ``client_cli``. Four reasons it earns the line:

1. **It costs the install nothing new.** ``httpx==0.28.1`` and its whole
   closure are already pinned in both committed platform locks, pulled in by
   ``huggingface_hub`` — so ``uv pip compile --extra all`` resolves the same
   package set it resolved before. Pure wheels, no compiler, no CUDA.
2. **The in-process test and the TCP test run the SAME adapter code.**
   ``starlette.testclient.TestClient`` *is* an ``httpx.Client``, so the
   ``http_client`` seam below drives the real ASGI app in one test and a real
   socket in another with no second implementation and no fake. With urllib
   the in-process half would be testing a mock of the adapter.
3. **Streaming both ways, with the hashing in our hands.** A chunked request
   body from a file (uploads are archives, not strings) and ``iter_bytes()``
   on the response (so the download can hash and size-cap as it arrives rather
   than after). ``urllib.request`` gives neither without dropping to
   ``http.client``.
4. **Timeouts and TLS as parameters.** One ``timeout=`` covering connect/read/
   write, and ``verify=`` taking a bool or a CA-bundle path; the urllib
   equivalent is a hand-built ``ssl.SSLContext`` plus a per-call socket
   timeout, which is exactly the sort of security-relevant plumbing a client
   should not be reimplementing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from urllib.parse import quote, urlsplit, urlunsplit

#: A SHA-256 pin as this client accepts it: exactly 64 hex characters, case
#: folded. Checked by SHAPE before anything is compared against it.
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")

#: Read/connect/write budget for one request, in seconds. Generous: a runner
#: on a cluster login node can be slow to answer while its filesystem is busy,
#: and an adapter that gives up early turns a slow answer into a phantom
#: failure the caller cannot distinguish from a real one.
DEFAULT_TIMEOUT = 60.0

#: How long a study submission may take to answer, in seconds (public issue
#: #11). The server measures every task prompt before it answers, which for
#: several hundred long transcripts takes minutes; a client that stopped
#: waiting at :data:`DEFAULT_TIMEOUT` reported a failure while the job was
#: still being created. The same hour the science routes allow. An explicit
#: caller budget (``timeout=``) still takes precedence.
SUBMIT_TIMEOUT = 3600.0

#: The version of the submission-key derivation (:func:`submission_key`).
#: 2: the bundle is named by its content (:func:`bundle_content_digest`), not
#: by its archive digest, which a repackaging changes.
SUBMISSION_KEY_VERSION = 2

#: How much of an evidence bundle the client will accept by default before
#: refusing. A cap the CALLER can raise, never a silent truncation: the
#: download refuses and deletes the partial rather than handing back a short
#: file that would fail its digest check for a reason nobody could read.
DEFAULT_MAX_DOWNLOAD_BYTES = 4 * 1024 * 1024 * 1024      # 4 GiB

#: Upload chunk. Matches nothing on the server side on purpose — the route
#: reads ``request.stream()`` and hashes whatever arrives.
UPLOAD_CHUNK_BYTES = 1024 * 1024

#: The header ``POST /api/bundles/upload`` reads the destination filename from.
#: The route accepts a RAW body precisely so the core server needs no
#: ``python-multipart``; this header is how the name travels instead.
FILENAME_HEADER = "X-SteerLab-Filename"
#: The route a run bundle or a request archive is uploaded to.
BUNDLE_UPLOAD_PATH = "/api/bundles/upload"

#: What the runner reports as its own identity, for the submit envelope. Read
#: off ``GET /api/info`` (``routes._info_payload``).
IDENTITY_KEYS = ("service", "engineVersion", "root",
                 "rootLooksLikeSourceCheckout")

#: Where an evidence bundle reference hides in a job's ``result``, in the three
#: shapes the engine really writes it — a direct in-process job
#: (``jobs._retain_partial_evidence``), a bundle-execute child record folded in
#: as ``runResult`` (``submissions._read_child_record``), and the reconciler's
#: nested ``result`` (``jobs._continuation_evidence``). Transcribed rather than
#: chosen: a client that knew only one shape would report "no evidence" for a
#: run that produced some.
EVIDENCE_RESULT_PATHS = (("evidenceBundle",),
                         ("runResult", "evidenceBundle"),
                         ("result", "evidenceBundle"))

#: Beside each of those references a record may say whether the run's
#: evidence is ready to import (the engine's
#: ``experiment.evidence_readiness``; external review 2026-12-18, C2). The
#: key and the one state that means "use the reference" are transcribed
#: here, as the places above are: this adapter imports nothing of the
#: engine's. Every other state, one from a later engine included, is "not
#: ready". A record without the key is one nothing has examined, and its
#: reference means what it always did.
EVIDENCE_READINESS_KEY = "evidenceReadiness"
EVIDENCE_READY_STATE = "ready"
#: The one not-ready state the server repairs on its own.
EVIDENCE_RETRYING_STATE = "retrying"


def evidence_readiness(record) -> dict | None:
    """What a job's record says about whether its evidence is ready, or
    ``None`` for a record nothing has examined."""
    result = record.get("result") if isinstance(record, dict) else None
    if not isinstance(result, dict):
        return None
    for place in (result, result.get("runResult"), result.get("result")):
        said = place.get(EVIDENCE_READINESS_KEY) if isinstance(place, dict) else None
        if isinstance(said, dict):
            return said
    return None


def evidence_not_ready(record) -> dict | None:
    """The record's account when it says the evidence is NOT ready; ``None``
    when it is ready, or nothing has examined the record."""
    said = evidence_readiness(record)
    if said is None or said.get("state") == EVIDENCE_READY_STATE:
        return None
    return said


def _evidence_choice(record) -> tuple[dict | None, dict | None]:
    """The archive a job's record offers, and the conflict that stops it
    offering one: ``(reference, conflict)``, at most one of them set.

    The path and the digest are read TOGETHER. A record can name an archive
    in three places, and a reader that took the path from one and the digest
    from another, or the first reference at the path whatever digest it
    carried, fetched bytes under a digest that was never theirs (external
    review 2026-12-19, D5). The rule, which the app's reader shares
    (``EvidenceReadiness.offer``) and the shared cases pin:

    - a record that says its evidence is not ready offers nothing;
    - an account that says ready names the archive, and where it carries a
      digest that pair is the answer, whatever a reference left elsewhere
      on the record says of the same path;
    - otherwise the path is the account's, or with no account the outermost
      reference's (as the engine reads a record), and the digest is the one
      the references to that path carry;
    - one path under two digests, with nothing to say which, is a conflict:
      nothing is offered, and the caller says so before any bytes move.
    """
    said = evidence_readiness(record)
    if said is not None and said.get("state") != EVIDENCE_READY_STATE:
        return None, None
    result = record.get("result") if isinstance(record, dict) else None
    if not isinstance(result, dict):
        return None, None
    # A path or a digest is a non-empty string, as the app's reader takes
    # it: anything else on a record is not one, and is not handed on.
    def path_of(reference) -> str | None:
        value = reference.get("bundlePath")
        return value if isinstance(value, str) and value else None

    def digest_of(reference) -> str | None:
        value = reference.get("bundleSha256")
        return value.lower() if isinstance(value, str) and value else None

    named = []
    for path in EVIDENCE_RESULT_PATHS:
        cursor = result
        for key in path:
            cursor = cursor.get(key) if isinstance(cursor, dict) else None
            if cursor is None:
                break
        if isinstance(cursor, dict) and path_of(cursor):
            named.append(cursor)

    account = said or {}
    where = path_of(account) or (path_of(named[0]) if named else None)
    if not where:
        return None, None
    there = [reference for reference in named if reference.get("bundlePath") == where]
    stated = digest_of(account) if path_of(account) else None
    if stated:
        for reference in there:
            if digest_of(reference) == stated:
                return reference, None
        return {"bundlePath": where, "bundleSha256": account["bundleSha256"]}, None
    digests: list[str] = []
    for reference in there:
        digest = digest_of(reference)
        if digest and digest not in digests:
            digests.append(digest)
    if len(digests) > 1:
        return None, {"bundlePath": where, "bundleSha256": digests}
    for reference in there:
        if digests and digest_of(reference) == digests[0]:
            return reference, None
    # No digest anywhere: the path alone, and nothing that is not a digest.
    return {**(there[0] if there else {}), "bundlePath": where, "bundleSha256": None}, None


#: What a ready record may still say about the archive it offers
#: (``docs/EVIDENCE-CUSTODY.md``), in the order an advisory says them. None
#: of these stops an import: each is said with it, and kept with it.
EVIDENCE_ADVISORY_KINDS = ("discrepancy", "departsFromVerified",
                           "acceptedAsItStands", "replacementNotCompared",
                           "gainedSinceRecorded", "unavailableEvidenceBundles")
#: How many files a sentence names before it says how many more.
_SHOWN_FILES = 10
#: The most of any list an advisory carries, as the engine caps every list
#: on a record; the true count is said beside it.
ADVISORY_LIST_CAP = 200
#: A count is a JSON integer from 0 to this (one any JSON reader holds
#: exactly); anything else is not a count, and the list's length is used.
_MAX_COUNT = 2 ** 53 - 1
#: The longest string taken from a record that an advisory repeats.
_MAX_TEXT = 1000
#: Shown as ``?``: C0 and C1 controls and DEL; the line and paragraph
#: separators; every bidirectional mark, embedding, override, and isolate
#: (U+061C, U+200E, U+200F, U+202A to U+202E, U+2066 to U+2069); the byte
#: order mark; every surrogate code point (a lone one is no text, and JSON
#: can carry it); and the replacement character U+FFFD, which a reader that
#: cannot hold a lone surrogate puts in its place, so every reader shows
#: the same ``?`` for it.
_UNSAFE = frozenset(
    [*range(0, 32), 127, *range(0x80, 0xA0), 0x061C, 0x2028, 0x2029,
     *range(0x202A, 0x202F), *range(0x2066, 0x206A), 0x200E, 0x200F, 0xFEFF,
     *range(0xD800, 0xE000), 0xFFFD])


def _text(value, limit: int = _MAX_TEXT) -> str | None:
    """A string from a record, safe to print on one line: every character
    of :data:`_UNSAFE` is shown as ``?``, and one longer than ``limit``
    characters is cut there and ends in ``…`` (cut first, so a long one
    costs no more than a short one). None for anything that is not a
    non-empty string."""
    if not isinstance(value, str) or not value:
        return None
    safe = "".join("?" if ord(ch) in _UNSAFE else ch for ch in value[:limit])
    return safe if len(value) <= limit else safe + "…"


def _all_names(value) -> list[str]:
    return [one for one in (_text(item) for item in (
        value if isinstance(value, list) else [])) if one]


def _names(value) -> tuple[list[str], int]:
    """A list of file names from a record: the safe ones (``_text``), at
    most :data:`ADVISORY_LIST_CAP`, and how many there were."""
    found = _all_names(value)
    return found[:ADVISORY_LIST_CAP], len(found)


def _strings(value) -> list[str]:
    return _names(value)[0]


def _count(value, fallback: int) -> int:
    """A count as a record gives it: a JSON number with no fractional part,
    from 0 to :data:`_MAX_COUNT`, and never a boolean (``5`` and ``5.0``
    alike, since a JSON reader need not tell them apart); anything else is
    not a count, and ``fallback`` is."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return fallback
    if isinstance(value, float) and not value.is_integer():
        return fallback
    return int(value) if 0 <= value <= _MAX_COUNT else fallback


def _flag(value) -> bool:
    return value is True


def _time(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) \
        and value == value and abs(value) != float("inf") else None


def _pair(value) -> dict | None:
    """An archive as a note names it: its path and digest, made safe; None
    for anything that is not an object."""
    if not isinstance(value, dict):
        return None
    return {"bundlePath": _text(value.get("bundlePath")),
            "bundleSha256": _text(value.get("bundleSha256"), 128)}


def _named(files: list[str], count: int) -> str:
    shown = [f"'{one}'" for one in files[:_SHOWN_FILES]]
    more = count - len(shown)
    if more > 0:
        shown.append(f"{more} more")
    if len(shown) < 3:
        return " and ".join(shown)
    return ", ".join(shown[:-1]) + f", and {shown[-1]}"


def _archive_words(pair) -> str:
    pair = _pair(pair) or {}
    path, digest = pair.get("bundlePath"), pair.get("bundleSha256")
    name = path.rsplit("/", 1)[-1] if path else ""
    return (name or "an archive") + (f", sha256 {digest[:12]}…" if digest else "")


def _facts(**said) -> dict:
    """The facts of one kind, without the ones the record did not give."""
    return {key: value for key, value in said.items()
            if value is not None and value != [] and value is not False}


def evidence_advisory(record) -> dict | None:
    """What a job's record says about the archive it offers that a
    researcher should know when it is imported, or ``None`` when it says
    nothing. Never a refusal: the import goes ahead, and this is said with
    it and kept with it.

    ``kinds`` lists what the record says, in :data:`EVIDENCE_ADVISORY_KINDS`
    order; ``files`` every file named, sorted, at most
    :data:`ADVISORY_LIST_CAP`, with ``filesCount`` beside it; ``messages``
    one sentence for each kind; and each kind's own facts under its own
    key. Every string is one that is safe to print (``_text``), and every
    list is capped with its true count beside it. A note that is not shaped
    as the engine writes it is read for what it does say, and never raises.
    The app's reader (``EvidenceReadiness.advisory``) reads the same record
    into the same kinds and files, and the shared cases pin both.
    """
    if not isinstance(record, dict) or _evidence_choice(record)[0] is None:
        return None
    said = evidence_readiness(record)
    said = said if isinstance(said, dict) else {}
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    facts: dict = {}
    messages: list[str] = []
    files: set = set()

    discrepancy = said.get("discrepancy")
    if isinstance(discrepancy, dict):
        affected, affected_count = _names(discrepancy.get("affectedFiles"))
        cut = _flag(discrepancy.get("affectedFilesTruncated")) or affected_count > len(affected)
        files.update(_all_names(discrepancy.get("affectedFiles")))
        facts["discrepancy"] = _facts(
            affectedFiles=affected, affectedFilesCount=affected_count,
            affectedFilesTruncated=cut, reason=_text(discrepancy.get("reason")),
            since=_time(discrepancy.get("since")))
        # Which of the two changed is not known (the directory, or the
        # archive at the path), so it is not said.
        messages.append(
            "On the server, the run's directory no longer matches the "
            "archive that was imported"
            + (f": {_named(affected, affected_count)} "
               f"{'differs' if affected_count == 1 else 'differ'}" if affected else "")
            + (" (the list is cut short)" if cut else "")
            + ". The imported copy is the archive the record names as the "
              "run's evidence, and nothing needs doing to use it.")

    departs = said.get("departsFromVerified")
    if isinstance(departs, dict):
        missing, missing_listed = _names(departs.get("missing"))
        changed, changed_listed = _names(departs.get("changed"))
        missing_count = _count(departs.get("missingCount"), missing_listed)
        changed_count = _count(departs.get("changedCount"), changed_listed)
        files.update(_all_names(departs.get("missing")))
        files.update(_all_names(departs.get("changed")))
        facts["departsFromVerified"] = _facts(
            earlier=_pair(departs.get("earlier")), missing=missing,
            changed=changed, missingCount=missing_count,
            changedCount=changed_count,
            truncated=(_flag(departs.get("truncated"))
                       or missing_listed > len(missing)
                       or changed_listed > len(changed)),
            since=_time(departs.get("since")))
        parts = []
        if missing_count and missing:
            parts.append(f"it lacks {_named(missing, missing_count)}")
        if changed_count and changed:
            parts.append(f"it holds {_named(changed, changed_count)} with "
                         "other bytes")
        messages.append(
            "This imported archive differs from an earlier verified archive "
            f"of the same run ({_archive_words(departs.get('earlier'))}): "
            + "; ".join(parts or ["it does not hold all that one held"])
            + f" ({missing_count} missing, {changed_count} changed). It is "
              "the later archive of the run, and the one the record names as "
              "its evidence. If these files were not meant to change, "
              "compare the two archives.")

    accepted = said.get("acceptedAsItStands")
    if isinstance(accepted, dict):
        facts["acceptedAsItStands"] = _facts(
            at=_time(accepted.get("at")), decidedAt=_time(accepted.get("decidedAt")),
            bundlePath=_text(accepted.get("bundlePath")),
            bundleSha256=_text(accepted.get("bundleSha256"), 128))
        messages.append(
            "A person accepted this run as it stands on the server: the "
            "imported archive is the version they accepted, taken on their "
            "word and not held to the evidence verified before it.")

    # The two notes of the run's history each name the archive they are
    # about (``recorded``), and say what happened then, in the past: each
    # stays on the record whatever archive the record names since, so
    # neither says what is at the path now. The engine writes both on one
    # record (an archive taken without comparison, and a later one that
    # held more than ITS list), and each is said of its own archive.
    uncompared = said.get("replacementNotCompared")
    if isinstance(uncompared, dict):
        unusable = _text(uncompared.get("listUnusable"))
        facts["replacementNotCompared"] = _facts(
            recorded=_pair(uncompared.get("recorded")),
            reason=_text(uncompared.get("reason")), listUnusable=unusable,
            since=_time(uncompared.get("since")))
        messages.append(
            "An archive the run's record named "
            f"({_archive_words(uncompared.get('recorded'))}) is no longer on "
            "the server. The archive put at its path in its place was taken "
            "as the run's evidence without being compared with it, because "
            + (f"the record's list of its files could not be used "
               f"({unusable})." if unusable
               else "the record listed no files for it."))

    gained = said.get("gainedSinceRecorded")
    if isinstance(gained, dict):
        names, listed = _names(gained.get("gained"))
        count = _count(gained.get("gainedCount"), listed)
        files.update(_all_names(gained.get("gained")))
        facts["gainedSinceRecorded"] = _facts(
            recorded=_pair(gained.get("recorded")), gained=names,
            gainedCount=count,
            truncated=_flag(gained.get("truncated")) or listed > len(names),
            since=_time(gained.get("since")))
        # Only what is known: the replacement held every listed file as
        # listed, and these besides. Whether the archive the record named
        # held them too (a list can leave a file out) is not known.
        messages.append(
            "An archive the run's record named "
            f"({_archive_words(gained.get('recorded'))}) is no longer on "
            "the server. The archive put at its path in its place held every "
            "file the record listed for it, with the bytes listed"
            + (f", and also {_named(names, count)}, which that list did not "
               "name" if names else ", and files that list did not name")
            + ". Whether the archive the record named held "
            + ("that file" if names and count == 1 else "those files")
            + ", and with which bytes, is not known. It was taken as the "
              "run's evidence.")

    # The archives a record keeps as history, each once by its path and
    # digest as the record spells them, in one pass, and only the first
    # ``ADVISORY_LIST_CAP`` made safe: a list of thousands costs one pass,
    # and its true count is kept.
    seen: set = set()
    raw: list = []
    for place in (result, result.get("runResult"), result.get("result")):
        listed = place.get("unavailableEvidenceBundles") if isinstance(place, dict) else None
        for one in (listed if isinstance(listed, list) else []):
            if not isinstance(one, dict):
                continue
            path, digest = one.get("bundlePath"), one.get("bundleSha256")
            if not isinstance(path, str) or not path:
                continue
            key = (path, digest if isinstance(digest, str) else None)
            if key in seen:
                continue
            seen.add(key)
            raw.append((key, one))
    if raw:
        gone = [_facts(**_pair(one), since=_time(one.get("since")),
                       why=_text(one.get("why")))
                for _key, one in raw[:ADVISORY_LIST_CAP]]
        facts["unavailableEvidenceBundles"] = gone
        facts["unavailableEvidenceBundlesCount"] = len(raw)
        # An archive a note already names is said by that note.
        said_already = set()
        for kind in ("replacementNotCompared", "gainedSinceRecorded"):
            note = said.get(kind)
            recorded = note.get("recorded") if isinstance(note, dict) else None
            if isinstance(recorded, dict) and isinstance(recorded.get("bundlePath"), str):
                digest = recorded.get("bundleSha256")
                said_already.add((recorded["bundlePath"],
                                  digest if isinstance(digest, str) else None))
        others = [one for key, one in raw if key not in said_already]
        if others:
            shown = "; ".join(_archive_words(one) for one in others[:_SHOWN_FILES])
            if len(others) > _SHOWN_FILES:
                shown += f"; and {len(others) - _SHOWN_FILES} more"
            messages.append(
                ("An archive" if len(others) == 1 else f"{len(others)} archives")
                + " the run's record named before "
                + ("is" if len(others) == 1 else "are")
                + f" no longer on the server ({shown}); the record keeps "
                + ("it" if len(others) == 1 else "them")
                + " as history, and the imported archive is the one the "
                  "record names now.")
    if not facts:
        return None
    named = sorted(files)
    return {"kinds": [kind for kind in EVIDENCE_ADVISORY_KINDS if kind in facts],
            "files": named[:ADVISORY_LIST_CAP], "filesCount": len(named),
            "messages": messages, **facts}


def evidence_conflict(record) -> dict | None:
    """``{"bundlePath", "bundleSha256": [digest, digest, …]}`` for a record
    that names one archive path under more than one digest with nothing to
    say which bytes are the run's evidence; ``None`` for every other record.
    Such a record offers no archive (:meth:`RunnerClient.evidence_reference`
    answers ``None`` for it), and this is why."""
    return _evidence_choice(record)[1]


# --- errors ---------------------------------------------------------------
#
# Three kinds, because they answer to three different envelope states and a
# caller repairs them differently. All carry a `repair_action`: this client's
# whole refusal contract is that a decline names its own fix.


class RunnerError(Exception):
    """Base: anything this adapter refuses or fails at.

    Carries the four fields ``client_cli._envelope_for_exception`` needs to
    build a document without re-deriving them from the message text.
    """

    #: Envelope state (``cli_envelope.STATE_EXIT_CODES``).
    state = "failed"
    #: Envelope ``error.code``.
    code = "runnerFailed"

    def __init__(self, reason: str, *, repair_action: str,
                 code: str | None = None, state: str | None = None,
                 detail: dict | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.repair_action = repair_action
        if code is not None:
            self.code = code
        if state is not None:
            self.state = state
        #: Structured extras worth putting in the envelope's ``result`` — the
        #: two digests of a mismatch, the status of an HTTP error. Never a
        #: credential.
        self.detail = dict(detail or {})


class RunnerRefusal(RunnerError):
    """An INTEGRITY check declined: a digest that did not match, a body over
    the cap, a destination that already exists.

    Nothing broke — the instrument worked. 65, like every other refusal on
    this surface.
    """

    state = "refused"
    code = "runnerRefused"


def require_reread_support(capabilities, where: str) -> None:
    """Refuse a choice re-read BEFORE anything is sent when the runner's
    capability snapshot does not list it: an older engine would ignore the
    request and analyze the stored choices."""
    from ..experiment import choice_reread
    if not choice_reread.remote_supports(capabilities):
        raise RunnerRefusal(
            choice_reread.remote_unsupported_reason(where),
            code=choice_reread.UNSUPPORTED_CODE,
            repair_action=choice_reread.remote_repair())


def require_declared_seed_policy(staged, verb, capabilities, where: str,
                                 workspace_root) -> None:
    """Refuse BEFORE submitting a staged bundle whose study an engine without
    the declared seed policy would seed with the fixed list (issue #3).

    The staged bundle names its study and that study's content hash; the
    study is read from the local workspace only when both match, because a
    bundle this client did not build says nothing a local manifest can vouch
    for. Swift twin: ``ClusterClient.requireDeclaredSeedPolicy``."""
    from ..experiment import sampling
    from ..experiment.manifest import Manifest
    name = staged.get("experiment") if isinstance(staged, dict) else None
    if not workspace_root or not isinstance(name, str) or not name:
        return
    try:
        manifest = Manifest.load(name, workspace_root)
    except (OSError, ValueError, KeyError, TypeError):
        return
    if (manifest.content_hash() != staged.get("experimentContentHash")
            or not sampling.submission_needs_declared_seed_policy(manifest, verb)
            or sampling.remote_honors_declared_seed_policy(capabilities)):
        return
    raise RunnerRefusal(
        sampling.outdated_engine_reason(where),
        code=sampling.SEED_POLICY_UNSUPPORTED_CODE,
        repair_action=sampling.outdated_engine_repair())


def require_greedy_seed_list(staged, verb, workspace_root) -> None:
    """Refuse BEFORE submitting a staged bundle whose study runs at
    temperature 0 with several seeds (public issue #9): every seed gives the
    same response, so the run is refused, and an engine from before the rule
    would refuse it only after the queue wait and the model load. Asked of
    every engine, whatever its capabilities. Same evidence rule as
    :func:`require_declared_seed_policy`. Swift twin:
    ``ClusterClient.requireGreedySeedList``."""
    from ..experiment import lifecycle_gates, sampling
    from ..experiment.manifest import Manifest
    name = staged.get("experiment") if isinstance(staged, dict) else None
    if not workspace_root or not isinstance(name, str) or not name:
        return
    try:
        manifest = Manifest.load(name, workspace_root)
    except (OSError, ValueError, KeyError, TypeError):
        return
    if manifest.content_hash() != staged.get("experimentContentHash"):
        return
    problem = sampling.submission_greedy_seed_list_problem(manifest, verb)
    if problem is not None:
        raise RunnerRefusal(
            problem, code=lifecycle_gates.STUDY_DECLARATION,
            repair_action=sampling.greedy_seed_list_repair(
                name, frozen=manifest.status != "draft"))
    # The agent-arm rules (FR6-B round 2) ride the same evidence rule, and
    # so does a condition's steering slot outside its vector. Swift twin:
    # InstrumentationSupport.requireGreedySeedList.
    if sampling.submission_runs_the_study(manifest, verb):
        from ..experiment import study_admission
        arm_refusal = (study_admission.agent_arm_refusal(manifest, workspace_root)
                       or study_admission.slot_layer_refusal(manifest, workspace_root))
        if arm_refusal is not None:
            raise RunnerRefusal(str(arm_refusal), code=lifecycle_gates.STUDY_DECLARATION,
                                repair_action=arm_refusal.repair_action)


def require_greedy_rules(staged, verb, capabilities, where: str,
                         workspace_root) -> None:
    """Refuse BEFORE submitting a staged bundle whose study runs at
    temperature 0 with several seeds or samples per item, to an engine that
    does not advertise ``remoteStudy.greedyRulesSampledTextOnly``: it would
    refuse the study after the queue wait and the model load, as issue #9
    describes. Same evidence rule as :func:`require_declared_seed_policy`.
    Swift twin: ``ClusterClient.requireGreedyRulesEngine``."""
    from ..experiment import sampling
    from ..experiment.manifest import Manifest
    name = staged.get("experiment") if isinstance(staged, dict) else None
    if not workspace_root or not isinstance(name, str) or not name:
        return
    try:
        manifest = Manifest.load(name, workspace_root)
    except (OSError, ValueError, KeyError, TypeError):
        return
    if (manifest.content_hash() != staged.get("experimentContentHash")
            or not sampling.submission_needs_greedy_rules(manifest, verb)
            or sampling.remote_has_greedy_rules(capabilities)):
        return
    # Worded by the study (round 4): the old-engine sentence for a
    # readout-only study, the rule's own for one every engine refuses.
    code, reason, repair = sampling.greedy_rules_submission_refusal(
        manifest, where)
    raise RunnerRefusal(reason, code=code, repair_action=repair)


def require_prompt_reading(staged, verb, capabilities, where: str,
                           workspace_root) -> None:
    """Refuse BEFORE submitting a staged bundle whose study declares a
    promptReading to an engine that does not advertise
    ``remoteStudy.promptReading`` (issue #6): it would ignore the
    declaration and read the prompts its own way.

    Same evidence rule as :func:`require_declared_seed_policy`: the study is
    read from the local workspace only when the bundle's name and content
    hash match it. Swift twin: ``ClusterClient.requirePromptReading``."""
    from ..experiment import prompt_reading
    from ..experiment.manifest import Manifest
    name = staged.get("experiment") if isinstance(staged, dict) else None
    if not workspace_root or not isinstance(name, str) or not name:
        return
    try:
        manifest = Manifest.load(name, workspace_root)
    except (OSError, ValueError, KeyError, TypeError):
        return
    if (manifest.content_hash() != staged.get("experimentContentHash")
            or not prompt_reading.submission_needs_capability(manifest, verb)
            or prompt_reading.remote_honors(capabilities)):
        return
    raise RunnerRefusal(
        prompt_reading.outdated_engine_reason(where),
        code=prompt_reading.UNSUPPORTED_CODE,
        repair_action=prompt_reading.outdated_engine_repair())


def confirm_reread(submission, where: str) -> None:
    """Refuse AFTER a submission whose rendered command does not carry the
    re-read: that job analyzes the stored choices, and must not be reported
    as an analysis with re-read choices."""
    from ..experiment import choice_reread
    command = submission.get("command") if isinstance(submission, dict) else None
    if not (isinstance(command, list) and choice_reread.COMMAND_FLAG in command):
        job_id = submission.get("jobId") if isinstance(submission, dict) else None
        raise RunnerRefusal(
            choice_reread.remote_not_confirmed_reason(where, job_id),
            code=choice_reread.NOT_CONFIRMED_CODE,
            repair_action=choice_reread.remote_repair(),
            detail={"jobId": job_id})


def _digest_pin(value, *, what: str, detail: dict | None = None) -> str:
    """Normalize an EXPLICIT digest pin, or refuse it as malformed.

    ``(expected or "").strip().lower()`` followed by ``if expected:`` — the
    old shape of the submit pre-check — turned an explicit EMPTY pin into "no
    pin" and silently skipped the one integrity check that call has, and let
    ``"abc"`` reach the comparison as though it were a digest (external
    review, 2026-09-05). A pin that was GIVEN is either a well-formed digest
    or a typed refusal; whether an ABSENT pin is acceptable is the caller's
    decision, made before this helper is reached.
    """
    text = str(value).strip().lower() if value is not None else ""
    if not _SHA256_HEX.fullmatch(text):
        raise RunnerRefusal(
            f"{what} is not a SHA-256 digest (64 hex characters): "
            f"{value!r} — nothing was done with it",
            code="malformedDigestPin",
            repair_action=(
                "pass the digest exactly as `steerlab runner upload` (or the "
                "job record's evidenceBundle.bundleSha256) printed it. A pin "
                "this client cannot check is refused, never ignored."),
            detail={"pin": value, **(detail or {})})
    return text


class RunnerHTTPError(RunnerError):
    """The runner answered, and its answer was not a success.

    The status is the useful part and the ``detail`` body is the runner's own
    sentence; both travel. The state is chosen from the status because 401 and
    500 are not the same kind of problem: one is a token the caller can fix,
    the other is a runner that broke.
    """

    def __init__(self, status: int, detail: str, *, url: str,
                 repair_action: str, code: str, state: str) -> None:
        super().__init__(
            f"runner answered {status}: {detail}" if detail
            else f"runner answered {status}",
            repair_action=repair_action, code=code, state=state,
            detail={"status": status, "url": url, "runnerDetail": detail})
        self.status = status


def engine_refusal_fallback_reason(status: int) -> str:
    """What a coded refusal on a science route says when the engine gave a
    code and no sentence. Swift twin: ``ClusterClient.EngineRefusal.fallbackReason``."""
    return f"The engine refused this request ({status}) without saying why."


class RunnerUnreachable(RunnerError):
    """The request never got an answer — connect refused, DNS, TLS, timeout.

    Always a FAILURE, never a refusal: nothing declined anything, the client
    simply could not talk to the runner.
    """

    state = "failed"
    code = "runnerUnreachable"
    #: Whether the request may have reached the runner before the answer was
    #: lost (False: the connection was never made, so nothing was sent).
    request_sent = True


class SubmitOutcomeUnknown(RunnerUnreachable):
    """The submit request was sent and never answered (public issue #11),
    or was answered as a success that names no job (``detail`` then carries
    ``answeredWithoutJob``; :func:`job_named`).

    Not a failure: the runner may still be preparing the job, and on a
    cluster it usually is. ``pending`` (exit 12): work may be in flight, and
    the repair is to look. On a runner that advertises
    ``cluster.submissionKey`` (``repeatIsSafe`` in ``detail``), the same
    command with the same flags, from this client, is answered with the job
    the first request created; a command with any flag changed is a new
    submission."""

    state = "pending"
    code = "submitOutcomeUnknown"


#: Why a submission that WAS answered has an unknown outcome all the same.
NO_JOB_NAMED = "the runner's answer names no job"


def job_named(submission) -> str | None:
    """The job a submission's answer names: a non-empty string, or None.

    A success with no id, an empty or blank one, a null, or a number names
    no job. An id is a string everywhere it is used afterwards (a path, a
    printed command, a record), and a success that cannot say which job it
    created has not said that it created none (external review 2026-12-18,
    C5)."""
    job_id = submission.get("jobId") if isinstance(submission, dict) else None
    # An id is the runner's to give, odd ones included: what this client
    # prints of it is quoted as one shell word. Only "no id at all" is none.
    return job_id if isinstance(job_id, str) and job_id.strip() else None


class ResumeOutcomeUnknown(RunnerUnreachable):
    """A resume request (``POST /api/jobs/{id}/resubmit``) that was sent and
    never answered (review round 4). The runner may have resumed the job, so
    it is ``pending`` (exit 12), and the repair is to check the job's status
    before resuming again."""

    state = "pending"
    code = "resumeOutcomeUnknown"


def bundle_content_digest(metadata: dict | None) -> str | None:
    """What a run bundle CONTAINS, as one digest: its study's name and
    content hash, and every packaged file's path and SHA-256, in path order
    (the ``entries`` of ``steerlab-bundle.json``). Never its packaging time
    (``createdAt``), its path, or the archive's own digest, which every
    repackaging of an unchanged study changes. None when the metadata lists
    no files (a bundle from before ``entries``)."""
    entries = (metadata or {}).get("entries")
    if not isinstance(entries, list) or not entries:
        return None
    rows = sorted(({"path": str(entry.get("path")),
                    "sha256": str(entry.get("sha256"))}
                   for entry in entries if isinstance(entry, dict)),
                  key=lambda row: row["path"])
    document = {"entries": rows,
                "experiment": str(metadata.get("experiment") or ""),
                "experimentContentHash": str(
                    metadata.get("experimentContentHash") or "")}
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def submission_key(body: dict, bundle: dict | str | None) -> str:
    """The submission key for one ``submit-bundle`` request (issue #11).

    The SHA-256 of the request body itself, as canonical JSON, with the
    staged path replaced by what the bundle contains
    (:func:`bundle_content_digest` of the runner's inspection, ``bundle``):
    the same command with the same flags, for the same study, carries the
    same key however often it is repackaged and uploaded, and any change to
    what is submitted — the verb, the executor, the parts, the target root,
    the dtype or device, evidence, a source run, a dry run — changes it.
    ``bundle`` may also be a digest string (the archive's, for a bundle that
    lists no files)."""
    if isinstance(bundle, dict):
        identity = (bundle_content_digest(bundle)
                    or bundle.get("bundleSha256") or body.get("bundlePath"))
    else:
        identity = bundle or body.get("bundlePath")
    document = {k: v for k, v in body.items()
                if k not in ("bundlePath", "submissionKey")}
    document["bundleContent"] = identity
    document["submissionKeyVersion"] = SUBMISSION_KEY_VERSION
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def walltime_notice(submission: dict | None) -> str | None:
    """The walltime check's plain-language advice (issue #11): that the job
    is estimated to need longer than the requested walltime, with the
    walltime to ask for (``walltimeAdvice``), and that the history it priced
    from came from items of a very different length, or does not say how
    long its items were (``promptLengthNotice``). Both, when both are said.
    None when the check says neither, or the runner is older."""
    preflight = (submission or {}).get("preflight")
    checks = preflight.get("checks") if isinstance(preflight, dict) else None
    for check in checks or []:
        if isinstance(check, dict) and check.get("id") == "walltime":
            data = check.get("data")
            data = data if isinstance(data, dict) else {}
            said = [text for text in (data.get("walltimeAdvice"),
                                      data.get("promptLengthNotice"))
                    if isinstance(text, str) and text]
            return " ".join(said) or None
    return None


#: What a proxy in front of a runner answers when IT stops waiting: the
#: runner behind it may still be working on the request.
GATEWAY_STATUSES = (502, 504)


def submits_once(capabilities: dict | None) -> bool:
    """Whether a runner answers a repeated submission with the job it already
    made (``cluster.submissionKey``)."""
    cluster = (capabilities or {}).get("cluster")
    return isinstance(cluster, dict) and cluster.get("submissionKey") is True


# --- the address ----------------------------------------------------------


#: The envelope code every URL refusal carries. Its own code, not the generic
#: ``runnerRefused``: the repair is "fix the locator you typed", which is
#: nothing like "the runner declined your request".
URL_REFUSED_CODE = "runnerURLRefused"


def _redacted(parts) -> str:
    """A locator safe to print: same shape, with any userinfo replaced.

    A refusal that echoed the URL back verbatim would put the very credential
    it is refusing into the envelope, the log line, and the shell history —
    which is precisely the leak the refusal exists to prevent.
    """
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    if parts.username or parts.password:
        host = f"<credentials redacted>@{host}"
    return urlunsplit((parts.scheme.lower(), host, parts.path, "", ""))


def normalize_base_url(raw: str) -> str:
    """The ONE spelling of a runner's address, or a typed refusal.

    Every surface downstream — the ``runner`` key of every envelope, the
    ``remote-execution.json`` provenance record, every error sentence, the
    ``repr`` of the client — reproduces whatever string arrived here. Until
    this function existed the constructor accepted any non-empty text, so
    ``https://user:hunter2@runner.example.edu/`` flowed straight into a
    provenance document that is deliberately written once, kept forever, and
    read by anyone who reads the run (external review, 2026-08-24).

    So the boundary NORMALIZES, and refuses what it cannot normalize safely:

    - the scheme must be ``http`` or ``https`` — this adapter speaks HTTP, and
      a ``file:``/``ssh:``/typo locator that reached httpx would fail somewhere
      much less legible;
    - **userinfo is refused**, not stripped. Silently dropping a password
      would send an unauthenticated request that fails in a way nobody can
      trace back to the credential they thought they were using; this surface
      carries its credential in one place, an ``Authorization`` header built
      from ``--token-file`` or ``$STEERLAB_RUNNER_TOKEN``;
    - a **query string** and a **fragment** are refused: a base URL is an
      origin plus an optional proxy prefix, both of these are silently lost
      the moment a path is appended to it, and a caller who put a token in one
      would never learn it was ignored.

    Every refusal here names the CATEGORY and never the value (third-round
    review, 2026-08-24). Echoing the rejected component back is the same leak
    the userinfo rule exists to prevent: ``?token=…`` and ``#token=…`` are
    exactly where a caller puts a secret by mistake, so a message reading "the
    URL carries a query string (``token=hunter2``)" would print the credential
    into the envelope, the log line and the shell history — while warning about
    it. The repair sentences carry the whole explanation instead.

    Returns the canonical form: lowercased scheme and host, port preserved,
    path preserved (a runner behind a proxy prefix is a real deployment) with
    any trailing slash removed.
    """
    text = (raw or "").strip()
    if not text:
        raise RunnerRefusal(
            "no runner URL was supplied", code=URL_REFUSED_CODE,
            repair_action=(
                "--runner http://127.0.0.1:8080  (the port every `serve` "
                "surface defaults to)"))
    # The parse, and the PORT, before anything else reads either. `urlsplit`
    # itself raises on a malformed authority (an unclosed IPv6 bracket), and
    # `parts.port` raises only when the attribute is READ — non-numeric
    # ("http://host:notaport") or out of range ("http://host:99999"). Every
    # branch below reads it, `_redacted` included, so an uncaught ValueError
    # used to escape this boundary as a generic malformed-invocation 64 with
    # the raw locator in its traceback (third-round review, 2026-08-24). It is
    # a typed refusal like every other thing wrong with a locator — and it
    # names the CATEGORY only: a mistyped authority is precisely where a
    # credential ends up.
    try:
        parts = urlsplit(text)
        parts.port                     # noqa: B018 — reading it IS the check
    except ValueError:
        raise RunnerRefusal(
            "the runner URL's port is not a number in 1–65535",
            code=URL_REFUSED_CODE,
            repair_action=(
                "write the authority out as scheme://host:port — e.g. "
                "--runner http://127.0.0.1:8080. Nothing of what you typed is "
                "echoed here, deliberately: a malformed authority is where a "
                "mistyped credential lands, and this refusal is recorded.")
        ) from None
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise RunnerRefusal(
            f"a runner URL must be http:// or https:// — "
            f"{_redacted(parts)!r} is not",
            code=URL_REFUSED_CODE,
            repair_action=(
                "write the scheme out: --runner http://127.0.0.1:8080, or "
                "--runner https://runner.example.edu:8443. A bare host is "
                "ambiguous and this client will not guess TLS on or off."))
    if parts.username or parts.password:
        raise RunnerRefusal(
            f"the runner URL carries credentials in its userinfo "
            f"({_redacted(parts)}) — this client will not accept a secret in "
            "a locator it records and prints",
            code=URL_REFUSED_CODE,
            repair_action=(
                "drop the user:password@ prefix and present the bearer token "
                "the way this surface carries one: $STEERLAB_RUNNER_TOKEN, or "
                "--token-file <path>. A URL is written into the run's "
                "remote-execution.json provenance record and into every "
                "envelope and diagnostic; a header is not."))
    if not parts.hostname:
        raise RunnerRefusal(
            f"the runner URL names no host: {_redacted(parts)!r}",
            code=URL_REFUSED_CODE,
            repair_action=(
                "--runner http://127.0.0.1:8080 — scheme, host, and port"))
    # The CATEGORY, never the value: `?token=…` is the commonest thing to find
    # here, and a refusal that quoted it would put the secret in the envelope.
    if parts.query:
        raise RunnerRefusal(
            "the runner URL carries a query string — a base URL is an origin "
            "plus an optional proxy prefix, and a query on it is silently "
            "lost the moment a route path is appended",
            code=URL_REFUSED_CODE,
            repair_action=(
                "pass only scheme://host[:port][/prefix]. If that query was "
                "meant as authentication, it is a token, and tokens travel in "
                "the Authorization header this client builds from "
                "--token-file / $STEERLAB_RUNNER_TOKEN. The query itself is "
                "not repeated back here — if it held a secret, treat it as "
                "having been typed into a shell history and rotate it."))
    if parts.fragment:
        raise RunnerRefusal(
            "the runner URL carries a fragment — a fragment never reaches a "
            "server at all",
            code=URL_REFUSED_CODE,
            repair_action=(
                "pass only scheme://host[:port][/prefix]. The fragment is not "
                "repeated back here, for the same reason userinfo is not."))
    host = parts.hostname
    if ":" in host:                    # an IPv6 literal, unbracketed by parse
        host = f"[{host}]"
    if parts.port:
        host = f"{host}:{parts.port}"
    path = parts.path.rstrip("/")
    return urlunsplit((scheme, host, path, "", ""))


# --- the adapter ----------------------------------------------------------


class RunnerClient:
    """One runner, addressed over HTTP.

    Every input is EXPLICIT — there is no ambient configuration, no env-var
    fallback and no config file inside this class. The client CLI resolves the
    token (from ``$STEERLAB_RUNNER_TOKEN`` or ``--token-file``) and hands it
    in; a library caller passes whatever it has. A class that read the
    environment itself would make "which credential did this use?" unanswerable
    from the call site, which is the wrong property for the object that carries
    a bearer token.

    :param base_url: e.g. ``https://runner.example.edu:8080``. NORMALIZED by
        :func:`normalize_base_url` — a trailing slash is tolerated, a path
        component is preserved (a runner behind a proxy prefix is a real
        deployment), and userinfo, a query string or a fragment is a typed
        refusal rather than something this object would go on to print.
    :param token: the bearer token, or ``None`` for an unauthenticated runner
        (a loopback dev process). Never logged, never echoed, never in a URL.
    :param timeout: seconds, applied to connect/read/write alike. Set on the
        ``httpx.Client`` this adapter builds, NOT passed per request: an
        injected client carries its own budget, and re-stating one per call
        would silently override it (``TestClient`` warns about exactly that).
    :param verify: TLS verification policy, passed to httpx: ``True`` (the
        default — verify against the system trust store), a path to a CA
        bundle, or an ``ssl.SSLContext``. ``False`` disables verification and
        is deliberately NOT reachable from the CLI: turning off certificate
        checking should take more than one word.
    :param http_client: an existing ``httpx.Client`` to use instead of building
        one. This is the test seam — ``TestClient`` is an ``httpx.Client``, so
        the adapter runs unchanged against the in-process ASGI app. When
        supplied, the adapter does NOT own it and will not close it.
    :param max_download_bytes: the download cap (see
        :data:`DEFAULT_MAX_DOWNLOAD_BYTES`).
    """

    def __init__(self, *, base_url: str, token: str | None = None,
                 timeout: float | None = None,
                 verify=True, http_client=None,
                 max_download_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES) -> None:
        # NORMALIZED at the boundary, never merely accepted: `self.base_url`
        # is what every envelope, provenance record and error sentence
        # downstream reproduces, so this is the one place that can guarantee
        # none of them ever carries a credential (:func:`normalize_base_url`).
        self.base_url = normalize_base_url(base_url)
        self.timeout = DEFAULT_TIMEOUT if timeout is None else float(timeout)
        self._diagnostic_timeout = 3600.0 if timeout is None else self.timeout
        self._submit_timeout = (SUBMIT_TIMEOUT if timeout is None
                                else self.timeout)
        self.verify = verify
        self.max_download_bytes = int(max_download_bytes)
        # Single underscore, and never rendered: see `__repr__` and `scrub`.
        self._token = (token or "").strip() or None
        self._owns_client = http_client is None
        if http_client is None:
            import httpx           # lazy: the light-import contract, §7/§8.6
            http_client = httpx.Client(timeout=self.timeout, verify=verify,
                                       follow_redirects=False)
        self._client = http_client

    # -- identity of the object itself -------------------------------------

    @property
    def has_token(self) -> bool:
        """Whether a token was supplied. A PRESENCE boolean is the only thing
        about the credential that may appear in a document — the envelope
        secret rule."""
        return self._token is not None

    def __repr__(self) -> str:
        # A `repr` that printed the token would put it in every traceback frame
        # and every debugger transcript. This one says the same useful thing.
        return (f"{type(self).__name__}(base_url={self.base_url!r}, "
                f"token={'<present>' if self.has_token else '<absent>'})")

    def scrub(self, text: str) -> str:
        """``text`` with the token replaced, if it somehow appears.

        Belt and braces: nothing in this module puts the token into a message,
        and httpx does not put headers into its exception strings. But the one
        failure mode a secret rule cannot tolerate is the one nobody predicted,
        and the cost of running every raised sentence through here is a string
        scan.
        """
        if self._token and self._token in text:
            return text.replace(self._token, "<token redacted>")
        return text

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "RunnerClient":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False

    # -- the wire ----------------------------------------------------------

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _headers(self, extra: dict | None = None) -> dict:
        headers = dict(extra or {})
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _detail_of(self, response) -> str:
        """The runner's own sentence for a failed request.

        FastAPI puts it in ``{"detail": …}``; ``detail`` is sometimes a dict
        (the preflight rejection carries ``{"message", "preflight"}``). Both
        are rendered, and a non-JSON body falls back to the text, capped —
        an HTML error page from a misconfigured proxy must not become the
        whole envelope.

        ``read()`` first: on a STREAMING response (the download, the log
        follow) the body has not been consumed yet, and ``.json()`` would
        raise ``ResponseNotRead`` — which would replace the runner's actual
        sentence with an httpx implementation detail on exactly the paths
        where the sentence matters most.
        """
        try:
            response.read()
        except Exception:      # noqa: BLE001 - a body we cannot read is a
            pass               # body we report as empty, never a new error.
        try:
            body = response.json()
        except (ValueError, json.JSONDecodeError):
            return self.scrub((response.text or "").strip()[:500])
        if isinstance(body, dict) and "detail" in body:
            detail = body["detail"]
            if isinstance(detail, str):
                return self.scrub(detail.strip()[:1000])
            if isinstance(detail, dict) and isinstance(detail.get("message"),
                                                       str):
                return self.scrub(detail["message"].strip()[:1000])
            return self.scrub(json.dumps(detail, sort_keys=True)[:1000])
        return self.scrub(json.dumps(body, sort_keys=True)[:500]
                          if body is not None else "")

    def _repair_of(self, response) -> str | None:
        """The runner's own repair for a refusal, when it sends one: a
        ``repairAction`` beside ``detail``, or inside a structured
        ``detail`` (review round 9). None otherwise, and for any body this
        cannot read."""
        try:
            body = response.json()
        except Exception:      # noqa: BLE001 - no repair is not an error
            return None
        if not isinstance(body, dict):
            return None
        detail = body.get("detail")
        for holder in (body, detail if isinstance(detail, dict) else {}):
            repair = holder.get("repairAction")
            if isinstance(repair, str) and repair.strip():
                return self.scrub(repair.strip()[:1000])
        return None

    def _raise_for_status(self, response, *, url: str) -> None:
        if response.status_code < 400:
            return
        status = response.status_code
        detail = self._detail_of(response)
        # Only a 401 is about the token: it is the one status the engine
        # answers a missing or wrong bearer token with. A 403 is what
        # answered declining for another reason (a role this runner does not
        # serve, a peer that is not on its machine, a cross-origin request,
        # a gateway in front of it), so it is a refusal, below, with the
        # sentence it came with, and no talk of a token.
        if status == 401:
            raise RunnerHTTPError(
                status, detail, url=url, code="runnerUnauthorized",
                state="blocked",
                repair_action=(
                    "this runner requires a bearer token this client did not "
                    "present (or presented a stale one). Put the token in "
                    "$STEERLAB_RUNNER_TOKEN, or pass --token-file <path> — "
                    "never on the command line, where argv is readable by "
                    "every process on the machine. The runner writes its "
                    "token to STEERLAB_AUTH_TOKEN_FILE (default "
                    "~/.steerlab-token) on the SERVER; copy it over a channel "
                    "that is not this one."))
        if status == 404:
            raise RunnerHTTPError(
                status, detail, url=url, code="notFound", state="notFound",
                repair_action=(
                    "the runner has no such job or path — `steerlab runner "
                    "jobs --runner <url>` lists what it does have. A job id "
                    "from a runner that has since restarted with a different "
                    "STEERLAB_JOBS_DB is gone, not hidden."))
        if status == 413:
            # For a bundle upload only, the lens advice: a request that
            # carries a lens is the usual bundle over the cap (public issue
            # #13). The same sentence on the Mac (`LensLibrary.oversizeAdvice`).
            advice = ""
            if urlsplit(url).path.endswith(BUNDLE_UPLOAD_PATH):
                from .lens_transfer import OVERSIZE_LENS_ADVICE
                advice = OVERSIZE_LENS_ADVICE + " "
            raise RunnerHTTPError(
                status, detail, url=url, code="runnerRefused", state="refused",
                repair_action=(
                    "the runner refused the body as oversize — raise its "
                    "STEERLAB_MAX_UPLOAD_BYTES, or package a smaller bundle. "
                    + advice + "Nothing was staged."))
        if status == 503:
            raise RunnerHTTPError(
                status, detail, url=url, code="runnerUnavailable",
                state="degraded",
                repair_action=(
                    "the runner is up but declined to serve this route — the "
                    "usual cause is token mode with no STEERLAB_AUTH_TOKEN "
                    "configured on the SERVER. Nothing the client can send "
                    "fixes it; the runner needs its token."))
        if status < 500:
            raise RunnerHTTPError(
                status, detail, url=url, code="runnerRefused", state="refused",
                repair_action=self._repair_of(response) or (
                    "the runner declined this request — read its reason "
                    "above; it is the engine's own sentence, not this "
                    "client's paraphrase of one."))
        raise RunnerHTTPError(
            status, detail, url=url, code="runnerFailed", state="failed",
            repair_action=(
                "the runner failed internally — its own logs hold the "
                "traceback; nothing was necessarily left undone, so check "
                "`steerlab runner jobs` before resubmitting anything."))

    def _refusal_of(self, response) -> tuple:
        """``(code, sentence, repair)`` from an engine's refusal body, each
        None when the body gives none: FastAPI's ``{"detail": …}``, where the
        detail is a sentence or an object with a ``code``, a ``message`` (or
        ``reason``), and a ``repairAction``; a repair may also sit beside the
        detail. A body that is not a JSON object (a proxy's page) is its own
        sentence. No more than ``REFUSAL_TEXT_LIMIT`` characters of any of
        them are kept. Swift twin: ``ClusterClient.refusalDetail``."""
        from .lens_transfer import REFUSAL_TEXT_LIMIT

        def text(value):
            if not isinstance(value, str) or not value.strip():
                return None
            return self.scrub(value.strip()[:REFUSAL_TEXT_LIMIT])
        try:
            response.read()
            body = response.json()
        except Exception:      # noqa: BLE001 - an unreadable body is no body
            return None, text(getattr(response, "text", "")), None
        if not isinstance(body, dict):
            return None, text(response.text), None
        detail, outer = body.get("detail"), text(body.get("repairAction"))
        if isinstance(detail, dict):
            return (text(detail.get("code")), text(detail.get("message")) or text(detail.get("reason")),
                    text(detail.get("repairAction")) or outer)
        return None, text(detail), outer

    @staticmethod
    def _refusal_operation(response):
        """The ``operation`` a refusal's structured ``detail`` names, if any.
        Swift twin: ``ClusterClient.refusalOperation``."""
        if not 400 <= response.status_code < 500:
            return None
        try:
            response.read()
            detail = response.json().get("detail")
        except Exception:      # noqa: BLE001 - an unreadable body names none
            return None
        return detail.get("operation") if isinstance(detail, dict) else None

    def _raise_for_lens_library(self, response, *, url: str) -> None:
        """Status handling for the lens-library routes alone. A refusal there
        is reported as the engine gave it: its code, its sentence, and its
        repair, as the Mac reports it (``ClusterClient.lensLibraryRefusal``).
        That is every 4xx but 401. A 403 is a refusal like the rest, with a
        ``code`` (the engine's own "HTTP transfer is not permitted" names
        one) or without. Only a 401 is about the token. What the engine
        leaves out is filled with one sentence and one repair, the same on
        both clients. Everything else is this adapter's usual handling."""
        status = response.status_code
        if status < 400:
            return
        if status == 401 or status >= 500:
            self._raise_for_status(response, url=url)
        code, sentence, repair = self._refusal_of(response)
        from . import lens_transfer
        raise RunnerRefusal(
            sentence or lens_transfer.refusal_fallback_reason(status),
            code=code or lens_transfer.REFUSAL_FALLBACK_CODE,
            repair_action=repair or lens_transfer.REFUSAL_FALLBACK_REPAIR,
            detail={"status": status, "url": url})

    def _raise_for_science(self, response, *, url: str) -> None:
        """Status handling for the engine's science routes (``/api/science/…``:
        the stage, plan, and submit calls, the diagnostic transport calls,
        and a catalogued action that one of those routes owns).

        A refusal there that names a ``code`` is the engine's own typed
        refusal, and it is reported as the engine gave it: ``refused`` (65),
        with the engine's code as the envelope's ``error.code``, the engine's
        sentence (its ``message``, else its ``reason``), and the engine's
        repair. That is every 4xx but 401 whose ``detail`` is an object with
        a ``code`` in text. These routes write ``{"code", "reason",
        "repairAction"}`` with no ``message``, which this adapter's general
        handling would quote whole, as JSON text, inside a ``runnerRefused``
        reason. What the engine leaves out is filled with one sentence and
        one repair, the same on both clients. ``result.status`` and
        ``result.url`` say which answer of which engine it was; there is no
        ``result.runnerDetail``, because the detail is now the error itself.

        The engine's code is the envelope's code, as on a lens-library route
        (``_raise_for_lens_library``). A coded 403 is among these (the role
        gate's ``workbench_required``, say): it is the engine declining. A
        403 that names no code is a refusal as well (``runnerRefused``), and
        not a token problem, which only a 401 is. Swift twin:
        ``ClusterClient.relayingEngineRefusal``.

        Every other answer is this adapter's usual handling, unchanged: a
        refusal that names no code, a 401, and a failure (5xx) whatever its
        body says."""
        status = response.status_code
        if 400 <= status < 500 and status != 401:
            code, sentence, repair = self._refusal_of(response)
            if code:
                from . import lens_transfer
                raise RunnerRefusal(
                    sentence or engine_refusal_fallback_reason(status), code=code,
                    repair_action=repair or lens_transfer.REFUSAL_FALLBACK_REPAIR,
                    detail={"status": status, "url": url})
        self._raise_for_status(response, url=url)

    def _lens_library(self, method: str, path: str, *, whole_file: bool = False, **kwargs) -> dict:
        """One lens-library call. ``whole_file`` marks the calls that make the
        engine hash a whole file before it answers (a part, the whole-file
        check, an adoption): those wait as long as a bundle upload does. The
        others (the status read, the manifest, the record) answer at once and
        keep this client's ordinary timeout."""
        if whole_file:
            kwargs["timeout"] = self.diagnostic_timeout
        return self._json(method, path, raise_for_status=self._raise_for_lens_library, **kwargs)

    def _request(self, method: str, path: str, *, params=None, json_body=None,
                 content=None, headers=None, timeout=None, raise_for_status=None):
        url = self._url(path)
        import httpx
        try:
            response = self._client.request(
                method, url, params=params, json=json_body, content=content,
                headers=self._headers(headers), **({"timeout": httpx.Timeout(self.timeout, read=timeout)} if timeout is not None else {}))
        except httpx.HTTPError as exc:
            unreachable = RunnerUnreachable(
                self.scrub(f"{type(exc).__name__} reaching {url}: {exc}"),
                repair_action=(
                    f"check that a runner is serving {self.base_url} and that "
                    "this machine can reach it — an SSH tunnel that has "
                    "dropped looks exactly like this. `steerlab runner "
                    f"capabilities --runner {self.base_url}` is the smallest "
                    "request that answers the question."))
            # Whether the request can have reached the runner: a connection
            # that was never made (refused, no route, a connect or pool
            # timeout) sent nothing (issue #11).
            unreachable.request_sent = not isinstance(
                exc, (httpx.ConnectError, httpx.ConnectTimeout,
                      httpx.PoolTimeout, httpx.UnsupportedProtocol))
            raise unreachable from exc
        (raise_for_status or self._raise_for_status)(response, url=url)
        return response

    def _json(self, method: str, path: str, **kwargs) -> dict:
        response = self._request(method, path, **kwargs)
        try:
            return response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise RunnerError(
                self.scrub(f"{self._url(path)} answered a non-JSON body "
                           f"({exc})"),
                repair_action=(
                    "the URL answered, but not as a SteerLab engine — the "
                    "commonest cause is pointing --runner at a proxy, a "
                    "static site, or the wrong port. GET /api/info on a real "
                    "runner returns {\"service\": \"steerlab-server\", …}."),
                code="notARunner", state="blocked") from exc

    def model_plan(self, model_id: str, *, revision: str | None = None) -> dict:
        params = {"model": model_id}
        if revision is not None:
            params["revision"] = revision
        return self._json("GET", "/api/models/plan", params=params)

    def install_model(self, model_id: str, *, revision: str | None = None, plan_sha256: str) -> dict:
        # Exactly one POST. A transport timeout requires job inspection, not retry.
        if not _SHA256_HEX.fullmatch(plan_sha256):
            raise RunnerRefusal("Use the exact SHA-256 from model plan.", repair_action="Review model plan on the intended runner.")
        response = self._json("POST", "/api/models/install", json_body={
            "modelID": model_id, "revision": revision, "planSHA256": plan_sha256})
        if not isinstance(response, dict) or not isinstance(response.get("jobId"), str) or not response["jobId"]:
            raise RunnerError("The installation response has no job ID; submission outcome is uncertain.",
                              repair_action="Inspect runner jobs on the same endpoint before considering another installation.")
        return response

    # -- capabilities / identity -------------------------------------------

    def info(self) -> dict:
        """``GET /api/info`` — who this runner is and what it is serving.

        Carries the engine's build identity (``engineVersion``: the identical
        string every run config and frozen manifest stamps), the artifact root
        it serves, whether that root looks like a source checkout rather than a
        workspace, and an embedded capability snapshot.
        """
        return self._json("GET", "/api/info")

    def capabilities(self) -> dict:
        """``GET /api/capabilities`` — the capability snapshot on its own.

        The same document ``info()["capabilities"]`` embeds. Kept as its own
        method because it is the cheap poll: a client checking whether a
        runner's substrate still matches a study's pins does not need the
        controller-chain probe ``/api/info`` performs.
        """
        return self._json("GET", "/api/capabilities")

    def identity(self, info: dict | None = None) -> dict:
        """The runner-identity block a submit envelope reports."""
        document = info if info is not None else self.info()
        return {key: document.get(key) for key in IDENTITY_KEYS}

    # -- run bundles -------------------------------------------------------

    def require_http_transfer(self, capabilities: dict | None = None) -> None:
        """Refuse when the runner forbids HTTP transfer. ``capabilities`` is a
        snapshot the caller already read; absent, it is read here."""
        if capabilities is None:
            capabilities = self.capabilities()
        remote = capabilities.get("remoteStudy") or {}
        if remote.get("externalTransferRequired") or remote.get("httpTransfer") is False:
            raise RunnerRefusal(
                "This runner requires external artifact transfer.",
                code="externalTransferRequired",
                repair_action="Use the site's configured external transport to stage "
                "the bundle, then inspect and submit its path. Retrieve evidence with "
                "that transport and verify its SHA-256 before local import.")

    def upload_run_bundle(self, path: str) -> dict:
        """``POST /api/bundles/upload`` — stage a bundle on the runner, and
        prove it arrived intact.

        The client hashes the file as it sends it; the route hashes what it
        receives and returns ``sha256``. A disagreement is refused HERE, before
        the path can be handed to a submit — a bundle is a hash-pinned
        artifact, and half of one is not a smaller study, it is a different
        one.

        Returns the route's own document (``path``, ``filename``, ``sha256``,
        ``bytes``, ``bundle`` — the inspected metadata — ``executable``,
        ``stagingDirectory``) with the locally computed digest added as
        ``localSha256``, so a caller keeps both numbers rather than trusting
        that the comparison happened.
        """
        capabilities = self.capabilities()
        self.require_http_transfer(capabilities)
        source = os.path.abspath(os.path.expanduser(path))
        if not os.path.isfile(source):
            raise FileNotFoundError(2, "no such bundle", source)
        filename = os.path.basename(source)
        # A request that refers to its lens needs the engine's lens library.
        # Asked of the snapshot just read, before a byte is sent; the archive
        # is opened only when the engine reports no library (`lens_transfer`).
        from . import lens_transfer
        lens_transfer.require_library_for_archive(self.base_url, capabilities, source)
        local = sha256_file(source)
        local_bytes = os.path.getsize(source)

        def chunks():
            with open(source, "rb") as handle:
                while True:
                    block = handle.read(UPLOAD_CHUNK_BYTES)
                    if not block:
                        return
                    yield block

        # The runner inspects and hashes the whole archive before it answers,
        # which for a large one takes minutes: the wait for that answer gets
        # the science routes' hour (an explicit --timeout still decides).
        document = self._json(
            "POST", BUNDLE_UPLOAD_PATH, content=chunks(),
            headers={FILENAME_HEADER: filename,
                     "Content-Type": "application/octet-stream"},
            timeout=self.diagnostic_timeout)
        reported = str(document.get("sha256") or "")
        if reported != local:
            raise RunnerRefusal(
                f"the runner received different bytes than were sent: it "
                f"reports sha256 {reported or '<none>'}, this client computed "
                f"{local} for {filename}",
                code="uploadDigestMismatch",
                repair_action=(
                    "do NOT submit the staged path — re-upload. A digest "
                    "disagreement means the archive was truncated or altered "
                    "in flight, and every hash-pinned thing downstream (the "
                    "run's manifest snapshot, its evidence, its citation) "
                    "would inherit the wrong identity. Re-running "
                    "`steerlab runner upload` is safe: each upload lands in "
                    "its own staging directory."),
                detail={"reportedSha256": reported, "localSha256": local,
                        "bundle": filename})
        document["localSha256"] = local
        document["localBytes"] = local_bytes
        return document

    def inspect_remote_bundle(self, remote_path: str) -> dict:
        """``POST /api/bundles/inspect`` — read a staged bundle's metadata and
        recompute its outer digest, on the runner, without executing anything.
        """
        return self._json("POST", "/api/bundles/inspect",
                          json_body={"bundlePath": remote_path})

    def submit_uploaded_bundle(self, *, remote_path: str, verb: str,
                               expected_sha256: str | None = None,
                               executor: str | None = None,
                               target_root: str | None = None,
                               dry_run: bool = False,
                               dtype: str | None = None,
                               device: str | None = None,
                               prompts_path: str | None = None,
                               source_path: str | None = None,
                               package_evidence: bool = True,
                               parallel_jobs: int = 1,
                               force: bool = False,
                               resources: dict | None = None,
                               env: dict | None = None,
                               reread_choices: bool = False,
                               workspace_root: str | None = None) -> dict:
        """``POST /api/studies/submit-bundle`` — execute a staged bundle.

        ``workspace_root``, when given, is the workspace the bundle's study
        is read from for the declared-seed-policy check
        (:func:`require_declared_seed_policy`) and the declared prompt
        reading check (:func:`require_prompt_reading`).

        ``reread_choices`` (verb ``analyze`` only) asks the analysis to read
        every stored choice again with the runner's current choice parser;
        sent only when true. An older runner ignores the key, so the request
        is checked twice: refused before submitting when the runner's
        capabilities do not list it (:func:`require_reread_support`), and
        refused after submitting when the rendered command does not carry
        ``--reread-choices`` (the job then analyzes the stored choices).

        **This call is not idempotent.** It creates a job and, on a Slurm
        runner, spends a scheduler allocation. Do not retry it automatically;
        a timeout here means "look at the job list", not "submit again".

        ``expected_sha256``, when given, is checked FIRST against the runner's
        own ``POST /api/bundles/inspect`` of that path — and a pin that is
        given must be a well-formed digest: an explicit empty or malformed
        value is refused as ``malformedDigestPin``, never treated as absent.
        That extra round trip
        is deliberate and cheap: verifying is free while ``inspect`` is
        idempotent, and it stops the one mistake this surface makes easy —
        submitting the path of a *different* staged bundle (an earlier upload,
        another study's) because the two look alike in a shell history.

        Returns ``StudySubmission.to_dict()``: ``jobId``, ``experiment``,
        ``verb``, ``executor``, ``dryRun``, ``runBundle``, ``slurmBundle``,
        ``slurmJobID``, ``command``, ``recordsDirectory``,
        ``submissionDirectory``, ``preflight``, ``shardJobIDs``.
        """
        # An ABSENT pin is the caller's call (`runner submit` and the
        # composite `run` always send one). A pin that is PRESENT is checked
        # for shape before anything else: an empty or malformed value used to
        # switch the comparison off instead of failing it.
        expected = (None if expected_sha256 is None
                    else _digest_pin(expected_sha256, what="the bundle pin",
                                     detail={"bundlePath": remote_path}))
        staged = self.inspect_remote_bundle(remote_path)
        from ..experiment import instrumentation_contract
        required = instrumentation_contract.requirements(staged)
        if "runtimeRequirements" not in staged:
            required = list(instrumentation_contract.UNMARKED)  # Older archives may hide additive fields; repackage for explicit empty requirements.
        if required:
            try: instrumentation_contract.require(required, self.capabilities())
            except ValueError as exc:
                raise RunnerRefusal(str(exc), code="unsupportedInstrumentation", repair_action="Update and restart the engine, then reconnect and review this unchanged bundle.") from exc
        if workspace_root:
            require_greedy_seed_list(staged, verb, workspace_root)
            require_greedy_rules(staged, verb, self.capabilities(),
                                 self.base_url, workspace_root)
            require_declared_seed_policy(staged, verb, self.capabilities(),
                                         self.base_url, workspace_root)
            require_prompt_reading(staged, verb, self.capabilities(),
                                   self.base_url, workspace_root)
        if expected is not None:
            actual = str(staged.get("bundleSha256") or "")
            if actual != expected:
                raise RunnerRefusal(
                    f"the bundle staged at {remote_path} hashes to "
                    f"{actual or '<none>'}, not the pinned {expected} — "
                    "nothing was submitted",
                    code="bundleDigestMismatch",
                    repair_action=(
                        "submit the path that `steerlab runner upload` "
                        "returned for THIS digest, or re-upload the bundle "
                        "and use the fresh path. Nothing ran, so nothing "
                        "needs undoing."),
                    detail={"expectedSha256": expected,
                            "runnerSha256": actual,
                            "bundlePath": remote_path})

        # Only keys the caller actually set: the route reads `body.get(...)`
        # with its own defaults, and a client that sent `None` for every
        # optional field would be overriding those defaults with nulls.
        body: dict = {"bundlePath": remote_path, "verb": verb,
                      "dryRun": bool(dry_run),
                      "packageEvidence": bool(package_evidence)}
        for key, value in (("executor", executor), ("targetRoot", target_root),
                           ("dtype", dtype), ("device", device),
                           ("promptsPath", prompts_path),
                           ("sourcePath", source_path)):
            if value is not None:
                body[key] = value
        if parallel_jobs and int(parallel_jobs) != 1:
            body["parallelJobs"] = int(parallel_jobs)
        if force:
            body["force"] = True
        if reread_choices:
            require_reread_support(self.capabilities(), self.base_url)
            body["rereadChoices"] = True
        if resources:
            body["resources"] = dict(resources)
        if env:
            body["env"] = dict(env)
        # Issue #11: the key that makes a repeat of this request harmless on
        # a runner that understands it (an older runner ignores the key).
        body["submissionKey"] = submission_key(body, staged)
        try:
            # The submit's own read budget, on the client this adapter built;
            # an injected client keeps the budget it carries (see __init__).
            submission = self._json(
                "POST", "/api/studies/submit-bundle", json_body=body,
                timeout=self._submit_timeout if self._owns_client else None)
        except RunnerUnreachable as exc:
            if not exc.request_sent:
                # Nothing was sent: an ordinary connection failure, and the
                # repair is to reach the runner, not to look for a job.
                raise
            raise self._outcome_unknown(
                exc.reason, remote_path=remote_path, verb=verb) from exc
        except RunnerHTTPError as exc:
            if exc.status not in GATEWAY_STATUSES:
                raise
            # A proxy in front of the runner gave up waiting; the runner
            # behind it may still be preparing the job.
            raise self._outcome_unknown(
                f"a proxy answered {exc.status}: {exc.reason}",
                remote_path=remote_path, verb=verb) from exc
        except RunnerError as exc:
            if exc.code != "notARunner":
                raise
            # A success this client could not read: the runner took the
            # request, and the job may well have landed (as the Swift client
            # reads an undecodable answer).
            raise self._outcome_unknown(
                "the runner's answer could not be read",
                remote_path=remote_path, verb=verb) from exc
        if not isinstance(submission, dict):
            raise self._outcome_unknown(
                "the runner's answer could not be read",
                remote_path=remote_path, verb=verb)
        if job_named(submission) is None:
            # Answered as a success, and no job to look for by id: the job
            # may exist. Never taken as "job None", and never as "no job".
            raise self._outcome_unknown(
                NO_JOB_NAMED, remote_path=remote_path, verb=verb, answered=True)
        if reread_choices:
            confirm_reread(submission, self.base_url)
        return submission

    def _submit_wait(self) -> float | None:
        """The read budget a submit or resume actually ran under: this
        adapter's own, or, on an injected client, the budget that client
        carries (review round 5)."""
        if self._owns_client:
            return self._submit_timeout
        timeout = getattr(self._client, "timeout", None)
        read = getattr(timeout, "read", None)
        return float(read) if isinstance(read, (int, float)) else None

    @property
    def submit_timeout(self) -> float:
        """The read budget of a study submission (:data:`SUBMIT_TIMEOUT`
        unless the caller set ``timeout=``)."""
        return self._submit_timeout

    def _outcome_unknown(self, why: str, *, remote_path: str, verb: str,
                         answered: bool = False) -> SubmitOutcomeUnknown:
        """The typed answer for a submit that was sent and never answered,
        saying whether this runner would answer a repeat with the job the
        first request created (read only now, so a submit that is answered
        costs no extra request). ``answered``: the runner did answer, with a
        success that names no job, which leaves the same question open."""
        try:
            safe = submits_once(self.capabilities())
        except RunnerError:
            safe = False
        if safe:
            repair = (
                f"steerlab runner jobs --runner {self.base_url}  (the runner "
                "is most likely still preparing the job). If none appears once "
                "the runner has finished measuring, run the same command again "
                "with the same flags: this runner answers that repeat with the "
                "job the first request created. A command with any flag "
                "changed is a new submission")
        else:
            repair = (
                f"steerlab runner jobs --runner {self.base_url}  (look before "
                "you submit again: this runner does not recognise a repeated "
                "submission, so a second submit is a second study). Submit "
                f"again only if no job for {remote_path} --verb {verb} appears "
                "within a few minutes")
        if answered:
            # The runner is not "still preparing" anything: it answered.
            repair = (
                f"steerlab runner jobs --runner {self.base_url}  (the runner "
                "answered without naming the job, so look for it there). "
                + ("If none is listed, run the same command again with the "
                   "same flags: this runner answers that repeat with the job "
                   "the first request created. A command with any flag "
                   "changed is a new submission" if safe else
                   "This runner does not recognise a repeated submission, so "
                   "a second submit is a second study: submit again only if "
                   f"no job for {remote_path} --verb {verb} is listed"))
        said = (f"the submit request to {self.base_url} was answered as a "
                f"success, and {why} — a job may have been created, so "
                "this is not a failure and not a sign that nothing ran"
                if answered else
                f"the submit request to {self.base_url} was sent and "
                f"never answered ({why}) — the runner may still "
                "be preparing the job, so this is not a failure")
        return SubmitOutcomeUnknown(
            self.scrub(said), repair_action=repair,
            detail={"bundlePath": remote_path, "verb": verb,
                    "repeatIsSafe": safe,
                    **({"answeredWithoutJob": True} if answered else {}),
                    "submitTimeoutSeconds": self._submit_wait()})

    # -- jobs --------------------------------------------------------------

    def job(self, job_id: str) -> dict:
        """``GET /api/jobs/{id}`` — one job record.

        ``Job.to_dict()``: ``id``, ``kind``, ``status``, ``createdAt``,
        ``startedAt``, ``finishedAt``, ``result``, ``error``, ``logTail``,
        ``requestedResources``, ``outputArtifacts``, ``executor``,
        ``executorJobID``, ``cancellationRequested``, ``capabilitySnapshot``.
        """
        return self._json("GET", f"/api/jobs/{quote(str(job_id), safe='')}")

    def jobs(self) -> list:
        """``GET /api/jobs`` — every job this runner knows, each with a log
        tail."""
        document = self._json("GET", "/api/jobs")
        listed = document.get("jobs")
        return list(listed) if isinstance(listed, list) else []

    def job_status(self, job_id: str) -> dict:
        """``GET /api/jobs/{id}/status`` (capability ``cluster.jobStatus``,
        issue #7) — the job's scheduler view in fixed fields, its records
        written so far, and how it ended; for a split run, each part. One
        read that returns."""
        return self._json(
            "GET", f"/api/jobs/{quote(str(job_id), safe='')}/status")

    def job_log_tail(self, job_id: str, lines: int) -> dict:
        """``GET /api/jobs/{id}/log-tail`` (capability ``cluster.jobLogTail``,
        issue #7) — the last ``lines`` controller lines and the tails of the
        job's own scheduler output files. Returns at once."""
        return self._json(
            "GET", f"/api/jobs/{quote(str(job_id), safe='')}/log-tail",
            params={"lines": str(int(lines))})

    def science_call(self, operation: str, action_id: str, document: dict) -> dict:
        from ..experiment.science_actions import request
        action, path, query, body = request(operation, action_id, document)
        # No proxy endpoint: the existing role/auth/gate owner receives the call.
        kwargs = {"params": query}
        if path.startswith("/api/science/"):
            # A science route's refusal is the engine's own (`_raise_for_science`).
            kwargs["timeout"] = self.diagnostic_timeout
            kwargs["raise_for_status"] = self._raise_for_science
        else:
            # Another route's typed refusal that names this very operation
            # (the backfill route's `vectorNormsNeedsGPUProcess` names
            # `vector-norms`) is the operation's own, and is relayed the same
            # way. Every other answer keeps the general handling.
            def owned(response, *, url):
                if self._refusal_operation(response) == operation:
                    self._raise_for_science(response, url=url)
                self._raise_for_status(response, url=url)
            kwargs["raise_for_status"] = owned
        if action["method"] != "GET": kwargs["json_body"] = body
        return self._json(action["method"], path, **kwargs)

    @property
    def diagnostic_timeout(self):
        # Hashing/compressing multi-gigabyte evidence may produce no response
        # bytes for minutes. Explicit caller budgets still take precedence.
        return self._diagnostic_timeout

    # -- the lens library ----------------------------------------------------
    #
    # A site keeps converted lens files once, filed under their SHA-256
    # (`converted.sha256`), outside any workspace. `lens_transfer.push` holds
    # the order these are called in; each method here is one route.

    def lens_library_status(self, sha256: str) -> dict:
        """``GET /api/lens-library/{sha}``: whether the site holds the bytes,
        and the parts of an upload in progress."""
        return self._lens_library("GET", f"/api/lens-library/{quote(sha256, safe='')}")

    def lens_library_begin(self, sha256: str, size: int, parts: list) -> dict:
        """``POST …/begin``: the part manifest. Answers the parts still to
        send; idempotent for an identical manifest."""
        return self._lens_library(
            "POST", f"/api/lens-library/{quote(sha256, safe='')}/begin",
            json_body={"bytes": size, "parts": parts})

    def lens_library_put_part(self, sha256: str, part: dict, source: str) -> dict:
        """``PUT …/parts/{index}``: one part's bytes, streamed from its place
        in the file.

        The file is read a block at a time, from the part's first byte to its
        last and no further: never the whole lens, and never the whole part.
        Each block is hashed as it is read, and the part's last block leaves
        only once the part is known to be the one that was planned. A file
        that changed since the plan, or that ends early, stops the upload
        there (``lens_transfer.changed_after_check``), so the site never
        receives a whole part of other bytes."""
        from . import lens_transfer

        def chunks():
            digest = hashlib.sha256()
            remaining, held = part["bytes"], b""
            with open(source, "rb") as handle:
                handle.seek(part["offset"])
                while remaining:
                    block = handle.read(min(UPLOAD_CHUNK_BYTES, remaining))
                    if not block:
                        raise lens_transfer.changed_after_check()
                    digest.update(block)
                    remaining -= len(block)
                    if held:
                        yield held
                    held = block
            if digest.hexdigest() != part["sha256"]:
                raise lens_transfer.changed_after_check()
            if held:
                yield held

        return self._lens_library(
            "PUT",
            f"/api/lens-library/{quote(sha256, safe='')}/parts/{int(part['index'])}",
            whole_file=True, content=chunks(),
            headers={"Content-Type": "application/octet-stream",
                     "Content-Length": str(part["bytes"]),
                     "X-Content-SHA256": part["sha256"]})

    def lens_library_complete(self, sha256: str) -> dict:
        """``POST …/complete``: the site hashes the whole file and publishes
        the entry. Repeating it is safe."""
        return self._lens_library(
            "POST", f"/api/lens-library/{quote(sha256, safe='')}/complete",
            whole_file=True, json_body={})

    def lens_library_register(self, record: dict) -> dict:
        """``POST /api/lens-library/register``: the lens record, into the
        site's serving workspace. The record is sent as strict JSON: a number
        in it that is not finite goes as null (``strict_json``)."""
        from ..experiment.strict_json import strict
        return self._lens_library("POST", "/api/lens-library/register",
                                  json_body={"record": strict(record)[0]})

    def lens_library_adopt(self, path: str, sha256: str) -> dict:
        """``POST /api/lens-library/adopt``: a copy already on the site. The
        site hashes it and keeps it; the copy is left alone."""
        return self._lens_library("POST", "/api/lens-library/adopt", whole_file=True,
                                  json_body={"path": path, "sha256": sha256})

    def lens_record(self, lens_id: str) -> dict:
        """``GET /api/jlens/lenses/{lensID}``: the site workspace's record of
        one lens."""
        return self._json("GET", f"/api/jlens/lenses/{quote(lens_id, safe='')}")

    def stage_diagnostic(self, path: str, sha256: str) -> dict:
        return self._json("POST", "/api/science/stage", json_body={"bundlePath": path, "bundleSHA256": sha256},
                          timeout=self.diagnostic_timeout, raise_for_status=self._raise_for_science)

    def export_diagnostic(self, job_id: str) -> dict:
        try:
            return self._json("POST", f"/api/science/jobs/{quote(job_id, safe='')}/export", json_body={}, timeout=self.diagnostic_timeout,
                              raise_for_status=self._raise_for_science)
        except RunnerUnreachable as exc:
            raise RunnerUnreachable(str(exc), repair_action='Export may still be preparing on the controller. Restore the connection, then request science-export for the same job again; export is idempotent. Do not resubmit the fit. For site-required direct transfer, use the returned complete archive and SHA-256 with local science import.') from exc

    def diagnostic_cleanup_plan(self, job_id: str, custody: dict) -> dict:
        return self._json("POST", f"/api/science/jobs/{quote(job_id, safe='')}/cleanup-plan", json_body={"custody": custody},
                          raise_for_status=self._raise_for_science)

    def diagnostic_cleanup_apply(self, job_id: str, custody: dict, plan_sha256: str) -> dict:
        return self._json("POST", f"/api/science/jobs/{quote(job_id, safe='')}/cleanup-apply",
            json_body={"custody": custody, "planSHA256": plan_sha256, "confirmRemoval": True},
            raise_for_status=self._raise_for_science)

    def scientific_plan(self, request: dict, gpu_type: str | None = None, walltime: str | None = None) -> dict:
        # Planning a staged bundle re-verifies every staged file; a multi-gigabyte
        # checkpoint can take minutes before any response byte. A GPU type and a
        # walltime are execution shape, so they wrap the request instead of editing it.
        body = request if gpu_type is None and walltime is None else {"request": request}
        if gpu_type is not None:
            body["gpuType"] = gpu_type
        if walltime is not None:
            body["walltime"] = walltime
        return self._json("POST", "/api/science/plan", json_body=body, timeout=self.diagnostic_timeout,
                          raise_for_status=self._raise_for_science)

    def scientific_submit(self, request: dict, plan_sha256: str, gpu_type: str | None = None, walltime: str | None = None) -> dict:
        # Exactly one POST. Inspect jobs after ambiguous transport failure.
        if not isinstance(plan_sha256, str) or not _SHA256_HEX.fullmatch(plan_sha256):
            raise RunnerRefusal("Use the exact SHA-256 from science-plan.", repair_action="Review science-plan on the intended runner.")
        body = {"request": request, "planSHA256": plan_sha256}
        if gpu_type is not None:
            body["gpuType"] = gpu_type
        if walltime is not None:
            body["walltime"] = walltime
        response = self._json("POST", "/api/science/submit", json_body=body, timeout=self.diagnostic_timeout,
                              raise_for_status=self._raise_for_science)
        if not isinstance(response, dict) or not isinstance(response.get("jobId"), str) or not response["jobId"]:
            raise RunnerError("Diagnostic submission returned no job ID; its outcome is uncertain.", repair_action="Inspect runner jobs on the same endpoint before considering another submission.")
        return response

    def accept_mixed_merge(self, job_id: str, review: str | None = None) -> dict:
        """``POST /api/jobs/{id}/merge`` with the acceptance in so many words:
        the runner merges a split run's kept shards, recording that they ran
        under different environments and that this was accepted. Ask only of
        a job whose record carries ``result.mergeHeld``. ``review`` is that
        record's own: the runner refuses the acceptance when the merge waits
        on something else by the time it arrives."""
        body: dict = {"acceptMixedEnvironment": True}
        if review is not None:
            body["review"] = review
        return self._json("POST", f"/api/jobs/{quote(job_id, safe='')}/merge",
                          json_body=body)

    def reconcile_jobs(self) -> dict:
        return self._json("POST", "/api/jobs/reconcile", json_body={})

    def resubmit_job(self, job_id: str, walltime: str | None = None, *,
                     retry_refused_walltime: bool = False) -> dict:
        from ..experiment import instrumentation_contract
        required = instrumentation_contract.requirements(self.job(job_id))
        if required:
            try: instrumentation_contract.require(required, self.capabilities())
            except ValueError as exc:
                raise RunnerRefusal(str(exc), code='unsupportedInstrumentation', repair_action='Update and restart the engine, then reconnect before resubmitting.') from exc
        # A resume can run sbatch inside the request (review round 4): it
        # gets the submit's long wait, and a request that was sent and never
        # answered is an unknown outcome, never a failure.
        try:
            body: dict = {"walltime": walltime} if walltime else {}
            if retry_refused_walltime:
                # Issue #12, review round 8: resume a run that gave up after
                # a day of unexplained refusals at that same walltime, on
                # purpose. Sent only when asked, so an older runner sees the
                # request it always saw.
                body["retryRefusedWalltime"] = True
            return self._json(
                "POST", f"/api/jobs/{quote(job_id, safe='')}/resubmit",
                json_body=body,
                timeout=self._submit_timeout if self._owns_client else None)
        except RunnerUnreachable as exc:
            if not exc.request_sent:
                raise
            raise self._resume_unknown(job_id, exc.reason) from exc
        except RunnerHTTPError as exc:
            if exc.status not in GATEWAY_STATUSES:
                raise
            raise self._resume_unknown(
                job_id, f"a proxy answered {exc.status}: {exc.reason}") from exc
        except RunnerError as exc:
            if exc.code != "notARunner":
                raise
            raise self._resume_unknown(
                job_id, "the runner's answer could not be read") from exc

    def _resume_unknown(self, job_id: str, why: str) -> "ResumeOutcomeUnknown":
        """The typed answer for a resume that was sent and never answered."""
        return ResumeOutcomeUnknown(
            self.scrub(f"the resume request for job {job_id} to "
                       f"{self.base_url} was sent and never answered ({why}) "
                       "— the runner may have resumed it, so nothing was "
                       "retried"),
            repair_action=(
                f"steerlab runner status {job_id} --runner {self.base_url}  "
                "(check the job's status: a resumed job names the job that "
                "continues it). Resume again only if it still reads "
                "checkpointed or cancelled with nothing continuing it"),
            detail={"jobID": job_id, "retried": False,
                    "waitedSeconds": self._submit_wait()})

    def job_recovery(self, job_id: str) -> dict:
        return self._json("GET", f"/api/jobs/{quote(job_id, safe='')}/recovery")

    def recover_job(self, job_id: str, review_token: str, reason: str) -> dict:
        return self._json("POST", f"/api/jobs/{quote(job_id, safe='')}/recover",
                          json_body={"reviewToken": review_token, "reason": reason, "confirmOwnerExited": True})

    def cancel_job(self, job_id: str) -> dict:
        """``POST /api/jobs/{id}/cancel``.

        A 502 from this route is meaningful and is NOT swallowed: it means
        ``scancel`` did not confirm, so a billed allocation may still be
        running. The engine's own sentence names the Slurm job id to chase.
        """
        return self._json(
            "POST", f"/api/jobs/{quote(str(job_id), safe='')}/cancel")

    def job_logs(self, job_id: str, *, follow: bool = False,
                 max_lines: int = 10_000) -> dict:
        """The job's log lines.

        Two modes, because the engine offers two surfaces and they answer
        different questions:

        * ``follow=False`` (default) — ``GET /api/jobs/{id}``'s ``logTail``.
          A bounded read that returns immediately. The engine caps the tail
          (50 lines by default), so this is a TAIL and says so: the result's
          ``complete`` is False whenever the tail is at the cap.
        * ``follow=True`` — ``GET /api/jobs/{id}/stream``, the SSE surface,
          consumed until the runner closes it. The runner closes when the job
          reaches a terminal status (``prepared`` included — a dry run is
          terminal), emitting ``[<status>]`` as its last line. A job that is
          still running holds the connection open; the read timeout is the
          bound, and a timeout there returns what arrived with
          ``complete: False`` rather than raising, because "no new output for
          a while" is not a failure.

        Returns ``{"jobId", "status", "lines", "lineCount", "complete",
        "followed"}``.
        """
        if not follow:
            record = self.job(job_id)
            lines = [str(line) for line in (record.get("logTail") or [])]
            return {"jobId": record.get("id", job_id),
                    "status": record.get("status"),
                    "lines": lines, "lineCount": len(lines),
                    # The engine's tail limit is 50; at exactly the cap we
                    # cannot tell a full tail from a truncated one, and
                    # claiming completeness is the wrong guess.
                    "complete": len(lines) < 50,
                    "followed": False}

        import httpx
        url = self._url(f"/api/jobs/{quote(str(job_id), safe='')}/stream")
        lines: list = []
        complete = False
        try:
            with self._client.stream("GET", url,
                                     headers=self._headers()) as response:
                self._raise_for_status(response, url=url)
                for raw in response.iter_lines():
                    if not raw.startswith("data:"):
                        continue
                    try:
                        payload = json.loads(raw[len("data:"):].strip())
                    except (ValueError, json.JSONDecodeError):
                        continue
                    lines.append(str(payload.get("line", "")))
                    if len(lines) >= max_lines:
                        break
                else:
                    complete = True
        except httpx.TimeoutException:
            complete = False
        except httpx.HTTPError as exc:
            raise RunnerUnreachable(
                self.scrub(f"{type(exc).__name__} streaming {url}: {exc}"),
                repair_action=(
                    "the log stream dropped — the lines already read are "
                    "above. `steerlab runner logs <id> --runner <url>` "
                    "without --follow reads the tail without holding a "
                    "connection open.")) from exc
        status = None
        if lines and lines[-1].startswith("[") and lines[-1].endswith("]"):
            status = lines[-1][1:-1]
        return {"jobId": str(job_id), "status": status, "lines": lines,
                "lineCount": len(lines), "complete": complete,
                "followed": True}

    # -- evidence ----------------------------------------------------------

    def evidence_reference(self, job_id: str, *,
                           record: dict | None = None) -> dict | None:
        """The ``{bundlePath, bundleSha256, …}`` a finished job points at, or
        ``None``.

        Reads all three shapes the engine really writes (see
        :data:`EVIDENCE_RESULT_PATHS`) rather than the one a reader of any
        single code path would expect.

        ``None`` too for a record that says its evidence is not ready
        (:func:`evidence_not_ready`), whatever reference is still on it: an
        archive the engine has said is not the run's evidence is never
        handed to a download.
        A record that says its evidence is ready is read for the archive
        its account names, path and digest together, and ``None`` is the
        answer too for a record that names one path under two digests
        (:func:`evidence_conflict` says which): see :func:`_evidence_choice`.
        """
        job = record if record is not None else self.job(job_id)
        return _evidence_choice(job)[0]

    def download_bundle(self, *, remote_path: str, expected_sha256: str,
                        destination: str, temp_path: str | None = None,
                        max_bytes: int | None = None, request_timeout: float | None = None) -> dict:
        """``GET /api/bundles/download`` — fetch an archive and verify it
        before it reaches ``destination``.

        The order is the whole point and it is the client half of
        ``evidence-outer-hash-pre-extraction`` (contracts §3, Phase 1a G3):

        1. stream into a temp file — by default a UNIQUE one this method
           creates in the destination's own directory (same filesystem, so the
           final commit is a cheap metadata operation), or ``temp_path`` when
           the caller names one explicitly;
        2. hash and count bytes as the chunks arrive, refusing the moment the
           cap is exceeded rather than after;
        3. compare against ``expected_sha256`` — the digest the RUNNER
           reported out of band, in the job record;
        4. only then commit onto ``destination``, with a primitive that CANNOT
           overwrite (:func:`_commit_no_replace`).

        A mismatch deletes the temp file and leaves ``destination`` untouched
        and non-existent. Nothing is ever extracted here: importing is a
        separate, explicit act against a named workspace
        (``steerlab bundle import --sha256 <digest>``).

        Refuses rather than overwrites when ``destination`` already exists.
        Evidence is immutable; a silent overwrite is how one run's results
        quietly become another's — and that rule now survives the RACE as well
        as the check (external review, 2026-08-24). The existence check happens
        before a download that can take minutes; a second client, or the same
        one run twice, can create the destination inside that window, and
        ``os.replace`` would have silently clobbered it. The temp file is
        unique per call for the same reason: a predictable ``<dest>.partial``
        made two concurrent downloads write the same staging path and hand each
        other's bytes to the digest check.

        ``temp_path``, when named, is CREATED EXCLUSIVELY: an existing file
        there is a ``tempPathExists`` refusal, never a truncation. Naming a
        staging path says where the bytes may wait, not that anything already
        standing there may be destroyed — and "somewhere with room" is exactly
        the kind of path that holds somebody else's large file.

        The staging file is reached by DESCRIPTOR, never by name, from its
        reservation to its commit (external review, 2026-08-26). Reserving a
        name and then reopening it — which both branches did, with
        ``open(temp_path, "wb")`` — is a time-of-check/time-of-use window: in
        it the name can become a symlink, and the reopen then truncates
        whatever it points at. The reviewer overwrote an unrelated file that
        way and still got ``verified: True`` back. A descriptor cannot be
        redirected after the fact, so the bytes go to the reserved inode, the
        digest is taken from that same inode, and the commit publishes that
        inode or refuses.
        """
        expected = (expected_sha256 or "").strip().lower()
        if not expected:
            raise RunnerRefusal(
                "no expected sha256 for the download — this client will not "
                "fetch an evidence bundle it cannot verify",
                code="unverifiableDownload",
                repair_action=(
                    "the digest travels beside the archive, in the job "
                    "record's evidenceBundle.bundleSha256. If the job carries "
                    "none, the runner never packaged evidence for it — check "
                    "`steerlab runner jobs <id>` for the run directory and "
                    "package it there."))
        # Present but not a digest: refused BEFORE any bytes move, rather
        # than after a full download that could only ever mismatch.
        expected = _digest_pin(expected,
                               what="the expected sha256 for the download",
                               detail={"remotePath": remote_path})
        self.require_http_transfer()
        cap = int(self.max_download_bytes if max_bytes is None else max_bytes)
        destination = os.path.abspath(os.path.expanduser(destination))
        if os.path.exists(destination):
            raise RunnerRefusal(
                f"{destination} already exists",
                code="destinationExists",
                repair_action=(
                    "name a path that does not exist — evidence is immutable, "
                    "and overwriting one bundle with another is how a run's "
                    "results quietly become a different run's. Move the "
                    "existing file aside if you meant to replace it."))
        destination_dir = os.path.dirname(destination) or "."
        os.makedirs(destination_dir, exist_ok=True)
        # Before the reservation, so a missing dependency cannot leave a
        # staging file (and its descriptor) behind.
        import httpx
        if temp_path:
            # An operator who named a staging path owns it — the usual reason
            # is a filesystem with room the destination's does not have. They
            # do NOT thereby authorise destroying whatever is already there:
            # the path was opened "wb" and silently truncated it (third-round
            # review, 2026-08-24), which is the same overwrite the destination
            # rule refuses, one path to the left. The name is RESERVED with an
            # exclusive create, so an existing file is a typed refusal and a
            # racing second download loses the reservation rather than the
            # bytes.
            #
            # The exclusive create is also the LAST time this path is opened:
            # the handle it returns stays open and is what the download writes
            # through. Reserving the name and reopening it would put the whole
            # TOCTOU back — see the method docstring.
            temp_path = os.path.abspath(os.path.expanduser(temp_path))
            os.makedirs(os.path.dirname(temp_path) or ".", exist_ok=True)
            try:
                staged = open(temp_path, "x+b")
            except FileExistsError:
                raise RunnerRefusal(
                    f"{temp_path} already exists — this client will not "
                    "truncate a file it was merely asked to stage through",
                    code="tempPathExists",
                    repair_action=(
                        "name a --temp path that does not exist, or move that "
                        "file aside. Omit --temp entirely and the client mints "
                        "a unique staging file beside the destination, which "
                        "is the path with no such question in it."),
                    detail={"tempPath": temp_path}) from None
        else:
            # ``mkstemp`` hands back the descriptor precisely so the name never
            # has to be opened a second time; it is wrapped, not closed.
            handle_fd, temp_path = tempfile.mkstemp(
                prefix=".steerlab-download-", suffix=".partial",
                dir=destination_dir)
            try:
                staged = os.fdopen(handle_fd, "w+b")
            except BaseException:
                # Same identity rule as every other cleanup here: prove the
                # name still refers to the inode ``mkstemp`` handed back
                # before removing it. Stat FIRST — the descriptor is the only
                # proof, and closing it throws that away.
                try:
                    reserved = os.fstat(handle_fd)
                except OSError:
                    reserved = None
                os.close(handle_fd)
                if reserved is not None:
                    _unlink_if_reserved(temp_path, reserved)
                raise

        url = self._url("/api/bundles/download")
        hasher = hashlib.sha256()
        total = 0
        try:
            with self._client.stream(
                    "GET", url, params={"path": remote_path},
                    headers=self._headers(), **({"timeout": httpx.Timeout(self.timeout, read=request_timeout)} if request_timeout is not None else {})) as response:
                self._raise_for_status(response, url=url)
                declared = response.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > cap:
                    raise RunnerRefusal(
                        f"the runner declares {int(declared)} bytes, over the "
                        f"{cap}-byte limit — nothing was downloaded",
                        code="downloadTooLarge",
                        repair_action=(
                            "raise the client's limit if the bundle really is "
                            "this big, or fetch it out of band; the archive "
                            "was not touched."),
                        detail={"declaredBytes": int(declared),
                                "limitBytes": cap})
                for chunk in response.iter_bytes():
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > cap:
                        raise RunnerRefusal(
                            f"the download passed the {cap}-byte limit — "
                            "stopped mid-stream, nothing kept",
                            code="downloadTooLarge",
                            repair_action=(
                                "raise the client's limit if the bundle "
                                "really is this big, or fetch it out of "
                                "band. A truncated archive would fail its "
                                "digest anyway, which is why this stops "
                                "instead of keeping what arrived."),
                            detail={"limitBytes": cap})
                    hasher.update(chunk)
                    staged.write(chunk)
                staged.flush()
        except httpx.HTTPError as exc:
            _discard_staged(staged, temp_path)
            raise RunnerUnreachable(
                self.scrub(f"{type(exc).__name__} downloading {url}: {exc}"),
                repair_action=(
                    "nothing was written to the destination. Retrying is "
                    "safe: a download is a GET, and this client verifies the "
                    "digest before the file moves anywhere.")) from exc
        except RunnerRefusal as refusal:
            # The cap refusals raised inside the stream. Same rule as the
            # commit's: the document says what cleanup did with the staging
            # name, and cleanup never removes an entry it cannot prove it owns.
            discarded = _discard_staged(staged, temp_path)
            refusal.detail.update(
                _foreign_staging_detail(discarded, temp_path))
            raise
        except BaseException:
            _discard_staged(staged, temp_path)
            raise

        digest = hasher.hexdigest()
        if digest != expected:
            discarded = _discard_staged(staged, temp_path)
            raise RunnerRefusal(
                f"the downloaded archive hashes to {digest}, not the "
                f"{expected} the runner reported — refused before anything "
                f"reached {destination}",
                code="evidenceDigestMismatch",
                repair_action=(
                    "do NOT import this file — it is not the archive the "
                    "runner described. A per-member check could not catch "
                    "this: a wholesale SUBSTITUTED bundle is internally "
                    "consistent, which is exactly what the outer digest is "
                    "for. Re-download; if it disagrees again, the copy on the "
                    "runner is the problem."),
                detail={"expectedSha256": expected, "downloadedSha256": digest,
                        "bytes": total, "destination": destination,
                        **_foreign_staging_detail(discarded, temp_path)})

        # ``hasher`` covers the bytes this client HANDED to the descriptor.
        # This covers the bytes the staging inode actually holds now, read back
        # through that same descriptor — no name, so nothing can substitute a
        # different file for it. The two disagree only when something else got
        # into the inode while the download ran, which an opener who held the
        # staging name before it was swapped away can arrange.
        restaged = _digest_open_file(staged)
        if restaged != expected:
            discarded = _discard_staged(staged, temp_path)
            raise RunnerRefusal(
                f"the staged file hashes to {restaged}, not the {expected} "
                "the arriving bytes hashed to — something else wrote into the "
                f"staging file; refused before anything reached {destination}",
                code="stagedBytesChanged",
                repair_action=(
                    "nothing was kept and the destination was not created. "
                    "Stage somewhere only this client can write: omit --temp "
                    "and the client mints a unique staging file beside the "
                    "destination, which no other process has the name of."),
                detail={"expectedSha256": expected, "stagedSha256": restaged,
                        "tempPath": temp_path, "bytes": total,
                        "destination": destination,
                        **_foreign_staging_detail(discarded, temp_path)})
        try:
            _commit_no_replace(staged, temp_path, destination)
        except FileExistsError:
            discarded = _discard_staged(staged, temp_path)
            raise RunnerRefusal(
                f"{destination} appeared while this download was in flight — "
                "refused rather than overwritten",
                code="destinationExists",
                repair_action=(
                    "another download (or another process) created that path "
                    "between this client's check and its commit. Evidence is "
                    "immutable: name a path that does not exist, or move the "
                    "file that appeared aside. Nothing of this download was "
                    "kept."),
                detail={"destination": destination, "sha256": digest,
                        "bytes": total,
                        **_foreign_staging_detail(discarded, temp_path)}
                ) from None
        except RunnerRefusal as refusal:
            # The commit's own typed refusal — ``stagingPathHijacked``, whose
            # whole finding is that the staging NAME stopped meaning what it
            # did. Its document must say what the cleanup then did with that
            # name, so the person is not left wondering whether the file that
            # took it over is still there. It is: nothing removes an entry it
            # cannot prove it owns.
            discarded = _discard_staged(staged, temp_path)
            refusal.detail.update(
                _foreign_staging_detail(discarded, temp_path))
            raise
        except BaseException:
            _discard_staged(staged, temp_path)
            raise
        staged.close()
        return {"path": destination, "sha256": digest, "bytes": total,
                "remotePath": remote_path, "verified": True,
                # Stated in the document, not only in the docs: this adapter
                # downloads and verifies, and stops.
                "imported": False}


# --- small helpers --------------------------------------------------------


def sha256_file(path: str, *, chunk: int = 1024 * 1024) -> str:
    """SHA-256 of a file, streamed.

    A local twin of ``experiment.bundles.sha256_file`` — deliberately NOT an
    import of it: that module reaches the archive machinery, and this adapter
    must stay reachable from a client that has only httpx installed.
    """
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def _digest_open_file(handle, *, chunk: int = 1024 * 1024) -> str:
    """SHA-256 of an ALREADY-OPEN file, read through the caller's descriptor.

    The descriptor is the whole point: :func:`sha256_file` takes a path, and a
    path can name a different file by the time it is opened. This one hashes
    the inode the caller is holding and cannot be redirected. Leaves the
    handle positioned at end-of-file.
    """
    handle.flush()
    handle.seek(0)
    hasher = hashlib.sha256()
    while True:
        block = handle.read(chunk)
        if not block:
            break
        hasher.update(block)
    return hasher.hexdigest()


#: What a refusal says when cleanup found a STRANGER on the staging path.
#: The user needs to know two things: their own file is still there, and this
#: client did not touch it.
FOREIGN_STAGING_NOTE = (
    "the staging path is now occupied by a file this download did not create "
    "— it was left exactly as it was found, bytes and directory entry both")


def _foreign_staging_detail(discarded: bool, temp_path: str) -> dict:
    """The extra ``detail`` keys a refusal carries when :func:`_discard_staged`
    removed NOTHING because a stranger had taken the staging name.

    Empty on the ordinary path, so every refusal's document keeps the exact
    shape it had before this check existed.
    """
    if discarded:
        return {}
    return {"stagingPathForeignEntry": temp_path,
            "stagingPathNote": FOREIGN_STAGING_NOTE}


def _unlink_if_reserved(path: str, reserved) -> bool:
    """Unlink ``path`` ONLY while it still names ``reserved``.

    THE one identity check every cleanup in this adapter goes through
    (external review round 5). ``reserved`` is an ``os.stat_result`` taken
    from a descriptor this client is holding, or from the entry this call
    itself created with ``O_EXCL`` — an inode this code has a right to remove.
    ``lstat`` of the NAME is compared against it, and a mismatch means the
    directory entry no longer points at that inode: somebody replaced it.

    ``lstat``, not ``stat``: a symlink dropped onto the name has its own
    inode, so it can never match, and following it would delete whatever it
    aims at.

    Returns True when the entry was removed (or was already gone — the same
    outcome the caller wanted), False when the name refers to something else
    and was therefore LEFT ALONE.

    RESIDUAL: the name can still be swapped between the ``lstat`` and the
    ``os.remove``. Closing that would need an unlink-this-inode primitive
    POSIX does not offer; what this removes is the whole class of cases where
    the swap is already visible — which is every case a refusal has just
    DETECTED, and the one the review reproduced.
    """
    try:
        present = os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if ((present.st_dev, present.st_ino)
            != (reserved.st_dev, reserved.st_ino)):
        return False
    try:
        os.remove(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True


def _discard_staged(handle, temp_path: str) -> bool:
    """Close the staging descriptor and drop its name, on any path that keeps
    nothing.

    THE INVARIANT (external review round 5): the staging NAME is unlinked only
    while it still refers to the inode this client reserved and wrote through
    — proved, by ``lstat`` of the name against ``fstat`` of the descriptor,
    never assumed.

    It used to be assumed, on the strength of "the entry is the one this client
    reserved". That premise is exactly what fails on the paths this function
    serves: ``stagedBytesChanged`` and ``stagingPathHijacked`` fire BECAUSE the
    name no longer means what it did, and the reviewer's repro moved an
    unrelated regular file onto the staging path mid-download — the refusal
    fired correctly and the cleanup then deleted the replacement, which for a
    file with no other link is the download client destroying somebody's data
    while declining to overwrite anything.

    The descriptor is closed first either way, so on the ordinary path the
    inode still goes away with its last link.

    Returns True when the staging entry was removed (or was already gone),
    False when a foreign entry now occupies the staging path and was left
    untouched — which every caller on an error path says out loud, via
    :func:`_foreign_staging_detail`.
    """
    try:
        reserved = os.fstat(handle.fileno())
    except (OSError, ValueError):
        # No descriptor left to prove identity with: refuse to guess, and
        # leave the name alone. A leftover partial is recoverable; a deleted
        # stranger is not.
        reserved = None
    try:
        handle.close()
    except OSError:
        pass
    if reserved is None:
        return False
    return _unlink_if_reserved(temp_path, reserved)


def _commit_no_replace(staged, temp_path: str, destination: str) -> None:
    """Move a VERIFIED download onto ``destination``, incapable of overwriting.

    ``os.link`` + ``os.remove``, not ``os.replace``. Replace clobbers, and the
    destination-exists check upstream runs BEFORE a download that may take
    minutes — so between the check and the move there is a window in which a
    second client, or the same one run twice, can create the file. ``link``
    raises ``FileExistsError`` in exactly that case, which lets the caller turn
    the race into the same refusal the up-front check gives instead of a silent
    overwrite of somebody's evidence.

    ``open(destination, "x")`` would reserve the name just as atomically, but
    it reserves an EMPTY file that then has to be filled by copying every byte
    a second time; ``link`` commits the bytes that are already on the disk and
    is a metadata operation. It is therefore the primary path — and the O_EXCL
    reservation is the fallback for the few filesystems without hardlinks
    (FAT/exFAT, some network mounts), where it is slower and just as unable to
    overwrite anything.

    RESIDUAL, on the fallback path only (third-round review, 2026-08-24): the
    O_EXCL reservation makes ``destination`` VISIBLE — empty, then partially
    written — for as long as the copy takes. Nothing can overwrite it and a
    failed copy removes it again, but a concurrent reader on such a filesystem
    can observe a short file under the final name. There is no way to close
    that window without a rename, and a rename is precisely the primitive that
    would clobber; the hardlink path (every filesystem this client actually
    runs on) has no window at all. A reader who must be certain has the outer
    digest to check, which is the same instrument this whole method exists for.

    ``staged`` is the OPEN descriptor the download wrote and verified through,
    and it is what makes the publish honest (external review, 2026-08-26).
    ``os.link`` can only take a NAME, so linking is still the one step where a
    swapped staging path could put a different inode under the destination —
    the fd's bytes verified, somebody else's bytes published. The link is
    therefore checked, not trusted: ``fstat`` of the descriptor against
    ``stat`` of what landed. They agree and the destination is exactly the
    inode that was verified; they disagree and the fresh link comes straight
    back out (unlinking a name this call created, never the file that owns
    it) as a ``stagingPathHijacked`` refusal. The destination side needs no
    such check — ``link`` cannot overwrite. The fallback path copies from
    ``staged`` itself, so there the published bytes are the verified inode's
    by construction.

    BOTH-OR-NEITHER (review round 10, finding 8, applied to all three mirrors
    of this primitive): ``destination`` is this call's reservation, and a
    commit that cannot FINISH must not leave it standing. Dropping the staging
    name is the last step; here it goes through ``_unlink_if_reserved``, which
    already reports a stranger on the name by RETURNING False rather than
    raising — deliberately, per the note at the call — so this mirror was
    never able to strand a landed destination the way its twins could. The
    guard is written anyway, and takes the destination back out if that last
    step raises at all (an interrupt is the only way left): three mirrors of
    one primitive hold one invariant, visibly, or the next reader has to
    re-derive which of them is the safe one.

    Raises ``FileExistsError`` when ``destination`` exists; leaves
    ``temp_path`` in place for the caller to clean up when it does.
    """
    reserved = os.fstat(staged.fileno())
    # The inode this call PUBLISHED under the destination name — the staged
    # one on the hardlink path, the freshly reserved one on the copy path.
    # The both-or-neither guard at the end removes the destination only while
    # it still names this, never a stranger that arrived afterwards.
    published_id = reserved
    try:
        os.link(temp_path, destination)
    except FileExistsError:
        raise
    except OSError:
        handle_fd = os.open(destination,
                            os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        # The inode THIS call reserved under the destination name, so the
        # cleanup below can prove it is removing its own reservation and not
        # something that arrived on the name afterwards
        # (:func:`_unlink_if_reserved`).
        landing_id = os.fstat(handle_fd)
        published_id = landing_id
        # From here the destination NAME exists, so every exit from this block
        # is accounted for in a `finally`: a copy that died half way (or an
        # `os.fdopen` that never handed the descriptor over) must not leave a
        # short file — or an empty one — wearing the destination's name. The
        # reservation comes back out unless the copy completed.
        landed = False
        try:
            try:
                landing = os.fdopen(handle_fd, "wb")
            except BaseException:
                os.close(handle_fd)
                raise
            # Read the staged bytes back through the descriptor that wrote
            # them, not through the staging name.
            staged.seek(0)
            with landing:
                shutil.copyfileobj(staged, landing)
            landed = True
        finally:
            if not landed:
                _unlink_if_reserved(destination, landing_id)
    else:
        # ``lstat``, not ``stat``: a symlink dropped onto the destination has
        # its own inode, so it can never pass for the verified one.
        published = os.lstat(destination)
        if ((published.st_dev, published.st_ino)
                != (reserved.st_dev, reserved.st_ino)):
            # Remove the link this call just made — proved to still BE that
            # entry, never merely named like it.
            _unlink_if_reserved(destination, published)
            raise RunnerRefusal(
                f"the staging path {temp_path} no longer names the file this "
                f"download verified — {destination} was not published",
                code="stagingPathHijacked",
                repair_action=(
                    "something replaced the staging path between the write "
                    "and the commit, so the name pointed at a different file "
                    "than the one whose digest matched. Nothing of this "
                    "download was kept and the destination was removed again. "
                    "Stage somewhere only this client can write — omit --temp "
                    "and it mints a unique staging file beside the "
                    "destination."),
                detail={"tempPath": temp_path, "destination": destination})
    # Dropping the staging NAME. It removes a directory entry, never content
    # reachable elsewhere — the bytes survive under the destination's link,
    # which is the point — but it removes that entry only while the name still
    # refers to the inode this call verified. The hardlink branch above has
    # just proved that (a swap there is the hijack refusal); the O_EXCL branch
    # never looked at ``temp_path`` at all, since it copies from the
    # descriptor, so a stranger sitting on the staging name would have been
    # deleted here on an otherwise SUCCESSFUL download. One helper, both
    # branches. A stranger is left in place: a leftover partial is
    # recoverable, somebody else's deleted file is not.
    try:
        _unlink_if_reserved(temp_path, reserved)
    except BaseException:
        # The destination is this call's reservation and the commit did not
        # finish: it comes back out (only while it still names the inode this
        # call published) before the failure propagates.
        _unlink_if_reserved(destination, published_id)
        raise
