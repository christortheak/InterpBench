"""Which of a run's evidence archives is its evidence.

A run directory can hold more than one evidence archive. The packager
writes ``<run>.evidence-bundle.tar.gz``. A repair that finds that archive
stale never replaces it: it publishes a corrected one beside it, as
``<run>.repaired-<n>.evidence-bundle.tar.gz``, and the run's record names
the corrected one (``api.jobs``, external review 2026-12-18, R3). A stage
that failed leaves ``<run>.partial.evidence-bundle.tar.gz``.

THE RULE, stated here and nowhere else in the engine:

    A run's evidence is its complete archive of the highest generation.
    The packager's own archive is generation 0, and ``repaired-<n>`` is
    generation n. Every complete archive of the same run and a lower
    generation is superseded: it stays on disk untouched, and is offered
    as the run's evidence nowhere. A partial archive is a failure's
    record: it is what the run has only where there is no complete
    archive, and it is neither superseded nor does it supersede.

    Whatever its generation, an archive is an archive of ``<run>``: the
    run's id never carries ``.repaired-<n>``.

A new archive always takes a generation above every one present
(:func:`next_archive_name`), so the highest is the newest and is the one
the record names.

AN ARCHIVE IN THE MAKING is none of these. Whoever creates an archive's
name in a run holds its marker, ``<archive>.publishing``, while it does:
the marker is created first, exclusively, and removed once the archive is
whole and synced (:func:`begin_publishing`, :func:`end_publishing`). By the
rule, an archive with its marker beside it is nobody's evidence, supersedes
nothing, and is superseded by nothing; its name is still taken. A file has
an archive's name before all its bytes are there in two cases: the
packager's own first write into a run, and a publication on a filesystem
that makes no hard links, where the name is created and the bytes copied
into it. Without the marker, such a file was the run's highest generation
for as long as a copy took, and for good after a process was killed in the
middle of one (a fourth review of the controller, 2026-12-19, D6).

What a publisher that was stopped left is settled by the next decision in
that directory (:func:`settle_interrupted`), by ONE RULE:

    A file under an archive's name is taken from under it only when its
    marker says the publisher created it AND the file has been read, at
    that moment, as cut short: it ends before the end of its stream
    (:func:`reads_cut_short`). It is not unlinked: it is moved to a
    scratch name, read there once more, and removed by a later pass that
    reads it as cut short again. What was moved never comes back under
    the name. A file that reads whole is kept, and its marker goes:
    whole is the compressed stream read to its end mark with its own
    check passing, and every member read. Anything else (a reading that
    failed, bytes that are no archive's, a stream that fails its check,
    a file nobody said they created) is not touched: the marker stays,
    the name stays nobody's evidence, and the next decision tries again.
    A name is given up (``<archive>.withdrawn``) only when nothing is
    under it, and a name that was given up is never taken by a publisher
    again.

A publisher that was taken for gone while it was still there can create
its file as its name is given up. Three things keep that file from being
anybody's evidence (an independent review, 2026-12-19): the publisher
looks at its marker once more after it has said it created the file and
before its first byte (:func:`created_by_publisher`); the settler looks
again once the name is given up, and settles what has come under it by
the same rule (:func:`_came_under`); and a publisher that ends without a
whole archive and finds its marker gone moves what it created to a
scratch name unless it reads whole (:func:`end_publishing`).

"Could not tell" always means keep and hide: never remove, and never
show. (Three rounds of review found one earlier mechanism after another
removing or exposing a file: a whole archive whose one reading failed, a
whole archive another writer had put under a marked name, a part-written
file put back under a name that was then given up; a third independent
review, 2026-12-19.) Neither a marker, nor the archive it marks, nor a
scratch file, nor a file that says a name was given up is shown in a
listing, and none is a file of the run.

A PARTIAL ARCHIVE is the one archive that is written again under its name,
when its run fails again. It holds no marker: it is written under a
scratch name beside it (``<archive>.<random>.writing``) and given its
name in one step, so the name always holds a whole archive or none.

Everything that picks an archive by its name follows this: the housekeeping
list of archives (``api.housekeeping``), a run's own file listing
(``catalog.list_runs``), and the app's two readers, which hold the same
rule in ``EvidenceArchiveName.swift``. All of them are held to one set of
cases, ``Tests/ExperimentKitTests/Fixtures/evidence-archives/``. A reader
that has the run's record needs none of it: the record names the archive.

Standard library only: the run listing imports this, and stays light.
"""
from __future__ import annotations

import errno
import gzip
import hashlib
import json
import math
import os
import re
import socket
import time
import uuid
import zlib
from typing import Iterable

SUFFIX = ".evidence-bundle.tar.gz"
#: What follows an archive's name in the name of its marker.
PUBLISHING = ".publishing"
#: How long a marker whose publisher cannot be asked after (another host,
#: or a process id that something else now has) is left alone. Longer than
#: any archive takes to write.
PUBLICATION_STALE_SECONDS = 6 * 3600.0
#: What follows an archive's name in the name of the file that says the
#: name was taken and given up: a publisher took it and was stopped, and
#: what it left was settled. No publisher takes that name again. While the
#: file is there it hides whatever is under the name (:func:`settled`),
#: and a settlement settles that (:func:`_came_under`): a whole archive is
#: kept, and this file goes.
WITHDRAWN = ".withdrawn"
#: What ends the name of a scratch file beside an archive
#: (``<archive>.<random>.writing``, :func:`scratch_for`): a PARTIAL archive
#: is written under one before it is given its name in one step, and a
#: part-written file is moved to one when it is set aside. Each writer has
#: its own, so two never write into one file.
WRITING = ".writing"
#: How long a marker that cannot be read is left alone. Its publisher
#: writes it in one step, right after creating it, so one that is still
#: unreadable after this is not being written by anyone.
UNREADABLE_MARKER_SECONDS = 300.0
_PARTIAL = ".partial"
#: ``repaired-1`` and up, written without a leading zero: exactly what
#: :func:`next_archive_name` writes, so no other name is read as one.
_REPAIRED = re.compile(r"^(?P<run>.+)\.repaired-(?P<generation>[1-9][0-9]*)$")


def evidence_archive_name(name: str) -> dict | None:
    """What an evidence archive's file name says: ``{"runId", "partial",
    "generation"}``. None for a name that is not an evidence archive's."""
    if not name.endswith(SUFFIX) or len(name) == len(SUFFIX):
        return None
    stem = name[:-len(SUFFIX)]
    if stem.endswith(_PARTIAL) and len(stem) > len(_PARTIAL):
        return {"runId": stem[:-len(_PARTIAL)], "partial": True,
                "generation": 0}
    repaired = _REPAIRED.match(stem)
    if repaired is not None:
        return {"runId": repaired.group("run"), "partial": False,
                "generation": int(repaired.group("generation"))}
    return {"runId": stem, "partial": False, "generation": 0}


def is_archive_file(name: str) -> bool:
    """Whether a file in a run directory is an evidence archive, or belongs
    to the publication of one: no such file is a file of the run, and none
    is a member of the run's archive."""
    return name.endswith(SUFFIX) or _beside(name)


def _is_scratch(name: str) -> bool:
    return name.endswith(WRITING) and (SUFFIX + ".") in name


def scratch_for(path: str) -> str:
    """A scratch name beside the archive ``path`` that is this caller's
    alone: no file of the run, and no archive by its name. What is left
    under one is removed by the sweep only when nobody has written to it
    for :data:`PUBLICATION_STALE_SECONDS` AND it reads as cut short."""
    return f"{path}.{uuid.uuid4().hex[:16]}{WRITING}"


def _beside(name: str) -> bool:
    """Whether ``name`` is a file kept beside an archive for its
    publication, and no archive itself."""
    return (name.endswith((SUFFIX + PUBLISHING, SUFFIX + WITHDRAWN))
            or _is_scratch(name))


def withdrawn(names: Iterable[str]) -> set[str]:
    """The archive names in one directory that were taken and given up:
    no publisher takes one again."""
    return {name[:-len(WITHDRAWN)] for name in names
            if name.endswith(SUFFIX + WITHDRAWN)}


def in_the_making(names: Iterable[str]) -> set[str]:
    """The archive names in one directory that have a marker beside them,
    whether or not a file is under the name yet."""
    return {name[:-len(PUBLISHING)] for name in names
            if name.endswith(SUFFIX + PUBLISHING)}


def settled(names: Iterable[str]) -> list[str]:
    """``names`` without the markers, the archives they mark, and what is
    under a name that was given up: what a listing shows, and what the
    rule chooses among.

    A name is given up only when nothing is under it, and no publisher
    takes it again. A file can still come under one: a publisher that
    was taken for gone while it was still there, and was then stopped,
    leaves what it wrote. A settlement keeps such a file where it reads
    as a whole archive, and the file that says the name was given up
    goes then (:func:`_came_under`). Until that has been read, and for
    good where the file can be neither kept nor moved, the file is
    hidden as a marked one is: by its name it would be the run's newest
    archive, with nothing verified of it."""
    names = list(names)
    hidden = in_the_making(names) | withdrawn(names)
    return [name for name in names if name not in hidden and not _beside(name)]


def _complete(names: Iterable[str], *, taken: bool = False
              ) -> list[tuple[int, str]]:
    """The complete archives among ``names``, by generation. ``taken``:
    with the ones in the making, whose names no other archive may have."""
    names = list(names)
    making = in_the_making(names)
    given_up = withdrawn(names)
    found = []
    for name in {*names, *making, *given_up} if taken else names:
        if (name in making or name in given_up) and not taken:
            continue
        said = evidence_archive_name(name)
        if said is not None and not said["partial"]:
            found.append((said["generation"], name))
    return sorted(found)


def run_evidence_archive(names: Iterable[str]) -> str | None:
    """Of the file names in ONE run directory, the archive that is the
    run's evidence, or None when it has none. See the rule above."""
    names = settled(names)
    complete = _complete(names)
    if complete:
        # The highest generation; of two with the same one (which the
        # publisher never makes), the first by name.
        highest = complete[-1][0]
        return min(name for generation, name in complete
                   if generation == highest)
    partial = sorted(name for name in names
                     if (evidence_archive_name(name) or {}).get("partial"))
    return partial[0] if partial else None


def superseded_evidence_archives(names: Iterable[str]) -> list[str]:
    """The complete archives in one directory that a later one OF THE SAME
    RUN supersedes, sorted by name. Archives of different runs that happen
    to share a directory say nothing about one another."""
    highest: dict[str, int] = {}
    complete = []
    for name in settled(names):
        said = evidence_archive_name(name)
        if said is None or said["partial"]:
            continue
        complete.append((name, said))
        highest[said["runId"]] = max(highest.get(said["runId"], 0),
                                     said["generation"])
    return sorted(name for name, said in complete
                  if said["generation"] < highest[said["runId"]])


def followed(names: Iterable[str], candidates) -> str | None:
    """Of the archives of one run that succeeded jobs' records name
    (``candidates``, later generation first;
    ``evidence_readiness.named_for_runs``), the one a listing of the
    directory holding ``names`` follows: the first that is a complete,
    settled archive there, and where none is, the first. Two records can
    name two archives of one run, and the later one's may be gone while
    the other's is on disk (a third independent review, 2026-12-19:
    nothing was offered then)."""
    candidates = list(candidates or [])
    if not candidates:
        return None
    there = {name for _generation, name in _complete(settled(names))}
    return next((name for name in candidates if name in there), candidates[0])


def chosen(names: Iterable[str], named: str | None = None
           ) -> tuple[str | None, list[str]]:
    """The archive in ONE run directory that is the run's evidence, and
    the complete archives there that are not, for a listing: by the rule
    above, unless a succeeded job's record names an archive of the run
    (``named``, a file name; :func:`followed`). Then that archive is the
    evidence, whatever its generation, and every other complete archive
    of the same run is set apart, a later generation included: the record
    is the decision, and the rule over names knows nothing of an archive
    that was altered before it could be adopted, or of an earlier one
    that was kept because the directory lost what was verified. Where the
    record's archive is not in the directory, no archive of that run is
    the evidence, a failure's partial archive included: another one would
    not be the one the record names. A partial archive is never among
    the ones set apart: by the rule it is neither superseded nor does it
    supersede, with a record as without one."""
    names = list(names)
    evidence = run_evidence_archive(names)
    superseded = superseded_evidence_archives(names)
    said = evidence_archive_name(named) if named else None
    if said is None or said["partial"]:
        return evidence, superseded
    complete = [name for _generation, name in _complete(settled(names))]
    others = [name for name in complete if name != named and (
        evidence_archive_name(name) or {}).get("runId") == said["runId"]]
    apart = sorted({*(name for name in superseded if (
        evidence_archive_name(name) or {}).get("runId") != said["runId"]),
        *others})
    if (named in complete or evidence is None
            or (evidence_archive_name(evidence) or {}).get("runId") == said["runId"]):
        evidence = named if named in complete else None
    return evidence, apart


def next_archive_name(run_id: str, names: Iterable[str]) -> str:
    """The name for a new complete archive of ``run_id`` in a directory
    that holds ``names``: the packager's own where there is no complete
    archive, else one generation above the highest there."""
    complete = _complete(names, taken=True)
    if not complete:
        return f"{run_id}{SUFFIX}"
    return f"{run_id}.repaired-{complete[-1][0] + 1}{SUFFIX}"


def _sync_directory(directory: str) -> None:
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass                     # not every filesystem syncs a directory
    finally:
        os.close(descriptor)


#: This process, for telling it from an earlier one that had its id.
_PROCESS = uuid.uuid4().hex
#: The publications this process has begun and not ended, by token. One
#: of its own markers whose publication is over (the step that removes
#: the marker raised) is not a publisher at work, and is settled like any
#: other that was stopped. (It never was while the process lived, and
#: every new publication of the run waited its full patience for it; a
#: third independent review, 2026-12-19.)
_PUBLISHING_HERE: set[str] = set()


def _this_host() -> str:
    """This machine, for telling a publisher here from one elsewhere. A
    digest, never the name: a marker is a file in a run's directory."""
    return hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()[:16]


def _sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def begin_publishing(path: str, **said) -> str:
    """Take the archive name ``path`` to create it: its marker is created,
    never replaced, and is on the disk before the name is. Returns the
    token to go on with. Raises ``FileExistsError`` where a marker is
    there (the name is another publisher's) or the name was taken before
    and given up (:data:`WITHDRAWN`): it is not used.

    ``sha256``: the digest of the archive, where it is whole before it is
    named. An interrupted publication is kept by it.

    A marker that cannot be written whole is removed again before this
    raises: it is this call's own, created a moment ago, and left behind
    it would hold the name with nothing a reader could settle it by (a
    second independent review, 2026-12-19: each failed attempt left an
    empty marker and took a generation)."""
    token = uuid.uuid4().hex
    # This process's own from BEFORE its marker can be seen: a settlement
    # in another thread, between the marker reaching the disk and this
    # returning, would otherwise read it as one this process had left
    # behind, and give the name up under a publisher that is alive (an
    # independent review of this change, 2026-12-19).
    _PUBLISHING_HERE.add(token)
    try:
        return _begin_publishing(path, token, said)
    except BaseException:
        _PUBLISHING_HERE.discard(token)
        raise


def _begin_publishing(path: str, token: str, said: dict) -> str:
    if os.path.lexists(path + WITHDRAWN):
        raise FileExistsError(path + WITHDRAWN)
    descriptor = os.open(path + PUBLISHING,
                         os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        try:
            handle = os.fdopen(descriptor, "w", encoding="utf-8")
        except BaseException:
            try:
                os.close(descriptor)
            except OSError:
                pass
            raise
        with handle:
            handle.write(json.dumps(
                {"archive": os.path.basename(path), "token": token,
                 "pid": os.getpid(), "process": _PROCESS, "host": _this_host(),
                 "startedAt": time.time(), **said}, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            os.remove(path + PUBLISHING)
        except OSError:
            pass
        raise
    _sync_directory(os.path.dirname(path))
    if os.path.lexists(path + WITHDRAWN):
        # The name was given up between the look above and the create: a
        # reader that settled the marker that was here may still be at
        # work on what it read, and must find no other publication's
        # marker under this name.
        try:
            os.remove(path + PUBLISHING)
        except OSError:
            pass
        raise FileExistsError(path + WITHDRAWN)
    return token


_WHOLE, _CUT_SHORT, _NEITHER = "whole", "cut short", "neither"


def _stream_reads(path: str) -> str:
    """How the file at ``path`` READS, now, as a compressed stream:

    * ``_WHOLE``: to its end mark, with the stream's own check and length
      passing (zero bytes after the end, which tar leaves, are padding).
    * ``_CUT_SHORT``: it holds nothing, or the stream stops before its
      end mark; or it is the one byte every such stream starts with.
    * ``_NEITHER``: anything else. Bytes that are no such stream, and a
      stream that fails its check (its last eight bytes are the check and
      the length: with them damaged every member still reads, and the
      stream does not stop early). It cannot be told what such a file is.

    A reading that fails raises ``OSError``: nothing was learned."""
    size = os.path.getsize(path)
    if size == 0:
        return _CUT_SHORT
    if size == 1:
        with open(path, "rb") as handle:
            if handle.read(2) == b"\x1f":
                return _CUT_SHORT
    try:
        with gzip.open(path, "rb") as stream:
            while stream.read(1024 * 1024):
                pass
    except EOFError:
        return _CUT_SHORT
    except (gzip.BadGzipFile, zlib.error):
        return _NEITHER
    return _WHOLE


def reads_cut_short(path: str) -> bool:
    """Whether the file at ``path`` has been READ, now, as an archive
    that ends before its end (:func:`_stream_reads`). True only for that.
    False for a stream that reads to its end, for one that fails its
    check, and for bytes that are no such stream at all: none of them is
    known to be cut short. A reading that fails raises ``OSError``."""
    return _stream_reads(path) == _CUT_SHORT


def stream_reads_whole(path: str) -> bool:
    """Whether the compressed stream at ``path`` has been READ, now, to
    its end mark with its check passing. A stream that fails its check
    is not whole, and is not cut short either: it cannot be told (an
    independent review, 2026-12-19: with the last bytes zeroed it read as
    whole, and was released and reused as a run's evidence under a digest
    that was not its publisher's). Raises ``OSError`` as above."""
    return _stream_reads(path) == _WHOLE


def _say(path: str, token: str, **said) -> bool:
    """Add a line to the marker of ``path`` that carries ``token``.
    Appended to the file that is there and never to a new one: a marker
    that has gone is not made again by a line meant for it."""
    try:
        descriptor = os.open(path + PUBLISHING, os.O_WRONLY | os.O_APPEND)
    except FileNotFoundError:
        return False
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(said, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return True


def created_by_publisher(path: str, token: str) -> None:
    """Record that the publisher holding ``token`` has itself created the
    file at ``path``, exclusively: from here on the file is its own to
    remove, by itself or by whoever settles for it. Written after the
    create, so a file that was already there is never claimed.

    The marker is then looked at ONCE MORE, and this raises ``OSError``
    where it is no longer at the path: a reader that took this publisher
    for gone may have given the name up between the line above and here
    (the line is then in the file that says so), and a publisher that
    wrote on would leave part of an archive under a name with no marker
    (an independent review, 2026-12-19). The caller writes its first byte
    only after this returns."""
    _say_as_owner(path, token, created=token)
    for attempt in range(4):
        state, marker = _marker_as_read(path)
        if state != "unreadable":
            break
        time.sleep(0.05 * (attempt + 1))
    if state != "read" or marker.get("token") != token:
        raise OSError(
            f"the marker of {path} went as its publication said it had "
            "created the file (a reader settled it as interrupted): "
            "nothing is written under the name without it. Publish or "
            "package the run again")


def _say_as_owner(path: str, token: str, **said) -> None:
    """Add a line to this publication's own marker, or raise ``OSError``:
    the caller acts on the line being there (it writes under the name
    only once it has said the file is its own), so a line that could not
    be added is never passed over without a word. (A marker that could
    not be read for one moment used to end this silently: the copy went
    on, and after a kill its part-written file was nobody's to remove; a
    second independent review, 2026-12-19.)"""
    for attempt in range(4):
        state, marker = _marker_as_read(path)
        if state != "unreadable":
            break
        time.sleep(0.05 * (attempt + 1))
    if state != "read" or marker.get("token") != token:
        raise OSError(
            f"the marker of {path} "
            + ("is gone" if state == "missing" else
               "cannot be read" if state == "unreadable" else
               "is another publication's")
            + ": nothing is written under the name without it")
    if not _say(path, token, **said):
        raise OSError(f"the marker of {path} is gone: nothing is written "
                      "under the name without it")


def whole_by_publisher(path: str, token: str, sha256: str) -> None:
    """Record that the archive at ``path`` is whole, under ``sha256``, for
    a publisher that could not know its digest before it wrote it (the
    packager, which writes in place). One stopped after this and before
    its marker went leaves an archive that is kept, by that digest."""
    _say_as_owner(path, token, whole=token, sha256=sha256)


def _marker_as_read(path: str) -> tuple[str, dict | None]:
    return _marker_file_as_read(path + PUBLISHING)


def _marker_file_as_read(marker: str) -> tuple[str, dict | None]:
    """A marker as it reads: ``("missing", None)`` where there is none,
    ``("unreadable", None)`` where its first line is not there, not whole,
    or says nothing a publisher is known by, and ``("read", said)``: what
    its publisher said first, with what was said after under the same
    token. ``created``: the publisher created the file. ``sha256``: also
    the digest the publisher gave once the archive was whole."""
    try:
        with open(marker, encoding="utf-8", errors="replace") as handle:
            lines = handle.read().split("\n")
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "unreadable", None
    try:
        said = json.loads(lines[0])
    except (ValueError, RecursionError):
        return "unreadable", None
    if not isinstance(said, dict) or not said:
        return "unreadable", None
    for key in ("created", "whole"):
        said.pop(key, None)
    said.pop("aside", None)
    token = said.get("token")
    if not isinstance(token, str) or not token:
        return "unreadable", None
    # Every field as a publisher writes it, or the marker says nothing
    # that can be gone by: a process id no machine has and a start no
    # clock gives raised out of every decision in the run, and a start
    # that is not a number never grew old (a second independent review,
    # 2026-12-19). Such a marker is settled as one nobody can read.
    pid, started = said.get("pid"), said.get("startedAt")
    if pid is not None and (isinstance(pid, bool) or not isinstance(pid, int)
                            or not 0 < pid < 2 ** 31):
        return "unreadable", None
    if started is not None:
        try:
            fine = (not isinstance(started, bool)
                    and isinstance(started, (int, float))
                    and math.isfinite(float(started)))
        except OverflowError:
            fine = False
        if not fine:
            return "unreadable", None
    if not isinstance(said.get("host", ""), str):
        return "unreadable", None
    asides = 0
    for line in lines[1:]:
        try:
            more = json.loads(line)
        except (ValueError, RecursionError):
            continue             # a line that was cut short says nothing
        if not isinstance(more, dict):
            continue
        if more.get("created") == token and token:
            said["created"] = True
        if more.get("whole") == token and token and more.get("sha256"):
            said["sha256"] = more["sha256"]
        if more.get("aside") == token and token:
            asides += 1
        if more.get("back") == token and token:
            asides -= 1
    if asides > 0:
        # A settlement has taken the file its publisher created from
        # under the name (:func:`_set_aside`): the claim was for that
        # file, and is used. Whatever is under the name from here on is
        # not said to be the publisher's. (A move that failed says so in
        # a line of its own, and the claim is good again.) How many are
        # taking it: more than one where two settlers met.
        said["aside"] = asides
        said.pop("created", None)
    return "read", said


def _marker(path: str) -> dict | None:
    """What a marker's publisher said, or None where no marker can be
    read (:func:`_marker_as_read` tells a missing one from one that
    cannot be)."""
    return _marker_as_read(path)[1]


def end_publishing(path: str, token: str, *, whole: bool,
                   created: bool = False, reads_whole=None) -> bool:
    """The publication ``token`` began is over, and its marker goes.
    ``whole``: every byte of the archive is written and synced, and the
    name is an archive from here on. Otherwise a file this publication
    created itself goes first (``created``: the caller's own exclusive
    create succeeded; or the marker says so), so the name is never left
    with part of an archive and no marker; a file it did not create is not
    touched. Only this publication's own marker is removed. Returns
    whether the marker was this publication's own to the end and went:
    False means a reader settled it as interrupted while the publication
    went on, and the caller looks at what is under the name before it
    says an archive is there. In that case a publication that is not
    whole moves what it created to a scratch name unless it READS as a
    whole archive (``reads_whole``, as for :func:`settle_interrupted`;
    without one, the compressed stream alone is read): nothing is
    unlinked. False also where the marker is this publication's own, a
    settlement recorded in it that it was taking the file, and the
    publication is not whole: it then touches nothing under the name,
    and leaves its marker over whatever is there.

    A marker that cannot be read at this moment is read again, and is
    then taken for this publication's own all the same: it created that
    file exclusively, and no other marker is made under a name while one
    is there."""
    try:
        return _end_publishing(path, token, whole, created, reads_whole)
    finally:
        # Over, however that went, and not before: a settlement in
        # another thread, between this publication's last step and the
        # removal of its marker, must still read it as one that is going
        # on. A marker this leaves behind (its removal failed) is no
        # publisher at work from here, and the next settlement deals
        # with it.
        _PUBLISHING_HERE.discard(token)


def _end_publishing(path: str, token: str, whole: bool, created: bool,
                    reads_whole=None) -> bool:
    for attempt in range(4):
        state, said = _marker_as_read(path)
        if state != "unreadable":
            break
        time.sleep(0.05 * (attempt + 1))
    directory = os.path.dirname(path)
    if state == "missing" or (said is not None and said.get("token") != token):
        if created and not whole:
            # The marker was settled under a publisher that was still
            # there. The file it created exclusively is its own, and it
            # knows the file is not whole: empty, cut short, or a stream
            # it closed over an archive that was cut (a packager that met
            # a full disk), which reads neither as whole nor as cut short
            # and which no settlement would ever move. It is moved to a
            # scratch name, never left as the run's highest generation
            # and never unlinked here. What is under the name is READ
            # first: a file that reads as a whole archive is not this
            # publication's part-written one, and stays.
            try:
                if os.path.isfile(path) and not (
                        reads_whole(path) if reads_whole is not None
                        else stream_reads_whole(path)):
                    os.rename(path, scratch_for(path))
                    _sync_directory(directory)
            except OSError:
                pass
        return False
    if not whole and (said or {}).get("aside"):
        # A settlement recorded that it was taking this publication's
        # file. It may have moved it, and what is under the name now is
        # another writer's (a second independent review, 2026-12-19: that
        # writer's whole archive was unlinked here); or it was stopped
        # before the move, and the file is this publication's own
        # part-written one. The publication cannot tell which, so it
        # touches NOTHING under the name, and where a file is there its
        # marker stays: the file is nobody's evidence, and the next
        # settlement keeps it if it reads as whole and says to look at
        # it if it does not. (Removing the marker left a part-written file as the
        # run's highest generation, and moving the file moved another
        # writer's: a third and a fourth review, the same day.)
        if os.path.lexists(path):
            return False
    elif not whole and (created or (said or {}).get("created")):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    _sync_directory(directory)
    try:
        os.remove(path + PUBLISHING)
    except FileNotFoundError:
        pass
    _sync_directory(directory)
    return True


def _publisher_is_gone(said: dict, *, now: float) -> bool:
    started = said.get("startedAt")
    stale = (not isinstance(started, (int, float))
             or now - float(started) > PUBLICATION_STALE_SECONDS)
    pid = said.get("pid")
    if said.get("host") != _this_host() or not isinstance(pid, int):
        return stale
    if pid == os.getpid():
        # This process, unless an earlier one had the same id: gone when
        # it is no publication this process still has open, and, like any
        # other, when it is older than any archive takes to write.
        return (said.get("process") != _PROCESS
                or said.get("token") not in _PUBLISHING_HERE or stale)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        pass                       # there, and another user's
    return stale


def _publisher_is_here(said: dict) -> bool:
    """Whether the publisher of a marker is KNOWN to be alive: it is on
    this machine, and its process is there. One on another machine may be,
    and nothing here can say."""
    pid = said.get("pid")
    if said.get("host") != _this_host() or not isinstance(pid, int) \
            or isinstance(pid, bool):
        return False
    if pid == os.getpid():
        return (said.get("process") == _PROCESS
                and said.get("token") in _PUBLISHING_HERE)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass                       # there, and another user's
    return True


def being_published(directory: str, *, below: str | None = None,
                    here: bool | None = None) -> list[str]:
    """The archive names in ``directory`` that a publisher which is still
    there holds a marker for (:func:`settle_interrupted` settles the
    others). ``below``: only the names of the same run with a lower
    generation than this archive name. ``here``: True for only those
    whose publisher is known to be alive on this machine, False for only
    those of which nothing here can say (another machine's)."""
    limit = evidence_archive_name(below) if below else None
    now, found = time.time(), []
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return found
    for name in names:
        if not name.endswith(SUFFIX + PUBLISHING):
            continue
        archive = name[:-len(PUBLISHING)]
        if limit is not None:
            said = evidence_archive_name(archive)
            if (said is None or said["partial"] or said["runId"] != limit["runId"]
                    or said["generation"] >= limit["generation"]):
                continue
        marker = _marker(os.path.join(directory, archive))
        if marker is None or _publisher_is_gone(marker, now=now):
            continue
        if here is None or here == _publisher_is_here(marker):
            found.append(archive)
    return found


def _take_marker(path: str, token: str | None, destination: str) -> bool:
    """Move the marker of ``path`` that carries ``token`` (None: the one
    nobody can read) to ``destination``, in one step. False where that
    marker is not the one at the path: another reader settled it, or its
    owner ended its publication and another has taken the name since.

    The marker is read again right before the step, and what was moved is
    read after it: a marker that turns out to be another publication's is
    put back at once. A reader that read a marker, was slow, and came back
    to the path therefore never takes the marker of a publication it did
    not read (a second independent review, 2026-12-19: a marker was
    removed by its path, and a slow reader removed the marker of the
    publication that had taken the released name; and the first repair of
    that still moved whatever marker was at the path)."""
    def is_the_one(marker: str) -> bool:
        state, said = _marker_file_as_read(marker)
        if token is None:
            return state == "unreadable"
        return state == "read" and said.get("token") == token

    if not is_the_one(path + PUBLISHING):
        return False
    try:
        os.rename(path + PUBLISHING, destination)
    except FileNotFoundError:
        return False
    if is_the_one(destination):
        return True
    # Another publication's: it is given back its marker, replacing
    # nothing.
    try:
        os.link(destination, path + PUBLISHING)
        os.remove(destination)
    except FileExistsError:
        os.remove(destination)
    except OSError:
        if not os.path.lexists(path + PUBLISHING):
            os.rename(destination, path + PUBLISHING)
    _sync_directory(os.path.dirname(path))
    return False


def _withdraw(path: str, token: str | None) -> bool:
    """Give up the name ``path``: the marker that carries ``token``
    becomes the file that says the name was taken and is not taken again
    (:func:`_take_marker`). No publisher takes a name that has been given
    up, so a reader that settles late finds nothing here to act on."""
    if not _take_marker(path, token, path + WITHDRAWN):
        return False
    _sync_directory(os.path.dirname(path))
    return True


def _release(path: str, token: str | None) -> bool:
    """The marker that carries ``token`` goes, and the name is whatever
    is under it (:func:`_take_marker`): for an archive that is whole."""
    scratch = scratch_for(path)
    if not _take_marker(path, token, scratch):
        return False
    try:
        os.remove(scratch)
    except FileNotFoundError:
        pass                 # a sweep read it as a marker, and removed it
    _sync_directory(os.path.dirname(path))
    return True


def _set_aside(path: str, token: str | None,
               marker: str = PUBLISHING) -> tuple[str, str | None]:
    """Move the file at ``path``, which was just read as cut short, to a
    scratch name of this caller's own, and read it THERE: what is read is
    what was moved, so a file another writer puts under the name between
    the reading and the move is never taken for the cut-short one.
    Nothing is unlinked, and what was moved NEVER comes back under the
    name: a second settlement may have given the name up meanwhile, and a
    file put back would then be the run's evidence by its name with no
    marker beside it (a second independent review, 2026-12-19, which
    found exactly that; the putting back is gone, and with it every
    window it had to be reasoned about). Returns where the file is:

    * ``("not", None)``: it was not moved (the marker is no longer this
      reader's, or the file had gone). ``marker``: what follows the
      archive's name in the name of the file that is read for that
      (:data:`WITHDRAWN` for a file that came under a name as it was
      given up).
    * ``("aside", scratch)``: it read as cut short at the scratch name.
    * ``("left", scratch)``: it did not (other bytes than were read under
      the name, or the reading failed). It stays under the scratch name,
      as it is, where it is nobody's evidence and where no sweep removes
      a file it has not just read as cut short.

    The file's time of last writing is set to now BEFORE it is moved: a
    scratch file is left for six hours from its last writing, a rename
    keeps that time, and a sweep by another reader would otherwise find a
    day-old scratch file the moment it appeared."""
    state, said = _marker_file_as_read(path + marker)
    if state != "read" or said.get("token") != token or not said.get("created"):
        return "not", None
    # The publisher's claim is for ONE file, and it is used here, BEFORE
    # the move: a file that another writer puts under this name later is
    # not the publisher's, and no settlement moves it on this claim (an
    # independent review, 2026-12-19: a copy in progress under a name
    # that had been given up was moved in the middle). Written first, so
    # that a line that does not land (a full disk, a settlement that is
    # stopped, a marker another reader has just taken) leaves the file
    # where it is, to be settled again, and never leaves the claim good
    # for a second file (a second review, the same day: it was written
    # after the move, and did). The line starts on a line of its own: one
    # that was cut short before it says nothing, and is not joined to it.
    def say(word: str) -> None:
        line = memoryview(("\n" + json.dumps({word: token}) + "\n").encode("utf-8"))
        descriptor = os.open(path + marker, os.O_WRONLY | os.O_APPEND)
        try:
            while line:
                # A write may take part of what it is given and say so (a
                # disk that fills): the rest is written, or it raises.
                took = os.write(descriptor, line)
                if took <= 0:
                    raise OSError(errno.EIO, "nothing was written", path + marker)
                line = line[took:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    try:
        say("aside")
    except OSError:
        return "not", None
    # Read again: the line is there, and it is the only one. Two settlers
    # that both read the claim as good both write theirs; the one that
    # moved first may be done, and what is under the name now may be
    # another writer's (a third independent review, 2026-12-19: its whole
    # archive was moved). Whoever finds more than its own line takes its
    # own back and moves nothing. Two that back out of each other's way
    # leave the claim good, and it is settled at the next decision.
    state, said = _marker_file_as_read(path + marker)
    if state != "read" or said.get("token") != token or said.get("aside") != 1:
        if state == "read" and said.get("token") == token and (
                said.get("aside") or 0) > 1:
            try:
                say("back")
            except OSError:
                pass
        return "not", None
    scratch = scratch_for(path)
    try:
        if os.utime in os.supports_follow_symlinks:
            os.utime(path, follow_symlinks=False)
        else:
            os.utime(path)
        os.rename(path, scratch)
    except FileNotFoundError:
        return "not", None
    except OSError:
        # The file is where it was: the claim is good again, where that
        # can be said. Where it cannot, the file stays under its marker.
        try:
            say("back")
        except OSError:
            pass
        raise
    try:
        cut_short = reads_cut_short(scratch)
    except OSError:
        cut_short = False
    _sync_directory(os.path.dirname(path))
    return ("aside" if cut_short else "left"), scratch


_UNTOUCHED = ("Nothing was touched: it is still nobody's evidence, and it "
              "is tried again")
_LOOK = ("Nothing was touched. It stays hidden for as long as the file that "
         "says the name was given up is beside it, and is nobody's evidence: "
         "look at it. It is tried again at the next decision")


def _came_under(path: str, digest_of, reads_whole,
                aside: set | None = None) -> tuple[bool, str] | None:
    """Settle what is under a name that was GIVEN UP, by the one rule.
    None where nothing is. A name is given up only when nothing is under
    it, and no publisher takes it again; but a publisher that was taken
    for gone while it was still there can have created its file between
    the look and the giving up, and have written into it: a part-written
    file under a name with no marker, for good (an independent review,
    2026-12-19). So the settler looks again once the name is given up,
    and every later settlement looks while the file that says so is
    there. That file is the marker as it was, with the line its publisher
    added when it created the file.

    * A file with the digest the marker gave, or one that reads as a
      whole archive: kept as it is. The name holds an archive after all,
      and the file that said it was given up goes.
    * A file that was read as cut short, which the marker's publisher
      said it created: moved to a scratch name (:func:`_set_aside`).
    * Anything else is not touched, by the rule. It stays hidden, as
      everything under a given-up name is (:func:`settled`): the log
      says to look at it, and it is tried again.

    Returns whether it is settled, and what was done or why nothing could
    be. Raises ``OSError`` where a reading failed."""
    if not os.path.lexists(path):
        return None
    if not os.path.isfile(path):
        if not os.path.lexists(path):
            return None
        return False, "what came under the name is no file. " + _LOOK
    state, said = _marker_file_as_read(path + WITHDRAWN)
    said = said if state == "read" else {}
    digest = said.get("sha256")
    try:
        whole = bool(digest) and digest_of(path) == digest
        reading = None
        if not whole:
            reading = _stream_reads(path)
            whole = (reading == _WHOLE and reads_whole is not None
                     and bool(reads_whole(path)))
    except FileNotFoundError:
        return None              # its publisher moved it itself meanwhile
    if whole:
        try:
            os.remove(path + WITHDRAWN)
        except FileNotFoundError:
            pass
        _sync_directory(os.path.dirname(path))
        return True, ("a whole archive came under the name (its publisher "
                      "was still there, and finished): it is kept as it is, "
                      "and the name is its own. Nothing was touched")
    if reading != _CUT_SHORT:
        return False, ("a file came under the name, and it cannot be told "
                       "whether it is whole or cut short (it does not read "
                       "as an archive, and does not end before its end). "
                       + _LOOK)
    if not said.get("created"):
        return False, ("a file came under the name that ends before its "
                       "end, and " + (
                           "the claim of the publisher that had the name "
                           "is used (a settlement recorded that it was "
                           "taking the file that publisher created)"
                           if said.get("aside") else
                           "the publisher that had the name never said it "
                           "created it")
                       + ": it cannot be told whose it is, and it is not "
                       "moved. " + _LOOK)
    where, scratch = _set_aside(path, said.get("token"), WITHDRAWN)
    if where == "not":
        return False, ("a file came under the name and read as cut short, "
                       "and was not moved: it had gone, the name is no "
                       "longer given up, or it could not be recorded that "
                       "the file is being taken. It is tried again")
    if aside is not None:
        aside.add(os.path.basename(scratch))
    return True, (
        "a file its publisher created came under the name, and read as cut "
        f"short: it was moved to {os.path.basename(scratch)}, and nothing "
        "was removed. " + (
            "It read as cut short there too, and goes once nobody has "
            "written to it for six hours and it still reads so"
            if where == "aside" else
            "It did not read as cut short there (its publisher may have "
            "written on, or the reading failed), so it is left there as it "
            "is, where it is nobody's evidence: look at it"))


def whole_after_all(path: str, digest_of, reads_whole) -> None:
    """For a publisher that has just finished a WHOLE archive at ``path``
    and found its marker gone (:func:`end_publishing` returned False): a
    reader took it for stopped and gave the name up while it was still
    writing. The file that says so hides what is under the name, so the
    archive the publisher is about to answer with would be offered
    nowhere, and a listing that follows a record of it would say it is
    not there, until some later decision settled the name (an
    independent review, 2026-12-19). The publisher settles its own name
    here, by the rule every settlement goes by (:func:`_came_under`): a
    file with the digest the marker gave, or one that reads as a whole
    archive, is kept, and the file that hid it goes. Anything else is
    left for the next settlement, and so is a reading that fails."""
    try:
        _came_under(path, digest_of, reads_whole)
    except OSError:
        pass


def _settle_one(path: str, token: str | None, created: bool,
                digest: str | None, digest_of, reads_whole,
                aside: set | None = None, *,
                taken: bool = False) -> tuple[bool, str] | None:
    """Settle one marker whose publisher is gone, by the rule at the top
    of this module. ``taken``: the marker says a settlement was taking
    the file its publisher created (the claim is used). Returns whether
    the marker went, and what was done or
    why nothing could be; None where another reader settled it first.
    Raises ``OSError`` where a reading failed: nothing was learned, and
    nothing is done."""
    if not os.path.lexists(path):
        if not _withdraw(path, token):
            return None
        given_up = ("nothing was under the name, which is given up and not "
                    "used again")
        # Looked at AGAIN, now that the name is given up: a publisher
        # that was still there may have created its file since the look
        # above (:func:`_came_under`).
        try:
            came = _came_under(path, digest_of, reads_whole, aside)
        except OSError as exc:
            if aside is not None:
                aside.add(os.path.basename(path) + WITHDRAWN)
            return True, (f"{given_up}. A file came under it meanwhile and "
                          f"could not be read ({type(exc).__name__}: {exc}): "
                          + _LOOK)
        if came is None:
            return True, f"{given_up}; no file was touched"
        if not came[0] and aside is not None:
            aside.add(os.path.basename(path) + WITHDRAWN)
        return True, f"{given_up}. Meanwhile {came[1]}"
    if not os.path.isfile(path):
        return False, "what is under the name is no file. " + _UNTOUCHED
    if digest and digest_of(path) == digest:
        if not _release(path, token):
            return None
        return True, ("the archive was whole, by the digest its marker "
                      "gives, and is kept")
    # Read to the end of its stream first: the reader of an archive
    # stops at the archive's own end and never reads the stream's end
    # mark, so a file that lacks its last bytes reads as an archive. A
    # file that reads cut short is never whole.
    reading = _stream_reads(path)
    cut_short = reading == _CUT_SHORT
    if reading == _WHOLE and reads_whole is not None and reads_whole(path):
        if not _release(path, token):
            return None
        return True, ("the file under the name reads as a whole archive, "
                      "start to end, and is kept as it is. Nothing was "
                      "touched")
    if not cut_short:
        return False, ("it cannot be told whether the file under the name "
                       "is whole or cut short (it does not read as an "
                       "archive, or its compressed stream fails its own "
                       "check, and it does not end before its end). "
                       + ("A settlement recorded that it was taking the "
                          "file its publisher created, so no settlement "
                          "moves what is here now: it stays hidden under "
                          "its marker, so look at it. " if taken else "")
                       + _UNTOUCHED)
    if not created and taken:
        return False, ("the file under the name ends before its end, and a "
                       "settlement recorded that it was taking the file "
                       "its publisher created without moving it (it was "
                       "stopped, or the move failed and that could not be "
                       "recorded): it cannot be told whether this is that "
                       "file, and it is not moved. It stays hidden under "
                       "its marker, so look at it. " + _UNTOUCHED)
    if not created:
        return False, ("the file under the name ends before its end, and "
                       "its publisher never said it created it: it cannot "
                       "be told whose it is, and it is not moved. "
                       + _UNTOUCHED)
    where, scratch = _set_aside(path, token)
    if where == "not":
        return False, ("the file under the name read as cut short, and was "
                       "not moved: the marker is not this reader's to "
                       "settle any more, the file had gone, or it could "
                       "not be recorded that the file is being taken. It "
                       "is tried again")
    if aside is not None:
        aside.add(os.path.basename(scratch))
    moved = (f"what was under the name was moved to "
             f"{os.path.basename(scratch)}, and nothing was removed")
    if where == "left":
        return False, (f"{moved}. It did not read as cut short there (it is "
                       "other bytes than were read under the name, or the "
                       "reading failed), so it is left there as it is, "
                       "where it is nobody's evidence: look at it. It is "
                       "removed only if a later pass reads it as cut short, "
                       "six hours from now or later. The marker stays, and "
                       "what is under the archive's name is settled at the "
                       "next decision")
    try:
        withdrawn = _withdraw(path, token)
    except OSError as exc:
        return False, (f"{moved}; the name could not be given up "
                       f"({type(exc).__name__}: {exc}), and that is tried "
                       "again")
    if not withdrawn:
        return False, (f"{moved}; another reader settled the marker "
                       "meanwhile")
    return True, (f"{moved}: it read as cut short there too. Its name is "
                  "given up and not used again, and no archive was "
                  "replaced. The file goes once nobody has written to it "
                  "for six hours and it still reads as cut short")


#: What a settlement in this process last SAID of a marker it could not
#: settle, by the marker's path: the marker and the file under its name as
#: they were (:func:`_as_it_is`), and the line. While neither has changed
#: and the line would be the same, the log does not say it again (every
#: decision said it twice, for good; an independent review, 2026-12-19).
#: Only the saying is kept from: the file is read again at every
#: decision, because a reading that found nothing to go by may have
#: failed, and the next one keeps a whole archive.
_SAID: dict[str, tuple] = {}
#: The scratch files a sweep in this process read and did not remove, as
#: they were then: a whole archive kept under a scratch name is not read
#: in full by every decision for as long as it is there.
_KEPT_SCRATCH: dict[str, tuple] = {}


def _as_it_is(*paths: str) -> tuple:
    """What tells a file from the one that was read: where it is, its
    size, and when it was last written or renamed. None for none."""
    found = []
    for path in paths:
        try:
            status = os.lstat(path)
        except OSError:
            found.append(None)
        else:
            found.append((status.st_ino, status.st_size, status.st_mtime_ns,
                          status.st_ctime_ns))
    return tuple(found)


def _remember(kept: dict, key: str, value) -> None:
    if len(kept) > 4096:
        kept.clear()             # then each is read or said once more
    kept[key] = value


def _settle_and_say(marker: str, path: str, settle, log) -> bool | None:
    """Run ``settle`` for the marker file ``marker`` of ``path`` and say
    in ``log`` what was done: once, where the marker stays, for as long
    as neither it nor the file changes (:data:`_SAID`). Returns whether
    the marker went; None where another reader settled it, or the
    reading failed."""
    before = _as_it_is(marker, path)

    def say_once(line: str) -> None:
        said = (before, line)
        if _as_it_is(marker, path) != before:
            _SAID.pop(marker, None)       # it changed meanwhile: said now,
        elif _SAID.get(marker) == said:   # and again when it is next read
            return
        else:
            _remember(_SAID, marker, said)
        if log is not None:
            log(line)
    try:
        settled_now = settle()
    except OSError as exc:
        say_once(f"an interrupted publication of {path} could not be "
                 f"settled ({type(exc).__name__}: {exc}): nothing was "
                 "removed, and it is tried again")
        return None
    if settled_now is None:
        _SAID.pop(marker, None)
        return None                           # another reader settled it
    went, did = settled_now
    line = f"a publication of {path} was interrupted: {did}"
    if went:
        _SAID.pop(marker, None)
        if log is not None:
            log(line)
    else:
        say_once(line)
    return went


def settle_interrupted(directory: str, *, digest_of=None, log=None,
                       reads_whole=None) -> list[str]:
    """Settle the publications in ``directory`` whose publisher is gone (a
    process that has ended on this host, or a publication this process
    has ended or never will; elsewhere, where the process id is in use,
    and for any marker at all, one older than
    :data:`PUBLICATION_STALE_SECONDS`), and the markers nobody has been
    able to read for :data:`UNREADABLE_MARKER_SECONDS`. One that is still
    being published is left alone. Returns the archive names whose marker
    went.

    By the one rule (the top of this module), for what is under the name:

    * Nothing: the name is given up (:data:`WITHDRAWN`).
    * A file with the digest its marker gives, or one that READS as a
      whole archive, start to end (``reads_whole``): it is kept, and the
      marker goes. A whole archive is never hidden for good, whoever
      wrote it.
    * A file that was read as cut short (:func:`reads_cut_short`), under
      a marker that says its publisher created it: it is set aside under
      a scratch name, read there again, and the name is given up. It is
      not unlinked here.
    * Anything else: nothing is touched and the marker stays. A reading
      that failed; bytes that are no archive's; a stream that fails its
      own check; a file, cut short or empty, whose publisher never said
      it created it (a writer that knows nothing of markers may have it
      open). The name stays nobody's evidence, the log says why, and the
      next decision tries again: it reads the file again, and while
      neither the marker nor the file changes it does not say it again
      (:data:`_SAID`).

    What has come under a name that was given up is settled the same way
    (:func:`_came_under`).

    ``digest_of``: the SHA-256 of a file, by its path. ``reads_whole``:
    whether the file at a path reads as a whole archive; where none is
    given, no file is kept on that ground, and such a file stays
    marked."""
    digest_of = digest_of or _sha256_of
    now, done = time.time(), []
    aside: set[str] = set()
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return done
    for name in names:
        if not name.endswith(SUFFIX + PUBLISHING):
            continue
        path = os.path.join(directory, name[:-len(PUBLISHING)])
        state, said = _marker_as_read(path)
        if state == "missing":
            continue
        if state == "unreadable":
            try:
                if (now - os.path.getmtime(path + PUBLISHING)
                        < UNREADABLE_MARKER_SECONDS):
                    continue
            except OSError:
                continue
            # Nobody is writing it, and it says nothing: not who took
            # the name, and not that anything under it is theirs.
            said = {}
        elif not _publisher_is_gone(said, now=now):
            continue
        if _settle_and_say(
                path + PUBLISHING, path, lambda: _settle_one(
                    path, said.get("token"), bool(said.get("created")),
                    said.get("sha256"), digest_of, reads_whole, aside,
                    taken=bool(said.get("aside"))),
                log):
            done.append(os.path.basename(path))
    for name in names:
        # The names that were given up before this settlement, under
        # which a file has come since.
        if not name.endswith(SUFFIX + WITHDRAWN):
            continue
        path = os.path.join(directory, name[:-len(WITHDRAWN)])
        if not os.path.lexists(path):
            continue
        if _settle_and_say(
                path + WITHDRAWN, path,
                lambda: _came_under(path, digest_of, reads_whole, aside),
                log) is not True:
            aside.add(name)
    # What this settlement set aside is not removed by it, whatever its
    # age: that is a later pass's, which reads it again. Nor is the file
    # that says a name was given up, while what came under that name is
    # not settled.
    sweep(directory, now=now, keep=aside)
    return done


def sweep(directory: str, *, now: float | None = None, keep=()) -> None:
    """Remove what is kept beside archives and is needed no longer: the
    file that says a name was given up, once the run has a complete
    archive of a LATER generation (one of that generation is a file under
    the given-up name itself, which a settlement reads:
    :func:`_came_under`), and a scratch file nobody has written to for
    :data:`PUBLICATION_STALE_SECONDS` that READS as cut short, now, or as
    a marker (a release that was stopped between its two steps left the
    marker's own lines under a scratch name, for good). A scratch file
    that reads whole, is no archive's, or cannot be read is left: it may
    be a whole archive (one a settlement moved and could not read as cut
    short; one a person left under such a name), and nothing here removes
    bytes it has not just read as cut short or as a marker. One that was
    read and left is not read again by this process until it changes
    (:data:`_KEPT_SCRATCH`). ``keep``: names that are left whatever they
    are. Run by every settlement, and by a failure's packager before it
    writes."""
    now = time.time() if now is None else now
    try:
        names = os.listdir(directory)
    except OSError:
        return
    complete: dict[str, int] = {}
    for _generation, name in _complete(settled(names)):
        said = evidence_archive_name(name)
        complete[said["runId"]] = max(complete.get(said["runId"], -1),
                                      said["generation"])
    for name in names:
        try:
            if name in keep:
                continue
            if name.endswith(SUFFIX + WITHDRAWN):
                said = evidence_archive_name(name[:-len(WITHDRAWN)])
                # No publisher takes a name below the run's highest
                # complete archive, so nothing is kept off it by this.
                # While a file is under the name, this file is what
                # hides it (:func:`settled`), and it stays: a settlement
                # removes it once it has read that file as whole.
                if said is not None and not said["partial"] and (
                        complete.get(said["runId"], -1) > said["generation"]
                        ) and name[:-len(WITHDRAWN)] not in names:
                    os.remove(os.path.join(directory, name))
            elif _is_scratch(name):
                path = os.path.join(directory, name)
                if now - os.path.getmtime(path) <= PUBLICATION_STALE_SECONDS:
                    continue
                as_it_is = _as_it_is(path)
                if _KEPT_SCRATCH.get(path) == as_it_is:
                    continue
                if _reads_as_a_marker(path) or reads_cut_short(path):
                    os.remove(path)
                    _KEPT_SCRATCH.pop(path, None)
                else:
                    _remember(_KEPT_SCRATCH, path, as_it_is)
        except OSError:
            continue


def _reads_as_a_marker(path: str) -> bool:
    """Whether a scratch file is a marker's own lines: what a release
    leaves where it is stopped between moving the marker and removing it
    (:func:`_release`). No archive reads as one."""
    name = os.path.basename(path)
    try:
        if os.path.islink(path) or os.path.getsize(path) > 65536:
            return False
    except OSError:
        return False
    state, said = _marker_file_as_read(path)
    # The marker of the archive this scratch name is beside, and of no
    # other: a person's file that happens to start like a marker is left.
    return (state == "read" and isinstance(said.get("archive"), str)
            and bool(re.fullmatch(re.escape(said["archive"])
                                  + r"\.[0-9a-f]{16}" + re.escape(WRITING), name)))
