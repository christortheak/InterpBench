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
that directory (:func:`settle_interrupted`), and by what its marker
records. An archive that has the digest its marker gives for it was whole:
it is kept, and the marker goes. A file its marker says the publisher
itself created, exclusively, is part-written: the settlement records in
the marker which bytes it is about to remove, removes a file that is
exactly those bytes, and gives the name up. A name that was given up
(``<archive>.withdrawn`` says so) is never taken by a publisher again, so
a reader that settles late finds no other publication's marker or file
under it; and the file that says so hides nothing: whatever comes to be
under the name is another writer's, is never removed, and is read as it
is. Anything else a stopped publisher left is not touched, and its name is
given up the same way. A marker nobody can read is settled like that too,
once it is plain that nobody is writing it, so no leftover hides an
archive for good. Neither a marker, nor the archive it marks, nor a file
that says a name was given up is shown in a listing, and none is a file of
the run.

A PARTIAL ARCHIVE is the one archive that is written again under its name,
when its run fails again. It holds no marker: it is written under a
scratch name beside it (``<archive>.writing``) and given its name in one
step, so the name always holds a whole archive or none.

Everything that picks an archive by its name follows this: the housekeeping
list of archives (``api.housekeeping``), a run's own file listing
(``catalog.list_runs``), and the app's two readers, which hold the same
rule in ``EvidenceArchiveName.swift``. All of them are held to one set of
cases, ``Tests/ExperimentKitTests/Fixtures/evidence-archives/``. A reader
that has the run's record needs none of it: the record names the archive.

Standard library only: the run listing imports this, and stays light.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import socket
import time
import uuid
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
#: what it left was settled. No publisher takes that name again, and the
#: file hides nothing: whatever is under the name is read as it is.
WITHDRAWN = ".withdrawn"
#: What ends the name of a scratch file beside an archive
#: (``<archive>.<random>.writing``, :func:`scratch_for`): a PARTIAL archive
#: is written under one before it is given its name in one step, and a
#: part-written file is moved to one before it is checked and removed.
#: Each writer has its own, so two never write into one file.
WRITING = ".writing"
#: How long an EMPTY file under a stopped publisher's unclaimed name is
#: left alone: a writer that knows nothing of markers may have opened it
#: this moment, to write an archive into it.
EMPTY_FILE_SECONDS = 300.0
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
    alone: no file of the run, no archive by its name, and removed by the
    sweep when nobody has written to it for
    :data:`PUBLICATION_STALE_SECONDS`."""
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
    """``names`` without the markers and the archives they mark: what a
    listing shows, and what the rule chooses among."""
    names = list(names)
    making = in_the_making(names)
    return [name for name in names if name not in making and not _beside(name)]


def _complete(names: Iterable[str], *, taken: bool = False
              ) -> list[tuple[int, str]]:
    """The complete archives among ``names``, by generation. ``taken``:
    with the ones in the making, whose names no other archive may have."""
    names = list(names)
    making = in_the_making(names)
    found = []
    for name in {*names, *making, *withdrawn(names)} if taken else names:
        if name in making and not taken:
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


def chosen(names: Iterable[str], named: str | None = None
           ) -> tuple[str | None, list[str]]:
    """The archive in ONE run directory that is the run's evidence, and
    the complete archives there that are not, for a listing: by the rule
    above, unless a succeeded job's record names an archive of the run
    (``named``, a file name; ``evidence_readiness.named_for_runs``). Then
    that archive is the evidence, whatever its generation, and every other
    complete archive of the same run is set apart, a later generation
    included: the record is the decision, and the rule over names knows
    nothing of an archive that was altered before it could be adopted, or
    of an earlier one that was kept because the directory lost what was
    verified. Where the record's archive is not in the directory, no
    archive of that run is offered: another one would not be the one the
    record names."""
    names = list(names)
    evidence = run_evidence_archive(names)
    superseded = superseded_evidence_archives(names)
    said = evidence_archive_name(named) if named else None
    if said is None or said["partial"]:
        return evidence, superseded
    whole = settled(names)
    complete = [name for _generation, name in _complete(whole)]
    # Every archive of the record's run that is whole, a failure's partial
    # archive included: where the record names a complete archive, a
    # partial one is no more the run's evidence than an earlier complete
    # one is (an independent review, 2026-12-19: with the record's archive
    # gone, the partial archive was offered in its place).
    of_run = [name for name in whole
              if (evidence_archive_name(name) or {}).get("runId") == said["runId"]]
    others = [name for name in of_run if name != named]
    apart = sorted({*(name for name in superseded if name not in of_run), *others})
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
    create, so a file that was already there is never claimed."""
    _say_as_owner(path, token, created=token)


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
    the digest the publisher gave once the archive was whole.
    ``removing``: ``{"bytes", "sha256"}`` of the one file a settlement
    recorded as the publisher's part-written one, before removing it."""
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
    for key in ("created", "whole", "removing"):
        said.pop(key, None)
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
        if (more.get("removing") == token and token and "removing" not in said
                and isinstance(more.get("bytes"), int) and more.get("sha256")):
            # The first such line stands for every reader.
            said["removing"] = {"bytes": more["bytes"], "sha256": more["sha256"]}
    return "read", said


def _marker(path: str) -> dict | None:
    """What a marker's publisher said, or None where no marker can be
    read (:func:`_marker_as_read` tells a missing one from one that
    cannot be)."""
    return _marker_as_read(path)[1]


def end_publishing(path: str, token: str, *, whole: bool,
                   created: bool = False) -> None:
    """The publication ``token`` began is over, and its marker goes.
    ``whole``: every byte of the archive is written and synced, and the
    name is an archive from here on. Otherwise a file this publication
    created itself goes first (``created``: the caller's own exclusive
    create succeeded; or the marker says so), so the name is never left
    with part of an archive and no marker; a file it did not create is not
    touched. Only this publication's own marker is removed.

    A marker that cannot be read at this moment is read again, and is
    then taken for this publication's own all the same: it created that
    file exclusively, and no other marker is made under a name while one
    is there. (It used to return without a word, and a whole archive
    stayed marked, and nobody's, for as long as its publisher's process
    lived; a second independent review, 2026-12-19.)"""
    for attempt in range(4):
        state, said = _marker_as_read(path)
        if state != "unreadable":
            break
        time.sleep(0.05 * (attempt + 1))
    if state == "missing" or (said is not None and said.get("token") != token):
        return
    directory = os.path.dirname(path)
    if not whole and (created or (said or {}).get("created")):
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


def _publisher_is_gone(said: dict, *, now: float) -> bool:
    started = said.get("startedAt")
    stale = (not isinstance(started, (int, float))
             or now - float(started) > PUBLICATION_STALE_SECONDS)
    pid = said.get("pid")
    if said.get("host") != _this_host() or not isinstance(pid, int):
        return stale
    if pid == os.getpid():
        # This process, unless an earlier one had the same id.
        return said.get("process") != _PROCESS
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
        return said.get("process") == _PROCESS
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
    os.remove(scratch)
    _sync_directory(os.path.dirname(path))
    return True


def _remove_exactly(path: str, said: dict, digest_of) -> bool:
    """Remove the file at ``path`` if it is, byte for byte, the one a
    settlement recorded (``said``: ``bytes`` and ``sha256``), and no
    other. The file is first moved to a scratch name of this caller's own
    and checked THERE, so what is checked is what is removed: a file
    another writer puts under the name meanwhile is never the one that
    goes (a second independent review, 2026-12-19: the file was hashed
    and then removed by its path, and a whole archive renamed onto the
    name in between was removed). A file of another size is not moved at
    all, and one that turns out not to be the recorded bytes is put back
    under the name, replacing nothing."""
    try:
        if not os.path.isfile(path) or os.path.getsize(path) != said["bytes"]:
            return False
    except OSError:
        return False
    scratch = scratch_for(path)
    try:
        os.rename(path, scratch)
    except FileNotFoundError:
        return False
    directory = os.path.dirname(path)
    try:
        same = (os.path.getsize(scratch) == said["bytes"]
                and digest_of(scratch) == said["sha256"])
    except OSError:
        same = False
    if same:
        os.remove(scratch)
        _sync_directory(directory)
        return True
    try:
        os.link(scratch, path)
        os.remove(scratch)
    except FileExistsError:
        # Another file has the name now. What was moved is left under its
        # scratch name, which is nobody's evidence.
        pass
    except OSError:
        if not os.path.lexists(path):
            os.rename(scratch, path)
    _sync_directory(directory)
    return False


def settle_interrupted(directory: str, *, digest_of=None, log=None,
                       reads_whole=None) -> list[str]:
    """Settle the publications in ``directory`` whose publisher is gone (a
    process that has ended on this host; elsewhere, or where the process
    id is in use, a marker older than :data:`PUBLICATION_STALE_SECONDS`).
    One that is still being published is left alone. Returns the archive
    names something was done for.

    * The archive has the digest its marker gives for it: it was whole
      when its publisher stopped. It is kept, and the marker removed.
    * The marker says its publisher created the file: it is part-written.
      What is under the name is recorded in the marker first, by its size
      and its digest, and then removed, and the name is given up
      (:data:`WITHDRAWN`). Only a file that is those bytes is ever removed
      for this marker, by this reader or a later one: a file that comes
      to be under the name afterwards (an engine from before markers, a
      copy put there by hand) is another writer's, is not removed, and is
      read as it is. (Until 2026-12-19 the marker stayed for good, and
      every later settlement removed whatever was under the name, a whole
      archive included; a second independent review.)
    * The marker says its publisher created the file and gives no digest
      for it (the packager writes in place, and says the digest once the
      archive is whole), and the file READS as a whole archive
      (``reads_whole``): its writer was stopped between its last byte and
      saying so. It is kept, and the marker removed.
    * An EMPTY file under a name whose publisher did not say it created
      it is what a publisher stopped between its exclusive create and its
      saying so leaves. It holds nothing of anyone's, and is removed the
      same way once it is :data:`EMPTY_FILE_SECONDS` old: a newer one may
      be a file a writer that knows nothing of markers has only now
      opened. This is the one file removed that no publisher recorded.
    * Otherwise no file is touched: one its publisher never said it
      created is not this publication's to remove. The name is given up,
      and whatever is under it is as it would be had the publisher never
      taken it.
    * A marker that cannot be read (empty, cut short, not what a publisher
      writes) and has been so for :data:`UNREADABLE_MARKER_SECONDS`: no
      publisher is writing it. No file is touched, and the name is given
      up, so an archive beside it is hidden no longer.

    A name that was given up and is no longer needed to keep publishers
    off it (an archive is under it, or the run has a complete archive of
    that generation or a later one) loses the file that says so, and a
    partial archive's scratch file nobody has written to for
    :data:`PUBLICATION_STALE_SECONDS` is removed.

    ``digest_of``: the SHA-256 of a file, by its path. ``reads_whole``:
    whether the file at a path reads as a whole archive, start to end;
    where none is given, no file is kept on that ground."""
    digest_of = digest_of or _sha256_of
    now, done = time.time(), []
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return done
    for name in names:
        if not name.endswith(SUFFIX + PUBLISHING):
            continue
        path = os.path.join(directory, name[:-len(PUBLISHING)])
        state, said = _marker_as_read(path)
        try:
            if state == "missing":
                continue
            if state == "unreadable":
                try:
                    age = now - os.path.getmtime(path + PUBLISHING)
                except OSError:
                    continue
                if age < UNREADABLE_MARKER_SECONDS or not _withdraw(path, None):
                    continue
                did = ("its marker could not be read and nobody was writing "
                       "it: the name is given up, and no file was touched")
            elif not _publisher_is_gone(said, now=now):
                continue
            elif (os.path.isfile(path) and said.get("sha256")
                    and "removing" not in said
                    and digest_of(path) == said["sha256"]):
                if not _release(path, said.get("token")):
                    continue                # another reader settled it
                did = ("the archive was whole, by the digest its marker "
                       "gives, and is kept")
            elif (os.path.isfile(path) and said.get("created")
                    and not said.get("sha256") and "removing" not in said
                    and reads_whole is not None and reads_whole(path)):
                # The digest was never said, and the bytes are all there.
                if not _release(path, said.get("token")):
                    continue
                did = ("the archive reads whole, start to end: its writer "
                       "was stopped after its last byte, and it is kept")
            else:
                there = os.path.isfile(path)
                empty = (there and not said.get("created")
                         and os.path.getsize(path) == 0)
                if empty and now - os.path.getmtime(path) < EMPTY_FILE_SECONDS:
                    continue                 # perhaps only now opened
                own = said.get("created") or empty
                if "removing" not in said and there and own:
                    # Said before it is done, and done only for the bytes
                    # that were said.
                    if not _say(path, said.get("token"),
                                removing=said.get("token"),
                                bytes=os.path.getsize(path),
                                sha256=digest_of(path)):
                        continue
                    token = said.get("token")
                    state, said = _marker_as_read(path)
                    if (state != "read" or said.get("token") != token
                            or "removing" not in said):
                        continue
                removed = ("removing" in said and _remove_exactly(
                    path, said["removing"], digest_of))
                if not _withdraw(path, said.get("token")):
                    continue
                did = ("the part-written file was removed, and its name is "
                       "not used again. No archive was replaced" if removed
                       else "its publisher had left nothing of its own under "
                            "the name, which is not used again; no file was "
                            "touched")
        except OSError as exc:
            if log is not None:
                log(f"an interrupted publication of {path} could not be "
                    f"settled ({type(exc).__name__}: {exc}): it is still "
                    "nobody's evidence, and is tried again")
            continue
        done.append(os.path.basename(path))
        if log is not None:
            log(f"a publication of {path} was interrupted: {did}")
    sweep(directory, now=now)
    return done


def sweep(directory: str, *, now: float | None = None) -> None:
    """Remove what is kept beside archives and is needed no longer: the
    file that says a name was given up, once the run has a whole archive
    of that generation or a later one, and a scratch file nobody has
    written to for :data:`PUBLICATION_STALE_SECONDS`. Run by every
    settlement, and by a failure's packager before it writes."""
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
            if name.endswith(SUFFIX + WITHDRAWN):
                said = evidence_archive_name(name[:-len(WITHDRAWN)])
                # No publisher takes a name at or below the run's highest
                # complete archive, so nothing is kept off it by this.
                if said is not None and not said["partial"] and (
                        complete.get(said["runId"], -1) >= said["generation"]):
                    os.remove(os.path.join(directory, name))
            elif _is_scratch(name):
                path = os.path.join(directory, name)
                if now - os.path.getmtime(path) > PUBLICATION_STALE_SECONDS:
                    os.remove(path)
        except OSError:
            continue
