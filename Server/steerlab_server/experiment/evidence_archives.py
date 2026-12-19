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
that directory (:func:`settle_interrupted`), and by three facts only. An
archive that has the digest its marker gives for it was whole: it is kept,
and the marker goes. A file its marker says the publisher itself created,
exclusively, is part-written: it is removed, and the marker STAYS, so the
name is never begun again and no later archive can be under it when
another reader of the same marker removes what it marks. Anything else is
left exactly as it is, marked. Neither a marker nor the archive it marks
is shown in a listing, and neither is a file of the run.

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
    return name.endswith(SUFFIX) or name.endswith(SUFFIX + PUBLISHING)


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
    return [name for name in names
            if name not in making and not name.endswith(SUFFIX + PUBLISHING)]


def _complete(names: Iterable[str], *, taken: bool = False
              ) -> list[tuple[int, str]]:
    """The complete archives among ``names``, by generation. ``taken``:
    with the ones in the making, whose names no other archive may have."""
    names = list(names)
    making = in_the_making(names)
    found = []
    for name in {*names, *making} if taken else names:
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


def begin_publishing(path: str, **said) -> str:
    """Take the archive name ``path`` to create it: its marker is created,
    never replaced, and is on the disk before the name is. Returns the
    token to go on with. Raises ``FileExistsError`` where a marker is
    there: the name is another publisher's, or was, and is not used.

    ``sha256``: the digest of the archive, where it is whole before it is
    named. An interrupted publication is kept by it."""
    token = uuid.uuid4().hex
    descriptor = os.open(path + PUBLISHING,
                         os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(
            {"archive": os.path.basename(path), "token": token,
             "pid": os.getpid(), "process": _PROCESS, "host": _this_host(),
             "startedAt": time.time(), **said}, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    _sync_directory(os.path.dirname(path))
    return token


def created_by_publisher(path: str, token: str) -> None:
    """Record that the publisher holding ``token`` has itself created the
    file at ``path``, exclusively: from here on the file is its own to
    remove, by itself or by whoever settles for it. Written after the
    create, so a file that was already there is never claimed."""
    said = _marker(path)
    if said is None or said.get("token") != token:
        return
    with open(path + PUBLISHING, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"created": token}) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _marker(path: str) -> dict | None:
    """A marker as it reads: what its publisher said first, and whether it
    went on to say that it created the file. ``None`` where the first line
    is not there or not whole."""
    try:
        with open(path + PUBLISHING, encoding="utf-8") as handle:
            lines = handle.read().split("\n")
    except OSError:
        return None
    try:
        said = json.loads(lines[0])
    except ValueError:
        return None
    if not isinstance(said, dict):
        return None
    said.pop("created", None)
    for line in lines[1:]:
        try:
            more = json.loads(line)
        except ValueError:
            continue             # a line that was cut short says nothing
        if isinstance(more, dict) and more.get("created") == said.get("token"):
            said["created"] = True
    return said


def end_publishing(path: str, token: str, *, whole: bool,
                   created: bool = False) -> None:
    """The publication ``token`` began is over, and its marker goes.
    ``whole``: every byte of the archive is written and synced, and the
    name is an archive from here on. Otherwise a file this publication
    created itself goes first (``created``: the caller's own exclusive
    create succeeded; or the marker says so), so the name is never left
    with part of an archive and no marker; a file it did not create is not
    touched. Only this publication's own marker is removed."""
    said = _marker(path)
    if said is None or said.get("token") != token:
        return
    directory = os.path.dirname(path)
    if not whole and (created or said.get("created")):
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


def settle_interrupted(directory: str, *, digest_of=None, log=None) -> list[str]:
    """Settle the publications in ``directory`` whose publisher is gone (a
    process that has ended on this host; elsewhere, a marker older than
    :data:`PUBLICATION_STALE_SECONDS`). One that is still being published
    is left alone. Returns the archive names something was done for.

    * The archive has the digest its marker gives for it: it was whole
      when its publisher stopped. It is kept, and the marker removed.
    * The marker says its publisher created the file: it is part-written,
      and is removed. The marker stays for good, and with it the name is
      taken for good: a later archive is never under a name some other
      reader of this marker is about to remove.
    * Otherwise no file is removed: one its publisher never said it
      created is not this publication's to remove. The marker goes, and
      the name is as it would be had the publisher never taken it, unless
      an EMPTY file is under it: that is what a publisher stopped between
      its exclusive create and its saying so leaves (it says so before the
      first byte), and it stays marked, nobody's evidence, for good.

    ``digest_of``: the SHA-256 of a file, by its path."""
    now, done = time.time(), []
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return done
    for name in names:
        if not name.endswith(SUFFIX + PUBLISHING):
            continue
        path = os.path.join(directory, name[:-len(PUBLISHING)])
        said = _marker(path)
        if said is None or not _publisher_is_gone(said, now=now):
            continue
        try:
            there = os.path.isfile(path)
            if (there and said.get("sha256") and digest_of is not None
                    and digest_of(path) == said["sha256"]):
                try:
                    os.remove(path + PUBLISHING)
                except FileNotFoundError:
                    continue                # another reader settled it
                _sync_directory(directory)
                did = ("the archive was whole, by the digest its marker "
                       "gives, and is kept")
            elif there and said.get("created"):
                try:
                    os.remove(path)
                except FileNotFoundError:
                    continue
                _sync_directory(directory)
                did = ("the part-written file was removed, and its name is "
                       "not used again. No archive was replaced")
            elif said.get("created") or (
                    there and os.path.getsize(path) == 0):
                continue
            else:
                # Its publisher took the name and created nothing under
                # it. Whatever is there is another writer's, whole or not
                # as that writer left it (one that holds no marker: an
                # engine from before there were any), and no reader of
                # this marker removes a file for it, now or later. The
                # name is released (an independent review, 2026-12-19: a
                # whole archive stayed marked, and nobody's, for good).
                try:
                    os.remove(path + PUBLISHING)
                except FileNotFoundError:
                    continue
                _sync_directory(directory)
                did = ("its publisher had created nothing under the name, "
                       "which is released; no file was touched")
        except OSError as exc:
            if log is not None:
                log(f"an interrupted publication of {path} could not be "
                    f"settled ({type(exc).__name__}: {exc}): it is still "
                    "nobody's evidence, and is tried again")
            continue
        done.append(os.path.basename(path))
        if log is not None:
            log(f"a publication of {path} was interrupted: {did}")
    return done
