"""One completion of an awaiting sweep at a time, across processes.

A completion looks for an earlier accepted judgment, seals its own, and writes
the draft. Two processes that both looked before either had sealed used to
accept two different judgments of one sweep (tenth review, P3). A completion
now holds the sweep's claim from the look to the draft write.

The claim is a file under ``.steerlab/judgment-claims/`` in the workspace,
never in a run's folder. It does not use an advisory lock, which some shared
file systems do not grant between machines. It rests on one thing those file
systems do give, and which run folders and archive names already rest on: only
one caller can create a given name.

A sweep's claims are numbered. The HIGHEST number is the one that counts:

* to take the claim, create the next number, once the highest is released, or
  its holder is gone. Two processes that both find the holder gone create the
  same next number, and one of them fails. Nothing is ever taken away from a
  holder by removing or moving a file, so a slow reader cannot remove a claim
  it did not read;
* the highest is never deleted, only marked released, so numbers never start
  again. Lower ones are removed by the next holder; a process that then
  creates one of those finds, on looking again, that it is not the highest,
  and has not got the claim.

A holder is gone when it was on this machine and its process is not there any
more, or when its claim is older than :data:`STALE_SECONDS`, whatever machine
it was on. A holder that was only stopped for that long asks :meth:`Claim.held`
before it seals, and seals nothing if another has taken over.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
import socket
import time
import uuid

DIRECTORY = (".steerlab", "judgment-claims")
#: How long a completion waits for another of the same sweep. A completion
#: loads no model and asks no judge: it takes seconds.
WAIT_SECONDS = 60.0
#: How old a claim is when it no longer counts, whoever holds it.
STALE_SECONDS = 15 * 60.0
POLL_SECONDS = 0.2

#: This process, for telling it from an earlier one that had its id, and the
#: claims it holds now.
_PROCESS = uuid.uuid4().hex
_HELD_HERE: set[str] = set()


class StillHeld(Exception):
    """Another process held the claim for the whole wait. ``holder`` is what
    its claim says (empty where it cannot be read), ``since`` when it began."""

    def __init__(self, holder: dict, since: float):
        super().__init__("the claim is held")
        self.holder, self.since = holder, since

    def who(self) -> str:
        if self.holder.get("host") == _this_host():
            return f"process {self.holder.get('pid')} on this machine"
        return "a process on another machine" if self.holder else "another process"


def _this_host() -> str:
    """A digest, never the machine's name."""
    return hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()[:16]


def utc(moment: float) -> str:
    return datetime.fromtimestamp(moment, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class Claim:
    def __init__(self, directory: str, key: str, number: int, token: str):
        self.directory, self.key, self.number, self.token = directory, key, number, token

    @property
    def path(self) -> str:
        return _path(self.directory, self.key, self.number)

    def held(self) -> bool:
        """Whether this is still the claim that counts."""
        return max(_numbers(self.directory, self.key), default=0) == self.number


def _path(directory: str, key: str, number: int) -> str:
    return os.path.join(directory, f"{key}.{number}.json")


def _numbers(directory: str, key: str) -> list[int]:
    found = []
    for entry in os.listdir(directory):
        parts = entry.split(".")
        if len(parts) == 3 and parts[0] == key and parts[2] == "json" and parts[1].isdigit():
            found.append(int(parts[1]))
    return found


def _read(path: str) -> tuple[dict, float] | None:
    """What a claim says, and when it began: when its file was written, which
    happens once. None where it has gone. One that cannot be read (its holder
    is writing it, or was killed doing so) says nothing."""
    try:
        written = os.stat(path).st_mtime
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except FileNotFoundError:
        return None
    try:
        said = json.loads(text)
    except ValueError:
        said = {}
    return said if isinstance(said, dict) else {}, written


def _is_over(said: dict, since: float) -> bool:
    if said.get("released") is True or time.time() - since > STALE_SECONDS:
        return True
    pid = said.get("pid")
    if said.get("host") != _this_host() or not isinstance(pid, int) or pid <= 0:
        return False
    if pid == os.getpid():
        return said.get("process") != _PROCESS or said.get("token") not in _HELD_HERE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        pass  # there, and another user's
    return False


def _create(directory: str, key: str, number: int, about: dict) -> Claim | None:
    """The claim with this number, or None where another has it, or where a
    higher one exists."""
    claim = Claim(directory, key, number, uuid.uuid4().hex)
    try:
        descriptor = os.open(claim.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return None
    _HELD_HERE.add(claim.token)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump({**about, "token": claim.token, "pid": os.getpid(),
                       "process": _PROCESS, "host": _this_host()}, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        if claim.held():
            return claim
    except BaseException:
        _abandon(claim)
        raise
    _abandon(claim)
    return None


def _abandon(claim: Claim) -> None:
    _HELD_HERE.discard(claim.token)
    _remove(claim.path)


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _release(claim: Claim) -> None:
    """Mark the claim released. Where that cannot be written, it is over when
    this process ends, or when it is old."""
    _HELD_HERE.discard(claim.token)
    scratch = f"{claim.path}.{claim.token}.tmp"
    try:
        if not claim.held():
            return
        with open(scratch, "w", encoding="utf-8") as handle:
            json.dump({"released": True}, handle)
        os.replace(scratch, claim.path)
    except OSError:
        _remove(scratch)


def _folder(root: str) -> str:
    directory = os.path.join(root, *DIRECTORY)
    os.makedirs(directory, exist_ok=True)
    # Kept out of workspace commits, as the manifest locks are.
    try:
        with open(os.path.join(directory, ".gitignore"), "x", encoding="utf-8") as handle:
            handle.write("*\n")
    except FileExistsError:
        pass
    return directory


@contextmanager
def hold(root: str, sweep_run: str, *, waiting):
    """Hold the claim on ``sweep_run``'s completion. ``waiting`` is called
    once, with a :class:`StillHeld`, if another holds it now. Raises that
    after :data:`WAIT_SECONDS`."""
    directory = _folder(root)
    key = hashlib.sha256(sweep_run.encode("utf-8")).hexdigest()
    deadline = time.monotonic() + WAIT_SECONDS
    told = False
    while True:
        number = max(_numbers(directory, key), default=0)
        found = _read(_path(directory, key, number)) if number else ({"released": True}, 0.0)
        if found is None:
            continue  # the next holder removed it: look again
        over = _is_over(*found)
        if over:
            claim = _create(directory, key, number + 1, {"sweepRun": sweep_run})
            if claim is not None:
                break
        # Over, and not taken: another process took it first. Look again.
        held = StillHeld({}, time.time()) if over else StillHeld(*found)
        if time.monotonic() >= deadline:
            raise held
        if not over and not told:
            told = True
            waiting(held)
        time.sleep(POLL_SECONDS)
    try:
        for lower in _numbers(directory, key):
            if lower < claim.number:
                _remove(_path(directory, key, lower))
        yield claim
    finally:
        _release(claim)
