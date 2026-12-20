"""Which archive is a run's evidence: one decision, whoever asks.

Until 2026-12-19 every path that had to answer this (a run finishing, the
repair, a retry, a check another process asked for, a person asking on
demand) compared an archive with the run directory AS IT IS NOW. A
directory that had lost a table, or held a changed one, therefore made the
earlier and better archive look wrong: a new archive of the damaged
directory was published, called complete, and named by the record as the
run's evidence. Both archives verify when imported, because an importer
checks every byte an archive lists and cannot know a file should have been
listed too (a fourth review of the controller, 2026-12-19, D1 to D3, D5).

What was missing is a memory of what was verified. That is the
**baseline**: the members (archive name to SHA-256, every stage and the
ledger included) last established as a run's evidence. It is kept in the
job store, outside the run (``api.jobs.DurableJobStore.evidence_baseline``),
and it grows from four places only:

``archive``   an archive was verified as the run's evidence: its members.
``parts``     a merged run was held to its retained parts: the files the
              parts prove byte for byte, and no other.
``recorded``  the archive a record names, read as it is: its members. Where
              the bytes at its path are not the recorded ones, they are
              held to the record's own receipt (``entries``) first, and
              other members than it lists are not taken (``survey``).
``accepted``  a person packaged the run as it stands: that archive's
              members, exactly. Nothing else drops or changes a member.

THE ACCOUNT AND THE RECORD. The account is kept beside the record, and
the two are written one after the other, so one can be ahead of the other.
The account says which archive it is of (``Baseline.bundle_path`` and
``bundle_sha256``), and :func:`survey` holds it to the pair the record
names:

* It names that pair: it stands as it is.
* It is of no archive (the parts alone): the archive the record names
  speaks for every file the parts do not.
* It is of an EARLIER archive than the record's (the store could not take
  the account when the record's archive was named; the job ran on, and its
  own record file names a later archive): the record's archive is the
  later word, and is what the run is held to. Where that archive cannot
  be read, nothing says what it verified beyond the earlier account, and
  the directory as it is now is not packaged as the run.
* It is of a LATER archive than the record's (an archive was answered on
  demand, and the controller has not brought the record to it): it stands.

Until 2026-12-19 an account of basis ``archive`` or ``accepted`` was the
last word whichever archive it was of, so a run with an account that was
behind was held to less than a run with none: what only the later archive
held could be changed or lost, and a new archive of the damaged directory
was published (an independent review of the controller, 2026-12-19).

THE RULE. An archive, or the run directory, is *supported* only if it holds
every member of the baseline with the baseline's hash.

1. The directory is supported (it may have gained files). The run's archive
   by the name rule is kept when it equals the directory and passes the
   publication rule's account; else a candidate is made in scratch,
   validated, and published under the next name
   (``evidence_publication.publish``). An archive the record withheld is
   never returned to.
2. The directory is not supported: a member is missing, or has other
   bytes. Nothing is published from it. An archive that is there, can be
   read, calls itself complete, and holds the whole baseline STAYS the
   run's evidence, with the discrepancy said and the files named. Where
   there is none, the evidence is not ready: ``incomplete`` when files are
   only missing (put them back), ``unconfirmed`` when one has other bytes
   (a person decides).

The one way past the baseline is a person's word (``as_it_stands``), and
that is taken for one exact archive (``api.jobs``).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field

from . import bundles, evidence_archives, evidence_publication
from . import evidence_readiness as readiness

#: A baseline's ``basis``; see the module's account.
ARCHIVE, PARTS, RECORDED, ACCEPTED = "archive", "parts", "recorded", "accepted"


@dataclass
class Baseline:
    members: dict
    basis: str
    bundle_path: str | None = None
    bundle_sha256: str | None = None
    updated_at: float | None = None
    #: Where this account's archive was taken as the later word over an
    #: account of an earlier one and does not hold all of it:
    #: ``{"earlier": {"bundlePath", "bundleSha256"}, "missing": [...],
    #: "changed": [...]}``, by file as every account names them.
    over: dict | None = None


@dataclass
class Survey:
    """A run directory and everything that speaks for its evidence, read
    once: what :func:`decide` goes by."""
    packaged: str
    run_id: str
    today: dict
    #: The baseline, a seed from the record's own archive included.
    established: dict
    basis: str | None
    #: The established members the directory does not hold as verified:
    #: ``missing`` or ``changed``, by member.
    lost: dict
    named: dict | None
    theirs: "_Archive | None"
    #: The archive the record names is there with the digest on record.
    intact: bool
    unavailable: dict | None
    never: set
    as_it_stands: bool
    baseline_archive: str | None
    #: Whether the record names ``named`` now (else: named it last).
    current: bool = True
    #: The archive what is established is the account of, as the store is
    #: to keep it: the record's where its archive spoke, else the stored
    #: account's.
    of_path: str | None = None
    of_sha256: str | None = None
    hashed: dict = field(default_factory=dict)
    read: dict = field(default_factory=dict)
    #: Set when nothing on record says what the run held: a sentence.
    nothing_to_go_by: str | None = None
    #: What the archive that is established departs from (``Baseline.over``):
    #: found by this survey, or kept with the account it was found for.
    over: dict | None = None
    #: The archive at the path the record names has another digest than
    #: recorded, and its members are not the ones the record's own receipt
    #: lists (``entries``): ``{"recorded": pair, "missing": [...],
    #: "changed": [...]}``, by file as every account names them. The
    #: receipt's members are what the run is held to.
    replaced: dict | None = None
    #: The archive at the path the record names has another digest than
    #: recorded, the record lists no members for the one it named, and the
    #: one that is there was taken as the earlier word: ``{"recorded":
    #: pair, "reason": sentence}``. Nothing contradicts it, and nothing
    #: was compared.
    uncompared: dict | None = None
    #: The archive at the path the record names has another digest than
    #: recorded, holds every member the record's receipt lists as it lists
    #: it, and more: ``{"recorded": pair, "gained": [...]}``. It is taken,
    #: as a later archive that holds more is, and what it holds beyond the
    #: receipt is said.
    gained: dict | None = None

    def archive(self, path: str) -> "_Archive":
        key = os.path.realpath(path)
        if key not in self.read:
            self.read[key] = _Archive(path)
        return self.read[key]

    def account(self) -> tuple[list[str], list[str]]:
        """What the directory lost, in sentences, and the files."""
        return _sentences(self.lost, self.run_id)

    def stale(self, *, must_hold=(), must_be_complete: bool = False) -> list:
        """Why the archive the record names is not the run as it is now:
        ``(file, sentence)`` for each, none when it holds the run."""
        theirs = self.theirs
        if theirs is None:
            return []
        if theirs.error is not None:
            return [(None, f"the archive {theirs.path} "
                           + ("is not there" if theirs.missing
                              else f"cannot be read ({theirs.error})"))]
        recorded = (self.named or {}).get("bundleSha256")
        if recorded and recorded != theirs.sha256:
            return [(None, f"the archive {theirs.path} does not have the "
                           "digest the record names for it")]
        said, _meta = evidence_publication.account_of(
            theirs.path, self.packaged, must_hold=must_hold,
            must_be_complete=must_be_complete,
            read=(theirs.meta, theirs.carried), hashed=self.hashed)
        return said


@dataclass
class Decision:
    """``state``: ``ready``, ``incomplete``, or ``unconfirmed``.
    ``outcome``: ``kept`` (the archive the record names), ``reconciled``
    (the same path, with the digest that is on disk), ``corrected`` or
    ``packaged`` (another archive, or the first), ``keptAgainstTheRun``
    (rule 2: the archive stands and the directory does not), or the state
    for a decision that is not ready."""
    state: str
    outcome: str
    evidence: dict | None = None
    reused: bool = False
    #: The ``runs/`` members of the archive that is the evidence.
    members: dict | None = None
    #: The baseline this was decided against, a seed from the record's own
    #: archive included, and its basis: what the store keeps when the
    #: decision does not replace it.
    established: dict = field(default_factory=dict)
    basis: str | None = None
    reasons: list = field(default_factory=list)
    affected_files: list = field(default_factory=list)
    discrepancy: dict | None = None
    #: Why the archive the record named is not the one kept.
    stale: list = field(default_factory=list)
    #: Rule 2 only: the directory's own ledger makes no archive at all, so
    #: no word can have it packaged as it stands; its files are put back.
    no_word_packages: bool = False
    #: The pair the record named whose bytes are no longer at its path.
    unavailable: dict | None = None
    #: The evidence is an archive that was taken as the later word over
    #: an account of an earlier one, and does not hold all of that one
    #: (``Baseline.over``). Nothing is blocked by it: it is said.
    over: dict | None = None
    #: Ready only: the evidence rests on an archive put at the recorded
    #: path in place of the one the record named, which could not be
    #: compared with it (``Survey.uncompared``).
    uncompared: dict | None = None
    #: Ready only: the evidence rests on an archive put at the recorded
    #: path in place of the one the record named, which holds more than
    #: the record's receipt lists (``Survey.gained``).
    gained: dict | None = None


_HEX = frozenset("0123456789abcdef")


def _digest(value) -> str | None:
    """A file digest as a receipt may spell it, normalised: lowercase
    hexadecimal, with or without a ``sha256:`` prefix. None for anything
    that is not one."""
    if not isinstance(value, str):
        return None
    said = value.strip().lower()
    if said.startswith("sha256:"):
        said = said[len("sha256:"):]
    return said if len(said) == 64 and set(said) <= _HEX else None


def _member_path(value) -> str | None:
    """A receipt's path, if it is a plain relative path inside the archive:
    no absolute path, no empty, ``.`` or ``..`` segment, no backslash and
    no control character. None for anything else."""
    if not isinstance(value, str) or not value or value.startswith("/"):
        return None
    if "\\" in value or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return None
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    return value


def receipt_list(named: dict | None, run_id: str | None = None, *,
                 runs=None) -> tuple[dict | None, str | None]:
    """The members of runs the record's own receipt lists for the archive
    it names (``entries``: ``path``, ``sha256``, ``bytes``, which the
    packager has written since before this controller kept any account;
    release 0.9.26 did), by archive name, and why the list cannot be used.

    ``(members, None)``: a well-formed list, digests normalised (case, a
    ``sha256:`` prefix). ``(None, None)``: the receipt lists nothing.
    ``(None, why)``: there is a list, and it is not a well-formed
    description of this run's archive (an entry that is not a file and a
    digest, a path that is not plain or climbs, a file of a run that is not
    this one, two entries for one file that disagree, or no file of the
    run at all). Such a list is neither used to hold the run nor passed
    over in silence. ``run_id``: the run the archive is of; ``runs``: the
    runs it may hold (a pipeline's), the run itself included."""
    entries = (named or {}).get("entries") if isinstance(named, dict) else None
    if entries is None or entries == []:
        return None, None
    if not isinstance(entries, list):
        return None, "the record's list of the archive's files is not a list"
    allowed = set(runs or ()) | ({run_id} if run_id else set())
    found: dict = {}
    for entry in entries:
        if not isinstance(entry, dict):
            return None, "an entry of the record's list is not a file and a digest"
        path, digest = _member_path(entry.get("path")), _digest(entry.get("sha256"))
        if path is None:
            return None, ("an entry of the record's list does not name a "
                          "plain path inside the archive")
        if digest is None:
            return None, ("an entry of the record's list does not give a "
                          "sha256 digest for its file")
        if not path.startswith("runs/"):
            continue                       # the archive's own document
        parts = path.split("/", 2)
        if len(parts) < 3:
            return None, ("an entry of the record's list names no file "
                          "within a run")
        if allowed and parts[1] not in allowed:
            return None, ("the record's list names files of a run that "
                          "this archive is not of")
        if found.get(path, digest) != digest:
            return None, ("the record's list gives one file two different "
                          "digests")
        found[path] = digest
    if not found:
        return None, "the record's list names no file of the run"
    return found, None


def recorded_members(named: dict | None, run_id: str | None = None) -> dict | None:
    """The members :func:`receipt_list` reads, or None where the receipt
    lists none or its list cannot be used."""
    return receipt_list(named, run_id)[0]


def _replacement_sentences(replaced: dict) -> tuple[list[str], list[str]]:
    """What an archive put in place of the recorded one does not hold as
    the record's receipt lists it, in sentences, and the files."""
    path = (replaced.get("recorded") or {}).get("bundlePath")
    reasons, files = [], []
    for name in replaced.get("missing") or []:
        reasons.append(f"the archive now at {path} is not the one the record "
                       f"names, and does not hold '{name}', which the "
                       "record's receipt lists")
        files.append(name)
    for name in replaced.get("changed") or []:
        reasons.append(f"the archive now at {path} is not the one the record "
                       f"names, and holds '{name}' with other bytes than the "
                       "record's receipt lists")
        files.append(name)
    return reasons, files


def unusable_list(why: str) -> str:
    """The reason a ``replacementNotCompared`` note gives where the record
    has a list for the archive it named, and it cannot be used."""
    return ("The archive at this path is not the one the record named: its "
            "digest differs, and the record's list of the files of the one "
            f"it named could not be used ({why}), so the archive that is "
            "there now could not be compared with it. It was taken as the "
            "run's evidence. The archive the record named is not on this "
            "server.")


UNCOMPARED = (
    "The archive at this path is not the one the record named: its digest "
    "differs, and the record lists no members for the one it named, so the "
    "archive that is there now could not be compared with it. Nothing on "
    "record contradicts it, and it was taken as the run's evidence. The "
    "archive the record named is not on this server.")


def _against(reference: dict, members: dict, run_id: str) -> tuple[list, list, dict]:
    """What an archive that holds ``members`` lacks and holds differently
    of ``reference`` (each file as it was verified, by the name an
    account shows it under), and the verified digests of just those."""
    holds = {shown(member, run_id): digest for member, digest in members.items()}
    missing = sorted(name for name in reference if name not in holds)
    changed = sorted(name for name, digest in reference.items()
                     if name in holds and holds[name] != digest)
    return missing, changed, {name: reference[name] for name in (*missing, *changed)}


def _departs(over: dict, members: dict | None, run_id: str) -> dict | None:
    """``over`` as it is to be said of an archive that holds ``members``.
    None where nothing departs.

    ``over["held"]`` is what each listed file was verified as, kept with
    the account: nothing is read from the earlier archive, which may be
    gone, so a file that is back as it was verified leaves the note
    whatever became of that archive (the lists were carried as they were
    last said where it could not be read, and named a file the evidence
    held; a second independent review, 2026-12-19). A note kept without
    it (one this version did not write), or an archive whose members are
    not known, is said as it was found."""
    held = over.get("held")
    if members is None or not isinstance(held, dict):
        return over
    missing, changed, held = _against(held, members, run_id)
    if not (missing or changed):
        return None
    return {**over, "missing": missing, "changed": changed, "held": held}


def manifest_sha256(members: dict) -> str:
    """One digest for a set of members, for a record to carry."""
    return hashlib.sha256(json.dumps(
        sorted(members.items()), separators=(",", ":")).encode("utf-8")).hexdigest()


def verified(members: dict, basis: str, *, now: float | None = None) -> dict:
    """What a record says its evidence was held to."""
    return {"at": time.time() if now is None else now, "basis": basis,
            "members": len(members), "manifestSha256": manifest_sha256(members)}


def run_members(carried: dict) -> dict:
    """The members of an archive that are files of runs. The archive's own
    document and its portable ledger are made by the packager, from
    these. A name that is not ``runs/<run>/<file>`` is no file of a run."""
    return {name: digest for name, digest in carried.items()
            if isinstance(name, str) and name.startswith("runs/")
            and len(name.split("/", 2)) == 3}


def directory_members(packaged: str, *, hashed: dict | None = None,
                      only: str | None = None) -> dict:
    """What an archive of ``packaged`` made now would carry of its runs:
    every file of the run, and for a pipeline of every run its ledger
    names, by archive name. ``only``: one run directory's files alone."""
    real = os.path.realpath(packaged)
    info = (bundles._pipeline_evidence_directories(real)
            if os.path.isfile(os.path.join(real, "pipeline.json")) else None)
    sources = [real, *(info[0] if info is not None else [])]
    if only is not None:
        sources = [os.path.realpath(only)]
    found: dict = {}
    for source in sources:
        run_id = os.path.basename(source.rstrip(os.sep))
        for relative, digest in bundles.run_directory_hashes(source, hashed).items():
            found[f"runs/{run_id}/{relative}"] = digest
    return found


def shown(member: str, run_id: str) -> str:
    """A member by its path relative to the packaged run, as every account
    names files: ``<file>``, or ``../<run>/<file>`` for another run of a
    pipeline."""
    _runs, owner, relative = member.split("/", 2)
    return relative if owner == run_id else f"../{owner}/{relative}"


def runs_of_the_job(real: str, run_id: str, *, archive: "_Archive | None" = None,
                    baseline: "Baseline | None" = None) -> set:
    """The runs an archive of the run at ``real`` may hold files of: the
    run itself, every run its pipeline's ledger names (whether or not its
    directory is there now), every run the archive at the recorded path
    holds where that archive is of this run, and every run the store's
    account holds. What the job IS, never what happens to be on disk at
    the moment: a pipeline that had lost a stage's directory called its
    own sound list "files of a run that this archive is not of", and a
    replacement with changed weights was ready (a second independent
    review, 2026-12-19). A list pasted from another job names runs none of
    these do, and stays unusable."""
    runs = {run_id}
    runs |= _ledger_runs(real)
    if archive is not None and archive.is_of(run_id):
        runs |= {member.split("/", 2)[1] for member in run_members(archive.carried)}
    if baseline is not None:
        runs |= {member.split("/", 2)[1] for member in run_members(
            baseline.members if isinstance(baseline.members, dict) else {})}
    return runs


def _ledger_runs(real: str) -> set:
    """The run IDs a pipeline's ledger names (its stages' run directories
    and its promoted agents' runs), read as references: a directory that
    is gone is still named. Empty for a run with no ledger, or one that
    cannot be read."""
    path = os.path.join(real, "pipeline.json")
    if not os.path.isfile(path):
        return set()
    try:
        with open(path, encoding="utf-8") as handle:
            ledger = json.load(handle)
        if not isinstance(ledger, dict):
            return set()
        ledger = bundles.resolve_ledger(ledger, real)
    except Exception:  # noqa: BLE001 - a ledger that cannot be read names none
        return set()
    root = os.path.realpath(os.path.dirname(real.rstrip(os.sep)))
    named: set = set()

    def add(candidate) -> None:
        if not isinstance(candidate, str) or not candidate:
            return
        try:
            resolved = os.path.realpath(candidate)
        except (ValueError, OSError):
            return
        if resolved.startswith(root + os.sep):
            named.add(resolved[len(root) + 1:].split(os.sep, 1)[0])

    stages = ledger.get("stageResults")
    for entry in (stages.values() if isinstance(stages, dict) else ()):
        entry = entry if isinstance(entry, dict) else {}
        add(entry.get("runDirectory"))
        concepts = entry.get("concepts")
        for pin in (concepts.values() if isinstance(concepts, dict) else ()):
            artifact = pin.get("path") if isinstance(pin, dict) else pin
            if isinstance(artifact, str) and artifact:
                add(os.path.dirname(artifact))
    return named


class _Archive:
    def __init__(self, path: str):
        self.path = path
        self.sha256 = None
        self.meta = None
        self.carried: dict = {}
        self.error = None
        self.missing = not os.path.isfile(path)
        try:
            self.sha256 = bundles.sha256_file(path)
            self.meta, self.carried = bundles.read_evidence_archive(path)
        except bundles.ARCHIVE_READ_ERRORS as exc:
            # Whatever reading a damaged archive raises: no readable
            # archive is at the path (a corrupt compressed body raised
            # ``zlib.error`` through every path that read it: a request
            # answered 500, and the controller called the run's record one
            # that names no archive, for good; a second independent
            # review, 2026-12-19).
            self.error = f"{type(exc).__name__}: {exc}"

    def is_of(self, run_id: str) -> bool:
        return (self.error is None and isinstance(self.meta, dict)
                and self.meta.get("runID") == run_id)


def lost_from(established: dict, today: dict) -> dict:
    """The established members the directory does not hold as they were
    verified: ``missing`` or ``changed``, by member."""
    return {member: ("missing" if member not in today else "changed")
            for member, digest in established.items()
            if today.get(member) != digest}


def _sentences(lost: dict, run_id: str) -> tuple[list[str], list[str]]:
    files = [shown(member, run_id) for member in sorted(lost)]
    reasons = [
        (f"the run no longer holds '{shown(member, run_id)}', which its "
         "verified evidence holds" if lost[member] == "missing" else
         f"the run holds '{shown(member, run_id)}' with other bytes than "
         "its verified evidence")
        for member in sorted(lost)]
    return reasons, files


def _generation(path: str, run_id: str, directory: str) -> int | None:
    """The generation of a complete archive of ``run_id`` kept in
    ``directory``, by its name; None for any other path."""
    said = evidence_archives.evidence_archive_name(os.path.basename(path))
    if (said is None or said["partial"] or said["runId"] != run_id
            or os.path.dirname(os.path.realpath(path)) != directory):
        return None
    return int(said["generation"])


def _is_behind(baseline: Baseline, named: dict, theirs: "_Archive",
               run_id: str, directory: str) -> bool:
    """Whether the stored account is of an EARLIER archive than the one
    the record names (the module's account). A new archive of a run is
    always published one generation above every name taken there, so of
    two archives in the run the later name is the later word."""
    recorded = named.get("bundleSha256")
    if os.path.realpath(str(baseline.bundle_path)) == os.path.realpath(theirs.path):
        if (not recorded or not baseline.bundle_sha256
                or recorded == baseline.bundle_sha256):
            return False                         # the same pair
        # One path, two digests: the later word is the one the bytes at
        # the path have.
        return theirs.sha256 == recorded
    ours = _generation(str(baseline.bundle_path), run_id, directory)
    record = _generation(theirs.path, run_id, directory)
    if ours is not None and record is not None:
        # Both are archives of this run, here: the later name is the
        # later word, whatever each holds. A later archive that holds
        # LESS is still the later word (a person took the run without a
        # file; a job that ran on removed one), and the account of the
        # earlier one does not speak against it (an independent review,
        # 2026-12-19: an account that held all the later archive holds
        # was taken for one that was not behind, and the accepted archive
        # was given up for the one before it).
        return record > ours
    usable = theirs.error is None and theirs.is_of(run_id)
    if usable and all(baseline.members.get(member) == digest for member, digest
                      in run_members(theirs.carried).items()):
        # The two cannot be told apart by name (one is kept elsewhere):
        # an account that holds all the archive holds is not behind it.
        return False
    return True


def survey(packaged: str, *, baseline: Baseline | None = None,
           named: dict | None = None, named_is_current: bool = True,
           withheld=(), as_it_stands: bool = False,
           first_word: bool = False, unsettled: bool = False,
           on_a_word: bool = False,
           hashed: dict | None = None) -> Survey:
    """Read the run at ``packaged`` and what speaks for its evidence.

    ``named``: the archive the run's record names, or named last
    (``named_is_current`` says which). ``withheld``: the archives the
    record says are not the run's evidence. ``as_it_stands``: a person's
    word: the directory is taken as it is, held to no baseline.
    ``first_word``: the run has only now ended, and its directory is the
    first there is to go by. ``unsettled``: the record names no archive
    now, and the one it named last is still the earlier word there is: a
    decision could not be made and is being retried (nothing was found
    against the archive; a write failed), or the rule left the evidence
    unconfirmed. ``on_a_word``: the record says a person took the run as
    it stands in the archive it names."""
    real = os.path.realpath(packaged)
    if not os.path.isdir(real):
        raise bundles.BundleError(f"run directory not found: {packaged}")
    run_id = os.path.basename(real.rstrip(os.sep))
    hashed = {} if hashed is None else hashed
    today = directory_members(real, hashed=hashed)
    found = Survey(packaged=real, run_id=run_id, today=today, established={},
                   basis=None, lost={}, named=named, theirs=None, intact=False,
                   unavailable=None, never=set(), as_it_stands=as_it_stands,
                   baseline_archive=(baseline.bundle_path
                                     if baseline is not None else None),
                   current=named_is_current, hashed=hashed)
    recorded = (named or {}).get("bundleSha256")
    theirs = (found.archive(str(named["bundlePath"]))
              if (named or {}).get("bundlePath") else None)
    found.theirs = theirs
    found.intact = (theirs is not None and theirs.error is None
                    and (not recorded or recorded == theirs.sha256))
    if theirs is not None and recorded and recorded != theirs.sha256:
        # The pair the record names is not on this server any more: the
        # path is gone, or holds other bytes. It is history.
        found.unavailable = {"bundlePath": str(named["bundlePath"]),
                             "bundleSha256": recorded}
    if as_it_stands:
        return found
    if baseline is not None:
        found.established, found.basis = dict(baseline.members), baseline.basis
        found.of_path, found.of_sha256 = baseline.bundle_path, baseline.bundle_sha256
    speaks = (named_is_current or unsettled) and theirs is not None
    usable = speaks and theirs.error is None and theirs.is_of(run_id)
    behind = (speaks and baseline is not None and bool(baseline.bundle_path)
              and _is_behind(baseline, named, theirs, run_id, real))
    # What the archive the record names says the run held: its members,
    # as they are read from the bytes at its path. Where those bytes are
    # not the ones recorded (``found.unavailable``), the archive there was
    # put in place of the recorded one, and the record's own receipt is
    # the earlier word on it: its members are compared with the receipt's
    # list (``entries``) before they establish anything. The same members
    # are a new wrapping of the same evidence (compressed again in place),
    # and are taken in silence. Other members are not taken: the receipt's
    # are what the run is held to. With no list there is nothing to
    # compare, and that is said. (The archive at the path was taken
    # whatever it held: one an earlier installation made again after the
    # run had changed went on record as verified, read ready, and
    # imported the changed file; an independent review, 2026-12-19, E4.)
    said_by_it = run_members(theirs.carried) if usable else {}
    the_replacements_own = (
        usable and baseline is not None and bool(baseline.bundle_path)
        and os.path.realpath(str(baseline.bundle_path)) == os.path.realpath(theirs.path)
        and baseline.bundle_sha256 == theirs.sha256)
    # An account that names the recorded pair (the path, under the digest
    # recorded) is an account of the bytes that are no longer there: it
    # never settles, by itself, what the bytes at the path are. (The pass
    # over a split run wrote such an account from its parts before the
    # deciding survey, and the comparison was skipped: a replacement
    # nothing could be compared with was ready with no note, and one that
    # held more was ready without saying so; an independent review,
    # 2026-12-19.)
    the_recorded_pairs_account = (
        usable and baseline is not None and bool(baseline.bundle_path)
        and found.unavailable is not None
        and os.path.realpath(str(baseline.bundle_path)) == os.path.realpath(theirs.path)
        and baseline.bundle_sha256 == recorded)
    if (usable and found.unavailable is not None and not on_a_word
            and (behind or baseline is None or not baseline.bundle_path
                 or the_replacements_own or the_recorded_pairs_account)):
        owners = runs_of_the_job(real, run_id, archive=theirs, baseline=baseline)
        listed, unusable = receipt_list(named, run_id, runs=owners)
        if listed is None and unusable is None and the_recorded_pairs_account:
            # No list on the record, and an account of the recorded pair
            # is one: what those bytes held, as the engine read them.
            listed = run_members(baseline.members) or None
        if listed is None:
            found.uncompared = {"recorded": dict(found.unavailable),
                                "reason": (unusable_list(unusable) if unusable
                                           else UNCOMPARED),
                                **({"listUnusable": unusable} if unusable else {})}
        elif listed != said_by_it:
            missing, changed, _held = _against(
                {shown(member, run_id): digest for member, digest in listed.items()},
                said_by_it, run_id)
            gained = sorted(shown(member, run_id) for member in said_by_it
                            if member not in listed)
            if missing or changed:
                found.replaced = {"recorded": dict(found.unavailable),
                                  "missing": missing, "changed": changed,
                                  "gained": gained}
                said_by_it = dict(listed)
            else:
                # Everything the receipt lists, as it lists it, and more:
                # a file the finished work could have written later. A
                # later archive that holds more is taken, and so is this
                # one; but it is not the archive the record named, and
                # what it holds beyond the receipt is said.
                found.gained = {"recorded": dict(found.unavailable),
                                "gained": gained}
    unspoken: list[str] = []
    if (found.replaced is not None and not behind
            and (the_replacements_own or the_recorded_pairs_account)):
        # An account was taken from the replacement before it was compared
        # with the receipt: the receipt is the earlier word.
        found.established, found.basis = dict(said_by_it), RECORDED
        found.of_path, found.of_sha256 = theirs.path, (named or {}).get("bundleSha256")
    elif behind:
        # The account is of an earlier archive than the record's: the
        # record's is the later word, and all of what the run is held to.
        # Where it cannot be read, nothing is: see below.
        found.established = dict(said_by_it) if usable else {}
        found.basis = ((ACCEPTED if on_a_word else RECORDED) if usable else None)
        found.of_path, found.of_sha256 = theirs.path, (named or {}).get("bundleSha256")
        if usable and not on_a_word:
            # The later word is taken, and what it does not hold of the
            # earlier account is SAID: the engine cannot tell a job that
            # rewrote a file from damage, so it neither refuses nor goes
            # back, and it does not pass it over in silence either (a
            # third independent review, 2026-12-19). A person's word for
            # the archive already says the run was taken as it stands.
            # Every member is compared: nothing in the code names the
            # files a job that ran on always rewrites, and a guess would
            # hide a changed file behind it.
            carried = said_by_it
            prior = baseline.over or {}
            known = prior.get("held")
            # Each file as it was verified: as the account's own archive
            # holds it, and, for a file that archive already lacked or
            # held differently, as the earlier verified archive held it
            # (kept with the account). So the note that was on the
            # account's archive is said of this one for as long as it is
            # true of it, a file that is back as it was first verified is
            # not said to differ, and what this archive lacks of the
            # archive between is said as well. (The note was on the
            # record and the store could not take its account: the next
            # decision compared the archive with the one between alone,
            # found nothing, and took the note off. And compared with the
            # first archive alone, a verified file the archive between
            # had gained was lost in silence. Two independent reviews,
            # 2026-12-19.)
            missing, changed, held = _against(
                {**{shown(member, run_id): digest
                    for member, digest in baseline.members.items()},
                 **(known if isinstance(known, dict) else {})},
                carried, run_id)
            if isinstance(known, dict) and not any(name in known for name in held):
                # Every file of the earlier note is back as it was
                # verified: that departure is over, and what is said now
                # is said of the archive it is a departure from, the
                # account's own, from now. (The note kept naming the
                # first archive for a file that one never held, and the
                # log said to compare the two; a third independent
                # review, 2026-12-19.)
                prior = {}
            if prior and not isinstance(known, dict):
                # A note kept without what its files were verified as:
                # said as it was found, with what this archive adds.
                found.over = {**prior, "missing": sorted(
                    {*prior.get("missing", []), *missing}), "changed": sorted(
                    {*prior.get("changed", []), *changed})}
            elif missing or changed:
                # ``earlier`` stays the archive that was verified first.
                found.over = {
                    "earlier": {"bundlePath": baseline.bundle_path,
                                "bundleSha256": baseline.bundle_sha256},
                    **prior, "missing": missing, "changed": changed,
                    "held": held}
    elif usable and (baseline is None or not baseline.bundle_path):
        # No account, or one of no archive (the parts alone): the archive
        # the record names is the one earlier word about every file the
        # parts do not prove, and what the parts proved wins. An archive of
        # this run that is at the path under ANOTHER digest than recorded
        # (compressed again in place, as packaging over the usual name
        # left it) is that word too: passed over, nothing stood against
        # the directory as it is now, and a run that had lost its weights
        # was packaged beside the archive that held them (an independent
        # review, 2026-12-19).
        for member, digest in said_by_it.items():
            found.established.setdefault(member, digest)
        found.basis = found.basis or (ACCEPTED if on_a_word else RECORDED)
        # The account is of the bytes it was read from. Where those are not
        # the recorded ones and were taken (the same members, more, or
        # nothing to compare them with), it names them, so it is never
        # taken for an account of the recorded archive.
        found.of_path, found.of_sha256 = theirs.path, (
            theirs.sha256 if found.unavailable is not None and found.replaced is None
            else (named or {}).get("bundleSha256"))
    elif (speaks and not usable and not first_word and baseline is not None
          and not baseline.bundle_path and baseline.basis == PARTS):
        # Only the parts speak, and the record names an archive that
        # cannot be consulted: no word is left for the files the parts do
        # not prove.
        unspoken = sorted(shown(member, run_id) for member in today
                          if member not in found.established)
    if (not speaks and not first_word and named is not None
            and (baseline is None or not baseline.bundle_path)):
        # The record names no archive now, and the one it named last does
        # not speak (its evidence was found not ready, not left to a
        # retry). Where nothing in the store says what that archive held
        # (the account could not be written, or was lost), the record's
        # own list of it does: it went with the pair when the pair was
        # withheld. Without it, nothing was established, and the run as it
        # is now was published as if it were what had been verified: a
        # replacement withheld for lacking a verified file was the
        # evidence on the next pass (an independent review, 2026-12-19,
        # follow-up to E4).
        receipt, _unusable = receipt_list(
            named, run_id, runs=runs_of_the_job(
                real, run_id, archive=theirs, baseline=baseline))
        if receipt:
            for member, digest in receipt.items():
                found.established.setdefault(member, digest)
            found.basis = found.basis or RECORDED
            if not found.of_path:
                found.of_path = str(named.get("bundlePath"))
                found.of_sha256 = named.get("bundleSha256")
    if not behind and baseline is not None and baseline.over and not on_a_word:
        # Kept with the account it was found for. A person's word for the
        # archive says the run was taken as it stands, and that is said
        # in its own place.
        found.over = baseline.over
    found.lost = lost_from(found.established, today)
    if unspoken or (behind and not usable and not first_word):
        found.never = set()
        found.nothing_to_go_by = (
            f"the archive the record names ({theirs.path}) "
            + ("is not there" if theirs.missing else "cannot be read")
            + (", and the retained parts of the run do not say what "
               + ", ".join(f"'{one}'" for one in unspoken[:5])
               + (f", and {len(unspoken) - 5} more" if len(unspoken) > 5 else "")
               + " held" if unspoken else
               ", and what is on record of the run's evidence is an "
               "earlier archive's: nothing says what this one verified "
               "beyond it"))
        return found
    if not found.established:
        # With nothing established, an archive the record withheld is not
        # returned to because the directory happens to match it again.
        found.never = {
            (os.path.realpath(str(one["bundlePath"])), one.get("bundleSha256"))
            for one in withheld
            if isinstance(one, dict) and one.get("bundlePath")}
        if speaks and not found.intact and not first_word and not usable:
            # The record named an archive, its bytes cannot be read, and
            # nothing else says what the run held: the directory as it is
            # now is no comparison, and an archive of it would call
            # unverified files verified.
            found.nothing_to_go_by = (
                f"the archive the record names ({theirs.path}) "
                + ("is not there" if theirs.missing else "cannot be read")
                + ", and nothing else on record says what the run held")
    return found


def decide(found: Survey, *, must_hold=(), must_be_complete: bool = False,
           log=None, patience: float | None = None) -> Decision:
    """The evidence of the run ``found`` is a survey of, by the rule above.
    ``patience``: how long a publication waits for another publisher of
    the same run (``evidence_publication.publish``).

    Raises ``evidence_publication.EvidenceNotPublished`` when the
    directory is supported and its files still make no verified archive
    (an unusable ledger), and whatever a write that can pass raises.
    Nothing in the run is changed or replaced, and no record is written:
    the caller writes the decision."""
    real, run_id, theirs = found.packaged, found.run_id, found.theirs
    recorded = (found.named or {}).get("bundleSha256")
    # What a publisher that was stopped left beside the run is settled by
    # whoever decides next: it is no file of the run, and was never
    # anybody's evidence.
    evidence_archives.settle_interrupted(
        real, digest_of=bundles.sha256_file, log=log,
        reads_whole=bundles.reads_whole)

    def result(**said) -> Decision:
        evidence = said.get("evidence")
        over = None
        if found.over and evidence:
            at = os.path.realpath(str(evidence.get("bundlePath")))
            earlier = found.over.get("earlier") or {}
            try:
                the_earlier_one = at == os.path.realpath(str(earlier.get("bundlePath")))
            except (ValueError, OSError):
                the_earlier_one = False
            if found.of_path and at == os.path.realpath(str(found.of_path)):
                over = found.over
            elif not the_earlier_one:
                # The evidence is ANOTHER archive than the one the
                # departure was found for, verified against that one: the
                # note goes with the run's evidence, and is of the archive
                # that is the evidence now. What THAT one does not hold of
                # what was verified, with the earlier archive still the
                # earlier one; a file that is back as it was verified is
                # no departure, and a note with nothing left to say is
                # not written. (The note used to stay behind with the
                # archive it was first found for. A run that gained a
                # file before its first decision was given a new archive,
                # ready, with no word that it lacked a verified file; and
                # so was every run whose first decision could not finish.
                # Two independent reviews, 2026-12-19.)
                over = _departs(found.over, said.get("members"), found.run_id)
        # A note of the archive put at the recorded path is said only where
        # that archive, those very bytes, IS the evidence: one that was not
        # taken (a new archive was published from the directory instead) was
        # said to have been "taken as the run's evidence", and the note
        # differed by which route decided first (a second independent
        # review, 2026-12-19).
        taken = (said.get("state") == readiness.READY and theirs is not None
                 and isinstance(evidence, dict)
                 and os.path.realpath(str(evidence.get("bundlePath")))
                 == os.path.realpath(theirs.path)
                 and evidence.get("bundleSha256") == theirs.sha256)
        return Decision(established=found.established, basis=found.basis,
                        unavailable=found.unavailable, over=over,
                        uncompared=found.uncompared if taken else None,
                        gained=found.gained if taken else None, **said)

    if found.nothing_to_go_by:
        return result(state=readiness.UNCONFIRMED, outcome=readiness.UNCONFIRMED,
                      reasons=[found.nothing_to_go_by], affected_files=[],
                      stale=[(None, found.nothing_to_go_by)])

    replaced_reasons, replaced_files = (
        _replacement_sentences(found.replaced) if found.replaced else ([], []))
    if not found.lost:
        stale = found.stale(must_hold=must_hold,
                            must_be_complete=must_be_complete)
        stale = [*stale, *zip(replaced_files, replaced_reasons)]
        seen: dict = {}
        evidence, reused = evidence_publication.publish(
            real, must_hold=must_hold, must_be_complete=must_be_complete,
            log=log, established=found.established, never=found.never,
            hashed=found.hashed, seen=seen,
            prefer=(theirs.path if theirs is not None and found.current
                    else None),
            patience=patience)
        same_path = theirs is not None and os.path.realpath(
            str(evidence["bundlePath"])) == os.path.realpath(theirs.path)
        if same_path and (not recorded or recorded == evidence.get("bundleSha256")):
            outcome = "kept"
        elif same_path:
            outcome = "reconciled"
        else:
            outcome = "corrected" if (stale or found.named) else "packaged"
            if theirs is not None and not stale:
                stale = [(None, "a later archive of the run is there ("
                                f"{os.path.basename(str(evidence['bundlePath']))})")]
        return result(state=readiness.READY, outcome=outcome, evidence=evidence,
                      reused=reused, members=seen.get("members"), stale=stale)

    # Rule 2: the directory does not hold what was verified.
    reasons, files = found.account()
    # And where the archive at the recorded path was put in place of the
    # one the record named, what it does not hold of the record's receipt.
    reasons = [*reasons, *replaced_reasons]
    files = [*files, *(one for one in replaced_files if one not in files)]
    # What the pipeline's ledger itself shows of the loss is said with it.
    try:
        ledger_says = evidence_publication._ledger_account(
            real, (bundles._pipeline_evidence_directories(real)
                   if os.path.isfile(os.path.join(real, "pipeline.json"))
                   else None),
            must_hold=must_hold, must_be_complete=True)
    except Exception as exc:  # noqa: BLE001 - a ledger that cannot be used
        ledger_says = [("pipeline.json", "the pipeline's ledger cannot be "
                                         f"used ({type(exc).__name__}: {exc})")]
    for file, sentence in ledger_says:
        if sentence not in reasons:
            reasons.append(sentence)
        if file and file not in files:
            files.append(file)
    names = [name for _generation, name in reversed(
        evidence_archives._complete(os.listdir(real)))]
    candidates = [os.path.join(real, name) for name in names]
    for path in ((found.named or {}).get("bundlePath"), found.baseline_archive):
        if path and os.path.realpath(str(path)) not in {
                os.path.realpath(one) for one in candidates}:
            candidates.append(str(path))
    for path in candidates:
        one = found.archive(path)
        # (An archive the record withheld is a candidate like any other
        # here: it was withheld because a decision was not ready, and one
        # that holds everything established is the run's evidence. The
        # list of archives never to return to is only kept where nothing
        # is established, which is not this rule.)
        if (not one.is_of(run_id)
                or (must_be_complete
                    and not evidence_publication.content_complete(one.meta))
                or any(one.carried.get(member) != digest
                       for member, digest in found.established.items())):
            continue
        receipt = evidence_publication._receipt_of(one.path, real)
        same_path = theirs is not None and os.path.realpath(
            one.path) == os.path.realpath(theirs.path)
        return result(
            state=readiness.READY,
            outcome=("reconciled" if same_path and recorded
                     and recorded != one.sha256 else "keptAgainstTheRun"),
            evidence=receipt, reused=True, members=run_members(one.carried),
            reasons=reasons, affected_files=files,
            no_word_packages=bool(ledger_says),
            discrepancy={"reasons": reasons, "affectedFiles": files,
                         "kinds": sorted(set(found.lost.values()))})
    # A file with other bytes is a person's to decide; but a directory
    # whose ledger makes no archive at all is not one any word can have
    # packaged as it stands: its files are put back first.
    # The archive put at the recorded path in place of the one the record
    # named, holding a listed file with other bytes than listed, is a file
    # with other bytes too: putting the run's files back does not answer
    # it, and a person decides.
    changed = ("changed" in found.lost.values()
               or bool((found.replaced or {}).get("changed")))
    state = (readiness.UNCONFIRMED if changed and not ledger_says
             else readiness.INCOMPLETE)
    return result(state=state, outcome=state, reasons=reasons,
                  affected_files=files, no_word_packages=bool(ledger_says))
