"""One rule for publishing a run's evidence archive, whoever asks.

The controller when a run finishes, the repair when the archive on record
no longer holds the run, and a person or the app asking on demand all
publish through :func:`publish`:

1. **Reuse.** The run's evidence archive by the name rule
   (``evidence_archives``) is read back and held to the run as it is now
   (:func:`account_of`). One that holds it is returned as it is: nothing is
   written, and its path and digest stay what every record says.
2. **Else a distinct, immutable archive.** A candidate is made in scratch
   beside ``runs/``, where no listing looks, and validated THERE: what it
   says of its own completeness, the pipeline's ledger, the runs it must
   hold, and every member against the files. Only a candidate that passes
   is given a name in the run, by the step that fails where a file already
   is (``sharding.add_never_replace``), with a generation above every one
   present. Nothing is ever written over.
3. **Else nothing.** A candidate that fails is discarded with its scratch,
   the archives that were there stay as they were, and
   :class:`EvidenceNotPublished` says why, file by file.

Before 2026-12-18 the three differed: packaging on demand wrote over the
usual name (a path a record named with a digest came back with other
bytes), and the repair recorded its archive as soon as the packager
returned (a pipeline with no usable ledger got an archive of the pipeline
directory alone, called corrected). External review 2026-12-18, C3 and C4.
"""
from __future__ import annotations

import os
import shutil
import tarfile
import tempfile
import time

from . import bundles, evidence_archives, sharding


#: Stages whose work is not a run directory of their own: ``promote``
#: mints agents, which the ledger names one by one. Every other stage
#: (``experiment.pipeline_workflow``) ends with the directory it wrote.
STAGES_WITHOUT_A_RUN = frozenset({"promote"})


class EvidenceNotPublished(Exception):
    """No verified archive of the run could be published, for a reason
    that trying again will not change: the run's own files do not make
    one. ``reasons`` are sentences; ``affected_files`` are paths relative
    to the run directory (``../<run>/<file>`` for a pipeline's other
    runs). A failure that can pass (no room, a write error) is not this:
    it is raised as it was."""

    def __init__(self, message: str, *, reasons: list[str],
                 affected_files: list[str]):
        super().__init__(message)
        self.reasons = reasons
        self.affected_files = affected_files


def _ledger_account(real: str, info, *, must_hold, must_be_complete: bool
                    ) -> list[tuple[str | None, str]]:
    """What a pipeline's ledger says against publishing its archive."""
    said: list[tuple[str | None, str]] = []
    directories, missing, disposition = info if info is not None else ([], [], None)
    packaged = {real, *directories}
    for need in must_hold:
        if os.path.realpath(need) in packaged:
            continue
        said.append((
            "pipeline.json",
            "the pipeline's ledger does not name the run "
            f"'{os.path.basename(os.path.normpath(need))}', which the "
            "record says is this pipeline's: an archive made from it would "
            "not hold that run"))
    if not must_be_complete or info is None:
        return said
    for message in missing:
        said.append(("pipeline.json", f"the pipeline's ledger: {message}"))
    ledger = sharding._read_json_object(os.path.join(real, "pipeline.json")) or {}
    if disposition not in ("completed", "aborted"):
        said.append(("pipeline.json",
                     "the pipeline's ledger does not say how the chain "
                     f"ended (disposition: {disposition!r})"))
    stages = ledger.get("stages")
    if not isinstance(stages, list) or not stages:
        said.append(("pipeline.json",
                     "the pipeline's ledger declares no stages"))
    elif disposition == "completed":
        results = ledger.get("stageResults")
        results = results if isinstance(results, dict) else {}
        resolved = bundles.resolve_ledger(ledger, real).get("stageResults")
        resolved = resolved if isinstance(resolved, dict) else {}
        for stage in stages:
            entry = results.get(stage)
            if not isinstance(entry, dict) or entry.get("status") != "completed":
                said.append(("pipeline.json",
                             f"the pipeline's ledger says the chain "
                             f"completed, and records no completed "
                             f"'{stage}' stage"))
                continue
            if stage in STAGES_WITHOUT_A_RUN:
                continue
            # A completed stage's output is a run directory of its own (a
            # fourth review of the controller, 2026-12-19, D1: a stage that
            # read "completed" and named no directory, or an empty one, was
            # passed, and its whole output was absent from an archive
            # called complete).
            where = (resolved.get(stage) or {}).get("runDirectory")
            if not isinstance(where, str) or not where:
                said.append(("pipeline.json",
                             f"the pipeline's ledger records the '{stage}' "
                             "stage as completed, and names no run "
                             "directory for it"))
            elif os.path.isdir(where) and not any(
                    files for _path, _dirs, files in os.walk(where)):
                said.append(("pipeline.json",
                             f"the run directory the pipeline's ledger "
                             f"names for its completed '{stage}' stage "
                             f"('{os.path.basename(os.path.normpath(where))}"
                             "') holds no file"))
    return said


def account_of(bundle_path: str, directory: str, *, must_hold=(),
               must_be_complete: bool = False,
               expected_sha256: str | None = None,
               read: tuple[dict | None, dict] | None = None,
               hashed: dict | None = None
               ) -> tuple[list[tuple[str | None, str]], dict | None]:
    """Why ``bundle_path`` is not a verified archive of ``directory`` as it
    is now, as ``(file, sentence)``, and the archive's own document. An
    empty account is a verified archive.

    Always: the archive is readable, is an archive of this run, and holds
    every file of every directory the packager walks (the run, and for a
    pipeline each run its ledger names) with the same bytes, and no file
    of them that is not there. ``must_hold``: run directories the archive
    must hold whatever the ledger says (the merged run a split pipeline's
    record names). ``must_be_complete``, for a run a record says
    succeeded: the archive does not call itself incomplete or a failure's,
    and a pipeline's ledger is usable, says how the chain ended, and
    records every declared stage of a completed chain.

    ``read``: the archive as a caller already read it
    (``bundles.read_evidence_archive``); ``hashed``: the directories as a
    caller already hashed them (``bundles.run_directory_hashes``). One
    decision holds several archives to the same directories."""
    real = os.path.realpath(directory)
    run_id = os.path.basename(real.rstrip(os.sep))
    try:
        if expected_sha256 and bundles.sha256_file(bundle_path) != expected_sha256:
            return [(None, f"the archive {bundle_path} does not have the "
                           "digest the record names for it")], None
        meta, carried = (read if read is not None
                         else bundles.read_evidence_archive(bundle_path))
    except (OSError, EOFError, ValueError, tarfile.TarError) as exc:
        return [(None, f"the archive {bundle_path} cannot be read "
                       f"({type(exc).__name__}: {exc})")], None
    said: list[tuple[str | None, str]] = []
    if meta is None:
        return [(None, f"the archive {bundle_path} carries no "
                       "steerlab-evidence.json")], None
    if meta.get("runID") != run_id:
        said.append((None, f"the archive says it is of run "
                           f"{meta.get('runID')!r}, not '{run_id}'"))
    info = (bundles._pipeline_evidence_directories(real)
            if os.path.isfile(os.path.join(real, "pipeline.json")) else None)
    if info is None and any(os.path.realpath(need) != real for need in must_hold):
        said.append(("pipeline.json",
                     "the pipeline has no ledger (pipeline.json): an archive "
                     "made now would hold the pipeline's own directory and "
                     "none of its runs"))
    else:
        said.extend(_ledger_account(real, info, must_hold=must_hold,
                                    must_be_complete=must_be_complete))
    if must_be_complete and not content_complete(meta):
        missing = meta.get("missingEvidence")
        said.append((None, "the archive says its evidence is incomplete"
                           + (": " + "; ".join(str(one) for one in missing)
                              if isinstance(missing, list) and missing else "")))
    directories = info[0] if info is not None else []
    known = {run_id}
    for source in [real, *directories]:
        source_id = os.path.basename(source.rstrip(os.sep))
        known.add(source_id)
        for relative, sentence in bundles.run_differences(
                meta, carried, source, hashed=hashed):
            said.append((relative if source == real
                         else f"../{source_id}/{relative}",
                         sentence if source == real
                         else f"run '{source_id}': {sentence}"))
    strangers = sorted({name.split("/")[1] for name in carried
                        if name.startswith("runs/") and name.count("/") >= 2
                        and name.split("/")[1] not in known})
    for stranger in strangers:
        said.append((None, f"the archive holds the run '{stranger}', which "
                           "is no part of this run as it is now"))
    return said, meta


def content_complete(meta: dict | None) -> bool:
    """Whether an archive's own document calls it complete evidence."""
    return (isinstance(meta, dict) and meta.get("evidenceComplete") is not False
            and not meta.get("failure") and not meta.get("missingEvidence"))


def _receipt_of(path: str, real: str) -> dict:
    """The packager's receipt for an archive that is already there."""
    receipt = bundles.inspect_bundle(path)
    receipt["runDirectory"] = real
    return receipt


def _refusal(run_id: str, said: list[tuple[str | None, str]], kept: str | None
             ) -> EvidenceNotPublished:
    reasons = [sentence for _file, sentence in said]
    shown = "; ".join(reasons[:5]) + (
        f"; and {len(reasons) - 5} more" if len(reasons) > 5 else "")
    return EvidenceNotPublished(
        f"no verified archive of run '{run_id}' can be made from its files "
        f"as they are: {shown}. Nothing was published"
        + (f", and the archive that was there ({kept}) is left as it is"
           if kept else ""),
        reasons=reasons,
        affected_files=sorted({file for file, _sentence in said if file}))


class _AnotherIsThere(Exception):
    """Raised through :func:`_name_never_replace` by its ``first``: another
    publisher's archive holds the run, and this one is not named."""

    def __init__(self, receipt: dict):
        super().__init__(receipt.get("bundlePath"))
        self.receipt = receipt


#: How long a publisher that holds a name waits for one that took a lower
#: name before it, to see whether theirs is the same archive. A name is
#: held only while the archive is linked or copied under it.
PUBLICATION_WAIT_SECONDS = 120.0

#: How many names a publisher tries before it gives up: each collision is
#: another publisher's archive, which is looked at, so more than a few
#: means a name that can never be taken.
PUBLICATION_NAME_ATTEMPTS = 50

#: And for one that nothing here can show to be alive (its marker is from
#: another machine): it may have been stopped an hour ago, and its marker
#: says so only when it is six hours old. It is given the time a link
#: takes, and no longer.
PUBLICATION_WAIT_ELSEWHERE_SECONDS = 5.0


def _wait_for(names, patience: float) -> None:
    """Wait while ``names(here=...)`` still lists a publisher at work:
    ``patience`` seconds at most for one known to be alive on this
    machine, and the shorter of that and
    :data:`PUBLICATION_WAIT_ELSEWHERE_SECONDS` for any other."""
    began = time.monotonic()
    while True:
        waited = time.monotonic() - began
        if not ((waited < patience and names(here=True))
                or (waited < min(patience, PUBLICATION_WAIT_ELSEWHERE_SECONDS)
                    and names(here=False))):
            return
        time.sleep(0.05)


def _name_never_replace(made: str, final: str, *, first=None) -> bool:
    """Give the validated archive ``made`` the name ``final`` in its run,
    never replacing a file and never leaving a part-written file under a
    name a reader chooses by. Returns whether it was named: False means
    the name is another's, which is left exactly as it is. ``first``: run
    once the name is held and before anything is created under it; what it
    raises ends the publication with nothing created.

    The name's marker is held throughout (``evidence_archives``), so the
    name is nobody's evidence until the archive is whole and synced. A
    hard link fails where a file is, and the name appears with every byte
    behind it. On a filesystem that makes none, the name is created
    exclusively and the bytes copied into it: for as long as that takes,
    and after a kill in the middle of it, the earlier archive is still
    the run's evidence (a fourth review of the controller, 2026-12-19,
    D6). A rename that refuses to replace is not to be had everywhere, and
    not on the cluster filesystem this runs on."""
    try:
        token = evidence_archives.begin_publishing(
            final, sha256=bundles.sha256_file(made), bytes=os.path.getsize(made))
    except FileExistsError:
        return False
    whole = created = False
    try:
        if first is not None:
            first()
        try:
            os.link(made, final)
        except FileExistsError:
            return False
        except OSError:
            try:
                descriptor = os.open(
                    final, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                return False
            created = True
            try:
                landing = os.fdopen(descriptor, "wb")
            except BaseException:
                os.close(descriptor)
                raise
            with landing:
                # Said before the first byte: from here the file is this
                # publication's own to remove if it is cut short.
                evidence_archives.created_by_publisher(final, token)
                with open(made, "rb") as staged:
                    shutil.copyfileobj(staged, landing, 1024 * 1024)
                landing.flush()
                os.fsync(landing.fileno())
        whole = True
    finally:
        # A file that was there first, or that this publication did not
        # say it created, is not removed by it: only its marker goes.
        ours = evidence_archives.end_publishing(
            final, token, whole=whole, created=created,
            reads_whole=bundles.reads_whole)
        if whole and not ours:
            # The name was given up under this publication while it went
            # on, and the archive is whole: the name is its own.
            evidence_archives.whole_after_all(
                final, bundles.sha256_file, bundles.reads_whole)
    if not os.path.isfile(final):
        # A reader took this publisher for gone and settled what it was
        # writing while the copy went on: the file was set aside, and no
        # archive is under the name, whether or not the marker was still
        # this publisher's when it ended. Nothing was published; the
        # candidate is still there for the next name.
        return False
    os.unlink(made)
    return True


def _short_of(carried: dict, established: dict) -> list[tuple[str | None, str]]:
    """What ``carried`` (an archive's members) lacks of ``established``."""
    return [(None, f"the archive does not hold '{member}' as the run's "
                   "evidence was last verified to hold it")
            for member, digest in sorted(established.items())
            if carried.get(member) != digest]


def publish(directory: str, *, must_hold=(), must_be_complete: bool = False,
            log=None, established: dict | None = None, never=(),
            hashed: dict | None = None, seen: dict | None = None,
            prefer: str | None = None,
            patience: float | None = None) -> tuple[dict, bool]:
    """The verified evidence archive of ``directory``: the one that is
    there when it holds the run, else a new one beside it. Returns the
    packager's receipt for it (``bundlePath``, ``bundleSha256``, and the
    rest) and whether an archive that was already there was reused.

    ``established``: members (archive name to SHA-256) the run's evidence
    was verified to hold before (``evidence_decision``); an archive that
    lacks one, or holds it with other bytes, is neither reused nor
    published. ``never``: ``(real path, digest or None)`` of archives that
    are not to be reused whatever they hold (ones a record withheld; None
    is any bytes at that path). ``seen``: a
    dict the members of the archive returned are put in, under
    ``"members"``. ``prefer``: the archive the run's record names. Where
    the highest generation does not hold the run, it is looked at next,
    and answered when it does: a later archive that is there and is not
    the run's evidence
    (one a person asked for and that was altered before it was adopted) is
    no reason to make the record's archive a second time (an independent
    review, 2026-12-19).

    Two publishers at once name one archive between them. Each takes its
    name before it creates anything under it, and a name is always above
    every name taken, so the one with the higher name looks at what the
    other made (waiting while it is still being named,
    :data:`PUBLICATION_WAIT_SECONDS` at most) and answers with that
    archive when it holds the run, naming nothing of its own.
    ``patience``: a shorter wait, in seconds, for a caller that holds
    something others need while it waits (the controller's pass). Only a
    publisher that is known to be alive on this machine is waited for
    that long: one that nothing here can show to be alive is given
    :data:`PUBLICATION_WAIT_ELSEWHERE_SECONDS` (an independent review,
    2026-12-19: a marker from another machine held the controller's pass
    for the whole two minutes, each time the run was decided). When the
    wait ends the publisher writes its own archive under its own name: a
    duplicate, and never a replacement.

    Raises :class:`EvidenceNotPublished` when the run's files do not make
    a verified archive, and whatever the packager or the filesystem raised
    when the archive could not be written (which can pass). Either way
    nothing in the run is added, changed, or replaced."""
    _log = log or (lambda *_: None)
    real = os.path.realpath(directory)
    if not os.path.isdir(real):
        raise bundles.BundleError(f"run directory not found: {directory}")
    run_id = os.path.basename(real.rstrip(os.sep))

    established = established or {}
    # What a publisher that was stopped left here is settled first: a
    # part-written file goes, and an archive that was whole is read below
    # like any other that is there.
    evidence_archives.settle_interrupted(
        real, digest_of=bundles.sha256_file, log=log,
        reads_whole=bundles.reads_whole)

    def current(name: str | None = None) -> tuple[str | None, list, dict | None]:
        if name is None:
            name = evidence_archives.run_evidence_archive(os.listdir(real))
        said = evidence_archives.evidence_archive_name(name) if name else None
        if not said or said["partial"]:
            return None, [], None
        path = os.path.join(real, name)
        try:
            read = bundles.read_evidence_archive(path)
            digest = bundles.sha256_file(path)
        except (OSError, EOFError, ValueError, tarfile.TarError) as exc:
            return name, [(None, f"the archive {path} cannot be read "
                                 f"({type(exc).__name__}: {exc})")], None
        account, meta = account_of(path, real, must_hold=must_hold,
                                   must_be_complete=must_be_complete,
                                   read=read, hashed=hashed)
        account = [*account, *_short_of(read[1], established)]
        if not account and any(
                os.path.realpath(path) == withheld and said_digest in (None, digest)
                for withheld, said_digest in never):
            account = [(None, f"the archive {path} was withheld by the "
                              "run's record: it is not returned to")]
        if not account and seen is not None:
            seen["members"] = {member: value for member, value
                               in read[1].items() if member.startswith("runs/")}
        return name, account, meta

    there, account, there_meta = current()
    if there is not None and not account:
        return _receipt_of(os.path.join(real, there), real), True
    if prefer and os.path.dirname(os.path.realpath(prefer)) == real:
        # The highest generation does not hold the run. The record's own
        # archive, where it is a settled archive of this run, is answered
        # as it is when it does.
        theirs = os.path.basename(os.path.realpath(prefer))
        if theirs != there and theirs in evidence_archives.settled(
                os.listdir(real)) and (
                evidence_archives.evidence_archive_name(theirs) or {}
                ).get("runId") == run_id:
            named, mine, _meta = current(theirs)
            if named is not None and not mine:
                return _receipt_of(os.path.join(real, named), real), True
    if there is not None:
        _log(f"the archive of run '{run_id}' that is there ({there}) does "
             "not hold the run as it is now ("
             + "; ".join(sentence for _file, sentence in account[:3])
             + ("; …" if len(account) > 3 else "") + "): making another")
    patience = (PUBLICATION_WAIT_SECONDS if patience is None
                else max(0.0, float(patience)))
    scratch_root = os.path.join(os.path.dirname(real),
                                sharding.MERGE_STAGING_DIRNAME)
    os.makedirs(scratch_root, exist_ok=True)
    own = tempfile.mkdtemp(prefix=f"archive-{run_id}.", dir=scratch_root)
    try:
        made = os.path.join(own, f"{run_id}{evidence_archives.SUFFIX}")
        with sharding.kept_from_the_sweep(own):
            try:
                evidence = bundles.package_evidence(real, output_path=made)
            except bundles.BundleError as exc:
                # The packager's own refusal is about the run's files.
                raise _refusal(run_id, [(None, str(exc))], there) from exc
            # Validated HERE, in scratch: a candidate has no name a reader
            # can find until it has passed.
            if bundles.sha256_file(made) != evidence.get("bundleSha256"):
                raise OSError(f"the archive written at {made} does not have "
                              "the digest its packager gave for it")
            read = bundles.read_evidence_archive(made)
            said, meta = account_of(made, real, must_hold=must_hold,
                                    must_be_complete=must_be_complete,
                                    read=read, hashed=hashed)
            said = [*said, *_short_of(read[1], established)]
            if not said and content_complete(there_meta) and not content_complete(meta):
                said = [(None, "the run's files no longer make a complete "
                               "archive, and a complete one is there: an "
                               "incomplete archive never supersedes it")]
            if said:
                raise _refusal(run_id, said, there)
            def settled_below(final: str) -> None:
                # This publisher holds ``final``. One that took a lower
                # name did so before, and may be naming the same archive:
                # it is waited for, and what it made is looked at.
                _wait_for(lambda here: evidence_archives.being_published(
                    real, below=os.path.basename(final), here=here), patience)
                theirs, account, _meta = current()
                if (theirs is not None and not account
                        and theirs != os.path.basename(final)):
                    raise _AnotherIsThere(
                        _receipt_of(os.path.join(real, theirs), real))

            tried: list[str] = []
            while True:
                # Read again after a collision: the name is one above what
                # is there NOW.
                final = os.path.join(real, evidence_archives.next_archive_name(
                    run_id, os.listdir(real)))
                tried.append(os.path.basename(final))
                if len(tried) > PUBLICATION_NAME_ATTEMPTS or tried.count(
                        tried[-1]) > 3:
                    # A name that is another's and is never counted as
                    # taken (a file that differs from it only by case, on a
                    # filesystem that folds case) would be chosen for ever.
                    raise OSError(
                        f"no name could be taken for a new archive of run "
                        f"'{run_id}' in {real}: {tried[-1]} is another "
                        "writer's and is not listed as an archive of the "
                        f"run (tried {len(tried) - 1} time(s))")
                try:
                    if _name_never_replace(
                            made, final, first=lambda: settled_below(final)):
                        break
                except _AnotherIsThere as other:
                    # Theirs holds the run: this candidate is dropped, and
                    # nothing was created under the name it had taken.
                    _log(f"another publisher's archive of run '{run_id}' "
                         f"holds the run ({os.path.basename(other.receipt['bundlePath'])}): "
                         "it is the answer, and no second one is named")
                    return other.receipt, True
                # The name was another publisher's. It is waited for like
                # one below, and taken when it holds the run.
                _wait_for(lambda here: [
                    name for name in evidence_archives.being_published(
                        real, here=here) if name == os.path.basename(final)],
                    patience)
                theirs, account, _meta = current()
                if theirs is not None and not account:
                    return _receipt_of(os.path.join(real, theirs), real), True
        evidence["bundlePath"] = final
        if seen is not None:
            seen["members"] = {member: value for member, value
                               in read[1].items() if member.startswith("runs/")}
        return evidence, False
    finally:
        shutil.rmtree(own, ignore_errors=True)


def _is_inside(target: str, tree: str) -> bool:
    """Whether ``target`` would be a file somewhere under ``tree``, by what
    the directories ARE and not how they are spelled: a path through a
    link, or in another case on a filesystem that ignores case, is the
    same directory. Ancestors that do not exist yet are passed over; a
    tree that does not exist yet has only its spelling to go by."""
    if not os.path.exists(tree):
        # Without regard to case: whether the filesystem tells two cases
        # apart cannot be asked of a directory that is not there.
        where = os.path.realpath(target).casefold()
        under = os.path.realpath(tree).casefold()
        return where.startswith(under.rstrip(os.sep) + os.sep)
    # The path as it is written, and the path it comes to: a folder that
    # is a link to one inside the tree has no written ancestor that is the
    # tree, and the file lands inside it all the same.
    written = os.path.dirname(os.path.abspath(target))
    for current in (written, os.path.realpath(written)):
        while True:
            try:
                if os.path.samefile(current, tree):
                    return True
            except OSError:
                pass
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent
    return False


def _listing_trees(listed_under) -> list[str]:
    """The directories ``listed_under`` comes to: each as it is spelled and
    with ``~`` and variables expanded (the listings read the expanded one),
    and the real directory of every link directly under it (a run linked
    into the runs directory is listed as a run, and its files are where
    the link points)."""
    trees: list[str] = []
    for one in listed_under:
        for spelled in dict.fromkeys(
                (str(one), os.path.expanduser(os.path.expandvars(str(one))))):
            trees.append(spelled)
            try:
                with os.scandir(spelled) as entries:
                    trees.extend(os.path.realpath(entry.path) for entry in entries
                                 if entry.is_symlink() and entry.is_dir())
            except OSError:
                pass
    return trees


def publish_at(directory: str, output_path: str, *, listed_under=(),
               must_hold=()) -> dict:
    """An archive of ``directory`` at a path the caller names, outside the
    rule above: it is nobody's evidence by name. Made in scratch beside
    the target and put there by the step that never replaces a file; a
    file already at ``output_path`` is left as it is, and that is said.
    The receipt's ``bundlePath`` is the path that was written.

    ``listed_under``: the directories the listings read (the server's runs
    directory). Everything under them is read as a run or as evidence, so
    nothing a caller names is put there. Where none is given, the folder
    the run is in stands for them, for evidence names alone. ``must_hold``:
    run directories the run's archive holds whatever its ledger says.

    Refused before anything is created."""
    target = os.path.abspath(output_path)
    real = os.path.realpath(directory)
    listed = _listing_trees(listed_under)
    if os.path.basename(target).endswith(evidence_archives.SUFFIX):
        # The listings find evidence by name: every file with this ending
        # anywhere under the runs directory is offered by housekeeping,
        # and a run's listing takes the highest generation in its
        # directory whatever run the name gives (a third review of this
        # change, 2026-12-18: only the run's own name inside the run was
        # refused). A file put there under such a name would be offered
        # as evidence without having passed the rule above.
        for tree in listed or (os.path.dirname(real),
                               os.path.dirname(os.path.abspath(directory))):
            if _is_inside(target, tree):
                raise bundles.BundleError(
                    f"{output_path} has the ending evidence archives are "
                    f"found by ({evidence_archives.SUFFIX}), under {tree}, "
                    "where the listings look: an archive is published "
                    "there only by the rule that verifies it. Name a path "
                    "outside that directory, or leave the path out and "
                    "take the run's own verified archive")
    # Whatever it is called: a file added to a directory the archive is
    # held to changes what the archive is of. That is the run, and for a
    # pipeline every run its ledger names, which are beside it (a reading
    # of this change, 2026-12-19: a copy put in a stage's run made the
    # next request publish another archive, with the copy inside).
    info = (bundles._pipeline_evidence_directories(real)
            if os.path.isfile(os.path.join(real, "pipeline.json")) else None)
    for held in (directory, *(info[0] if info is not None else ()), *must_hold):
        if _is_inside(target, held):
            raise bundles.BundleError(
                f"{output_path} is inside the run it would be an archive "
                f"of, or one that archive holds ({held}): a file put there "
                "changes the run, and its verified archive would no longer "
                "hold it. Name a path outside the server's runs directory, "
                "or leave the path out and take the run's own verified "
                "archive")
    for tree in listed:
        if _is_inside(target, tree):
            # Another run's folder, which the copy would change; or a new
            # folder, which the listing would show as a run, with the
            # packager's scratch in it for good if the write were cut
            # short.
            raise bundles.BundleError(
                f"{output_path} is under the server's runs directory "
                f"({tree}), where every folder is read as a run: nothing a "
                "caller names is put there. Name a path outside the runs "
                "directory, or leave the path out and take the run's own "
                "verified archive")
    if os.path.lexists(target):
        raise FileExistsError(
            f"a file is already at {output_path}: it is left as it is. "
            "Name another path, or leave the path out and take the run's "
            "own verified archive")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    own = tempfile.mkdtemp(prefix=".steerlab-archive-", dir=os.path.dirname(target))
    try:
        made = os.path.join(own, os.path.basename(target))
        evidence = bundles.package_evidence(directory, output_path=made)
        if not sharding.add_never_replace(made, target):
            raise FileExistsError(
                f"a file appeared at {output_path} while the archive was "
                "made: it is left as it is. Name another path")
        # The path that was written: ``output_path`` as given can come to
        # another place (``link/..`` is the folder above the link's own
        # for the filesystem, and the folder the link is in for abspath).
        evidence["bundlePath"] = target
        return evidence
    finally:
        shutil.rmtree(own, ignore_errors=True)
