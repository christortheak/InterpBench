"""Settlement removes only what it has read as cut short.

Three rounds of review found the settlement of a stopped publisher's
marker removing, or exposing, a file it should have left: a whole archive
whose one reading failed, a whole archive another writer had put under a
marked name, a part-written file put back under a name that was then given
up, an empty file a writer had only opened, and anything at all under a
scratch name once it was old. They had one cause, so there is one rule (a
third independent review, 2026-12-19):

    A file under an archive's name is taken from under it only when the
    marker says its publisher created it AND the file has been read, at
    that moment, as cut short: it ends before the end of its stream. It
    is not unlinked then: it is moved to a scratch name, read there once
    more, and removed later, by a pass that reads it as cut short again.
    A file that reads whole is kept. Anything else (a reading that
    failed, bytes that are not an archive's, a file nobody said they
    created) is not touched, its marker stays, and the name stays
    nobody's evidence until a later settlement can tell.

Every case here fails on the engine as it was by what that engine did.
"""
import builtins
import gzip
import hashlib
import os
import shutil
import tarfile
import time

import pytest

from steerlab_server.experiment import (bundles, catalog, evidence_archives,
                                        evidence_publication)

import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_an_archive_being_published_is_not_yet_the_runs_evidence as making

SUFFIX = ".evidence-bundle.tar.gz"
MARKER = ".publishing"
GIVEN_UP = ".withdrawn"
SCRATCH = ".writing"


def _second(run, generation=1):
    return os.path.join(
        run, f"{os.path.basename(run)}.repaired-{generation}{SUFFIX}")


def _settle(run, log=None):
    return evidence_archives.settle_interrupted(
        run, digest_of=bundles.sha256_file, reads_whole=bundles.reads_whole,
        log=log)


def _sha(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _a_whole_archive_apart(tmp_path, run, name="candidate"):
    return bundles.package_evidence(
        run, output_path=str(tmp_path / "made-apart" / f"{name}.tar.gz"))


def _part_of(made, length=3000):
    with open(made["bundlePath"], "rb") as handle:
        return handle.read()[:length]


def _beside(run, ending):
    return sorted(name for name in os.listdir(run) if name.endswith(ending))


def _exposed(run):
    """The archives a reader that goes by the name could take, and
    whether each reads whole."""
    names = evidence_archives.settled(os.listdir(run))
    return {name: bundles.reads_whole(os.path.join(run, name))
            for name in names if name.endswith(SUFFIX)}


def _reads_fail(monkeypatch, where):
    """Every opening of a file ``where`` says yes to fails, as a disk
    that answers with an I/O error does."""
    opened = builtins.open

    def failing(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, bytes, os.PathLike)) and "r" in mode \
                and where(os.fspath(file)):
            raise OSError(5, "Input/output error")
        return opened(file, mode, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", failing)


# --- a reading that failed is not a file that is cut short --------------------------------

def test_one_read_error_does_not_cost_a_run_its_only_archive(tmp_path, monkeypatch):
    """The job's own packager is stopped after its last byte, before it
    could say the digest. The archive is whole. The settlement's reading
    of it meets one I/O error: it was removed, and the log said a
    part-written file had been."""
    root, _shards, run, _whole = repaired._merged_study(tmp_path, monkeypatch)
    with monkeypatch.context() as stopped:
        stopped.setattr(evidence_archives, "whole_by_publisher",
                        lambda *args, **kwargs: None)
        stopped.setattr(evidence_archives, "end_publishing",
                        lambda *args, **kwargs: None)
        evidence = bundles.package_evidence(run)
    path = evidence["bundlePath"]
    with open(path + MARKER, encoding="utf-8") as handle:
        first, rest = handle.read().split("\n", 1)
    import json
    said = json.loads(first)
    said["pid"] = making._a_process_that_has_ended()
    with open(path + MARKER, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(said) + "\n" + rest)
    assert bundles.reads_whole(path)

    read = bundles.read_evidence_archive
    calls = []

    def once(bundle_path):
        calls.append(bundle_path)
        if len(calls) == 1:
            raise OSError(5, "Input/output error")
        return read(bundle_path)
    logged = []
    with monkeypatch.context() as flaky:
        flaky.setattr(bundles, "read_evidence_archive", once)
        _settle(run, log=logged.append)
    # The archive is there, byte for byte, and still nobody's evidence:
    # nothing could be told of it.
    assert _sha(path) == evidence["bundleSha256"]
    assert _beside(run, MARKER) == [os.path.basename(path) + MARKER]
    assert evidence_archives.run_evidence_archive(os.listdir(run)) is None
    assert not any("removed" in line for line in logged), logged
    # And the next settlement, which can read it, keeps it as what it is.
    _settle(run)
    assert _beside(run, MARKER) == []
    assert evidence_archives.run_evidence_archive(os.listdir(run)) == (
        os.path.basename(path))
    assert _sha(path) == evidence["bundleSha256"]


@pytest.mark.parametrize("marker", ["a copy's, with the digest it was to have",
                                    "the packager's own, with no digest"])
def test_a_whole_archive_under_a_stopped_publishers_name_is_never_removed(
        tmp_path, monkeypatch, marker):
    """A publisher is stopped with part of a file under its name. Before
    anything settles that, a writer that knows nothing of markers puts a
    whole archive, of other bytes, under the name. The first settlement
    recorded THAT archive as the part-written file, and removed it."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(_part_of(made, 12))
    said = ({"sha256": made["bundleSha256"],
             "bytes": os.path.getsize(made["bundlePath"])}
            if marker.startswith("a copy") else {})
    making._marked(second, created=True,
                   pid=making._a_process_that_has_ended(), **said)
    with open(os.path.join(run, "later.txt"), "w", encoding="utf-8") as handle:
        handle.write("later")
    other = _a_whole_archive_apart(tmp_path, run, "another")
    assert other["bundleSha256"] != made["bundleSha256"]
    shutil.copyfile(other["bundlePath"], second + ".coming")
    os.replace(second + ".coming", second)

    for _ in range(3):
        _settle(run)
        assert _sha(second) == other["bundleSha256"]
    # It is read as what it is: a whole archive, under no marker.
    assert _beside(run, MARKER) == []
    assert evidence_archives.run_evidence_archive(os.listdir(run)) == (
        os.path.basename(second))


@pytest.mark.parametrize("bytes_there", [
    b"twelve bytes", gzip.compress(b"a whole stream, and no archive")],
    ids=["no compressed stream", "a whole stream that is no archive"])
def test_bytes_that_are_not_read_as_cut_short_are_not_removed(
        tmp_path, monkeypatch, bytes_there):
    """Under a stopped publisher's name are bytes that are no archive's
    and are not the beginning of one either. Nothing reads them as an
    archive cut short, so nothing removes them: they stay where they are,
    marked, and nobody's evidence."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(bytes_there)
    making._marked(second, created=True, pid=making._a_process_that_has_ended())
    logged = []
    for _ in range(2):
        _settle(run, log=logged.append)
        with open(second, "rb") as handle:
            assert handle.read() == bytes_there
        assert _beside(run, MARKER) == [os.path.basename(second) + MARKER]
        assert _beside(run, GIVEN_UP) == []
        making._the_first_is_the_runs_evidence(root, run, first)
    assert any("cannot be told" in line for line in logged), logged


# --- a name is never given up over its publisher's own file ----------------------------

def test_a_part_written_file_that_could_not_be_checked_stays_hidden(
        tmp_path, monkeypatch):
    """A stopped publisher's part-written file is moved aside and looked
    at there, and that look meets an I/O error. It was put back under
    its name, the name was given up all the same, and the cut-short file
    was the run's evidence by its name, first in the listing. What is
    moved from under a name never comes back under it: it stays where it
    was moved to, as it is."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(_part_of(made))
    making._marked(second, created=True, pid=making._a_process_that_has_ended(),
                   sha256=made["bundleSha256"])
    logged = []
    with monkeypatch.context() as flaky:
        _reads_fail(flaky, lambda path: path.endswith(SCRATCH))
        _settle(run, log=logged.append)
    # Whatever it could do, no cut-short file is anybody's evidence, and
    # the name was not given up over the file.
    assert all(_exposed(run).values()), _exposed(run)
    making._the_first_is_the_runs_evidence(root, run, first)
    assert not os.path.exists(second)
    [aside] = _beside(run, SCRATCH)
    with open(os.path.join(run, aside), "rb") as handle:
        assert handle.read() == _part_of(made)
    # The name is not given up by the settlement that could not tell.
    assert _beside(run, MARKER) == [os.path.basename(second) + MARKER]
    assert _beside(run, GIVEN_UP) == []
    assert not any("no file was touched" in line or "Nothing was touched" in line
                   for line in logged), logged
    assert any(aside in line for line in logged), logged
    # The next one finds nothing under the name, and gives it up.
    _settle(run)
    assert not os.path.exists(second)
    assert _beside(run, MARKER) == []
    assert _beside(run, GIVEN_UP) == [os.path.basename(second) + GIVEN_UP]
    assert _beside(run, SCRATCH) == [aside]
    making._the_first_is_the_runs_evidence(root, run, first)
    evidence, reused = evidence_publication.publish(run)
    assert (evidence["bundlePath"], reused) == (_second(run, 2), False)
    assert bundles.reads_whole(evidence["bundlePath"])


def test_a_file_that_grows_while_it_is_settled_is_not_exposed(tmp_path, monkeypatch):
    """A publisher that is alive is taken for gone (its marker is six
    hours old by this clock; its process cannot be asked after). Its copy
    goes on while its marker is settled, and then it fails. The name was
    given up with the growing file under it, the publisher found no
    marker and left its file, and that file was the run's highest
    generation."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    token = evidence_archives.begin_publishing(
        second, sha256=made["bundleSha256"],
        bytes=os.path.getsize(made["bundlePath"]))
    descriptor = os.open(second, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    evidence_archives.created_by_publisher(second, token)
    whole = _part_of(made, 1 << 30)
    os.write(descriptor, whole[:3000])
    rename = os.rename

    def while_it_grows(source, target, *args, **kwargs):
        if str(source) == second:
            os.write(descriptor, whole[3000:3029])    # the copy goes on
        return rename(source, target, *args, **kwargs)
    with monkeypatch.context() as taken_for_gone:
        taken_for_gone.setattr(evidence_archives, "_publisher_is_gone",
                               lambda said, now: True)
        taken_for_gone.setattr(os, "rename", while_it_grows)
        _settle(run)
    assert all(_exposed(run).values()), _exposed(run)
    # The publisher now fails (its disk is full), and ends as not whole.
    os.close(descriptor)
    evidence_archives.end_publishing(second, token, whole=False, created=True)
    assert all(_exposed(run).values()), _exposed(run)
    making._the_first_is_the_runs_evidence(root, run, first)


def test_a_settlement_stopped_between_its_steps_exposes_nothing(tmp_path, monkeypatch):
    """A settlement is killed right after it moved the part-written file
    aside. Nothing is under the name, nothing was unlinked, and the next
    settlement finishes: the name is given up."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    part = _part_of(made)
    with open(second, "wb") as handle:
        handle.write(part)
    making._marked(second, created=True, pid=making._a_process_that_has_ended(),
                   sha256=made["bundleSha256"])
    rename = os.rename

    def killed_after(source, target, *args, **kwargs):
        rename(source, target, *args, **kwargs)
        if str(source) == second:
            raise KeyboardInterrupt
    with monkeypatch.context() as stopped:
        stopped.setattr(os, "rename", killed_after)
        with pytest.raises(KeyboardInterrupt):
            _settle(run)
    assert not os.path.exists(second)
    [aside] = _beside(run, SCRATCH)
    with open(os.path.join(run, aside), "rb") as handle:
        assert handle.read() == part
    making._the_first_is_the_runs_evidence(root, run, first)
    _settle(run)
    assert _beside(run, MARKER) == []
    making._the_first_is_the_runs_evidence(root, run, first)
    evidence, _reused = evidence_publication.publish(run)
    assert evidence["bundlePath"] == _second(run, 2)


def test_what_is_set_aside_is_removed_later_and_only_as_cut_short(tmp_path, monkeypatch):
    """No step unlinks bytes it has not just read as cut short. The
    part-written file is moved aside by the settlement; a later pass
    removes it, when nobody has written to it for six hours and it still
    reads as cut short there."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    part = _part_of(made)
    with open(second, "wb") as handle:
        handle.write(part)
    making._marked(second, created=True, pid=making._a_process_that_has_ended(),
                   sha256=made["bundleSha256"])
    logged = []
    assert _settle(run, log=logged.append) == [os.path.basename(second)]
    assert not os.path.exists(second)
    [aside] = _beside(run, SCRATCH)
    aside = os.path.join(run, aside)
    with open(aside, "rb") as handle:
        assert handle.read() == part            # moved, and not unlinked
    assert any("was moved to" in line and "nothing was removed" in line
               for line in logged), logged
    _settle(run)
    assert os.path.exists(aside)                # not old yet
    # The six hours are counted from when it was set aside.
    assert time.time() - os.path.getmtime(aside) < 600
    long_ago = time.time() - 7 * 3600
    os.utime(aside, (long_ago, long_ago))
    # A reading that fails removes nothing, however old the file is.
    with monkeypatch.context() as flaky:
        _reads_fail(flaky, lambda path: path == aside)
        evidence_archives.sweep(run)
    assert os.path.exists(aside)
    evidence_archives.sweep(run)
    assert not os.path.exists(aside)


def test_a_scratch_file_is_removed_only_after_it_is_read_as_cut_short(
        tmp_path, monkeypatch):
    """Anything under a scratch name used to go once it was six hours
    old, by its age alone: a whole archive a person had left under such a
    name, and a file a settlement could not put back."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    name = os.path.basename(run)
    whole = os.path.join(run, f"{name}{SUFFIX}.0123456789abcdef{SCRATCH}")
    by_hand = os.path.join(run, f"{name}.partial{SUFFIX}.kept{SCRATCH}")
    garbage = os.path.join(run, f"{name}{SUFFIX}.fedcba9876543210{SCRATCH}")
    torn = os.path.join(run, f"{name}{SUFFIX}.00000000ffffffff{SCRATCH}")
    young = os.path.join(run, f"{name}{SUFFIX}.ffffffff00000000{SCRATCH}")
    shutil.copyfile(made["bundlePath"], whole)
    shutil.copyfile(made["bundlePath"], by_hand)
    with open(garbage, "wb") as handle:
        handle.write(b"not an archive at all")
    for path in (torn, young):
        with open(path, "wb") as handle:
            handle.write(_part_of(made))
    long_ago = time.time() - 7 * 3600
    for path in (whole, by_hand, garbage, torn):
        os.utime(path, (long_ago, long_ago))
    evidence_archives.sweep(run)
    assert _sha(whole) == made["bundleSha256"]
    assert _sha(by_hand) == made["bundleSha256"]
    assert os.path.exists(garbage)
    assert os.path.exists(young)
    assert not os.path.exists(torn)


# --- an empty file is nobody's to remove -----------------------------------------------

def test_an_empty_file_under_a_name_nobody_claimed_is_left_where_it_is(
        tmp_path, monkeypatch):
    """A writer that knows nothing of markers has opened a name a stopped
    publisher never said it created anything under. A small gzip tar is
    nothing on disk until it is closed, so with five minutes between two
    clocks the open file was moved away and removed, and the writer's
    archive was gone when it finished."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = _second(run)
    making._marked(second, pid=making._a_process_that_has_ended(),
                   sha256="0" * 64)
    writer = tarfile.open(second, "w:gz")
    writer.add(os.path.join(run, "late.txt"), "late.txt")
    assert os.path.getsize(second) == 0
    behind = time.time() - 301
    os.utime(second, (behind, behind))
    inode = os.stat(second).st_ino
    for _ in range(2):
        _settle(run)
        assert os.stat(second).st_ino == inode
        # Still marked: an empty file is no archive, and is not shown.
        assert _beside(run, MARKER) == [os.path.basename(second) + MARKER]
        making._the_first_is_the_runs_evidence(root, run, first)
    writer.close()
    assert os.stat(second).st_ino == inode and os.path.getsize(second) > 0
    with tarfile.open(second) as written:
        assert written.getnames() == ["late.txt"]


# --- a marker this process left behind ------------------------------------------------

@pytest.mark.parametrize("how", ["its end raised", "it never ended"])
def test_a_marker_this_process_left_behind_is_settled(tmp_path, monkeypatch, how):
    """A publication in this very process is over without its marker
    having gone (the step that removes it raised; the thread died). The
    marker was never settled while the process lived, six hours on
    included, the whole archive beside it stayed nobody's evidence, and
    every new publication of the run waited its full patience for it."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    token = evidence_archives.begin_publishing(second, sha256=made["bundleSha256"])
    shutil.copyfile(made["bundlePath"], second)
    if how == "its end raised":
        remove = os.remove

        def refused(path, *args, **kwargs):
            if str(path) == second + MARKER:
                raise OSError(5, "Input/output error")
            return remove(path, *args, **kwargs)
        with monkeypatch.context() as failing:
            failing.setattr(os, "remove", refused)
            with pytest.raises(OSError):
                evidence_archives.end_publishing(second, token, whole=True)
        assert evidence_archives.being_published(run, here=True) == []
    else:
        clock = time.time
        monkeypatch.setattr(time, "time", lambda: clock() + 7 * 3600)
    assert _settle(run) == [os.path.basename(second)]
    assert evidence_archives.being_published(run) == []
    assert _beside(run, MARKER) == []
    assert evidence_archives.run_evidence_archive(os.listdir(run)) == (
        os.path.basename(second))
    assert _sha(second) == made["bundleSha256"]


def test_a_publication_that_is_still_going_here_is_not_settled(tmp_path, monkeypatch):
    """The other side of the last case: a publication this process has
    begun and not ended is left alone."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    token = evidence_archives.begin_publishing(second, sha256=made["bundleSha256"])
    with open(second, "wb") as handle:
        handle.write(_part_of(made))
    assert _settle(run) == []
    assert evidence_archives.being_published(run, here=True) == [
        os.path.basename(second)]
    assert os.path.getsize(second) == 3000
    making._the_first_is_the_runs_evidence(root, run, first)
    evidence_archives.end_publishing(second, token, whole=False, created=True)
    assert not os.path.exists(second) and _beside(run, MARKER) == []


# --- the listing a reader takes the first archive of ---------------------------------

def test_no_reader_is_ever_shown_a_cut_short_file_first(tmp_path, monkeypatch):
    """Whatever a settlement met on its way, the run's listing never
    leads with a file that is no whole archive."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(_part_of(made))
    making._marked(second, created=True, pid=making._a_process_that_has_ended(),
                   sha256=made["bundleSha256"])
    for where in (lambda path: path.endswith(SCRATCH),
                  lambda path: path.endswith(SUFFIX) and "repaired" in path,
                  lambda path: False):
        with monkeypatch.context() as flaky:
            _reads_fail(flaky, where)
            _settle(run)
        [listed] = [one for one in catalog.list_runs(root)
                    if one.id == os.path.basename(run)]
        shown = [name for name in listed.files if SUFFIX in name]
        assert shown[0] == os.path.basename(first["bundlePath"]), shown
        assert all(bundles.reads_whole(os.path.join(run, name)) for name in shown)


def test_a_file_set_aside_is_not_removed_by_the_settlement_that_set_it_aside(
        tmp_path, monkeypatch):
    """The stopped publisher last wrote a day ago, which is every marker
    that is settled as stale. A rename keeps the time of the last write,
    so the sweep at the end of the same settlement removed the file it
    had just said it had not removed (an independent review of this
    change, 2026-12-19)."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    part = _part_of(made)
    with open(second, "wb") as handle:
        handle.write(part)
    yesterday = time.time() - 24 * 3600
    os.utime(second, (yesterday, yesterday))
    making._marked(second, created=True, pid=making._a_process_that_has_ended(),
                   sha256=made["bundleSha256"])
    removed = []
    remove = os.remove

    def watched(path, *args, **kwargs):
        removed.append(os.path.basename(str(path)))
        return remove(path, *args, **kwargs)
    with monkeypatch.context() as watching:
        watching.setattr(os, "remove", watched)
        watching.setattr(os, "unlink", watched)
        assert _settle(run) == [os.path.basename(second)]
        _settle(run)                            # and not by the next one
    [aside] = _beside(run, SCRATCH)
    with open(os.path.join(run, aside), "rb") as handle:
        assert handle.read() == part
    assert not any(name.endswith(SCRATCH) for name in removed), removed


@pytest.mark.parametrize("short_by", [1, 8, 12])
def test_an_archive_that_lacks_the_last_bytes_of_its_stream_is_not_whole(
        tmp_path, monkeypatch, short_by):
    """The reader of an archive stops at its end-of-archive blocks and
    never reads the stream's own end mark, so a copy that lacked its last
    few bytes read as whole: its marker went, and the file was the run's
    evidence under a digest that was not its publisher's (an independent
    review of this change, 2026-12-19)."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    with open(made["bundlePath"], "rb") as handle:
        whole = handle.read()
    with open(second, "wb") as handle:
        handle.write(whole[:-short_by])
    assert evidence_archives.reads_cut_short(second)
    assert not bundles.reads_whole(second)
    making._marked(second, created=True, pid=making._a_process_that_has_ended(),
                   sha256=made["bundleSha256"])
    assert _settle(run) == [os.path.basename(second)]
    assert not os.path.exists(second)           # set aside, never released
    assert _beside(run, GIVEN_UP) == [os.path.basename(second) + GIVEN_UP]
    making._the_first_is_the_runs_evidence(root, run, first)


def test_a_publication_that_is_only_now_beginning_here_is_not_settled(
        tmp_path, monkeypatch):
    """Another thread of this process settles the run between the moment
    a publisher's marker is on disk and the moment the publisher has its
    token. The marker read as one this process had left behind, and the
    name was given up under a publisher that was alive (an independent
    review of this change, 2026-12-19)."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = _second(run)
    settled = []
    sync = evidence_archives._sync_directory

    def a_settler_passes(directory):
        sync(directory)
        if not settled:
            settled.append(None)
            settled.append(_settle(run))
    with monkeypatch.context() as racing:
        racing.setattr(evidence_archives, "_sync_directory", a_settler_passes)
        token = evidence_archives.begin_publishing(second)
    assert settled[1] == []
    assert _beside(run, GIVEN_UP) == []
    assert _beside(run, MARKER) == [os.path.basename(second) + MARKER]
    assert evidence_archives.end_publishing(second, token, whole=False) is True
    assert _beside(run, MARKER) == [] and _beside(run, GIVEN_UP) == []


def test_a_publication_that_is_only_now_ending_here_leaves_nothing_behind(
        tmp_path, monkeypatch):
    """The same at the other end: a settlement between a publisher's last
    step and the removal of its marker gave the name up after a
    publication that ended as it should."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    token = evidence_archives.begin_publishing(second, sha256=made["bundleSha256"])
    shutil.copyfile(made["bundlePath"], second)
    settled = []
    read = evidence_archives._marker_as_read

    def a_settler_passes(path):
        if not settled:
            settled.append(None)
            settled.append(_settle(run))
        return read(path)
    with monkeypatch.context() as racing:
        racing.setattr(evidence_archives, "_marker_as_read", a_settler_passes)
        assert evidence_archives.end_publishing(second, token, whole=True) is True
    assert settled[1] == []
    assert _beside(run, MARKER) == [] and _beside(run, GIVEN_UP) == []
    assert bundles.reads_whole(second)


def test_a_publisher_says_no_archive_is_under_a_name_that_holds_none(
        tmp_path, monkeypatch):
    """A publisher that was taken for gone has its file moved aside while
    its marker is still there. It ended with its marker its own, said the
    archive was under the name, and removed the archive it had made
    apart: the record named a path with no file (an independent review of
    this change, 2026-12-19). It publishes under the next name."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    end = evidence_archives.end_publishing

    def moved_aside_first(path, token, **how):
        if how.get("whole") and os.path.exists(path) and not moved:
            moved.append(path)
            os.rename(path, evidence_archives.scratch_for(path))
        return end(path, token, **how)
    moved = []
    link = os.link

    def refused(source, target, *args, **kwargs):
        if str(target).endswith(SUFFIX):
            raise OSError(95, "Operation not supported")
        return link(source, target, *args, **kwargs)
    with monkeypatch.context() as racing:
        racing.setattr(os, "link", refused)
        racing.setattr(evidence_archives, "end_publishing", moved_aside_first)
        evidence, reused = evidence_publication.publish(run)
    assert moved == [_second(run)]
    assert os.path.isfile(evidence["bundlePath"])
    assert bundles.reads_whole(evidence["bundlePath"])
    # The name was not given up, so the archive is under it after all,
    # and what was moved aside is still beside it, untouched.
    assert evidence["bundlePath"] == _second(run) and reused is False
    assert len(_beside(run, SCRATCH)) == 1


def test_what_was_moved_from_under_a_name_never_comes_back_under_it(
        tmp_path, monkeypatch):
    """Two settlements of one run at once. The first moves the cut-short
    file aside; the second finds nothing under the name and gives it up;
    the first one's reading at the scratch name fails, and it put the
    file back: a cut-short file under a name with no marker, the run's
    evidence by its name (a second independent review of this change,
    2026-12-19)."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(_part_of(made))
    making._marked(second, created=True, pid=making._a_process_that_has_ended(),
                   sha256=made["bundleSha256"])
    read, others, logged = evidence_archives.reads_cut_short, [], []

    def the_other_settles_first(path):
        if path.endswith(SCRATCH) and not others:
            others.append(None)
            others.append(_settle(run))
            raise OSError(5, "Input/output error")
        return read(path)
    with monkeypatch.context() as racing:
        racing.setattr(evidence_archives, "reads_cut_short", the_other_settles_first)
        _settle(run, log=logged.append)
    assert others[1] == [os.path.basename(second)]      # the other gave it up
    assert not os.path.exists(second)
    assert all(_exposed(run).values()), _exposed(run)
    making._the_first_is_the_runs_evidence(root, run, first)
    [aside] = _beside(run, SCRATCH)
    assert any(aside in line for line in logged), logged
    _settle(run)
    making._the_first_is_the_runs_evidence(root, run, first)


@pytest.mark.parametrize("other", ["this settlement's own sweep",
                                   "another reader's sweep"])
def test_a_file_moved_from_under_a_name_is_removed_by_no_pass_at_that_time(
        tmp_path, monkeypatch, other):
    """The publisher last wrote a day ago. Whatever the reading at the
    scratch name says, and whoever sweeps the directory while it is
    read, the file that was moved is not unlinked at that time: the six
    hours count from the move, for every reader."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    part = _part_of(made)
    with open(second, "wb") as handle:
        handle.write(part)
    yesterday = time.time() - 24 * 3600
    os.utime(second, (yesterday, yesterday))
    making._marked(second, created=True, pid=making._a_process_that_has_ended(),
                   sha256=made["bundleSha256"])
    read, seen = evidence_archives.reads_cut_short, []

    def at_the_scratch_name(path):
        if path.endswith(SCRATCH) and not seen:
            seen.append(path)
            if other == "another reader's sweep":
                evidence_archives.sweep(run)
                return read(path)
            raise OSError(5, "Input/output error")
        return read(path)
    with monkeypatch.context() as racing:
        racing.setattr(evidence_archives, "reads_cut_short", at_the_scratch_name)
        _settle(run)
    assert seen
    [aside] = _beside(run, SCRATCH)
    with open(os.path.join(run, aside), "rb") as handle:
        assert handle.read() == part
    evidence_archives.sweep(run)
    assert _beside(run, SCRATCH) == [aside]
