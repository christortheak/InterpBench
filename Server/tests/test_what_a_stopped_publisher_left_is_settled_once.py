"""What a stopped publisher left is settled once, and nothing else is removed.

A second independent review of the markers that keep an archive in the
making from being a run's evidence (2026-12-19) found settlement itself
doing harm, and leftovers that never ended:

* A marker that stayed "for good" made its name a place where every later
  settlement removed whatever was there, a whole archive included.
* A marker was released by its path: a slow reader of a released marker
  removed the marker of the publication that had taken the name since.
* A marker nobody could read (empty, cut short, not a marker) was never
  settled, and hid a whole archive beside it for good. A marker whose own
  write failed was left behind and took a generation each time.
* A publisher that could not read its own marker at the end left a whole
  archive marked for as long as its process lived.
* The packager's own marker carried no digest, so an archive whose writer
  stopped after its last byte was removed; settlement asked for no digest
  removed a whole archive; and a superseded archive was said to be
  superseded by one still in the making.
* A failure's partial archive held no marker and was written in place: a
  part-written one was the run's evidence by its name.

Each case here fails on the engine as it was by what that engine DID, and
none by a name it lacks.
"""
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time

import pytest

import steerlab_server
from steerlab_server.api import housekeeping
from steerlab_server.experiment import (bundles, catalog, evidence_archives,
                                        evidence_decision, evidence_publication)

import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_a_superseded_archive_is_offered_nowhere as offered
import test_an_archive_being_published_is_not_yet_the_runs_evidence as making

SUFFIX = ".evidence-bundle.tar.gz"
MARKER = ".publishing"


def _second(run, generation=1):
    return os.path.join(
        run, f"{os.path.basename(run)}.repaired-{generation}{SUFFIX}")


def _settle(run):
    return evidence_archives.settle_interrupted(
        run, digest_of=bundles.sha256_file, reads_whole=bundles.reads_whole)


#: What a publisher stopped in the middle of a write leaves: the
#: beginning of a compressed stream. Only a file that reads as this is
#: ever moved from under a name.
CUT_SHORT = making.CUT_SHORT
SCRATCH = ".writing"


def _markers(run):
    return sorted(name for name in os.listdir(run) if name.endswith(MARKER))


def _a_whole_archive_apart(tmp_path, run):
    return bundles.package_evidence(
        run, output_path=str(tmp_path / "made-apart" / "candidate.tar.gz"))


# --- a name where files are removed -----------------------------------------------------

def test_a_whole_archive_that_comes_under_a_settled_name_is_never_removed(
        tmp_path, monkeypatch):
    """A publisher is stopped mid-copy and what it left is settled. A
    writer that knows nothing of markers (an engine from before them, a
    restore, a person) then puts a whole archive under that name. Every
    later settlement removed it."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(CUT_SHORT)
    making._marked(second, created=True, pid=making._a_process_that_has_ended(),
                   sha256="0" * 64)
    assert _settle(run) == [os.path.basename(second)]
    assert not os.path.exists(second)

    made = _a_whole_archive_apart(tmp_path, run)
    shutil.copyfile(made["bundlePath"], second)
    for _ in range(3):
        _settle(run)
        assert bundles.sha256_file(second) == made["bundleSha256"]
    # And it is read as what it is: it holds the run, so it is the answer.
    assert evidence_archives.run_evidence_archive(os.listdir(run)) == (
        os.path.basename(second))
    evidence, reused = evidence_publication.publish(run)
    assert (evidence["bundlePath"], evidence["bundleSha256"], reused) == (
        second, made["bundleSha256"], True)
    assert _markers(run) == []


def test_a_file_that_comes_under_the_name_between_two_settlements_stays(
        tmp_path, monkeypatch):
    """A settlement is stopped after it has read the part-written file
    as cut short and before it has moved it. Other bytes are under the
    name when the next one comes: each settlement goes by what it reads
    itself, so they are not moved. (Renamed 2026-12-19: a settlement no
    longer records which bytes it is about to remove.)"""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(CUT_SHORT)
    making._marked(second, created=True, pid=making._a_process_that_has_ended())
    move = os.rename

    def stopped(source, *args, **kwargs):
        # The file is moved aside before it is checked and removed.
        if str(source) == second:
            raise OSError(5, "Input/output error")
        return move(source, *args, **kwargs)
    with monkeypatch.context() as patched:
        patched.setattr(os, "rename", stopped)
        assert _settle(run) == []
    # Still nobody's evidence, and still there.
    assert os.path.getsize(second) == len(CUT_SHORT) and _markers(run)
    made = _a_whole_archive_apart(tmp_path, run)
    shutil.copyfile(made["bundlePath"], second)
    _settle(run)
    assert bundles.sha256_file(second) == made["bundleSha256"]
    assert _markers(run) == []
    assert evidence_archives.run_evidence_archive(os.listdir(run)) == (
        os.path.basename(second))


def test_the_part_written_file_is_still_set_aside_by_whoever_settles_next(
        tmp_path, monkeypatch):
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(CUT_SHORT)
    making._marked(second, created=True, pid=making._a_process_that_has_ended())
    move = os.rename

    def stopped(source, *args, **kwargs):
        # The file is moved aside before it is checked and removed.
        if str(source) == second:
            raise OSError(5, "Input/output error")
        return move(source, *args, **kwargs)
    with monkeypatch.context() as patched:
        patched.setattr(os, "rename", stopped)
        assert _settle(run) == []
    assert _settle(run) == [os.path.basename(second)]
    assert not os.path.exists(second) and _markers(run) == []
    making._the_first_is_the_runs_evidence(root, run, first)


# --- a marker is not released into another publication's hands --------------------------

def test_a_slow_reader_never_meets_the_marker_of_a_later_publication(
        tmp_path, monkeypatch):
    """Two readers settle one stopped publisher's marker. The first is
    done while the second is still at work on what it read. A publication
    that came in between took the released name, and the second reader
    removed ITS marker: a twelve-byte file was the run's evidence."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = _second(run)
    making._marked(second, pid=making._a_process_that_has_ended())
    gone, state = evidence_archives._publisher_is_gone, {}

    def meanwhile(said, *, now):
        answer = gone(said, now=now)
        if not state:
            state["once"] = True
            # Reader one settles the same marker first ...
            assert _settle(run) == [os.path.basename(second)]
            # ... and a publication comes. It cannot take that name again,
            name = bundles.next_archive_name(os.path.basename(run), os.listdir(run))
            state["taken"] = os.path.join(run, name)
            try:
                evidence_archives.begin_publishing(second, sha256="0" * 64)
                state["took the same name"] = True
                state["taken"] = second
            except FileExistsError:
                token = evidence_archives.begin_publishing(
                    state["taken"], sha256="0" * 64)
            # and is twelve bytes into its copy.
            descriptor = os.open(state["taken"],
                                 os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            os.write(descriptor, b"twelve bytes")
            os.close(descriptor)
        return answer
    monkeypatch.setattr(evidence_archives, "_publisher_is_gone", meanwhile)
    _settle(run)                                         # reader two
    monkeypatch.undo()

    taken = state["taken"]
    assert os.path.exists(taken + MARKER), "the live publication lost its marker"
    assert evidence_archives.run_evidence_archive(os.listdir(run)) == (
        os.path.basename(first["bundlePath"]))
    assert "took the same name" not in state
    assert taken != second


# --- markers nobody can read -------------------------------------------------------------

UNREADABLE = {"empty": "", "cut short": '{"archive": "x", "tok',
              "not text": "\x00\x01\x02", "a list": "[1, 2]\n",
              # Damage of another kind: every field a publisher writes, and
              # one of them with a value no publisher writes. Each raised
              # out of the settlement, or hid the archive for good.
              "a process id no machine has": json.dumps(
                  {"token": "t", "host": "elsewhere", "pid": 10 ** 30,
                   "startedAt": 5.0}) + "\n",
              "a start no clock gives": (
                  '{"token": "t", "host": "elsewhere", "pid": 7, '
                  '"startedAt": 1' + "0" * 400 + "}\n"),
              "a start that is not a number": (
                  '{"token": "t", "host": "elsewhere", "pid": 7, '
                  '"startedAt": NaN}\n'),
              "a start that is a word": json.dumps(
                  {"token": "t", "pid": 7, "startedAt": "yesterday"}) + "\n",
              "nested without end": "[" * 100000}


@pytest.mark.parametrize("content", sorted(UNREADABLE))
def test_a_marker_nobody_can_read_does_not_hide_an_archive_for_good(
        tmp_path, monkeypatch, content):
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    os.unlink(os.path.join(run, "late.txt"))      # the first archive holds the run
    path = first["bundlePath"]
    with open(path + MARKER, "w", encoding="utf-8") as handle:
        handle.write(UNREADABLE[content])

    # Just written: a publisher may be about to say what it is.
    assert _settle(run) == []
    assert evidence_archives.being_published(run) == []
    assert os.path.exists(path + MARKER)
    assert evidence_archives.run_evidence_archive(os.listdir(run)) is None

    long_ago = time.time() - 3600
    os.utime(path + MARKER, (long_ago, long_ago))
    assert _settle(run) == [os.path.basename(path)]
    assert bundles.sha256_file(path) == first["bundleSha256"]
    assert _markers(run) == []
    assert evidence_archives.run_evidence_archive(os.listdir(run)) == (
        os.path.basename(path))
    evidence, reused = evidence_publication.publish(run)
    assert (evidence["bundlePath"], reused) == (path, True)
    assert [name for name in os.listdir(run) if SUFFIX in name] == [
        os.path.basename(path)]


def test_a_marker_that_cannot_be_written_is_not_left_behind(tmp_path, monkeypatch):
    """The disk is full when a publisher writes its marker. Each attempt
    left an empty marker, and each took a generation."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    real = os.fdopen

    def full(descriptor, mode="r", *args, **kwargs):
        handle = real(descriptor, mode, *args, **kwargs)
        if "w" in mode and "b" not in mode:
            handle.close()
            raise OSError(28, "No space left on device")
        return handle
    with monkeypatch.context() as patched:
        patched.setattr(os, "fdopen", full)
        for _ in range(3):
            with pytest.raises(OSError):
                evidence_publication.publish(run)
            assert _markers(run) == []
    evidence, reused = evidence_publication.publish(run)
    assert reused is False
    assert evidence["bundlePath"] == _second(run)
    assert _markers(run) == []


@pytest.mark.parametrize("reads", ["one read fails", "every read fails"])
def test_a_publisher_that_cannot_read_its_marker_still_ends_its_publication(
        tmp_path, monkeypatch, reads):
    """The publisher reads its own marker before it removes it. Where that
    read failed, it returned without a word: the archive was whole, and
    stayed marked and nobody's for as long as that process lived."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    calls = []

    def flaky(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if str(path).endswith(MARKER) and "r" in mode:
            calls.append(path)
            if reads == "every read fails" or len(calls) == 1:
                raise OSError(5, "Input/output error")
        return open(path, *args, **kwargs)
    with monkeypatch.context() as patched:
        patched.setattr(evidence_archives, "open", flaky, raising=False)
        evidence, reused = evidence_publication.publish(run)
    assert calls, "the marker was never read"
    assert evidence["bundlePath"] == _second(run) and reused is False
    assert _markers(run) == []
    assert evidence_archives.run_evidence_archive(os.listdir(run)) == (
        os.path.basename(evidence["bundlePath"]))
    again, reused = evidence_publication.publish(run)
    assert (again["bundlePath"], reused) == (evidence["bundlePath"], True)


# --- what settlement goes by -------------------------------------------------------------

def test_an_archive_whose_writer_stopped_after_its_last_byte_is_kept(
        tmp_path, monkeypatch):
    """The packager writes its own run's first archive in place, and
    cannot know the digest before it has written it. Stopped after the
    last byte and before its marker went, its whole archive was removed,
    and the one made in its place was called ``repaired-1``."""
    root, _shards, run, _whole = repaired._merged_study(tmp_path, monkeypatch)
    end = evidence_archives.end_publishing
    with monkeypatch.context() as patched:
        patched.setattr(evidence_archives, "end_publishing", lambda *a, **k: None)
        evidence = bundles.package_evidence(run)
    path = evidence["bundlePath"]
    # As if that process had ended right there.
    with open(path + MARKER, encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    said = json.loads(lines[0])
    said["pid"] = making._a_process_that_has_ended()
    with open(path + MARKER, "w", encoding="utf-8") as handle:
        handle.write("\n".join([json.dumps(said), *lines[1:]]))
    assert evidence_archives.run_evidence_archive(os.listdir(run)) is None

    assert _settle(run) == [os.path.basename(path)]
    assert bundles.sha256_file(path) == evidence["bundleSha256"]
    assert _markers(run) == []
    answer, reused = evidence_publication.publish(run)
    assert (answer["bundlePath"], reused) == (path, True)
    assert end is evidence_archives.end_publishing


def test_settlement_asked_for_no_digest_still_keeps_a_whole_archive(
        tmp_path, monkeypatch):
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = _a_whole_archive_apart(tmp_path, run)
    second = _second(run)
    shutil.copyfile(made["bundlePath"], second)
    making._marked(second, created=True, pid=making._a_process_that_has_ended(),
                   sha256=made["bundleSha256"])
    assert evidence_archives.settle_interrupted(run) == [os.path.basename(second)]
    assert bundles.sha256_file(second) == made["bundleSha256"]
    assert _markers(run) == []


def test_an_archive_in_the_making_supersedes_nothing_in_the_status(
        tmp_path, monkeypatch):
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    whole, _reused = evidence_publication.publish(run)          # repaired-1
    third = _second(run, 2)
    with open(third, "wb") as handle:
        handle.write(b"twelve bytes")
    making._marked(third, created=True, pid=os.getpid(), startedAt=time.time(),
                   process=evidence_archives._PROCESS)
    roots = offered._roots(root)
    assert [os.path.basename(one["path"])
            for one in housekeeping.scan_evidence_bundles(roots=roots)] == [
        os.path.basename(whole["bundlePath"])]
    [superseded] = housekeeping.scan_superseded_evidence_bundles(roots=roots)
    assert os.path.basename(superseded["path"]) == os.path.basename(
        first["bundlePath"])
    assert superseded["supersededBy"] == os.path.basename(whole["bundlePath"])


# --- a failure's partial archive ---------------------------------------------------------

def _by_name(root, run):
    """What each reader that goes by the name takes for the run's evidence."""
    names = os.listdir(run)
    [listed] = [one for one in catalog.list_runs(root)
                if one.id == os.path.basename(run)]
    return {"rule": evidence_archives.run_evidence_archive(names),
            "listing": listed.evidenceBundle,
            "files": sorted(name for name in listed.files if SUFFIX in name),
            "status": sorted(os.path.basename(one["path"]) for one
                             in housekeeping.scan_evidence_bundles(
                                 roots=offered._roots(root)))}


def _watched(monkeypatch, seen, look):
    add = bundles._add_files

    def watched(tar, files):
        entries = add(tar, files[:1])
        tar.fileobj.flush()
        seen.update(look())
        return entries + add(tar, files[1:])
    monkeypatch.setattr(bundles, "_add_files", watched)


def test_a_partial_archive_is_nobodys_evidence_while_it_is_written(
        tmp_path, monkeypatch):
    root, _shards, run, _whole = repaired._merged_study(tmp_path, monkeypatch)
    seen: dict = {}
    with monkeypatch.context() as patched:
        _watched(patched, seen, lambda: _by_name(root, run))
        evidence = bundles.package_evidence(run, failure={"error": "boom"})
    assert seen == {"rule": None, "listing": None, "files": [], "status": []}
    name = os.path.basename(evidence["bundlePath"])
    assert name.endswith(".partial" + SUFFIX)
    assert _by_name(root, run)["rule"] == name
    bundles.read_evidence_archive(evidence["bundlePath"])
    assert sorted(entry for entry in os.listdir(run) if SUFFIX in entry) == [name]


def test_a_second_failure_replaces_the_first_ones_archive_in_one_step(
        tmp_path, monkeypatch):
    """A later failure of the run writes its partial archive under the
    same name, as it always did. Until it is whole, the earlier one is
    what is there, with the digest it had."""
    root, _shards, run, _whole = repaired._merged_study(tmp_path, monkeypatch)
    one = bundles.package_evidence(run, failure={"error": "first"})
    with open(os.path.join(run, "late.txt"), "w", encoding="utf-8") as handle:
        handle.write("late")
    seen: dict = {}
    with monkeypatch.context() as patched:
        _watched(patched, seen, lambda: {
            "digest": bundles.sha256_file(one["bundlePath"]),
            "readable": bool(bundles.read_evidence_archive(one["bundlePath"]))})
        two = bundles.package_evidence(run, failure={"error": "second"})
    assert seen == {"digest": one["bundleSha256"], "readable": True}
    assert two["bundlePath"] == one["bundlePath"]
    assert two["bundleSha256"] != one["bundleSha256"]
    assert bundles.sha256_file(two["bundlePath"]) == two["bundleSha256"]
    assert sorted(entry for entry in os.listdir(run) if SUFFIX in entry) == [
        os.path.basename(one["bundlePath"])]


_PARTIAL_KILLED = textwrap.dedent("""
    import os, sys
    from steerlab_server.experiment import bundles
    add = bundles._add_files
    def killed(tar, files):
        add(tar, files[:1])
        tar.fileobj.flush()
        os._exit(9)
    bundles._add_files = killed
    bundles.package_evidence(sys.argv[1], failure={"error": "boom"})
""")


@pytest.mark.parametrize("earlier", [False, True], ids=["the first", "a second"])
def test_a_partial_archive_cut_short_is_nobodys_evidence(
        tmp_path, monkeypatch, earlier):
    root, _shards, run, whole = repaired._merged_study(tmp_path, monkeypatch)
    one = (bundles.package_evidence(run, failure={"error": "first"})
           if earlier else None)
    engine = os.path.dirname(os.path.dirname(steerlab_server.__file__))
    ended = subprocess.run([sys.executable, "-c", _PARTIAL_KILLED, run],
                           cwd=engine, capture_output=True, text=True, timeout=120)
    assert ended.returncode == 9, ended.stderr

    seen = _by_name(root, run)
    if earlier:
        # The first failure's archive, whole, as it was.
        assert seen["rule"] == os.path.basename(one["bundlePath"])
        assert bundles.sha256_file(one["bundlePath"]) == one["bundleSha256"]
        bundles.read_evidence_archive(one["bundlePath"])
    else:
        assert seen == {"rule": None, "listing": None, "files": [], "status": []}
    # What was left is no file of the run,
    assert sorted(evidence_decision.directory_members(run)) == sorted(
        f"runs/{os.path.basename(run)}/{name}" for name in whole)
    # and the next failure's archive is written all the same. The
    # stopped writer's scratch file is its own and nobody else's: it is
    # left while it could still be someone's, and goes when it is old.
    again = bundles.package_evidence(run, failure={"error": "again"})
    bundles.read_evidence_archive(again["bundlePath"])
    name = os.path.basename(again["bundlePath"])
    left = sorted(entry for entry in os.listdir(run)
                  if SUFFIX in entry and entry != name)
    assert len(left) == 1 and left[0].startswith(name + ".") and left[0].endswith(
        ".writing")
    assert _by_name(root, run)["rule"] == name
    long_ago = time.time() - 7 * 3600
    os.utime(os.path.join(run, left[0]), (long_ago, long_ago))
    bundles.package_evidence(run, failure={"error": "once more"})
    assert sorted(entry for entry in os.listdir(run) if SUFFIX in entry) == [name]


# --- what a third reading found in the settlement itself --------------------------------

def test_no_byte_is_written_under_a_name_before_its_publisher_has_said_it_created_it(
        tmp_path, monkeypatch):
    """On a filesystem that makes no hard links the archive is copied in
    under its name. The publisher says it created the file before the
    first byte, by reading its marker and adding a line: where that one
    read failed, nothing was said, the copy went on, and a kill left a
    part-written file that every settlement took for another writer's."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    reads, seen, claiming = [], [], []
    claim = evidence_archives.created_by_publisher

    def claimed(path, token):
        claiming.append(path)
        try:
            return claim(path, token)
        finally:
            claiming.pop()

    def flaky(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if claiming and str(path).endswith(MARKER) and "r" in mode:
            # The one read the claim is made by.
            reads.append(path)
            if len(reads) == 1:
                raise OSError(5, "Input/output error")
        return open(path, *args, **kwargs)

    def no_links(*args, **kwargs):
        raise OSError(95, "Operation not supported")
    copy = shutil.copyfileobj

    def watched(source, target, *args, **kwargs):
        if os.path.exists(_second(run)) and os.path.getsize(_second(run)) == 0:
            # The copy into the name is about to begin.
            with open(_second(run) + MARKER, encoding="utf-8") as handle:
                seen.append('"created"' in handle.read())
        return copy(source, target, *args, **kwargs)
    with monkeypatch.context() as patched:
        patched.setattr(evidence_archives, "open", flaky, raising=False)
        patched.setattr(evidence_archives, "created_by_publisher", claimed)
        patched.setattr(evidence_publication.os, "link", no_links)
        patched.setattr(evidence_publication.shutil, "copyfileobj", watched)
        try:
            evidence, _reused = evidence_publication.publish(run)
        except OSError:
            evidence = None
    assert reads, "the marker was never read"
    # Either the copy began with the claim on record, or it did not begin.
    assert seen in ([True], []), seen
    assert seen or evidence is None
    if evidence is None:
        assert not os.path.exists(_second(run))
    else:
        assert bundles.sha256_file(evidence["bundlePath"]) == evidence["bundleSha256"]
    assert _markers(run) == []


def test_a_whole_archive_that_arrives_while_the_part_written_one_is_checked_stays(
        tmp_path, monkeypatch):
    """The part-written file is read, and then moved from under its name.
    A whole archive that another writer renamed onto the name in between
    (a restore, a copy that ends in a rename) was removed in its place.
    What is moved is read again where it was moved to, and what does not
    read as cut short there is kept there, whole, for good: it is never
    removed, and it does not come back under a name (changed 2026-12-19:
    it was put back, and a second settlement could give the name up in
    between)."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(CUT_SHORT)
    making._marked(second, created=True, pid=making._a_process_that_has_ended())
    made = _a_whole_archive_apart(tmp_path, run)
    arriving = str(tmp_path / "arriving.tar.gz")
    shutil.copyfile(made["bundlePath"], arriving)
    move, calls = os.rename, []

    def arrives_first(source, target, *args, **kwargs):
        if str(source) == second and not calls:
            # After the last look at the part-written file.
            calls.append(source)
            os.replace(arriving, second)
        return move(source, target, *args, **kwargs)
    with monkeypatch.context() as patched:
        patched.setattr(os, "rename", arrives_first)
        _settle(run)
    assert calls
    [aside] = [name for name in os.listdir(run) if name.endswith(SCRATCH)]
    aside = os.path.join(run, aside)
    assert bundles.sha256_file(aside) == made["bundleSha256"], (
        "the whole archive was removed")
    assert _markers(run)                    # not given up by this settlement
    _settle(run)
    long_ago = time.time() - 7 * 3600
    os.utime(aside, (long_ago, long_ago))
    evidence_archives.sweep(run)
    assert bundles.sha256_file(aside) == made["bundleSha256"]
    # The run is not held up: the name is given up, and the next archive
    # takes the next one.
    assert not os.path.exists(second) and _markers(run) == []
    evidence, reused = evidence_publication.publish(run)
    assert evidence["bundlePath"] == _second(run, 2)


def test_an_archive_whose_writer_stopped_before_it_could_say_it_was_whole_is_kept(
        tmp_path, monkeypatch):
    """The packager hashes its finished archive before it says the
    archive is whole, which takes as long as the archive is large. One
    stopped in that time left an archive that reads whole and holds the
    run, and it was removed as part-written."""
    root, _shards, run, _whole = repaired._merged_study(tmp_path, monkeypatch)
    with monkeypatch.context() as patched:
        patched.setattr(evidence_archives, "whole_by_publisher",
                        lambda *a, **k: None)
        patched.setattr(evidence_archives, "end_publishing", lambda *a, **k: None)
        evidence = bundles.package_evidence(run)
    path = evidence["bundlePath"]
    with open(path + MARKER, encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    assert not any('"whole"' in line for line in lines)
    said = json.loads(lines[0])
    said["pid"] = making._a_process_that_has_ended()
    with open(path + MARKER, "w", encoding="utf-8") as handle:
        handle.write("\n".join([json.dumps(said), *lines[1:]]))

    answer, reused = evidence_publication.publish(run)
    assert (answer["bundlePath"], answer["bundleSha256"], reused) == (
        path, evidence["bundleSha256"], True)
    assert [name for name in os.listdir(run) if SUFFIX in name] == [
        os.path.basename(path)]


def test_an_archive_is_not_lost_because_its_marker_could_not_take_a_last_line(
        tmp_path, monkeypatch):
    """The disk is full when the packager adds the line that says its
    archive is whole. The archive is whole all the same: it was removed."""
    root, _shards, run, _whole = repaired._merged_study(tmp_path, monkeypatch)

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as patched:
        patched.setattr(evidence_archives, "whole_by_publisher", full)
        evidence = bundles.package_evidence(run)
    assert bundles.sha256_file(evidence["bundlePath"]) == evidence["bundleSha256"]
    assert _markers(run) == []
    assert evidence_archives.run_evidence_archive(os.listdir(run)) == (
        os.path.basename(evidence["bundlePath"]))


def test_an_empty_file_nobody_said_they_created_is_left_alone(
        tmp_path, monkeypatch):
    """An empty file under a stopped publisher's name is what that
    publisher left, or what a writer that knows nothing of markers has
    opened to write an archive into. Nobody said they created it, so it
    is not removed, new or old. (Changed 2026-12-19: one five minutes old
    was removed, and a small archive is nothing on disk until its writer
    closes it.)"""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = _second(run)
    open(second, "wb").close()
    making._marked(second, pid=making._a_process_that_has_ended())
    assert _settle(run) == []
    assert os.path.exists(second) and _markers(run)
    making._the_first_is_the_runs_evidence(root, run, first)
    long_ago = time.time() - 3600
    os.utime(second, (long_ago, long_ago))
    assert _settle(run) == []
    assert os.path.exists(second) and _markers(run)
    making._the_first_is_the_runs_evidence(root, run, first)


def test_a_slow_reader_does_not_give_up_a_name_its_owner_released_and_another_took(
        tmp_path, monkeypatch):
    """A publisher that ends its own publication removes its marker, and
    the name is free. A reader that read that marker while it was there,
    and comes back to it after another publisher has taken the name, gave
    up the name by renaming whatever marker was at the path: the live
    publication lost its marker twelve bytes into its copy."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = _second(run)
    earlier = evidence_archives.begin_publishing(second, sha256="0" * 64)
    gone, state = evidence_archives._publisher_is_gone, {}

    def meanwhile(said, *, now):
        if not state:
            # The owner ends its publication itself, and is gone.
            evidence_archives.end_publishing(second, earlier, whole=False)
            # Another takes the name, and is twelve bytes into its copy.
            state["token"] = evidence_archives.begin_publishing(
                second, sha256="1" * 64)
            descriptor = os.open(second, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            os.write(descriptor, b"twelve bytes")
            os.close(descriptor)
            evidence_archives.created_by_publisher(second, state["token"])
            return True                    # what the reader finds of the first
        return gone(said, now=now)
    monkeypatch.setattr(evidence_archives, "_publisher_is_gone", meanwhile)
    _settle(run)
    monkeypatch.undo()

    assert state, "the reader never came to the marker"
    assert os.path.exists(second + MARKER), "the live publication lost its marker"
    with open(second + MARKER, encoding="utf-8") as handle:
        assert json.loads(handle.readline())["token"] == state["token"]
    assert not os.path.exists(second + ".withdrawn")
    assert evidence_archives.run_evidence_archive(os.listdir(run)) == (
        os.path.basename(first["bundlePath"]))
    # And the live publication ends as it would have.
    evidence_archives.end_publishing(second, state["token"], whole=False)
    assert not os.path.exists(second) and _markers(run) == []


def test_two_failures_packaged_at_once_leave_one_whole_archive(tmp_path, monkeypatch):
    """Two writers package one failed run at the same time. Both wrote
    into one scratch file: the first to finish named a file the other was
    still writing into, which no reader could open."""
    import threading
    root, _shards, run, _whole = repaired._merged_study(tmp_path, monkeypatch)
    add, first_in, other_done = bundles._add_files, threading.Event(), threading.Event()
    slow = threading.local()

    def held(tar, files):
        if getattr(slow, "yes", False):
            entries = add(tar, files[:1])
            tar.fileobj.flush()
            first_in.set()
            assert other_done.wait(60)
            return entries + add(tar, files[1:])
        return add(tar, files)
    monkeypatch.setattr(bundles, "_add_files", held)
    receipts, errors = {}, []

    def one(name):
        slow.yes = name == "slow"
        try:
            receipts[name] = bundles.package_evidence(run, failure={"error": name})
        except BaseException as exc:  # noqa: BLE001 - the test says which
            errors.append((name, exc))
    first = threading.Thread(target=one, args=("slow",))
    first.start()
    assert first_in.wait(60)
    one("quick")
    other_done.set()
    first.join()

    assert not errors, errors
    path = receipts["quick"]["bundlePath"]
    assert receipts["slow"]["bundlePath"] == path
    bundles.read_evidence_archive(path)
    assert bundles.sha256_file(path) in {
        receipt["bundleSha256"] for receipt in receipts.values()}
    assert sorted(name for name in os.listdir(run) if SUFFIX in name) == [
        os.path.basename(path)]


def test_a_publication_that_can_take_no_name_ends(tmp_path, monkeypatch):
    """Every name the publisher chooses turns out to be another's, and is
    never counted as taken (on a filesystem that folds case, a file whose
    name differs only by case). It chose the same name again, for ever,
    inside the controller's pass."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    tried = []

    def anothers(made, final, **kwargs):
        tried.append(final)
        if len(tried) > 500:
            raise AssertionError("still choosing a name after 500 tries")
        return False
    monkeypatch.setattr(evidence_publication, "_name_never_replace", anothers)
    monkeypatch.setattr(evidence_publication, "PUBLICATION_WAIT_SECONDS", 0.0,
                        raising=False)
    with pytest.raises(OSError) as refused:
        evidence_publication.publish(run)
    assert "name" in str(refused.value)
    assert 1 < len(tried) <= 100
    making._the_first_is_the_runs_evidence(root, run, first)
