"""A file that comes under a name as the name is given up is nobody's evidence.

An independent read of the settlement rule (2026-12-19) found no path
that deletes a whole archive, and three narrow ways a file that is not a
whole archive could still be taken for a run's evidence:

* "Nothing is under the name" was looked at, and then the name was given
  up. A publisher that had been taken for gone could create its file in
  between, write on, and fail or be killed: a part-written file under a
  name with no marker, for good.
* A publisher whose marker was settled under it set aside only an EMPTY
  file of its own when it ended. One that had written, and whose
  compressed stream was closed with its archive cut (a packager that met
  a full disk), left a file that reads neither whole nor cut short.
* An archive whose compressed stream fails its own check at the end (the
  last bytes zeroed) read as whole: the reader of the members never
  reads the check, and a failed check was not "cut short".

And, smaller: a release stopped between its two steps left a marker under
a scratch name for good; a file of the one byte a compressed stream
starts with was neither whole nor cut short; a marker that stays was
logged again at every decision; a whole archive kept under a scratch name
was read in full by every decision.
"""
import builtins
import gzip
import json
import os
import shutil
import threading
import time

import pytest

from steerlab_server.experiment import (bundles, catalog, evidence_archives,
                                        evidence_publication)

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


def _apart(tmp_path, run):
    made = bundles.package_evidence(
        run, output_path=str(tmp_path / "made-apart" / "candidate.tar.gz"))
    with open(made["bundlePath"], "rb") as handle:
        return made, handle.read()


def _beside(run, ending):
    return sorted(name for name in os.listdir(run) if name.endswith(ending))


def _not_whole_by_name(run):
    """The archives a reader that goes by the name could take, which do
    not read as whole archives."""
    return [name for name in evidence_archives.settled(os.listdir(run))
            if evidence_archives.evidence_archive_name(name)
            and not bundles.reads_whole(os.path.join(run, name))]


def _the_first_is_the_evidence(root, run, first):
    names = os.listdir(run)
    assert _not_whole_by_name(run) == []
    assert evidence_archives.run_evidence_archive(names) == os.path.basename(
        first["bundlePath"])
    assert evidence_archives.chosen(names)[0] == os.path.basename(first["bundlePath"])
    [listed] = [one for one in catalog.list_runs(root)
                if one.id == os.path.basename(run)]
    assert listed.evidenceBundle == os.path.basename(first["bundlePath"])


# --- a file that comes under the name between the look and the giving up -----------------

@pytest.mark.parametrize("then", ["is killed", "fails", "finishes"])
def test_a_publisher_taken_for_gone_that_creates_its_file_as_the_name_is_given_up(
        tmp_path, monkeypatch, then):
    """A settler reads a live publisher as gone (its marker is six hours
    old by this clock; its process cannot be asked after) and finds
    nothing under the name. Before it gives the name up, the publisher
    creates its file, says it created it, and writes."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    token = evidence_archives.begin_publishing(
        second, sha256=made["bundleSha256"], bytes=len(data))
    state = {}
    withdraw = evidence_archives._withdraw

    def the_publisher_writes_first(path, marker_token):
        if "descriptor" not in state:
            state["descriptor"] = os.open(
                second, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            evidence_archives.created_by_publisher(second, token)
            os.write(state["descriptor"], data[:3000])
        return withdraw(path, marker_token)
    logged = []
    with monkeypatch.context() as racing:
        racing.setattr(evidence_archives, "_withdraw", the_publisher_writes_first)
        racing.setattr(evidence_archives, "_publisher_is_gone",
                       lambda said, now: True)
        _settle(run, logged.append)
    # While the copy goes on, and whatever the publisher does next.
    _the_first_is_the_evidence(root, run, first)
    descriptor = state["descriptor"]
    if then == "finishes":
        os.write(descriptor, data[3000:])
        os.fsync(descriptor)
    os.close(descriptor)
    if then == "is killed":
        evidence_archives._PUBLISHING_HERE.discard(token)
    else:
        evidence_archives.end_publishing(
            second, token, whole=(then == "finishes"), created=True,
            reads_whole=bundles.reads_whole)
    for _again in range(3):
        _settle(run)
        _the_first_is_the_evidence(root, run, first)
    evidence_archives.sweep(run, now=time.time() + 7 * 3600)
    _the_first_is_the_evidence(root, run, first)
    # What the publisher wrote was unlinked by nobody while it was written.
    assert any(SCRATCH in line for line in logged), logged
    # The run is not held up by it.
    evidence, _reused = evidence_publication.publish(run)
    assert bundles.reads_whole(evidence["bundlePath"])
    assert _not_whole_by_name(run) == []


@pytest.mark.parametrize("then", ["fails", "finishes"])
def test_the_packager_of_a_jobs_own_run_in_the_same_window(tmp_path, monkeypatch, then):
    """The same with the real packager, in another thread than the
    settler: its file is created, claimed, and begun between the
    settler's look and its giving the name up; then the disk is full, or
    it finishes."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    state = {"log": []}
    looking, written = threading.Event(), threading.Event()
    withdraw, begin = evidence_archives._withdraw, evidence_archives.begin_publishing
    add = bundles._add_files

    def the_settler_waits(path, token):
        looking.set()
        assert written.wait(20)
        return withdraw(path, token)

    def begun(path, **said):
        token = begin(path, **said)
        monkeypatch.setattr(evidence_archives, "_publisher_is_gone",
                            lambda said, now: True)
        state["settler"] = threading.Thread(
            target=lambda: state.setdefault("settled", _settle(run, state["log"].append)))
        state["settler"].start()
        assert looking.wait(20)
        return token

    def added(tar, files):
        out = add(tar, files)
        written.set()
        state["settler"].join(20)
        state["during"] = _not_whole_by_name(run)
        if then == "fails":
            raise OSError(28, "No space left on device")
        return out
    monkeypatch.setattr(evidence_archives, "begin_publishing", begun)
    monkeypatch.setattr(evidence_archives, "_withdraw", the_settler_waits)
    monkeypatch.setattr(bundles, "_add_files", added)
    try:
        answer = bundles.package_evidence(run)
    except OSError as exc:
        answer = exc
    monkeypatch.undo()
    assert state["during"] == [], state
    if not isinstance(answer, Exception):
        # It names no archive that is not there.
        assert bundles.reads_whole(answer["bundlePath"])
    elif then == "finishes":
        assert "is not under its name" in str(answer)
    for _again in range(2):
        _settle(run)
    evidence_archives.sweep(run, now=time.time() + 7 * 3600)
    assert _not_whole_by_name(run) == []
    if isinstance(answer, Exception):
        _the_first_is_the_evidence(root, run, first)


def test_a_publisher_does_not_write_under_a_name_whose_marker_went_as_it_claimed_it(
        tmp_path, monkeypatch):
    """The publisher's line that it created the file lands in the marker
    in the same moment the marker is moved away (it becomes the file that
    says the name was given up). The publisher looks once more before
    its first byte, and writes nothing."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = _second(run)
    token = evidence_archives.begin_publishing(second)
    say = evidence_archives._say

    def and_the_marker_goes(path, said_token, **said):
        done = say(path, said_token, **said)
        os.rename(path + MARKER, path + GIVEN_UP)
        return done
    with monkeypatch.context() as racing:
        racing.setattr(evidence_archives, "_say", and_the_marker_goes)
        with pytest.raises(OSError, match="nothing is written under the name"):
            evidence_archives.created_by_publisher(second, token)
    with open(second + GIVEN_UP, encoding="utf-8") as handle:
        assert "created" in handle.read()          # the line is in that file


@pytest.mark.parametrize("left", ["a closed stream with its archive cut",
                                  "a stream cut short", "nothing"])
def test_a_publisher_whose_marker_went_moves_aside_what_it_created(
        tmp_path, monkeypatch, left):
    """A publisher whose marker was settled under it ends as not whole.
    Only an EMPTY file of its own was moved aside: one whose compressed
    stream was closed over a cut archive (a packager that met a full
    disk closes its stream as it fails) stayed under the name, and reads
    neither whole nor cut short. Nothing is unlinked."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    token = evidence_archives.begin_publishing(second)
    wrote = {"a closed stream with its archive cut":
             gzip.compress(gzip.decompress(data)[:2048]),
             "a stream cut short": data[:3000], "nothing": b""}[left]
    with open(second, "xb") as handle:
        handle.write(wrote)
    evidence_archives.created_by_publisher(second, token)
    os.rename(second + MARKER, second + GIVEN_UP)      # settled under it
    removed = []
    remove = os.remove
    monkeypatch.setattr(os, "remove", lambda path, *a, **k: (
        removed.append(str(path)), remove(path, *a, **k))[1])
    assert evidence_archives.end_publishing(
        second, token, whole=False, created=True,
        reads_whole=bundles.reads_whole) is False
    monkeypatch.undo()
    assert not os.path.exists(second)
    [aside] = _beside(run, SCRATCH)
    with open(os.path.join(run, aside), "rb") as handle:
        assert handle.read() == wrote
    assert not any(SUFFIX in path for path in removed), removed
    _the_first_is_the_evidence(root, run, first)


def test_a_whole_archive_under_the_name_is_not_moved_by_a_publisher_that_failed(
        tmp_path, monkeypatch):
    """What is under the name when such a publisher ends is read first:
    a whole archive (another writer's, put there since) stays."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    token = evidence_archives.begin_publishing(second)
    shutil.copyfile(made["bundlePath"], second)
    os.rename(second + MARKER, second + GIVEN_UP)
    assert evidence_archives.end_publishing(
        second, token, whole=False, created=True,
        reads_whole=bundles.reads_whole) is False
    assert bundles.sha256_file(second) == made["bundleSha256"]
    assert _beside(run, SCRATCH) == []


# --- a stream that fails its own check is not whole ---------------------------------------

@pytest.mark.parametrize("how", ["zeroed", "other bytes"])
@pytest.mark.parametrize("damaged", [1, 4, 6, 8])
def test_an_archive_whose_stream_fails_its_check_is_not_whole(
        tmp_path, monkeypatch, damaged, how):
    """The last eight bytes of a compressed stream are its check and its
    length. With them zeroed, or otherwise not as written, every member
    still reads, the stream does not end early, and the archive read as
    whole: a copy with such a tail was released under a digest that was
    not its publisher's, and then reused as the run's evidence."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    tail = (b"\0" * damaged if how == "zeroed"
            else bytes(byte ^ 0xFF for byte in data[-damaged:]))
    if data[-damaged:] == tail:
        # The top of the length is zero already for an archive this
        # small: zeroing it damages nothing.
        assert how == "zeroed" and damaged == 1
        tail = b"\x01"
    with open(second, "wb") as handle:
        handle.write(data[:-damaged] + tail)
    assert not bundles.reads_whole(second)
    assert not evidence_archives.reads_cut_short(second)    # it cannot be told
    making._marked(second, created=True, pid=making._a_process_that_has_ended(),
                   sha256=made["bundleSha256"], bytes=len(data))
    logged = []
    assert _settle(run, logged.append) == []
    # Kept and hidden: not removed, not moved, and nobody's evidence.
    assert os.path.getsize(second) == len(data)
    assert _beside(run, MARKER) == [os.path.basename(second) + MARKER]
    assert _beside(run, SCRATCH) == []
    _the_first_is_the_evidence(root, run, first)
    evidence, reused = evidence_publication.publish(run)
    assert evidence["bundlePath"] != second
    assert bundles.sha256_file(evidence["bundlePath"]) == evidence["bundleSha256"]
    with gzip.open(evidence["bundlePath"], "rb") as stream:
        while stream.read(1 << 20):
            pass


def test_a_whole_archive_still_reads_whole(tmp_path, monkeypatch):
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    assert bundles.reads_whole(made["bundlePath"])
    assert bundles.reads_whole(first["bundlePath"])
    # Zero bytes after the end of the stream are padding, as tar leaves it.
    padded = str(tmp_path / "padded.tar.gz")
    with open(padded, "wb") as handle:
        handle.write(data + b"\0" * 512)
    assert bundles.reads_whole(padded)


# --- smaller things that stayed for good ---------------------------------------------------

def test_a_marker_left_under_a_scratch_name_by_a_release_that_was_stopped_goes(
        tmp_path, monkeypatch):
    """A whole archive's marker is released in two steps: moved to a
    scratch name, and removed. Stopped between them, the marker's own
    lines stayed under the scratch name for good: no sweep removes a
    scratch file it has not read as cut short, and this is no archive."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    shutil.copyfile(made["bundlePath"], second)
    making._marked(second, created=True, pid=making._a_process_that_has_ended(),
                   sha256=made["bundleSha256"])

    class Stopped(BaseException):
        pass
    remove = os.remove

    def stopped(path, *args, **kwargs):
        if str(path).endswith(SCRATCH):
            raise Stopped()
        return remove(path, *args, **kwargs)
    with monkeypatch.context() as killed:
        killed.setattr(os, "remove", stopped)
        with pytest.raises(Stopped):
            _settle(run)
    [left] = _beside(run, SCRATCH)
    assert bundles.sha256_file(second) == made["bundleSha256"]   # released, and whole
    _settle(run)
    assert _beside(run, SCRATCH) == [left]              # not while it is fresh
    evidence_archives.sweep(run, now=time.time() + 7 * 3600)
    assert _beside(run, SCRATCH) == []
    # A whole archive under a scratch name is still never removed.
    kept = evidence_archives.scratch_for(_second(run, 5))
    shutil.copyfile(made["bundlePath"], kept)
    evidence_archives.sweep(run, now=time.time() + 7 * 3600)
    assert bundles.sha256_file(kept) == made["bundleSha256"]


def test_the_one_byte_a_stream_starts_with_is_a_stream_cut_short(tmp_path, monkeypatch):
    """A publisher stopped after the first byte of its copy left a file
    that read neither as whole nor as cut short, and stayed marked for
    good under a marker that said its publisher created it."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(b"\x1f")
    assert evidence_archives.reads_cut_short(second)
    making._marked(second, created=True, pid=making._a_process_that_has_ended())
    assert _settle(run) == [os.path.basename(second)]
    assert not os.path.exists(second) and len(_beside(run, SCRATCH)) == 1
    other = str(tmp_path / "other")
    with open(other, "wb") as handle:
        handle.write(b"x")
    assert not evidence_archives.reads_cut_short(other)


def _reads_of_archives(monkeypatch, counted):
    opened = builtins.open

    def counting(path, mode="r", *args, **kwargs):
        if isinstance(path, str) and SUFFIX in os.path.basename(path) \
                and "r" in mode and "b" in mode and not path.endswith(MARKER):
            counted.append(os.path.basename(path))
        return opened(path, mode, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", counting)


def test_a_marker_that_stays_is_said_once_for_as_long_as_nothing_changes(
        tmp_path, monkeypatch):
    """A file that can be neither kept nor moved stays marked, and the
    log said so again, twice in every decision, for good. It is said
    once, and again when the file or its marker changes. It is still
    READ at every decision: a reading that found nothing to go by may
    have failed, and the next one keeps a whole archive."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(data[:3000])                  # cut short, and never claimed
    making._marked(second, pid=making._a_process_that_has_ended())
    logged, counted = [], []
    _reads_of_archives(monkeypatch, counted)
    for _decision in range(4):
        assert _settle(run, logged.append) == []
    assert len(logged) == 1, logged
    assert counted.count(os.path.basename(second)) == 4, counted
    # It changes: it is read again, and what is found is said.
    with open(second, "ab") as handle:
        handle.write(data[3000:3100])
    _settle(run, logged.append)
    assert len(logged) == 2, logged
    # Its publisher's word arrives: it is settled.
    making._marked(second, created=True, pid=making._a_process_that_has_ended())
    assert _settle(run, logged.append) == [os.path.basename(second)]


def test_a_reading_that_failed_is_tried_again_at_the_next_decision(tmp_path, monkeypatch):
    """What is remembered is what a reading FOUND. A reading that failed
    found nothing, and is made again."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(data[:3000])
    making._marked(second, created=True, pid=making._a_process_that_has_ended())
    opened = builtins.open

    def failing(path, mode="r", *args, **kwargs):
        if isinstance(path, str) and path == second and "r" in mode:
            raise OSError(5, "Input/output error")
        return opened(path, mode, *args, **kwargs)
    with monkeypatch.context() as flaky:
        flaky.setattr(builtins, "open", failing)
        assert _settle(run) == []
    assert os.path.exists(second)
    assert _settle(run) == [os.path.basename(second)]


def test_a_whole_archive_kept_under_a_scratch_name_is_read_once(tmp_path, monkeypatch):
    """A whole archive under a scratch name is never removed, and once
    it was six hours old every sweep read it in full to find that out."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    kept = evidence_archives.scratch_for(_second(run))
    shutil.copyfile(made["bundlePath"], kept)
    long_ago = time.time() - 7 * 3600
    os.utime(kept, (long_ago, long_ago))
    counted = []
    _reads_of_archives(monkeypatch, counted)
    for _decision in range(4):
        evidence_archives.sweep(run)
    assert counted.count(os.path.basename(kept)) == 1, counted
    assert bundles.sha256_file(kept) == made["bundleSha256"]


# --- what is under a name that was given up, at every later decision -----------------------

def _given_up(path, **said):
    """A name that was given up: the marker as it was, under the name of
    the file that says so."""
    making._marked(path, **said)
    os.rename(path + MARKER, path + GIVEN_UP)


def test_a_file_under_a_given_up_name_is_settled_by_whoever_decides_next(
        tmp_path, monkeypatch):
    """The settler's second look can fail (the disk), and its publisher
    can be killed before it moves its own file. The next settlement
    finds the name given up with a file under it, and settles it by the
    same rule."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(data[:3000])
    _given_up(second, created=True, pid=making._a_process_that_has_ended())
    logged = []
    _settle(run, logged.append)
    assert not os.path.exists(second)
    [aside] = _beside(run, SCRATCH)
    with open(os.path.join(run, aside), "rb") as handle:
        assert handle.read() == data[:3000]
    assert aside in logged[0]
    assert _beside(run, GIVEN_UP) == [os.path.basename(second) + GIVEN_UP]
    _the_first_is_the_evidence(root, run, first)


def test_a_whole_archive_under_a_given_up_name_is_kept_and_the_name_is_its_own(
        tmp_path, monkeypatch):
    """A publisher taken for gone that finished: its archive is whole
    under a name that was given up as it began. It is kept, whoever
    wrote it, and the file that said the name was given up goes."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    shutil.copyfile(made["bundlePath"], second)
    _given_up(second, created=True, pid=making._a_process_that_has_ended())
    # A sweep alone does not go by the name: it has read nothing.
    evidence_archives.sweep(run, now=time.time() + 7 * 3600)
    assert _beside(run, GIVEN_UP) == [os.path.basename(second) + GIVEN_UP]
    _settle(run)
    assert _beside(run, GIVEN_UP) == []
    assert bundles.sha256_file(second) == made["bundleSha256"]
    assert evidence_archives.run_evidence_archive(os.listdir(run)) == os.path.basename(second)


@pytest.mark.parametrize("left", ["cut short, and nobody said they created it",
                                  "a closed stream with its archive cut"])
def test_what_cannot_be_settled_under_a_given_up_name_is_said_and_tried_again(
        tmp_path, monkeypatch, left):
    """What the rule does not let a settlement move is not moved under a
    given-up name either. It stays hidden there, and the log says to
    look at it: once, for as long as it does not change, and the file
    that says the name was given up stays for the next decision to go
    by, whatever later archive the run has."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    wrote = (data[:3000] if left.startswith("cut short")
             else gzip.compress(gzip.decompress(data)[:2048]))
    with open(second, "wb") as handle:
        handle.write(wrote)
    _given_up(second, created=not left.startswith("cut short"),
              pid=making._a_process_that_has_ended())
    logged = []
    for _decision in range(3):
        _settle(run, logged.append)
    assert len(logged) == 1 and "look at it" in logged[0], logged
    # The file that says the name was given up hides what is under the
    # name, as a marker would: a reader that goes by the name is not
    # given this file (test_a_given_up_name_hides_what_is_under_it).
    assert _not_whole_by_name(run) == []
    _the_first_is_the_evidence(root, run, first)
    shutil.copyfile(made["bundlePath"], _second(run, 2))      # a later archive
    for _decision in range(2):
        _settle(run, logged.append)
    assert len(logged) == 1, logged
    with open(second, "rb") as handle:
        assert handle.read() == wrote
    assert _beside(run, SCRATCH) == []
    assert _beside(run, GIVEN_UP) == [os.path.basename(second) + GIVEN_UP]
    # Its publisher's word arrives (the line was on its way): it is moved.
    if left.startswith("cut short"):
        with open(second + GIVEN_UP, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"created": "a-token"}) + "\n")
        _settle(run, logged.append)
        assert not os.path.exists(second) and len(_beside(run, SCRATCH)) == 1


def test_a_given_up_name_with_nothing_under_it_goes_once_a_later_archive_is_there(
        tmp_path, monkeypatch):
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    _given_up(second, pid=making._a_process_that_has_ended())
    _settle(run)
    assert _beside(run, GIVEN_UP) == [os.path.basename(second) + GIVEN_UP]
    shutil.copyfile(made["bundlePath"], _second(run, 2))
    _settle(run)
    assert _beside(run, GIVEN_UP) == []


# --- found by an independent read of this change (2026-12-19) ------------------------------

def test_a_claim_is_for_the_file_that_was_moved_and_for_no_later_one(
        tmp_path, monkeypatch):
    """A publisher is stopped part-way; its file is moved aside and the
    name is given up, in the ordinary way. The file that says so still
    carried the publisher's line that it created a file, so whatever
    came under the name later and read as cut short was moved as "a file
    its publisher created": a copy another writer was making was moved
    in the middle, and finished under a scratch name."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(data[:3000])
    making._marked(second, created=True, pid=making._a_process_that_has_ended())
    assert _settle(run) == [os.path.basename(second)]
    [aside] = _beside(run, SCRATCH)
    assert _beside(run, GIVEN_UP) == [os.path.basename(second) + GIVEN_UP]
    # Another writer, which knows nothing of markers, copies an archive
    # under the name, and a decision is made in the middle of it.
    logged = []
    with open(second, "wb") as copying:
        copying.write(data[:2500])
        copying.flush()
        _settle(run, logged.append)
        assert os.path.exists(second), logged
        assert _beside(run, SCRATCH) == [aside]
        assert "is used" in logged[0] and "look at it" in logged[0]
        copying.write(data[2500:])
    _settle(run)
    assert bundles.sha256_file(second) == made["bundleSha256"]
    assert _beside(run, GIVEN_UP) == []


def test_a_scratch_file_that_only_starts_like_a_marker_is_left(tmp_path, monkeypatch):
    """Only the marker of the archive a scratch name is beside is
    removed as a marker: a person's file that starts like one is left."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = _second(run)
    theirs = evidence_archives.scratch_for(second)
    with open(theirs, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"token": "abc", "archive": "another.tar.gz"}) + "\nmore\n")
    released = evidence_archives.scratch_for(second)
    with open(released, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"token": "abc", "pid": 4242,
                                 "archive": os.path.basename(second)}) + "\n")
    evidence_archives.sweep(run, now=time.time() + 7 * 3600)
    assert _beside(run, SCRATCH) == [os.path.basename(theirs)]


def test_a_packager_that_fails_with_its_marker_gone_moves_what_it_wrote(
        tmp_path, monkeypatch):
    """The real packager, taken for gone after it began to write: a
    settler gives its name up, and its look at what is under the name
    fails (the disk), so the file stays. The packager then meets a full
    disk, closes its compressed stream over the archive it had begun,
    and ends: it moves that file to a scratch name itself. No settlement
    would, since it reads as neither whole nor cut short."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    state = {}
    begin, add = evidence_archives.begin_publishing, bundles._add_files

    def begun(path, **said):
        state["path"], state["token"] = path, begin(path, **said)
        return state["token"]

    def added(tar, files):
        out = add(tar, files)
        # What that settler leaves: the name given up, the file under it.
        assert evidence_archives._withdraw(state["path"], state["token"])
        state["under the name"] = os.path.exists(state["path"])
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(evidence_archives, "begin_publishing", begun)
    monkeypatch.setattr(bundles, "_add_files", added)
    with pytest.raises(OSError, match="No space left"):
        bundles.package_evidence(run)
    monkeypatch.undo()
    assert state["under the name"]
    assert not os.path.exists(state["path"])
    [aside] = _beside(run, SCRATCH)
    assert os.path.getsize(os.path.join(run, aside)) > 0
    assert evidence_archives._stream_reads(os.path.join(run, aside)) == "whole"
    assert not bundles.reads_whole(os.path.join(run, aside))
    _the_first_is_the_evidence(root, run, first)


# --- found by a second independent read of this change (2026-12-19) ------------------------

def _a_copy_in_progress_is_moved(run, second, data):
    """Another writer copies under the given-up name, and a decision is
    made in the middle: whether its file was moved from under the name."""
    with open(second, "wb") as copying:
        copying.write(data[:2500])
        copying.flush()
        _settle(run)
        moved = not os.path.exists(second)
        copying.write(data[2500:])
    return moved


@pytest.mark.parametrize("how", ["the line cannot be written (a full disk)",
                                 "the settler is stopped as it is to write the line",
                                 "another settler gives the name up meanwhile",
                                 "the line is cut short"])
def test_a_claim_is_used_before_the_file_is_moved_and_never_after(
        tmp_path, monkeypatch, how):
    """That a claim is used was written AFTER the file had been moved,
    and a line that did not land left the claim good for the next file
    under the name. It is written first: where it does not land, nothing
    is moved, and the same settlement is tried again."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(data[:3000])
    making._marked(second, created=True, pid=making._a_process_that_has_ended())
    real_open = os.open

    class Stopped(BaseException):
        pass

    def opening(path, flags, *args, **kwargs):
        if isinstance(path, str) and path.endswith(MARKER) and flags & os.O_APPEND:
            if how.startswith("the line cannot"):
                raise OSError(28, "No space left on device")
            if how.startswith("the settler is stopped"):
                raise Stopped()
            if how.startswith("another settler"):
                evidence_archives._withdraw(second, "a-token")
            if how.startswith("the line is cut"):
                descriptor = real_open(path, flags, *args, **kwargs)
                os.write(descriptor, b'{"asi')
                os.close(descriptor)
                raise Stopped()
        return real_open(path, flags, *args, **kwargs)
    with monkeypatch.context() as patched:
        patched.setattr(os, "open", opening)
        try:
            _settle(run)
        except Stopped:
            pass
        # Nothing was moved without the line.
        assert os.path.exists(second) and _beside(run, SCRATCH) == []
    _settle(run)                        # the next decision
    assert not os.path.exists(second)
    assert len(_beside(run, SCRATCH)) == 1
    assert _beside(run, GIVEN_UP) == [os.path.basename(second) + GIVEN_UP]
    for _copy in range(2):
        assert not _a_copy_in_progress_is_moved(run, second, data)
        assert len(_beside(run, SCRATCH)) == 1


def test_a_publisher_whose_file_was_moved_removes_nothing_under_its_name(
        tmp_path, monkeypatch):
    """A settlement moved the publisher's file and could not read it
    where it put it, so the marker stays. Another writer puts a whole
    archive under the name, and the publisher then ends without one: it
    unlinked what was under its name, which was no longer its file."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    token = evidence_archives.begin_publishing(second)
    landing = open(second, "xb")
    evidence_archives.created_by_publisher(second, token)
    landing.write(data[:3000])
    landing.flush()
    reads = evidence_archives.reads_cut_short
    with monkeypatch.context() as patched:
        patched.setattr(evidence_archives, "_publisher_is_gone", lambda said, now: True)

        def failing(path):
            if path.endswith(SCRATCH):
                raise OSError(5, "Input/output error")
            return reads(path)
        patched.setattr(evidence_archives, "reads_cut_short", failing)
        _settle(run)
    assert os.path.exists(second + MARKER) and not os.path.exists(second)
    shutil.copyfile(made["bundlePath"], second)          # another writer's
    landing.close()
    evidence_archives.end_publishing(
        second, token, whole=False, created=True, reads_whole=bundles.reads_whole)
    assert bundles.sha256_file(second) == made["bundleSha256"]
    # Nothing under the name was touched, and the marker stays until a
    # settlement has read the file: it is whole, and is kept.
    assert os.path.exists(second + MARKER)
    with monkeypatch.context() as patched:
        patched.setattr(evidence_archives, "_publisher_is_gone", lambda said, now: True)
        assert _settle(run) == [os.path.basename(second)]
    assert bundles.sha256_file(second) == made["bundleSha256"]
    assert _beside(run, MARKER) == [] and _beside(run, GIVEN_UP) == []


@pytest.mark.parametrize("under", ["cut short", "what cannot be told"])
def test_a_publisher_whose_file_was_taken_moves_nothing_of_another_writers(
        tmp_path, monkeypatch, under):
    """The publisher's file was moved, and a writer that knows nothing
    of markers has a file under the name that is not whole (yet). The
    publisher, ending without a whole archive, moved it to a scratch
    name: it is not the file the publisher created."""
    root, run, first, made, data, second, token, landing = _a_publisher_taken_for_gone(
        tmp_path, monkeypatch)
    reads = evidence_archives.reads_cut_short
    with monkeypatch.context() as patched:
        patched.setattr(evidence_archives, "_publisher_is_gone", lambda said, now: True)

        def failing(path):
            if path.endswith(SCRATCH):
                raise OSError(5, "Input/output error")
            return reads(path)
        patched.setattr(evidence_archives, "reads_cut_short", failing)
        _settle(run)
    assert not os.path.exists(second) and len(_beside(run, SCRATCH)) == 1
    with open(second, "wb") as theirs:
        theirs.write(data[:2500] if under == "cut short"
                     else gzip.compress(gzip.decompress(data)[:2048]))
    landing.close()
    evidence_archives.end_publishing(
        second, token, whole=False, created=True, reads_whole=bundles.reads_whole)
    assert os.path.exists(second) and len(_beside(run, SCRATCH)) == 1
    assert os.path.exists(second + MARKER)           # and it stays hidden
    _the_first_is_the_evidence(root, run, first)
    # Whatever the file reads as, somebody is asked to look at it: no
    # settlement will ever move it.
    logged = []
    with monkeypatch.context() as patched:
        patched.setattr(evidence_archives, "_publisher_is_gone", lambda said, now: True)
        for _decision in range(2):
            assert _settle(run, logged.append) == []
    assert len(logged) == 1 and "look at it" in logged[0], logged
    assert os.path.exists(second) and os.path.exists(second + MARKER)


def test_a_file_that_goes_from_under_a_given_up_name_as_it_is_read_is_nothing(
        tmp_path, monkeypatch):
    """Its publisher moved it itself meanwhile: nothing is under the
    name, and the log does not ask anybody to look at a file that is not
    there."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(data[:3000])
    _given_up(second, created=True, pid=making._a_process_that_has_ended())

    def gone(path):
        os.rename(path, evidence_archives.scratch_for(path))
        raise FileNotFoundError(2, "No such file or directory", path)
    monkeypatch.setattr(evidence_archives, "_stream_reads", gone)
    logged = []
    _settle(run, logged.append)
    assert logged == []


# --- found by a third independent read of this change (2026-12-19) -------------------------

def _a_publisher_taken_for_gone(tmp_path, monkeypatch):
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    token = evidence_archives.begin_publishing(second)
    landing = open(second, "xb")
    evidence_archives.created_by_publisher(second, token)
    landing.write(data[:3000])
    landing.flush()
    return root, run, first, made, data, second, token, landing


def test_a_publisher_does_not_leave_its_own_file_where_a_settler_was_stopped(
        tmp_path, monkeypatch):
    """A settlement records that it is taking the file and is stopped
    before it moves it. The publisher, which was still there, then ends
    without a whole archive: it went by the settler's line, left its own
    part-written file under the name, and removed its marker. It cannot
    tell whether the file under the name is still its own, so it touches
    nothing there, and the marker stays: the file is nobody's evidence,
    and the next settlement asks for it to be looked at."""
    root, run, first, made, data, second, token, landing = _a_publisher_taken_for_gone(
        tmp_path, monkeypatch)
    move = os.rename

    class Stopped(BaseException):
        pass

    def stopped(source, target, *args, **kwargs):
        if source == second:
            raise Stopped()
        return move(source, target, *args, **kwargs)
    with monkeypatch.context() as patched:
        patched.setattr(evidence_archives, "_publisher_is_gone", lambda said, now: True)
        patched.setattr(os, "rename", stopped)
        with pytest.raises(Stopped):
            _settle(run)
    assert os.path.exists(second) and os.path.exists(second + MARKER)
    landing.close()
    evidence_archives.end_publishing(
        second, token, whole=False, created=True, reads_whole=bundles.reads_whole)
    assert os.path.exists(second) and os.path.exists(second + MARKER)
    assert _beside(run, SCRATCH) == []
    _the_first_is_the_evidence(root, run, first)
    logged = []
    with monkeypatch.context() as patched:
        patched.setattr(evidence_archives, "_publisher_is_gone", lambda said, now: True)
        for _decision in range(2):
            assert _settle(run, logged.append) == []
    assert len(logged) == 1 and "look at it" in logged[0], logged
    assert os.path.exists(second) and os.path.exists(second + MARKER)
    _the_first_is_the_evidence(root, run, first)


def test_a_line_that_lands_in_part_is_written_to_its_end(tmp_path, monkeypatch):
    """A write may take part of what it was given and say so: the rest
    was never written, the file was moved all the same, and the claim
    stayed good for the next file under the name."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(data[:3000])
    making._marked(second, created=True, pid=making._a_process_that_has_ended())
    write, short = os.write, []

    def writing(descriptor, payload):
        if b'"aside"' in bytes(payload) and not short:
            short.append(len(payload))
            return write(descriptor, bytes(payload)[:9])
        return write(descriptor, payload)
    with monkeypatch.context() as patched:
        patched.setattr(os, "write", writing)
        _settle(run)
    assert short
    for _copy in range(2):
        assert not _a_copy_in_progress_is_moved(run, second, data)
        os.unlink(second)


def test_a_second_settler_does_not_move_what_came_after_the_first_moved_the_file(
        tmp_path, monkeypatch):
    """Two settlers both read the claim as good. The first records that
    it takes the file and moves it; another writer puts a whole archive
    under the name; the second then recorded the same and moved THAT."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(data[:3000])
    making._marked(second, created=True, pid=making._a_process_that_has_ended())
    read, between = evidence_archives._marker_file_as_read, []

    def reading(marker):
        said = read(marker)
        if not between:
            between.append(True)
            # The other settler, start to end, and then the writer.
            assert evidence_archives._set_aside(second, "a-token")[0] == "aside"
            shutil.copyfile(made["bundlePath"], second)
        return said
    with monkeypatch.context() as patched:
        patched.setattr(evidence_archives, "_marker_file_as_read", reading)
        assert evidence_archives._set_aside(second, "a-token") == ("not", None)
    assert bundles.sha256_file(second) == made["bundleSha256"]
    assert len(_beside(run, SCRATCH)) == 1
    # And the claim is still used: one settler took one file.
    assert not read(second + MARKER)[1].get("created")


def test_nothing_is_moved_on_a_claim_that_is_used(tmp_path, monkeypatch):
    """Whoever calls: the marker is read again by the step that moves."""
    root, run, first = making._a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made, data = _apart(tmp_path, run)
    second = _second(run)
    with open(second, "wb") as handle:
        handle.write(data[:3000])
    making._marked(second, created=True, pid=making._a_process_that_has_ended())
    with open(second + MARKER, "a", encoding="utf-8") as handle:
        handle.write("\n" + json.dumps({"aside": "a-token"}) + "\n")
    assert evidence_archives._set_aside(second, "a-token") == ("not", None)
    assert os.path.exists(second) and _beside(run, SCRATCH) == []
