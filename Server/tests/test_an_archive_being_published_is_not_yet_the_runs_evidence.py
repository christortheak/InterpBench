"""An archive that is still being written is not yet the run's evidence.

A corrected archive is made and validated in scratch, and then given its
name in the run by a step that cannot replace a file. Where the filesystem
makes hard links, the name appears with every byte behind it. Where it
makes none, the name was created first and the bytes copied into it: for
as long as the copy took, and for good after a process was killed in the
middle of it, the run's highest generation was a part-written file. Every
reader goes by the name: the run listing, the housekeeping scan, the
choice of the run's evidence, and the publication rule's own "current". A
twelve-byte archive was the run's evidence, and the verified one beside it
was called superseded (a fourth review of the controller, 2026-12-19, D6).

Whoever creates an archive's name in a run now holds its marker while it
does: ``<archive>.publishing`` is created first, exclusively, and removed
after the archive is whole and synced. An archive with its marker beside
it is nobody's evidence, by the one name rule, so the earlier verified
archive stays the choice throughout; its name is still taken, so no other
publisher uses it. The packager's own first write into a run, which is
written in place on every filesystem, holds the marker the same way.

What a stopped publisher left is settled by the next decision in that run,
by what the marker records and nothing else: an archive with the digest
the marker gives was whole and is kept; a file the marker says its
publisher created is removed, and the name is given up
(``<archive>.withdrawn``), so it is never begun again; anything else is
left exactly as it is. What a second independent review found in that
settlement is held in
``test_what_a_stopped_publisher_left_is_settled_once``.

Nothing is replaced, by either path, whenever a file appears, and nothing
is removed that the publisher did not say it created.
"""
import gzip
import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading

import pytest

import steerlab_server
from steerlab_server.api import housekeeping
from steerlab_server.experiment import bundles, catalog, evidence_publication

import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_a_superseded_archive_is_offered_nowhere as offered
import test_sharding as fanout

SUFFIX = ".evidence-bundle.tar.gz"
MARKER = ".publishing"
#: Beside a name that was taken and given up.
GIVEN_UP = ".withdrawn"
#: What ends the scratch name a part-written file is set aside under.
SCRATCH = ".writing"


def _set_aside_whole(directory):
    """The one file a settlement set aside is there, with every byte the
    stopped publisher wrote: moved, and not removed."""
    [aside] = [name for name in os.listdir(directory) if name.endswith(SCRATCH)]
    with open(os.path.join(directory, aside), "rb") as handle:
        assert handle.read() == CUT_SHORT
#: The beginning of a compressed stream, and no more: what a publisher
#: that was stopped in the middle of a write leaves under its name. (A
#: settlement moves a file aside only when it reads as this; changed
#: 2026-12-19, when it removed whatever its marker claimed.)
CUT_SHORT = gzip.compress(bytes(range(256)) * 16)[:60]


def _a_run_owed_a_second_archive(tmp_path, monkeypatch):
    """A run with a verified archive that has since gained a file: the
    publication rule makes a second archive beside the first."""
    root, _shards, run, _whole = repaired._merged_study(tmp_path, monkeypatch)
    first = bundles.package_evidence(run)
    with open(os.path.join(run, "late.txt"), "w", encoding="utf-8") as handle:
        handle.write("late")
    return root, run, first


def _no_hard_links(monkeypatch):
    """A filesystem that makes no hard link to an archive's final name."""
    link = os.link

    def refused(source, target, *args, **kwargs):
        if str(target).endswith(SUFFIX):
            raise OSError(1, "Operation not permitted")
        return link(source, target, *args, **kwargs)
    monkeypatch.setattr(os, "link", refused)


def _the_first_is_the_runs_evidence(root, run, first):
    """Every reader that goes by the name chooses the first archive, and
    none is shown the one in the making."""
    name, names = os.path.basename(first["bundlePath"]), os.listdir(run)
    assert bundles.run_evidence_archive(names) == name
    assert bundles.superseded_evidence_archives(names) == []
    [listed] = [one for one in catalog.list_runs(root)
                if one.id == os.path.basename(run)]
    assert listed.evidenceBundle == name
    assert [one for one in listed.files if SUFFIX in one] == [name]
    assert [entry.name for entry in listed.fileEntries] == listed.files
    roots = offered._roots(root)
    assert [os.path.basename(one["path"]) for one
            in housekeeping.scan_evidence_bundles(roots=roots)] == [name]
    assert housekeeping.scan_superseded_evidence_bundles(roots=roots) == []
    # The first archive is as it was.
    assert bundles.sha256_file(first["bundlePath"]) == first["bundleSha256"]


def _in_the_making(run):
    return sorted(name for name in os.listdir(run)
                  if name.endswith(SUFFIX + MARKER))


def test_the_earlier_archive_stays_the_choice_while_a_copy_is_in_progress(
        tmp_path, monkeypatch):
    root, run, first = _a_run_owed_a_second_archive(tmp_path, monkeypatch)
    _no_hard_links(monkeypatch)
    copy, started, go = shutil.copyfileobj, threading.Event(), threading.Event()

    def paused(source, landing, *args, **kwargs):
        if not str(getattr(source, "name", "")).endswith(SUFFIX):
            return copy(source, landing, *args, **kwargs)
        landing.write(source.read(12))
        landing.flush()
        started.set()
        assert go.wait(30)
        return copy(source, landing, *args, **kwargs)
    monkeypatch.setattr(shutil, "copyfileobj", paused)
    done: dict = {}

    def publish():
        try:
            done["evidence"], done["reused"] = evidence_publication.publish(run)
        except BaseException as exc:  # noqa: BLE001 - shown by the test
            done["error"] = exc
    worker = threading.Thread(target=publish)
    worker.start()
    try:
        assert started.wait(30), done
        # Twelve bytes are under the second archive's name.
        second = os.path.join(run, os.path.basename(run) + ".repaired-1" + SUFFIX)
        assert os.path.getsize(second) == 12
        _the_first_is_the_runs_evidence(root, run, first)
        # Its name is taken all the same: another publisher goes past it.
        assert bundles.next_archive_name(
            os.path.basename(run), os.listdir(run)) == (
            os.path.basename(run) + ".repaired-2" + SUFFIX)
    finally:
        go.set()
        worker.join(30)
    assert "error" not in done, done
    evidence = done["evidence"]
    assert done["reused"] is False and evidence["bundlePath"] == second
    assert bundles.sha256_file(second) == evidence["bundleSha256"]
    assert _in_the_making(run) == []
    assert bundles.run_evidence_archive(os.listdir(run)) == os.path.basename(second)
    assert bundles.superseded_evidence_archives(os.listdir(run)) == [
        os.path.basename(first["bundlePath"])]
    assert "late.txt" in archives._imported(tmp_path, evidence, os.path.basename(run))
    assert fanout._staging_entries(root) == []


_KILLED_MID_COPY = textwrap.dedent("""
    import os, shutil, sys
    from steerlab_server.experiment import evidence_publication
    link = os.link
    def refused(source, target, *args, **kwargs):
        if str(target).endswith({suffix!r}):
            raise OSError(1, "Operation not permitted")
        return link(source, target, *args, **kwargs)
    os.link = refused
    copy = shutil.copyfileobj
    def killed(source, landing, *args, **kwargs):
        if not str(getattr(source, "name", "")).endswith({suffix!r}):
            return copy(source, landing, *args, **kwargs)
        landing.write(source.read(12))
        landing.flush()
        os.fsync(landing.fileno())
        os._exit(9)
    shutil.copyfileobj = killed
    evidence_publication.publish(sys.argv[1])
""")


def _a_publisher_is_killed_mid_copy(run):
    """A real process publishes the run's archive on a filesystem that
    makes no hard links, and dies with twelve bytes copied."""
    engine = os.path.dirname(os.path.dirname(steerlab_server.__file__))
    ended = subprocess.run(
        [sys.executable, "-c", _KILLED_MID_COPY.format(suffix=SUFFIX), run],
        cwd=engine, capture_output=True, text=True, timeout=120)
    assert ended.returncode == 9, ended.stderr


def test_the_earlier_archive_stays_the_choice_after_a_kill_mid_copy(
        tmp_path, monkeypatch):
    root, run, first = _a_run_owed_a_second_archive(tmp_path, monkeypatch)
    _a_publisher_is_killed_mid_copy(run)
    second = os.path.join(run, os.path.basename(run) + ".repaired-1" + SUFFIX)
    assert os.path.getsize(second) == 12
    _the_first_is_the_runs_evidence(root, run, first)
    # And after a restart, by a controller that reads the directory again.
    jobs = repaired._controller(tmp_path)
    assert [os.path.basename(one["path"]) for one
            in housekeeping.scan_evidence_bundles(
                jobs=jobs, roots=offered._roots(root))] == [
        os.path.basename(first["bundlePath"])]

    # The next publication in the run settles what was left: the part
    # written file goes, and a whole archive is published under a name of
    # its own. The interrupted one's name is given up, so it is never
    # used again by anyone.
    evidence, reused = evidence_publication.publish(run)
    assert reused is False
    assert bundles.sha256_file(evidence["bundlePath"]) == evidence["bundleSha256"]
    assert not os.path.exists(second)
    assert _in_the_making(run) == []
    assert os.path.exists(second + GIVEN_UP)
    assert os.path.basename(evidence["bundlePath"]) == (
        os.path.basename(run) + ".repaired-2" + SUFFIX)
    assert archives._archives(run) == sorted(
        os.path.basename(one) for one in (first["bundlePath"],
                                          evidence["bundlePath"]))
    assert bundles.run_evidence_archive(os.listdir(run)) == os.path.basename(
        evidence["bundlePath"])
    assert bundles.superseded_evidence_archives(os.listdir(run)) == [
        os.path.basename(first["bundlePath"])]
    [listed] = [one for one in catalog.list_runs(root)
                if one.id == os.path.basename(run)]
    assert listed.evidenceBundle == os.path.basename(evidence["bundlePath"])
    assert not any(MARKER in name for name in listed.files)
    # Asked again, the answer is the same archive, and nothing more is made.
    again, reused = evidence_publication.publish(run)
    assert (again["bundlePath"], again["bundleSha256"], reused) == (
        evidence["bundlePath"], evidence["bundleSha256"], True)
    assert "late.txt" in archives._imported(tmp_path, evidence, os.path.basename(run))
    assert bundles.sha256_file(first["bundlePath"]) == first["bundleSha256"]
    # With a whole archive of a later generation there, nothing is kept
    # off the name that was given up, and nothing of the publication is
    # left in the run.
    assert [name for name in os.listdir(run)
            if name.endswith((MARKER, GIVEN_UP))] == []


def _a_process_that_has_ended():
    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait(60)
    return ended.pid


def _marked(path, created=False, **said):
    """A marker as a publisher on this machine writes it. ``created``:
    it went on to say that it created the file itself."""
    from steerlab_server.experiment import evidence_archives
    said = {"archive": os.path.basename(path), "token": "a-token",
            "host": evidence_archives._this_host(), "startedAt": 0.0, **said}
    with open(path + MARKER, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(said) + "\n")
        if created:
            handle.write(json.dumps({"created": said["token"]}) + "\n")


def test_a_copy_that_finished_before_its_publisher_died_is_kept(
        tmp_path, monkeypatch):
    """Killed after the last byte was synced and before the marker went:
    the archive is whole, by the digest its marker gives for it. It is
    kept, and held to the run like any archive that is there."""
    root, run, first = _a_run_owed_a_second_archive(tmp_path, monkeypatch)
    made = bundles.package_evidence(
        run, output_path=str(tmp_path / "made-apart" / "candidate.tar.gz"))
    second = os.path.join(run, os.path.basename(run) + ".repaired-1" + SUFFIX)
    shutil.copyfile(made["bundlePath"], second)
    _marked(second, pid=_a_process_that_has_ended(), sha256=made["bundleSha256"])
    _the_first_is_the_runs_evidence(root, run, first)

    evidence, reused = evidence_publication.publish(run)
    assert (evidence["bundlePath"], evidence["bundleSha256"], reused) == (
        second, made["bundleSha256"], True)
    assert _in_the_making(run) == []
    assert archives._archives(run) == sorted(
        os.path.basename(one) for one in (first["bundlePath"], second))


def test_a_publication_that_is_still_going_is_left_alone(tmp_path, monkeypatch):
    """A marker whose publisher is alive is not settled by anyone else:
    its name is passed over, and its bytes are not touched."""
    root, run, first = _a_run_owed_a_second_archive(tmp_path, monkeypatch)
    # This publisher never finishes: the wait for it is cut short.
    monkeypatch.setattr(evidence_publication, "PUBLICATION_WAIT_SECONDS", 0.2,
                        raising=False)
    second = os.path.join(run, os.path.basename(run) + ".repaired-1" + SUFFIX)
    with open(second, "wb") as handle:
        handle.write(b"twelve bytes")
    import time
    from steerlab_server.experiment import evidence_archives
    _marked(second, created=True, pid=os.getpid(), startedAt=time.time(),
            process=evidence_archives._PROCESS, sha256="0" * 64)

    evidence, reused = evidence_publication.publish(run)
    assert reused is False
    assert os.path.basename(evidence["bundlePath"]) == (
        os.path.basename(run) + ".repaired-2" + SUFFIX)
    assert fanout._read(second) == b"twelve bytes"
    assert _in_the_making(run) == [os.path.basename(second) + MARKER]
    assert bundles.run_evidence_archive(os.listdir(run)) == os.path.basename(
        evidence["bundlePath"])
    # The one in the making supersedes nothing and is superseded by nothing.
    assert bundles.superseded_evidence_archives(os.listdir(run)) == [
        os.path.basename(first["bundlePath"])]


def test_a_name_that_appears_during_the_copy_is_never_replaced(
        tmp_path, monkeypatch):
    """Another writer creates the final name between the marker and the
    copy: its file is left exactly as it is, and the next name is taken."""
    root, run, first = _a_run_owed_a_second_archive(tmp_path, monkeypatch)
    _no_hard_links(monkeypatch)
    second = os.path.join(run, os.path.basename(run) + ".repaired-1" + SUFFIX)
    opened, raced = os.open, []

    def racing(path, flags, *args, **kwargs):
        if (os.fspath(path) == second and flags & os.O_EXCL and not raced):
            raced.append(True)
            with open(second, "wb") as theirs:
                theirs.write(b"another writer's")
        return opened(path, flags, *args, **kwargs)
    monkeypatch.setattr(os, "open", racing)

    evidence, reused = evidence_publication.publish(run)
    assert raced and fanout._read(second) == b"another writer's"
    assert os.path.basename(evidence["bundlePath"]) == (
        os.path.basename(run) + ".repaired-2" + SUFFIX)
    assert bundles.sha256_file(evidence["bundlePath"]) == evidence["bundleSha256"]
    assert _in_the_making(run) == []


def test_where_hard_links_work_the_name_appears_whole_and_marked(
        tmp_path, monkeypatch):
    """A hard link gives the name every byte at once. The marker is held
    around it all the same: whoever creates a name holds its marker, so a
    marker never ends up beside another publisher's archive."""
    root, run, first = _a_run_owed_a_second_archive(tmp_path, monkeypatch)
    seen = []
    link = os.link

    def watched(source, target, *args, **kwargs):
        before = sorted(os.listdir(run))
        done = link(source, target, *args, **kwargs)
        seen.append((before, os.path.getsize(target) == os.path.getsize(source),
                     bundles.run_evidence_archive(os.listdir(run))))
        return done
    monkeypatch.setattr(os, "link", watched)
    evidence, reused = evidence_publication.publish(run)
    assert reused is False
    name = os.path.basename(evidence["bundlePath"])
    [(before, whole, chosen)] = [one for one in seen if name + MARKER in one[0]]
    assert name not in before and whole
    assert chosen == os.path.basename(first["bundlePath"])
    assert _in_the_making(run) == []
    assert bundles.run_evidence_archive(os.listdir(run)) == name


def test_only_a_cut_short_file_its_publisher_said_it_created_is_ever_set_aside(
        tmp_path, monkeypatch):
    """A publisher stopped after taking a name and before creating the
    file: whatever is under the name is not its own. A whole archive
    there is left exactly as it is, and its marker goes: it is as it
    would be had that publisher never taken the name. (Changed
    2026-12-19: a whole file under a marker that claimed it used to be
    removed, and a cut-short one under a marker that did not was shown.)"""
    from steerlab_server.experiment import evidence_archives

    def settle():
        return evidence_archives.settle_interrupted(
            run, digest_of=bundles.sha256_file, reads_whole=bundles.reads_whole)
    root, run, first = _a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = os.path.join(run, os.path.basename(run) + ".repaired-1" + SUFFIX)
    shutil.copyfile(first["bundlePath"], second)
    _marked(second, pid=_a_process_that_has_ended(), sha256="0" * 64)
    assert bundles.run_evidence_archive(os.listdir(run)) == os.path.basename(
        first["bundlePath"])
    assert settle() == [os.path.basename(second)]
    assert bundles.sha256_file(second) == first["bundleSha256"]
    assert _in_the_making(run) == []
    assert bundles.run_evidence_archive(os.listdir(run)) == os.path.basename(second)
    # The same whole file under a marker that says its publisher created
    # it is whole all the same, and is kept.
    _marked(second, created=True, pid=_a_process_that_has_ended())
    assert settle() == [os.path.basename(second)]
    assert bundles.sha256_file(second) == first["bundleSha256"]
    # A file that is cut short, which nobody said they created, is not
    # this publication's to move: it stays, marked, and nobody's evidence.
    third = os.path.join(run, os.path.basename(run) + ".repaired-2" + SUFFIX)
    with open(third, "wb") as handle:
        handle.write(CUT_SHORT)
    _marked(third, pid=_a_process_that_has_ended())
    assert settle() == []
    assert os.path.getsize(third) == len(CUT_SHORT)
    assert _in_the_making(run) == [os.path.basename(third) + MARKER]
    assert bundles.run_evidence_archive(os.listdir(run)) == os.path.basename(second)
    # And once its marker says the publisher created it, it is what a
    # publication cut short left: it is set aside, and not unlinked.
    _marked(third, created=True, pid=_a_process_that_has_ended())
    assert settle() == [os.path.basename(third)]
    assert not os.path.exists(third) and _in_the_making(run) == []
    [aside] = [name for name in os.listdir(run) if name.endswith(SCRATCH)]
    with open(os.path.join(run, aside), "rb") as handle:
        assert handle.read() == CUT_SHORT
    assert bundles.sha256_file(first["bundlePath"]) == first["bundleSha256"]


def test_an_empty_file_under_a_stopped_publishers_name_is_never_evidence(
        tmp_path, monkeypatch):
    """A publisher says it created the file before it writes a byte. One
    stopped between the create and saying so leaves an empty file. It is
    never evidence. Nobody said they created it, and a writer that knows
    nothing of markers may have only now opened it, so it is not removed
    either, however old it is: it stays, marked. (Twice changed on
    2026-12-19: it was first removed once five minutes old, which took
    the file a writer had open from under it.)"""
    from steerlab_server.experiment import evidence_archives
    root, run, first = _a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = os.path.join(run, os.path.basename(run) + ".repaired-1" + SUFFIX)
    open(second, "wb").close()
    os.utime(second, (5.0, 5.0))
    _marked(second, pid=_a_process_that_has_ended())
    _the_first_is_the_runs_evidence(root, run, first)
    assert evidence_archives.settle_interrupted(
        run, digest_of=bundles.sha256_file,
        reads_whole=bundles.reads_whole) == []
    assert os.path.exists(second) and os.path.getsize(second) == 0
    assert _in_the_making(run) == [os.path.basename(second) + MARKER]
    assert not os.path.exists(second + GIVEN_UP)
    _the_first_is_the_runs_evidence(root, run, first)
    evidence, reused = evidence_publication.publish(run)
    assert os.path.basename(evidence["bundlePath"]) == (
        os.path.basename(run) + ".repaired-2" + SUFFIX)


def test_a_name_taken_and_never_used_is_given_up(tmp_path, monkeypatch):
    """Changed 2026-12-19: the name used to be released and taken again by
    the next publication. A reader that settles the same marker late
    would then find that publication's marker under it, so a name that
    was taken is given up, and the next publication takes the next one."""
    from steerlab_server.experiment import evidence_archives
    root, run, first = _a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = os.path.join(run, os.path.basename(run) + ".repaired-1" + SUFFIX)
    _marked(second, pid=_a_process_that_has_ended())
    assert evidence_archives.settle_interrupted(run) == [os.path.basename(second)]
    assert _in_the_making(run) == []
    with pytest.raises(FileExistsError):
        evidence_archives.begin_publishing(second)
    evidence, reused = evidence_publication.publish(run)
    assert reused is False and os.path.basename(evidence["bundlePath"]) == (
        os.path.basename(run) + ".repaired-2" + SUFFIX)
    assert not os.path.exists(second)


def test_a_name_that_was_begun_and_cut_short_is_never_begun_again(
        tmp_path, monkeypatch):
    """Two readers can settle one interrupted publication. If the name
    could be taken again in between, the slower one would remove a whole
    archive under it. The marker stays, so the name cannot be."""
    from steerlab_server.experiment import evidence_archives
    root, run, first = _a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = os.path.join(run, os.path.basename(run) + ".repaired-1" + SUFFIX)
    with open(second, "wb") as handle:
        handle.write(CUT_SHORT)
    _marked(second, created=True, pid=_a_process_that_has_ended())
    assert evidence_archives.settle_interrupted(run) == [os.path.basename(second)]
    with pytest.raises(FileExistsError):
        evidence_archives.begin_publishing(second)
    assert bundles.next_archive_name(os.path.basename(run), os.listdir(run)) == (
        os.path.basename(run) + ".repaired-2" + SUFFIX)
    # Settled twice, nothing more happens.
    assert evidence_archives.settle_interrupted(run) == []


def test_an_earlier_process_with_this_ones_id_is_not_taken_for_this_one(
        tmp_path, monkeypatch):
    """Where a server always starts with the same process id, a marker its
    last run left would read as its own, and never be settled."""
    from steerlab_server.experiment import evidence_archives
    archive = str(tmp_path / ("a-run" + SUFFIX))
    with open(archive, "wb") as handle:
        handle.write(CUT_SHORT)
    _marked(archive, created=True, pid=os.getpid(), process="an-earlier-one")
    assert evidence_archives.settle_interrupted(str(tmp_path)) == ["a-run" + SUFFIX]
    assert sorted(name for name in os.listdir(tmp_path)
                  if not name.endswith(SCRATCH)) == ["a-run" + SUFFIX + GIVEN_UP]
    _set_aside_whole(tmp_path)


def test_the_packagers_own_first_write_is_not_the_runs_evidence_until_it_is_whole(
        tmp_path, monkeypatch):
    """A job packages its own run in place, under the run's name. While
    the archive is being written the run has no evidence yet; a reader
    used to be shown the name with whatever was under it."""
    root, _shards, run, _whole = repaired._merged_study(tmp_path, monkeypatch)
    add, seen = bundles._add_files, {}

    def watched(tar, files):
        entries = add(tar, files)
        names = os.listdir(run)
        seen["names"] = sorted(name for name in names if SUFFIX in name)
        seen["evidence"] = bundles.run_evidence_archive(names)
        [listed] = [one for one in catalog.list_runs(root)
                    if one.id == os.path.basename(run)]
        seen["listed"] = (listed.evidenceBundle,
                          [one for one in listed.files if SUFFIX in one])
        return entries
    monkeypatch.setattr(bundles, "_add_files", watched)
    evidence = bundles.package_evidence(run)
    name = os.path.basename(evidence["bundlePath"])
    # While it was written: the name was there, and was nobody's evidence.
    assert name in seen["names"]
    assert seen["evidence"] is None and seen["listed"] == (None, [])
    # Once whole: it is the run's evidence, and nothing marks it.
    assert bundles.run_evidence_archive(os.listdir(run)) == name
    assert _in_the_making(run) == []
    assert bundles.sha256_file(evidence["bundlePath"]) == evidence["bundleSha256"]


def test_a_part_written_archive_is_no_file_of_the_run(tmp_path, monkeypatch):
    """What a publication leaves beside a run while it works is not the
    run's: an archive made meanwhile carries neither the marker nor the
    part-written file."""
    root, run, first = _a_run_owed_a_second_archive(tmp_path, monkeypatch)
    second = os.path.join(run, os.path.basename(run) + ".repaired-1" + SUFFIX)
    with open(second, "wb") as handle:
        handle.write(b"twelve bytes")
    import time
    from steerlab_server.experiment import evidence_archives
    _marked(second, created=True, pid=os.getpid(), startedAt=time.time(),
            process=evidence_archives._PROCESS)
    made = bundles.package_evidence(
        run, output_path=str(tmp_path / "made-apart" / "candidate.tar.gz"))
    _meta, carried = bundles.read_evidence_archive(made["bundlePath"])
    assert not any(MARKER in name or SUFFIX in name for name in carried
                   if name.startswith("runs/"))


def test_a_marker_does_not_name_the_machine(tmp_path, monkeypatch):
    """A marker is a file in a run's directory: it tells a publisher on
    this machine from one elsewhere without carrying the machine's name."""
    import socket
    from steerlab_server.experiment import evidence_archives
    archive = str(tmp_path / ("a-run" + SUFFIX))
    token = evidence_archives.begin_publishing(archive)
    with open(archive + MARKER, encoding="utf-8") as handle:
        written = handle.read()
    assert socket.gethostname() not in written
    assert json.loads(written)["pid"] == os.getpid()
    evidence_archives.end_publishing(archive, token, whole=True)
    assert os.listdir(tmp_path) == []


def test_a_publisher_elsewhere_is_given_time_before_its_marker_is_settled(
        tmp_path, monkeypatch):
    """A publisher on another machine cannot be asked after. Its marker is
    left alone until it is older than any archive takes to write."""
    import time
    from steerlab_server.experiment import evidence_archives
    archive = str(tmp_path / ("a-run" + SUFFIX))
    with open(archive, "wb") as handle:
        handle.write(CUT_SHORT)
    _marked(archive, created=True, host="elsewhere", pid=1, startedAt=time.time())
    assert evidence_archives.settle_interrupted(str(tmp_path)) == []
    assert sorted(os.listdir(tmp_path)) == ["a-run" + SUFFIX, "a-run" + SUFFIX + MARKER]
    _marked(archive, created=True, host="elsewhere", pid=1,
            startedAt=time.time() - evidence_archives.PUBLICATION_STALE_SECONDS - 1)
    assert evidence_archives.settle_interrupted(str(tmp_path)) == ["a-run" + SUFFIX]
    assert [name for name in os.listdir(tmp_path)
            if not name.endswith(SCRATCH)] == ["a-run" + SUFFIX + GIVEN_UP]
    _set_aside_whole(tmp_path)


_PACKAGER_KILLED = textwrap.dedent("""
    import os, sys
    from steerlab_server.experiment import bundles
    add = bundles._add_files
    def killed(tar, files):
        add(tar, files[:1])
        tar.fileobj.flush()
        os._exit(9)
    bundles._add_files = killed
    bundles.package_evidence(sys.argv[1])
""")


def test_a_packager_killed_in_its_first_write_leaves_no_evidence_and_is_settled(
        tmp_path, monkeypatch):
    """A job is killed while it packages its own run in place. What it
    left under the run's name is nobody's evidence, and the next
    publication removes it and publishes a whole archive beside the name
    that was begun."""
    root, _shards, run, whole = repaired._merged_study(tmp_path, monkeypatch)
    engine = os.path.dirname(os.path.dirname(steerlab_server.__file__))
    ended = subprocess.run([sys.executable, "-c", _PACKAGER_KILLED, run],
                           cwd=engine, capture_output=True, text=True, timeout=120)
    assert ended.returncode == 9, ended.stderr
    begun = os.path.basename(run) + SUFFIX
    assert os.path.exists(os.path.join(run, begun))
    assert bundles.run_evidence_archive(os.listdir(run)) is None
    [listed] = [one for one in catalog.list_runs(root)
                if one.id == os.path.basename(run)]
    assert listed.evidenceBundle is None
    assert not any(SUFFIX in name for name in listed.files)
    assert housekeeping.scan_evidence_bundles(roots=offered._roots(root)) == []

    evidence, reused = evidence_publication.publish(run)
    assert reused is False and not os.path.exists(os.path.join(run, begun))
    assert os.path.basename(evidence["bundlePath"]) == (
        os.path.basename(run) + ".repaired-1" + SUFFIX)
    assert bundles.run_evidence_archive(os.listdir(run)) == os.path.basename(
        evidence["bundlePath"])
    assert archives._imported(tmp_path, evidence, os.path.basename(run)) == whole
    # The run itself is as it was: nothing of the publication is a file
    # of the run.
    assert {name: held for name, held in repaired._tree(run).items()
            if SUFFIX not in name} == whole
