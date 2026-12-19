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

A publication that cannot link now says so before the name exists: a
marker, ``<archive>.publishing``, is created first and removed after the
copy is complete and synced. An archive with its marker beside it is
nobody's evidence, by the one name rule, so the earlier verified archive
stays the choice throughout; its name is still taken, so no other
publisher uses it; and the next publication in that run settles what an
interrupted one left. The packager's own first write into a run, which is
written in place on every filesystem, says so the same way.

Nothing is replaced, by either path, whenever a file appears.
"""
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
    # written file goes, and a whole archive is published.
    evidence, reused = evidence_publication.publish(run)
    assert reused is False
    assert bundles.sha256_file(evidence["bundlePath"]) == evidence["bundleSha256"]
    assert _in_the_making(run) == []
    assert all(os.path.getsize(os.path.join(run, name)) > 12
               for name in os.listdir(run) if name.endswith(SUFFIX))
    assert bundles.run_evidence_archive(os.listdir(run)) == os.path.basename(
        evidence["bundlePath"])
    assert "late.txt" in archives._imported(tmp_path, evidence, os.path.basename(run))
    assert bundles.sha256_file(first["bundlePath"]) == first["bundleSha256"]


def _a_process_that_has_ended():
    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait(60)
    return ended.pid


def _marked(path, **said):
    """A marker as a publisher on this machine writes it."""
    from steerlab_server.experiment import evidence_archives
    with open(path + MARKER, "w", encoding="utf-8") as handle:
        json.dump({"archive": os.path.basename(path),
                   "host": evidence_archives._this_host(),
                   "startedAt": 0.0, **said}, handle)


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
    second = os.path.join(run, os.path.basename(run) + ".repaired-1" + SUFFIX)
    with open(second, "wb") as handle:
        handle.write(b"twelve bytes")
    import time
    _marked(second, pid=os.getpid(), startedAt=time.time(), sha256="0" * 64)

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


def test_where_hard_links_work_no_marker_is_ever_needed(tmp_path, monkeypatch):
    root, run, first = _a_run_owed_a_second_archive(tmp_path, monkeypatch)
    seen = []
    link = os.link

    def watched(source, target, *args, **kwargs):
        seen.append(sorted(os.listdir(run)))
        return link(source, target, *args, **kwargs)
    monkeypatch.setattr(os, "link", watched)
    evidence, reused = evidence_publication.publish(run)
    assert reused is False and seen
    assert not any(name.endswith(MARKER) for names in seen for name in names)
    assert _in_the_making(run) == []
    assert bundles.run_evidence_archive(os.listdir(run)) == os.path.basename(
        evidence["bundlePath"])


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
    _marked(second, pid=os.getpid(), startedAt=time.time())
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
        handle.write(b"twelve bytes")
    with open(archive + MARKER, "w", encoding="utf-8") as handle:
        json.dump({"archive": "a-run" + SUFFIX, "host": "elsewhere", "pid": 1,
                   "startedAt": time.time()}, handle)
    assert evidence_archives.settle_interrupted(str(tmp_path)) == []
    assert sorted(os.listdir(tmp_path)) == ["a-run" + SUFFIX, "a-run" + SUFFIX + MARKER]
    with open(archive + MARKER, "w", encoding="utf-8") as handle:
        json.dump({"archive": "a-run" + SUFFIX, "host": "elsewhere", "pid": 1,
                   "startedAt": time.time()
                   - evidence_archives.PUBLICATION_STALE_SECONDS - 1}, handle)
    assert evidence_archives.settle_interrupted(str(tmp_path)) == ["a-run" + SUFFIX]
    assert os.listdir(tmp_path) == []
