"""An archive is its path and its digest.

An earlier release packaged on demand over the usual name: the path a
job's record names with a digest came back with other bytes. Nothing was
lost by that when the run had not changed (the same members, compressed
again under another timestamp), but the record still gave the first
digest. A request for the run's archive then compared paths alone, found
the record already "named" the archive, and left the record as it was: the
answer carried the digest on disk, the record kept the digest of bytes that
were no longer anywhere, and an import by the record's receipt failed its
hash check, after every later pass and restart (a fourth review of the
controller, 2026-12-19, D5).

A record names an archive by its path and its digest together. Where the
bytes at the path have another digest, they are read as what is there: when
they hold what was verified of the run, the record is brought to the digest
on disk, and the pair it used to give is kept as history under
``unavailableEvidenceBundles``, said to be unavailable, and never among the
superseded archives a person can still fetch.

Each case keeps a copy of the first compressed bytes apart, as a researcher
who downloaded them has, and imports that copy and the record's receipt
into workspaces of their own, by their digests.
"""
import gzip
import os
import struct

import pytest

from steerlab_server.experiment import bundles, evidence_readiness

import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_a_retry_is_held_to_what_was_verified_not_to_todays_directory as retried
import test_a_superseded_archive_is_offered_nowhere as offered
import test_one_publication_rule_for_a_runs_archive as rule
import test_sharding as fanout
from test_a_repaired_merge_holds_everything_a_merge_writes import _controller
from test_a_verified_archive_is_not_superseded_by_a_run_that_lost_files import _pair

RUNS = ["a run recorded before readiness was", "a run already corrected"]


def _a_recorded_run(tmp_path, monkeypatch, which):
    """A succeeded split run and the archive its record names: a record
    from before readiness was written (it names an archive and states
    nothing), or one a repair already corrected (it states ready)."""
    if which == RUNS[0]:
        root, _shards, parent_id, merged, whole, named = archives._succeeded(
            tmp_path, monkeypatch)
        jobs = _controller(tmp_path)
        assert "evidenceReadiness" not in jobs.get(parent_id).result
        earlier = []
    else:
        jobs, root, merged, whole, stale, named = offered._corrected(
            tmp_path, monkeypatch)
        [parent] = jobs.jobs_naming_run(merged)
        parent_id = parent.id
        assert parent.result["evidenceReadiness"]["state"] == "ready"
        earlier = [stale["bundlePath"]]
    assert _pair(jobs.get(parent_id).result["evidenceBundle"]) == _pair(named)
    return jobs, root, parent_id, merged, whole, dict(named), earlier


def _recompressed_in_place(tmp_path, path):
    """The same tar payload at the same path, under another gzip
    timestamp: what packaging over the usual name left when the run had
    not changed. Returns the digest the path has now."""
    compressed = fanout._read(path)
    payload = gzip.decompress(compressed)
    stamped = struct.unpack("<I", compressed[4:8])[0]
    again = str(tmp_path / "compressed-again.tar.gz")
    with open(again, "wb") as raw, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=stamped + 86400) as handle:
        handle.write(payload)
    assert gzip.decompress(fanout._read(again)) == payload
    os.replace(again, path)
    return bundles.sha256_file(path)


def _ask(monkeypatch, root, jobs, merged):
    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(merged)})
    assert answer.status_code == 200, answer.json()
    return answer.json()


@pytest.mark.parametrize("which", RUNS)
def test_a_record_follows_the_digest_of_the_bytes_at_the_path_it_names(
        tmp_path, monkeypatch, which):
    """The reviewed case. The members are the same, file by file; only the
    compressed bytes differ. The request was answered with the digest on
    disk, and the record kept the first digest for good: an import by the
    record's receipt failed its hash check."""
    jobs, root, parent_id, merged, whole, named, earlier = _a_recorded_run(
        tmp_path, monkeypatch, which)
    run = os.path.basename(merged)
    downloaded = retried._kept_apart(tmp_path, named)
    members = bundles.read_evidence_archive(named["bundlePath"])
    on_disk = _recompressed_in_place(tmp_path, named["bundlePath"])
    assert on_disk != named["bundleSha256"]
    assert bundles.read_evidence_archive(named["bundlePath"]) == members
    there = archives._archives(merged)
    now = (named["bundlePath"], on_disk)

    answered = _ask(monkeypatch, root, jobs, merged)
    assert _pair(answered) == now and answered["reused"] is True

    original = archives._imported(tmp_path, downloaded, run, into="the-original")
    assert original == whole
    # After a pass, and after a restart with a pass of its own.
    jobs._reconcile_shard_parents()
    for controller, into in ((jobs, "after-a-pass"),
                             (retried._restarted(tmp_path), "after-a-restart")):
        record = controller.get(parent_id).result
        offer = record["evidenceBundle"]
        assert _pair(offer) == now, (
            "the record gives a digest for this path that the bytes at the "
            "path do not have")
        # The record's own receipt imports, and lands what the first bytes did.
        assert archives._imported(tmp_path, offer, run, into=into) == original
        said = evidence_readiness.of(record)
        assert said["state"] == "ready" and _pair(said) == now
        # The pair the record used to give is history, said to be
        # unavailable: not superseded, which a person can still fetch.
        [gone] = record["unavailableEvidenceBundles"]
        assert _pair(gone) == _pair(named)
        assert gone["why"] and gone["since"]
        assert [one["bundlePath"] for one in
                record.get("supersededEvidenceBundles") or []] == earlier
        # Nothing was made: the archive that is there holds the run.
        assert archives._archives(merged) == there
        assert bundles.sha256_file(named["bundlePath"]) == on_disk
        assert _pair(_ask(monkeypatch, root, controller, merged)) == now


@pytest.mark.parametrize("which", RUNS)
def test_a_record_whose_archive_is_as_it_was_recorded_keeps_its_receipt(
        tmp_path, monkeypatch, which):
    """The control, which already held: the path has the digest the record
    gives."""
    jobs, root, parent_id, merged, whole, named, earlier = _a_recorded_run(
        tmp_path, monkeypatch, which)
    run = os.path.basename(merged)
    downloaded = retried._kept_apart(tmp_path, named)
    kept = archives._kept(named["bundlePath"])
    there = archives._archives(merged)

    answered = _ask(monkeypatch, root, jobs, merged)
    assert _pair(answered) == _pair(named) and answered["reused"] is True

    original = archives._imported(tmp_path, downloaded, run, into="the-original")
    jobs._reconcile_shard_parents()
    for controller, into in ((jobs, "after-a-pass"),
                             (retried._restarted(tmp_path), "after-a-restart")):
        record = controller.get(parent_id).result
        assert _pair(record["evidenceBundle"]) == _pair(named)
        assert archives._imported(tmp_path, record["evidenceBundle"], run,
                                  into=into) == original == whole
        assert evidence_readiness.not_ready(record) is None
        assert not record.get("unavailableEvidenceBundles")
        assert [one["bundlePath"] for one in
                record.get("supersededEvidenceBundles") or []] == earlier
        assert archives._archives(merged) == there
        assert archives._kept(named["bundlePath"]) == kept
