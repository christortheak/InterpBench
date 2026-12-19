"""A retry is held to what was verified, not to today's directory.

A repair put a merged run's weights back from its retained shards, and the
corrected archive could not be written (no room). The record said
``retrying`` and withheld the earlier archive, which was made without the
weights. The retry then skipped the shards and compared the withheld
archive with the directory as it was at that moment. If the weights had
been lost again in between, the two agreed, and exactly the withheld
archive came back as the run's evidence, marked ready: a successful repair
undone by a retry. If the weights had been replaced, a new archive of the
replaced bytes was marked ready. A packaging request over HTTP did the same
without waiting for the retry. And a run whose archive on record was torn
gave no comparison at all, so merged weights changed beside a torn archive
went into a ready replacement (a fourth review of the controller,
2026-12-19, D2).

What a repair verified against the parts is now kept outside the run, and
a retry is held to it: after a restart, on demand, and on every later
start. A file that is missing again is put back from the parts when they
are there; a file with other bytes is left as it is and the record says
``unconfirmed``; and when neither the file nor the parts are there the
record says ``incomplete`` and names the file. The withheld archive is
never the answer.

Each case imports the withheld receipt and the receipt offered afterwards
into workspaces of their own, by their recorded digests, and compares the
weights that landed with the bytes the shards make.
"""
import os
import shutil

from steerlab_server.api import housekeeping
from steerlab_server.experiment import bundles

import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_a_superseded_archive_is_offered_nowhere as offered
import test_a_verified_archive_is_not_superseded_by_a_run_that_lost_files as verified
import test_evidence_readiness_is_on_the_record as readiness
import test_one_publication_rule_for_a_runs_archive as rule
import test_sharding as fanout
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    WEIGHTS, _controller, _tree, _without_archives)
from test_a_verified_archive_is_not_superseded_by_a_run_that_lost_files import (
    _offer, _pair)


def _a_repair_whose_archive_could_not_be_written(tmp_path, monkeypatch):
    """The reviewed start: the earlier archive lacks the weights, the
    retained shards restore the merged files, and the corrected archive
    cannot be written on that pass. The record says ``retrying``."""
    root, parent_id, merged, whole, stale, before = (
        readiness._stale_run_that_lost_its_report(tmp_path, monkeypatch))
    jobs = _controller(tmp_path)
    with monkeypatch.context() as patched:
        patched.setattr(bundles, "package_evidence", readiness._no_room)
        jobs._reconcile_shard_parents()
    said = jobs.get(parent_id).result["evidenceReadiness"]
    assert said["state"] == "retrying"
    assert [_pair(one) for one in said["withheld"]] == [_pair(stale)]
    assert _without_archives(_tree(merged)) == whole
    assert archives._archives(merged) == [os.path.basename(stale["bundlePath"])]
    return jobs, root, parent_id, merged, whole, stale, before


def _restarted(tmp_path):
    """A new controller over the same store, after one pass of its own."""
    jobs = _controller(tmp_path)
    jobs._reconcile_shard_parents()
    return jobs


def _shards(jobs, parent_id):
    return [jobs.get(child).result["runDirectory"]
            for child in jobs.get(parent_id).requested_resources["shardChildren"]]


def _as_offered(tmp_path, job, run, into="what-the-job-offers"):
    """The run as a clean workspace gets it from the archive the record
    offers, by the record's own path and digest; None where the record
    offers none."""
    offer = _offer(job)
    return None if offer is None else archives._imported(
        tmp_path, offer, run, into=into)


NOTHING = "nothing is offered"
WITHOUT = "an archive without the weights"


def _weights(taken):
    """The weights in what the record offers (``_as_offered``), or which
    way it has none: in words, for an assertion to show."""
    return NOTHING if taken is None else taken.get(WEIGHTS, WITHOUT)


def _archives_holding(directory, relative, payload):
    """The archives in a run directory that carry ``relative`` with
    exactly ``payload``, by name. One that cannot be read carries nothing."""
    import hashlib
    member = f"runs/{os.path.basename(directory)}/{relative}"
    digest = hashlib.sha256(payload).hexdigest()
    holding = []
    for name in archives._archives(directory):
        try:
            _meta, carried = bundles.read_evidence_archive(
                os.path.join(directory, name))
        except Exception:  # noqa: BLE001 - a torn archive holds nothing
            continue
        if carried.get(member) == digest:
            holding.append(name)
    return holding


def _the_withheld_archive_is_nobodys_answer(monkeypatch, jobs, root, parent_id,
                                            merged, stale):
    """Not the record's reference, not what a request is answered with,
    not the run listing's evidence, and not among what housekeeping
    offers."""
    name = os.path.basename(stale["bundlePath"])
    offer = _offer(jobs.get(parent_id)) or {}
    assert offer.get("bundleSha256") != stale["bundleSha256"]
    assert offer.get("bundlePath") != stale["bundlePath"]
    client = rule._client(monkeypatch, root, jobs)
    answer = client.post("/api/bundles/evidence", json={
        "runDirectory": os.path.basename(merged)})
    assert answer.json().get("bundleSha256") != stale["bundleSha256"], answer.json()
    assert answer.json().get("bundlePath") != stale["bundlePath"]
    assert rule._listed(client, os.path.basename(merged))["evidenceBundle"] != name
    assert os.path.realpath(stale["bundlePath"]) not in [
        one["path"] for one in housekeeping.scan_evidence_bundles(
            jobs=jobs, roots=offered._roots(root))]
    # It is still on disk as it was, for whoever wants to look at it.
    assert bundles.sha256_file(stale["bundlePath"]) == stale["bundleSha256"]


# --- the four rows -------------------------------------------------------------------------

def test_a_retry_over_the_restored_run_makes_the_archive_of_what_the_shards_made(
        tmp_path, monkeypatch):
    """The control: nothing happens between the failed write and the
    retry."""
    jobs, root, parent_id, merged, whole, stale, before = (
        _a_repair_whose_archive_could_not_be_written(tmp_path, monkeypatch))
    run = os.path.basename(merged)

    again = _restarted(tmp_path)
    parent = again.get(parent_id)

    named = parent.result["evidenceBundle"]
    withheld = archives._imported(tmp_path, stale, run, into="the-withheld-one")
    taken = _as_offered(tmp_path, parent, run)
    assert WEIGHTS not in withheld
    assert taken[WEIGHTS] == whole[WEIGHTS] and taken == whole
    assert named["bundlePath"] != stale["bundlePath"]
    assert named["bundleSha256"] != stale["bundleSha256"]
    assert parent.result["evidenceReadiness"]["state"] == "ready"
    assert archives._kept(stale["bundlePath"]) == before
    _the_withheld_archive_is_nobodys_answer(
        monkeypatch, again, root, parent_id, merged, stale)

    # A second restart: the same receipt, and nothing made again.
    second = _restarted(tmp_path)
    assert _pair(second.get(parent_id).result["evidenceBundle"]) == _pair(named)
    assert archives._archives(merged) == sorted(
        os.path.basename(one["bundlePath"]) for one in (stale, named))


def test_weights_replaced_before_the_retry_are_not_packaged_as_the_runs(
        tmp_path, monkeypatch):
    """The restored weights are replaced before the retry. A new receipt
    used to be marked ready, and its import held bytes the shards do not
    make. The retained parts were there the whole time."""
    jobs, root, parent_id, merged, whole, stale, before = (
        _a_repair_whose_archive_could_not_be_written(tmp_path, monkeypatch))
    replaced = repaired._alter(merged, WEIGHTS)
    left = repaired._touched(merged)

    again = _restarted(tmp_path)
    parent = again.get(parent_id)

    taken = _as_offered(tmp_path, parent, os.path.basename(merged))
    # Whatever the record offers holds the weights the shards make.
    assert _weights(taken) in (NOTHING, whole[WEIGHTS])
    # Nothing is offered, nothing was published, and the file is as it was left.
    assert "evidenceBundle" not in parent.result
    said = parent.result["evidenceReadiness"]
    assert said["state"] == "unconfirmed"
    assert WEIGHTS in said["affectedFiles"]
    assert [_pair(one) for one in said["withheld"]] == [_pair(stale)]
    assert repaired._touched(merged) == left
    assert fanout._read(os.path.join(merged, WEIGHTS)) == replaced
    assert _archives_holding(merged, WEIGHTS, replaced) == []
    assert archives._archives(merged) == [os.path.basename(stale["bundlePath"])]
    assert archives._kept(stale["bundlePath"]) == before
    _the_withheld_archive_is_nobodys_answer(
        monkeypatch, again, root, parent_id, merged, stale)

    # A second restart decides the same, and still writes nothing.
    second = _restarted(tmp_path)
    record = second.get(parent_id).result
    assert "evidenceBundle" not in record
    assert record["evidenceReadiness"]["state"] == "unconfirmed"
    assert repaired._touched(merged) == left
    assert archives._archives(merged) == [os.path.basename(stale["bundlePath"])]


def test_weights_lost_again_before_the_retry_do_not_bring_the_withheld_archive_back(
        tmp_path, monkeypatch):
    """The reviewed case. The restored weights are lost again before the
    retry. The withheld archive then agreed with the directory, and exactly
    its digest came back marked ready: the import had no weights. The
    parts are still there, so the file is put back and the archive made."""
    jobs, root, parent_id, merged, whole, stale, before = (
        _a_repair_whose_archive_could_not_be_written(tmp_path, monkeypatch))
    run = os.path.basename(merged)
    os.unlink(os.path.join(merged, WEIGHTS))

    again = _restarted(tmp_path)
    parent = again.get(parent_id)

    named = _offer(parent)
    assert named is not None, parent.result.get("evidenceReadiness")
    withheld = archives._imported(tmp_path, stale, run, into="the-withheld-one")
    taken = _as_offered(tmp_path, parent, run)
    assert WEIGHTS not in withheld
    assert _weights(taken) == whole[WEIGHTS]
    assert taken == whole
    assert named["bundleSha256"] != stale["bundleSha256"]
    assert named["bundlePath"] != stale["bundlePath"]
    # Repaired again from the parts, by the repair that only adds files.
    assert _without_archives(_tree(merged)) == whole
    assert parent.result["evidenceReadiness"]["state"] == "ready"
    assert archives._kept(stale["bundlePath"]) == before
    _the_withheld_archive_is_nobodys_answer(
        monkeypatch, again, root, parent_id, merged, stale)

    second = _restarted(tmp_path)
    assert _pair(second.get(parent_id).result["evidenceBundle"]) == _pair(named)
    assert archives._archives(merged) == sorted(
        os.path.basename(one["bundlePath"]) for one in (stale, named))
    _the_withheld_archive_is_nobodys_answer(
        monkeypatch, second, root, parent_id, merged, stale)


def test_weights_lost_again_with_the_parts_gone_too_leave_the_evidence_incomplete(
        tmp_path, monkeypatch):
    """The same, and the retained shard partials are gone as well (a
    scratch purge). Nothing can put the weights back, and the archive made
    without them is still not the run's evidence: the record says
    incomplete and names the file."""
    jobs, root, parent_id, merged, whole, stale, before = (
        _a_repair_whose_archive_could_not_be_written(tmp_path, monkeypatch))
    os.unlink(os.path.join(merged, WEIGHTS))
    for shard in _shards(jobs, parent_id):
        shutil.rmtree(shard)
    left = repaired._touched(merged)

    again = _restarted(tmp_path)
    parent = again.get(parent_id)

    taken = _as_offered(tmp_path, parent, os.path.basename(merged))
    # Whatever the record offers holds the weights the shards make.
    assert _weights(taken) in (NOTHING, whole[WEIGHTS])
    assert "evidenceBundle" not in parent.result
    said = parent.result["evidenceReadiness"]
    assert said["state"] == "incomplete"
    assert WEIGHTS in said["affectedFiles"]
    assert [_pair(one) for one in said["withheld"]] == [_pair(stale)]
    assert repaired._touched(merged) == left
    assert archives._archives(merged) == [os.path.basename(stale["bundlePath"])]
    _the_withheld_archive_is_nobodys_answer(
        monkeypatch, again, root, parent_id, merged, stale)

    second = _restarted(tmp_path)
    record = second.get(parent_id).result
    assert "evidenceBundle" not in record
    assert record["evidenceReadiness"]["state"] == "incomplete"
    assert archives._archives(merged) == [os.path.basename(stale["bundlePath"])]
    _the_withheld_archive_is_nobodys_answer(
        monkeypatch, second, root, parent_id, merged, stale)


def test_a_request_while_the_weights_are_lost_again_is_not_answered_the_withheld_archive(
        tmp_path, monkeypatch):
    """The weights are lost again and, before any restart, the app asks
    for the run's archive. It was answered 200 with the withheld archive,
    and the record went ready by it."""
    jobs, root, parent_id, merged, whole, stale, before = (
        _a_repair_whose_archive_could_not_be_written(tmp_path, monkeypatch))
    run = os.path.basename(merged)
    os.unlink(os.path.join(merged, WEIGHTS))
    client = rule._client(monkeypatch, root, jobs)

    answer = client.post("/api/bundles/evidence", json={"runDirectory": run})

    body = answer.json()
    assert body.get("bundleSha256") != stale["bundleSha256"], (
        "the request was answered the archive the record withholds")
    assert answer.status_code == 409, body
    assert body["evidenceReadiness"]["state"] != "ready"
    assert WEIGHTS in body["evidenceReadiness"]["affectedFiles"]
    # The record is not ready by it either, and no listing offers it.
    offer = _offer(jobs.get(parent_id)) or {}
    assert offer.get("bundleSha256") != stale["bundleSha256"]
    assert rule._listed(client, run)["evidenceBundle"] != os.path.basename(
        stale["bundlePath"])
    assert os.path.realpath(stale["bundlePath"]) not in [
        one["path"] for one in housekeeping.scan_evidence_bundles(
            jobs=jobs, roots=offered._roots(root))]
    assert archives._kept(stale["bundlePath"]) == before

    # The restart then does what it does without the request: the parts put
    # the weights back, and the archive is made of that.
    again = _restarted(tmp_path)
    parent = again.get(parent_id)
    named = _offer(parent)
    assert named is not None, parent.result.get("evidenceReadiness")
    taken = _as_offered(tmp_path, parent, run)
    assert _weights(taken) == whole[WEIGHTS] and taken == whole
    assert named["bundleSha256"] != stale["bundleSha256"]
    second = _restarted(tmp_path)
    assert _pair(second.get(parent_id).result["evidenceBundle"]) == _pair(named)
    _the_withheld_archive_is_nobodys_answer(
        monkeypatch, second, root, parent_id, merged, stale)


# --- a torn archive on the record ---------------------------------------------------------

def _kept_apart(tmp_path, reference):
    """A copy of an archive outside the runs, under the digest it was
    recorded with: what a researcher who downloaded it has."""
    apart = tmp_path / "downloaded-earlier"
    apart.mkdir()
    copy = str(apart / os.path.basename(reference["bundlePath"]))
    shutil.copyfile(reference["bundlePath"], copy)
    return {**reference, "bundlePath": copy}


def _torn(path):
    payload = fanout._read(path)
    with open(path, "wb") as handle:
        handle.write(payload[:len(payload) // 2])
    return bundles.sha256_file(path)


def test_a_torn_archive_of_an_unchanged_run_is_made_again(tmp_path, monkeypatch):
    """The control, which already held: only the archive is torn. The run
    is what its parts made, so its archive is simply made again."""
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    [parent] = jobs.jobs_naming_run(merged)
    run = os.path.basename(merged)
    downloaded = _kept_apart(tmp_path, corrected)
    _torn(corrected["bundlePath"])

    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": run})

    assert answer.status_code == 200, answer.json()
    made = answer.json()
    original = archives._imported(tmp_path, downloaded, run, into="the-original")
    rebuilt = archives._imported(tmp_path, made, run, into="what-was-answered")
    assert rebuilt == original == whole
    assert made["bundlePath"] not in (corrected["bundlePath"], stale["bundlePath"])
    jobs._reconcile_shard_parents()
    again = _restarted(tmp_path)
    record = again.get(parent.id).result
    assert _pair(record["evidenceBundle"]) == _pair(made)
    said = record["evidenceReadiness"]
    assert said["state"] == "ready" and "acceptedAsItStands" not in said
    assert archives._imported(tmp_path, record["evidenceBundle"], run,
                              into="by-the-record") == whole


def test_a_torn_archive_does_not_let_changed_weights_into_a_new_one(
        tmp_path, monkeypatch):
    """The archive on the record is torn AND the merged weights are
    changed. A torn archive says nothing about the run, and that was read
    as "the run is unchanged": a replacement holding the changed bytes was
    answered and marked ready, with the parts that contradict it still
    there."""
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    [parent] = jobs.jobs_naming_run(merged)
    run = os.path.basename(merged)
    downloaded = _kept_apart(tmp_path, corrected)
    _torn(corrected["bundlePath"])
    changed = repaired._alter(merged, WEIGHTS)
    left = repaired._touched(merged)
    there = archives._archives(merged)

    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": run})

    body = answer.json()
    original = archives._imported(tmp_path, downloaded, run, into="the-original")
    answered = None if answer.status_code != 200 else archives._imported(
        tmp_path, body, run, into="what-was-answered")
    assert original[WEIGHTS] == whole[WEIGHTS]
    # Whatever is answered holds the weights the shards make.
    assert _weights(answered) in (NOTHING, whole[WEIGHTS])
    assert answer.status_code == 409, body
    assert body["evidenceReadiness"]["state"] == "unconfirmed"
    assert WEIGHTS in body["evidenceReadiness"]["affectedFiles"]
    assert archives._archives(merged) == there

    # After a pass, and after a restart: not ready, the weights as they
    # were left, and no archive anywhere in the run holds them.
    jobs._reconcile_shard_parents()
    for controller in (jobs, _restarted(tmp_path)):
        record = controller.get(parent.id).result
        assert "evidenceBundle" not in record
        assert record["evidenceReadiness"]["state"] != "ready"
        assert repaired._touched(merged) == left
        assert fanout._read(os.path.join(merged, WEIGHTS)) == changed
        assert _archives_holding(merged, WEIGHTS, changed) == []
        assert archives._archives(merged) == there
        assert verified._offered_from(controller, root, merged) == []
