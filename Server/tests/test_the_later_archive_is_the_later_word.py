"""The later archive is the later word, and a wait is not longer than it can be right.

An independent review (2026-12-19) of the repair that keeps a stored
account from outranking the archive a record names found six things by
running:

* An account that was behind the record was still the last word where the
  record's later archive holds FEWER files than the account: a person's
  accepted archive of a run that lost a file was given up for the earlier
  one, and so was the later archive of a job that ran on and removed a
  file.
* A file a person accepted as absent was put back from a split run's
  parts when another file was lost, and a new archive superseded the
  accepted one.
* A publisher waited two minutes, inside the controller's pass, for a
  marker on a lower name whose publisher nothing could show to be alive.
* Where the archive a record names is not on disk, a failure's partial
  archive was offered for the run, and the archives set apart were said
  to be superseded by a file that is not there.
* A pair the record named under another digest one level down was listed
  as no longer to be had only where the decision was ready.
* An archive the record names stayed on its superseded list under
  another digest.
"""
import json
import os
import sqlite3
import threading
import time

import pytest

from steerlab_server.api import housekeeping
from steerlab_server.api.jobs import DurableJobStore
from steerlab_server.experiment import (bundles, evidence_archives,
                                        evidence_decision, evidence_publication)

import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_a_superseded_archive_is_offered_nowhere as offered
import test_evidence_readiness_is_on_the_record as ready
import test_one_publication_rule_for_a_runs_archive as rule
import test_the_listings_offer_the_archive_the_record_names as listings
import test_what_was_verified_is_kept_outside_the_run as kept
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    WEIGHTS, _controller, _tree)

SUFFIX = ".evidence-bundle.tar.gz"


def _pair(reference):
    return (os.path.realpath(reference["bundlePath"]), reference["bundleSha256"])


def _account(tmp_path, directory):
    return DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(directory)


def _superseded(record):
    return [_pair(one) for one in record.get("supersededEvidenceBundles", [])]


# --- a later archive that holds less ---------------------------------------------------

def test_an_archive_a_person_accepted_is_not_given_up_for_the_one_before_it(
        tmp_path, monkeypatch, capsys):
    """The run lost its weights and a person took it as it stands. The
    store could not take the account when the controller adopted that, so
    the account is still the first archive's, which holds the weights."""
    root, job_id, run, _whole, first = kept._a_run_one_record_names(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    assert _account(tmp_path, run).bundle_sha256 == first["bundleSha256"]
    os.unlink(os.path.join(run, WEIGHTS))
    code, out = rule._command(tmp_path, monkeypatch, capsys, run, "--as-it-stands")
    assert code == 0
    word = json.loads(out)

    def locked(self, *args, **kwargs):
        raise sqlite3.OperationalError("database is locked")
    adopting = _controller(tmp_path)
    with monkeypatch.context() as patched:
        patched.setattr(DurableJobStore, "set_evidence_baseline", locked)
        adopting.run_merge_pass()
    record = adopting.get(job_id).result
    assert _pair(record["evidenceBundle"]) == _pair(word)
    assert _account(tmp_path, run).bundle_sha256 == first["bundleSha256"]

    left, before = _tree(run), archives._archives(run)
    again = _controller(tmp_path)
    answer = rule._client(monkeypatch, root, again).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(run)})
    assert answer.status_code == 200, answer.text
    assert _pair(answer.json()) == _pair(word)
    assert "discrepancy" not in answer.json()
    again.run_merge_pass()
    record = _controller(tmp_path).get(job_id).result
    assert _pair(record["evidenceBundle"]) == _pair(word)
    assert record["evidenceReadiness"]["acceptedAsItStands"][
        "bundleSha256"] == word["bundleSha256"]
    assert _pair(word) not in _superseded(record)
    assert (_tree(run), archives._archives(run)) == (left, before)
    stored = _account(tmp_path, run)
    assert stored.bundle_sha256 == word["bundleSha256"]
    assert stored.basis == evidence_decision.ACCEPTED
    assert f"runs/{os.path.basename(run)}/{WEIGHTS}" not in stored.members


def test_the_archive_of_a_job_that_ran_on_and_removed_a_file_stays_its_evidence(
        tmp_path, monkeypatch):
    """The job removed a file its earlier archive holds and packaged
    itself again. The run is what the job's own later archive says."""
    root, records, path, job_id, run, _first = ready._a_job_with_a_record_file(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    jobs.store.request_evidence_check(run)
    jobs._reconcile_shard_parents()
    decided = dict(jobs.get(job_id).result["evidenceBundle"])
    assert _account(tmp_path, run).bundle_sha256 == decided["bundleSha256"]
    os.unlink(os.path.join(run, "added-later.json"))
    newest = bundles.package_evidence(run)
    with open(path) as handle:
        written = json.load(handle)
    written["result"]["evidenceBundle"] = newest
    with open(path, "w") as handle:
        json.dump(written, handle)
    jobs.reconcile(records)
    assert _pair(jobs.get(job_id).result["evidenceBundle"]) == _pair(newest)
    before = sorted(archives._archives(run))

    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(run)})
    assert answer.status_code == 200, answer.text
    assert _pair(answer.json()) == _pair(newest)
    assert "discrepancy" not in answer.json()
    jobs.run_merge_pass()
    record = _controller(tmp_path).get(job_id).result
    assert _pair(record["evidenceBundle"]) == _pair(newest)
    assert _pair(newest) not in _superseded(record)
    assert not os.path.exists(os.path.join(run, "added-later.json"))
    assert sorted(archives._archives(run)) == before
    assert _account(tmp_path, run).bundle_sha256 == newest["bundleSha256"]


# --- what a person accepted as absent --------------------------------------------------

def _a_split_run_taken_without_its_weights(tmp_path, monkeypatch, capsys):
    root, _shards, pid, merged, _whole, _evidence = archives._succeeded(
        tmp_path, monkeypatch,
        repair_on_record={"added": ["report.json"], "repairedAt": 5.0})
    _controller(tmp_path)._reconcile_shard_parents()
    os.unlink(os.path.join(merged, WEIGHTS))
    code, out = rule._command(tmp_path, monkeypatch, capsys, merged, "--as-it-stands")
    assert code == 0, out
    approved = json.loads(out)
    controller = _controller(tmp_path)
    controller.run_merge_pass()
    record = controller.get(pid).result
    assert _pair(record["evidenceBundle"]) == _pair(approved)
    stored = _account(tmp_path, merged)
    assert stored.basis == evidence_decision.ACCEPTED
    assert f"runs/{os.path.basename(merged)}/{WEIGHTS}" not in stored.members
    return root, pid, merged, approved


@pytest.mark.parametrize("lost", ["fear.json", "report.json"])
def test_a_file_a_person_accepted_as_absent_is_not_put_back_from_the_parts(
        tmp_path, monkeypatch, capsys, lost):
    """A person took the run without its weights. Another file, which the
    parts rebuild as it was verified, is lost later: that one is put
    back, and the weights the person accepted as absent are not."""
    root, pid, merged, approved = _a_split_run_taken_without_its_weights(
        tmp_path, monkeypatch, capsys)
    whole, before = _tree(merged), archives._archives(merged)
    os.unlink(os.path.join(merged, lost))

    for _ in range(2):
        controller = _controller(tmp_path)
        controller.store.request_evidence_check(merged)
        controller._reconcile_shard_parents()
        controller.run_merge_pass()
        assert controller.get(pid).status == "succeeded"
        record = controller.get(pid).result
        assert not os.path.exists(os.path.join(merged, WEIGHTS))
        assert _pair(record["evidenceBundle"]) == _pair(approved)
        assert record["evidenceReadiness"]["acceptedAsItStands"][
            "bundleSha256"] == approved["bundleSha256"]
        assert archives._archives(merged) == before
        assert _pair(approved) not in _superseded(record)
    # What the parts rebuild exactly as it was verified is back.
    assert _tree(merged) == whole
    assert "discrepancy" not in record["evidenceReadiness"]


def test_a_report_an_unfinished_repair_left_is_still_held_to_the_parts(
        tmp_path, monkeypatch):
    """The run's evidence was decided, and a repair that never finished
    left a report over records the parts contradict. That report
    certifies nothing: the parent fails, as it did before a decided run
    that merely lost its report was told apart from a half-written one."""
    root, _shards, pid, merged, _whole, _evidence = archives._succeeded(
        tmp_path, monkeypatch)
    controller = _controller(tmp_path)
    controller.store.request_evidence_check(merged)
    controller.run_merge_pass()
    assert _account(tmp_path, merged).bundle_path
    job = controller.get(pid)
    job.result = {**job.result, "mergeRepaired": {
        "runDirectory": merged, "startedAt": 5.0}}
    controller.store.update(job)
    with open(os.path.join(merged, "generations.jsonl"), "ab") as handle:
        handle.write(b'{"edited": true}\n')
    again = _controller(tmp_path)
    again._reconcile_shard_parents()
    again.run_merge_pass()
    assert again.get(pid).status == "failed", again.get(pid).result.get(
        "evidenceReadiness")


# --- a wait that is not longer than it can be right ------------------------------------

def _a_marker(path, **said):
    with open(path + ".publishing", "w", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "archive": os.path.basename(path), "token": "another publisher's",
            "startedAt": time.time(), "sha256": "0" * 64, **said}) + "\n")


@pytest.mark.parametrize("publisher", ["on another machine", "on this machine"])
def test_the_controllers_pass_does_not_wait_minutes_for_another_publisher(
        tmp_path, monkeypatch, publisher):
    """A marker is on the next name of a run that gained a file. Nothing
    can show a publisher on another machine to be alive, and one that is
    alive here may be an hour into a copy: the pass, which holds the
    controller's lock, waited the whole two minutes for either."""
    root, job_id, run, _whole, _first = kept._a_run_one_record_names(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    with open(os.path.join(run, "late.txt"), "w") as handle:
        handle.write("late")
    theirs = os.path.join(run, os.path.basename(run) + ".repaired-1" + SUFFIX)
    if publisher == "on another machine":
        _a_marker(theirs, host="elsewhere", pid=4242, process="theirs")
    else:
        _a_marker(theirs, host=evidence_archives._this_host(), pid=os.getpid(),
                  process=evidence_archives._PROCESS)
        # A publication this process has begun and not ended (one it has
        # ended, or never began, is settled like any that was stopped).
        monkeypatch.setattr(evidence_archives, "_PUBLISHING_HERE",
                            {"another publisher's"}, raising=False)
    monkeypatch.setattr(evidence_publication, "PUBLICATION_WAIT_SECONDS", 12.0)
    monkeypatch.setattr(evidence_publication, "PUBLICATION_WAIT_ELSEWHERE_SECONDS",
                        0.3, raising=False)
    monkeypatch.setattr(type(jobs), "PUBLICATION_PATIENCE_IN_A_PASS", 0.3,
                        raising=False)
    jobs.store.request_evidence_check(run)
    began = time.monotonic()
    jobs.run_merge_pass()
    took = time.monotonic() - began
    assert took < 8.0, f"the pass took {took:.1f} s"
    record = jobs.get(job_id).result
    # Its own archive, under its own name: never a replacement.
    assert os.path.basename(record["evidenceBundle"]["bundlePath"]) == (
        os.path.basename(run) + ".repaired-2" + SUFFIX)
    assert os.path.exists(theirs + ".publishing") and not os.path.exists(theirs)


def test_a_request_still_waits_for_a_publisher_that_is_alive_here(
        tmp_path, monkeypatch):
    """Outside the pass nothing is held while waiting, and a publisher
    that is alive on this machine is about to finish the same archive:
    the request waits for it and answers that one."""
    root, job_id, run, _whole, _first = kept._a_run_one_record_names(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    with open(os.path.join(run, "late.txt"), "w") as handle:
        handle.write("late")
    made = bundles.package_evidence(
        run, output_path=str(tmp_path / "apart" / "candidate.tar.gz"))
    theirs = os.path.join(run, os.path.basename(run) + ".repaired-1" + SUFFIX)
    token = evidence_archives.begin_publishing(theirs, sha256=made["bundleSha256"])
    monkeypatch.setattr(evidence_publication, "PUBLICATION_WAIT_ELSEWHERE_SECONDS",
                        0.05, raising=False)

    def finish():
        time.sleep(1.0)
        os.link(made["bundlePath"], theirs)
        evidence_archives.end_publishing(theirs, token, whole=True)
    other = threading.Thread(target=finish)
    other.start()
    try:
        evidence, reused = evidence_publication.publish(run)
    finally:
        other.join()
    assert (evidence["bundlePath"], evidence["bundleSha256"], reused) == (
        theirs, made["bundleSha256"], True)
    assert sorted(name for name in os.listdir(run) if SUFFIX in name) == sorted(
        [os.path.basename(theirs), os.path.basename(run) + SUFFIX])


# --- where the archive the record names is not there -----------------------------------

def test_with_the_records_archive_gone_nothing_is_offered_and_nothing_supersedes(
        tmp_path, monkeypatch, capsys):
    root, pid, merged, _whole, evidence, word = (
        listings._a_verified_run_then_taken_as_it_stands(
            tmp_path, monkeypatch, capsys))
    # The second archive is altered, so the record stays on the first,
    # and the first is then removed. A failure's archive is there too.
    import gzip
    with gzip.open(word["bundlePath"], "rb") as handle:
        raw = handle.read()
    with open(word["bundlePath"], "wb") as plain:
        with gzip.GzipFile(fileobj=plain, mode="wb", mtime=5) as handle:
            handle.write(raw)
    jobs = _controller(tmp_path)
    jobs.run_merge_pass()
    assert _pair(jobs.get(pid).result["evidenceBundle"]) == _pair(evidence)
    partial = os.path.basename(merged) + ".partial" + SUFFIX
    os.link(word["bundlePath"], os.path.join(merged, partial))
    os.unlink(evidence["bundlePath"])
    named, other = (os.path.basename(evidence["bundlePath"]),
                    os.path.basename(word["bundlePath"]))

    listed = rule._listed(rule._client(monkeypatch, root, jobs),
                          os.path.basename(merged))
    assert listed["evidenceBundle"] is None
    assert [name for name in listed["files"] if name.endswith(SUFFIX)] == []
    assert [entry["name"] for entry in listed["fileEntries"]
            if entry["name"].endswith(SUFFIX)] == []
    assert sorted(listed["withheldFiles"]) == sorted([other, partial])
    assert listed["evidenceBundleNotThere"] == named
    here, roots = os.path.realpath(merged), offered._roots(root)
    # In the status a failure's partial archive is listed as it always
    # is, under its own name, with a record as without one: by the rule
    # it is neither superseded nor does it supersede (changed 2026-12-19:
    # with a record it was listed among the superseded).
    assert [os.path.basename(one["path"]) for one
            in housekeeping.scan_evidence_bundles(jobs=jobs, roots=roots)
            if os.path.dirname(one["path"]) == here] == [partial]
    apart = {os.path.basename(one["path"]): one for one
             in housekeeping.scan_superseded_evidence_bundles(jobs=jobs, roots=roots)
             if os.path.dirname(one["path"]) == here}
    assert sorted(apart) == [other]
    for one in apart.values():
        # Nothing that is there supersedes them, and the entry says what
        # the record names instead.
        assert one["supersededBy"] is None
        assert one["recordNames"] == named
    assert evidence_archives.chosen(os.listdir(merged), named)[0] is None
    assert evidence_archives.chosen([partial], named)[0] is None


# --- what the record lists -------------------------------------------------------------

def test_a_stale_digest_is_listed_when_the_evidence_is_not_ready_too(
        tmp_path, monkeypatch):
    """The record names one path under two digests, and the archive there
    cannot be read: the decision is not ready, every place is brought to
    it, and the pair one level down went without a word."""
    root, job_id, run, _whole, first = kept._a_run_one_record_names(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    job = jobs.get(job_id)
    job.result = {**job.result, "runResult": {
        "runDirectory": run,
        "evidenceBundle": {**first, "bundleSha256": "b" * 64}}}
    jobs.store.update(job)
    with open(first["bundlePath"], "r+b") as handle:
        handle.truncate(60)
    controller = _controller(tmp_path)
    controller._reconcile_shard_parents()
    controller.run_merge_pass()
    record = controller.get(job_id).result
    assert record["evidenceReadiness"]["state"] != "ready"
    assert record.get("evidenceBundle") is None
    assert [(one["bundlePath"], one["bundleSha256"])
            for one in record["unavailableEvidenceBundles"]] == [
        (first["bundlePath"], "b" * 64)]


def test_the_archive_a_record_names_is_not_listed_as_superseded_under_another_digest(
        tmp_path, monkeypatch):
    root, job_id, run, _whole, first = kept._a_run_one_record_names(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    job = jobs.get(job_id)
    job.result = {**job.result, "supersededEvidenceBundles": [
        {"bundlePath": first["bundlePath"], "bundleSha256": "c" * 64,
         "supersededAt": 1.0, "reasons": ["a later archive of the run is its evidence"]}]}
    jobs.store.update(job)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    record = _controller(tmp_path).get(job_id).result
    assert _pair(record["evidenceBundle"]) == _pair(first)
    assert record.get("supersededEvidenceBundles", []) == []
    # The pair is history: the bytes it names are not at that path.
    assert [(one["bundlePath"], one["bundleSha256"])
            for one in record["unavailableEvidenceBundles"]] == [
        (first["bundlePath"], "c" * 64)]
