"""A later archive that departs from what was verified says so.

Of two archives of one run, the later name is the later word, also where
it holds fewer files or holds one with other bytes: the engine cannot tell
a job that rewrote a file from damage, so it neither refuses the later
archive nor goes back to the earlier one. But it took the later one with
nothing said: a verified file that was changed or lost before the job
packaged itself again left a ready record, no discrepancy, and an account
replaced (a third independent review, 2026-12-19).

It is said now, and nothing is blocked. Where the record's archive is
taken as the later word over an account of an earlier archive, and lacks a
member of that account or holds it with other bytes, the record's
readiness carries ``departsFromVerified``: which earlier archive, with its
digest, and the members missing and changed. The job's log says it once,
the answer to a request carries it, and the earlier archive stays on disk
and listed as superseded.
"""
import gzip
import json
import os
import shutil
import sqlite3

import pytest

from steerlab_server.api.jobs import DurableJobStore
from steerlab_server.experiment import (bundles, evidence_decision,
                                        evidence_publication, evidence_readiness)

import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_evidence_readiness_is_on_the_record as ready
import test_one_publication_rule_for_a_runs_archive as rule
from test_a_repaired_merge_holds_everything_a_merge_writes import _controller

KEY = "departsFromVerified"


def _pair(reference):
    return (os.path.realpath(reference["bundlePath"]), reference["bundleSha256"])


def _decided(tmp_path, monkeypatch):
    """A run whose evidence was decided: the record names a verified
    archive, and the store keeps what it holds."""
    root, records, path, job_id, run, _first = ready._a_job_with_a_record_file(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    jobs.store.request_evidence_check(run)
    jobs._reconcile_shard_parents()
    decided = dict(jobs.get(job_id).result["evidenceBundle"])
    return root, records, path, job_id, run, jobs, decided


def _the_job_packages_itself_again(jobs, records, path, job_id, run):
    newest = bundles.package_evidence(run)
    with open(path) as handle:
        written = json.load(handle)
    written["result"]["evidenceBundle"] = newest
    with open(path, "w") as handle:
        json.dump(written, handle)
    jobs.reconcile(records)
    assert _pair(jobs.get(job_id).result["evidenceBundle"]) == _pair(newest)
    return newest


def _damage(run, how):
    target = os.path.join(run, "added-later.json")
    if how == "removed":
        os.unlink(target)
    else:
        with open(target, "w") as handle:
            handle.write('{"effect": 555}')


def _said_once(job):
    return [line for line in job.all_logs() if "does not hold everything" in line]


@pytest.mark.parametrize("how", ["changed", "removed"])
@pytest.mark.parametrize("first", ["the controller's pass", "a request"])
def test_a_later_archive_that_lost_or_changed_a_verified_file_says_so(
        tmp_path, monkeypatch, how, first):
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, how)
    newest = _the_job_packages_itself_again(jobs, records, path, job_id, run)
    before = sorted(archives._archives(run))
    expected = {
        "earlier": {"bundlePath": decided["bundlePath"],
                    "bundleSha256": decided["bundleSha256"]},
        "missing": ["added-later.json"] if how == "removed" else [],
        "changed": ["added-later.json"] if how == "changed" else [],
        "missingCount": int(how == "removed"),
        "changedCount": int(how == "changed")}

    def without_since(said):
        assert isinstance(said.get("since"), float)
        return {key: value for key, value in said.items() if key != "since"}

    if first == "a request":
        answer = rule._client(monkeypatch, root, jobs).post(
            "/api/bundles/evidence", json={"runDirectory": os.path.basename(run)})
        assert answer.status_code == 200, answer.text
        # Ready stays ready, and nothing is blocked: the later archive is
        # the answer, and the answer says what it departs from.
        assert _pair(answer.json()) == _pair(newest)
        assert "discrepancy" not in answer.json()
        assert without_since(answer.json()[KEY]) == expected
    else:
        jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()

    for controller in (jobs, _controller(tmp_path)):
        controller.run_merge_pass()
        record = controller.get(job_id).result
        said = record["evidenceReadiness"]
        assert said["state"] == "ready"
        assert _pair(record["evidenceBundle"]) == _pair(newest)
        assert without_since(said[KEY]) == expected
        assert "discrepancy" not in said
        # The earlier archive stays listed as superseded, and on disk.
        assert _pair(decided) in [
            _pair(one) for one in record.get("supersededEvidenceBundles", [])]
        assert bundles.sha256_file(decided["bundlePath"]) == decided["bundleSha256"]
    assert sorted(archives._archives(run)) == before
    # Said once in the job's log, however often the run is decided.
    again = _controller(tmp_path)
    again.store.request_evidence_check(run)
    again.run_merge_pass()
    said = _said_once(again.get(job_id))
    assert len(said) == 1, said
    assert "added-later.json" in said[0]
    assert os.path.basename(decided["bundlePath"]) in said[0]
    # And the account is the later archive's from here on.
    stored = DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(run)
    assert stored.bundle_sha256 == newest["bundleSha256"]


def test_a_later_archive_that_holds_all_the_earlier_one_holds_says_nothing(
        tmp_path, monkeypatch):
    """The other side: the job wrote one more file and packaged itself
    again. Nothing verified was lost or changed, and nothing is said."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    with open(os.path.join(run, "late-table.csv"), "w") as handle:
        handle.write("a,b\n1,2\n")
    newest = _the_job_packages_itself_again(jobs, records, path, job_id, run)
    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(run)})
    assert answer.status_code == 200 and KEY not in answer.json()
    jobs.run_merge_pass()
    record = _controller(tmp_path).get(job_id).result
    assert _pair(record["evidenceBundle"]) == _pair(newest)
    assert KEY not in (record.get("evidenceReadiness") or {})
    assert _said_once(jobs.get(job_id)) == []


def test_the_note_goes_with_the_runs_evidence_to_the_archive_that_follows(
        tmp_path, monkeypatch):
    """The note is of the run's evidence: what it does not hold of the
    earlier verified archive. When the run moves on and the controller
    publishes another archive, verified against the one before it, that
    one lacks the verified file as well, and says so: the earlier archive
    it names is still the one that was verified first. (The note used to
    go with the archive it was first said of, so a run whose first
    decision could not finish never said it at all; an independent
    review, 2026-12-19.) It goes when the file is back as it was
    verified."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    with open(os.path.join(run, "added-later.json"), "rb") as handle:
        verified = handle.read()
    _damage(run, "removed")
    newest = _the_job_packages_itself_again(jobs, records, path, job_id, run)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    first = jobs.get(job_id).result["evidenceReadiness"][KEY]
    for late in ("late-table.csv", "later-still.csv"):
        with open(os.path.join(run, late), "w") as handle:
            handle.write("a,b\n1,2\n")
        jobs.store.request_evidence_check(run)
        jobs.run_merge_pass()
        record = _controller(tmp_path).get(job_id).result
        assert _pair(record["evidenceBundle"]) != _pair(newest)
        note = record["evidenceReadiness"][KEY]
        assert _pair(note["earlier"]) == _pair(decided)
        assert (note["missing"], note["changed"]) == (["added-later.json"], [])
        # Since the run's evidence first departed, not since this archive.
        assert note["since"] == first["since"]
        assert _pair(newest) in [
            _pair(one) for one in record.get("supersededEvidenceBundles", [])]
    with open(os.path.join(run, "added-later.json"), "wb") as handle:
        handle.write(verified)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    for controller in (jobs, _controller(tmp_path)):
        controller.run_merge_pass()
        record = controller.get(job_id).result
        assert record["evidenceReadiness"]["state"] == "ready"
        assert KEY not in record["evidenceReadiness"]
    assert DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(run).over is None


def _a_late_file_before_the_first_decision(tmp_path, monkeypatch):
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "removed")
    newest = _the_job_packages_itself_again(jobs, records, path, job_id, run)
    with open(os.path.join(run, "late-table.csv"), "w") as handle:
        handle.write("a,b\n1,2\n")
    return root, job_id, run, jobs, decided, newest


def _says_what_it_lacks(controller, job_id, decided, tmp_path, run):
    record = controller.get(job_id).result
    said = record["evidenceReadiness"]
    assert said["state"] == "ready"
    note = said[KEY]
    assert _pair(note["earlier"]) == _pair(decided)
    assert (note["missing"], note["changed"]) == (["added-later.json"], [])
    stored = DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(run)
    assert stored.over and stored.over["missing"] == ["added-later.json"]
    return note


@pytest.mark.parametrize("stopped", ["its publication fails once",
                                     "the engine stops before the record is written"])
def test_a_departure_is_said_where_the_decision_that_found_it_did_not_finish(
        tmp_path, monkeypatch, stopped):
    """The decision that finds the departure brings the account to the
    record's archive before it decides. Where it then does not finish (a
    full disk; the engine is stopped), the next decision is not behind
    any more: the departure is in the account, and it was dropped,
    because the evidence it then published was another archive."""
    root, job_id, run, jobs, decided, newest = _a_late_file_before_the_first_decision(
        tmp_path, monkeypatch)

    class Stopped(BaseException):
        pass
    with monkeypatch.context() as failing:
        if stopped.startswith("its publication"):
            def full(*args, **kwargs):
                raise OSError(28, "No space left on device")
            failing.setattr(evidence_publication, "publish", full)
            jobs.store.request_evidence_check(run)
            jobs.run_merge_pass()
            assert jobs.get(job_id).result["evidenceReadiness"]["state"] == "retrying"
        else:
            def stop(*args, **kwargs):
                raise Stopped()
            failing.setattr(evidence_decision, "decide", stop)
            jobs.store.request_evidence_check(run)
            with pytest.raises(Stopped):
                jobs.run_merge_pass()
    again = _controller(tmp_path)
    again.store.request_evidence_check(run)
    again.run_merge_pass()
    _says_what_it_lacks(again, job_id, decided, tmp_path, run)
    said = _said_once(again.get(job_id))
    assert len(said) == 1 and "added-later.json" in said[0], said


def test_the_note_stays_where_the_account_could_not_be_brought_to_the_new_archive(
        tmp_path, monkeypatch):
    """The note is on the record for the new archive, and the store's
    last write failed: the account is still of the archive before. The
    next decision compared the new archive with that one, found nothing
    between the two, and took the note off the record."""
    root, job_id, run, jobs, decided, newest = _a_late_file_before_the_first_decision(
        tmp_path, monkeypatch)
    write = jobs.store.set_evidence_baseline
    writes = []

    def failing_once(*args, **kwargs):
        writes.append(kwargs.get("bundle_path"))
        if len(writes) == 2:
            raise OSError(5, "Input/output error")
        return write(*args, **kwargs)
    monkeypatch.setattr(jobs.store, "set_evidence_baseline", failing_once)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    assert KEY in jobs.get(job_id).result["evidenceReadiness"]
    assert len(writes) == 2
    for _decision in range(2):
        jobs.store.request_evidence_check(run)
        jobs.run_merge_pass()
        _says_what_it_lacks(jobs, job_id, decided, tmp_path, run)
    assert len(_said_once(jobs.get(job_id))) == 1


def test_the_note_is_capped_like_the_other_lists_and_counts_everything():
    earlier = {"bundlePath": "/somewhere/run.evidence-bundle.tar.gz",
               "bundleSha256": "0" * 64}
    cap = evidence_readiness.MAX_AFFECTED_FILES
    said = evidence_readiness.departure(
        {"earlier": earlier,
         "missing": [f"m-{index:04d}" for index in range(cap + 7)],
         "changed": ["only-one"]}, since=5.0)
    assert said["earlier"] == earlier and said["since"] == 5.0
    assert len(said["missing"]) == cap and said["missingCount"] == cap + 7
    assert said["missing"][0] == "m-0000"
    assert (said["changed"], said["changedCount"]) == (["only-one"], 1)
    assert said["truncated"] is True
    assert "truncated" not in evidence_readiness.departure(
        {"earlier": earlier, "missing": [], "changed": ["only-one"]}, since=5.0)


def test_the_note_stays_while_the_record_names_the_same_archive(tmp_path, monkeypatch):
    """The later archive is at its path under another digest than the
    record gives (it was compressed again in place). The first decision
    said the departure and the next one, of the same archive, dropped it
    (an independent review of this change, 2026-12-19)."""
    import gzip
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "removed")
    newest = _the_job_packages_itself_again(jobs, records, path, job_id, run)
    with gzip.open(newest["bundlePath"], "rb") as handle:
        raw = handle.read()
    with open(newest["bundlePath"], "wb") as plain:
        with gzip.GzipFile(fileobj=plain, mode="wb", mtime=5) as handle:
            handle.write(raw)
    seen = []
    for _turn in range(3):
        controller = _controller(tmp_path)
        controller.store.request_evidence_check(run)
        controller.run_merge_pass()
        record = controller.get(job_id).result
        assert record["evidenceBundle"]["bundlePath"] == newest["bundlePath"]
        seen.append(KEY in record["evidenceReadiness"])
        said = _said_once(controller.get(job_id))
    assert seen == [True, True, True]
    assert len(said) == 1


def test_the_note_is_said_where_the_parts_bring_the_account_along(tmp_path, monkeypatch):
    """The step that records what a merge's parts prove also brings a
    stored account that is behind to the record's archive. It carried no
    note, and the next decision had nothing to go by."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "removed")
    _the_job_packages_itself_again(jobs, records, path, job_id, run)
    place = jobs.get(job_id).result
    jobs._establish_from_parts(run, run, proved=set(), place=place)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    record = jobs.get(job_id).result
    assert KEY in record["evidenceReadiness"]
    assert len(_said_once(jobs.get(job_id))) == 1


def test_the_note_is_not_beside_a_persons_word_for_the_archive(tmp_path, monkeypatch):
    """Where a person took the archive as it stands, the record says on
    whose word, and the note is not written beside it."""
    from steerlab_server.experiment import evidence_decision
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "removed")
    newest = _the_job_packages_itself_again(jobs, records, path, job_id, run)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    assert KEY in jobs.get(job_id).result["evidenceReadiness"]
    found = evidence_decision.survey(run, baseline=jobs.store.evidence_baseline(run),
                                     named=newest, on_a_word=True)
    assert evidence_decision.decide(found, must_be_complete=True).over is None


def test_an_earlier_archive_the_record_had_not_listed_is_no_correction(
        tmp_path, monkeypatch):
    """The record as its job's own file gives it lists nothing as
    superseded. The earlier archive is listed then, and that is all: the
    record already named its archive, so nothing was corrected, and the
    log does not say the record 'now names it'."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "changed")
    newest = _the_job_packages_itself_again(jobs, records, path, job_id, run)
    job = jobs.get(job_id)
    result = dict(job.result)
    result.pop("supersededEvidenceBundles", None)
    job.result = result
    before = len(job.all_logs())
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    record = jobs.get(job_id).result
    said = record["evidenceReadiness"]
    assert said["state"] == "ready" and KEY in said
    assert "correction" not in said
    assert decided["bundlePath"] in [
        one["bundlePath"] for one in record.get("supersededEvidenceBundles", [])]
    assert record["evidenceBundle"]["bundlePath"] == newest["bundlePath"]
    assert not any("the record now names it" in line
                   for line in jobs.get(job_id).all_logs()[before:])


@pytest.mark.parametrize("how", ["deleted", "written again"])
def test_the_earlier_archive_going_is_not_the_records_archive_changing(
        tmp_path, monkeypatch, how):
    """After the note was said, a person removes the earlier archive or
    compresses it again. The next decision listed it as not to be had,
    which is right, and then said the record's own archive 'has another
    digest than the record named', which it does not (a second
    independent review of this change, 2026-12-19)."""
    import gzip
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "removed")
    newest = _the_job_packages_itself_again(jobs, records, path, job_id, run)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    before = len(jobs.get(job_id).all_logs())
    if how == "deleted":
        os.unlink(decided["bundlePath"])
    else:
        with gzip.open(decided["bundlePath"], "rb") as handle:
            raw = handle.read()
        with open(decided["bundlePath"], "wb") as plain:
            with gzip.GzipFile(fileobj=plain, mode="wb", mtime=5) as handle:
                handle.write(raw)
    controller = _controller(tmp_path)
    controller.store.request_evidence_check(run)
    controller.run_merge_pass()
    job = controller.get(job_id)
    record = job.result
    assert _pair(record["evidenceBundle"]) == _pair(newest)
    assert KEY in record["evidenceReadiness"]
    assert decided["bundleSha256"] in [
        one["bundleSha256"] for one in record.get("unavailableEvidenceBundles", [])]
    said = " ".join(job.all_logs()[before:])
    assert "has another digest than the record named" not in said
    assert (record.get("mergeRepaired") or {}).get(
        "evidenceChecked", {}).get("outcome") != "reconciled"


# --- found by an independent read of the change as it landed (2026-12-19) ----------------

@pytest.mark.parametrize("first", ["the controller's pass", "a request"])
def test_a_departure_is_said_where_the_run_gains_a_file_before_the_first_decision(
        tmp_path, monkeypatch, first):
    """A verified file is removed and the job packages itself again, so
    its record names a later archive that lacks the file. Before anything
    decides the run's evidence, the run gains a late file: the later
    archive no longer holds the run, and a new one is published and
    verified against it. The departure was found and then dropped,
    because the evidence was no longer the archive it was found for:
    nothing anywhere said that the verified file had gone. It goes with
    the archive that was verified against the later one, and its earlier
    archive stays the one that was verified first."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "removed")
    newest = _the_job_packages_itself_again(jobs, records, path, job_id, run)
    with open(os.path.join(run, "late-table.csv"), "w") as handle:
        handle.write("a,b\n1,2\n")
    if first == "a request":
        answer = rule._client(monkeypatch, root, jobs).post(
            "/api/bundles/evidence", json={"runDirectory": os.path.basename(run)})
        assert answer.status_code == 200, answer.text
        assert answer.json()[KEY]["missing"] == ["added-later.json"]
    else:
        jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    again = _controller(tmp_path)
    again.store.request_evidence_check(run)
    again.run_merge_pass()
    for controller in (jobs, again):
        record = controller.get(job_id).result
        said = record["evidenceReadiness"]
        assert said["state"] == "ready"
        assert _pair(record["evidenceBundle"]) not in (_pair(decided), _pair(newest))
        carried = bundles.read_evidence_archive(
            record["evidenceBundle"]["bundlePath"])[1]
        assert not any(member.endswith("added-later.json") for member in carried)
        assert any(member.endswith("late-table.csv") for member in carried)
        note = said[KEY]
        assert _pair(note["earlier"]) == _pair(decided)
        assert (note["missing"], note["changed"]) == (["added-later.json"], [])
        assert "discrepancy" not in said
        # Both earlier archives stay on disk, and are listed as superseded.
        listed = [_pair(one) for one in record.get("supersededEvidenceBundles", [])]
        assert _pair(decided) in listed and _pair(newest) in listed
        for one in (decided, newest):
            assert bundles.sha256_file(one["bundlePath"]) == one["bundleSha256"]
    said = _said_once(again.get(job_id))
    assert len(said) == 1, said
    assert "added-later.json" in said[0]
    stored = DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(run)
    assert stored.over and stored.over["missing"] == ["added-later.json"]


def test_a_file_that_is_back_in_the_archive_that_follows_is_not_said_to_be_missing(
        tmp_path, monkeypatch):
    """The note is of the archive that carries it: a file the later
    archive lacked and the one after it holds again, as it was verified,
    is not listed, and a note with nothing left to say is not written."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    with open(os.path.join(run, "added-later.json"), "rb") as handle:
        verified = handle.read()
    _damage(run, "removed")
    _the_job_packages_itself_again(jobs, records, path, job_id, run)
    with open(os.path.join(run, "added-later.json"), "wb") as handle:
        handle.write(verified)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    record = jobs.get(job_id).result
    assert record["evidenceReadiness"]["state"] == "ready"
    assert KEY not in record["evidenceReadiness"]
    assert _said_once(jobs.get(job_id)) == []


@pytest.mark.parametrize("first", ["the controller's pass", "a request"])
def test_a_request_gives_the_time_the_record_gives(tmp_path, monkeypatch, first):
    """The note keeps the time it was first said, whoever said it first.
    A request's answer gave a new time at every request, and the record
    then gave another."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "removed")
    _the_job_packages_itself_again(jobs, records, path, job_id, run)
    client = rule._client(monkeypatch, root, jobs)
    times = []
    if first == "a request":
        for _request in range(2):
            answer = client.post("/api/bundles/evidence",
                                 json={"runDirectory": os.path.basename(run)})
            assert answer.status_code == 200, answer.text
            times.append(answer.json()[KEY]["since"])
    else:
        jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    times.append(jobs.get(job_id).result["evidenceReadiness"][KEY]["since"])
    for _request in range(2):
        answer = client.post("/api/bundles/evidence",
                             json={"runDirectory": os.path.basename(run)})
        assert answer.status_code == 200, answer.text
        times.append(answer.json()[KEY]["since"])
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    times.append(jobs.get(job_id).result["evidenceReadiness"][KEY]["since"])
    assert len(set(times)) == 1 and isinstance(times[0], float), times


@pytest.mark.parametrize("stored", ['[1, 2]', '"yes"', '{"earlier": 5, "missing": 7}',
                                    '{"earlier": {"bundlePath": 3}, "missing": "x"}',
                                    '{"missing": [1], "changed": [{}]}', "not json",
                                    # no list names a file
                                    '{"earlier": {"bundlePath": "/a", "bundleSha256": null},'
                                    ' "missing": [], "changed": []}',
                                    # what the files were verified as is of other files
                                    '{"earlier": {"bundlePath": "/a", "bundleSha256": null},'
                                    ' "missing": ["x"], "changed": [], "held": {}}',
                                    '{"earlier": {"bundlePath": "/a", "bundleSha256": null},'
                                    ' "missing": ["x"], "changed": [], "held": {"x": 5}}',
                                    # an earlier archive at no possible path
                                    '{"earlier": {"bundlePath": "a\\u0000b", "bundleSha256": null},'
                                    ' "missing": ["x"], "changed": []}',
                                    '{"earlier": {"bundlePath": "a\\ud800b", "bundleSha256": null},'
                                    ' "missing": ["x"], "changed": []}',
                                    '{"earlier": {"bundlePath": "a\\udcffb", "bundleSha256": null},'
                                    ' "missing": ["x"], "changed": []}'])
def test_a_note_in_the_store_that_is_no_note_says_nothing(tmp_path, monkeypatch, stored):
    """What the store holds of a departure is read as what it is: a
    value of another shape raised out of a request."""
    import sqlite3
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    with sqlite3.connect(str(tmp_path / "jobs.sqlite")) as connection:
        assert connection.execute(
            "UPDATE evidence_baselines SET over_json = ?", (stored,)).rowcount == 1
    assert DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(run).over is None
    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(run)})
    assert answer.status_code == 200, answer.text
    assert KEY not in answer.json()
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    assert KEY not in jobs.get(job_id).result["evidenceReadiness"]


@pytest.mark.parametrize("name", ["a\x00b", "\udcff", "\ud800", "\udc00"])
def test_a_request_is_answered_where_the_runs_own_record_names_no_possible_path(
        tmp_path, monkeypatch, name):
    """The record that speaks for the run names, as its archive, a path
    with a NUL or a lone surrogate in it. A request for the run's
    evidence raised ValueError or UnicodeEncodeError. No file can be at
    such a path: it is an archive that cannot be read, and the request is
    answered or refused like any other."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    job = jobs.get(job_id)
    result = json.loads(json.dumps(job.result))
    result["evidenceBundle"] = {
        "bundlePath": os.path.join(
            run, os.path.basename(run) + name + ".evidence-bundle.tar.gz"),
        "bundleSha256": "0" * 64}
    job.result = result
    result["evidenceReadiness"]["withheld"] = [dict(result["evidenceBundle"])]
    job.result = result
    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(run)})
    assert answer.status_code in (200, 409, 422), answer.text
    # The spelling that was looked for is written nowhere: not to the
    # record, and not to the account.
    def paths(value):
        if isinstance(value, dict):
            for key, one in value.items():
                if key == "bundlePath":
                    yield str(one)
                yield from paths(one)
        elif isinstance(value, (list, tuple)):
            for one in value:
                yield from paths(one)
    stored = DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(run)
    for path in [*paths(jobs.get(job_id).result), str(stored.bundle_path),
                 *paths(stored.over)]:
        assert "\\x00" not in path and "\\ud" not in path, path


# --- found by a second independent read of this change (2026-12-19) ------------------------

def _check(jobs, run):
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()


@pytest.mark.parametrize("how", ["removed", "changed"])
def test_a_file_a_later_verified_archive_held_is_said_while_an_older_note_stands(
        tmp_path, monkeypatch, how):
    """The run's evidence lacks a file of the first verified archive, and
    says so. The run gains a file, and the archive that follows is
    verified with it. That file is then lost or changed, and the job
    packages itself again: the record's archive was compared with the
    FIRST archive alone, which never held the file, and the loss was said
    nowhere."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "removed")
    _the_job_packages_itself_again(jobs, records, path, job_id, run)
    _check(jobs, run)
    late = os.path.join(run, "late-table.csv")
    with open(late, "w") as handle:
        handle.write("a,b\n1,2\n")
    _check(jobs, run)
    between = dict(jobs.get(job_id).result["evidenceBundle"])
    assert any(member.endswith("late-table.csv")
               for member in bundles.read_evidence_archive(between["bundlePath"])[1])
    if how == "removed":
        os.unlink(late)
    else:
        with open(late, "w") as handle:
            handle.write("a,b\n9,9\n")
    newest = _the_job_packages_itself_again(jobs, records, path, job_id, run)
    for controller in (jobs, _controller(tmp_path)):
        _check(controller, run)
        record = controller.get(job_id).result
        assert _pair(record["evidenceBundle"]) == _pair(newest)
        note = record["evidenceReadiness"][KEY]
        assert _pair(note["earlier"]) == _pair(decided)
        assert (note["missing"], note["changed"]) == (
            (["added-later.json", "late-table.csv"], []) if how == "removed"
            else (["added-later.json"], ["late-table.csv"]))
    if how == "changed":
        return
    # And it goes file by file, as each is back as it was verified: the
    # run gains the file again, and the archive that follows holds it.
    with open(late, "w") as handle:
        handle.write("a,b\n1,2\n")
    _check(jobs, run)
    note = jobs.get(job_id).result["evidenceReadiness"][KEY]
    assert (note["missing"], note["changed"]) == (["added-later.json"], [])
    # The account keeps the note as it is said now, with what the one
    # file left was verified as.
    stored = DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(run).over
    assert stored["missing"] == ["added-later.json"] and stored["changed"] == []
    assert list(stored["held"]) == ["added-later.json"]


@pytest.mark.parametrize("earlier", ["is deleted", "is another run's",
                                     "is compressed again in place"])
def test_a_file_that_is_back_is_not_said_missing_where_the_earlier_archive_has_gone(
        tmp_path, monkeypatch, earlier):
    """What each listed file was verified as is kept with the account, so
    a file that is back as it was verified leaves the note whether or not
    the earlier archive can still be read. (The lists were carried as
    they were last said: the note named a file the evidence held, on that
    archive and on every one after it.)"""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    with open(os.path.join(run, "added-later.json"), "rb") as handle:
        verified = handle.read()
    _damage(run, "removed")
    _the_job_packages_itself_again(jobs, records, path, job_id, run)
    _check(jobs, run)
    assert KEY in jobs.get(job_id).result["evidenceReadiness"]
    if earlier == "is deleted":
        os.unlink(decided["bundlePath"])
    elif earlier == "is another run's":
        other = tmp_path / "another-run"
        other.mkdir()
        (other / "config.json").write_text("{}")
        made = bundles.package_evidence(
            str(other), output_path=str(tmp_path / "apart" / "another.tar.gz"))
        shutil.copyfile(made["bundlePath"], decided["bundlePath"])
    else:
        with gzip.open(decided["bundlePath"], "rb") as handle:
            raw = handle.read()
        with open(decided["bundlePath"], "wb") as plain:
            with gzip.GzipFile(fileobj=plain, mode="wb", mtime=5) as handle:
                handle.write(raw)
    with open(os.path.join(run, "added-later.json"), "wb") as handle:
        handle.write(verified)
    _check(jobs, run)
    record = jobs.get(job_id).result
    assert record["evidenceReadiness"]["state"] == "ready", record["evidenceReadiness"]
    assert any(member.endswith("added-later.json") for member in
               bundles.read_evidence_archive(record["evidenceBundle"]["bundlePath"])[1])
    assert KEY not in record["evidenceReadiness"]
    assert DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(run).over is None


@pytest.mark.parametrize("between", ["nothing", "a publication that fails once"])
def test_after_a_persons_word_the_note_does_not_come_back(
        tmp_path, monkeypatch, capsys, between):
    """A person takes the archive as it stands: that is said in its own
    place, and the note is not written beside it. The account kept the
    note all the same, so the archive that followed said it or not by
    whether a decision had failed once on the way."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "removed")
    _the_job_packages_itself_again(jobs, records, path, job_id, run)
    _check(jobs, run)
    assert KEY in jobs.get(job_id).result["evidenceReadiness"]
    code, _out = rule._command(tmp_path, monkeypatch, capsys, run, "--as-it-stands")
    assert code == 0
    jobs = _controller(tmp_path)
    jobs.run_merge_pass()
    said = jobs.get(job_id).result["evidenceReadiness"]
    assert "acceptedAsItStands" in said and KEY not in said
    assert DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(run).over is None
    with open(os.path.join(run, "late-table.csv"), "w") as handle:
        handle.write("a,b\n1,2\n")
    if between != "nothing":
        with monkeypatch.context() as failing:
            def full(*args, **kwargs):
                raise OSError(28, "No space left on device")
            failing.setattr(evidence_publication, "publish", full)
            _check(jobs, run)
            assert jobs.get(job_id).result["evidenceReadiness"]["state"] == "retrying"
    _check(jobs, run)
    said = jobs.get(job_id).result["evidenceReadiness"]
    assert said["state"] == "ready" and KEY not in said, said


@pytest.mark.parametrize("since", ["NaN", "Infinity", "-Infinity", "1e999", "0", "-5"])
def test_a_time_in_the_store_that_no_clock_gives_is_not_given(
        tmp_path, monkeypatch, since):
    """It raised out of the request (no JSON holds it), and the
    controller wrote it to the record. And nothing but the earlier
    archive's path and digest is said of it."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "removed")
    _the_job_packages_itself_again(jobs, records, path, job_id, run)
    _check(jobs, run)
    with sqlite3.connect(str(tmp_path / "jobs.sqlite")) as connection:
        [(stored,)] = connection.execute(
            "SELECT over_json FROM evidence_baselines").fetchall()
        over = json.loads(stored)
        text = json.dumps({**over, "since": "@@", "earlier": {
            **over["earlier"], "more": "of another shape"}}).replace('"@@"', since)
        connection.execute("UPDATE evidence_baselines SET over_json = ?", (text,))
    again = _controller(tmp_path)
    job = again.get(job_id)
    result = json.loads(json.dumps(job.result))
    result["evidenceReadiness"].pop(KEY, None)
    job.result = result
    answer = rule._client(monkeypatch, root, again).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(run)})
    assert answer.status_code == 200, answer.text
    _check(again, run)
    for note in (answer.json()[KEY], again.get(job_id).result["evidenceReadiness"][KEY]):
        assert isinstance(note["since"], float) and 0 < note["since"] < float("inf")
        assert sorted(note["earlier"]) == ["bundlePath", "bundleSha256"]
    json.dumps(again.get(job_id).result, allow_nan=False)


def test_a_request_is_answered_where_an_archive_that_was_withheld_has_no_possible_path(
        tmp_path, monkeypatch):
    """With nothing established, the archives a record says were withheld
    are looked at: one of them names no possible path."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    jobs.store.forget_evidence_baseline(run)
    job = jobs.get(job_id)
    result = json.loads(json.dumps(job.result))
    result.pop("evidenceBundle", None)
    evidence_readiness.set_not_ready(
        result, evidence_readiness.INCOMPLETE, run, reason="x", reasons=["x"],
        affected_files=[], repair={"action": "inspectFiles", "message": "m",
                                   "command": "c"})
    result["evidenceReadiness"]["withheld"] = [dict(decided), {
        "bundlePath": os.path.join(run, "a\x00b.evidence-bundle.tar.gz"),
        "bundleSha256": "0" * 64}]
    result["evidenceReadiness"]["comparedWith"] = "lastVerified"
    job.result = result
    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(run)})
    assert answer.status_code in (200, 409), answer.text


# --- found by a third independent read of this change (2026-12-19) -------------------------

def test_a_note_whose_files_are_all_back_gives_way_to_the_archive_that_was_departed_from(
        tmp_path, monkeypatch):
    """The first verified archive held a file, the next lacked it, and
    the one after gained another. Then the first file is back as it was
    verified and the gained one is lost: nothing of the first archive is
    departed from any more. The note named the FIRST archive for a file
    it never held, and the log said to compare the two."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    with open(os.path.join(run, "added-later.json"), "rb") as handle:
        verified = handle.read()
    _damage(run, "removed")
    _the_job_packages_itself_again(jobs, records, path, job_id, run)
    _check(jobs, run)
    first = jobs.get(job_id).result["evidenceReadiness"][KEY]
    late = os.path.join(run, "late-table.csv")
    with open(late, "w") as handle:
        handle.write("a,b\n1,2\n")
    _check(jobs, run)
    between = dict(jobs.get(job_id).result["evidenceBundle"])
    with open(os.path.join(run, "added-later.json"), "wb") as handle:
        handle.write(verified)
    os.unlink(late)
    newest = _the_job_packages_itself_again(jobs, records, path, job_id, run)
    _check(jobs, run)
    record = jobs.get(job_id).result
    assert _pair(record["evidenceBundle"]) == _pair(newest)
    note = record["evidenceReadiness"][KEY]
    assert _pair(note["earlier"]) == _pair(between)
    assert (note["missing"], note["changed"]) == (["late-table.csv"], [])
    assert note["since"] > first["since"]
    said = _said_once(jobs.get(job_id))
    assert os.path.basename(between["bundlePath"]) in said[-1]
    assert os.path.basename(decided["bundlePath"]) not in said[-1]


def test_a_persons_word_ends_the_note_where_the_store_could_not_take_the_word(
        tmp_path, monkeypatch, capsys):
    """The word is adopted while the store cannot be written: the account
    kept the note, through every later decision, and it came back on the
    job's next archive."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "removed")
    _the_job_packages_itself_again(jobs, records, path, job_id, run)
    _check(jobs, run)
    code, _out = rule._command(tmp_path, monkeypatch, capsys, run, "--as-it-stands")
    assert code == 0
    jobs = _controller(tmp_path)
    with monkeypatch.context() as failing:
        def cannot(*args, **kwargs):
            raise OSError(5, "Input/output error")
        failing.setattr(jobs.store, "set_evidence_baseline", cannot)
        jobs.run_merge_pass()
    said = jobs.get(job_id).result["evidenceReadiness"]
    assert "acceptedAsItStands" in said and KEY not in said
    _check(jobs, run)                              # the store works again
    assert DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(run).over is None
    _the_job_packages_itself_again(jobs, records, path, job_id, run)
    _check(jobs, run)
    assert KEY not in jobs.get(job_id).result["evidenceReadiness"]


# --- found by a fourth independent read of this change (2026-12-19) ------------------------

def test_a_word_for_one_archive_does_not_end_the_note_of_a_later_one(
        tmp_path, monkeypatch, capsys):
    """Two records speak for one run, both on a person's word for one
    archive. One job runs on, loses a verified file, and packages itself
    again: the account is of its later archive, with the note. The other
    record, still on the word for the archive before, was then decided,
    and its word ended the note of an archive the word was never for."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    other = jobs.record_external(
        "study-submit-bundle", status="running", executor="slurm",
        executor_job_id="56", requested_resources={"recordsDirectory": records},
        result={"recordsDirectory": records})
    other_path = os.path.join(records, f"{other.id}.json")
    with open(other_path, "w") as handle:
        json.dump({"id": other.id, "status": "succeeded", "executor": "slurm",
                   "executorJobID": "56", "finishedAt": 6.0,
                   "result": {"runDirectory": run, "evidenceBundle": decided}}, handle)
    jobs.reconcile(records)
    _check(jobs, run)
    late = os.path.join(run, "late-table.csv")
    with open(late, "w") as handle:
        handle.write("a,b\n1,2\n")
    _damage(run, "removed")
    code, _out = rule._command(tmp_path, monkeypatch, capsys, run, "--as-it-stands")
    assert code == 0
    jobs = _controller(tmp_path)
    jobs.run_merge_pass()
    for one in (job_id, other.id):
        assert "acceptedAsItStands" in jobs.get(one).result["evidenceReadiness"]
    os.unlink(late)
    newest = _the_job_packages_itself_again(jobs, records, other_path, other.id, run)
    for _decision in range(3):
        _check(jobs, run)
        stored = DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(run)
        assert _pair({"bundlePath": stored.bundle_path,
                      "bundleSha256": stored.bundle_sha256}) == _pair(newest)
        assert stored.over and stored.over["missing"] == ["late-table.csv"]
        said = jobs.get(other.id).result["evidenceReadiness"]
        assert said[KEY]["missing"] == ["late-table.csv"], said


# --- found by a fifth independent read of this change (2026-12-19) -------------------------

def test_only_the_decision_of_a_records_evidence_ends_a_note_on_a_word(
        tmp_path, monkeypatch, capsys):
    """Whatever else looks at what speaks for the run only reads: the
    store is told that a word ended the note by the decision alone."""
    from steerlab_server.api.jobs import JobManager
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "removed")
    _the_job_packages_itself_again(jobs, records, path, job_id, run)
    _check(jobs, run)
    code, _out = rule._command(tmp_path, monkeypatch, capsys, run, "--as-it-stands")
    assert code == 0
    jobs = _controller(tmp_path)
    with monkeypatch.context() as failing:
        def cannot(*args, **kwargs):
            raise OSError(5, "Input/output error")
        failing.setattr(jobs.store, "set_evidence_baseline", cannot)
        jobs.run_merge_pass()
    store = DurableJobStore(str(tmp_path / "jobs.sqlite"))
    assert store.evidence_baseline(run).over
    place, _directory = JobManager._evidence_place(jobs.get(job_id).result)
    found, _baseline = jobs._survey(place, run)
    assert found.over is None                  # the word is gone by all the same
    assert store.evidence_baseline(run).over   # and nothing was written
    jobs._survey(place, run, settling=True)
    assert store.evidence_baseline(run).over is None


@pytest.mark.parametrize("digest, ends", [("d" * 64, True), (None, True), ("e" * 64, False)])
def test_a_word_ends_the_note_of_the_archive_with_the_digest_it_was_given_for(
        tmp_path, digest, ends):
    """One path, another digest (the archive was written again in
    place): the word was for other bytes."""
    from steerlab_server.api import jobs as engine
    wrote = []

    class Store:
        def set_evidence_baseline(self, *args, **said):
            wrote.append(said)
    account = evidence_decision.Baseline(
        members={"runs/r/a": "1"}, basis=evidence_decision.ARCHIVE,
        bundle_path=str(tmp_path / "a.tar.gz"), bundle_sha256="d" * 64,
        over={"earlier": {"bundlePath": "/b", "bundleSha256": None},
              "missing": ["x"], "changed": [], "held": {"x": "2"}})
    after = engine._a_word_ends_the_note(Store(), str(tmp_path), account, {
        "bundlePath": str(tmp_path / "a.tar.gz"), "bundleSha256": digest})
    assert (after.over is None) is ends
    assert [said["over"] for said in wrote] == ([False] if ends else [])
