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
import json
import os

import pytest

from steerlab_server.api.jobs import DurableJobStore
from steerlab_server.experiment import bundles, evidence_readiness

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


def test_what_was_said_of_one_archive_is_not_said_of_the_next(tmp_path, monkeypatch):
    """The note is about the archive the record names. When the run moves
    on and the controller publishes another, verified against the one
    before it, the note goes with the archive it was about."""
    root, records, path, job_id, run, jobs, decided = _decided(tmp_path, monkeypatch)
    _damage(run, "removed")
    newest = _the_job_packages_itself_again(jobs, records, path, job_id, run)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    assert KEY in jobs.get(job_id).result["evidenceReadiness"]
    with open(os.path.join(run, "late-table.csv"), "w") as handle:
        handle.write("a,b\n1,2\n")
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    record = _controller(tmp_path).get(job_id).result
    assert _pair(record["evidenceBundle"]) != _pair(newest)
    assert KEY not in record["evidenceReadiness"]
    assert _pair(newest) in [
        _pair(one) for one in record.get("supersededEvidenceBundles", [])]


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
