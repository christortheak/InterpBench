"""An account that is behind the record is not the last word on its archive.

What was last verified as a run's evidence is kept in the job store, beside
the record and outside the run. The two are written one after the other, so
one can be ahead: the store could not take the account when a new archive
was named (a locked database), or the job ran on and its own record file
named a later archive, which the account never saw. The decision then went
by the older account alone, and what only the later archive holds was
unprotected: a table that archive had verified could be changed or lost,
and a new archive of the damaged directory was published, called ready,
with nothing said. A run with an older account was held to less than a run
with none (an independent review of the controller, 2026-12-19).

An account that does not name the archive the record names now is not the
last word against that archive: the archive speaks for what it holds.
"""
import json
import os
import sqlite3

import pytest

from steerlab_server.api.jobs import DurableJobStore
from steerlab_server.experiment import bundles

import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_evidence_readiness_is_on_the_record as ready
import test_one_publication_rule_for_a_runs_archive as rule
from test_a_repaired_merge_holds_everything_a_merge_writes import _controller

LATE = "condition,effect\nb,1\n"
DAMAGED = "condition,effect\nb,555\n"
N = [0]


def _later_of(merged):
    stamp = os.path.basename(merged).split("-exp-")[0]
    return os.path.join(os.path.dirname(merged), f"{stamp}-exp-pipewhole-analyze")


def _pipeline_holds(tmp_path, reference, run):
    """One run of a pipeline as the named archive alone gives it, imported
    with the digest the receipt names."""
    N[0] += 1
    return archives._pipeline_import(tmp_path, reference, f"apart-{N[0]}")[
        os.path.basename(run)]


def _run_holds(tmp_path, reference, run):
    N[0] += 1
    return archives._imported(tmp_path, reference, os.path.basename(run),
                              into=f"apart-{N[0]}")


def _pair(reference):
    return (os.path.realpath(reference["bundlePath"]), reference["bundleSha256"])


def _account(tmp_path, directory):
    return DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(directory)


def _digests_of(directory, member):
    """The digest every archive in ``directory`` gives for ``member``."""
    found = {}
    for name in archives._archives(directory):
        try:
            _meta, carried = bundles.read_evidence_archive(
                os.path.join(directory, name))
        except Exception:  # noqa: BLE001 - an archive a test damaged
            continue
        found[name] = carried.get(member)
    return found


def _a_late_table_the_store_never_heard_of(tmp_path, monkeypatch):
    """A finished pipeline with a verified archive and its account in the
    store. Its analysis stage then wrote one more table, a new archive with
    that table was published and named by the record, and the store could
    not take the new account (a locked database): it still holds the first
    archive's."""
    jobs, pid, merged, pipeline, _whole, _made = rule._a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="whole")
    later = _later_of(merged)
    jobs._reconcile_shard_parents()
    first = dict(jobs.get(pid).result["evidenceBundle"])
    earlier = _account(tmp_path, pipeline)
    assert earlier is not None and earlier.bundle_sha256 == first["bundleSha256"]
    table = os.path.join(later, "tables", "late.csv")
    with open(table, "w") as handle:
        handle.write(LATE)

    def locked(self, *args, **kwargs):
        raise sqlite3.OperationalError("database is locked")
    client = rule._client(monkeypatch, str(tmp_path), jobs)
    with monkeypatch.context() as patched:
        patched.setattr(DurableJobStore, "set_evidence_baseline", locked)
        answer = client.post("/api/bundles/evidence",
                             json={"runDirectory": os.path.basename(pipeline)})
        jobs.run_merge_pass()
    assert answer.status_code == 200, answer.text
    record = jobs.get(pid).result
    corrected = dict(record["evidenceBundle"])
    assert record["evidenceReadiness"]["state"] == "ready"
    assert _pair(corrected) == _pair(answer.json()) != _pair(first)
    assert _pipeline_holds(tmp_path, corrected, later)["tables/late.csv"] == LATE.encode()
    # The store is behind the record: it still holds the first archive's.
    stored = _account(tmp_path, pipeline)
    assert stored.bundle_sha256 == first["bundleSha256"]
    assert f"runs/{os.path.basename(later)}/tables/late.csv" not in stored.members
    return jobs, pid, pipeline, later, table, first, corrected


@pytest.mark.parametrize("then", ["changed", "removed"])
def test_an_account_the_store_could_not_take_does_not_cost_the_archive_its_files(
        tmp_path, monkeypatch, then):
    jobs, pid, pipeline, later, table, first, corrected = (
        _a_late_table_the_store_never_heard_of(tmp_path, monkeypatch))
    member = f"runs/{os.path.basename(later)}/tables/late.csv"
    verified = bundles.read_evidence_archive(corrected["bundlePath"])[1][member]
    if then == "changed":
        with open(table, "w") as handle:
            handle.write(DAMAGED)
    else:
        os.unlink(table)

    for controller in (jobs, _controller(tmp_path), _controller(tmp_path)):
        answer = rule._client(monkeypatch, str(tmp_path), controller).post(
            "/api/bundles/evidence", json={"runDirectory": os.path.basename(pipeline)})
        assert answer.status_code == 200, answer.text
        body = answer.json()
        # The archive that verified the table is answered, as it was.
        assert _pair(body) == _pair(corrected)
        assert f"../{os.path.basename(later)}/tables/late.csv" in body[
            "discrepancy"]["affectedFiles"]
        assert _pipeline_holds(tmp_path, body, later)["tables/late.csv"] == LATE.encode()
        controller._reconcile_shard_parents()
        controller.run_merge_pass()
        record = controller.get(pid).result
        assert record["evidenceReadiness"]["state"] == "ready"
        assert _pair(record["evidenceBundle"]) == _pair(corrected)
        assert record["evidenceReadiness"]["discrepancy"]["affectedFiles"] == [
            f"../{os.path.basename(later)}/tables/late.csv"]
        # No archive of the damaged directory was made, by anyone: the two
        # that were there are the only ones, and neither carries the table
        # otherwise than as it was verified.
        assert sorted(archives._archives(pipeline)) == sorted(
            os.path.basename(one["bundlePath"]) for one in (first, corrected))
        assert set(_digests_of(pipeline, member).values()) <= {None, verified}
    # The account caught up with the record once the store could take it.
    assert _account(tmp_path, pipeline).bundle_sha256 == corrected["bundleSha256"]


def test_an_account_that_is_behind_an_archive_that_cannot_be_read_does_not_speak_for_it(
        tmp_path, monkeypatch):
    """The later archive is damaged, and the account is the earlier one's:
    nothing says what the later archive verified beyond it, so the
    directory as it is now is not packaged as the run."""
    jobs, pid, pipeline, later, table, first, corrected = (
        _a_late_table_the_store_never_heard_of(tmp_path, monkeypatch))
    with open(corrected["bundlePath"], "r+b") as handle:
        handle.truncate(60)
    with open(table, "w") as handle:
        handle.write(DAMAGED)
    before = sorted(archives._archives(pipeline))

    controller = _controller(tmp_path)
    answer = rule._client(monkeypatch, str(tmp_path), controller).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(pipeline)})
    assert answer.status_code == 409, answer.text
    controller.run_merge_pass()
    record = _controller(tmp_path).get(pid).result
    assert record["evidenceReadiness"]["state"] == "unconfirmed"
    assert "evidenceBundle" not in record
    assert sorted(archives._archives(pipeline)) == before


def test_an_answer_the_record_has_not_followed_yet_is_held_to_all_the_same(
        tmp_path, monkeypatch, capsys):
    """The other way round (a control): the account is AHEAD of the record,
    because the command published a new archive and the controller has not
    come to it. That account stands, and the archive it is of is not passed
    over for the record's older one."""
    jobs, pid, merged, pipeline, _whole, _made = rule._a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="whole")
    later = _later_of(merged)
    jobs._reconcile_shard_parents()
    first = dict(jobs.get(pid).result["evidenceBundle"])
    table = os.path.join(later, "tables", "late.csv")
    with open(table, "w") as handle:
        handle.write(LATE)
    code, out = rule._command(tmp_path, monkeypatch, capsys, pipeline)
    assert code == 0
    given = json.loads(out)
    assert _pair(given) != _pair(first)
    assert _pair(_controller(tmp_path).get(pid).result["evidenceBundle"]) == _pair(first)
    with open(table, "w") as handle:
        handle.write(DAMAGED)

    controller = _controller(tmp_path)
    controller.run_merge_pass()
    record = controller.get(pid).result
    assert _pair(record["evidenceBundle"]) == _pair(given)
    assert _pipeline_holds(tmp_path, record["evidenceBundle"], later)[
        "tables/late.csv"] == LATE.encode()
    assert len(archives._archives(pipeline)) == 2


def _a_job_that_ran_on(tmp_path, monkeypatch, *, rewrote):
    """A job whose evidence the controller decided (a corrected archive, and
    its account in the store) ran on: it wrote a later result, packaged
    itself again, and its own record file names that archive. The fold
    takes the reference, and the account is still the earlier archive's."""
    root, records, path, job_id, run, _first = ready._a_job_with_a_record_file(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    jobs.store.request_evidence_check(run)
    jobs._reconcile_shard_parents()
    decided = dict(jobs.get(job_id).result["evidenceBundle"])
    assert _account(tmp_path, run).bundle_sha256 == decided["bundleSha256"]
    with open(os.path.join(run, "added-later-still.json"), "w") as handle:
        handle.write('{"effect": 1}')
    if rewrote:
        with open(os.path.join(run, "added-later.json"), "w") as handle:
            handle.write('{"now": "finished"}')
    newest = bundles.package_evidence(run)
    with open(path) as handle:
        written = json.load(handle)
    written["result"]["evidenceBundle"] = newest
    with open(path, "w") as handle:
        json.dump(written, handle)
    jobs.reconcile(records)
    assert _pair(jobs.get(job_id).result["evidenceBundle"]) == _pair(newest)
    assert _account(tmp_path, run).bundle_sha256 == decided["bundleSha256"]
    return root, jobs, job_id, run, decided, newest


def test_a_file_only_the_archive_of_a_job_that_ran_on_holds_is_not_lost_with_it(
        tmp_path, monkeypatch):
    root, jobs, job_id, run, decided, newest = _a_job_that_ran_on(
        tmp_path, monkeypatch, rewrote=False)
    with open(os.path.join(run, "added-later-still.json"), "w") as handle:
        handle.write('{"effect": 555}')
    before = sorted(archives._archives(run))

    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(run)})
    assert answer.status_code == 200, answer.text
    assert _pair(answer.json()) == _pair(newest)
    assert answer.json()["discrepancy"]["affectedFiles"] == ["added-later-still.json"]
    jobs.run_merge_pass()
    again = _controller(tmp_path)
    again.run_merge_pass()
    record = again.get(job_id).result
    assert _pair(record["evidenceBundle"]) == _pair(newest)
    assert _run_holds(tmp_path, record["evidenceBundle"], run)[
        "added-later-still.json"] == b'{"effect": 1}'
    assert sorted(archives._archives(run)) == before


def test_the_archive_of_a_job_that_ran_on_is_not_given_up_for_an_earlier_one(
        tmp_path, monkeypatch):
    """The job rewrote a file its earlier archive holds. The run is what the
    job's own later archive says it is: that archive stays the evidence,
    and the earlier one is not gone back to for a file the job replaced."""
    root, jobs, job_id, run, decided, newest = _a_job_that_ran_on(
        tmp_path, monkeypatch, rewrote=True)
    before = sorted(archives._archives(run))

    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(run)})
    assert answer.status_code == 200, answer.text
    assert _pair(answer.json()) == _pair(newest)
    assert "discrepancy" not in answer.json()
    jobs.run_merge_pass()
    again = _controller(tmp_path)
    again.run_merge_pass()
    record = again.get(job_id).result
    assert _pair(record["evidenceBundle"]) == _pair(newest)
    assert "discrepancy" not in (record.get("evidenceReadiness") or {})
    held = _run_holds(tmp_path, record["evidenceBundle"], run)
    assert held["added-later.json"] == b'{"now": "finished"}'
    # A record never lists as superseded the archive it names.
    assert _pair(newest) not in [
        _pair(one) for one in record.get("supersededEvidenceBundles", [])]
    assert sorted(archives._archives(run)) == before
    assert _account(tmp_path, run).bundle_sha256 == newest["bundleSha256"]


# --- every path that names an archive leaves an account of it --------------------------------

def test_an_orphaned_pipeline_resumed_in_process_leaves_an_account_of_its_archive(
        tmp_path, monkeypatch):
    """A chain an earlier controller left between two stages is finished
    in process, and its archive is named on the job's record. That path
    published and named the archive itself, and kept no account of what
    it held: a file lost afterwards had nothing on record to be missed
    by, where the archive could not be read."""
    import test_pipeline_reconcile as orphaned
    from steerlab_server.experiment import tasks
    root = orphaned._workspace(tmp_path, monkeypatch)
    runs = os.path.join(root, "runs")
    stage_run = os.path.join(runs, "20260806T00-exp-chain-run")
    os.makedirs(stage_run, exist_ok=True)
    with open(os.path.join(stage_run, "report.json"), "w",
              encoding="utf-8") as handle:
        handle.write("{}")
    run_dir = orphaned._ledger(
        runs, "20260806T01-exp-chain-pipeline",
        stage_results={"run": {"status": "completed", "runDirectory": stage_run}})

    def finishes(name, root_arg=None, *args, pipeline_run_directory, **kwargs):
        path = os.path.join(pipeline_run_directory, "pipeline.json")
        with open(path, encoding="utf-8") as handle:
            ledger = json.load(handle)
        ledger["stageResults"]["analyze"] = {"status": "completed",
                                             "runDirectory": stage_run}
        ledger["disposition"] = "completed"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(ledger, handle)
        return pipeline_run_directory

    monkeypatch.setattr(tasks, "pipeline", finishes)
    manager = orphaned._manager(tmp_path, reconcile_pipelines=True)
    (job,) = [one for one in manager.list()
              if one.kind == "pipeline-orphan-reconcile"]
    job = orphaned._wait_for_terminal(manager, job.id)
    assert job.status == "succeeded", job.result
    named = job.result["evidenceBundle"]
    assert job.result["evidenceReadiness"]["state"] == "ready"
    account = manager.store.evidence_baseline(run_dir)
    assert account is not None, "no account of the archive this path named"
    assert _pair({"bundlePath": account.bundle_path,
                  "bundleSha256": account.bundle_sha256}) == _pair(named)
    assert f"runs/{os.path.basename(stage_run)}/report.json" in account.members
