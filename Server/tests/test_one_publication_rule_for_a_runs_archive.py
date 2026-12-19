"""One rule for publishing a run's archive, whoever asks.

Three callers make a run's evidence archive: the controller when a run
finishes, the repair when the archive on record no longer holds the run,
and a person or the app asking for one on demand. They used to differ. The
on-demand route and command wrote over the usual name, so a path a job's
record names with a digest came back with other bytes, and an import with
the recorded digest then failed. The repair recorded its new archive as
soon as the packager returned, so a pipeline whose ledger was gone,
truncated, or emptied got an archive of the pipeline directory alone,
called ``corrected``.

All three now publish one way. An archive that is there and verified
against the run is reused: nothing is written. Otherwise a candidate is
made in scratch, where no reader looks, and validated there: its own
statement of completeness, a usable ledger with every declared stage, the
run the record names, and every member against the files. Only then is it
given a name of its own in the run, by the step that never replaces a file.
A candidate that fails is discarded, the archive that was there stays, and
the record says the evidence is not ready and why.
"""
import errno
import io
import json
import os
import tarfile
import threading

import pytest

from steerlab_server.api import housekeeping
from steerlab_server.experiment import bundles, sharding

import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_a_superseded_archive_is_offered_nowhere as offered
import test_sharding as fanout
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    WEIGHTS, _controller, _lose, _tree)

SUFFIX = ".evidence-bundle.tar.gz"


def _pairs_hold(*references):
    """Every path still has the digest it was recorded with."""
    for reference in references:
        assert bundles.sha256_file(reference["bundlePath"]) == reference[
            "bundleSha256"], reference["bundlePath"]


def _client(monkeypatch, root, jobs):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from steerlab_server.api.app import app, state
    monkeypatch.setenv("STEERLAB_ROOT", root)
    monkeypatch.setattr(state, "_jobs", jobs)
    return TestClient(app)


def _command(tmp_path, monkeypatch, capsys, *words):
    """``steerlab-server bundle evidence <words>``: exit code and stdout."""
    from steerlab_server import cli
    monkeypatch.setenv("STEERLAB_JOBS_DB", str(tmp_path / "jobs.sqlite"))
    capsys.readouterr()
    code = cli.main(["bundle", "evidence", *words])
    return code, capsys.readouterr().out


# --- C3 A: a candidate is validated before its name can be found -------------------------

def _stale_pipeline(tmp_path, monkeypatch, *, later_stage=False):
    """A split pipeline as an earlier repair left it: the merged run
    without its weights, the pipeline's archive made of that, and the
    report then lost. ``later_stage``: the ledger also names a stage after
    the run, with a run directory of its own."""
    parent, merged, pipeline, whole = archives._run_only_pipeline(
        tmp_path, monkeypatch)
    later = None
    if later_stage:
        ledger_path = os.path.join(pipeline, "pipeline.json")
        with open(ledger_path, encoding="utf-8") as handle:
            ledger = json.load(handle)
        stamp = os.path.basename(merged).split("-exp-")[0]
        later = os.path.join(os.path.dirname(merged),
                             f"{stamp}-exp-pipewhole-analyze")
        os.makedirs(os.path.join(later, "tables"))
        for relative, text in (("report.json", '{"analysis": true}'),
                               ("tables/effects.csv", "condition,effect\na,1\n")):
            with open(os.path.join(later, relative), "w", encoding="utf-8") as handle:
                handle.write(text)
        said = ledger["stageResults"]["run"]["runDirectory"]
        ledger["stages"] = ["run", "analyze"]
        ledger["stageResults"]["analyze"] = {
            "status": "completed",
            "runDirectory": said.replace(os.path.basename(merged),
                                         os.path.basename(later))}
        with open(ledger_path, "w", encoding="utf-8") as handle:
            json.dump(ledger, handle, indent=2, sort_keys=True)
        # The record is one an earlier release left: that release kept no
        # account of what was verified, and the ledger written here is not
        # the one this controller saw when it made the fixture's pipeline.
        _controller(tmp_path).store.forget_evidence_baseline(pipeline)
    os.unlink(os.path.join(merged, WEIGHTS))
    earlier = dict(parent.result["evidenceBundle"])
    stale = bundles.package_evidence(pipeline, output_path=earlier["bundlePath"])
    parent.result = {**parent.result, "evidenceBundle": stale}
    _controller(tmp_path).store.update(parent)
    _lose(merged)
    return parent, merged, pipeline, whole, stale, later


def _damage(pipeline, how):
    path = os.path.join(pipeline, "pipeline.json")
    if how == "removed":
        os.unlink(path)
    elif how == "truncated":
        with open(path, "rb") as handle:
            whole = handle.read()
        with open(path, "wb") as handle:
            handle.write(whole[:len(whole) // 2])
    else:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{}")


@pytest.mark.parametrize("ledger", ["removed", "truncated", "emptied"])
def test_a_pipeline_whose_ledger_cannot_be_used_gets_no_corrected_archive(
        tmp_path, monkeypatch, ledger):
    parent, merged, pipeline, whole, stale, _later = _stale_pipeline(
        tmp_path, monkeypatch)
    before = archives._kept(stale["bundlePath"])
    _damage(pipeline, ledger)

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    after = jobs.get(parent.id)

    # The run itself is repaired, and how it ended stands.
    assert after.status == "succeeded"
    assert _tree(merged) == whole
    # No candidate was ever given a name in the run: the one archive there
    # is the old one, as it was.
    assert archives._archives(pipeline) == [os.path.basename(stale["bundlePath"])]
    assert archives._kept(stale["bundlePath"]) == before
    assert fanout._staging_entries(str(tmp_path)) == []
    # Nothing is called corrected, and nothing is offered as the evidence.
    checked = (after.result["mergeRepaired"].get("evidenceChecked") or {})
    assert checked.get("outcome") != "corrected"
    assert "evidenceBundle" not in after.result
    said = after.result["evidenceReadiness"]
    assert said["state"] == "incomplete"
    assert "pipeline.json" in said["affectedFiles"]
    assert said["runDirectory"] == pipeline
    [withheld] = said["withheld"]
    assert withheld["bundlePath"] == stale["bundlePath"]
    assert "resubmit" not in said["repair"]["message"].lower()
    assert any("ledger" in line and "left as it is" in line
               for line in after.all_logs())
    # Decided: a later start does not package it again.
    again = _controller(tmp_path)
    assert again._reconcile_shard_parents() == 0
    assert archives._archives(pipeline) == [os.path.basename(stale["bundlePath"])]


def test_an_intact_pipeline_with_later_stages_gets_a_corrected_archive_of_all_of_it(
        tmp_path, monkeypatch):
    parent, merged, pipeline, whole, stale, later = _stale_pipeline(
        tmp_path, monkeypatch, later_stage=True)
    before = archives._kept(stale["bundlePath"])

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    after = jobs.get(parent.id)

    assert after.result["mergeRepaired"]["evidenceChecked"]["outcome"] == "corrected"
    corrected = after.result["evidenceBundle"]
    assert corrected["bundlePath"] != stale["bundlePath"]
    assert after.result["evidenceReadiness"]["state"] == "ready"
    assert archives._kept(stale["bundlePath"]) == before
    runs = archives._pipeline_import(tmp_path, corrected, "read-apart")
    assert sorted(runs) == sorted(os.path.basename(one)
                                  for one in (merged, pipeline, later))
    assert runs[os.path.basename(merged)] == whole
    assert runs[os.path.basename(later)] == _tree(later)


def test_a_candidate_that_disagrees_with_the_run_is_never_published(
        tmp_path, monkeypatch):
    """Whatever the packager returns, the candidate is read back in scratch
    and held to the run: one that left a file out gets no name."""
    root, shards, parent_id, merged, whole, stale = archives._succeeded(
        tmp_path, monkeypatch, packaged_without=[WEIGHTS])
    _lose(merged)
    real = bundles.package_evidence

    def leaves_the_weights_out(directory, **kwargs):
        hidden = os.path.join(os.path.dirname(directory), "aside.safetensors")
        os.rename(os.path.join(directory, WEIGHTS), hidden)
        try:
            return real(directory, **kwargs)
        finally:
            os.rename(hidden, os.path.join(directory, WEIGHTS))
    monkeypatch.setattr(bundles, "package_evidence", leaves_the_weights_out)

    jobs = _controller(tmp_path)
    jobs._reconcile_shard_parents()
    parent = jobs.get(parent_id)
    assert archives._archives(merged) == [os.path.basename(stale["bundlePath"])]
    assert "evidenceBundle" not in parent.result
    said = parent.result["evidenceReadiness"]
    assert said["state"] != "ready" and WEIGHTS in said["affectedFiles"]


# --- C4: packaging on demand ---------------------------------------------------------------

def _asked_twice(ask, record, directory):
    """Two requests in a row answer the archive the record names, and
    write nothing."""
    before = archives._kept(record["bundlePath"])
    listed = archives._archives(directory)
    for _ in range(2):
        answer = ask()
        assert (answer["bundlePath"], answer["bundleSha256"]) == (
            record["bundlePath"], record["bundleSha256"])
        assert answer["reused"] is True
        assert answer["runID"] == os.path.basename(directory)
    assert archives._kept(record["bundlePath"]) == before
    assert archives._archives(directory) == listed


@pytest.mark.parametrize("by", ["http", "command"])
def test_asking_for_a_completed_pipelines_archive_twice_writes_nothing(
        tmp_path, monkeypatch, capsys, by):
    """The reviewed case: the same path came back with new bytes, and an
    import with the job's digest then failed."""
    parent, merged, pipeline, whole = archives._run_only_pipeline(
        tmp_path, monkeypatch)
    record = parent.result["evidenceBundle"]
    jobs = _controller(tmp_path)
    if by == "http":
        client = _client(monkeypatch, str(tmp_path), jobs)

        def ask():
            answer = client.post("/api/bundles/evidence", json={
                "runDirectory": os.path.basename(pipeline)})
            assert answer.status_code == 200, answer.text
            return answer.json()
    else:
        def ask():
            code, out = _command(tmp_path, monkeypatch, capsys, pipeline)
            assert code == 0, out
            return json.loads(out)
    _asked_twice(ask, record, pipeline)
    # The import the job's record promises still works.
    runs = archives._pipeline_import(tmp_path, record, "by-the-record")
    assert runs[os.path.basename(merged)] == whole
    assert jobs.get(parent.id).result["evidenceBundle"] == record


@pytest.mark.parametrize("by", ["http", "command"])
def test_asking_for_a_corrected_runs_archive_twice_writes_nothing(
        tmp_path, monkeypatch, capsys, by):
    """The command also rewrote the superseded archive after a repair."""
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    old = archives._kept(stale["bundlePath"])
    if by == "http":
        client = _client(monkeypatch, root, jobs)

        def ask():
            answer = client.post("/api/bundles/evidence", json={
                "runDirectory": os.path.basename(merged)})
            assert answer.status_code == 200, answer.text
            return answer.json()
    else:
        def ask():
            code, out = _command(tmp_path, monkeypatch, capsys, merged)
            assert code == 0, out
            return json.loads(out)
    _asked_twice(ask, corrected, merged)
    # Every original path and digest pair stays valid, the superseded too.
    assert archives._kept(stale["bundlePath"]) == old
    _pairs_hold(stale, corrected)
    assert archives._imported(tmp_path, corrected, os.path.basename(merged)) == whole


def test_a_run_that_changed_since_its_archive_gets_another_and_keeps_the_first(
        tmp_path, monkeypatch, capsys):
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    code, out = _command(tmp_path, monkeypatch, capsys, merged)
    first = json.loads(out)
    assert code == 0 and first["reused"] is False
    assert os.path.basename(first["bundlePath"]) == os.path.basename(merged) + SUFFIX
    with open(os.path.join(merged, "late.txt"), "w", encoding="utf-8") as handle:
        handle.write("late")

    code, out = _command(tmp_path, monkeypatch, capsys, merged)
    second = json.loads(out)
    assert code == 0 and second["reused"] is False
    assert second["bundlePath"] != first["bundlePath"]
    _pairs_hold(first, second)
    assert bundles.run_evidence_archive(os.listdir(merged)) == os.path.basename(
        second["bundlePath"])
    code, out = _command(tmp_path, monkeypatch, capsys, merged)
    third = json.loads(out)
    assert third["reused"] is True and third["bundlePath"] == second["bundlePath"]
    _pairs_hold(first, second)


def test_a_named_output_is_never_written_over(tmp_path, monkeypatch, capsys):
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    out_path = str(tmp_path / "mine.evidence-bundle.tar.gz")
    code, out = _command(tmp_path, monkeypatch, capsys, merged, "--out", out_path)
    assert code == 0
    made = json.loads(out)
    assert made["bundlePath"] == out_path
    _pairs_hold(made)
    code, out = _command(tmp_path, monkeypatch, capsys, merged, "--out", out_path)
    assert code != 0
    _pairs_hold(made)
    # Nothing was put in the run for it either.
    assert archives._archives(merged) == []


def test_two_requests_at_once_leave_every_answer_valid(tmp_path, monkeypatch):
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    client = _client(monkeypatch, root, _controller(tmp_path))
    together = threading.Barrier(2)
    real = bundles.package_evidence

    def held(directory, **kwargs):
        # Both packagers are inside at once, or the test fails: it does not
        # pass by one request finishing before the other began.
        together.wait(timeout=20)
        return real(directory, **kwargs)
    monkeypatch.setattr(bundles, "package_evidence", held)
    answers = []

    def ask():
        answers.append(client.post("/api/bundles/evidence", json={
            "runDirectory": os.path.basename(merged)}))
    askers = [threading.Thread(target=ask) for _ in range(2)]
    for asker in askers:
        asker.start()
    for asker in askers:
        asker.join(timeout=30)
    assert [answer.status_code for answer in answers] == [200, 200]
    receipts = [answer.json() for answer in answers]
    _pairs_hold(*receipts)
    # Each archive in the run is one an answer named, whole.
    assert set(archives._archives(merged)) == {
        os.path.basename(receipt["bundlePath"]) for receipt in receipts}
    for receipt in receipts:
        assert archives._imported(
            tmp_path, receipt, os.path.basename(merged),
            into="apart-" + os.path.basename(receipt["bundlePath"])[-30:-20]
            + str(receipts.index(receipt))) == whole


def test_a_write_that_fails_leaves_what_was_there(tmp_path, monkeypatch):
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    with open(os.path.join(merged, "late.txt"), "w", encoding="utf-8") as handle:
        handle.write("late")
    listed = archives._archives(merged)
    client = _client(monkeypatch, root, jobs)
    real = bundles.package_evidence

    def dies_part_way(directory, **kwargs):
        real(directory, **kwargs)
        with open(kwargs["output_path"], "r+b") as handle:
            handle.truncate(100)
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(bundles, "package_evidence", dies_part_way)
    answer = client.post("/api/bundles/evidence", json={
        "runDirectory": os.path.basename(merged)})
    assert answer.status_code >= 400
    assert archives._archives(merged) == listed
    _pairs_hold(stale, corrected)
    assert fanout._staging_entries(root) == []


# --- a person's repair, by the command the record names ------------------------------------

def test_packaging_after_the_ledger_is_put_back_brings_the_record_to_ready(
        tmp_path, monkeypatch, capsys):
    parent, merged, pipeline, whole, stale, _later = _stale_pipeline(
        tmp_path, monkeypatch)
    ledger_path = os.path.join(pipeline, "pipeline.json")
    with open(ledger_path, "rb") as handle:
        ledger = handle.read()
    _damage(pipeline, "truncated")
    jobs = _controller(tmp_path)
    jobs._reconcile_shard_parents()
    said = jobs.get(parent.id).result["evidenceReadiness"]
    assert said["state"] == "incomplete"
    command = said["repair"]["command"]
    assert command.startswith("steerlab-server bundle evidence ")

    # Asked for while the ledger is still unusable: refused, with the
    # record's own account, and nothing published.
    code, out = _command(tmp_path, monkeypatch, capsys, pipeline)
    assert code != 0
    assert json.loads(out)["evidenceReadiness"]["state"] == "incomplete"
    assert archives._archives(pipeline) == [os.path.basename(stale["bundlePath"])]

    with open(ledger_path, "wb") as handle:
        handle.write(ledger)
    code, out = _command(tmp_path, monkeypatch, capsys,
                         *command.split()[3:])
    made = json.loads(out)
    assert code == 0 and made["reused"] is False
    assert made["bundlePath"] != stale["bundlePath"]
    # The controller brings its record into line on its next pass.
    assert jobs._reconcile_shard_parents() == 1
    after = jobs.get(parent.id)
    assert after.result["evidenceReadiness"]["state"] == "ready"
    assert after.result["evidenceBundle"]["bundlePath"] == made["bundlePath"]
    assert after.result["evidenceBundle"]["bundleSha256"] == made["bundleSha256"]
    [superseded] = after.result["supersededEvidenceBundles"]
    assert superseded["bundlePath"] == stale["bundlePath"]
    _pairs_hold(stale, made)
    runs = archives._pipeline_import(tmp_path, made, "read-apart")
    assert runs[os.path.basename(merged)] == whole
    assert jobs._reconcile_shard_parents() == 0


def test_a_run_its_parts_contradict_is_packaged_only_as_it_stands_on_a_persons_word(
        tmp_path, monkeypatch, capsys):
    root, shards, parent_id, merged, whole, evidence = archives._succeeded(
        tmp_path, monkeypatch,
        repair_on_record={"added": ["report.json"], "repairedAt": 5.0})
    altered = repaired._alter(merged, WEIGHTS)
    jobs = _controller(tmp_path)
    jobs._reconcile_shard_parents()
    said = jobs.get(parent_id).result["evidenceReadiness"]
    assert said["state"] == "unconfirmed"

    # What the app's own import asks for, with no such word: refused.
    client = _client(monkeypatch, root, jobs)
    answer = client.post("/api/bundles/evidence", json={
        "runDirectory": os.path.basename(merged)})
    assert answer.status_code == 409
    assert answer.json()["evidenceReadiness"]["state"] == "unconfirmed"
    # A sentence for a reader that knows only ``detail``.
    assert isinstance(answer.json()["detail"], str)
    code, out = _command(tmp_path, monkeypatch, capsys, merged)
    assert code != 0
    assert archives._archives(merged) == [os.path.basename(evidence["bundlePath"])]
    assert jobs._reconcile_shard_parents() == 0
    assert "evidenceBundle" not in jobs.get(parent_id).result

    code, out = _command(tmp_path, monkeypatch, capsys,
                         *said["repair"]["command"].split()[3:])
    made = json.loads(out)
    assert code == 0, out
    assert jobs._reconcile_shard_parents() == 1
    after = jobs.get(parent_id)
    ready = after.result["evidenceReadiness"]
    assert ready["state"] == "ready" and ready["acceptedAsItStands"]
    assert after.result["evidenceBundle"]["bundlePath"] == made["bundlePath"]
    taken = archives._imported(tmp_path, made, os.path.basename(merged))
    assert taken[WEIGHTS] == altered
    _pairs_hold(evidence, made)


# --- what an independent review of this change found (2026-12-18) -----------------------

def test_a_split_run_altered_after_its_archive_gets_no_new_one_without_a_persons_word(
        tmp_path, monkeypatch, capsys):
    """The record names a verified archive of what the parts made. The run's
    weights then change on disk, and the app's import asks for an archive.
    It used to be given one of the altered run, and the record was brought
    into line with it as ready: the gate held only if the controller's own
    check saw the change first.

    Since a fourth review (2026-12-19, D1 to D3) the request is answered
    the verified archive itself, which is still the run's evidence, and is
    told what the directory no longer holds: an archive that verifies is
    not withheld because the directory beside it changed."""
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    [parent] = jobs.jobs_naming_run(merged)
    altered = repaired._alter(merged, WEIGHTS)
    before = archives._archives(merged)

    client = _client(monkeypatch, root, jobs)
    answer = client.post("/api/bundles/evidence", json={
        "runDirectory": os.path.basename(merged)})
    assert answer.status_code == 200, answer.json()
    given = answer.json()
    assert (given["bundlePath"], given["bundleSha256"], given["reused"]) == (
        corrected["bundlePath"], corrected["bundleSha256"], True)
    said = given["discrepancy"]
    assert WEIGHTS in said["affectedFiles"]
    assert said["repair"]["command"].endswith("--as-it-stands")
    assert "submit" not in said["repair"]["message"].lower()
    code, out = _command(tmp_path, monkeypatch, capsys, merged)
    assert code == 0 and json.loads(out)["bundleSha256"] == corrected["bundleSha256"]
    # Nothing was published, and the record still names what the parts made.
    assert archives._archives(merged) == before
    jobs._reconcile_shard_parents()
    record = jobs.get(parent.id).result
    assert record["evidenceReadiness"]["state"] == "ready"
    assert WEIGHTS in record["evidenceReadiness"]["discrepancy"]["affectedFiles"]
    assert record["evidenceBundle"]["bundlePath"] == corrected["bundlePath"]
    [listed] = [run for run in client.get("/api/runs").json()["runs"]
                if run["id"] == os.path.basename(merged)]
    assert listed["evidenceBundle"] == os.path.basename(corrected["bundlePath"])

    # On a person's word it is packaged as it stands, and the record says so.
    code, out = _command(tmp_path, monkeypatch, capsys,
                         *said["repair"]["command"].split()[3:])
    assert code == 0, out
    made = json.loads(out)
    assert jobs._reconcile_shard_parents() == 1
    record = jobs.get(parent.id).result
    assert record["evidenceBundle"]["bundlePath"] == made["bundlePath"]
    assert record["evidenceReadiness"]["acceptedAsItStands"]
    assert archives._imported(tmp_path, made, os.path.basename(merged))[
        WEIGHTS] == altered
    _pairs_hold(stale, corrected, made)


def test_the_packager_never_writes_over_a_complete_archive_under_its_own_name(
        tmp_path, monkeypatch):
    """A job's own packaging, with no path named: it used to open the
    run's first archive name for writing whatever was there, so an archive
    made earlier (on demand, of a parked run) lost its recorded digest."""
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    first = bundles.package_evidence(merged)
    with open(os.path.join(merged, "later-stage.json"), "w") as handle:
        handle.write("{}")
    second = bundles.package_evidence(merged)
    assert second["bundlePath"] != first["bundlePath"]
    _pairs_hold(first, second)
    from steerlab_server.experiment import evidence_archives
    assert evidence_archives.run_evidence_archive(os.listdir(merged)) == (
        os.path.basename(second["bundlePath"]))
    assert "later-stage.json" in archives._imported(
        tmp_path, second, os.path.basename(merged))


def test_a_run_that_is_not_ready_lists_none_of_its_archives(tmp_path, monkeypatch):
    """A run with an earlier, superseded archive whose evidence is then
    not ready: the listing used to take away only the archive the record
    withheld, and an app that takes the first archive it sees took the
    superseded one."""
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    [parent] = jobs.jobs_naming_run(merged)
    from steerlab_server.experiment import evidence_readiness
    result = dict(parent.result)
    evidence_readiness.set_not_ready(
        result, evidence_readiness.INCOMPLETE, merged, reason="For the test.",
        reasons=["for the test"], affected_files=[],
        repair={"action": "inspectFiles", "message": "See the files.",
                "command": None})
    parent.result = result
    jobs.store.update(parent)
    client = _client(monkeypatch, root, jobs)
    [listed] = [run for run in client.get("/api/runs").json()["runs"]
                if run["id"] == os.path.basename(merged)]
    assert listed["evidenceBundle"] is None
    assert not [name for name in listed["files"]
                if name.endswith(".evidence-bundle.tar.gz")]
    assert sorted(listed["withheldFiles"]) == sorted(
        os.path.basename(one["bundlePath"]) for one in (stale, corrected))


def _a_continuation_has_ended(tmp_path, monkeypatch, *, archive_made_without=(),
                              later_stage=None):
    """A split pipeline whose remaining stages have just succeeded: the
    record is still running and links the continuation, whose own record
    names the archive its job made of the pipeline. ``later_stage``: the
    pipeline has an analysis stage with a run of its own, and the archive
    was made ``"whole"`` (of all of it) or ``"early"`` (before the stage
    wrote its table)."""
    parent, merged, pipeline, whole = archives._run_only_pipeline(
        tmp_path, monkeypatch)
    made = dict(parent.result["evidenceBundle"])
    if later_stage:
        ledger_path = os.path.join(pipeline, "pipeline.json")
        with open(ledger_path, encoding="utf-8") as handle:
            ledger = json.load(handle)
        stamp = os.path.basename(merged).split("-exp-")[0]
        later = os.path.join(os.path.dirname(merged),
                             f"{stamp}-exp-pipewhole-analyze")
        os.makedirs(os.path.join(later, "tables"))
        with open(os.path.join(later, "report.json"), "w") as handle:
            handle.write('{"analysis": true}')
        said = ledger["stageResults"]["run"]["runDirectory"]
        ledger["stages"] = ["run", "analyze"]
        ledger["stageResults"]["analyze"] = {
            "status": "completed",
            "runDirectory": said.replace(os.path.basename(merged),
                                         os.path.basename(later))}
        with open(ledger_path, "w", encoding="utf-8") as handle:
            json.dump(ledger, handle, indent=2, sort_keys=True)
        table = os.path.join(later, "tables", "effects.csv")
        if later_stage == "whole":
            with open(table, "w") as handle:
                handle.write("condition,effect\na,1\n")
        made = bundles.package_evidence(pipeline, output_path=made["bundlePath"])
        if later_stage == "early":
            with open(table, "w") as handle:
                handle.write("condition,effect\na,1\n")
    if archive_made_without:
        kept = {}
        for relative in archive_made_without:
            with open(os.path.join(merged, relative), "rb") as handle:
                kept[relative] = handle.read()
            os.unlink(os.path.join(merged, relative))
        made = bundles.package_evidence(pipeline, output_path=made["bundlePath"])
        for relative, payload in kept.items():
            with open(os.path.join(merged, relative), "wb") as handle:
                handle.write(payload)
    jobs = _controller(tmp_path)
    continuation = jobs.record_external(
        "study-submit-bundle-continuation", status="succeeded",
        executor="slurm", executor_job_id="77",
        requested_resources={"parentJob": parent.id},
        result={"runDirectory": pipeline, "evidenceBundle": made})
    parent = jobs.get(parent.id)
    parent.status, parent.finished_at = "running", None
    parent.result = {key: value for key, value in parent.result.items()
                     if key not in ("evidenceBundle", "evidenceReadiness",
                                    "runDirectory")}
    parent.requested_resources = {**parent.requested_resources,
                                  "continuationJob": continuation.id}
    jobs.store.update(parent)
    return jobs, parent.id, merged, pipeline, whole, made


def test_a_continuations_archive_that_holds_the_pipeline_is_named_as_it_is(
        tmp_path, monkeypatch):
    jobs, parent_id, merged, pipeline, whole, made = _a_continuation_has_ended(
        tmp_path, monkeypatch)
    before = archives._kept(made["bundlePath"])
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)
    assert parent.status == "succeeded", parent.error
    assert parent.result["evidenceReadiness"]["state"] == "ready"
    named = parent.result["evidenceBundle"]
    assert (named["bundlePath"], named["bundleSha256"]) == (
        made["bundlePath"], made["bundleSha256"])
    # Held, not made again.
    assert archives._kept(made["bundlePath"]) == before
    assert archives._archives(pipeline) == [os.path.basename(made["bundlePath"])]


def test_a_continuations_archive_that_does_not_hold_the_merged_run_is_not_named(
        tmp_path, monkeypatch):
    """Only a replacement was held to the pipeline; the archive the
    continuation's own job made was taken as it came."""
    jobs, parent_id, merged, pipeline, whole, made = _a_continuation_has_ended(
        tmp_path, monkeypatch, archive_made_without=[WEIGHTS])
    before = archives._kept(made["bundlePath"])
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)
    assert parent.status == "succeeded", parent.error
    assert parent.result["evidenceReadiness"]["state"] == "ready"
    named = parent.result["evidenceBundle"]
    assert named["bundlePath"] != made["bundlePath"]
    assert [one["bundlePath"] for one in parent.result[
        "supersededEvidenceBundles"]] == [made["bundlePath"]]
    assert archives._kept(made["bundlePath"]) == before
    runs = archives._pipeline_import(tmp_path, named, "read-apart")
    assert runs[os.path.basename(merged)] == whole
    _pairs_hold(made, named)


# --- C7 a: scratch is nobody's evidence -----------------------------------------------------

def test_an_archive_being_made_is_not_listed_and_the_finished_one_is(
        tmp_path, monkeypatch):
    root, shards, parent_id, merged, whole, stale = archives._succeeded(
        tmp_path, monkeypatch, packaged_without=[WEIGHTS])
    _lose(merged)
    roots = offered._roots(root)
    real = bundles.package_evidence
    during = {}

    def looked_at_while_packaging(directory, **kwargs):
        receipt = real(directory, **kwargs)
        # The candidate is whole in scratch, and a scan runs now.
        assert sharding.MERGE_STAGING_DIRNAME in kwargs["output_path"]
        during["bundles"] = housekeeping.scan_evidence_bundles(roots=roots)
        during["superseded"] = housekeeping.scan_superseded_evidence_bundles(
            roots=roots)
        return receipt
    monkeypatch.setattr(bundles, "package_evidence", looked_at_while_packaging)

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    for listed in during.values():
        assert all(sharding.MERGE_STAGING_DIRNAME not in one["path"]
                   for one in listed), listed
    assert [one["path"] for one in during["bundles"]] == [
        os.path.realpath(stale["bundlePath"])]
    # After publication: the corrected one, in the run, with its job.
    corrected = jobs.get(parent_id).result["evidenceBundle"]
    [one] = housekeeping.scan_evidence_bundles(jobs=jobs, roots=roots)
    assert one["path"] == os.path.realpath(corrected["bundlePath"])
    assert one["jobId"] == parent_id


def test_scratch_is_not_counted_among_the_runs(tmp_path, monkeypatch):
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    roots = offered._roots(root)
    quiet = housekeeping.scan_evidence_bundles(roots=roots)
    scratch = os.path.join(root, "runs", sharding.MERGE_STAGING_DIRNAME,
                           "archive-x.abc")
    os.makedirs(scratch)
    with open(os.path.join(scratch, "x" + SUFFIX), "wb") as handle:
        handle.write(b"half an archive")
    assert housekeeping.scan_evidence_bundles(roots=roots) == quiet


# --- what a second review, of those fixes, found (2026-12-18) ---------------------------

def _holds_the_table(reference):
    _meta, carried = bundles.read_evidence_archive(reference["bundlePath"])
    return any(name.endswith("tables/effects.csv") for name in carried)


def test_a_pipeline_with_later_stages_names_its_continuations_own_archive(
        tmp_path, monkeypatch):
    """The ordinary case, which nothing showed: a pipeline with a stage
    after its run, whose job archived all of it, ends ready and names that
    archive."""
    jobs, parent_id, merged, pipeline, whole, made = _a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="whole")
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)
    assert parent.status == "succeeded", parent.error
    assert parent.result["evidenceReadiness"]["state"] == "ready"
    named = parent.result["evidenceBundle"]
    assert (named["bundlePath"], named["bundleSha256"]) == (
        made["bundlePath"], made["bundleSha256"])
    assert _holds_the_table(named)
    assert archives._archives(pipeline) == [os.path.basename(made["bundlePath"])]


def test_an_archive_the_first_check_rejected_is_not_kept_by_the_retry(
        tmp_path, monkeypatch):
    """The continuation's archive holds the merged run and not the later
    stage's table. The first check rejects it and cannot write another (no
    room). The retry used to compare the merged run alone, find it held,
    and name the rejected archive as ready."""
    jobs, parent_id, merged, pipeline, whole, made = _a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="early")
    real, failing = bundles.package_evidence, [True]

    def package(directory, **kwargs):
        if failing:
            failing.pop()
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(directory, **kwargs)
    monkeypatch.setattr(bundles, "package_evidence", package)
    jobs._reconcile_shard_parents()
    assert jobs.get(parent_id).result["evidenceReadiness"]["state"] == "retrying"

    jobs = _controller(tmp_path)
    jobs._reconcile_shard_parents()
    result = jobs.get(parent_id).result
    assert result["evidenceReadiness"]["state"] == "ready"
    assert result["evidenceBundle"]["bundlePath"] != made["bundlePath"]
    assert _holds_the_table(result["evidenceBundle"])


def test_the_record_names_the_archive_a_person_made_after_a_repair(
        tmp_path, monkeypatch, capsys):
    """The ledger is unusable when the chain ends. The archive its job
    made of the pipeline holds the ledger as it was, so it is the run's
    evidence, and the record says the directory no longer holds what it
    holds (it said incomplete, and named no archive, until a fourth
    review, 2026-12-19: an archive that verifies is not withheld because
    the directory beside it was damaged). A person puts the ledger back
    and packages the run, which makes a verified archive with the table
    that came late. The record used to go ready naming the older one
    beside it."""
    jobs, parent_id, merged, pipeline, whole, made = _a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="early")
    ledger_path = os.path.join(pipeline, "pipeline.json")
    with open(ledger_path, "rb") as handle:
        ledger = handle.read()
    _damage(pipeline, "truncated")
    jobs._reconcile_shard_parents()
    result = jobs.get(parent_id).result
    said = result["evidenceReadiness"]
    assert said["state"] == "ready"
    assert (result["evidenceBundle"]["bundlePath"],
            result["evidenceBundle"]["bundleSha256"]) == (
        made["bundlePath"], made["bundleSha256"])
    assert "pipeline.json" in said["discrepancy"]["affectedFiles"]
    assert archives._archives(pipeline) == [os.path.basename(made["bundlePath"])]
    with open(ledger_path, "wb") as handle:
        handle.write(ledger)
    code, out = _command(tmp_path, monkeypatch, capsys, pipeline)
    assert code == 0, out
    person = json.loads(out)
    jobs._reconcile_shard_parents()
    result = jobs.get(parent_id).result
    assert result["evidenceReadiness"]["state"] == "ready"
    assert result["evidenceBundle"]["bundlePath"] == person["bundlePath"]
    assert _holds_the_table(result["evidenceBundle"])


def test_a_damaged_archive_on_record_is_not_a_changed_run(tmp_path, monkeypatch):
    """The run is as its parts made it; the archive on its record is torn.
    Asking for the run's archive used to answer "unconfirmed, package it
    as it stands", which would have put a person's word on a run that
    never changed. It is simply made again."""
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    with open(corrected["bundlePath"], "rb") as handle:
        payload = handle.read()
    with open(corrected["bundlePath"], "wb") as handle:
        handle.write(payload[:len(payload) // 2])
    client = _client(monkeypatch, root, jobs)
    answer = client.post("/api/bundles/evidence", json={
        "runDirectory": os.path.basename(merged)})
    assert answer.status_code == 200, answer.json()
    made = answer.json()
    assert made["bundlePath"] != corrected["bundlePath"]
    assert archives._imported(tmp_path, made, os.path.basename(merged)) == whole
    [parent] = jobs.jobs_naming_run(merged)
    said = jobs.get(parent.id).result["evidenceReadiness"]
    assert said["state"] == "ready" and "acceptedAsItStands" not in said


def test_a_named_output_cannot_take_a_name_the_runs_evidence_is_found_by(
        tmp_path, monkeypatch):
    """An output path of the caller's own is nobody's evidence by name.
    One inside the run, named as the run's next archive, would be: the
    listings go by name. It is refused."""
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    repaired._alter(merged, WEIGHTS)
    run = os.path.basename(merged)
    before = archives._archives(merged)
    client = _client(monkeypatch, root, jobs)
    answer = client.post("/api/bundles/evidence", json={
        "runDirectory": run,
        "outputPath": f"{run}/{run}.repaired-7.evidence-bundle.tar.gz"})
    assert answer.status_code in (400, 409), answer.json()
    assert archives._archives(merged) == before
    [listed] = [one for one in client.get("/api/runs").json()["runs"]
                if one["id"] == run]
    assert listed["evidenceBundle"] == os.path.basename(corrected["bundlePath"])


def test_a_persons_word_stays_on_the_record_through_a_later_check(
        tmp_path, monkeypatch, capsys):
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    [parent] = jobs.jobs_naming_run(merged)
    repaired._alter(merged, WEIGHTS)
    code, out = _command(tmp_path, monkeypatch, capsys, merged, "--as-it-stands")
    assert code == 0, out
    jobs._reconcile_shard_parents()
    first = jobs.get(parent.id).result["evidenceReadiness"]
    assert first["acceptedAsItStands"] and first["correction"]
    jobs.store.request_evidence_check(merged)
    jobs._reconcile_shard_parents()
    said = jobs.get(parent.id).result["evidenceReadiness"]
    assert said["state"] == "ready"
    assert said["acceptedAsItStands"] == first["acceptedAsItStands"]
    assert said["correction"] == first["correction"]


# --- what a third review, of those fixes, found (2026-12-18) ----------------------------

def _listed(client, run):
    [one] = [one for one in client.get("/api/runs").json()["runs"]
             if one["id"] == run]
    return one


def _everything_offered(jobs, root):
    return sorted(os.path.basename(one["path"]) for one in
                  housekeeping.scan_evidence_bundles(
                      jobs=jobs, roots=offered._roots(root)))


@pytest.mark.parametrize("where", [
    "{run}/zz.repaired-9.evidence-bundle.tar.gz",
    "{run}/zz.evidence-bundle.tar.gz",
    "{run}.evidence-bundle.tar.gz",
    "copies/{run}.evidence-bundle.tar.gz",
    "copies/another.repaired-2.evidence-bundle.tar.gz",
])
def test_a_named_output_takes_no_evidence_name_where_a_listing_looks(
        tmp_path, monkeypatch, where):
    """The listings find evidence by name, anywhere under the runs
    directory, and the highest generation in a run directory whatever run
    its name gives. An output path of the caller's own that is such a name
    there would be offered as evidence without having passed the rule.
    Only a path named for the run itself, inside the run, used to be
    refused."""
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    run = os.path.basename(merged)
    client = _client(monkeypatch, root, jobs)
    before = (_everything_offered(jobs, root), _listed(client, run)["evidenceBundle"])
    assert before[1] == os.path.basename(corrected["bundlePath"])
    answer = client.post("/api/bundles/evidence", json={
        "runDirectory": run, "outputPath": where.format(run=run)})
    assert answer.status_code == 400, answer.json()
    assert "evidence" in answer.json()["detail"]
    assert not os.path.lexists(os.path.join(os.path.dirname(merged),
                                            where.format(run=run)))
    assert (_everything_offered(jobs, root),
            _listed(client, run)["evidenceBundle"]) == before


def test_a_named_output_is_refused_under_every_directory_the_listings_read(
        tmp_path, monkeypatch):
    """The directories the listings read are the caller's to name (the
    server's runs directory); the one the run is in is always among them."""
    from steerlab_server.experiment import evidence_publication
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    elsewhere = tmp_path / "also-listed"
    target = str(elsewhere / "deep" / "a-copy.evidence-bundle.tar.gz")
    with pytest.raises(bundles.BundleError, match="where the listings look"):
        evidence_publication.publish_at(merged, target,
                                        listed_under=[str(elsewhere)])
    assert not os.path.lexists(target)
    made = evidence_publication.publish_at(merged, target)
    assert made["bundlePath"] == target
    _pairs_hold(made)


def test_a_named_output_outside_the_runs_directory_is_made_and_is_nobodys_evidence(
        tmp_path, monkeypatch):
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    run = os.path.basename(merged)
    client = _client(monkeypatch, root, jobs)
    before = _everything_offered(jobs, root)
    listed = sorted(one["id"] for one in client.get("/api/runs").json()["runs"])
    target = str(tmp_path / "copies" / "a-copy.evidence-bundle.tar.gz")
    answer = client.post("/api/bundles/evidence", json={
        "runDirectory": run, "outputPath": target})
    assert answer.status_code == 200, answer.json()
    assert answer.json()["bundlePath"] == target and os.path.isfile(target)
    assert _everything_offered(jobs, root) == before
    assert _listed(client, run)["evidenceBundle"] == os.path.basename(
        corrected["bundlePath"])
    assert sorted(one["id"] for one in
                  client.get("/api/runs").json()["runs"]) == listed


def test_a_named_output_is_no_way_round_a_run_that_is_unconfirmed(
        tmp_path, monkeypatch, capsys):
    """A run whose record says unconfirmed is packaged on a person's word
    only. Naming an output path used to skip that: the path was packaged
    before any record was read."""
    root, shards, parent_id, merged, whole, evidence = archives._succeeded(
        tmp_path, monkeypatch,
        repair_on_record={"added": ["report.json"], "repairedAt": 5.0})
    repaired._alter(merged, WEIGHTS)
    jobs = _controller(tmp_path)
    jobs._reconcile_shard_parents()
    assert jobs.get(parent_id).result["evidenceReadiness"]["state"] == "unconfirmed"
    client = _client(monkeypatch, root, jobs)
    run = os.path.basename(merged)
    answer = client.post("/api/bundles/evidence", json={
        "runDirectory": run, "outputPath": "copies/a-copy.tar.gz"})
    assert answer.status_code == 409, answer.json()
    assert answer.json()["evidenceReadiness"]["state"] == "unconfirmed"
    out_path = str(tmp_path / "mine.tar.gz")
    code, out = _command(tmp_path, monkeypatch, capsys, merged, "--out", out_path)
    assert code == 65 and not os.path.lexists(out_path)
    assert _everything_offered(jobs, root) == []

    # On a person's word it is made, and it is still nobody's evidence:
    # the record is as it was.
    code, out = _command(tmp_path, monkeypatch, capsys, merged, "--out",
                         out_path, "--as-it-stands")
    assert code == 0, out
    assert os.path.isfile(out_path)
    assert jobs._reconcile_shard_parents() == 0
    assert jobs.get(parent_id).result["evidenceReadiness"]["state"] == "unconfirmed"


def _saying(tmp_path, archive, **changes):
    """``archive`` rewritten in place with its own document changed."""
    out = str(tmp_path / "document-changed.tar.gz")
    with tarfile.open(archive, "r:gz") as source, tarfile.open(out, "w:gz") as target:
        for member in source.getmembers():
            payload = source.extractfile(member).read()
            if member.name == "steerlab-evidence.json":
                document = json.loads(payload)
                document.update(changes)
                payload = json.dumps(document, indent=2, sort_keys=True).encode()
                member.size = len(payload)
            target.addfile(member, io.BytesIO(payload))
    os.replace(out, archive)
    return bundles.sha256_file(archive)


@pytest.mark.parametrize("shape", ["a plain split run", "a pipeline"])
def test_an_archive_that_calls_itself_incomplete_is_not_kept_as_ready(
        tmp_path, monkeypatch, shape):
    """The record names an archive whose own document says its evidence is
    incomplete, and every file it carries matches the run. The rule and a
    pipeline's check reject it; a plain split run's check compared the
    files alone, kept it, and wrote ready."""
    if shape == "a pipeline":
        parent, merged, packaged, whole = archives._run_only_pipeline(
            tmp_path, monkeypatch)
        parent_id, evidence = parent.id, dict(parent.result["evidenceBundle"])
    else:
        root, shards, parent_id, merged, whole, evidence = archives._succeeded(
            tmp_path, monkeypatch)
        packaged = merged
    digest = _saying(tmp_path, evidence["bundlePath"], evidenceComplete=False,
                     missingEvidence=["the judgments of a later stage"])
    jobs = _controller(tmp_path)
    parent = jobs.get(parent_id)
    result = dict(parent.result)
    result["evidenceBundle"] = {**result["evidenceBundle"], "bundleSha256": digest}
    result.pop("evidenceReadiness", None)
    parent.result = result
    jobs.store.update(parent)

    jobs.store.request_evidence_check(packaged)
    jobs._reconcile_shard_parents()
    after = jobs.get(parent_id).result
    assert after["evidenceReadiness"]["state"] == "ready"
    named = after["evidenceBundle"]
    assert named["bundlePath"] != evidence["bundlePath"]
    meta, _carried = bundles.read_evidence_archive(named["bundlePath"])
    assert meta.get("evidenceComplete") is not False and not meta.get("missingEvidence")
    assert [one["bundlePath"] for one in after["supersededEvidenceBundles"]] == [
        evidence["bundlePath"]]


def test_a_record_follows_a_later_archive_of_the_run_that_holds_it_too(
        tmp_path, monkeypatch):
    """The archive on the record holds the run, and so does a later one
    beside it (a job that packaged itself again). The listings go by name
    and offer the later one, so the record names it: one answer."""
    root, shards, parent_id, merged, whole, evidence = archives._succeeded(
        tmp_path, monkeypatch)
    later = bundles.package_evidence(merged)
    assert later["bundlePath"] != evidence["bundlePath"]
    jobs = _controller(tmp_path)
    jobs.store.request_evidence_check(merged)
    jobs._reconcile_shard_parents()
    after = jobs.get(parent_id).result
    assert after["evidenceReadiness"]["state"] == "ready"
    assert after["evidenceBundle"]["bundlePath"] == later["bundlePath"]
    assert [one["bundlePath"] for one in after["supersededEvidenceBundles"]] == [
        evidence["bundlePath"]]
    assert archives._archives(merged) == sorted(
        os.path.basename(one["bundlePath"]) for one in (evidence, later))
    _pairs_hold(evidence, later)


# --- what an independent review of the third review's fixes found (2026-12-18) ----------

def test_a_named_output_is_refused_however_the_runs_directory_is_spelled(
        tmp_path, monkeypatch):
    """On a filesystem that ignores case (the Mac's default), the runs
    directory under another spelling is the same directory. The refusal
    compared spellings, so such a path was written, listed, and offered."""
    from steerlab_server.experiment import evidence_publication
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    runs, run = os.path.dirname(merged), os.path.basename(merged)
    spelled = os.path.join(os.path.dirname(runs), os.path.basename(runs).upper())
    if not os.path.isdir(spelled) or not os.path.samefile(spelled, runs):
        pytest.skip("this filesystem tells the two spellings apart")
    client = _client(monkeypatch, root, jobs)
    before = _everything_offered(jobs, root)
    target = os.path.join(spelled, run, "zz.repaired-9.evidence-bundle.tar.gz")
    with pytest.raises(bundles.BundleError, match="where the listings look"):
        evidence_publication.publish_at(merged, target, listed_under=[runs])
    answer = client.post("/api/bundles/evidence", json={
        "runDirectory": run, "outputPath": target})
    assert answer.status_code == 400, answer.json()
    assert _everything_offered(jobs, root) == before
    assert _listed(client, run)["evidenceBundle"] == os.path.basename(
        corrected["bundlePath"])


def test_a_run_reached_through_a_link_takes_no_named_output_by_its_real_path(
        tmp_path, monkeypatch):
    from steerlab_server.experiment import evidence_publication
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    apart = tmp_path / "kept-elsewhere"
    apart.mkdir()
    moved = str(apart / "the-run-itself")
    os.rename(merged, moved)
    os.symlink(moved, merged)
    target = os.path.join(moved, "zz.repaired-3.evidence-bundle.tar.gz")
    with pytest.raises(bundles.BundleError):
        evidence_publication.publish_at(merged, target,
                                        listed_under=[os.path.dirname(merged)])
    assert not os.path.lexists(target)


def test_a_link_into_the_runs_directory_is_no_way_to_put_a_named_output_there(
        tmp_path, monkeypatch):
    """A path outside the runs directory whose folder is a link to a folder
    inside it lands inside it. The refusal walked the path as it was
    written, found no ancestor that was the runs directory, and wrote the
    file where housekeeping offers it (found on reading the fixes above)."""
    from steerlab_server.experiment import evidence_publication
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    runs, run = os.path.dirname(merged), os.path.basename(merged)
    copies = os.path.join(runs, "copies")
    os.mkdir(copies)
    outside = tmp_path / "somewhere-else"
    outside.mkdir()
    os.symlink(copies, str(outside / "a-link"))
    before = _everything_offered(jobs, root)
    for through in ("a-link", os.path.join("a-link", "deeper")):
        target = str(outside / through / f"{run}.evidence-bundle.tar.gz")
        with pytest.raises(bundles.BundleError, match="where the listings look"):
            evidence_publication.publish_at(merged, target, listed_under=[runs])
    assert os.listdir(copies) == []
    assert _everything_offered(jobs, root) == before
    # A link to the run itself, under any name: the file would be in the run.
    os.symlink(merged, str(outside / "the-run"))
    with pytest.raises(bundles.BundleError, match="inside the run"):
        evidence_publication.publish_at(
            merged, str(outside / "the-run" / "sub" / "a-copy.tar.gz"),
            listed_under=[runs])
    assert not os.path.lexists(os.path.join(merged, "sub"))


def test_a_named_output_is_never_put_inside_the_run_it_is_of(tmp_path, monkeypatch):
    """Whatever its ending: a file added to the run changes the run. The
    run's verified archive would no longer hold it, and the next request
    would publish another, with the copy inside."""
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    run = os.path.basename(merged)
    client = _client(monkeypatch, root, jobs)
    held = _tree(merged)
    answer = client.post("/api/bundles/evidence", json={
        "runDirectory": run, "outputPath": f"{run}/a-copy.tar.gz"})
    assert answer.status_code == 400, answer.json()
    assert "inside the run" in answer.json()["detail"]
    assert _tree(merged) == held
    again = client.post("/api/bundles/evidence", json={"runDirectory": run})
    assert again.status_code == 200 and again.json()["reused"] is True
    assert again.json()["bundlePath"] == corrected["bundlePath"]


# --- what a reading of those last fixes found (2026-12-19) ------------------------------

def test_nothing_a_caller_names_is_put_under_the_runs_directory(tmp_path, monkeypatch):
    """Everything under the runs directory is read as a run or as evidence.
    A named output in another run's folder changed that run (its next check
    published an archive holding the stray copy); one in a new folder made
    a folder the listing shows as a run, with the packager's scratch in it
    for good if the write was cut short."""
    from steerlab_server.experiment import evidence_publication
    jobs, root, merged, whole, stale, corrected = offered._corrected(
        tmp_path, monkeypatch)
    runs, run = os.path.dirname(merged), os.path.basename(merged)
    other = os.path.join(runs, "another-run")
    os.mkdir(other)
    client = _client(monkeypatch, root, jobs)
    listed = sorted(one["id"] for one in client.get("/api/runs").json()["runs"])
    for where in ("another-run/a-copy.tar.gz", "copies/a-copy.tar.gz",
                  "a-copy.tar.gz"):
        answer = client.post("/api/bundles/evidence", json={
            "runDirectory": run, "outputPath": where})
        assert answer.status_code == 400, (where, answer.json())
        assert "runs directory" in answer.json()["detail"]
        with pytest.raises(bundles.BundleError):
            evidence_publication.publish_at(
                merged, os.path.join(runs, where), listed_under=[runs])
    assert os.listdir(other) == [] and not os.path.lexists(
        os.path.join(runs, "copies"))
    assert sorted(one["id"] for one in
                  client.get("/api/runs").json()["runs"]) == listed


def test_a_named_output_goes_into_no_directory_the_archive_is_held_to(
        tmp_path, monkeypatch):
    """A pipeline's archive holds the pipeline's directory and every run
    its ledger names, which are beside it, and whatever its record says it
    must hold. A named output in any of them changes what the archive is
    of; only the pipeline's own directory was refused."""
    from steerlab_server.experiment import evidence_publication
    jobs, parent_id, merged, pipeline, whole, made = _a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="whole")
    jobs._reconcile_shard_parents()
    assert jobs.get(parent_id).result["evidenceReadiness"]["state"] == "ready"
    [later] = [os.path.join(os.path.dirname(merged), name)
               for name in os.listdir(os.path.dirname(merged))
               if name.endswith("-analyze")]
    held = {one: _tree(one) for one in (pipeline, merged, later)}
    # No listing is named here: it is the archive's own directories that refuse.
    for inside in (later, merged, os.path.join(later, "tables")):
        with pytest.raises(bundles.BundleError, match="inside"):
            evidence_publication.publish_at(
                pipeline, os.path.join(inside, "a-copy.tar.gz"))
    apart = tmp_path / "held-as-well"
    apart.mkdir()
    with pytest.raises(bundles.BundleError, match="inside"):
        evidence_publication.publish_at(
            pipeline, str(apart / "a-copy.tar.gz"), must_hold=[str(apart)])
    assert {one: _tree(one) for one in held} == held and os.listdir(apart) == []
    again, reused = evidence_publication.publish(
        pipeline, must_hold=[merged], must_be_complete=True)
    assert reused and again["bundlePath"] == made["bundlePath"]


def test_a_run_linked_into_the_runs_directory_takes_no_named_output_where_it_really_is(
        tmp_path, monkeypatch):
    """``runs/big-run`` is a link to a folder elsewhere, and is listed as a
    run. A named output put in that folder by its real path would be given
    as that run's evidence."""
    from steerlab_server.experiment import evidence_publication
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    runs = os.path.dirname(merged)
    elsewhere = tmp_path / "scratch" / "big-run"
    elsewhere.mkdir(parents=True)
    os.symlink(str(elsewhere), os.path.join(runs, "big-run"))
    name = os.path.basename(merged) + SUFFIX
    for target in (str(elsewhere / name), str(elsewhere / "deep" / name)):
        with pytest.raises(bundles.BundleError):
            evidence_publication.publish_at(merged, target, listed_under=[runs])
    assert os.listdir(elsewhere) == []


def test_the_receipt_names_the_path_that_was_written(tmp_path, monkeypatch):
    """``link/..`` is read by the filesystem as the folder above what the
    link points at, and by the packager as the folder the link is in. The
    file is written at the second; the receipt named the path as given,
    which the filesystem takes to the first."""
    from steerlab_server.experiment import evidence_publication
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    runs = os.path.dirname(merged)
    os.mkdir(os.path.join(runs, "copies"))
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(os.path.join(runs, "copies"), str(outside / "link"))
    there = sorted(os.listdir(runs))
    given = os.path.join(str(outside), "link", "..", "mine.evidence-bundle.tar.gz")
    made = evidence_publication.publish_at(merged, given, listed_under=[runs])
    assert made["bundlePath"] == str(outside / "mine.evidence-bundle.tar.gz")
    _pairs_hold(made)
    assert sorted(os.listdir(runs)) == there


def test_the_runs_directory_is_the_same_one_however_the_setting_spells_it(
        tmp_path, monkeypatch):
    """The setting can hold a variable or ``~``; the listings read the
    directory it comes to. And a runs directory that is not there yet has
    only its spelling, which is compared without regard to case."""
    from steerlab_server.experiment import evidence_publication
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    listed = tmp_path / "also-listed"
    listed.mkdir()
    monkeypatch.setenv("SL_TEST_PARENT_OF_THE_LISTED", str(tmp_path))
    spelled = os.path.join("$SL_TEST_PARENT_OF_THE_LISTED", "also-listed")
    with pytest.raises(bundles.BundleError):
        evidence_publication.publish_at(
            merged, str(listed / "a-copy.evidence-bundle.tar.gz"),
            listed_under=[spelled])
    to_come = str(tmp_path / "not-there-yet")
    with pytest.raises(bundles.BundleError):
        evidence_publication.publish_at(
            merged, str(tmp_path / "NOT-THERE-YET" / "a.evidence-bundle.tar.gz"),
            listed_under=[to_come])
    assert os.listdir(listed) == [] and not os.path.lexists(to_come)


def test_a_run_outside_the_runs_directory_does_not_make_its_folder_one(
        tmp_path, monkeypatch):
    """Where the caller names the directories the listings read, the folder
    a run happens to be in is not one of them: a run kept in a home folder
    used to refuse every evidence-named output anywhere under that folder."""
    from steerlab_server.experiment import evidence_publication
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    mine = str(home / "my-run")
    os.rename(merged, mine)
    target = str(home / "Desktop" / "a-copy.evidence-bundle.tar.gz")
    made = evidence_publication.publish_at(
        mine, target, listed_under=[os.path.dirname(merged)])
    assert made["bundlePath"] == target
    _pairs_hold(made)
    # Beside the run and named as its evidence, with no listing named: refused.
    with pytest.raises(bundles.BundleError, match="where the listings look"):
        evidence_publication.publish_at(
            mine, str(home / ("my-run" + SUFFIX)))
