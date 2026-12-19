"""A repaired run's archive is the repaired run.

A split run's record names the archive a researcher downloads, and its
digest. A repair that put files back into the run left that reference as it
was whenever the record already had one: the run on the server was whole
again, and the archive it advertised was the one made while files were
missing. The import of that archive, with the digest the record gave, held
no weights.

A repair now compares the archive the record names with the run it has just
finished, member by member and hash by hash. One that holds the run is kept
and nothing is written. One that does not is never replaced: it stays where
it is, a corrected archive is published beside it under a name of its own,
and the record names the corrected one, with the superseded one listed. If a
corrected archive cannot be made, the record names no archive at all, and
says why under ``evidenceReadiness``
(``test_evidence_readiness_is_on_the_record``).

Runs that an earlier release repaired are checked once: a record that
carries a repair and no note of this check has its run completed from the
parts and its archive compared, whether or not the run has its report. The
note is on the record, so a controller that starts again does not check
again. The repair also goes on record before the report is added, so a
controller that stops after the report and before the archive is recorded
leaves a run the next one still checks.

A pipeline's archive holds its later stages too. Only the members that are
the merged run are compared, and the corrected archive is the whole
pipeline's.
"""
import os
import tarfile

import pytest

from steerlab_server.experiment import bundles, resume, sharding

import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_sharding as fanout
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    NAME, WEIGHTS, _Stopped, _controller, _lose, _tree, _without_archives)


def _archives(directory):
    return sorted(entry for entry in os.listdir(directory)
                  if entry.endswith(".evidence-bundle.tar.gz"))


def _succeeded(tmp_path, monkeypatch, *, packaged_without=(), repair_on_record=None):
    """A split run recorded succeeded, with the archive its record names.
    ``packaged_without`` are files the run lacked when that archive was
    made: they are still lacking. Returns the run as a merge wrote it
    (``whole``) and the archive's receipt."""
    root, shards, parent, merged, whole = repaired._fanned_out(
        tmp_path, monkeypatch, status="succeeded")
    for relative in packaged_without:
        os.unlink(os.path.join(merged, relative))
    evidence = bundles.package_evidence(merged)
    result = {**parent.result, "runDirectory": merged, "evidenceBundle": evidence}
    if repair_on_record is not None:
        result["mergeRepaired"] = {"runDirectory": merged, **repair_on_record}
    parent.result = result
    parent.finished_at = 1.0
    _controller(tmp_path).store.update(parent)
    return root, shards, parent.id, merged, whole, evidence


def _imported(tmp_path, evidence, run_id, into="read-apart"):
    """The run as the named archive alone gives it, with the digest the
    record gives: imported into a workspace that holds nothing else."""
    apart = tmp_path / into
    apart.mkdir()
    bundles.import_bundle(evidence["bundlePath"], target_root=str(apart),
                          expected_sha256=evidence["bundleSha256"])
    return _tree(str(apart / "runs" / run_id))


def _kept(path):
    return fanout._read(path), os.stat(path).st_mtime_ns


# --- an archive that holds the run ----------------------------------------------------

def test_an_archive_that_holds_the_repaired_run_is_kept(tmp_path, monkeypatch):
    root, shards, parent_id, merged, whole, evidence = _succeeded(
        tmp_path, monkeypatch)
    before = _kept(evidence["bundlePath"])
    _lose(merged)

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)

    assert parent.status == "succeeded"
    assert parent.result["mergeRepaired"]["added"] == ["report.json"]
    # The same reference, the same file, and no other archive beside it.
    assert parent.result["evidenceBundle"] == evidence
    assert _kept(evidence["bundlePath"]) == before
    assert _archives(merged) == [os.path.basename(evidence["bundlePath"])]
    checked = parent.result["mergeRepaired"]["evidenceChecked"]
    assert checked["outcome"] == "kept"
    assert "supersededEvidenceBundles" not in parent.result
    assert _imported(tmp_path, parent.result["evidenceBundle"],
                     os.path.basename(merged)) == whole
    again = _controller(tmp_path)
    assert again._reconcile_shard_parents() == 0


# --- an archive made while files were missing -----------------------------------------

def test_an_archive_made_while_files_were_missing_is_superseded_and_never_replaced(
        tmp_path, monkeypatch):
    """The reviewed case: an earlier repair gave the run its report and not
    its weights, and packaged it. The run then lost its report again. The
    repair puts both back; the archive the record names still has no
    weights."""
    root, shards, parent_id, merged, whole, stale = _succeeded(
        tmp_path, monkeypatch, packaged_without=[WEIGHTS])
    before = _kept(stale["bundlePath"])
    _lose(merged)

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)

    assert parent.status == "succeeded"
    assert parent.result["mergeRepaired"]["added"] == [WEIGHTS, "report.json"]
    assert _without_archives(_tree(merged)) == whole
    # The old archive is where it was, as it was.
    assert _kept(stale["bundlePath"]) == before
    # The record names another, with its own name and digest.
    corrected = parent.result["evidenceBundle"]
    assert corrected["bundlePath"] != stale["bundlePath"]
    assert corrected["bundleSha256"] != stale["bundleSha256"]
    assert os.path.dirname(corrected["bundlePath"]) == os.path.realpath(merged)
    assert corrected["bundlePath"].endswith(".evidence-bundle.tar.gz")
    assert corrected["bundleSha256"] == bundles.sha256_file(corrected["bundlePath"])
    assert _archives(merged) == sorted(
        os.path.basename(one["bundlePath"]) for one in (stale, corrected))
    [superseded] = parent.result["supersededEvidenceBundles"]
    # Where the correction is reported, the researcher is told how to check
    # it beside an import of the archive it replaced: the importer never
    # writes over a run, and a receipt is never rewritten.
    correction = parent.result["evidenceReadiness"]["correction"]
    assert correction["supersedes"] == [superseded["bundlePath"]]
    for words in ("new workspace", "remote import", "--sha256",
                  "data custody", "docs/EVIDENCE-CUSTODY.md",
                  "not imported over it"):
        assert words in correction["message"], correction["message"]
    assert any(correction["message"] in line for line in parent.all_logs())
    assert superseded["bundlePath"] == stale["bundlePath"]
    assert superseded["bundleSha256"] == stale["bundleSha256"]
    assert any(WEIGHTS in reason for reason in superseded["reasons"])
    assert parent.result["mergeRepaired"]["evidenceChecked"]["outcome"] == "corrected"
    assert any("superseded" in line and WEIGHTS in line
               for line in parent.all_logs())
    # A clean import of what the record names is what the parts rebuild.
    assert _imported(tmp_path, corrected, os.path.basename(merged)) == whole
    assert WEIGHTS not in _imported(tmp_path, stale, os.path.basename(merged),
                                    into="the-old-one")

    # Reopened: the same reference, and nothing made again.
    again = _controller(tmp_path)
    assert again._reconcile_shard_parents() == 0
    assert again.get(parent_id).result["evidenceBundle"]["bundlePath"] == corrected[
        "bundlePath"]
    assert len(_archives(merged)) == 2


def test_a_corrected_archive_that_cannot_be_made_is_said_on_the_record(
        tmp_path, monkeypatch):
    root, shards, parent_id, merged, whole, stale = _succeeded(
        tmp_path, monkeypatch, packaged_without=[WEIGHTS])
    before = _kept(stale["bundlePath"])
    _lose(merged)

    def cannot(*args, **kwargs):
        # The packager's own refusal: about the run's files, not the disk.
        raise bundles.BundleError("the run cannot be packaged as it is")
    jobs = _controller(tmp_path)
    with monkeypatch.context() as patched:
        patched.setattr(bundles, "package_evidence", cannot)
        assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)

    # The run is whole; its archive is not, and the record says so: it
    # names no archive, and the one it named is kept apart, as it was.
    assert parent.status == "succeeded"
    assert _without_archives(_tree(merged)) == whole
    assert "evidenceBundle" not in parent.result
    assert "evidenceIncomplete" not in parent.result
    assert _kept(stale["bundlePath"]) == before
    incomplete = parent.result["evidenceReadiness"]
    assert incomplete["state"] == "incomplete"
    [withheld] = incomplete["withheld"]
    assert withheld["bundlePath"] == stale["bundlePath"]
    assert any(WEIGHTS in reason for reason in incomplete["reasons"])
    assert incomplete["repair"]["command"] == (
        f"steerlab-server bundle evidence {merged}")
    assert parent.result["mergeRepaired"]["evidenceChecked"]["outcome"] == "incomplete"


# --- a run an earlier release repaired ------------------------------------------------

def test_a_run_an_earlier_repair_gave_only_its_report_is_checked_once(
        tmp_path, monkeypatch):
    """The run has its report, so nothing looked at it again: it is
    recorded succeeded and repaired, without its weights, and its archive
    has none either."""
    root, shards, parent_id, merged, whole, stale = _succeeded(
        tmp_path, monkeypatch, packaged_without=[WEIGHTS],
        repair_on_record={"added": ["report.json"], "repairedAt": 5.0})
    assert resume.is_complete(merged)

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)

    assert parent.status == "succeeded"
    assert _without_archives(_tree(merged)) == whole
    stamp = parent.result["mergeRepaired"]
    # The earlier repair's own note is kept, and this check is added to it.
    assert (stamp["added"], stamp["repairedAt"]) == (["report.json"], 5.0)
    assert stamp["evidenceChecked"]["added"] == [WEIGHTS]
    assert stamp["evidenceChecked"]["outcome"] == "corrected"
    corrected = parent.result["evidenceBundle"]
    assert corrected["bundlePath"] != stale["bundlePath"]
    assert _imported(tmp_path, corrected, os.path.basename(merged)) == whole

    # Once: a controller that starts again opens nothing and writes nothing.
    held = {relative: os.stat(os.path.join(merged, relative)).st_mtime_ns
            for relative in _tree(merged)}
    calls = []
    real = sharding.complete_merged_run
    monkeypatch.setattr(sharding, "complete_merged_run",
                        lambda *a, **k: calls.append(a) or real(*a, **k))
    again = _controller(tmp_path)
    assert again._reconcile_shard_parents() == 0
    assert again._reconcile_shard_parents() == 0
    assert calls == []
    assert {relative: os.stat(os.path.join(merged, relative)).st_mtime_ns
            for relative in _tree(merged)} == held


def test_a_run_with_its_report_and_no_repair_on_record_is_not_opened(
        tmp_path, monkeypatch):
    """The check is for runs a repair touched. A finished merge that no
    repair touched is left as it is, as before: every succeeded run is not
    rebuilt on every start."""
    root, shards, parent_id, merged, whole, evidence = _succeeded(
        tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(sharding, "complete_merged_run",
                        lambda *a, **k: calls.append(a) or [])

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 0
    assert calls == []
    assert jobs.get(parent_id).result["evidenceBundle"] == evidence
    assert "mergeRepaired" not in jobs.get(parent_id).result


def test_an_earlier_repair_whose_run_holds_other_bytes_is_said_and_not_failed(
        tmp_path, monkeypatch):
    """The run has been recorded succeeded since an earlier repair, and
    holds weights that are not what its parts rebuild. It is not rewritten,
    and a run that has been finished for months is not failed by a check:
    the record says its evidence could not be confirmed, and how to
    repair it."""
    root, shards, parent_id, merged, whole, evidence = _succeeded(
        tmp_path, monkeypatch,
        repair_on_record={"added": ["report.json"], "repairedAt": 5.0})
    altered = repaired._alter(merged, WEIGHTS)
    before = repaired._touched(merged)

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)

    assert parent.status == "succeeded" and parent.error is None
    assert repaired._touched(merged) == before
    assert fanout._read(os.path.join(merged, WEIGHTS)) == altered
    # No archive is offered for a run its parts contradict; the one the
    # record named is kept apart, as it was.
    assert "evidenceBundle" not in parent.result
    incomplete = parent.result["evidenceReadiness"]
    assert incomplete["state"] == "unconfirmed"
    assert [one["bundlePath"] for one in incomplete["withheld"]] == [
        evidence["bundlePath"]]
    assert any(f"'{WEIGHTS}'" in reason for reason in incomplete["reasons"])
    assert "merge" in incomplete["repair"]["message"]
    assert parent.result["mergeRepaired"]["evidenceChecked"]["outcome"] == "notConfirmed"
    # The archive was made before the weights were altered, and the record
    # says that too: it is compared whether or not the run is confirmed.
    assert any("the archive holds" in reason and WEIGHTS in reason
               and "other bytes" in reason for reason in incomplete["reasons"])
    again = _controller(tmp_path)
    assert again._reconcile_shard_parents() == 0


@pytest.mark.parametrize("gone", ["the parts", "a part's record"])
@pytest.mark.parametrize("archive", ["holds the run", "was made before a file"])
def test_an_earlier_repair_whose_parts_are_gone_still_has_its_archive_compared(
        tmp_path, monkeypatch, gone, archive):
    """The parts were purged from scratch, or a part's job record is lost:
    the run cannot be rebuilt, so it cannot be held to its parts. Its
    archive can still be held to the run, which needs only the two of them;
    the check used to be closed without that."""
    import shutil
    stale = archive == "was made before a file"
    root, shards, parent_id, merged, whole, evidence = _succeeded(
        tmp_path, monkeypatch, packaged_without=[WEIGHTS] if stale else (),
        repair_on_record={"added": ["report.json"], "repairedAt": 5.0})
    if stale:
        # The run has its weights; the archive the record names does not.
        with open(os.path.join(merged, WEIGHTS), "wb") as handle:
            handle.write(whole[WEIGHTS])
    before = _kept(evidence["bundlePath"])
    jobs = _controller(tmp_path)
    if gone == "the parts":
        for shard in shards:
            shutil.rmtree(shard)
    else:
        child = jobs.get(jobs.get(parent_id).requested_resources[
            "shardChildren"][0])
        with jobs.store._lock, jobs.store._connect() as conn:
            conn.execute("DELETE FROM jobs WHERE id = ?", (child.id,))
        jobs = _controller(tmp_path)

    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)

    assert parent.status == "succeeded" and parent.error is None
    checked = parent.result["mergeRepaired"]["evidenceChecked"]
    # The record says the run was not rebuilt, and why.
    assert checked["runNotRebuilt"]
    assert _kept(evidence["bundlePath"]) == before
    if stale:
        assert checked["outcome"] == "corrected"
        corrected = parent.result["evidenceBundle"]
        assert corrected["bundlePath"] != evidence["bundlePath"]
        assert _imported(tmp_path, corrected, os.path.basename(merged)) == whole
    else:
        assert checked["outcome"] == "kept"
        assert parent.result["evidenceBundle"] == evidence
        assert _archives(merged) == [os.path.basename(evidence["bundlePath"])]
    again = _controller(tmp_path)
    assert again._reconcile_shard_parents() == 0


# --- a controller that stops between the report and the record ------------------------

@pytest.mark.parametrize("stops", ["before the archive is made",
                                   "before the record is written"])
def test_a_controller_that_stops_after_the_report_leaves_a_run_that_is_still_checked(
        tmp_path, monkeypatch, stops):
    """The report is the last file a repair adds, and it marks the run
    finished. A controller that stopped right after it used to leave a run
    nothing would look at again, under the archive made before the
    repair."""
    root, shards, parent_id, merged, whole, stale = _succeeded(
        tmp_path, monkeypatch, packaged_without=[WEIGHTS])
    before = _kept(stale["bundlePath"])
    _lose(merged)

    jobs = _controller(tmp_path)
    with monkeypatch.context() as patched:
        if stops == "before the archive is made":
            def stopped(*args, **kwargs):
                raise _Stopped()
            patched.setattr(bundles, "package_evidence", stopped)
        else:
            real = jobs.store.update

            def update(job):
                if job.id == parent_id and "added" in (
                        (job.result or {}).get("mergeRepaired") or {}):
                    raise _Stopped()
                real(job)
            jobs.store.update = update
        with pytest.raises(_Stopped):
            jobs._reconcile_shard_parents()
    # The run is finished on disk, and the record still names the old archive.
    assert resume.is_complete(merged)
    stored = _controller(tmp_path).get(parent_id)
    assert stored.result["evidenceBundle"]["bundlePath"] == stale["bundlePath"]

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)

    assert parent.status == "succeeded"
    assert _kept(stale["bundlePath"]) == before
    corrected = parent.result["evidenceBundle"]
    assert corrected["bundlePath"] != stale["bundlePath"]
    assert _imported(tmp_path, corrected, os.path.basename(merged)) == whole
    # No archive is replaced, and none is made twice: a repair is recorded
    # finished before its archive is made, and an archive a stopped
    # controller published and never recorded is taken when it holds the
    # run (the one publication rule).
    made = _archives(merged)
    assert len(made) == len(set(made)) == 2
    again = _controller(tmp_path)
    assert again._reconcile_shard_parents() == 0


# --- a pipeline's archive -------------------------------------------------------------

def _run_only_pipeline(tmp_path, monkeypatch):
    """A split pipeline with nothing after its run stage: the merge makes
    its pipeline directory, packages it, and the split run succeeds. Its
    archive holds the pipeline directory and the merged run."""
    jobs, parent, _records = fanout._pipeline_parent_fixture(
        tmp_path, monkeypatch, "pipewhole", ["run"], package_evidence=True)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent.id)
    assert parent.status == "succeeded", (parent.status, parent.error)
    merged = parent.result["mergedRunDirectory"]
    pipeline = parent.result["runDirectory"]
    assert pipeline == parent.result["pipelineDirectory"] != merged
    return parent, merged, pipeline, _tree(merged)


def _pipeline_import(tmp_path, evidence, into):
    apart = tmp_path / into
    apart.mkdir()
    bundles.import_bundle(evidence["bundlePath"], target_root=str(apart),
                          expected_sha256=evidence["bundleSha256"])
    return {run: _tree(str(apart / "runs" / run))
            for run in sorted(os.listdir(apart / "runs"))}


def test_a_pipelines_archive_that_holds_the_repaired_run_is_kept(
        tmp_path, monkeypatch):
    parent, merged, pipeline, whole = _run_only_pipeline(tmp_path, monkeypatch)
    evidence = parent.result["evidenceBundle"]
    before = _kept(evidence["bundlePath"])
    _lose(merged)

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    after = jobs.get(parent.id)

    assert after.result["evidenceBundle"] == evidence
    assert _kept(evidence["bundlePath"]) == before
    assert after.result["mergeRepaired"]["evidenceChecked"]["outcome"] == "kept"
    assert _archives(pipeline) == [os.path.basename(evidence["bundlePath"])]


def test_a_pipelines_archive_made_while_the_run_lacked_files_is_superseded(
        tmp_path, monkeypatch):
    parent, merged, pipeline, whole = _run_only_pipeline(tmp_path, monkeypatch)
    # As an earlier repair left it: the run without its weights, and the
    # pipeline's archive made of that.
    os.unlink(os.path.join(merged, WEIGHTS))
    earlier = dict(parent.result["evidenceBundle"])
    stale = bundles.package_evidence(
        pipeline, output_path=earlier["bundlePath"])
    parent.result = {**parent.result, "evidenceBundle": stale}
    _controller(tmp_path).store.update(parent)
    before = _kept(stale["bundlePath"])
    _lose(merged)

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    after = jobs.get(parent.id)

    assert after.status == "succeeded"
    assert _tree(merged) == whole
    assert _kept(stale["bundlePath"]) == before
    corrected = after.result["evidenceBundle"]
    assert corrected["bundlePath"] != stale["bundlePath"]
    # The pipeline's archive, in the pipeline's directory: both of its runs.
    assert os.path.dirname(corrected["bundlePath"]) == os.path.realpath(pipeline)
    runs = _pipeline_import(tmp_path, corrected, "read-apart")
    assert sorted(runs) == sorted([os.path.basename(merged),
                                   os.path.basename(pipeline)])
    assert runs[os.path.basename(merged)] == whole
    assert "pipeline.json" in runs[os.path.basename(pipeline)]
    old = _pipeline_import(tmp_path, stale, "the-old-one")
    assert WEIGHTS not in old[os.path.basename(merged)]
    [superseded] = after.result["supersededEvidenceBundles"]
    assert superseded["bundlePath"] == stale["bundlePath"]


# --- the comparison itself ------------------------------------------------------------

def _repacked(tmp_path, archive, *, drop=(), change=(), add=()):
    """``archive`` with members left out, altered, or added, and its member
    list as the packager wrote it."""
    out = str(tmp_path / "repacked.evidence-bundle.tar.gz")
    with tarfile.open(archive, "r:gz") as source, tarfile.open(out, "w:gz") as target:
        for member in source.getmembers():
            if member.name in drop:
                continue
            payload = source.extractfile(member).read()
            if member.name in change:
                payload += b"\n"
                member.size = len(payload)
            import io
            target.addfile(member, io.BytesIO(payload))
        for name in add:
            import io
            info = tarfile.TarInfo(name)
            info.size = 1
            target.addfile(info, io.BytesIO(b"x"))
    return out


def test_the_comparison_names_what_an_archive_lacks_and_what_it_holds_differently(
        tmp_path, monkeypatch):
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    evidence = bundles.package_evidence(merged)
    run_id = os.path.basename(merged)
    held = bundles.evidence_archive_disagreements

    assert held(evidence["bundlePath"], merged,
                expected_sha256=evidence["bundleSha256"]) == []
    # Another digest than the record's: it is not the archive that was named.
    [said] = held(evidence["bundlePath"], merged, expected_sha256="0" * 64)
    assert "digest" in said
    # No file where the record names one.
    [said] = held(str(tmp_path / "gone.tar.gz"), merged)
    assert "cannot be read" in said

    # The run gains a file the archive was made without, and loses one.
    with open(os.path.join(merged, "late.txt"), "w") as handle:
        handle.write("late")
    os.unlink(os.path.join(merged, "advisories.txt"))
    said = held(evidence["bundlePath"], merged)
    assert any("late.txt" in line and "does not hold" in line for line in said)
    assert any("advisories.txt" in line and "the run does not" in line
               for line in said)
    os.unlink(os.path.join(merged, "late.txt"))
    with open(os.path.join(merged, "advisories.txt"), "wb") as handle:
        handle.write(whole["advisories.txt"])
    assert held(evidence["bundlePath"], merged) == []

    # The run's file changes after the archive was made.
    repaired._alter(merged, "substrate.json")
    said = held(evidence["bundlePath"], merged)
    assert len(said) == 1 and "substrate.json" in said[0] and "other bytes" in said[0]


def test_the_comparison_reads_the_archives_members_and_not_only_its_list(
        tmp_path, monkeypatch):
    """An archive whose list names a member it does not carry, or carries
    with other bytes, does not hold the run."""
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    evidence = bundles.package_evidence(merged)
    member = f"runs/{os.path.basename(merged)}/{WEIGHTS}"
    held = bundles.evidence_archive_disagreements

    without = _repacked(tmp_path, evidence["bundlePath"], drop=[member])
    said = held(without, merged)
    assert any(WEIGHTS in line for line in said), said
    os.unlink(without)
    altered = _repacked(tmp_path, evidence["bundlePath"], change=[member])
    said = held(altered, merged)
    assert any(WEIGHTS in line and "other bytes" in line for line in said), said
