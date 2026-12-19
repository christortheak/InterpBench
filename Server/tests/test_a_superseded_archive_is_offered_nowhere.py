"""A superseded archive is offered nowhere.

A repair that finds a run's archive stale leaves it where it is and
publishes a corrected one beside it, as
``<run>.repaired-<n>.evidence-bundle.tar.gz``. The run's record names the
corrected one. Two listings did not read the record: the listing of a
server run's files, from which the app took the first archive by name (the
superseded one sorts first), and the housekeeping list of archives, which
offered both, the corrected one as a run called ``<run>.repaired-1``.

Which of a run's archives is its evidence is one rule, stated in
``bundles`` (``run_evidence_archive``): the complete archive of the highest
generation. The engine's two listings follow it, so an app that knows
nothing of corrected archives is given the right one too: the housekeeping
list offers only a run's evidence, under the run's own id, and lists what
it supersedes apart; a run's file listing names its evidence
(``evidenceBundle``) and puts it before the archives it supersedes.

Every way a clean workspace can come by the run then imports the corrected
archive, and the run lands as ``<run>``.
"""
import json
import os

import pytest

from steerlab_server.api import housekeeping
from steerlab_server.experiment import bundles, catalog, sharding

import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_a_repaired_runs_archive_is_the_repaired_run as archives
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    WEIGHTS, _controller, _lose, _tree)

CASES = os.path.join(
    os.path.dirname(__file__), "..", "..", "Tests", "ExperimentKitTests",
    "Fixtures", "evidence-archives", "which-archive-is-a-runs-evidence.json")
SUFFIX = ".evidence-bundle.tar.gz"


def _cases():
    with open(CASES, encoding="utf-8") as handle:
        return json.load(handle)


# --- the rule ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", _cases()["names"], ids=lambda case: case["name"])
def test_what_an_archives_name_says(case):
    said = bundles.evidence_archive_name(case["name"])
    if case["runId"] is None:
        assert said is None
    else:
        assert said == {key: case[key]
                        for key in ("runId", "partial", "generation")}


@pytest.mark.parametrize("case", _cases()["directories"],
                         ids=lambda case: case["case"])
def test_which_of_a_runs_archives_is_its_evidence(case):
    assert bundles.run_evidence_archive(case["files"]) == case["evidence"]
    assert bundles.run_evidence_archive(reversed(case["files"])) == case["evidence"]
    assert bundles.superseded_evidence_archives(case["files"]) == case["superseded"]


# --- a repaired run, as each listing gives it -------------------------------------------

def _corrected(tmp_path, monkeypatch):
    """A split run whose archive was made without its weights, repaired:
    the stale archive, the corrected one, and the record that names it."""
    root, shards, parent_id, merged, whole, stale = archives._succeeded(
        tmp_path, monkeypatch, packaged_without=[WEIGHTS])
    _lose(merged)
    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    corrected = jobs.get(parent_id).result["evidenceBundle"]
    assert corrected["bundlePath"] != stale["bundlePath"]
    return jobs, root, merged, whole, stale, corrected


def _clean_import(tmp_path, archive, into):
    """What a workspace that holds nothing gets from ``archive``: the runs
    it lands, by name."""
    apart = tmp_path / into
    apart.mkdir()
    bundles.import_bundle(archive, target_root=str(apart))
    return {run: _tree(str(apart / "runs" / run))
            for run in sorted(os.listdir(apart / "runs"))}


def _roots(root):
    return housekeeping.StorageRoots(
        **{**{name: os.path.join(root, name)
              for name in housekeeping.StorageRoots.__dataclass_fields__},
           "runs": os.path.join(root, "runs")})


def test_the_job_record_names_the_corrected_archive(tmp_path, monkeypatch):
    jobs, root, merged, whole, stale, corrected = _corrected(tmp_path, monkeypatch)
    run = os.path.basename(merged)
    assert _clean_import(tmp_path, corrected["bundlePath"], "by-record") == {
        run: whole}


def test_a_server_runs_listing_names_the_corrected_archive(tmp_path, monkeypatch):
    jobs, root, merged, whole, stale, corrected = _corrected(tmp_path, monkeypatch)
    run = os.path.basename(merged)
    [listed] = [one for one in catalog.list_runs(root) if one.id == run]

    # The engine says which archive is the run's evidence.
    assert listed.evidenceBundle == os.path.basename(corrected["bundlePath"])
    # An app that takes the first archive in the listing, as the released
    # one does, takes that one too: it is listed before what it supersedes.
    in_listing = [name for name in listed.files if name.endswith(SUFFIX)]
    assert in_listing == [os.path.basename(corrected["bundlePath"]),
                          os.path.basename(stale["bundlePath"])]
    assert [entry.name for entry in listed.fileEntries] == listed.files
    # Nothing is hidden, and everything else is in order as it was.
    assert sorted(listed.files) == sorted(os.listdir(merged))
    rest = [name for name in listed.files if not name.endswith(SUFFIX)]
    assert rest == sorted(rest)
    assert _clean_import(tmp_path, os.path.join(listed.path, in_listing[0]),
                         "by-listing") == {run: whole}


def test_a_run_with_one_archive_is_listed_as_before(tmp_path, monkeypatch):
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    [before] = [one for one in catalog.list_runs(root)
                if one.id == os.path.basename(merged)]
    assert before.evidenceBundle is None
    evidence = bundles.package_evidence(merged)
    [listed] = [one for one in catalog.list_runs(root)
                if one.id == os.path.basename(merged)]
    assert listed.evidenceBundle == os.path.basename(evidence["bundlePath"])
    assert listed.files == sorted(listed.files)


def test_the_housekeeping_list_offers_only_the_corrected_archive(
        tmp_path, monkeypatch):
    jobs, root, merged, whole, stale, corrected = _corrected(tmp_path, monkeypatch)
    run = os.path.basename(merged)
    offered = [one for one in housekeeping.scan_evidence_bundles(
        jobs=jobs, roots=_roots(root))
        if os.path.dirname(one["path"]) == os.path.realpath(merged)]

    # One archive for the run, under the run's own id: never "<run>.repaired-1".
    [one] = offered
    assert one["path"] == os.path.realpath(corrected["bundlePath"])
    assert one["runId"] == run
    assert _clean_import(tmp_path, one["path"], "by-housekeeping") == {run: whole}
    # The superseded one is not offered. It is accounted for apart, and is
    # on disk as it was.
    apart = housekeeping.scan_superseded_evidence_bundles(roots=_roots(root))
    [old] = [entry for entry in apart
             if os.path.dirname(entry["path"]) == os.path.realpath(merged)]
    assert old["path"] == os.path.realpath(stale["bundlePath"])
    assert old["runId"] == run
    assert old["supersededBy"] == os.path.basename(corrected["bundlePath"])
    assert bundles.sha256_file(stale["bundlePath"]) == stale["bundleSha256"]


def test_a_superseded_archive_names_its_own_runs_evidence(tmp_path):
    """A folder may hold the archives of more than one run. What superseded
    an archive is the later archive of the SAME run, never the folder's
    evidence by name, which may be another run's."""
    folder = tmp_path / "runs" / "kept-together"
    folder.mkdir(parents=True)
    for name in (f"a{SUFFIX}", f"a.repaired-1{SUFFIX}",
                 f"b{SUFFIX}", f"b.repaired-3{SUFFIX}"):
        (folder / name).write_bytes(name.encode())
    apart = {os.path.basename(entry["path"]): entry["supersededBy"]
             for entry in housekeeping.scan_superseded_evidence_bundles(
                 roots=_roots(str(tmp_path)))}
    assert apart == {f"a{SUFFIX}": f"a.repaired-1{SUFFIX}",
                     f"b{SUFFIX}": f"b.repaired-3{SUFFIX}"}


def test_a_partial_archive_is_listed_as_it_was(tmp_path, monkeypatch):
    """A failure's partial archive is its own kind: listed as before, with
    the name the app already reads."""
    root, shards, merged, whole = repaired._merged_study(tmp_path, monkeypatch)
    run = os.path.basename(merged)
    partial = os.path.join(merged, f"{run}.partial{SUFFIX}")
    with open(partial, "wb") as handle:
        handle.write(b"partial")
    [one] = housekeeping.scan_evidence_bundles(roots=_roots(root))
    assert one["path"] == os.path.realpath(partial)
    assert one["runId"] == f"{run}.partial"
    assert housekeeping.scan_superseded_evidence_bundles(roots=_roots(root)) == []


# --- a corrected archive is always the newest -------------------------------------------

def test_a_corrected_archive_takes_a_generation_above_every_one_there(
        tmp_path, monkeypatch):
    """The rule reads generations, so a new archive never takes a number
    below one that is there: not the first free one, where an earlier
    corrected archive was removed."""
    jobs, root, merged, whole, stale, corrected = _corrected(tmp_path, monkeypatch)
    run = os.path.basename(merged)
    assert os.path.basename(corrected["bundlePath"]) == f"{run}.repaired-1{SUFFIX}"
    # A later generation that does not hold the run (the stale archive's
    # bytes under a later name), so another one has to be made.
    later = os.path.join(merged, f"{run}.repaired-4{SUFFIX}")
    os.link(stale["bundlePath"], later)
    os.unlink(corrected["bundlePath"])

    made = jobs._publish_archive_of_its_own(merged)
    assert os.path.basename(made["bundlePath"]) == f"{run}.repaired-5{SUFFIX}"
    assert bundles.run_evidence_archive(os.listdir(merged)) == os.path.basename(
        made["bundlePath"])


def test_an_archive_that_takes_long_to_make_is_not_swept_from_under_its_maker(
        tmp_path, monkeypatch):
    """A corrected archive is made in the scratch folder that merges sweep
    by age. Its maker keeps its own scratch fresh for as long as it works,
    so another merge's sweep does not take it mid-way."""
    import time
    root, shards, parent_id, merged, whole, stale = archives._succeeded(
        tmp_path, monkeypatch, packaged_without=[WEIGHTS])
    _lose(merged)
    monkeypatch.setattr(sharding, "STAGING_KEPT_FRESH_EVERY_SECONDS", 0.02)
    real = bundles.package_evidence
    swept = []

    def slow(directory, **kwargs):
        scratch = os.path.dirname(kwargs["output_path"])
        long_ago = time.time() - 2 * sharding.STALE_STAGING_AGE_SECONDS
        os.utime(scratch, (long_ago, long_ago))
        deadline = time.time() + 5
        while (time.time() < deadline
               and time.time() - os.stat(scratch).st_mtime
               > sharding.STALE_STAGING_AGE_SECONDS):
            time.sleep(0.01)
        # Another merge sweeps while this archive is being made.
        swept.extend(sharding.sweep_stale_merge_staging(root))
        return real(directory, **kwargs)
    monkeypatch.setattr(bundles, "package_evidence", slow)

    jobs = _controller(tmp_path)
    assert jobs._reconcile_shard_parents() == 1
    parent = jobs.get(parent_id)
    assert swept == []
    assert parent.result["mergeRepaired"]["evidenceChecked"]["outcome"] == "corrected"
    assert "evidenceIncomplete" not in parent.result
