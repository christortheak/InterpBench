"""A listing leads with the run's evidence, and one bad record does not take it down.

A third independent review of the listings (2026-12-19) found, by running:

* A failure's partial archive sorts before ``repaired-1``, so in a run
  whose first name was given up the listing led with the partial archive
  while naming the complete one as the evidence. A reader that takes the
  first archive in ``files`` took the failure's.
* With a record, housekeeping listed the partial archive as superseded;
  with none, as it always was. By the rule a partial archive is neither.
* Two succeeded records for one run: the later generation was taken also
  where its archive is gone, so nothing was offered although the other
  record's archive is on disk.
* One malformed succeeded record (a NUL in its run directory; a
  ``withheld`` that is no list) raised out of the run listing and out of
  the housekeeping scan.
* Each succeeded record cost two full path resolutions on every listing.
"""
import builtins
import os
import types

import pytest

from steerlab_server.api import housekeeping
from steerlab_server.experiment import catalog, evidence_archives

import test_a_superseded_archive_is_offered_nowhere as offered
import test_one_publication_rule_for_a_runs_archive as rule

S = ".evidence-bundle.tar.gz"


class _Jobs:
    def __init__(self, *records):
        self.records = list(records)

    def list(self, *args, **kwargs):
        return list(self.records)


def _job(identifier, status, result):
    return types.SimpleNamespace(id=identifier, status=status, result=result,
                                 kind="experiment", error=None)


def _run(root, run, names):
    directory = os.path.join(root, "runs", run)
    os.makedirs(directory, exist_ok=True)
    for name in [*names, "report.json"]:
        with open(os.path.join(directory, name.replace("R", run, 1)
                               if name.startswith("R") else name), "wb") as handle:
            handle.write(b"0123456789")
    return directory


def _naming(root, run, name, **more):
    return {"evidenceBundle": {
        "bundlePath": os.path.join(root, "runs", run, name.replace("R", run, 1)),
        "bundleSha256": "0" * 64},
        "runDirectory": os.path.join(root, "runs", run), **more}


def _views(monkeypatch, root, jobs, run):
    """What each listing says of one run, with the run's id written R."""
    def short(name):
        return None if name is None else name.replace(run, "R")
    answer = rule._client(monkeypatch, root, jobs).get("/api/runs")
    assert answer.status_code == 200, answer.text
    [one] = [listed for listed in answer.json()["runs"] if listed["id"] == run]
    roots = offered._roots(root)
    here = os.path.realpath(os.path.join(root, "runs", run))
    return {
        "evidence": short(one.get("evidenceBundle")),
        "files": [short(name) for name in one["files"] if S in name],
        "entries": [short(entry["name"]) for entry in one["fileEntries"]
                    if S in entry["name"]],
        "notThere": short(one.get("evidenceBundleNotThere")),
        "withheld": [short(name) for name in one.get("withheldFiles", [])],
        "bundles": sorted(short(os.path.basename(entry["path"])) for entry
                          in housekeeping.scan_evidence_bundles(jobs=jobs, roots=roots)
                          if os.path.dirname(entry["path"]) == here),
        "apart": {short(os.path.basename(entry["path"])): short(entry.get("supersededBy"))
                  for entry in housekeeping.scan_superseded_evidence_bundles(
                      jobs=jobs, roots=roots)
                  if os.path.dirname(entry["path"]) == here}}


# --- the first archive in a listing ----------------------------------------------------

@pytest.mark.parametrize("record", [False, True], ids=["no record", "a record"])
def test_a_failures_partial_archive_never_leads_the_listing(
        tmp_path, monkeypatch, record):
    """The run's first name was given up, so its one complete archive is
    ``repaired-1``, and an earlier failure left a partial archive."""
    root, run = str(tmp_path), "run-a"
    _run(root, run, ["R.partial" + S, "R.repaired-1" + S, "R" + S + ".withdrawn"])
    jobs = _Jobs(*([_job("j1", "succeeded", _naming(root, run, "R.repaired-1" + S))]
                   if record else []))
    [listed] = [one for one in catalog.list_runs(root) if one.id == run]
    archives = [name for name in listed.files if S in name]
    assert listed.evidenceBundle == f"{run}.repaired-1{S}"
    assert archives[0] == listed.evidenceBundle, archives
    assert [entry.name for entry in listed.fileEntries] == listed.files
    seen = _views(monkeypatch, root, jobs, run)
    assert seen["evidence"] == "R.repaired-1" + S
    assert seen["files"] == ["R.repaired-1" + S, "R.partial" + S]
    assert seen["entries"] == seen["files"]


def test_a_run_with_one_archive_is_listed_exactly_as_it_was(tmp_path, monkeypatch):
    root, run = str(tmp_path), "run-a"
    directory = _run(root, run, ["R" + S, "a.txt", "z.txt"])
    [listed] = [one for one in catalog.list_runs(root) if one.id == run]
    assert listed.files == sorted(os.listdir(directory))


# --- a partial archive is neither superseded nor does it supersede ----------------------

def test_a_partial_archive_is_listed_the_same_with_a_record_and_without(
        tmp_path, monkeypatch):
    root, run = str(tmp_path), "run-a"
    _run(root, run, ["R" + S, "R.repaired-1" + S, "R.partial" + S])
    named = _Jobs(_job("j1", "succeeded", _naming(root, run, "R.repaired-1" + S)))
    for jobs in (_Jobs(), named):
        seen = _views(monkeypatch, root, jobs, run)
        assert seen["bundles"] == ["R.partial" + S, "R.repaired-1" + S]
        assert seen["apart"] == {"R" + S: "R.repaired-1" + S}
        assert seen["evidence"] == "R.repaired-1" + S


def test_with_the_records_archive_gone_a_partial_archive_is_still_not_offered(
        tmp_path, monkeypatch):
    """What an earlier review fixed stays fixed: a reader that takes the
    first archive in ``files`` is shown none."""
    root, run = str(tmp_path), "run-a"
    _run(root, run, ["R" + S, "R.partial" + S])
    jobs = _Jobs(_job("j1", "succeeded", _naming(root, run, "R.repaired-1" + S)))
    seen = _views(monkeypatch, root, jobs, run)
    assert (seen["evidence"], seen["files"]) == (None, [])
    assert seen["notThere"] == "R.repaired-1" + S
    assert seen["withheld"] == ["R" + S, "R.partial" + S]


# --- two records for one run ------------------------------------------------------------

@pytest.mark.parametrize("order", ["the one that is there first",
                                   "the one that is gone first"])
def test_of_two_records_the_one_whose_archive_is_there_is_followed(
        tmp_path, monkeypatch, order):
    root, run = str(tmp_path), "run-a"
    _run(root, run, ["R" + S, "R.repaired-1" + S])
    there = _job("ja", "succeeded", _naming(root, run, "R" + S))
    gone = _job("jc", "succeeded", _naming(root, run, "R.repaired-2" + S))
    jobs = _Jobs(there, gone) if order.endswith("there first") else _Jobs(gone, there)
    seen = _views(monkeypatch, root, jobs, run)
    assert seen["evidence"] == "R" + S
    assert seen["files"][0] == "R" + S
    assert seen["notThere"] is None
    assert seen["apart"] == {"R.repaired-1" + S: "R" + S}
    # Two records whose archives are both there: the later one, as before.
    later = _job("jb", "succeeded", _naming(root, run, "R.repaired-1" + S))
    for both in (_Jobs(there, later), _Jobs(later, there)):
        assert _views(monkeypatch, root, both, run)["evidence"] == "R.repaired-1" + S


# --- one malformed record ---------------------------------------------------------------

MALFORMED = [
    None, [], "x", 5, {"evidenceBundle": 5},
    {"evidenceBundle": {"bundlePath": 5}},
    {"evidenceBundle": {"bundlePath": ["a"]}},
    {"evidenceBundle": {"bundlePath": "a\x00b"}},
    {"evidenceBundle": {"bundlePath": "/x/R/R" + S + "\x00"}},
    {"evidenceReadiness": {"state": "ready", "runDirectory": "a\x00"},
     "evidenceBundle": {"bundlePath": "/q/z" + S}},
    {"evidenceReadiness": {"state": "ready", "runDirectory": 7},
     "evidenceBundle": {"bundlePath": "/q/z" + S}},
    {"evidenceReadiness": {"state": "ready", "runDirectory": {"a": 1}},
     "evidenceBundle": {"bundlePath": {"b": 2}}},
    {"evidenceReadiness": {"state": "ready", "withheld": 5}},
    {"evidenceReadiness": {"withheld": 5}},
    {"evidenceReadiness": {"state": "ready", "withheld": "abc"}},
    {"evidenceReadiness": {"state": "unconfirmed", "runDirectory": "a\x00",
                           "withheld": [{"bundlePath": "b\x00"}]}},
    {"evidenceReadiness": "ready"}, {"evidenceReadiness": []},
    {"runResult": {"evidenceBundle": {"bundlePath": "\ud800"}}},
    {"evidenceBundle": {"bundlePath": "relative/R/R" + S}},
    {"evidenceBundle": {"bundlePath": "/"}}, {"evidenceBundle": {"bundlePath": S}},
    {"evidenceReadiness": {"state": "ready", "runDirectory": True},
     "evidenceBundle": {"bundlePath": True}},
]


@pytest.mark.parametrize("result", MALFORMED, ids=[
    repr(one)[:60].replace("\x00", "NUL") for one in MALFORMED])
def test_one_malformed_record_does_not_take_a_listing_down(
        tmp_path, monkeypatch, result):
    root, run = str(tmp_path), "run-a"
    _run(root, run, ["R" + S, "R.repaired-1" + S])
    good = _job("good", "succeeded", _naming(root, run, "R" + S))
    jobs = _Jobs(_job("bad", "succeeded", result), good)
    seen = _views(monkeypatch, root, jobs, run)
    # The other records are still followed.
    assert seen["evidence"] == "R" + S
    housekeeping.scan_withheld_evidence_bundles(jobs=jobs, roots=offered._roots(root))


# --- what following the records costs ----------------------------------------------------

def _lookups(monkeypatch, root, jobs):
    client = rule._client(monkeypatch, root, jobs)
    client.get("/api/runs")
    counts = {"lstat": 0, "open": 0}
    lstat, opened = os.lstat, builtins.open

    def counted_lstat(*args, **kwargs):
        counts["lstat"] += 1
        return lstat(*args, **kwargs)

    def counted_open(*args, **kwargs):
        counts["open"] += 1
        return opened(*args, **kwargs)
    with monkeypatch.context() as counting:
        counting.setattr(os, "lstat", counted_lstat)
        counting.setattr(builtins, "open", counted_open)
        assert client.get("/api/runs").status_code == 200
    return counts


def test_following_the_records_resolves_each_run_directory_once(tmp_path, monkeypatch):
    """Fifty runs. Whether one record names each run's archive or four
    do, the listing resolves each run directory once, and opens no file
    for it: no more than a listing with no records at all."""
    root = str(tmp_path)
    runs = [f"run-{index:03d}" for index in range(50)]
    for run in runs:
        _run(root, run, ["R" + S, "R.repaired-1" + S])

    def records(each):
        return _Jobs(*[_job(f"j{index}-{again}", "succeeded",
                            _naming(root, run, "R.repaired-1" + S))
                       for index, run in enumerate(runs) for again in range(each)])
    none = _lookups(monkeypatch, root, _Jobs())
    one = _lookups(monkeypatch, root, records(1))
    four = _lookups(monkeypatch, root, records(4))
    assert four == one, (one, four)
    # The listing resolves each run's directory anyway, and a record that
    # spells it the same way costs nothing more.
    assert one == none, (none, one)


@pytest.mark.parametrize("name", ["evidence.tar.gz", "report.json", "not-there.bin"])
def test_a_record_that_names_no_archive_of_the_run_hides_none_of_its_files(
        tmp_path, monkeypatch, name):
    """A record names, as the run's evidence, a file in the run whose
    name is no evidence archive's. Every file of the run was then listed
    as withheld, and the listing showed none (an independent review of
    this change, 2026-12-19)."""
    root, run = str(tmp_path), "run-a"
    directory = _run(root, run, ["a.txt", "generations.jsonl"])
    jobs = _Jobs(_job("j1", "succeeded", {
        "evidenceBundle": {"bundlePath": os.path.join(directory, name),
                           "bundleSha256": "0" * 64},
        "evidenceReadiness": {"state": "ready", "runDirectory": directory}}))

    def listing(with_jobs):
        answer = rule._client(monkeypatch, root, with_jobs).get("/api/runs")
        [one] = [listed for listed in answer.json()["runs"] if listed["id"] == run]
        return one
    plain, one = listing(_Jobs()), listing(jobs)
    assert one["files"] == plain["files"] == sorted(os.listdir(directory))
    assert [entry["name"] for entry in one["fileEntries"]] == one["files"]
    assert one.get("withheldFiles", []) == []
    # And it is not called an archive of the run that is not there.
    assert one.get("evidenceBundleNotThere") is None


def test_the_housekeeping_scan_resolves_each_run_directory_once(tmp_path, monkeypatch):
    """The same for the scan the housekeeping tick runs: four records for
    each run cost it no more path lookups than one."""
    root = str(tmp_path)
    runs = [f"run-{index:03d}" for index in range(30)]
    for run in runs:
        _run(root, run, ["R" + S, "R.repaired-1" + S])

    def lookups(each):
        jobs = _Jobs(*[_job(f"j{index}-{again}", "succeeded",
                            _naming(root, run, "R.repaired-1" + S))
                       for index, run in enumerate(runs) for again in range(each)])
        count = [0]
        lstat = os.lstat

        def counted(*args, **kwargs):
            count[0] += 1
            return lstat(*args, **kwargs)
        with monkeypatch.context() as counting:
            counting.setattr(os, "lstat", counted)
            housekeeping.scan_evidence_bundles(jobs=jobs, roots=offered._roots(root))
        return count[0]
    assert lookups(4) == lookups(1)


def test_one_malformed_record_does_not_stop_an_archive_being_asked_for(tmp_path):
    """A request for an archive of any run reads every succeeded record
    to find the ones that speak for the run. One whose run directory
    cannot be a path raised out of every such request."""
    from steerlab_server.api import jobs as controller
    root, run = str(tmp_path), "run-a"
    directory = _run(root, run, [])
    bad = types.SimpleNamespace(
        id="bad", status="succeeded", requested_resources={}, result={
            "evidenceReadiness": {"state": "ready", "runDirectory": "a\x00"},
            "evidenceBundle": {"bundlePath": "/q/z" + S}})
    assert controller.JobManager._speaks_for(bad, os.path.realpath(directory)) is False
    try:
        controller.package_evidence_on_demand(directory, [bad])
    except controller.EvidenceOnDemandRefused:
        pass                # a refusal is an answer; a ValueError was not


def test_a_malformed_record_of_a_failed_job_does_not_stop_the_look_for_doubted_ones():
    """The records of jobs that did not succeed are read for archives
    they name otherwise than the disk has them. One with a path that
    cannot be a path raised out of that reading, and with it out of
    every evidence check the controller made."""
    from steerlab_server.api import jobs as controller
    bad = types.SimpleNamespace(id="bad", status="failed", result={
        "evidenceBundle": {"bundlePath": "a\x00b" + S, "bundleSha256": "0" * 64}})
    assert controller.jobs_named_against_the_disk("/nowhere/run-a", [bad]) == []
