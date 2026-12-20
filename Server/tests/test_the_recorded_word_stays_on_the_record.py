"""The record's own list of what its archive held stays on the record.

An archive put in place of the one a record names is held to the record's
receipt (``entries``). Once that replacement was withheld, the receipt
lived on only in the store's account: the pair the record named was moved
under ``withheld`` (and, later, ``unavailableEvidenceBundles``) with its
path and digest alone. Where the store could not keep its account, or lost
it, the next decision found no list to compare with and took the
replacement as the run's evidence, ready (an independent review,
2026-12-19, follow-up to E4).

The receipt now goes with the pair wherever the record moves it, and is
read from there. A receipt also always describes the digest beside it:
where a record is brought to other bytes at the same path, the list of the
earlier bytes goes with the earlier pair, and never stays beside the new
digest. A replacement that only holds more than the receipt lists is
taken, as a later archive that holds more is, and the record names what
it holds beyond the receipt. Where the bytes the record names are not
there to read at all, the run is never ready on an archive whose members
differ from the receipt without the record saying so.
"""
import json
import os
import shutil

import pytest

from steerlab_server.api import jobs as jobs_api
from steerlab_server.client import runner as runner_api
from steerlab_server.experiment import (bundles, evidence_decision,
                                        evidence_readiness)

import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_one_publication_rule_for_a_runs_archive as rule
import test_sharding as fanout
from test_a_replaced_archive_is_held_to_its_recorded_entries import (
    VARIANTS, _change, _imported, _pair, _repackaged_in_place)
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    WEIGHTS, _controller)
from test_the_parts_speak_only_for_what_they_prove import (
    TABLE, VERIFIED, _an_earlier_releases_split_run)

NOTES = ("discrepancy", "departsFromVerified", "replacementNotCompared",
         "gainedSinceRecorded")


def _no_store_writes(monkeypatch):
    """The store cannot keep an account of the run's evidence."""
    def refuse(self, *args, **kwargs):
        raise OSError("the store cannot be written")
    monkeypatch.setattr(jobs_api.DurableJobStore, "set_evidence_baseline", refuse)


def _members(reference):
    """The run's members the archive a reference names holds, by name."""
    archive = evidence_decision._Archive(str(reference["bundlePath"]))
    assert archive.error is None, archive.error
    return evidence_decision.run_members(archive.carried)


def _receipt(evidence):
    return evidence_decision.recorded_members(evidence)


def _never_silently_other(record, evidence):
    """The invariant: ready only on an archive that holds what the receipt
    lists, or with the record saying how it differs."""
    said = evidence_readiness.of(record)
    if said is None or said.get("state") != "ready":
        assert "evidenceBundle" not in record
        return said
    offered = record["evidenceBundle"]
    if _members(offered) != _receipt(evidence):
        assert any(said.get(note) for note in NOTES), said
    return said


# --- 1. the receipt goes with the pair, and is read from there ------------------------

@pytest.mark.parametrize("between", ["the store cannot be written",
                                     "the store's account is lost between passes"])
@pytest.mark.parametrize("how,what", VARIANTS)
def test_a_withheld_replacement_stays_withheld_without_the_store(
        tmp_path, monkeypatch, how, what, between):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    run = os.path.basename(merged)
    original = _imported(tmp_path, evidence, run)
    _change(merged, what, how)
    replaced = _repackaged_in_place(merged, evidence)
    if between == "the store cannot be written":
        _no_store_writes(monkeypatch)

    controller = _controller(tmp_path)
    rule._client(monkeypatch, root, controller).post(
        "/api/bundles/evidence", json={"runDirectory": run})
    controller.run_merge_pass()
    for _ in range(3):
        if between != "the store cannot be written":
            controller.store.forget_evidence_baseline(merged)
        assert controller.store.evidence_baseline(merged) is None
        controller = _controller(tmp_path)              # a restart
        controller._reconcile_shard_parents()
        controller.store.request_evidence_check(merged)
        controller.run_merge_pass()
        record = controller.get(pid).result
        said = _never_silently_other(record, evidence)
        assert said is not None
        offered = record.get("evidenceBundle")
        assert offered is None or _pair(offered) != _pair(replaced), said
        if (how, what) == ("deleted", WEIGHTS):
            # The parts put the weights back: the run as it was verified.
            assert said["state"] == "ready", said
            assert _imported(tmp_path, offered, run) == original
        else:
            assert said["state"] in ("incomplete", "unconfirmed"), said
            assert what.replace(os.sep, "/") in said["affectedFiles"], said
            # The receipt went with the pair it is the receipt of.
            [kept] = [one for one in said["withheld"]
                      if _pair(one) == _pair(evidence)]
            assert kept["entries"] == evidence["entries"]
            response = rule._client(monkeypatch, root, controller).post(
                "/api/bundles/evidence", json={"runDirectory": run})
            assert response.status_code == 409, response.text


def test_the_receipt_is_read_from_the_pair_the_record_lists_as_gone(tmp_path):
    """The live reference has no list, and the record lists the same pair
    with one: that list is the record's word on it."""
    entries = [{"path": "runs/r/a.json", "sha256": "1" * 64, "bytes": 1}]
    pair = {"bundlePath": "/x/r.evidence-bundle.tar.gz", "bundleSha256": "a" * 64}
    for where in ("withheld", evidence_readiness.UNAVAILABLE):
        result = {"evidenceBundle": dict(pair)}
        if where == "withheld":
            result["evidenceReadiness"] = {"state": "unconfirmed",
                                           "withheld": [{**pair, "entries": entries}]}
        else:
            result[where] = [{**pair, "entries": entries}]
        found = evidence_readiness.with_its_receipt(dict(pair), result)
        assert evidence_decision.recorded_members(found) == {"runs/r/a.json": "1" * 64}
        # A list of other bytes at the same path is never borrowed.
        other = {**pair, "bundleSha256": "b" * 64}
        assert evidence_readiness.with_its_receipt(dict(other), result) == other


def test_a_large_receipt_is_not_shipped_where_it_is_not_needed(tmp_path):
    entries = [{"path": f"runs/r/{n}.json", "sha256": "1" * 64, "bytes": 1}
               for n in range(5000)]
    said = {"state": "unconfirmed", "reason": "r", "checkedAt": 1.0,
            "repair": {"action": "a", "message": "m", "command": None},
            "withheld": [{"bundlePath": "/x/r.evidence-bundle.tar.gz",
                          "bundleSha256": "a" * 64, "entries": entries}]}
    listed = evidence_readiness.for_listing(said)
    assert "withheld" not in listed and "entries" not in json.dumps(listed)
    # The client's refusal names what is withheld, without its receipt.
    from steerlab_server import client_cli
    account = client_cli._evidence_not_ready(
        said, job_id="job-1", status="succeeded",
        fetch_command="steerlab runner evidence job-1")["facts"]["evidenceReadiness"]
    assert account["withheld"] == [{"bundlePath": "/x/r.evidence-bundle.tar.gz",
                                    "bundleSha256": "a" * 64}]
    # And the advisory a ready record gives lists the gone pairs alone.
    advisory = runner_api.evidence_advisory({"status": "succeeded", "result": {
        "evidenceBundle": {"bundlePath": "/x/r.repaired-1.evidence-bundle.tar.gz",
                           "bundleSha256": "c" * 64},
        "evidenceReadiness": {"state": "ready",
                              "bundlePath": "/x/r.repaired-1.evidence-bundle.tar.gz",
                              "bundleSha256": "c" * 64},
        evidence_readiness.UNAVAILABLE: [{"bundlePath": "/x/r.evidence-bundle.tar.gz",
                                          "bundleSha256": "a" * 64,
                                          "entries": entries}]}})
    assert "entries" not in json.dumps(advisory)


# --- 2. the recorded bytes are not there to read --------------------------------------

def evidence_readiness_suffix():
    from steerlab_server.experiment import evidence_archives
    return evidence_archives.SUFFIX


def _lose(evidence, how):
    if how == "missing":
        os.unlink(evidence["bundlePath"])
    else:
        with open(evidence["bundlePath"], "wb") as handle:
            handle.write(b"not an archive")


@pytest.mark.parametrize("decided_before", [False, True],
                         ids=["first decision", "decided before"])
@pytest.mark.parametrize("beside", ["holding the receipt", "of the run as changed"])
@pytest.mark.parametrize("how", ["missing", "unreadable"])
def test_recorded_bytes_that_are_not_there_never_bless_other_members(
        tmp_path, monkeypatch, how, beside, decided_before):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    run = os.path.basename(merged)
    if decided_before:
        controller = _controller(tmp_path)
        controller.store.request_evidence_check(merged)
        controller.run_merge_pass()
        assert controller.store.evidence_baseline(merged) is not None
    # The later archive is made first: while the recorded one is there, a
    # new one beside it takes a generation above it.
    if beside == "of the run as changed":
        _change(merged, TABLE, "changed")
        later = bundles.package_evidence(merged)["bundlePath"]
    else:
        later = os.path.join(merged, f"{run}.repaired-1{evidence_readiness_suffix()}")
        shutil.copyfile(evidence["bundlePath"], later)
    assert os.path.realpath(later) != os.path.realpath(evidence["bundlePath"])
    _lose(evidence, how)

    controller = _controller(tmp_path)
    controller._reconcile_shard_parents()
    controller.store.request_evidence_check(merged)
    controller.run_merge_pass()
    record = controller.get(pid).result
    said = _never_silently_other(record, evidence)
    assert said is not None
    if not decided_before:
        # Nothing but the record speaks for the run, and the bytes it
        # names cannot be read: the run is not confirmed, whatever the
        # later archive holds, and nothing is offered. (The receipt is not
        # taken as the word here: it is what the archive at the path held,
        # and that archive is not there to be the evidence.)
        assert said["state"] == "unconfirmed", said
        assert "cannot be consulted" in said["reason"]
        assert said["affectedFiles"] == []
    elif beside == "of the run as changed":
        # The account kept from the earlier decision is the word: the
        # directory and the later archive hold the changed table.
        assert said["state"] == "unconfirmed", said
        assert said["affectedFiles"] == [TABLE.replace(os.sep, "/")]
    else:
        # The later archive holds exactly what was verified.
        assert said["state"] == "ready", said
        for note in NOTES:
            assert note not in said, note
        assert os.path.realpath(record["evidenceBundle"]["bundlePath"]) == \
            os.path.realpath(later)
        assert _imported(tmp_path, record["evidenceBundle"], run)[TABLE] == VERIFIED


# --- 3. a replacement that only holds more --------------------------------------------

def test_a_replacement_that_only_gained_a_file_is_taken_and_says_so(
        tmp_path, monkeypatch):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    run = os.path.basename(merged)
    original = _imported(tmp_path, evidence, run)
    with open(os.path.join(merged, "added-later.json"), "w") as handle:
        handle.write('{"later": true}')
    replaced = _repackaged_in_place(merged, evidence)

    controller = _controller(tmp_path)
    answer = rule._client(monkeypatch, root, controller).post(
        "/api/bundles/evidence", json={"runDirectory": run})
    assert answer.status_code == 200, answer.text
    controller.run_merge_pass()
    for again in (controller, _controller(tmp_path)):
        again._reconcile_shard_parents()
        again.run_merge_pass()
        record = again.get(pid).result
        said = evidence_readiness.of(record)
        assert said["state"] == "ready", said
        assert _pair(record["evidenceBundle"]) == _pair(replaced)
        gained = said["gainedSinceRecorded"]
        assert gained["gained"] == ["added-later.json"] and gained["gainedCount"] == 1
        assert _pair(gained["recorded"]) == _pair(evidence)
        for note in ("discrepancy", "departsFromVerified", "replacementNotCompared"):
            assert note not in said, note
        fresh = _imported(tmp_path, record["evidenceBundle"], run)
        assert {name: data for name, data in fresh.items()
                if name != "added-later.json"} == original
        advisory = runner_api.evidence_advisory(
            {"status": "succeeded", "result": record})
        assert "gainedSinceRecorded" in advisory["kinds"]
        assert "added-later.json" in advisory["files"]
        assert any("added-later.json" in one for one in advisory["messages"])
    assert answer.json()["gainedSinceRecorded"]["gained"] == ["added-later.json"]


# --- 4. a receipt always describes the digest beside it -------------------------------

def test_bringing_a_record_to_the_disk_takes_the_old_receipt_off(tmp_path):
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    path = run / "r.partial.evidence-bundle.tar.gz"
    path.write_bytes(b"later bytes")
    entries = [{"path": "runs/r/a.json", "sha256": "1" * 64, "bytes": 1}]
    result = {"evidenceBundle": {"bundlePath": str(path), "bundleSha256": "a" * 64,
                                 "entries": entries}}
    assert evidence_readiness.bring_to_the_disk(
        result, within=str(run), digest_of=bundles.sha256_file)
    reference = result["evidenceBundle"]
    assert reference["bundleSha256"] == bundles.sha256_file(str(path))
    assert "entries" not in reference
    [gone] = result[evidence_readiness.UNAVAILABLE]
    assert gone["bundleSha256"] == "a" * 64 and gone["entries"] == entries


def test_a_fold_that_names_a_gone_pair_takes_the_old_receipt_off(tmp_path):
    path = tmp_path / "r.partial.evidence-bundle.tar.gz"
    path.write_bytes(b"later bytes")
    entries = [{"path": "runs/r/a.json", "sha256": "1" * 64, "bytes": 1}]
    gone = {"bundlePath": str(path), "bundleSha256": "a" * 64, "since": 1.0,
            "why": "w"}
    before = {evidence_readiness.UNAVAILABLE: [gone]}
    after = {"evidenceBundle": {"bundlePath": str(path), "bundleSha256": "a" * 64,
                                "entries": entries}}
    evidence_readiness.carry_through_fold(before, after)
    reference = after["evidenceBundle"]
    assert reference["bundleSha256"] == bundles.sha256_file(str(path))
    assert "entries" not in reference
    [kept] = after[evidence_readiness.UNAVAILABLE]
    assert kept["entries"] == entries
