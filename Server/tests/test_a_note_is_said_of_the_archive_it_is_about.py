"""A note on a run's record is said of the archive it is about, on every
route, and the bytes at a recorded path are read whatever they are.

A second independent review (2026-12-19) of the evidence settlement found:

1. A pipeline whose stage directory was gone or emptied called its own
   sound receipt list "files of a run that this archive is not of": the
   runs an archive may hold were taken from the files on disk at that
   moment. A replacement with changed weights then went ready.
2. ``gainedSinceRecorded`` and ``replacementNotCompared`` were put on a
   record whose evidence was a NEW archive published from the directory,
   saying the archive at the path "was taken", and the note on the
   answer and on the record differed by which route decided first.
3. A replacement whose compressed body was corrupt raised ``zlib.error``
   through every reader: a request answered 500, and the controller called
   the record one that names no archive, for good.
4. The engine does write both notes on one record (an archive taken
   uncompared, then a later one that held more than ITS list), and the
   sentences then lost one archive's loss and said what was not true.
5. ``gainedSinceRecorded`` vanished when the archive was packed again, and
   ``replacementNotCompared`` did not.
6. ``--as-it-stands`` on a ready run that carried a note recorded nothing.
7. A partial list's sentence said more than is known, and a discrepancy
   said the server's copy changed when it was the archive that changed.
8. The client's safe-print set lacked U+061C and passed a lone surrogate,
   and de-duplicating the archives a record keeps as history was quadratic.
"""
from __future__ import annotations

import json
import os
import shutil
import time
import zlib

import pytest

from steerlab_server.client import runner as runner_api
from steerlab_server.experiment import (bundles, evidence_decision,
                                        evidence_publication, evidence_readiness)

import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_one_publication_rule_for_a_runs_archive as rule
from test_a_repaired_merge_holds_everything_a_merge_writes import WEIGHTS, _controller
from test_the_parts_speak_only_for_what_they_prove import (
    CHANGED, TABLE, VERIFIED, _an_earlier_releases_split_run)
from test_the_recorded_bytes_are_settled_on_every_path import (
    LATE, _by_request, _edit_entries, _imported, _recompress, _repackage, _write)
from test_what_a_record_says_of_its_evidence_comes_home_with_it import _record

NOTES = ("discrepancy", "departsFromVerified", "replacementNotCompared",
         "gainedSinceRecorded", "acceptedAsItStands")
HISTORY = ("replacementNotCompared", "gainedSinceRecorded")


def _check(tmp_path, packaged, *, reconcile=True):
    controller = _controller(tmp_path)
    controller.store.request_evidence_check(packaged)
    if reconcile:
        controller._reconcile_shard_parents()
    controller.run_merge_pass()
    return _controller(tmp_path)


def _said(tmp_path, pid):
    record = _controller(tmp_path).get(pid).result
    return record, evidence_readiness.of(record) or {}


def _notes(said: dict) -> set:
    return {note for note in NOTES if said.get(note)}


def _words(pair: dict) -> str:
    return pair["bundleSha256"][:12]


# --- 1. a pipeline's list is read by what the job is -------------------------------------

def _a_pipeline_that_lost_a_stage(tmp_path, monkeypatch, how, gone):
    parent, merged, pipeline, _whole = archives._run_only_pipeline(tmp_path, monkeypatch)
    evidence = parent.result["evidenceBundle"]
    assert evidence.get("entries"), "the pipeline's record carries its list"
    _controller(tmp_path).store.forget_evidence_baseline(pipeline)
    if how == "recompressed":
        _recompress(tmp_path, evidence["bundlePath"])
    else:
        _write(merged, WEIGHTS, b"other weights")
        os.unlink(evidence["bundlePath"])
        bundles.package_evidence(pipeline, output_path=evidence["bundlePath"])
    if gone == "stage directory moved away":
        shutil.move(merged, str(tmp_path / "moved-away"))
    else:
        for directory, _dirs, files in os.walk(merged):
            for name in files:
                if not name.endswith(".tar.gz"):
                    os.unlink(os.path.join(directory, name))
    return parent, merged, pipeline, evidence


@pytest.mark.parametrize("gone", ["stage files deleted", "stage directory moved away"])
@pytest.mark.parametrize("how", ["recompressed", "weights changed"])
def test_a_pipeline_that_lost_a_stage_is_held_to_its_own_list(
        tmp_path, monkeypatch, how, gone):
    parent, merged, pipeline, evidence = _a_pipeline_that_lost_a_stage(
        tmp_path, monkeypatch, how, gone)
    stage = os.path.basename(merged)
    found = evidence_decision.survey(pipeline, baseline=None, named=evidence)
    # The list is read by what the job is: never called another run's.
    assert found.uncompared is None, found.uncompared
    members, why = evidence_decision.receipt_list(
        evidence, os.path.basename(pipeline), runs=evidence_decision.runs_of_the_job(
            os.path.realpath(pipeline), os.path.basename(pipeline), archive=found.theirs))
    assert why is None and any(f"runs/{stage}/" in one for one in members)
    direct = evidence_decision.decide(found, must_hold=[merged], must_be_complete=True)
    _check(tmp_path, pipeline)
    record, said = _said(tmp_path, parent.id)
    state = said.get("state") or evidence_readiness.READY
    # The two routes agree.
    assert state == direct.state, (state, direct.state, said.get("reasons"))
    assert not said.get("replacementNotCompared")
    if how == "weights changed":
        assert state != evidence_readiness.READY
        assert "evidenceBundle" not in record
        assert f"../{stage}/{WEIGHTS}" in said["affectedFiles"], said["affectedFiles"]
    else:
        assert state == evidence_readiness.READY
        assert said.get("discrepancy"), said
        assert record["evidenceBundle"]["bundlePath"] == evidence["bundlePath"]


@pytest.mark.parametrize("shape", ["a split run", "a pipeline"])
def test_a_list_pasted_from_another_job_is_still_unusable(tmp_path, monkeypatch, shape):
    if shape == "a pipeline":
        parent, merged, packaged, evidence = (*archives._run_only_pipeline(
            tmp_path, monkeypatch)[:3], None)
        pid = parent.id
        evidence = parent.result["evidenceBundle"]
        _controller(tmp_path).store.forget_evidence_baseline(packaged)
    else:
        _root, pid, packaged, evidence = _an_earlier_releases_split_run(
            tmp_path, monkeypatch, with_a_table=True)
    _recompress(tmp_path, evidence["bundlePath"])

    def pasted(entries):
        for entry in entries:
            if entry["path"].startswith("runs/"):
                _runs, _run, rest = entry["path"].split("/", 2)
                entry["path"] = f"runs/20250101T000000000-exp-another-run/{rest}"
        return entries
    _edit_entries(tmp_path, pid, pasted)
    _check(tmp_path, packaged)
    _record_now, said = _said(tmp_path, pid)
    note = said.get("replacementNotCompared")
    assert note and note["listUnusable"] == (
        "the record's list names files of a run that this archive is not of"), said


# --- 2. a note is of the archive that IS the evidence ---------------------------------------

def _account_then_late_only_in_the_archive(tmp_path, monkeypatch):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    _check(tmp_path, merged)                       # an account of the intact archive
    _write(merged, LATE, b"late\n")
    _repackage(merged, evidence)
    os.unlink(os.path.join(merged, LATE))          # only the archive holds it
    return root, pid, merged, evidence


def _account_then_partial_list_archive_only(tmp_path, monkeypatch):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    _check(tmp_path, merged)
    _edit_entries(tmp_path, pid, lambda entries: [
        one for one in entries if not one["path"].endswith("effects.csv")])
    _write(merged, TABLE, CHANGED)
    _repackage(merged, evidence)
    _write(merged, TABLE, VERIFIED)                # only the archive was swapped
    return root, pid, merged, evidence


ROUTES = {"the controller alone": ["check"],
          "a request, then the controller": ["request", "check"],
          "the controller, then a request": ["check", "request"]}


@pytest.mark.parametrize("route", list(ROUTES))
@pytest.mark.parametrize("setup", [_account_then_late_only_in_the_archive,
                                   _account_then_partial_list_archive_only],
                         ids=["gained only in the archive", "partial list, archive only"])
def test_a_note_is_never_put_on_another_archive(tmp_path, monkeypatch, setup, route):
    root, pid, merged, evidence = setup(tmp_path, monkeypatch)
    answers = []
    for step in ROUTES[route]:
        if step == "request":
            answers.append(_by_request(tmp_path, monkeypatch, root, merged))
        else:
            _check(tmp_path, merged)
    _check(tmp_path, merged)
    record, said = _said(tmp_path, pid)
    assert said["state"] == evidence_readiness.READY
    # A new archive was published from the directory: the replacement at
    # the recorded path was never taken, and nothing says it was.
    assert record["evidenceBundle"]["bundlePath"] != evidence["bundlePath"]
    assert not any(said.get(note) for note in HISTORY), said
    answers.append(_by_request(tmp_path, monkeypatch, root, merged))
    for answer in answers:
        assert answer.status_code == 200, answer.text
        assert not any(answer.json().get(note) for note in HISTORY), answer.json()


# --- 3. bytes that cannot be read, for any reason a reader raises ---------------------------

def _corrupt(path) -> bytes:
    """The archive with one byte flipped so that its compressed body raises
    ``zlib.error`` when it is read."""
    data = open(path, "rb").read()
    for offset in range(20, len(data) - 8):
        flipped = bytearray(data)
        flipped[offset] ^= 0x5A
        with open(path, "wb") as handle:
            handle.write(bytes(flipped))
        try:
            bundles.read_evidence_archive(path)
        except zlib.error:
            return bytes(flipped)
        except Exception:  # noqa: BLE001 - another fault: keep looking
            continue
    pytest.skip("no single-byte flip gives a corrupt compressed body")


def test_every_flip_and_cut_of_an_archive_reads_as_an_archive_or_as_unreadable(
        tmp_path, monkeypatch):
    _root, _pid, _merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    data = open(evidence["bundlePath"], "rb").read()
    probe = str(tmp_path / "probe.tar.gz")
    run = os.path.dirname(evidence["bundlePath"])
    kinds: dict = {}
    for offset in range(len(data)):
        for damaged in (data[:offset] + bytes([data[offset] ^ 0x5A]) + data[offset + 1:],
                        data[:offset]):
            with open(probe, "wb") as handle:
                handle.write(damaged)
            one = evidence_decision._Archive(probe)          # never raises
            kinds.setdefault((one.error or "readable").split(":")[0], damaged)
    assert "error" in kinds, sorted(kinds)                   # zlib.error was met
    for damaged in kinds.values():
        # Every other reader on these paths takes the same bytes the same way.
        with open(probe, "wb") as handle:
            handle.write(damaged)
        evidence_publication.account_of(probe, run)
        bundles.evidence_archive_differences(probe, run)


@pytest.mark.parametrize("account_first", [False, True])
def test_a_corrupt_compressed_body_is_no_readable_archive_on_every_path(
        tmp_path, monkeypatch, account_first):
    outcomes = {}
    for damage in ("corrupt body", "cut short"):
        here = tmp_path / damage.replace(" ", "-")
        here.mkdir()
        root, pid, merged, evidence = _an_earlier_releases_split_run(
            here, monkeypatch, with_a_table=True)
        if account_first:
            _check(here, merged)
        if damage == "corrupt body":
            _corrupt(evidence["bundlePath"])
        else:
            data = open(evidence["bundlePath"], "rb").read()
            with open(evidence["bundlePath"], "wb") as handle:
                handle.write(data[: len(data) // 2])
        seen = []
        for _ in range(2):
            _check(here, merged)
            record, said = _said(here, pid)
            state = said.get("state") or evidence_readiness.READY
            assert state != evidence_readiness.RETRYING, said
            assert "the record names no archive of the run" not in (said.get("reasons") or [])
            seen.append(state)
        answer = _by_request(here, monkeypatch, root, merged)
        assert answer.status_code in (200, 409), answer.text
        outcomes[damage] = (seen, answer.status_code)
        if seen[-1] != evidence_readiness.READY:
            # The record's reference is kept: as the pair it withheld.
            withheld = said.get("withheld") or []
            assert any(one.get("bundlePath") == evidence["bundlePath"]
                       for one in withheld), said
    # A corrupt body is what a cut-short archive is: no readable archive.
    assert outcomes["corrupt body"] == outcomes["cut short"], outcomes


# --- 4 and 5. the notes of a run's history -------------------------------------------------

def _uncompared_then_gained(tmp_path, monkeypatch):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    _edit_entries(tmp_path, pid, lambda entries: None)
    first = dict(_controller(tmp_path).get(pid).result["evidenceBundle"])
    _write(merged, TABLE, CHANGED)
    _repackage(merged, evidence)
    _check(tmp_path, merged)
    record, said = _said(tmp_path, pid)
    assert _notes(said) == {"replacementNotCompared"}, said
    second = dict(record["evidenceBundle"])
    assert second.get("entries"), "the record lists the archive it took"
    _write(merged, LATE, b"late\n")
    _repackage(merged, second)
    return root, pid, merged, first, second


@pytest.mark.parametrize("route", ["the controller", "a request first"])
def test_an_uncompared_archive_then_one_that_holds_more_says_both(
        tmp_path, monkeypatch, route):
    root, pid, merged, first, second = _uncompared_then_gained(tmp_path, monkeypatch)
    answer = None
    if route == "a request first":
        answer = _by_request(tmp_path, monkeypatch, root, merged)
    _check(tmp_path, merged)
    _check(tmp_path, merged)
    record, said = _said(tmp_path, pid)
    assert _notes(said) == set(HISTORY), said
    # Each note says which archive it is about.
    assert said["replacementNotCompared"]["recorded"]["bundleSha256"] == first["bundleSha256"]
    assert said["gainedSinceRecorded"]["recorded"]["bundleSha256"] == second["bundleSha256"]
    assert said["gainedSinceRecorded"]["gained"] == [LATE.replace(os.sep, "/")]
    advisory = runner_api.evidence_advisory(_record(record))
    text = " ".join(advisory["messages"])
    # Both losses are said, and nothing says what is at the path now.
    assert _words(first) in text and _words(second) in text, text
    assert "now at its path" not in text and "also names files" not in text
    assert advisory["kinds"] == ["replacementNotCompared", "gainedSinceRecorded",
                                 "unavailableEvidenceBundles"]
    again = _by_request(tmp_path, monkeypatch, root, merged)
    for one in (answer, again):
        if one is not None:
            assert one.status_code == 200
            assert {note for note in HISTORY if one.json().get(note)} == set(HISTORY)


@pytest.mark.parametrize("history", ["uncompared", "gained"])
def test_a_note_of_history_outlives_the_archive_packed_again(
        tmp_path, monkeypatch, history):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    if history == "uncompared":
        _edit_entries(tmp_path, pid, lambda entries: None)
        _write(merged, TABLE, CHANGED)
        note = "replacementNotCompared"
    else:
        _write(merged, LATE, b"late\n")
        note = "gainedSinceRecorded"
    _repackage(merged, evidence)
    _check(tmp_path, merged)
    record, said = _said(tmp_path, pid)
    assert _notes(said) == {note}, said
    kept = said[note]
    _recompress(tmp_path, record["evidenceBundle"]["bundlePath"])
    for _ in range(3):
        _check(tmp_path, merged)
        record, said = _said(tmp_path, pid)
        assert said["state"] == evidence_readiness.READY
        assert said.get(note) == kept, said
    answer = _by_request(tmp_path, monkeypatch, root, merged)
    assert answer.json().get(note) == kept


# --- 6. a person's word on a run that carries a note ---------------------------------------

@pytest.mark.parametrize("history", ["uncompared", "gained"])
def test_a_word_on_a_run_with_a_note_is_recorded_beside_it(
        tmp_path, monkeypatch, capsys, history):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    note = "replacementNotCompared" if history == "uncompared" else "gainedSinceRecorded"
    if history == "uncompared":
        _edit_entries(tmp_path, pid, lambda entries: None)
        _write(merged, TABLE, CHANGED)
    else:
        _write(merged, LATE, b"late\n")
    _repackage(merged, evidence)
    _check(tmp_path, merged)
    record, said = _said(tmp_path, pid)
    kept = said[note]
    code, out = rule._command(tmp_path, monkeypatch, capsys, merged, "--as-it-stands")
    assert code == 0
    _check(tmp_path, merged)
    record, said = _said(tmp_path, pid)
    accepted = said.get("acceptedAsItStands")
    assert accepted and accepted["bundleSha256"] == record["evidenceBundle"]["bundleSha256"]
    assert said.get(note) == kept, said
    text = " ".join(runner_api.evidence_advisory(_record(record))["messages"])
    assert "A person accepted this run" in text and _words(kept["recorded"]) in text
    # Once: the word is not asked for again.
    code, _out = rule._command(tmp_path, monkeypatch, capsys, merged, "--as-it-stands")
    assert code == 0
    _check(tmp_path, merged)
    assert _said(tmp_path, pid)[1]["acceptedAsItStands"] == accepted


# --- 7. only what is known ---------------------------------------------------------------

def test_a_list_that_left_a_file_out_says_only_what_is_known(tmp_path, monkeypatch):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    _edit_entries(tmp_path, pid, lambda entries: [
        one for one in entries if not one["path"].endswith("effects.csv")])
    _write(merged, TABLE, CHANGED)
    _repackage(merged, evidence)
    _write(merged, TABLE, VERIFIED)                 # the archive alone changed
    _check(tmp_path, merged)
    record, said = _said(tmp_path, pid)
    assert said["state"] == evidence_readiness.READY
    assert said["gainedSinceRecorded"]["gained"] == ["tables/effects.csv"]
    text = " ".join(runner_api.evidence_advisory(_record(record))["messages"])
    assert "is not known" in text
    assert "server's copy changed" not in text
    assert "as a later archive that holds more would be" not in text


# --- 8. the reader's text, counts, and work ------------------------------------------------

def _base():
    return {"evidenceBundle": {"bundlePath": "/r/runs/x/x.evidence-bundle.tar.gz",
                               "bundleSha256": "ab" * 32},
            "evidenceReadiness": {"state": "ready",
                                  "bundlePath": "/r/runs/x/x.evidence-bundle.tar.gz",
                                  "bundleSha256": "ab" * 32}}


@pytest.mark.parametrize("unsafe", ["\u061c", "\ud800", "\udfff", "\u202e", "\u2069", "\ufffd"])
def test_every_unsafe_character_is_shown_as_a_question_mark(unsafe):
    result = _base()
    result["evidenceReadiness"]["discrepancy"] = {"affectedFiles": [f"a{unsafe}b.csv"]}
    said = runner_api.evidence_advisory(_record(result))
    assert said["files"] == ["a?b.csv"]
    text = json.dumps(said, ensure_ascii=False)
    assert unsafe not in text
    text.encode("utf-8")                            # every string is text


def test_a_long_history_is_read_in_one_pass_and_counted():
    result = _base()
    result["unavailableEvidenceBundles"] = [
        {"bundlePath": f"/r/runs/x/x.repaired-{n}.evidence-bundle.tar.gz",
         "bundleSha256": f"{n:064x}"} for n in range(20000)] * 2
    started = time.perf_counter()
    said = runner_api.evidence_advisory(_record(result))
    assert time.perf_counter() - started < 1.0
    assert said["unavailableEvidenceBundlesCount"] == 20000
    assert len(said["unavailableEvidenceBundles"]) == runner_api.ADVISORY_LIST_CAP
    assert "20000 archives" in said["messages"][-1]


def test_history_is_counted_by_the_records_own_spelling():
    result = _base()
    result["unavailableEvidenceBundles"] = [
        {"bundlePath": "/r/a\u0001.tar.gz", "bundleSha256": "ab" * 32},
        {"bundlePath": "/r/a\u0002.tar.gz", "bundleSha256": "ab" * 32},
        {"bundlePath": "/r/a\u0002.tar.gz", "bundleSha256": "ab" * 32}]
    result["result"] = {"unavailableEvidenceBundles": [
        {"bundlePath": "/r/a\u0001.tar.gz", "bundleSha256": "ab" * 32}]}
    said = runner_api.evidence_advisory(_record(result))
    # Two pairs as the record spells them, though both read "a?" once safe.
    assert said["unavailableEvidenceBundlesCount"] == 2
