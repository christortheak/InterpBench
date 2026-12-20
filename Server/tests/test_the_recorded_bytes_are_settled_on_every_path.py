"""Whether the bytes at a record's path are the ones it recorded is settled
on every path that decides a run's evidence, and what the record says of it
is safe to read.

A fourth independent review (2026-12-19) found:

- The engine's own pass over a split run (a requested check, or the
  shard-parent reconcile, with no request over HTTP first) wrote an account
  from the run's parts that named the recorded path under the recorded
  digest. The deciding survey then took the replacement at that path for
  the recorded archive: one with nothing to compare it with was ready with
  no note, and a fresh import held a changed table; one that held more was
  ready without saying so.
- A receipt list of an odd shape raised (``runs/x``), so a recompressed
  archive was withheld for good; a damaged list was read as "no list", and
  a path that climbed out of the run reached the record's files.
- The client's advisory raised on a note of an unexpected shape, and the
  import failed; names from a record reached the terminal raw, and lists
  were copied uncapped.
- Two sentences said opposite things of one archive (a person's word, and
  a directory that changed after it).
"""
from __future__ import annotations

import copy
import gzip
import json
import os
import random
import struct

import pytest

import test_run_orchestration as machine
from steerlab_server import client_cli
from steerlab_server.client import runner as runner_api
from steerlab_server.experiment import bundles, evidence_decision, evidence_readiness

import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_one_publication_rule_for_a_runs_archive as rule
import test_sharding as fanout
from test_a_repaired_merge_holds_everything_a_merge_writes import WEIGHTS, _controller
from test_evidence_that_is_not_ready_is_said_so import _shared_cases
from test_run_orchestration import evidence_archive, script, workspace  # noqa: F401
from test_the_parts_speak_only_for_what_they_prove import (
    CHANGED, TABLE, VERIFIED, _an_earlier_releases_split_run)
from test_what_a_record_says_of_its_evidence_comes_home_with_it import (
    _answered_with, _provenance, _record)

N = [0]
LATE = os.path.join("tables", "late.csv")
NOTES = ("discrepancy", "departsFromVerified", "replacementNotCompared",
         "gainedSinceRecorded")


def _imported(tmp_path, reference, run):
    N[0] += 1
    return archives._imported(tmp_path, reference, run, into=f"fresh-{N[0]}")


def _repackage(merged, evidence):
    os.unlink(evidence["bundlePath"])
    again = bundles.package_evidence(merged)
    assert os.path.realpath(again["bundlePath"]) == os.path.realpath(evidence["bundlePath"])
    return again


def _recompress(tmp_path, path):
    compressed = fanout._read(path)
    payload = gzip.decompress(compressed)
    stamped = struct.unpack("<I", compressed[4:8])[0]
    again = str(tmp_path / "compressed-again.tar.gz")
    with open(again, "wb") as raw, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=stamped + 86400) as handle:
        handle.write(payload)
    os.replace(again, path)


def _edit_entries(tmp_path, pid, edit):
    controller = _controller(tmp_path)
    parent = controller.get(pid)
    result = copy.deepcopy(parent.result)
    for place in evidence_readiness.places(result):
        reference = place.get("evidenceBundle")
        if isinstance(reference, dict) and "entries" in reference:
            edited = edit(copy.deepcopy(reference["entries"]))
            if edited is None:
                reference.pop("entries")
            else:
                reference["entries"] = edited
    parent.result = result
    controller.store.update(parent)


def _write(merged, relative, data):
    with open(os.path.join(merged, relative), "wb") as handle:
        handle.write(data)


# What each change to the run, and to the archive at the recorded path, is
# to come to, whichever path decides it.
VARIANTS = {
    "intact": dict(entries=True, outcome="ready", notes=set(), imports="original"),
    "recompressed": dict(entries=True, outcome="ready", notes=set(), imports="original"),
    "changed weights": dict(entries=True, outcome="unconfirmed", file=WEIGHTS),
    "changed table": dict(entries=True, outcome="unconfirmed", file=TABLE),
    "deleted table": dict(entries=True, outcome="incomplete", file=TABLE),
    "deleted weights": dict(entries=True, outcome="ready", notes=set(), imports="original"),
    "gained": dict(entries=True, outcome="ready", notes={"gainedSinceRecorded"},
                   imports="original and the gained file"),
    "no list, recompressed": dict(entries=False, outcome="ready",
                                  notes={"replacementNotCompared"}, imports="original"),
    "no list, changed table": dict(entries=False, outcome="ready",
                                   notes={"replacementNotCompared"},
                                   imports="the changed table"),
}


def _make(tmp_path, monkeypatch, variant):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    run = os.path.basename(merged)
    original = _imported(tmp_path, evidence, run)
    if not VARIANTS[variant]["entries"]:
        _edit_entries(tmp_path, pid, lambda entries: None)
    if variant.endswith("recompressed"):
        _recompress(tmp_path, evidence["bundlePath"])
    elif variant != "intact":
        what = WEIGHTS if "weights" in variant else TABLE
        if variant == "gained":
            _write(merged, LATE, b"late\n")
        elif variant.startswith("deleted"):
            os.unlink(os.path.join(merged, what))
        else:
            _write(merged, what, CHANGED if what == TABLE else b"other weights")
        _repackage(merged, evidence)
    return root, pid, merged, evidence, run, original


def _by_the_controller(tmp_path, monkeypatch, root, merged, *, reconcile=False):
    controller = _controller(tmp_path)
    if reconcile:
        controller._reconcile_shard_parents()
    else:
        controller.store.request_evidence_check(merged)
    controller.run_merge_pass()


def _by_request(tmp_path, monkeypatch, root, merged):
    return rule._client(monkeypatch, root, _controller(tmp_path)).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(merged)})


PATHS = {
    "the engine's pass alone": ["check"],
    "the shard-parent reconcile alone": ["reconcile"],
    "a request alone": ["request"],
    "a request, then the engine's pass": ["request", "check"],
    "the engine's pass, then a request": ["check", "request"],
}


@pytest.mark.parametrize("path", list(PATHS))
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_every_path_settles_the_bytes_at_the_recorded_path(
        tmp_path, monkeypatch, variant, path):
    expected = VARIANTS[variant]
    root, pid, merged, evidence, run, original = _make(tmp_path, monkeypatch, variant)
    for step in PATHS[path]:
        if step == "request":
            _by_request(tmp_path, monkeypatch, root, merged)
        else:
            _by_the_controller(tmp_path, monkeypatch, root, merged,
                               reconcile=step == "reconcile")
    # A restart, and the engine's own pass.
    restarted = _controller(tmp_path)
    restarted._reconcile_shard_parents()
    restarted.store.request_evidence_check(merged)
    restarted.run_merge_pass()
    record = restarted.get(pid).result
    said = evidence_readiness.of(record) or {"state": "ready"}
    assert said["state"] == expected["outcome"], said
    answer = _by_request(tmp_path, monkeypatch, root, merged)
    if expected["outcome"] != "ready":
        assert "evidenceBundle" not in record
        assert expected["file"].replace(os.sep, "/") in said["affectedFiles"], said
        assert answer.status_code == 409, answer.text
        return
    assert answer.status_code == 200, answer.text
    assert {note for note in NOTES if said.get(note)} == expected["notes"], said
    assert {note for note in NOTES if answer.json().get(note)} == expected["notes"]
    fresh = _imported(tmp_path, record["evidenceBundle"], run)
    if expected["imports"] == "original":
        assert fresh == original
    elif expected["imports"] == "the changed table":
        assert fresh[TABLE] == CHANGED
        assert {k: v for k, v in fresh.items() if k != TABLE} == {
            k: v for k, v in original.items() if k != TABLE}
    else:
        assert fresh.pop(LATE.replace(os.sep, "/"), None) == b"late\n"
        assert fresh == original
        assert said["gainedSinceRecorded"]["gained"] == [LATE.replace(os.sep, "/")]


# --- receipt lists of any shape ---------------------------------------------------------

def _table(entries):
    return next(one for one in entries if one["path"].endswith("effects.csv"))


DAMAGED = {
    "not a list": (lambda e, r: "not a list", "is not a list"),
    "an entry without a digest": (lambda e, r: [*e[:-1], {"path": e[-1]["path"]}],
                                  "does not give a sha256 digest"),
    "one file, two digests": (lambda e, r: [*e, {**_table(e), "sha256": "0" * 64}],
                              "two different digests"),
    "a path with no run segment": (lambda e, r: [*e, {"path": "runs/x", "sha256": "a" * 64}],
                                   "names no file within a run"),
    "a path that climbs": (lambda e, r: [*e, {"path": f"runs/{r}/../../../etc/passwd",
                                              "sha256": "a" * 64}],
                           "plain path inside the archive"),
    "another run's files": (lambda e, r: [{**x, "path": x["path"].replace(
        f"runs/{r}/", "runs/another-run/")} for x in e], "a run that this archive is not of"),
    "a control character": (lambda e, r: [*e, {"path": f"runs/{r}/a\x1bb", "sha256": "a" * 64}],
                            "plain path inside the archive"),
}


@pytest.mark.parametrize("then", ["recompressed", "changed table"])
@pytest.mark.parametrize("damage", list(DAMAGED))
def test_a_list_that_cannot_be_used_is_said_so_and_never_raises(
        tmp_path, monkeypatch, damage, then):
    edit, why = DAMAGED[damage]
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    run = os.path.basename(merged)
    _edit_entries(tmp_path, pid, lambda entries: edit(entries, run))
    if then == "recompressed":
        _recompress(tmp_path, evidence["bundlePath"])
    else:
        _write(merged, TABLE, CHANGED)
        _repackage(merged, evidence)
    for decide in ("check", "request"):
        if decide == "request":
            answer = _by_request(tmp_path, monkeypatch, root, merged)
            assert answer.status_code == 200, answer.text
            assert why in answer.json()["replacementNotCompared"]["listUnusable"]
        else:
            _by_the_controller(tmp_path, monkeypatch, root, merged)
        record = _controller(tmp_path).get(pid).result
        said = evidence_readiness.of(record)
        assert said["state"] == "ready", said
        note = said["replacementNotCompared"]
        assert why in note["listUnusable"]
        assert "could not be used" in note["reason"]
        assert "lists no members" not in note["reason"]
        text = json.dumps(record)
        assert "etc/passwd" not in json.dumps(said) and "\x1b" not in json.dumps(said)
        assert "\\u001b" not in json.dumps(said)
        baseline = _controller(tmp_path).store.evidence_baseline(merged)
        assert baseline is not None and not any(
            ".." in member or "\x1b" in member or "another-run" in member
            for member in baseline.members)
        assert text  # the record reads


@pytest.mark.parametrize("spelling", ["UPPER", "sha256:"])
def test_a_digest_spelled_otherwise_is_the_same_digest(tmp_path, monkeypatch, spelling):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    _edit_entries(tmp_path, pid, lambda entries: [
        {**one, "sha256": one["sha256"].upper() if spelling == "UPPER"
         else "sha256:" + one["sha256"]} for one in entries])
    _recompress(tmp_path, evidence["bundlePath"])
    _by_the_controller(tmp_path, monkeypatch, root, merged)
    said = evidence_readiness.of(_controller(tmp_path).get(pid).result)
    assert said["state"] == "ready"
    assert not any(said.get(note) for note in NOTES), said


def test_a_list_kept_in_another_place_of_the_record_is_read(tmp_path, monkeypatch):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    controller = _controller(tmp_path)
    parent = controller.get(pid)
    result = copy.deepcopy(parent.result)
    entries = result["evidenceBundle"].pop("entries")
    result["runResult"] = {**(result.get("runResult") or {}),
                           "evidenceBundle": {**result["evidenceBundle"], "entries": entries}}
    parent.result = result
    controller.store.update(parent)
    _write(merged, TABLE, CHANGED)
    _repackage(merged, evidence)
    _by_the_controller(tmp_path, monkeypatch, root, merged)
    said = evidence_readiness.of(_controller(tmp_path).get(pid).result)
    assert said["state"] == "unconfirmed", said
    assert said["affectedFiles"] == [TABLE.replace(os.sep, "/")]


@pytest.mark.parametrize("entries", [
    None, "x", 5, [], [None], [{"path": None, "sha256": None}], [{"path": "runs/x"}],
    [{"path": "runs", "sha256": "a" * 64}], [{"path": "runs/r/", "sha256": "a" * 64}],
    [{"path": "/runs/r/a", "sha256": "a" * 64}], [{"path": "runs/r/a", "sha256": "zz"}],
    [{"path": ["runs/r/a"], "sha256": "a" * 64}], [{"path": "runs/r/a\\b", "sha256": "a" * 64}],
])
def test_no_shape_of_entries_raises(entries):
    members, why = evidence_decision.receipt_list(
        {"entries": entries}, "r", runs={"r"})
    assert members is None
    assert why is None or isinstance(why, str)


# --- the client's advisory is total, safe to print, and capped --------------------------

ESC = "\x1b[2J\x1b[31mPWNED\x1b[0m"
WRONG = [None, True, 5, -3, 1.5, 10 ** 30, "x", ESC, [], ["a", 1, None, ESC], {}, {"x": 1}]


def _base():
    [plain] = [c for c in _shared_cases()
               if c["case"] == "ready, beside the archive it speaks for"]
    return json.loads(json.dumps(plain["result"]))


def _all_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, one in value.items():
            yield key
            yield from _all_strings(one)
    elif isinstance(value, list):
        for one in value:
            yield from _all_strings(one)


def _safe(advisory):
    if advisory is None:
        return
    json.dumps(advisory)
    for text in _all_strings(advisory):
        assert not any(ord(ch) < 32 or ord(ch) == 127 for ch in text), text
    for key in ("files",):
        assert len(advisory[key]) <= runner_api.ADVISORY_LIST_CAP


FIELDS = {
    "discrepancy": ["affectedFiles", "affectedFilesTruncated", "reason", "since"],
    "departsFromVerified": ["earlier", "missing", "changed", "missingCount",
                            "changedCount", "truncated", "since"],
    "acceptedAsItStands": ["at", "bundlePath", "bundleSha256", "decidedAt"],
    "replacementNotCompared": ["recorded", "reason", "listUnusable", "since"],
    "gainedSinceRecorded": ["recorded", "gained", "gainedCount", "truncated", "since"],
}


@pytest.mark.parametrize("seed", range(200))
def test_the_advisory_reads_any_json_and_never_raises(seed):
    rng = random.Random(seed)
    result = _base()
    said = result["evidenceReadiness"]
    for kind, fields in FIELDS.items():
        roll = rng.random()
        if roll < 0.2:
            said[kind] = rng.choice(WRONG)
        elif roll < 0.7:
            said[kind] = {field: rng.choice([*WRONG, {"bundlePath": rng.choice(WRONG),
                                                      "bundleSha256": rng.choice(WRONG)}])
                          for field in fields if rng.random() < 0.8}
    result["unavailableEvidenceBundles"] = rng.choice(
        [*WRONG, [rng.choice([*WRONG, {"bundlePath": rng.choice(WRONG),
                                       "bundleSha256": rng.choice(WRONG)}])
                  for _ in range(rng.randrange(4))]])
    _safe(runner_api.evidence_advisory(_record(result)))


@pytest.mark.parametrize("recorded", [["x"], "x", 5, None])
@pytest.mark.parametrize("kind", ["replacementNotCompared", "gainedSinceRecorded"])
def test_a_note_of_another_shape_never_stops_the_import(
        workspace, script, evidence_archive, capsys, monkeypatch, kind, recorded):
    result = _base()
    result["evidenceReadiness"][kind] = {"recorded": recorded, "gained": ["late.csv"]}
    result["unavailableEvidenceBundles"] = [
        {"bundlePath": "/remote/x.evidence-bundle.tar.gz", "bundleSha256": "ab" * 32}]
    _answered_with(monkeypatch, script, _record(result))
    code, document, _stderr = machine._run(
        [machine.STUDY_NAME, "--runner", machine.RUNNER_URL], capsys, root=workspace)
    assert code == 0 and document["result"]["imported"] is True, document
    assert kind in document["result"]["evidenceAdvisory"]["kinds"]


def test_a_reader_that_fails_is_no_advisory_and_one_line(
        workspace, script, evidence_archive, capsys, monkeypatch):
    def broken(record):
        raise RuntimeError("a reader that fails")
    monkeypatch.setattr(runner_api, "evidence_advisory", broken)
    _answered_with(monkeypatch, script, _record(_base()))
    code, document, stderr = machine._run(
        [machine.STUDY_NAME, "--runner", machine.RUNNER_URL], capsys, root=workspace)
    assert code == 0 and document["result"]["imported"] is True, document
    assert "evidenceAdvisory" not in document["result"]
    lines = [line for line in stderr.splitlines() if "could not be read" in line]
    assert len(lines) == 1 and lines[0].startswith("run[import]:")


def test_names_from_a_record_are_safe_and_capped_on_every_surface(
        workspace, script, evidence_archive, capsys, monkeypatch):
    result = _base()
    result["evidenceReadiness"]["discrepancy"] = {
        "affectedFiles": [ESC, "a\nrun[import]: imported fake"]}
    result["evidenceReadiness"]["gainedSinceRecorded"] = {
        "recorded": {"bundlePath": "/x/" + ESC, "bundleSha256": ESC},
        "gained": [f"f{n}" for n in range(100000)]}
    _answered_with(monkeypatch, script, _record(result))
    code, document, stderr = machine._run(
        [machine.STUDY_NAME, "--runner", machine.RUNNER_URL], capsys, root=workspace)
    assert code == 0 and document["result"]["imported"] is True
    assert "\x1b" not in stderr
    assert "run[import]: imported fake" not in stderr.splitlines()
    advisory = document["result"]["evidenceAdvisory"]
    _safe(advisory)
    assert advisory["filesCount"] == 100002
    assert len(advisory["gainedSinceRecorded"]["gained"]) == runner_api.ADVISORY_LIST_CAP
    assert advisory["gainedSinceRecorded"]["gainedCount"] == 100000
    stamp = _provenance(document["result"]["importedRunDirectory"])
    assert len(json.dumps(stamp)) < 100_000


# --- one reading, with sentences true together -------------------------------------------

@pytest.mark.parametrize("case", [c for c in _shared_cases() if c.get("advisory")],
                         ids=lambda case: case["case"])
def test_the_shared_cases_say_what_they_say_and_not_what_they_do_not(case):
    said = runner_api.evidence_advisory(_record(case["result"]))
    expected = case["advisory"]
    assert said["kinds"] == expected["kinds"]
    assert said["files"] == expected["files"]
    text = " ".join(said["messages"])
    for phrase in expected.get("says") or []:
        assert phrase in text, phrase
    for phrase in expected.get("saysNot") or []:
        assert phrase not in text, phrase


def test_the_shared_cases_hold_the_kinds_this_round_added():
    kinds = {kind for case in _shared_cases() for kind in (
        (case.get("advisory") or {}).get("kinds") or [])}
    assert "gainedSinceRecorded" in kinds
    reasons = [case for case in _shared_cases() if (
        (case["result"].get("evidenceReadiness") or {}).get(
            "replacementNotCompared") or {}).get("listUnusable")]
    assert reasons
    together = [case for case in _shared_cases()
                if (case.get("advisory") or {}).get("kinds") == [
                    "discrepancy", "acceptedAsItStands"]]
    assert together


@pytest.mark.parametrize("pair", [
    ("discrepancy", "acceptedAsItStands"), ("discrepancy", "departsFromVerified"),
    ("discrepancy", "replacementNotCompared"), ("discrepancy", "gainedSinceRecorded"),
    ("departsFromVerified", "acceptedAsItStands"),
])
def test_two_notes_on_one_record_never_contradict(pair):
    notes = {
        "discrepancy": {"affectedFiles": ["t.csv"]},
        "departsFromVerified": {"missing": ["m.json"], "missingCount": 1,
                                "earlier": {"bundlePath": "/r/a.evidence-bundle.tar.gz",
                                            "bundleSha256": "ab" * 32}},
        "acceptedAsItStands": {"at": 1.0},
        "replacementNotCompared": {"recorded": {"bundlePath": "/r/a.evidence-bundle.tar.gz",
                                                "bundleSha256": "ab" * 32}},
        "gainedSinceRecorded": {"recorded": {"bundlePath": "/r/a.evidence-bundle.tar.gz",
                                             "bundleSha256": "ab" * 32},
                                "gained": ["late.csv"], "gainedCount": 1},
    }
    result = _base()
    for kind in pair:
        result["evidenceReadiness"][kind] = notes[kind]
    text = " ".join(runner_api.evidence_advisory(_record(result))["messages"])
    # The imported copy is never called "the verified one" beside a note
    # that says it was not verified, or not held to what was.
    assert "is the verified one" not in text
    assert "Nothing contradicts" not in text


@pytest.mark.parametrize("value,expected", [
    (5, 5), (5.0, 5), (0, 0), (2 ** 53 - 1, 2 ** 53 - 1), (2 ** 53, 7), (10 ** 30, 7),
    (-1, 7), (5.5, 7), (True, 7), (False, 7), ("5", 7), (None, 7),
    (float("inf"), 7), (float("nan"), 7),
])
def test_one_count_rule_both_readers_can_keep(value, expected):
    assert runner_api._count(value, 7) == expected
