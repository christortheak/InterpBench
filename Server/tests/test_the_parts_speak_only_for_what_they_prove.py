"""The retained parts of a split run speak only for what they prove.

A merged run is held to its shard partials by rebuilding what a merge
writes and comparing bytes. Three kinds of file are not compared that way:
``config.json`` (held by three fields it states), ``experiment.json`` (by
the experiment's hash), and whatever else is in the run that a merge does
not write (a table an analysis added). The controller nevertheless put
EVERY file of the run, as it was at that moment, on record as established
by the parts, and that account outranked the archive the record names. So
for a record from an earlier release, which has no account until the
controller first looks: an edited ``config.json`` or a changed table went
on record as verified, the directory "held" it, and a new archive with the
changed file was published, called ready, over the archive that had the
verified one (an independent review of the controller, 2026-12-19).

And the parts were allowed to mend what a person had decided. A run its
parts contradict is packaged only on a person's word, and that archive is
then its evidence. When the file the word was about was lost afterwards,
the controller put the SHARDS' copy into the run directory, published a
new archive with it, superseded the accepted one, and dropped the word.

The parts establish the files they prove byte for byte and nothing else;
the archive a record names speaks for the rest; and the repair adds back
only a file whose rebuilt bytes are the ones that were verified.
"""
import json
import os

import pytest

from steerlab_server.api.jobs import DurableJobStore
from steerlab_server.experiment import (bundles, evidence_decision,
                                        evidence_readiness, sharding)

import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_one_publication_rule_for_a_runs_archive as rule
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    WEIGHTS, _controller, _tree)

TABLE = os.path.join("tables", "effects.csv")
VERIFIED, CHANGED = b"condition,effect\na,1\n", b"condition,effect\na,555\n"
N = [0]


def _holds(tmp_path, reference, run):
    N[0] += 1
    return archives._imported(tmp_path, reference, os.path.basename(run),
                              into=f"apart-{N[0]}")


def _pair(reference):
    return (os.path.realpath(reference["bundlePath"]), reference["bundleSha256"])


def _account(tmp_path, directory):
    return DurableJobStore(str(tmp_path / "jobs.sqlite")).evidence_baseline(directory)


def _an_earlier_releases_split_run(tmp_path, monkeypatch, *, with_a_table=False):
    """A split run as an earlier release left it: succeeded, its record
    names the archive made of it, and nothing is in the store about what
    that archive held. ``with_a_table``: the run holds a file a merge does
    not write, and the archive holds it too."""
    root, _shards, pid, merged, _whole, evidence = archives._succeeded(
        tmp_path, monkeypatch)
    controller = _controller(tmp_path)
    if with_a_table:
        os.makedirs(os.path.join(merged, "tables"))
        with open(os.path.join(merged, TABLE), "wb") as handle:
            handle.write(VERIFIED)
        os.unlink(evidence["bundlePath"])
        evidence = bundles.package_evidence(merged)
        parent = controller.get(pid)
        parent.result = {**parent.result, "evidenceBundle": evidence}
        controller.store.update(parent)
    controller.store.forget_evidence_baseline(merged)
    return root, pid, merged, evidence


def test_a_merge_completion_says_which_files_it_held_byte_for_byte(
        tmp_path, monkeypatch):
    root, shards, pid, merged, whole, _evidence = archives._succeeded(
        tmp_path, monkeypatch)
    controller = _controller(tmp_path)
    parent = controller.get(pid)
    rr = parent.requested_resources
    children = [controller.get(str(cid)) for cid in rr["shardChildren"]]
    proved: set = set()
    sharding.complete_merged_run(
        str(rr["shardMerge"]["experiment"]), merged,
        [controller._shard_effective(child)[1] for child in children],
        root=str(rr["shardMerge"]["targetRoot"]),
        shard_job_ids=[child.id for child in children],
        even_if_complete=True, proved=proved)
    assert {"generations.jsonl", "report.json", WEIGHTS} <= proved
    # Held by what they state, never byte for byte.
    assert "config.json" not in proved and "experiment.json" not in proved
    assert proved <= set(whole)


@pytest.mark.parametrize("asked", ["a request in the store", "over HTTP"])
def test_a_changed_file_the_parts_do_not_prove_is_not_called_verified(
        tmp_path, monkeypatch, asked):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    assert _holds(tmp_path, evidence, merged)[TABLE] == VERIFIED
    with open(os.path.join(merged, TABLE), "wb") as handle:
        handle.write(CHANGED)

    controller = _controller(tmp_path)
    if asked == "over HTTP":
        answer = rule._client(monkeypatch, root, controller).post(
            "/api/bundles/evidence", json={"runDirectory": os.path.basename(merged)})
        assert answer.status_code == 200, answer.text
        assert _pair(answer.json()) == _pair(evidence)
    else:
        controller.store.request_evidence_check(merged)
    controller.run_merge_pass()
    record = _controller(tmp_path).get(pid).result
    said = record["evidenceReadiness"]
    assert said["state"] == "ready"
    assert _pair(record["evidenceBundle"]) == _pair(evidence)
    assert said["discrepancy"]["affectedFiles"] == [TABLE.replace(os.sep, "/")]
    assert _holds(tmp_path, record["evidenceBundle"], merged)[TABLE] == VERIFIED
    assert archives._archives(merged) == [os.path.basename(evidence["bundlePath"])]
    assert not record.get("supersededEvidenceBundles")


def test_with_the_archive_unreadable_nothing_speaks_for_what_the_parts_do_not_prove(
        tmp_path, monkeypatch):
    """The archive the record names is damaged, so only the parts are left
    to say what the run held, and they say nothing of the table. The
    directory as it is now is not packaged as the verified run, as it is
    not for a run that was never split."""
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    with open(os.path.join(merged, TABLE), "wb") as handle:
        handle.write(CHANGED)
    with open(evidence["bundlePath"], "r+b") as handle:
        handle.truncate(60)

    controller = _controller(tmp_path)
    answer = rule._client(monkeypatch, root, controller).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(merged)})
    assert answer.status_code == 409, answer.text
    controller.run_merge_pass()
    again = _controller(tmp_path)
    again.run_merge_pass()
    record = again.get(pid).result
    said = record["evidenceReadiness"]
    assert said["state"] == "unconfirmed" and "evidenceBundle" not in record
    assert archives._archives(merged) == [os.path.basename(evidence["bundlePath"])]
    # A person can still take the run as it is, and the record says so.
    assert said["repair"]["command"].endswith("--as-it-stands")


@pytest.mark.parametrize("in_doubt", ["one path under two digests", "left retrying"])
def test_an_edited_config_is_not_put_on_record_as_what_the_parts_proved(
        tmp_path, monkeypatch, in_doubt):
    """Nobody asks: the engine itself decides this record's evidence when
    it starts (the record names its archive under two digests, or was left
    retrying). ``config.json`` passes the parts' check by the three fields
    it is held by, whatever else in it was edited."""
    root, pid, merged, evidence = _an_earlier_releases_split_run(tmp_path, monkeypatch)
    controller = _controller(tmp_path)
    parent = controller.get(pid)
    if in_doubt == "one path under two digests":
        parent.result = {**parent.result, "runResult": {
            "runDirectory": merged,
            "evidenceBundle": {**evidence, "bundleSha256": "b" * 64}}}
    else:
        result = dict(parent.result)
        evidence_readiness.set_not_ready(
            result, evidence_readiness.RETRYING, merged,
            reason="An archive of the run could not be written (OSError).",
            reasons=["the record names no archive of the run"], affected_files=[],
            repair={"action": "wait", "message": "The server tries again.",
                    "command": f"steerlab-server bundle evidence {merged}"},
            why_withheld="a verified archive of the run is still to be written",
            retry={"automatic": True, "attempts": 1, "lastAttemptAt": 1.0,
                   "nextAttemptAfter": 2.0})
        parent.result = result
    controller.store.update(parent)
    verified = _holds(tmp_path, evidence, merged)["config.json"]
    path = os.path.join(merged, "config.json")
    with open(path, encoding="utf-8") as handle:
        stamp = json.load(handle)
    stamp["pythonEnvironment"] = {"torch": "9.9.9-edited"}
    stamp["model"] = "another-model-entirely"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(stamp, handle)

    started = _controller(tmp_path)
    started._reconcile_shard_parents()
    started.run_merge_pass()
    record = _controller(tmp_path).get(pid).result
    said = record["evidenceReadiness"]
    assert said["state"] == "ready"
    assert _pair(record["evidenceBundle"]) == _pair(evidence)
    assert said["discrepancy"]["affectedFiles"] == ["config.json"]
    assert _holds(tmp_path, record["evidenceBundle"], merged)["config.json"] == verified
    assert archives._archives(merged) == [os.path.basename(evidence["bundlePath"])]
    # What is on record as established has the verified stamp, or none.
    account = _account(tmp_path, merged)
    member = f"runs/{os.path.basename(merged)}/config.json"
    assert account.members.get(member) in (
        None, bundles.read_evidence_archive(evidence["bundlePath"])[1][member])


def _a_run_a_person_took_as_it_stands(tmp_path, monkeypatch, capsys):
    """A split run whose weights are not what its parts rebuild, packaged
    as it stands on a person's word: that archive is its evidence."""
    root, _shards, pid, merged, _whole, _evidence = archives._succeeded(
        tmp_path, monkeypatch,
        repair_on_record={"added": ["report.json"], "repairedAt": 5.0})
    with open(os.path.join(merged, WEIGHTS), "wb") as handle:
        handle.write(b"one")
    _controller(tmp_path)._reconcile_shard_parents()
    code, out = rule._command(tmp_path, monkeypatch, capsys, merged, "--as-it-stands")
    assert code == 0
    approved = json.loads(out)
    controller = _controller(tmp_path)
    controller.run_merge_pass()
    record = controller.get(pid).result
    assert _pair(record["evidenceBundle"]) == _pair(approved)
    assert record["evidenceReadiness"]["acceptedAsItStands"][
        "bundleSha256"] == approved["bundleSha256"]
    assert _account(tmp_path, merged).basis == evidence_decision.ACCEPTED
    return root, pid, merged, approved


@pytest.mark.parametrize("the_run_then", ["stayed as it was", "gained a file"])
def test_a_file_a_person_accepted_is_not_replaced_from_the_parts_when_it_is_lost(
        tmp_path, monkeypatch, capsys, the_run_then):
    root, pid, merged, approved = _a_run_a_person_took_as_it_stands(
        tmp_path, monkeypatch, capsys)
    evidence = approved
    if the_run_then == "gained a file":
        # A later archive holds the accepted weights and one file more:
        # what a person accepted is in it, under an account that is no
        # longer called accepted.
        with open(os.path.join(merged, "notes.json"), "w") as handle:
            handle.write("{}")
        controller = _controller(tmp_path)
        controller.store.request_evidence_check(merged)
        controller.run_merge_pass()
        evidence = dict(controller.get(pid).result["evidenceBundle"])
        assert _pair(evidence) != _pair(approved)
        assert _holds(tmp_path, evidence, merged)[WEIGHTS] == b"one"
    os.unlink(os.path.join(merged, WEIGHTS))
    left = _tree(merged)
    before = archives._archives(merged)

    controller = _controller(tmp_path)
    answer = rule._client(monkeypatch, root, controller).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(merged)})
    assert answer.status_code == 200, answer.text
    assert _pair(answer.json()) == _pair(evidence)
    controller.run_merge_pass()
    again = _controller(tmp_path)
    again._reconcile_shard_parents()
    again.run_merge_pass()

    record = again.get(pid).result
    said = record["evidenceReadiness"]
    # The archive that holds what the person accepted is still the
    # evidence, the record says what the directory lost, and nothing was
    # put into the run from its parts.
    assert said["state"] == "ready"
    assert _pair(record["evidenceBundle"]) == _pair(evidence)
    assert said["discrepancy"]["affectedFiles"] == [WEIGHTS]
    assert _holds(tmp_path, record["evidenceBundle"], merged)[WEIGHTS] == b"one"
    assert _tree(merged) == left
    assert archives._archives(merged) == before
    if the_run_then == "stayed as it was":
        assert said["acceptedAsItStands"]["bundleSha256"] == approved["bundleSha256"]
        assert _account(tmp_path, merged).basis == evidence_decision.ACCEPTED
    assert _pair(evidence) not in [
        _pair(one) for one in record.get("supersededEvidenceBundles", [])]
