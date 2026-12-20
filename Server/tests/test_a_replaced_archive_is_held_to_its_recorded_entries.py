"""An archive put in place of the one a record names is held to the
record's own list of members.

Release 0.9.26 already wrote, with every archive it made, the hash of each
file it held (``evidenceBundle.entries`` on the job's record). A record
from that release can therefore say what its archive held before this
controller kept any account of its own. Where the archive at the recorded
path had another digest than recorded, the controller took whatever was
there as "the one earlier word" and made its members the run's verified
evidence. That was meant for an archive compressed again in place (the
same members, other gzip bytes). It also blessed an archive that the
earlier installation had made again AFTER the run directory changed: a
changed table or lost weights went on record as verified, the evidence
read ready, and a fresh import held the changed file or lacked the lost one
(an independent review, 2026-12-19, E4).

The record's entries are now the earlier word. A replacement whose members
are the recorded ones is reconciled as before, in silence. One whose
members differ is not taken: a lost file the retained parts prove is put
back, and otherwise the record says which files differ and the evidence is
not ready, until a person decides (``--as-it-stands``). A record with no
entries has nothing to compare: the replacement is taken, and the record
says that it could not be compared with the archive it replaced.
"""
import gzip
import os
import struct

import pytest

from steerlab_server.experiment import bundles, evidence_readiness

import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_one_publication_rule_for_a_runs_archive as rule
import test_sharding as fanout
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    WEIGHTS, _controller, _tree)
from test_the_parts_speak_only_for_what_they_prove import (
    CHANGED, TABLE, VERIFIED, _an_earlier_releases_split_run)

N = [0]


def _imported(tmp_path, reference, run):
    """The run as ``reference`` alone gives it, imported into a workspace
    of its own by its digest."""
    N[0] += 1
    return archives._imported(tmp_path, reference, run, into=f"fresh-{N[0]}")


def _pair(reference):
    return (os.path.realpath(reference["bundlePath"]), reference["bundleSha256"])


def _without_entries(controller, pid):
    """The record as a release before the per-file list would have left
    it: the same receipt, with no ``entries`` in any place."""
    parent = controller.get(pid)
    result = dict(parent.result)
    for place in evidence_readiness.places(result):
        reference = place.get("evidenceBundle")
        if isinstance(reference, dict):
            place["evidenceBundle"] = {key: value for key, value in reference.items()
                                       if key != "entries"}
    parent.result = result
    controller.store.update(parent)


def _repackaged_in_place(merged, evidence):
    """What an earlier installation did on demand: the archive at the
    recorded path made again from the directory as it is now."""
    os.unlink(evidence["bundlePath"])
    again = bundles.package_evidence(merged)
    assert os.path.realpath(again["bundlePath"]) == os.path.realpath(
        evidence["bundlePath"])
    assert again["bundleSha256"] != evidence["bundleSha256"]
    return again


def _recompressed_in_place(tmp_path, path):
    compressed = fanout._read(path)
    payload = gzip.decompress(compressed)
    stamped = struct.unpack("<I", compressed[4:8])[0]
    again = str(tmp_path / "compressed-again.tar.gz")
    with open(again, "wb") as raw, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=stamped + 86400) as handle:
        handle.write(payload)
    os.replace(again, path)
    return bundles.sha256_file(path)


def _decided(tmp_path, monkeypatch, root, merged):
    """Asked over HTTP, a pass, a restart, and a pass of the restarted
    controller: the answer to the request, and the restarted controller."""
    controller = _controller(tmp_path)
    answer = rule._client(monkeypatch, root, controller).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(merged)})
    controller.run_merge_pass()
    again = _controller(tmp_path)
    again._reconcile_shard_parents()
    again.run_merge_pass()
    return answer, again


def _change(merged, what, how):
    path = os.path.join(merged, what)
    if how == "deleted":
        os.unlink(path)
    else:
        with open(path, "wb") as handle:
            handle.write(CHANGED if what == TABLE else b"other weights")


VARIANTS = [(how, what) for what in (WEIGHTS, TABLE) for how in ("changed", "deleted")]


@pytest.mark.parametrize("how,what", VARIANTS)
def test_an_archive_made_again_after_the_run_changed_is_not_taken_as_verified(
        tmp_path, monkeypatch, capsys, how, what):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    run = os.path.basename(merged)
    assert evidence.get("entries"), "the receipt lists its members"
    original = _imported(tmp_path, evidence, run)
    assert original[TABLE] == VERIFIED
    _change(merged, what, how)
    replaced = _repackaged_in_place(merged, evidence)
    replaced_bytes = fanout._read(replaced["bundlePath"])

    answer, again = _decided(tmp_path, monkeypatch, root, merged)
    record = again.get(pid).result
    said = evidence_readiness.of(record)
    shown = what.replace(os.sep, "/")

    # The archive at the recorded path is left exactly as it is.
    assert fanout._read(replaced["bundlePath"]) == replaced_bytes
    if (how, what) == ("deleted", WEIGHTS):
        # The parts prove the weights byte for byte: they are put back,
        # and an archive of the run as it was verified is published
        # beside the replacement. The request already holds the run to
        # its parts, and answers with that archive.
        assert answer.status_code == 200, answer.text
        assert said["state"] == "ready", said
        offer = record["evidenceBundle"]
        assert _pair(answer.json()) == _pair(offer)
        assert _pair(offer) != _pair(replaced) and _pair(offer) != _pair(evidence)
        fresh = _imported(tmp_path, offer, run)
        assert fresh == original, "the import is the run as it was verified"
        assert fresh[WEIGHTS] == original[WEIGHTS] and fresh[TABLE] == VERIFIED
        # The recorded receipt is history; the replacement is set apart.
        assert _pair(evidence) in [
            _pair(one) for one in record["unavailableEvidenceBundles"]]
        assert _pair(replaced) in [
            _pair(one) for one in record["supersededEvidenceBundles"]]
        assert not said.get("replacementNotCompared")
        assert rule._listed(rule._client(monkeypatch, root, again), run)[
            "evidenceBundle"] == os.path.basename(offer["bundlePath"])
        return
    # Nothing on the server holds what was verified: the evidence is not
    # ready, and the record names the file.
    assert answer.status_code == 409, answer.text
    assert said["state"] == ("incomplete" if how == "deleted" else "unconfirmed"), said
    assert "evidenceBundle" not in record
    assert shown in said["affectedFiles"], said
    assert "--as-it-stands" in (said["repair"]["command"]
                                + said["repair"]["message"])
    # The receipt it named is kept, under the digest it was recorded with.
    assert _pair(evidence) in [_pair(one) for one in said["withheld"]]
    assert archives._archives(merged) == [os.path.basename(evidence["bundlePath"])]
    # Every reader holds to it: the run listing, the housekeeping status,
    # and the command on the server.
    client = rule._client(monkeypatch, root, again)
    assert rule._listed(client, run)["evidenceBundle"] is None
    assert os.path.basename(replaced["bundlePath"]) not in rule._everything_offered(
        again, root)
    code, _out = rule._command(tmp_path, monkeypatch, capsys, merged)
    assert code == 65
    # A person's word is the way through, and takes the run as it stands.
    code, out = rule._command(tmp_path, monkeypatch, capsys, merged, "--as-it-stands")
    assert code == 0, out


@pytest.mark.parametrize("asked", ["over HTTP", "by a check the engine was asked for"])
def test_a_replacement_made_after_the_table_changed_holds_on_a_restart_before_import(
        tmp_path, monkeypatch, asked):
    """The engine is started again between the decision and the import,
    and before any decision at all."""
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    _change(merged, TABLE, "changed")
    _repackaged_in_place(merged, evidence)
    started = _controller(tmp_path)
    started._reconcile_shard_parents()
    if asked == "over HTTP":
        rule._client(monkeypatch, root, started).post(
            "/api/bundles/evidence", json={"runDirectory": os.path.basename(merged)})
    else:
        started.store.request_evidence_check(merged)
    started.run_merge_pass()
    for _ in range(2):
        again = _controller(tmp_path)
        again._reconcile_shard_parents()
        again.run_merge_pass()
        record = again.get(pid).result
        said = evidence_readiness.of(record)
        assert said["state"] == "unconfirmed" and "evidenceBundle" not in record
        assert said["affectedFiles"] == [TABLE.replace(os.sep, "/")]
        assert rule._client(monkeypatch, root, again).post(
            "/api/bundles/evidence",
            json={"runDirectory": os.path.basename(merged)}).status_code == 409


@pytest.mark.parametrize("control", ["intact", "compressed again"])
def test_the_controls_are_taken_in_silence(tmp_path, monkeypatch, control):
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    run = os.path.basename(merged)
    original = _imported(tmp_path, evidence, run)
    now = _pair(evidence)
    if control == "compressed again":
        now = (now[0], _recompressed_in_place(tmp_path, evidence["bundlePath"]))
        assert now[1] != evidence["bundleSha256"]

    answer, again = _decided(tmp_path, monkeypatch, root, merged)
    assert answer.status_code == 200, answer.text
    assert _pair(answer.json()) == now
    record = again.get(pid).result
    # An intact record may not have been examined at all: nothing asked.
    said = evidence_readiness.of(record) or {"state": "ready"}
    assert said["state"] == "ready" and _pair(record["evidenceBundle"]) == now
    for key in ("discrepancy", "departsFromVerified", "replacementNotCompared"):
        assert key not in said, key
    assert _imported(tmp_path, record["evidenceBundle"], run) == original
    assert archives._archives(merged) == [os.path.basename(evidence["bundlePath"])]
    if control == "compressed again":
        assert [_pair(one) for one in record["unavailableEvidenceBundles"]] == [
            _pair(evidence)]
    else:
        assert not record.get("unavailableEvidenceBundles")


@pytest.mark.parametrize("what", ["compressed again", "made again after a change"])
def test_a_record_without_entries_says_the_replacement_was_not_compared(
        tmp_path, monkeypatch, what):
    """Nothing on the record lists what its archive held: nothing
    contradicts the replacement, and it is taken. The record does not
    pretend a comparison was made."""
    root, pid, merged, evidence = _an_earlier_releases_split_run(
        tmp_path, monkeypatch, with_a_table=True)
    run = os.path.basename(merged)
    _without_entries(_controller(tmp_path), pid)
    if what == "compressed again":
        now = (os.path.realpath(evidence["bundlePath"]),
               _recompressed_in_place(tmp_path, evidence["bundlePath"]))
    else:
        _change(merged, TABLE, "changed")
        now = _pair(_repackaged_in_place(merged, evidence))

    answer, again = _decided(tmp_path, monkeypatch, root, merged)
    assert answer.status_code == 200, answer.text
    assert answer.json()["replacementNotCompared"]["recorded"]["bundleSha256"] == \
        evidence["bundleSha256"]
    for controller in (again, _controller(tmp_path)):
        record = controller.get(pid).result
        said = evidence_readiness.of(record)
        assert said["state"] == "ready" and _pair(record["evidenceBundle"]) == now
        note = said["replacementNotCompared"]
        assert _pair(note["recorded"]) == _pair(evidence)
        assert note["since"] and "could not be compared" in note["reason"]
        assert _pair(evidence) in [
            _pair(one) for one in record["unavailableEvidenceBundles"]]
        fresh = _imported(tmp_path, record["evidenceBundle"], run)
        assert fresh[TABLE] == (VERIFIED if what == "compressed again" else CHANGED)
        # A later decision keeps the note on the same archive.
        controller.store.request_evidence_check(merged)
        controller.run_merge_pass()
        assert evidence_readiness.of(controller.get(pid).result).get(
            "replacementNotCompared") == note
