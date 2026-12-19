"""A person's word is for one receipt.

A run that is not what its retained parts rebuild is packaged only on a
person's word: ``steerlab-server bundle evidence <run> --as-it-stands``.
The command makes the archive, prints its receipt, and leaves a request
for the controller, which is the one writer of a job's record. The request
carried the run directory and a flag, and nothing of the receipt. So when
the directory changed between the command and the controller's pass (the
weights replaced, or removed), the controller packaged the directory again
and put the person's word on that archive: the receipt the person held
imported the weights they had looked at, and the receipt on the record
imported others, or none. The flag was also kept per directory and
combined across requests, so a later request without the word inherited it
(a fourth review of the controller, 2026-12-19, D3).

The request now carries the receipt: the archive's path, its digest, the
run, and when the decision was made. The controller verifies that file has
that digest and adopts that receipt or none. Where the directory has since
changed, the approved archive stays the run's evidence and the record says
what differs (``discrepancy``); a newer version is a new decision. A
request without the word never carries an earlier one to another archive.

Each case imports the receipt the command printed and the receipt on the
record into workspaces of their own, by their recorded digests, and
compares the weights that landed.
"""
import json
import os

import pytest

from steerlab_server.experiment import bundles

import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_a_retry_is_held_to_what_was_verified_not_to_todays_directory as retried
import test_a_verified_archive_is_not_superseded_by_a_run_that_lost_files as verified
import test_one_publication_rule_for_a_runs_archive as rule
import test_sharding as fanout
from test_a_repaired_merge_holds_everything_a_merge_writes import (
    WEIGHTS, _controller)
from test_a_verified_archive_is_not_superseded_by_a_run_that_lost_files import (
    _offer, _pair)

ONE, TWO = b"one", b"two"


def _weights_are(merged, payload):
    with open(os.path.join(merged, WEIGHTS), "wb") as handle:
        handle.write(payload)


def _an_unconfirmed_run(tmp_path, monkeypatch):
    """The reviewed start: a split run an earlier repair recorded
    succeeded, whose weights are then the bytes ``one``. The controller
    says unconfirmed, and the ordinary request is refused."""
    root, shards, parent_id, merged, whole, evidence = archives._succeeded(
        tmp_path, monkeypatch,
        repair_on_record={"added": ["report.json"], "repairedAt": 5.0})
    _weights_are(merged, ONE)
    jobs = _controller(tmp_path)
    jobs._reconcile_shard_parents()
    assert jobs.get(parent_id).result["evidenceReadiness"]["state"] == "unconfirmed"
    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(merged)})
    assert answer.status_code == 409
    return root, parent_id, merged, evidence


def _a_persons_word(tmp_path, monkeypatch, capsys, merged):
    """The real command, at the fixture's store: the receipt it prints."""
    code, out = rule._command(tmp_path, monkeypatch, capsys, merged,
                              "--as-it-stands")
    assert code == 0, out
    return json.loads(out)


def _asked_plainly(tmp_path, merged):
    """A request without the word, left in the store by another process
    (the plain command, or the app's import)."""
    from steerlab_server.api.jobs import DurableJobStore
    DurableJobStore(str(tmp_path / "jobs.sqlite")).request_evidence_check(merged)


def _the_next_controller_passes(tmp_path):
    """The controller that was running is gone. One starts and stops
    before any pass; the request waits in the store for the next."""
    _controller(tmp_path)
    jobs = _controller(tmp_path)
    jobs.run_merge_pass()
    return jobs


def _the_record_names_exactly(tmp_path, jobs, parent_id, merged, evidence,
                              approved, into):
    """The record offers the receipt the command printed, and its import
    is the run the person looked at: the weights ``one``."""
    run = os.path.basename(merged)
    parent = jobs.get(parent_id)
    named = _offer(parent)
    assert named is not None, parent.result.get("evidenceReadiness")
    by_record = archives._imported(tmp_path, named, run, into=into)
    assert retried._weights(by_record) == ONE
    assert _pair(named) == _pair(approved)
    said = parent.result["evidenceReadiness"]
    assert said["state"] == "ready" and _pair(said) == _pair(approved)
    # The word was for one archive, and no other was made.
    assert archives._archives(merged) == sorted(
        os.path.basename(one["bundlePath"]) for one in (evidence, approved))
    assert retried._archives_holding(merged, WEIGHTS, TWO) == []
    rule._pairs_hold(evidence, approved)
    return by_record, said


# --- the reproduction ---------------------------------------------------------------------

@pytest.mark.parametrize("then", ["replaced with two", "removed"])
def test_a_persons_word_is_for_the_receipt_they_were_given(
        tmp_path, monkeypatch, capsys, then):
    """The reviewed case. Between the command and the controller's pass
    the weights are replaced, or removed. The record went ready with the
    person's word on an archive of the directory as it was by then."""
    root, parent_id, merged, evidence = _an_unconfirmed_run(tmp_path, monkeypatch)
    run = os.path.basename(merged)
    approved = _a_persons_word(tmp_path, monkeypatch, capsys, merged)
    if then == "removed":
        os.unlink(os.path.join(merged, WEIGHTS))
    else:
        _weights_are(merged, TWO)
    left = repaired._touched(merged)

    jobs = _the_next_controller_passes(tmp_path)

    by_command = archives._imported(tmp_path, approved, run,
                                    into="what-the-command-gave")
    assert retried._weights(by_command) == ONE
    by_record, said = _the_record_names_exactly(
        tmp_path, jobs, parent_id, merged, evidence, approved,
        "what-the-job-offers")
    assert by_record == by_command
    word = said["acceptedAsItStands"]
    assert (word.get("bundlePath"), word.get("bundleSha256")) == _pair(approved)
    # The record says what the directory holds differently now.
    assert WEIGHTS in said["discrepancy"]["affectedFiles"]
    # What was there is as the test left it, the replaced weights included.
    now = repaired._touched(merged)
    assert {relative: now[relative] for relative in left} == left
    if then == "replaced with two":
        assert now == left and fanout._read(os.path.join(merged, WEIGHTS)) == TWO

    # A controller that starts again: the same receipt, the same word.
    again = _controller(tmp_path)
    again.run_merge_pass()
    _again, after = _the_record_names_exactly(
        tmp_path, again, parent_id, merged, evidence, approved, "after-a-restart")
    assert after["acceptedAsItStands"] == word
    assert WEIGHTS in after["discrepancy"]["affectedFiles"]


def test_a_run_left_alone_after_a_persons_word_is_ready_by_their_receipt(
        tmp_path, monkeypatch, capsys):
    """The control, which already held: nothing changes between the
    command and the pass."""
    root, parent_id, merged, evidence = _an_unconfirmed_run(tmp_path, monkeypatch)
    run = os.path.basename(merged)
    approved = _a_persons_word(tmp_path, monkeypatch, capsys, merged)
    left = repaired._touched(merged)

    jobs = _the_next_controller_passes(tmp_path)

    by_command = archives._imported(tmp_path, approved, run,
                                    into="what-the-command-gave")
    by_record, said = _the_record_names_exactly(
        tmp_path, jobs, parent_id, merged, evidence, approved,
        "what-the-job-offers")
    assert retried._weights(by_command) == ONE and by_record == by_command
    assert said["acceptedAsItStands"]
    assert "discrepancy" not in said
    assert repaired._touched(merged) == left
    again = _controller(tmp_path)
    again.run_merge_pass()
    _the_record_names_exactly(tmp_path, again, parent_id, merged, evidence,
                              approved, "after-a-restart")


def test_the_record_says_which_receipt_a_persons_word_was_for(
        tmp_path, monkeypatch, capsys):
    """The word used to be recorded as a time alone. It names the archive
    it was given for, by path and digest, and when."""
    root, parent_id, merged, evidence = _an_unconfirmed_run(tmp_path, monkeypatch)
    approved = _a_persons_word(tmp_path, monkeypatch, capsys, merged)
    left = repaired._touched(merged)

    jobs = _the_next_controller_passes(tmp_path)

    word = jobs.get(parent_id).result["evidenceReadiness"]["acceptedAsItStands"]
    assert (word.get("bundlePath"), word.get("bundleSha256")) == _pair(approved)
    assert isinstance(word["at"], float)
    # The decision is kept on the record: nothing is written into the run.
    assert repaired._touched(merged) == left


# --- the approved archive is not there to adopt -------------------------------------------

def _altered_in_place(tmp_path, approved, merged):
    """The approved archive at the same path, holding other weights: no
    longer the bytes the receipt names."""
    member = f"runs/{os.path.basename(merged)}/{WEIGHTS}"
    other = archives._repacked(tmp_path, approved["bundlePath"], change=[member])
    os.replace(other, approved["bundlePath"])
    assert bundles.sha256_file(approved["bundlePath"]) != approved["bundleSha256"]


@pytest.mark.parametrize("approved_archive", ["deleted", "altered"])
def test_a_persons_word_is_put_on_no_other_archive_when_theirs_is_gone(
        tmp_path, monkeypatch, capsys, approved_archive):
    """The archive the person approved is deleted, or its bytes altered,
    before the controller's pass. The directory was packaged again and the
    word put on that archive, which nobody was shown."""
    root, parent_id, merged, evidence = _an_unconfirmed_run(tmp_path, monkeypatch)
    approved = _a_persons_word(tmp_path, monkeypatch, capsys, merged)
    if approved_archive == "deleted":
        os.unlink(approved["bundlePath"])
    else:
        _altered_in_place(tmp_path, approved, merged)
    there = archives._archives(merged)
    left = repaired._touched(merged)

    jobs = _the_next_controller_passes(tmp_path)

    for controller in (jobs, _the_next_controller_passes(tmp_path)):
        parent = controller.get(parent_id)
        assert archives._archives(merged) == there, (
            "an archive nobody approved was made of the directory")
        # The word is on the approved bytes or on nothing.
        assert not parent.result["evidenceReadiness"].get("acceptedAsItStands")
        assert _offer(parent) is None
        assert parent.result["evidenceReadiness"]["state"] == "unconfirmed"
        assert repaired._touched(merged) == left
        assert verified._offered_from(controller, root, merged) == []


# --- requests without the word ------------------------------------------------------------

@pytest.mark.parametrize("plain", ["before", "after", "before and after"])
def test_a_plain_request_never_carries_a_persons_word_to_another_archive(
        tmp_path, monkeypatch, capsys, plain):
    """Requests were kept one per directory, with the word combined across
    them: a plain request queued before or after the person's inherited
    it, and the pass applied it to whatever the directory held by then."""
    root, parent_id, merged, evidence = _an_unconfirmed_run(tmp_path, monkeypatch)
    run = os.path.basename(merged)
    if "before" in plain:
        _asked_plainly(tmp_path, merged)
    approved = _a_persons_word(tmp_path, monkeypatch, capsys, merged)
    _weights_are(merged, TWO)
    if "after" in plain:
        _asked_plainly(tmp_path, merged)
    left = repaired._touched(merged)

    jobs = _the_next_controller_passes(tmp_path)

    by_command = archives._imported(tmp_path, approved, run,
                                    into="what-the-command-gave")
    by_record, said = _the_record_names_exactly(
        tmp_path, jobs, parent_id, merged, evidence, approved,
        "what-the-job-offers")
    assert by_record == by_command
    word = said["acceptedAsItStands"]
    assert (word.get("bundlePath"), word.get("bundleSha256")) == _pair(approved)
    assert repaired._touched(merged) == left
    # Every request was answered: a later pass and a restart change nothing.
    jobs.run_merge_pass()
    again = _controller(tmp_path)
    again.run_merge_pass()
    _the_record_names_exactly(tmp_path, again, parent_id, merged, evidence,
                              approved, "after-a-restart")


# --- after the word was taken -------------------------------------------------------------

def _adopted(tmp_path, monkeypatch, capsys):
    """A person's word, taken by the controller with nothing changed in
    between. The weights are then replaced."""
    root, parent_id, merged, evidence = _an_unconfirmed_run(tmp_path, monkeypatch)
    approved = _a_persons_word(tmp_path, monkeypatch, capsys, merged)
    jobs = _the_next_controller_passes(tmp_path)
    assert _pair(jobs.get(parent_id).result["evidenceBundle"]) == _pair(approved)
    _weights_are(merged, TWO)
    return root, parent_id, merged, evidence, approved


def test_a_plain_request_after_the_run_changed_again_makes_no_archive_of_it(
        tmp_path, monkeypatch, capsys):
    """The record names the approved archive; the directory then changes
    again, and a request without the word is left in the store. The pass
    used to publish an archive of the changed directory and name it,
    ready: a version nobody decided on."""
    root, parent_id, merged, evidence, approved = _adopted(
        tmp_path, monkeypatch, capsys)
    left = repaired._touched(merged)
    _asked_plainly(tmp_path, merged)

    jobs = _the_next_controller_passes(tmp_path)

    _by_record, said = _the_record_names_exactly(
        tmp_path, jobs, parent_id, merged, evidence, approved,
        "what-the-job-offers")
    word = said["acceptedAsItStands"]
    assert (word.get("bundlePath"), word.get("bundleSha256")) == _pair(approved)
    assert WEIGHTS in said["discrepancy"]["affectedFiles"]
    assert repaired._touched(merged) == left
    assert verified._offered_from(jobs, root, merged) == [
        os.path.basename(approved["bundlePath"])]


def test_the_plain_command_after_the_run_changed_again_answers_the_approved_receipt(
        tmp_path, monkeypatch, capsys):
    """The same, asked by the plain command: it answers the receipt the
    person approved, says what the directory holds differently, and makes
    nothing. A newer version is a new decision, asked for with the word."""
    root, parent_id, merged, evidence, approved = _adopted(
        tmp_path, monkeypatch, capsys)
    left = repaired._touched(merged)

    code, out = rule._command(tmp_path, monkeypatch, capsys, merged)

    assert archives._archives(merged) == sorted(
        os.path.basename(one["bundlePath"]) for one in (evidence, approved))
    assert code == 0, out
    answered = json.loads(out)
    assert _pair(answered) == _pair(approved) and answered["reused"] is True
    assert WEIGHTS in answered["discrepancy"]["affectedFiles"]
    assert retried._weights(archives._imported(
        tmp_path, answered, os.path.basename(merged),
        into="what-was-answered")) == ONE
    assert repaired._touched(merged) == left
    jobs = _the_next_controller_passes(tmp_path)
    _the_record_names_exactly(tmp_path, jobs, parent_id, merged, evidence,
                              approved, "what-the-job-offers")
