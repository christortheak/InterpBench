"""The listings offer the archive the record names, and no other.

The run listing (``GET /api/runs``) and the housekeeping status chose a
run's evidence by the name rule alone: the highest generation in the
directory. A record does not always end on the highest generation. An
archive a person asked for as it stands and that was altered before the
controller came to it is rightly not adopted; a directory that lost what
was verified keeps the earlier archive as its evidence. In both the record
named one archive and the listings offered another, and the app's
automatic import and its Results page read the listings (an independent
review of the controller, 2026-12-19).

Where a succeeded job's record names an archive of a run, that archive is
what every listing offers for the run, and every other complete archive
there is listed apart, as not its evidence. Beside that: the command says
nothing of the controller that the controller then does not do, an
archive that is already the answer is answered and not made again, and a
record never lists as superseded the archive it names.
"""
import gzip
import json
import os
import threading

from steerlab_server.api import housekeeping
from steerlab_server.experiment import bundles

import test_a_repaired_merge_holds_everything_a_merge_writes as repaired
import test_a_repaired_runs_archive_is_the_repaired_run as archives
import test_a_retry_is_held_to_what_was_verified_not_to_todays_directory as retry
import test_a_superseded_archive_is_offered_nowhere as offered
import test_one_publication_rule_for_a_runs_archive as rule
import test_what_was_verified_is_kept_outside_the_run as kept
from test_a_repaired_merge_holds_everything_a_merge_writes import WEIGHTS, _controller

SUFFIX = ".evidence-bundle.tar.gz"
N = [0]


def _pair(reference):
    return (os.path.realpath(reference["bundlePath"]), reference["bundleSha256"])


def _holds(tmp_path, reference, run):
    N[0] += 1
    return archives._imported(tmp_path, reference, os.path.basename(run),
                              into=f"apart-{N[0]}")


def _offered_for(monkeypatch, jobs, root, run):
    """What each listing offers as the evidence of ``run``: the run
    listing's ``evidenceBundle``, the first archive among its ``files``
    (what the app released before that field takes), and what housekeeping
    offers and sets apart in that directory, all by file name."""
    listed = rule._listed(rule._client(monkeypatch, root, jobs), os.path.basename(run))
    names = [name for name in listed["files"] if name.endswith(SUFFIX)]
    here = os.path.realpath(run)
    roots = offered._roots(root)
    return {
        "evidenceBundle": listed["evidenceBundle"],
        "first": names[0] if names else None,
        "housekeeping": sorted(
            os.path.basename(one["path"])
            for one in housekeeping.scan_evidence_bundles(jobs=jobs, roots=roots)
            if os.path.dirname(one["path"]) == here),
        "apart": {
            os.path.basename(one["path"]): one.get("supersededBy")
            for one in housekeeping.scan_superseded_evidence_bundles(
                jobs=jobs, roots=roots)
            if os.path.dirname(one["path"]) == here}}


def _a_verified_run_then_taken_as_it_stands(tmp_path, monkeypatch, capsys):
    """A split run whose record names a verified archive. Its weights were
    then changed, and a person packaged it as it stands: the command made a
    second archive, and the controller has not come to it yet."""
    root, _shards, pid, merged, whole, evidence = archives._succeeded(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(merged)})
    assert answer.status_code == 200
    assert _pair(jobs.get(pid).result["evidenceBundle"]) == _pair(evidence)
    with open(os.path.join(merged, WEIGHTS), "wb") as handle:
        handle.write(b"one")
    code, out = rule._command(tmp_path, monkeypatch, capsys, merged, "--as-it-stands")
    assert code == 0
    word = json.loads(out)
    assert _pair(word) != _pair(evidence)
    return root, pid, merged, whole, evidence, word


def test_an_archive_that_is_not_adopted_is_offered_by_no_listing(
        tmp_path, monkeypatch, capsys):
    root, pid, merged, _whole, evidence, word = (
        _a_verified_run_then_taken_as_it_stands(tmp_path, monkeypatch, capsys))
    first, second = (os.path.basename(one["bundlePath"]) for one in (evidence, word))
    # Before the controller comes to the word, the record names the first.
    waiting = _controller(tmp_path)
    assert _offered_for(monkeypatch, waiting, root, merged) == {
        "evidenceBundle": first, "first": first, "housekeeping": [first],
        "apart": {second: first}}
    # The archive the word was for is compressed again before the pass: it
    # is not the bytes the person was given, and is rightly not adopted.
    with gzip.open(word["bundlePath"], "rb") as handle:
        raw = handle.read()
    with open(word["bundlePath"], "wb") as plain:
        with gzip.GzipFile(fileobj=plain, mode="wb", mtime=5) as handle:
            handle.write(raw)
    jobs = _controller(tmp_path)
    jobs.run_merge_pass()
    record = jobs.get(pid).result
    assert _pair(record["evidenceBundle"]) == _pair(evidence)
    assert _offered_for(monkeypatch, jobs, root, merged) == {
        "evidenceBundle": first, "first": first, "housekeeping": [first],
        "apart": {second: first}}


def test_an_archive_that_is_adopted_is_what_every_listing_offers(
        tmp_path, monkeypatch, capsys):
    """A control: the word is taken up, and the listings follow."""
    root, pid, merged, _whole, evidence, word = (
        _a_verified_run_then_taken_as_it_stands(tmp_path, monkeypatch, capsys))
    first, second = (os.path.basename(one["bundlePath"]) for one in (evidence, word))
    jobs = _controller(tmp_path)
    jobs.run_merge_pass()
    assert _pair(jobs.get(pid).result["evidenceBundle"]) == _pair(word)
    assert _offered_for(monkeypatch, jobs, root, merged) == {
        "evidenceBundle": second, "first": second, "housekeeping": [second],
        "apart": {first: second}}


def test_the_command_promises_only_what_the_controller_then_does(
        tmp_path, monkeypatch, capsys):
    """A word was given for an archive, the directory was then put back as
    it had been verified, and the command was run plainly before the
    controller's pass. The command said the controller would bring the
    record into line with a third archive, and the record ended on the
    second, with the listings offering the third."""
    root, pid, merged, whole, evidence, word = (
        _a_verified_run_then_taken_as_it_stands(tmp_path, monkeypatch, capsys))
    with open(os.path.join(merged, WEIGHTS), "wb") as handle:
        handle.write(whole[WEIGHTS])
    before = archives._archives(merged)

    code, out = rule._command(tmp_path, monkeypatch, capsys, merged)
    assert code == 0
    plain = json.loads(out)
    # The word still stands, and the answer is the archive it was for,
    # with what the directory holds otherwise said.
    assert _pair(plain) == _pair(word)
    assert plain["discrepancy"]["affectedFiles"] == [WEIGHTS]
    assert archives._archives(merged) == before

    for _restart in range(2):
        jobs = _controller(tmp_path)
        jobs.run_merge_pass()
        record = jobs.get(pid).result
        assert _pair(record["evidenceBundle"]) == _pair(plain)
        assert record["evidenceReadiness"]["acceptedAsItStands"][
            "bundleSha256"] == word["bundleSha256"]
        name = os.path.basename(plain["bundlePath"])
        offer = _offered_for(monkeypatch, jobs, root, merged)
        assert (offer["evidenceBundle"], offer["first"], offer["housekeeping"]) == (
            name, name, [name])
        assert archives._archives(merged) == before
    assert _holds(tmp_path, record["evidenceBundle"], merged)[WEIGHTS] == b"one"


def test_the_archive_the_record_names_is_answered_and_not_made_again(
        tmp_path, monkeypatch, capsys):
    """The record names the first archive and the directory is what that
    archive holds. A later archive of the run is there and is not its
    evidence (it was altered before it could be adopted). The publisher
    looked at the highest generation alone, found it was not the run, and
    made a third archive with the first one's content."""
    root, pid, merged, whole, evidence, word = (
        _a_verified_run_then_taken_as_it_stands(tmp_path, monkeypatch, capsys))
    with gzip.open(word["bundlePath"], "rb") as handle:
        raw = handle.read()
    with open(word["bundlePath"], "wb") as plain:
        with gzip.GzipFile(fileobj=plain, mode="wb", mtime=5) as handle:
            handle.write(raw)
    jobs = _controller(tmp_path)
    jobs.run_merge_pass()
    with open(os.path.join(merged, WEIGHTS), "wb") as handle:
        handle.write(whole[WEIGHTS])
    before = archives._archives(merged)

    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(merged)})
    assert answer.status_code == 200, answer.text
    assert _pair(answer.json()) == _pair(evidence)
    assert answer.json()["reused"] is True and "discrepancy" not in answer.json()
    jobs.run_merge_pass()
    assert _pair(jobs.get(pid).result["evidenceBundle"]) == _pair(evidence)
    assert archives._archives(merged) == before


def test_a_record_does_not_list_as_superseded_the_archive_it_names(
        tmp_path, monkeypatch):
    """A record the earlier build could leave: it names an archive and
    lists the same pair as superseded. The next decision takes it out of
    the list; the other entry stays."""
    root, job_id, run, _whole, first = kept._a_run_one_record_names(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    job = jobs.get(job_id)
    # Another archive the record lists as superseded: a file that is
    # there, under the digest it has (kept apart from the run, so that it
    # is no archive of the run by its name).
    apart = bundles.package_evidence(
        run, output_path=str(tmp_path / "kept-apart" / "earlier.tar.gz"))
    other = {"bundlePath": apart["bundlePath"],
             "bundleSha256": apart["bundleSha256"], "supersededAt": 1.0,
             "reasons": ["earlier"]}
    job.result = {**job.result, "supersededEvidenceBundles": [
        {"bundlePath": first["bundlePath"], "bundleSha256": first["bundleSha256"],
         "supersededAt": 1.0, "reasons": ["a later archive of the run is its evidence"]},
        other]}
    jobs.store.update(job)
    jobs.store.request_evidence_check(run)
    jobs.run_merge_pass()
    record = _controller(tmp_path).get(job_id).result
    assert _pair(record["evidenceBundle"]) == _pair(first)
    assert [(one["bundlePath"], one["bundleSha256"])
            for one in record["supersededEvidenceBundles"]] == [
        (other["bundlePath"], other["bundleSha256"])]


def test_two_deciders_at_once_publish_one_archive_for_one_change(
        tmp_path, monkeypatch):
    """Two controllers decide one run whose directory gained a file. Each
    found no archive that held it and made a candidate; the second took
    the next name and published a duplicate, which the record named, with
    the first in no list on the record."""
    jobs, pid, merged, pipeline, _whole, _made = rule._a_continuation_has_ended(
        tmp_path, monkeypatch, later_stage="whole")
    jobs._reconcile_shard_parents()
    first = dict(jobs.get(pid).result["evidenceBundle"])
    stamp = os.path.basename(merged).split("-exp-")[0]
    later = os.path.join(os.path.dirname(merged), f"{stamp}-exp-pipewhole-analyze")
    with open(os.path.join(later, "tables", "late.csv"), "w") as handle:
        handle.write("b,1\n")
    one, two = _controller(tmp_path), _controller(tmp_path)
    one.store.request_evidence_check(pipeline)
    together = threading.Barrier(2)
    real = bundles.package_evidence

    def held(directory, **kwargs):
        # Both candidates are being made at once, or the test fails: it
        # does not pass by one decider finishing before the other began.
        together.wait(timeout=20)
        return real(directory, **kwargs)
    monkeypatch.setattr(bundles, "package_evidence", held)
    errors = []

    def decide(controller):
        try:
            controller._settle_evidence(controller.get(pid))
        except Exception as exc:  # noqa: BLE001 - shown by the assertion
            errors.append(repr(exc))
    deciders = [threading.Thread(target=decide, args=(each,)) for each in (one, two)]
    for decider in deciders:
        decider.start()
    for decider in deciders:
        decider.join(timeout=60)
    assert errors == []
    names = archives._archives(pipeline)
    assert len(names) == 2, names
    record = _controller(tmp_path).get(pid).result
    assert record["evidenceBundle"]["bundlePath"] != first["bundlePath"]
    assert bundles.sha256_file(record["evidenceBundle"]["bundlePath"]) == record[
        "evidenceBundle"]["bundleSha256"]
    assert not [name for name in os.listdir(pipeline) if name.endswith(".publishing")]


def test_a_stale_digest_one_level_down_is_listed_as_no_longer_to_be_had(
        tmp_path, monkeypatch, capsys):
    """The record names its archive under the right digest at the root and
    under another one level down. The repair brings every place to one
    pair; the pair that is gone is history, and is listed as such."""
    root, job_id, run, _whole, first = kept._a_run_one_record_names(
        tmp_path, monkeypatch)
    jobs = _controller(tmp_path)
    job = jobs.get(job_id)
    job.result = {**job.result, "runResult": {
        "runDirectory": run,
        "evidenceBundle": {**first, "bundleSha256": "b" * 64}}}
    jobs.store.update(job)

    code, _out = rule._command(tmp_path, monkeypatch, capsys, run)
    assert code == 0
    controller = _controller(tmp_path)
    controller.run_merge_pass()
    record = controller.get(job_id).result
    assert _pair(record["evidenceBundle"]) == _pair(first)
    assert _pair(record["runResult"]["evidenceBundle"]) == _pair(first)
    assert [(one["bundlePath"], one["bundleSha256"])
            for one in record["unavailableEvidenceBundles"]] == [
        (first["bundlePath"], "b" * 64)]


def test_a_refusal_while_the_server_is_trying_again_says_what_the_server_does(
        tmp_path, monkeypatch, capsys):
    """A split run's record says ``retrying``, and a verified file is lost
    again before the retry. A request then was refused with advice to put
    the file back, while the server itself puts it back from the run's
    parts on its next retry. The refusal says what the server is about to
    do, and the server then does it."""
    jobs, root, parent_id, merged, whole, _stale, _before = (
        retry._a_repair_whose_archive_could_not_be_written(tmp_path, monkeypatch))
    os.unlink(os.path.join(merged, WEIGHTS))

    code, out = rule._command(tmp_path, monkeypatch, capsys, merged)
    assert code == 65
    said = json.loads(out)
    assert said["evidenceReadiness"]["state"] == "retrying"
    assert "trying again on its own" in said["message"]
    assert "retained parts" in said["message"]

    answer = rule._client(monkeypatch, root, jobs).post(
        "/api/bundles/evidence", json={"runDirectory": os.path.basename(merged)})
    assert answer.status_code == 409, answer.text
    assert answer.json()["evidenceReadiness"]["state"] == "retrying"
    assert "trying again on its own" in answer.json()["detail"]
    assert "retained parts" in answer.json()["detail"]
    assert not os.path.exists(os.path.join(merged, WEIGHTS))

    again = retry._restarted(tmp_path)
    record = again.get(parent_id).result
    assert record["evidenceReadiness"]["state"] == "ready"
    assert _holds(tmp_path, record["evidenceBundle"], merged)[WEIGHTS] == whole[WEIGHTS]
