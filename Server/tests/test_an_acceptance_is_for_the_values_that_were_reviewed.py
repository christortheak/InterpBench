"""An acceptance of a mixed environment is for the values that were reviewed.

The acceptance kept the NAMES of what differed ("card") and nothing of what
was shown under them. A shard that then ran again on another card, or two
shards whose cards changed places, still differed in "card", so the merge
went through on an acceptance of values nobody had seen.

What a held merge shows (which shards state what, under each name it asks
about, and which conditions each shard ran) now has one name, ``review``,
carried by the held record. The acceptance records it, and the merge is held
again when what the shards now show is not what was reviewed. A client may
send the ``review`` it showed with its acceptance, and the engine refuses
one that is no longer what the merge waits on.
"""
import json
import os

import httpx
import pytest

from steerlab_server.api.jobs import MergeAcceptRefused
from steerlab_server.experiment import sharding

import test_a_merged_runs_methods_say_what_its_shards_ran_under as merged
import test_manual_resubmit as routes
import test_sharding as fanout
import test_shards_under_different_environments_are_held_until_accepted as held


def _review(waits):
    return sharding.review_of(waits.differences, waits.needs_acceptance,
                              waits.shard_conditions)


# --- the name of what was shown -----------------------------------------------------------

def test_what_a_held_merge_shows_has_one_name(tmp_path, monkeypatch):
    root, name, shards = held._two_cards(tmp_path, monkeypatch)
    waits = held._held(name, shards, root)
    assert waits.review == _review(waits) and len(waits.review) == 64
    # The same shards, asked again, show the same thing.
    assert held._held(name, shards, root).review == waits.review
    # Another value under the same name is another thing shown, and so is
    # the same two values on the other shards.
    merged._edit_substrate(shards[1], gpu="card C")
    other = held._held(name, shards, root)
    assert other.needs_acceptance == waits.needs_acceptance == ["card"]
    assert other.review != waits.review
    merged._edit_substrate(shards[0], gpu="card B")
    merged._edit_substrate(shards[1], gpu="card A")
    swapped = held._held(name, shards, root)
    assert swapped.review not in (waits.review, other.review)


def test_what_the_merge_records_without_asking_is_no_part_of_it(tmp_path, monkeypatch):
    root, name, shards = held._two_cards(tmp_path, monkeypatch)
    before = held._held(name, shards, root).review
    merged._edit_substrate(shards[1], platform="another-build")
    assert held._held(name, shards, root).review == before


@pytest.mark.parametrize("record", [
    (None, None, None), (7, 7, 7), ({"card": object()}, ["card", 7], [object()])])
def test_no_shape_of_a_record_stops_it_being_named(record):
    assert len(sharding.review_of(*record)) == 64


# --- the merge ----------------------------------------------------------------------------

def _accepted(waits, **changed):
    return {"at": "2026-01-02T03:04:05Z", "differences": list(waits.needs_acceptance),
            "review": waits.review, **changed}


def test_an_acceptance_merges_what_was_reviewed(tmp_path, monkeypatch):
    root, name, shards = held._two_cards(tmp_path, monkeypatch)
    waits = held._held(name, shards, root)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=_accepted(waits))
    assert held._note(run)["accepted"] == _accepted(waits)


@pytest.mark.parametrize("change", [
    [(1, "card C")],                       # another value under the same name
    [(0, "card B"), (1, "card A")],        # the same values, on the other shards
])
def test_an_acceptance_does_not_merge_values_that_were_not_reviewed(
        tmp_path, monkeypatch, change):
    root, name, shards = held._two_cards(tmp_path, monkeypatch)
    waits = held._held(name, shards, root)
    for index, card in change:
        merged._edit_substrate(shards[index], gpu=card)
    again = held._held(name, shards, root, accept_mixed_environment=_accepted(waits))
    assert again.needs_acceptance == ["card"] and again.review != waits.review


def test_an_acceptance_given_now_records_what_it_was_given_for(tmp_path, monkeypatch):
    root, name, shards = held._two_cards(tmp_path, monkeypatch)
    waits = held._held(name, shards, root)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)
    assert held._note(run)["accepted"]["review"] == waits.review


def test_a_half_written_accepted_merge_whose_shards_changed_is_not_finished(
        tmp_path, monkeypatch):
    root, name, shards = held._two_cards(tmp_path, monkeypatch)
    run = sharding.merge_shard_runs(name, shards, root=root,
                                    accept_mixed_environment=True)

    def also_the_record(config):
        # Even a stamp that was made to state the new value: the acceptance
        # on it was given for the old one.
        config["notes"]["shardEnvironment"]["differs"]["card"][1]["value"] = "card C"
    merged._half_written(run, also_the_record)
    merged._edit_substrate(shards[1], gpu="card C")
    with pytest.raises(sharding.ShardMergeError) as refused:
        sharding.complete_merged_run(name, run, shards, root=root)
    # The stamp does record an acceptance, and the refusal does not say
    # otherwise.
    assert str(refused.value) == (
        f"merged run {run} cannot be completed in place: its shards did not "
        "all run under one environment (card), and the acceptance its stamp "
        "records was given for other values than the shards now show")
    assert not os.path.exists(os.path.join(run, "report.json"))


# --- the job ------------------------------------------------------------------------------

def test_the_held_record_and_the_acceptance_carry_it(tmp_path, monkeypatch):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    waiting = parent.result["mergeHeld"]
    assert waiting["review"] == sharding.review_of(
        waiting["differences"], waiting["needsAcceptance"], waiting["shardConditions"])
    jobs.accept_mixed_merge(parent.id)
    assert jobs.get(parent.id).result["mergeAccepted"]["review"] == waiting["review"]
    assert jobs._reconcile_shard_parents() == 1
    done = jobs.get(parent.id)
    assert done.status == "succeeded"
    assert held._note(done.result["runDirectory"])["accepted"]["review"] == waiting["review"]


@pytest.mark.parametrize("change", [[(1, "card C")], [(0, "card B"), (1, "card A")]])
def test_shards_that_changed_after_the_acceptance_are_held_again(
        tmp_path, monkeypatch, change):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    reviewed = parent.result["mergeHeld"]["review"]
    jobs.accept_mixed_merge(parent.id)
    for index, card in change:
        merged._edit_substrate(held._shards_of(jobs, parent)[index], gpu=card)
    assert jobs._reconcile_shard_parents() == 1
    again = jobs.get(parent.id)
    assert again.status == "failed"
    assert again.result["mergeHeld"]["needsAcceptance"] == ["card"]
    assert again.result["mergeHeld"]["review"] != reviewed
    assert "mergeAccepted" not in again.result
    assert "runDirectory" not in again.result
    assert any("accepted earlier" in line for line in again.all_logs())
    # Reviewed again, it merges.
    jobs.accept_mixed_merge(parent.id)
    assert jobs._reconcile_shard_parents() == 1
    assert jobs.get(parent.id).status == "succeeded"


def test_an_acceptance_outlasts_a_restart_when_nothing_changed(tmp_path, monkeypatch):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    jobs.accept_mixed_merge(parent.id)
    second = fanout._manager(tmp_path)
    assert second._reconcile_shard_parents() == 1
    assert second.get(parent.id).status == "succeeded"


def test_an_acceptance_of_something_else_than_the_merge_waits_on_is_refused(
        tmp_path, monkeypatch):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    with pytest.raises(MergeAcceptRefused, match="is not what was reviewed"):
        jobs.accept_mixed_merge(parent.id, review="0" * 64)
    assert jobs.get(parent.id).status == "failed"
    assert "mergeHeld" in jobs.get(parent.id).result
    jobs.accept_mixed_merge(parent.id, review=parent.result["mergeHeld"]["review"])
    assert jobs.get(parent.id).status == "merging"


def test_a_held_record_from_before_it_was_named_is_named_from_what_it_shows(
        tmp_path, monkeypatch):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    waiting = parent.result["mergeHeld"]
    named = waiting.pop("review")
    with pytest.raises(MergeAcceptRefused, match="is not what was reviewed"):
        jobs.accept_mixed_merge(parent.id, review="0" * 64)
    jobs.accept_mixed_merge(parent.id, review=named)
    assert jobs.get(parent.id).result["mergeAccepted"]["review"] == named


# --- the request --------------------------------------------------------------------------

def test_the_route_takes_the_review_and_refuses_another(tmp_path, monkeypatch):
    client, state = routes._route_client(tmp_path, monkeypatch)
    jobs, parent = held._held_parent(tmp_path, monkeypatch, jobs=state.jobs)
    url = f"/api/jobs/{parent.id}/merge"
    stale = client.post(url, json={"acceptMixedEnvironment": True, "review": "0" * 64})
    assert stale.status_code == 409
    assert stale.json()["code"] == "mergeAcceptRefused"
    assert "is not what was reviewed" in stale.json()["detail"]
    assert jobs.get(parent.id).status == "failed"
    assert client.post(url, json={"acceptMixedEnvironment": True,
                                  "review": 7}).status_code == 400
    assert jobs.get(parent.id).status == "failed"
    accepted = client.post(url, json={"acceptMixedEnvironment": True,
                                      "review": parent.result["mergeHeld"]["review"]})
    assert accepted.status_code == 200 and accepted.json()["status"] == "merging"


def test_the_python_client_sends_the_review_it_read(monkeypatch, capsys):
    record = json.loads(json.dumps(held.HELD_RECORD))
    record["result"]["mergeHeld"]["review"] = "ab" * 32

    def accept(request):
        assert json.loads(request.content) == {
            "acceptMixedEnvironment": True, "review": "ab" * 32}
        return httpx.Response(200, json={"ok": True, "jobId": "job-7",
                                         "status": "merging", "accepted": ["card"]})

    code, done, _sent = held._client(monkeypatch, capsys, record, "merge", "job-7",
                                     "--accept-mixed-environment", accept=accept)
    assert code == 0 and done["changed"] is True


def test_the_engines_command_records_the_review_it_read(tmp_path, monkeypatch, capsys):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    reviewed = parent.result["mergeHeld"]["review"]
    code, _accepted_ = held._engine(monkeypatch, tmp_path, capsys, parent.id,
                                    "--accept-mixed-environment")
    assert code == 0
    [(asked, _at, review)] = jobs.store.merge_acceptance_requests()
    assert (asked, review) == (parent.id, reviewed)
    # What the merge waits on changes before the controller's next pass: a
    # merge was tried again and held on other values.
    waiting = jobs.get(parent.id)
    waiting.result = {**waiting.result,
                      "mergeHeld": {**waiting.result["mergeHeld"], "review": "0" * 64}}
    jobs.store.update(waiting)
    jobs._reconcile_shard_parents()
    after = jobs.get(parent.id)
    assert after.status == "failed" and "mergeAccepted" not in after.result
    assert any("a recorded acceptance was not applied" in line
               and "is not what was reviewed" in line for line in after.all_logs())
    assert jobs.store.merge_acceptance_requests() == []


def test_a_request_table_from_before_the_review_is_read(tmp_path, monkeypatch):
    import sqlite3
    path = tmp_path / "jobs.sqlite"
    monkeypatch.setenv("STEERLAB_JOBS_DB", str(path))
    jobs = fanout._manager(tmp_path)
    with sqlite3.connect(jobs.store.path) as conn:
        conn.execute("DROP TABLE merge_acceptance_requests")
        conn.execute("CREATE TABLE merge_acceptance_requests ("
                     "job_id TEXT PRIMARY KEY, requested_at REAL NOT NULL)")
        conn.execute("INSERT INTO merge_acceptance_requests VALUES ('job-1', 5.0)")
    again = fanout._manager(tmp_path)
    assert again.store.merge_acceptance_requests() == [("job-1", 5.0, None)]
    assert again.store.request_merge_acceptance("job-2", review="ab")
    assert again.store.merge_acceptance_requests()[1][2] == "ab"


def test_a_job_marked_accepted_with_no_acceptance_on_record_is_held(tmp_path, monkeypatch):
    """Only ``accept_mixed_merge`` marks a job, and it records what was
    accepted beside the mark. A mark alone accepts nothing: it would merge
    whatever the shards show."""
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    jobs.accept_mixed_merge(parent.id)
    waiting = jobs.get(parent.id)
    waiting.result = {key: value for key, value in waiting.result.items()
                      if key != "mergeAccepted"}
    jobs.store.update(waiting)
    assert jobs._reconcile_shard_parents() == 1
    again = jobs.get(parent.id)
    assert again.status == "failed" and "mergeHeld" in again.result
    assert "runDirectory" not in again.result
    assert "acceptMixedEnvironment" not in again.requested_resources["shardMerge"]
