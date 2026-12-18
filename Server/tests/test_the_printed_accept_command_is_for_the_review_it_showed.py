"""The accept command a held merge prints is for the review it showed.

A held merge is accepted for the values that were shown (``review``, the
name of what the merge waits on). The app's sheet keeps the review it
displayed, and a caller of the route can send it. The command lines did
not: each printed ``... --accept-mixed-environment`` with the job's id
alone, and running it read the job again and accepted whatever it then
waited on. So a command copied from a preview of cards A and B, run after
the merge had come to wait on cards A and C, accepted A and C unseen.

Each command line now prints ``--review <name>`` in the command, and an
acceptance that carries one is for that review only: when the merge waits
on something else, nothing is accepted, the answer says what it waits on
now, and prints the command for that.
"""
import json

import httpx
import pytest

from steerlab_server.experiment import sharding

import test_a_merged_runs_methods_say_what_its_shards_ran_under as merged
import test_shards_under_different_environments_are_held_until_accepted as held

ACCEPT = "--accept-mixed-environment"


def _named(record):
    waits = record["result"]["mergeHeld"]
    return waits.get("review") or sharding.review_of(
        waits.get("differences"), waits.get("needsAcceptance"),
        waits.get("shardConditions"))


def _record(**cards):
    """The held record, optionally with shard 1 on another card."""
    record = json.loads(json.dumps(held.HELD_RECORD))
    if cards:
        record["result"]["mergeHeld"]["differences"] = {"card": [
            {"shards": [0], "value": "card A"},
            {"shards": [1], "value": cards["second"]}]}
    return record


@pytest.mark.parametrize("value, is_one", [
    ("ab" * 32, True), ("0123456789abcdef" * 4, True),
    ("ab" * 31, False), ("ab" * 33, False), ("abcd", False), ("", False),
    ("AB" * 32, False), ("g" * 64, False), (" " + "ab" * 32, False),
    (None, False), (7, False), (["ab" * 32], False),
])
def test_a_reviews_name_is_64_lowercase_hexadecimal_digits(value, is_one):
    assert sharding.is_review(value) is is_one


@pytest.mark.parametrize("record", [None, "held", 7, [], {}, {"review": 7},
                                    {"review": "", "differences": "x"}])
def test_no_shape_of_a_record_stops_its_review_being_named(record):
    named = sharding.review_named(record)
    assert sharding.is_review(named)
    assert sharding.accept_flags(record) == f"{ACCEPT} --review {named}"
    assert "waits on" in sharding.review_changed_account("job-7", "ab" * 32, record)


@pytest.mark.parametrize("review", ["v2:abc", "AB" * 32, "ab" * 33, "abcd"])
def test_a_review_of_another_form_is_named_as_it_is_and_gets_the_flag_alone(review):
    """Another engine's record: the name is its own (the controller compares
    with it), and the printed command is one ``--review`` would not refuse."""
    record = {"review": review, "needsAcceptance": ["card"]}
    assert sharding.review_named(record) == review
    assert sharding.accept_flags(record) == ACCEPT


# --- the Python client ------------------------------------------------------------------

def _client_command(record):
    return (f"steerlab runner merge job-7 {ACCEPT} --review {_named(record)} "
            f"--runner {held.ENDPOINT}")


def test_the_python_clients_preview_prints_the_command_for_what_it_showed(
        monkeypatch, capsys):
    record = _record()
    code, shown, sent = held._client(monkeypatch, capsys, record, "merge", "job-7")
    assert code == 11
    assert shown["error"]["repairAction"] == _client_command(record)
    assert len(_named(record)) == 64
    assert not [request for request in sent if request[0] == "POST"]


def test_the_python_clients_printed_command_sends_the_review_it_names(
        monkeypatch, capsys):
    record = _record()

    def accept(request):
        assert json.loads(request.content) == {
            "acceptMixedEnvironment": True, "review": _named(record)}
        return httpx.Response(200, json={"ok": True, "jobId": "job-7",
                                         "status": "merging", "accepted": ["card"]})

    code, done, _sent = held._client(
        monkeypatch, capsys, record, "merge", "job-7", ACCEPT,
        "--review", _named(record), accept=accept)
    assert code == 0 and done["changed"] is True


def test_the_python_clients_command_from_an_earlier_preview_accepts_nothing(
        monkeypatch, capsys):
    """Copied from a preview of cards A and B; the merge now waits on A and C."""
    earlier, now = _record(), _record(second="card C")
    assert _named(earlier) != _named(now)
    code, answer, sent = held._client(
        monkeypatch, capsys, now, "merge", "job-7", ACCEPT,
        "--review", _named(earlier))
    assert code == 11 and answer["state"] == "needsApproval"
    assert answer["changed"] is False
    assert answer["error"]["code"] == "mergeReviewChanged"
    assert not [request for request in sent if request[0] == "POST"]
    # It says the merge waits on something else, what that is, and the
    # command for it.
    assert "is not what was reviewed" in answer["message"]
    assert "card: card A (shard 0), card C (shard 1)" in answer["message"]
    assert "Nothing was sent" in answer["message"]
    assert answer["error"]["repairAction"] == _client_command(now)
    assert answer["result"]["mergeHeld"] == now["result"]["mergeHeld"]


def _asked(monkeypatch, capsys, record, *argv, accept=None):
    """``held._client``, for a test that asks more than once: its stand-in
    for the runner is taken down again after each call."""
    with monkeypatch.context() as once:
        return held._client(once, capsys, record, *argv, accept=accept)


@pytest.mark.parametrize("flags, says", [
    (("--review", "ab" * 32), ACCEPT),
    ((ACCEPT, "--review", "not-a-review"), "--review"),
    ((ACCEPT, "--review", "AB" * 32), "--review"),
    ((ACCEPT, "--review", "abcd"), "--review"),
    ((ACCEPT, "--review", "ab" * 32, "--review", "cd" * 32), "given once"),
    ((ACCEPT, "--review", "ab" * 32, "--review", "ab" * 32), "given once"),
])
def test_the_python_client_refuses_a_review_it_cannot_use(
        monkeypatch, capsys, flags, says):
    """Before anything is asked of the runner: the same answer whatever the
    job is, one that is not waiting included."""
    for record in (_record(), {"id": "job-7", "status": "succeeded", "result": {}}):
        code, answer, sent = _asked(
            monkeypatch, capsys, record, "merge", "job-7", *flags)
        assert code == 64 and answer["state"] == "blocked"
        assert says in answer["message"]
        assert answer["error"]["repairAction"] == (
            f"steerlab runner merge job-7 --runner {held.ENDPOINT}")
        assert not [request for request in sent if "job-7" in request[1]]


def _reviewed_record(review, **cards):
    record = _record(**cards)
    record["result"]["mergeHeld"]["review"] = review
    return record


def test_the_python_client_goes_by_the_review_a_record_names(monkeypatch, capsys):
    """A record that names its review (every engine of this release): the
    command is printed with that name and compared with it."""
    mine, other = "ab" * 32, "cd" * 32
    record = _reviewed_record(mine)
    command = (f"steerlab runner merge job-7 {ACCEPT} --review {mine} "
               f"--runner {held.ENDPOINT}")
    code, shown, _sent = _asked(monkeypatch, capsys, record, "merge", "job-7")
    assert code == 11 and shown["error"]["repairAction"] == command

    code, answer, sent = _asked(
        monkeypatch, capsys, record, "merge", "job-7", ACCEPT, "--review", mine,
        accept=lambda request: httpx.Response(200, json={"ok": True}))
    assert code == 0
    assert [json.loads(body) for method, _path, body in sent if method == "POST"] == [
        {"acceptMixedEnvironment": True, "review": mine}]

    code, answer, sent = _asked(
        monkeypatch, capsys, record, "merge", "job-7", ACCEPT, "--review", other)
    assert code == 11 and answer["error"]["code"] == "mergeReviewChanged"
    assert answer["error"]["repairAction"] == command
    assert not [request for request in sent if request[0] == "POST"]


def test_the_python_client_prints_the_flag_alone_for_a_review_of_another_form(
        monkeypatch, capsys):
    record = _reviewed_record("v2:abc")
    bare = f"steerlab runner merge job-7 {ACCEPT} --runner {held.ENDPOINT}"
    code, shown, _sent = _asked(monkeypatch, capsys, record, "merge", "job-7")
    assert code == 11 and shown["error"]["repairAction"] == bare
    code, answer, sent = _asked(
        monkeypatch, capsys, record, "merge", "job-7", ACCEPT,
        accept=lambda request: httpx.Response(200, json={"ok": True}))
    assert code == 0
    assert [json.loads(body) for method, _path, body in sent if method == "POST"] == [
        {"acceptMixedEnvironment": True, "review": "v2:abc"}]


def test_the_python_clients_status_still_names_the_preview(monkeypatch, capsys):
    """The preview is where a review is read; status does not print one."""
    monkeypatch.setattr(held.runner_module.RunnerClient, "capabilities",
                        lambda self: {"cluster": {"jobStatus": True}})
    code, shown, _sent = held._client(
        monkeypatch, capsys, _record(), "status", "job-7")
    assert code == 0
    assert shown["nextAction"]["verb"] == (
        f"steerlab runner merge job-7 --runner {held.ENDPOINT}")


# --- the engine's own command ----------------------------------------------------------

def test_the_engines_preview_prints_the_command_for_what_it_showed(
        tmp_path, monkeypatch, capsys):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    review = parent.result["mergeHeld"]["review"]
    code, shown = held._engine(monkeypatch, tmp_path, capsys, parent.id)
    assert code == 11
    assert shown["error"]["repairAction"] == (
        f"steerlab-server jobs merge {parent.id} {ACCEPT} --review {review}")
    assert shown["error"]["repairAction"] in shown["message"]


def test_the_engines_printed_command_records_the_review_it_names(
        tmp_path, monkeypatch, capsys):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    review = parent.result["mergeHeld"]["review"]
    code, accepted = held._engine(monkeypatch, tmp_path, capsys, parent.id,
                                  ACCEPT, "--review", review)
    assert code == 0 and accepted["changed"] is True
    [(asked, _at, recorded)] = jobs.store.merge_acceptance_requests()
    assert (asked, recorded) == (parent.id, review)
    assert jobs._reconcile_shard_parents() >= 1
    assert jobs.get(parent.id).status == "succeeded"


def test_the_engines_command_from_an_earlier_preview_accepts_nothing(
        tmp_path, monkeypatch, capsys):
    """The whole sequence, through the real job manager: a preview of cards A
    and B; someone accepts it; the shards change, and the merge is held again
    on more. The command the first preview printed is then run."""
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    _code, first = held._engine(monkeypatch, tmp_path, capsys, parent.id)
    printed = first["error"]["repairAction"].split()
    earlier = printed[printed.index("--review") + 1]

    jobs.accept_mixed_merge(parent.id, review=earlier)
    merged._edit_substrate(held._shards_of(jobs, parent)[1], cuda="13.0")
    assert jobs._reconcile_shard_parents() == 1
    waiting = jobs.get(parent.id)
    now = waiting.result["mergeHeld"]["review"]
    assert waiting.status == "failed" and now != earlier

    code, answer = held._engine(monkeypatch, tmp_path, capsys, *printed[3:])
    assert code == 11 and answer["state"] == "needsApproval"
    assert answer["changed"] is False
    assert answer["error"]["code"] == "mergeReviewChanged"
    assert "is not what was reviewed" in answer["message"]
    assert "CUDA" in answer["message"]
    assert answer["error"]["repairAction"] == (
        f"steerlab-server jobs merge {parent.id} {ACCEPT} --review {now}")
    # Nothing was recorded, and the merge still waits on what it waited on.
    assert jobs.store.merge_acceptance_requests() == []
    assert jobs._reconcile_shard_parents() == 0
    after = jobs.get(parent.id)
    assert after.status == "failed"
    assert after.result["mergeHeld"]["review"] == now
    assert "mergeAccepted" not in after.result

    # The command it printed this time is the one that accepts.
    code, _accepted = held._engine(
        monkeypatch, tmp_path, capsys,
        *answer["error"]["repairAction"].split()[3:])
    assert code == 0
    assert jobs._reconcile_shard_parents() >= 1
    assert jobs.get(parent.id).status == "succeeded"


@pytest.mark.parametrize("flags, says", [
    (("--review", "ab" * 32), ACCEPT),
    ((ACCEPT, "--review", "not-a-review"), "--review"),
    ((ACCEPT, "--review", "abcd"), "--review"),
    ((ACCEPT, "--review", "ab" * 32, "--review", "cd" * 32), "given once"),
    ((ACCEPT, "--review", "ab" * 32, "--review", "ab" * 32), "given once"),
])
def test_the_engine_refuses_a_review_it_cannot_use(
        tmp_path, monkeypatch, capsys, flags, says):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    code, answer = held._engine(monkeypatch, tmp_path, capsys, parent.id, *flags)
    assert code == 64 and answer["state"] == "blocked"
    assert says in answer["message"]
    assert jobs.store.merge_acceptance_requests() == []


@pytest.mark.parametrize("flags", [(ACCEPT, "--review"), ("--review", "zz"),
                                   ("--review", "ab" * 32),
                                   (ACCEPT, "--review", "--json")])
def test_the_engines_refusal_is_said_without_json_too(
        tmp_path, monkeypatch, capsys, flags):
    """``--review --json`` included: stderr says why there as well, beside
    the envelope ``--json`` asks for (``--json`` is never the review; see
    ``test_the_engines_merge_command_checks_its_words_before_it_writes``)."""
    from steerlab_server import cli
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    monkeypatch.setenv("STEERLAB_JOBS_DB", str(tmp_path / "jobs.sqlite"))
    capsys.readouterr()
    assert cli.main(["jobs", "merge", parent.id, *flags]) == 64
    assert "--review" in capsys.readouterr().err
    assert jobs.store.merge_acceptance_requests() == []


def test_the_engine_takes_the_job_id_first(tmp_path, monkeypatch, capsys):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    review = parent.result["mergeHeld"]["review"]
    code, answer = held._engine(
        monkeypatch, tmp_path, capsys, ACCEPT, "--review", review, parent.id)
    assert code == 64 and "needs the split run's job id" in answer["message"]
    assert jobs.store.merge_acceptance_requests() == []


def test_the_engine_says_a_changed_review_without_json_too(
        tmp_path, monkeypatch, capsys):
    from steerlab_server import cli
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    review = parent.result["mergeHeld"]["review"]
    monkeypatch.setenv("STEERLAB_JOBS_DB", str(tmp_path / "jobs.sqlite"))
    capsys.readouterr()
    assert cli.main(["jobs", "merge", parent.id, ACCEPT, "--review", "ab" * 32]) == 11
    said = capsys.readouterr().err
    assert "is not what was reviewed (--review abababababab…)" in said
    assert (f"To accept what it waits on now: steerlab-server jobs merge "
            f"{parent.id} {ACCEPT} --review {review}") in said
    assert jobs.store.merge_acceptance_requests() == []


def test_the_engine_prints_the_flag_alone_for_a_review_of_another_form(
        tmp_path, monkeypatch, capsys):
    from steerlab_server.api import jobs as jobs_module
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    read = jobs_module.JobManager.held_merge

    def another_engines(self, job_id):
        job, waits = read(self, job_id)
        return job, {**waits, "review": "v2:abc"}

    monkeypatch.setattr(jobs_module.JobManager, "held_merge", another_engines)
    code, shown = held._engine(monkeypatch, tmp_path, capsys, parent.id)
    assert code == 11
    assert shown["error"]["repairAction"] == (
        f"steerlab-server jobs merge {parent.id} {ACCEPT}")


def test_the_flag_alone_still_accepts_what_the_command_reads(
        tmp_path, monkeypatch, capsys):
    """Unchanged: with no review named, the acceptance is for the record the
    accepting command read."""
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    code, _accepted = held._engine(monkeypatch, tmp_path, capsys, parent.id, ACCEPT)
    assert code == 0
    [(_asked, _at, recorded)] = jobs.store.merge_acceptance_requests()
    assert recorded == parent.result["mergeHeld"]["review"]


# --- the hold's own sentence ------------------------------------------------------------

def test_the_holds_sentence_names_each_command_with_its_review(tmp_path, monkeypatch):
    root, name, shards = held._two_cards(tmp_path, monkeypatch)
    waits = held._held(name, shards, root, job_id="job-7")
    review = waits.review
    for command in (
            f"steerlab-cli remote merge job-7 {ACCEPT} --review {review} --site <id>",
            f"steerlab runner merge job-7 {ACCEPT} --review {review} --runner <url>",
            f"steerlab-server jobs merge job-7 {ACCEPT} --review {review}"):
        assert command in str(waits), command
    assert waits.repair_action == (
        f"steerlab-server jobs merge job-7 {ACCEPT} --review {review}")
