"""The engine's ``jobs merge`` checks its whole command before it writes.

An acceptance is a person's decision, recorded for the controller to apply.
The command that records it read its arguments loosely, in two ways:

* **Two job ids.** ``jobs merge A B --accept-mixed-environment`` recorded an
  acceptance for ``A`` and never mentioned ``B``. A caller who meant ``B``,
  or who pasted two ids expecting two answers, had accepted something it did
  not name on its own.
* **A review with no value, before ``--json``.** ``--review --json`` handed
  ``--json`` to ``--review`` as its value. The refusal was right (that is no
  review), but machine output had been switched off by then, so a caller
  reading stdout for one JSON document got nothing.

Now the command takes exactly one job id and a value for every flag that
needs one, and says what is wrong before it reads the job or writes
anything. Under ``--json`` the answer is one envelope whatever was wrong
with the rest of the line: ``--json`` is a flag, and never another flag's
value.

That last rule is the engine parser's, for every declared verb: a value
flag with ``--json`` or ``--out`` where its value belongs is refused there
(exit 64), as the Python client's parser already refused it. It is refused,
and not read as "the flag was not given": most verbs take a default for an
absent flag, and ``experiment run <study> --shard --json`` must not become
an unsharded run.
"""
import json

import pytest

import test_shards_under_different_environments_are_held_until_accepted as held

ACCEPT = "--accept-mixed-environment"
JSON = "--json"
REVIEW = "--review"
#: Stands for the held job's own id, and for the review its record names.
JOB, NAMED = "<job>", "<review>"


def _ask(tmp_path, monkeypatch, capsys, parent, words):
    """``steerlab-server jobs merge <words>``, with the held job's id and
    review written in. Returns ``(exit code, stdout, stderr)``."""
    from steerlab_server import cli
    monkeypatch.setenv("STEERLAB_JOBS_DB", str(tmp_path / "jobs.sqlite"))
    stand_ins = {JOB: parent.id, NAMED: parent.result["mergeHeld"]["review"]}
    capsys.readouterr()
    code = cli.main(["jobs", "merge", *[stand_ins.get(word, word) for word in words]])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _nothing_was_written(jobs, parent):
    assert jobs.store.merge_acceptance_requests() == []
    assert jobs._reconcile_shard_parents() == 0
    after = jobs.get(parent.id)
    assert after.status == "failed"
    assert after.result["mergeHeld"] == parent.result["mergeHeld"]
    assert "mergeAccepted" not in after.result


def _one_envelope(out):
    """Stdout is one JSON document and nothing else."""
    document = json.loads(out)
    assert out.strip().count("\n}") <= 1
    return document


# --- exactly one job id -----------------------------------------------------------------

TWO_IDS = [
    (JOB, "job-other", ACCEPT),
    (JOB, ACCEPT, "job-other"),
    (JOB, "job-other", ACCEPT, REVIEW, NAMED),
    (JOB, ACCEPT, REVIEW, NAMED, "job-other"),
    (JOB, REVIEW, NAMED, "job-other", ACCEPT),
    (JOB, JOB, ACCEPT),
    # A preview is read by a person deciding: it does not pick one either.
    (JOB, "job-other"),
]


@pytest.mark.parametrize("words", TWO_IDS)
@pytest.mark.parametrize("json_first", [False, True])
def test_two_job_ids_accept_neither(
        tmp_path, monkeypatch, capsys, words, json_first):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    line = (JSON, *words) if json_first else (*words, JSON)
    code, out, err = _ask(tmp_path, monkeypatch, capsys, parent, line)
    assert code == 64
    answer = _one_envelope(out)
    assert answer["state"] == "blocked" and answer["changed"] is False
    assert answer["error"]["code"] == "usage"
    assert "one job id" in answer["message"]
    assert answer["error"]["repairAction"] == "steerlab-server jobs merge <job-id>"
    assert "one job id" in err
    _nothing_was_written(jobs, parent)


def test_two_job_ids_are_refused_in_words_without_json(tmp_path, monkeypatch, capsys):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    code, out, err = _ask(tmp_path, monkeypatch, capsys, parent,
                          (JOB, "job-other", ACCEPT))
    assert code == 64 and out == ""
    assert "one job id" in err and "job-other" in err
    _nothing_was_written(jobs, parent)


# --- every flag's value -----------------------------------------------------------------

#: ``--json`` (or ``--out``) stands where the review belongs: the parser's
#: refusal, before the verb is reached.
JSON_WHERE_THE_REVIEW_BELONGS = [
    (JOB, ACCEPT, REVIEW, JSON),
    (JOB, REVIEW, JSON, ACCEPT),
    (JOB, REVIEW, JSON),
    # A review after it is not that flag's value either.
    (JOB, ACCEPT, REVIEW, JSON, NAMED),
    (JOB, REVIEW, JSON, NAMED, ACCEPT),
    (JOB, ACCEPT, REVIEW, "--out", "answer.json", JSON),
    (JOB, JSON, ACCEPT, REVIEW, "--out", "answer.json"),
]
#: Another flag, or nothing, stands there: the verb's own refusal.
NO_REVIEW_VALUE = [
    (JOB, REVIEW, ACCEPT, JSON),
    (JOB, JSON, ACCEPT, REVIEW),
    (JOB, JSON, REVIEW, ACCEPT),
    (JSON, JOB, ACCEPT, REVIEW),
]


@pytest.mark.parametrize("words", JSON_WHERE_THE_REVIEW_BELONGS)
def test_json_is_never_taken_for_the_review(
        tmp_path, monkeypatch, capsys, words):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    code, out, err = _ask(tmp_path, monkeypatch, capsys, parent, words)
    assert code == 64
    answer = _one_envelope(out)
    assert answer["state"] == "blocked" and answer["changed"] is False
    assert answer["error"]["code"] == "unknownFlag"
    assert answer["message"] == (
        "jobs merge does not accept --review (needs a value)")
    assert ACCEPT in answer["error"]["repairAction"]
    # Said on stderr too, for a caller that reads no envelope.
    assert "--review (needs a value)" in err
    assert not (tmp_path / "answer.json").exists()
    _nothing_was_written(jobs, parent)


@pytest.mark.parametrize("words", NO_REVIEW_VALUE)
def test_a_review_with_no_value_is_refused_in_one_envelope(
        tmp_path, monkeypatch, capsys, words):
    """Wherever ``--json`` stands on the line."""
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    code, out, err = _ask(tmp_path, monkeypatch, capsys, parent, words)
    assert code == 64
    answer = _one_envelope(out)
    assert answer["state"] == "blocked" and answer["changed"] is False
    assert answer["error"]["code"] == "usage"
    assert REVIEW in answer["message"]
    assert answer["error"]["repairAction"] == (
        f"steerlab-server jobs merge {parent.id}")
    # Said on stderr too, for a caller that reads no envelope.
    assert REVIEW in err
    _nothing_was_written(jobs, parent)


@pytest.mark.parametrize("words", [(), (ACCEPT,), (ACCEPT, JOB),
                                   (ACCEPT, REVIEW, NAMED, JOB)])
def test_no_job_id_first_is_refused_in_words_and_in_an_envelope(
        tmp_path, monkeypatch, capsys, words):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    code, out, err = _ask(tmp_path, monkeypatch, capsys, parent, words)
    assert code == 64 and out == ""
    assert "needs the split run's job id" in err
    code, out, _err = _ask(tmp_path, monkeypatch, capsys, parent, (*words, JSON))
    assert code == 64
    assert _one_envelope(out)["error"]["code"] == "usage"
    _nothing_was_written(jobs, parent)


@pytest.mark.parametrize("words", [
    (JOB, ACCEPT, REVIEW, "not-a-review", JSON),
    (JOB, REVIEW, "not-a-review", ACCEPT, JSON),
    (JOB, REVIEW, NAMED, JSON),                       # a review, and no acceptance
    (JOB, ACCEPT, REVIEW, NAMED, REVIEW, NAMED, JSON),
    (JOB, REVIEW, NAMED, ACCEPT, REVIEW, JSON),       # the second has no value
])
def test_a_review_that_cannot_be_used_is_refused_in_either_order(
        tmp_path, monkeypatch, capsys, words):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    code, out, _err = _ask(tmp_path, monkeypatch, capsys, parent, words)
    assert code == 64
    answer = _one_envelope(out)
    assert answer["state"] == "blocked"
    assert answer["error"]["code"] in ("usage", "unknownFlag")
    _nothing_was_written(jobs, parent)


def test_what_is_wrong_with_the_command_is_said_before_the_job_is_read(
        tmp_path, monkeypatch, capsys):
    """The same answer for a job this engine has never heard of: the command
    is wrong whatever the job turns out to be."""
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    for words, said in ((("no-such-job", "job-other", ACCEPT, JSON), "usage"),
                        (("no-such-job", JSON, ACCEPT, REVIEW), "usage"),
                        (("no-such-job", ACCEPT, REVIEW, JSON), "unknownFlag")):
        code, out, _err = _ask(tmp_path, monkeypatch, capsys, parent, words)
        assert code == 64 and _one_envelope(out)["error"]["code"] == said
    _nothing_was_written(jobs, parent)


# --- a well-formed command is read as it was ----------------------------------------------

@pytest.mark.parametrize("words", [
    (JOB, ACCEPT, REVIEW, NAMED, JSON),
    (JOB, REVIEW, NAMED, ACCEPT, JSON),
    (JOB, JSON, REVIEW, NAMED, ACCEPT),
    (JSON, JOB, ACCEPT, REVIEW, NAMED),
    (JOB, ACCEPT, JSON),
])
def test_one_job_id_and_a_whole_command_is_accepted_in_either_order(
        tmp_path, monkeypatch, capsys, words):
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    code, out, _err = _ask(tmp_path, monkeypatch, capsys, parent, words)
    assert code == 0
    answer = _one_envelope(out)
    assert answer["state"] == "ready" and answer["changed"] is True
    [(asked, _at, recorded)] = jobs.store.merge_acceptance_requests()
    assert (asked, recorded) == (parent.id, parent.result["mergeHeld"]["review"])


def test_a_stale_review_still_refuses_an_altered_hold(tmp_path, monkeypatch, capsys):
    """Unchanged by any of the above: a command that names a review the
    merge no longer waits on accepts nothing, and exits 11."""
    jobs, parent = held._held_parent(tmp_path, monkeypatch)
    for words in ((JOB, ACCEPT, REVIEW, "ab" * 32, JSON),
                  (JOB, REVIEW, "ab" * 32, ACCEPT, JSON)):
        code, out, _err = _ask(tmp_path, monkeypatch, capsys, parent, words)
        assert code == 11
        answer = _one_envelope(out)
        assert answer["state"] == "needsApproval"
        assert answer["error"]["code"] == "mergeReviewChanged"
    _nothing_was_written(jobs, parent)


# --- the parser's rule, for every declared verb ---------------------------------------------

def _value_flags():
    from steerlab_server import cli_envelope
    return [(spec.family, spec.verb, flag)
            for spec in cli_envelope.VERB_SPECS
            for flag in sorted(spec.value_flags)]


@pytest.mark.parametrize("family, verb, flag", _value_flags())
@pytest.mark.parametrize("stands_in", ["--json", "--out"])
def test_no_declared_verb_reads_a_flag_with_json_in_its_place_as_absent(
        family, verb, flag, stands_in):
    """Refused by the parser, never handed on with the flag bare: a verb
    that takes a default for an absent flag would run on that default."""
    from steerlab_server import cli_envelope
    tail = [stands_in] if stands_in == "--json" else [stands_in, "answer.json"]
    for line in ([verb, "subject", flag, *tail],
                 [verb, "subject", flag, *tail, "value"]):
        with pytest.raises(cli_envelope.UsageError) as refused:
            cli_envelope.parse(family, line)
        assert refused.value.flag == f"{flag} (needs a value)"


def test_a_value_flag_keeps_its_value_and_the_end_of_the_line_is_the_verbs():
    """Unchanged: a value is kept beside its flag, and a flag with nothing
    after it reaches the verb, which answers for it."""
    from steerlab_server import cli_envelope
    given = cli_envelope.parse(
        "jobs", ["merge", "job-7", REVIEW, "ab" * 32, ACCEPT, JSON])
    assert given.args == ["merge", "job-7", REVIEW, "ab" * 32, ACCEPT]
    assert given.json is True
    last = cli_envelope.parse("jobs", ["merge", "job-7", JSON, ACCEPT, REVIEW])
    assert last.args == ["merge", "job-7", ACCEPT, REVIEW] and last.json is True


@pytest.mark.parametrize("argv, flag", [
    (["experiment", "run", "no-such-study", "--shard", "--json"], "--shard"),
    (["experiment", "run", "no-such-study", "--resume", "--json"], "--resume"),
    (["experiment", "promote", "no-such-study", "concept", "--cell", "--json"],
     "--cell"),
    (["vectors", "compare", "a", "b", "--threshold", "--json"], "--threshold"),
])
def test_a_forgotten_value_before_json_is_a_usage_error_on_other_verbs(
        tmp_path, monkeypatch, capsys, argv, flag):
    """Through the engine's own entry: one envelope, exit 64, and the verb
    is never reached (the study named here does not exist)."""
    from steerlab_server import cli
    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    capsys.readouterr()
    assert cli.main(argv) == 64
    captured = capsys.readouterr()
    answer = _one_envelope(captured.out)
    assert answer["state"] == "blocked"
    assert answer["error"]["code"] == "unknownFlag"
    assert f"{flag} (needs a value)" in answer["message"]
    assert f"{flag} (needs a value)" in captured.err
