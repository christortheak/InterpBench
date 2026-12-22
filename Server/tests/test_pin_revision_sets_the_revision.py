"""`steerlab experiment pin-revision` sets the revision it is given.

The verb called the engine's own helper, which writes down the revision a
model load resolved and deliberately never replaces one the study already
names. So for a draft that named `main`, or any other revision, the verb did
nothing and exited 0, while freeze printed it as the repair for a study on a
branch, and the J-lens readout printed it as the repair for a lens fitted on
another commit.

Each test here runs the command and then reads the study file. A test of a
printed repair runs the repair as printed and then the command that refused.
Fixtures are neutral: one concept named `french` with one-line stimuli.
"""

import json
import os

import pytest

from steerlab_server import cli_envelope, client_cli
from steerlab_server.experiment import experiment_store as store

COMMIT_A = "0123456789abcdef0123456789abcdef01234567"
COMMIT_B = "89abcdef0123456789abcdef0123456789abcdef"


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch):
    monkeypatch.setattr(cli_envelope, "now", lambda: 1_000.0)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "ws"
    directory = root / "prompts" / "concepts" / "french"
    directory.mkdir(parents=True)
    (directory / "positive.jsonl").write_text('{"text": "bonjour"}\n', encoding="utf-8")
    (directory / "negative.jsonl").write_text('{"text": "hello"}\n', encoding="utf-8")
    monkeypatch.delenv("STEERLAB_ROOT", raising=False)
    monkeypatch.setenv(client_cli.WORKSPACE_ENV, str(root))
    return str(root)


def _run(capsys, *argv):
    """``(exit code, the one JSON document on stdout)``."""
    capsys.readouterr()
    code = client_cli.main([*argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _study(capsys, revision=None, name="demo"):
    argv = ["experiment", "create", name, "--model", "org/m"]
    if revision is not None:
        argv += ["--revision", revision]
    assert _run(capsys, *argv)[0] == 0
    assert _run(capsys, "experiment", "attach", name, "french")[0] == 0


def _revision(workspace, name="demo"):
    return store.load_raw(name, workspace).get("modelRevision")


def test_a_study_on_a_branch_is_pinned_to_the_commit(workspace, capsys):
    _study(capsys, "main")
    code, document = _run(capsys, "experiment", "pin-revision", "demo", COMMIT_A)
    assert code == 0
    assert _revision(workspace) == COMMIT_A
    assert document["changed"] is True
    assert document["result"] == {"experiment": "demo", "modelRevision": COMMIT_A,
                                  "previousModelRevision": "main"}
    assert "it was main" in document["message"]


def test_a_study_on_one_commit_moves_to_another_and_nothing_else_changes(
        workspace, capsys):
    _study(capsys, COMMIT_A)
    before = dict(store.load_raw("demo", workspace))
    assert _run(capsys, "experiment", "pin-revision", "demo", COMMIT_B)[0] == 0
    after = dict(store.load_raw("demo", workspace))
    assert after.pop("modelRevision") == COMMIT_B
    assert before.pop("modelRevision") == COMMIT_A
    assert after == before


def test_naming_the_revision_already_pinned_reports_no_change(workspace, capsys):
    _study(capsys, COMMIT_A)
    code, document = _run(capsys, "experiment", "pin-revision", "demo",
                          f"  {COMMIT_A} ")
    assert code == 0 and document["changed"] is False
    assert _revision(workspace) == COMMIT_A
    assert "it was" not in document["message"]


def test_an_unpinned_study_is_pinned_as_before(workspace, capsys):
    _study(capsys)
    code, document = _run(capsys, "experiment", "pin-revision", "demo", COMMIT_A)
    assert code == 0 and document["changed"] is True
    assert _revision(workspace) == COMMIT_A
    assert document["result"]["previousModelRevision"] is None


def test_an_empty_revision_clears_the_pin(workspace, capsys):
    _study(capsys, COMMIT_A)
    code, document = _run(capsys, "experiment", "pin-revision", "demo", "")
    assert code == 0 and document["changed"] is True
    assert _revision(workspace) is None
    assert document["message"] == f"'demo' pins no model revision; it was {COMMIT_A}"


def test_a_branch_is_set_and_the_answer_says_freeze_refuses_it(workspace, capsys):
    _study(capsys, COMMIT_A)
    code, document = _run(capsys, "experiment", "pin-revision", "demo", "main")
    assert code == 0
    assert _revision(workspace) == "main"
    assert "freeze refuses" in document["message"]


def test_a_frozen_study_is_refused_and_keeps_its_revision(workspace, capsys):
    _study(capsys, COMMIT_A)
    assert _run(capsys, "experiment", "freeze", "demo", "--force")[0] == 0
    code, document = _run(capsys, "experiment", "pin-revision", "demo", COMMIT_B)
    assert code == 65
    assert document["error"]["gate"] == "statusImmutable"
    assert _revision(workspace) == COMMIT_A


def test_the_repair_freeze_prints_for_a_study_on_a_branch_works(workspace, capsys):
    """Run what freeze prints, then freeze again: the revision gate is gone."""
    _study(capsys, "main")
    code, document = _run(capsys, "experiment", "freeze", "demo")
    assert code == 65 and document["error"]["gate"] == "revision"
    repair = document["error"]["repairAction"]
    printed = "steerlab experiment pin-revision demo <commit>"
    assert repair.startswith(printed)
    # A runner pins a commit only into a study that names none.
    assert "--verb validate" not in repair
    assert "in place of 'main'" in repair

    assert _run(capsys, *printed.replace("<commit>", COMMIT_A).split()[1:])[0] == 0
    assert _revision(workspace) == COMMIT_A
    code, document = _run(capsys, "experiment", "freeze", "demo")
    assert code == 65
    assert "revision" not in document["error"]["gates"]


def test_an_unpinned_study_is_still_offered_the_runner(workspace, capsys):
    _study(capsys)
    code, document = _run(capsys, "experiment", "freeze", "demo")
    assert code == 65 and document["error"]["gate"] == "revision"
    assert "--verb validate" in document["error"]["repairAction"]


def test_the_engine_still_leaves_a_revision_the_study_names(workspace, capsys):
    """The engine's helper, used when a model load resolves a revision, is the
    other act and is unchanged: it fills an empty pin and replaces none."""
    _study(capsys, "main")
    store.pin_model_revision("demo", COMMIT_A, workspace)
    assert _revision(workspace) == "main"
    _study(capsys, name="bare")
    store.pin_model_revision("bare", COMMIT_A, workspace)
    assert _revision(workspace, "bare") == COMMIT_A
