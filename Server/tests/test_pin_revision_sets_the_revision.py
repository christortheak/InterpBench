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


# --- the same repair, for the other two speakers --------------------------------
#
# The Mac command line gained `pin-revision`, so the engine and the local
# bridge name it for the Mac as well. Before, the Mac's spelling was
# `experiment create <name> … --revision`, which refuses the study being
# frozen because the name is taken.

from steerlab_server.experiment import command_vocabulary as vocabulary  # noqa: E402
from steerlab_server.experiment import freeze_policy  # noqa: E402


def test_the_mac_is_told_to_pin_the_revision_not_to_create_the_study():
    with vocabulary.speaking_as(vocabulary.MAC):
        unpinned = freeze_policy.freeze_gate_repair("revision", "demo", {})
        branch = freeze_policy.freeze_gate_repair(
            "revision", "demo", {"modelRevision": "main"})
    assert unpinned.startswith(
        "steerlab-cli experiment pin-revision demo <commit>; or load the model")
    assert "experiment create" not in unpinned
    assert branch == (
        "steerlab-cli experiment pin-revision demo <commit>  (the full commit "
        "id, in place of 'main'). Then steerlab-cli experiment freeze demo")


def test_the_engine_names_the_verb_for_both_clients():
    unpinned = freeze_policy.freeze_gate_repair("revision", "demo", {})
    branch = freeze_policy.freeze_gate_repair(
        "revision", "demo", {"modelRevision": "main"})
    for repair in (unpinned, branch):
        assert repair.startswith(
            "on your authoring client: steerlab-cli experiment pin-revision "
            "demo <commit>  (Mac command line), or steerlab experiment "
            "pin-revision demo <commit>  (cross-platform client)")
        assert "experiment create" not in repair
    # Loading the model fills an empty pin and replaces none.
    assert "load the model once" in unpinned
    assert "load the model once" not in branch
    assert "in place of 'main'" in branch


def _judge_on_a_branch(workspace, capsys):
    """A study on COMMIT_A whose one local judge, of another model, pins a
    branch. The panel is declared with the verb and the branch is then
    written into the file, which is how such a draft arrives (from an older
    build, or by hand)."""
    _study(capsys, COMMIT_A)
    rubric = os.path.join(workspace, "prompts", "rubrics")
    os.makedirs(rubric)
    with open(os.path.join(rubric, "warmth.md"), "w", encoding="utf-8") as handle:
        handle.write("Score warmth from 1 to 5.\n")
    code, document = _run(
        capsys, "experiment", "pin-rubric", "demo", "prompts/rubrics/warmth.md",
        "--judges", "a:local:org/judge", "--judge-pin", f"a={COMMIT_B}:bfloat16",
        "--manifest-sha256", _digest(capsys))
    assert code == 0, document
    document = store.load_raw("demo", workspace)
    document["judges"][0]["revision"] = "main"
    store.save_raw(document, workspace)


def _digest(capsys):
    return _run(capsys, "experiment", "inspect", "demo")[1]["result"][
        "manifestFileSHA256"]


def test_a_judge_on_a_branch_is_repaired_by_its_own_pin(workspace, capsys):
    """The study pins a commit and a local judge pins a branch. It is the
    same gate, and replacing the study's commit would repair nothing. The
    printed repair is run as printed: the judge is pinned, the study's
    revision stays, and freeze no longer names the gate."""
    _judge_on_a_branch(workspace, capsys)
    code, document = _run(capsys, "experiment", "freeze", "demo")
    assert code == 65 and document["error"]["gate"] == "revision"
    assert "judge 'a' pins 'main'" in document["error"]["reason"]
    repair = document["error"]["repairAction"]
    assert "pin-revision" not in repair
    assert "--verb validate" not in repair
    assert COMMIT_A not in repair
    printed = ("steerlab experiment pin-rubric demo prompts/rubrics/warmth.md "
               "--manifest-sha256 <manifestFileSHA256 from: steerlab experiment "
               "inspect demo> --judge-pin a=<commit>")
    assert repair == (
        printed + "  (the full commit id of each judge's model, in place of "
        "'main'). Then steerlab experiment freeze demo")

    argv = ["experiment", "pin-rubric", "demo", "prompts/rubrics/warmth.md",
            "--manifest-sha256", _digest(capsys), "--judge-pin", f"a={COMMIT_B}"]
    code, document = _run(capsys, *argv)
    assert code == 0, document
    saved = store.load_raw("demo", workspace)
    assert saved["modelRevision"] == COMMIT_A
    assert saved["judges"][0]["revision"] == COMMIT_B
    assert saved["judges"][0]["dtype"] == "bfloat16"
    code, document = _run(capsys, "experiment", "freeze", "demo")
    assert code == 65
    assert "revision" not in document["error"]["gates"]


def test_every_speaker_names_the_judge_pin_and_not_the_study(workspace, capsys):
    study = {"modelRevision": COMMIT_A, "judgeRubricFile": "prompts/rubrics/r.md",
             "judges": [{"name": "a", "kind": "local", "revision": "main"},
                        {"name": "b", "kind": "claude", "revision": "main"},
                        {"name": "c", "kind": "local", "revision": COMMIT_B}]}
    for speaker in vocabulary.SURFACES:
        with vocabulary.speaking_as(speaker):
            repair = freeze_policy.freeze_gate_repair("revision", "demo", study)
        assert "pin-revision" not in repair, speaker
        assert "load the model" not in repair, speaker
        assert COMMIT_A not in repair, speaker
        assert "--judge-pin a=<commit>" in repair, speaker
        # Only the local judge on a branch is named.
        assert "--judge-pin b=" not in repair and "--judge-pin c=" not in repair
    with vocabulary.speaking_as(vocabulary.MAC):
        assert freeze_policy.freeze_gate_repair("revision", "demo", study) == (
            "steerlab-cli experiment pin-rubric demo prompts/rubrics/r.md "
            "--judge-pin a=<commit>  (the full commit id of each judge's model, "
            "in place of 'main'). Then steerlab-cli experiment freeze demo")


def test_a_study_and_a_judge_on_branches_get_one_step_each():
    study = {"modelRevision": "main",
             "judges": [{"name": "a", "kind": "local", "revision": "v2"}]}
    with vocabulary.speaking_as(vocabulary.MAC):
        repair = freeze_policy.freeze_gate_repair("revision", "demo", study)
    assert repair == (
        "steerlab-cli experiment pin-revision demo <commit>  (the full commit "
        "id, in place of 'main'). steerlab-cli experiment pin-rubric demo "
        "<rubric-file> --judge-pin a=<commit>  (the full commit id of each "
        "judge's model, in place of 'v2'). Then steerlab-cli experiment freeze "
        "demo")


def test_an_unpinned_study_with_a_judge_on_a_branch_gets_both_steps():
    study = {"judges": [{"name": "a", "kind": "local", "revision": "main"}]}
    with vocabulary.speaking_as(vocabulary.CLIENT):
        repair = freeze_policy.freeze_gate_repair("revision", "demo", study)
    assert repair.startswith("steerlab experiment pin-revision demo <commit>  "
                             "(a full commit id, not a branch name). Or validate")
    assert "--judge-pin a=<commit>" in repair
    assert repair.count("steerlab experiment freeze demo") == 1
    assert repair.endswith("Then steerlab experiment freeze demo")


def test_the_engine_says_where_pin_revision_lives(tmp_path, monkeypatch, capsys):
    """Typed at the engine, the verb answered only the verb roster. It is an
    authoring verb like its siblings, and the engine now names both
    clients' spellings."""
    from steerlab_server import cli

    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    capsys.readouterr()
    code = cli.main(["experiment", "pin-revision", "demo", COMMIT_A, "--json"])
    document = json.loads(capsys.readouterr().out)
    assert code == 65
    assert document["error"]["code"] == cli_envelope.MAC_AUTHORITY_CODE
    repair = document["error"]["repairAction"]
    assert "steerlab-cli experiment pin-revision <name> <commit>" in repair
    assert "steerlab experiment pin-revision <name> <revision>" in repair
