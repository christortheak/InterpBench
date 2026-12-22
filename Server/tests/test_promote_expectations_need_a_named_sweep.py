"""``experiment promote``'s ``--expect-*`` flags are honoured or refused
(eleventh review, N1).

Each states what the caller believes of a named sweep run's plan, so each is
checked only with ``--sweep-run``. Without it, ``--expect-cell`` was refused and
the other three were dropped without a word: the agent was made as though the
check had passed. No model is loaded.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex

import pytest

from steerlab_server import cli
from steerlab_server.experiment.manifest import Manifest

import test_sweep_promote as sweep

NAME = "pin"


@pytest.fixture
def study(tmp_path, capsys):
    """A study with one sweep run and one vector, and a caller of the engine's
    own entry point: ``(exit code, envelope)``."""
    root = str(tmp_path)
    sweep._experiment_with_concept(root, NAME)
    manifest = Manifest.load(NAME, root)
    artifact = sweep._vector_artifact(
        root, stimulus_hash=manifest.concepts[0].stimulus_set_hash)
    run = sweep._sweep_evidence_run(root, NAME, sweep._pinned_entry())

    def promote(*flags):
        capsys.readouterr()
        code = cli.main(["experiment", "promote", NAME, "fear", *flags,
                         "--root", root, "--json"])
        return code, json.loads(capsys.readouterr().out)

    with open(os.path.join(root, artifact + ".safetensors"), "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    promote.root, promote.run = root, run
    promote.right = {"--expect-cell": "3:0.4", "--expect-artifact": artifact,
                     "--expect-artifact-hash": digest,
                     "--expect-epoch": manifest.content_hash()}
    return promote


def _files(root):
    return sorted(os.path.join(place, name)
                  for place, _, names in os.walk(root) for name in names)


ASKED = [("--expect-cell",), ("--expect-artifact",), ("--expect-artifact-hash",),
         ("--expect-artifact", "--expect-artifact-hash"), ("--expect-epoch",)]


#: The exit code and gate for a false expectation, by its first flag.
FALSE = {"--expect-cell": (70, None), "--expect-artifact": (65, "artifactPin"),
         "--expect-artifact-hash": (70, None), "--expect-epoch": (65, "promotionEpoch")}


@pytest.mark.parametrize("flags", ASKED, ids=" ".join)
@pytest.mark.parametrize("right", [True, False], ids=["true", "false"])
def test_without_a_named_sweep_an_expectation_is_refused(study, flags, right):
    """True or false, it was not checked, so nothing is made. The repair is the
    same command with the sweep named, and does what was asked."""
    typed = [word for flag in flags
             for word in (flag, study.right[flag] if right else
                          "9:0.9" if flag == "--expect-cell" else "0" * 64)]
    before = _files(study.root)
    code, envelope = study(*typed)
    assert code == 64
    assert envelope["state"] == "blocked"
    assert envelope["error"]["code"] == "usage"
    said = " and ".join(flags) + (" requires" if len(flags) == 1 else " require")
    assert envelope["message"] == (
        f"{said} --sweep-run (there is nothing to check the expectation against otherwise)")
    assert _files(study.root) == before
    repair = envelope["error"]["repairAction"]
    command = repair[repair.index("steerlab-server"):]
    assert shlex.split(command) == ["steerlab-server", "experiment", "promote", NAME,
                                    "fear", *typed, "--sweep-run", "<run>"]
    argv = shlex.split(command.replace("<run>", study.run))[4:]
    code, envelope = study(*argv)
    if right:
        assert code == 0 and envelope["state"] == "ready"
    else:
        # What a named sweep has always answered an expectation that is false.
        assert (code, envelope["error"].get("gate")) == FALSE[flags[0]]
        assert _files(study.root) == before


def test_by_hand_an_expectation_needs_the_sweep_too(study):
    before = _files(study.root)
    code, envelope = study("--cell", "2:0.2", "--reason", "read the grid",
                           "--expect-epoch", "0" * 64)
    assert code == 64
    assert ("--cell 2:0.2 --reason 'read the grid' --expect-epoch"
            in envelope["error"]["repairAction"])
    assert _files(study.root) == before


def test_with_no_expectation_no_sweep_need_be_named(study):
    code, envelope = study()
    assert code == 0 and envelope["state"] == "ready"


@pytest.mark.parametrize("flag", ["--expect-cell", "--expect-artifact",
                                  "--expect-artifact-hash", "--expect-epoch",
                                  "--sweep-run"])
def test_an_expectation_typed_with_no_value_is_refused(study, capsys, flag):
    """The flag is the last word typed, as it is when a shell variable is
    unset. It was read as not given, and the agent was made unchecked."""
    before = _files(study.root)
    named = [] if flag == "--sweep-run" else ["--sweep-run", study.run]
    capsys.readouterr()
    code = cli.main(["experiment", "promote", NAME, "fear", "--root", study.root,
                     "--json", *named, flag])
    envelope = json.loads(capsys.readouterr().out)
    assert code == 64
    assert envelope["state"] == "blocked" and envelope["error"]["code"] == "usage"
    assert envelope["message"] == f"{flag} needs a value after it; nothing was promoted"
    assert _files(study.root) == before


#: Every flag of the verb that takes one value, with a second one.
OTHER = {"--expect-cell": "9:0.9", "--expect-artifact": "runs/another/fear",
         "--expect-artifact-hash": "0" * 64, "--expect-epoch": "0" * 64,
         "--sweep-run": "another-run", "--cell": "2:0.2", "--reason": "another reason",
         "--agent-name": "another", "--qualification": "another.json"}


def _typed(study, flag):
    """``(the flag's right value, the other flags of a command that works)``."""
    right = {**study.right, "--sweep-run": study.run, "--cell": "3:0.4",
             "--reason": "read the grid", "--agent-name": "mine",
             "--qualification": "q.json"}
    others = {"--cell": ["--reason", right["--reason"]],
              "--reason": ["--cell", right["--cell"]],
              "--sweep-run": [], "--agent-name": [], "--qualification": []}.get(
                  flag, ["--sweep-run", study.run])
    return right[flag], others


@pytest.mark.parametrize("first", ["right", "wrong"])
@pytest.mark.parametrize("flag", OTHER)
def test_a_flag_given_two_values_is_refused(study, flag, first):
    """The first was used and the second dropped without a word (review of
    4ea86c11): a wrong value after a right one passed its check."""
    right, others = _typed(study, flag)
    a, b = (right, OTHER[flag]) if first == "right" else (OTHER[flag], right)
    before = _files(study.root)
    code, envelope = study(flag, a, *others, flag, b)
    assert code == 64
    assert envelope["state"] == "blocked" and envelope["error"]["code"] == "usage"
    assert envelope["message"] == (
        f"{flag} was given two values, '{a}' and '{b}'; nothing was promoted")
    assert envelope["error"]["repairAction"] == f"give {flag} once, with the value you mean"
    assert _files(study.root) == before


@pytest.mark.parametrize("flag", [f for f in OTHER if f != "--qualification"])
def test_a_flag_given_one_value_twice_is_accepted(study, flag):
    right, others = _typed(study, flag)
    code, envelope = study(flag, right, *others, flag, right)
    assert code == 0 and envelope["state"] == "ready"


def test_a_second_expectation_with_no_value_is_refused(study, capsys):
    before = _files(study.root)
    capsys.readouterr()
    code = cli.main(["experiment", "promote", NAME, "fear", "--root", study.root, "--json",
                     "--sweep-run", study.run, "--expect-cell", "3:0.4", "--expect-cell"])
    envelope = json.loads(capsys.readouterr().out)
    assert code == 64
    assert envelope["message"] == "--expect-cell needs a value after it; nothing was promoted"
    assert _files(study.root) == before
