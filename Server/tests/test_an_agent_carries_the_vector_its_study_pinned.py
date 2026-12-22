"""An agent promoted for a pinned concept carries the vector its study pinned.

Two studies in one workspace may pin the same concept name to different vector
artifacts. A pinned concept's recipe identity says only that it is pinned, so
each study's copies satisfied the other's, and the newest one won: the agent
cited one study's sweep and injected the other's direction (tenth review, P1).
A copy must now record both hashes of the study's own pin.

Every test here loads the saved agent and compares the direction it injects
with the sweep's own vector. Real vector files, sweeps, and extractions;
scripted replies, no model.
"""
from __future__ import annotations

import json
import os
import shutil

import pytest

import recipe_sweep_workspace as w
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import promote as promote_mod

FIRST, SECOND = [1.0, 0.0], [0.0, 1.0]


@pytest.fixture
def two(tmp_path, monkeypatch):
    """Study ``a`` swept its pin; study ``b``, pinned elsewhere, extracted
    later."""
    root = str(tmp_path)
    built = w.build(root, "pinned", monkeypatch)
    assert w.swept_direction(root, built["sweepRun"]) == FIRST
    return root, built["sweepRun"], built["other"]


def _promote(root, name="a", **kwargs):
    return promote_mod.promote(name, "fear", root=root, log=w.quiet, **kwargs)


def _pins(run, artifact=None):
    return promote_mod.PromotionPins(sweep_run=run, vector_artifact_id=artifact)


def _refused(root, **kwargs):
    with pytest.raises(promote_mod.PromoteError) as refused:
        _promote(root, **kwargs)
    assert refused.value.gate == "artifactPin"
    assert not [n for n in os.listdir(os.path.join(root, "runs")) if "variant" in n]
    return refused.value


def _copy(root, artifact, run, **changes):
    """The vector artifact ``artifact`` at a new path, its sidecar changed."""
    folder = os.path.join(root, "runs", run)
    shutil.copytree(os.path.join(root, os.path.dirname(artifact)), folder)
    path = os.path.join(folder, "fear.json")
    with open(path, encoding="utf-8") as handle:
        card = json.load(handle)
    for key, value in changes.items():
        if value is None:
            card.pop(key, None)
        else:
            card[key] = value
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(card, handle)
    return f"runs/{run}/fear"


@pytest.mark.parametrize("route", ["ordinary", "sweep run argument", "by name"])
def test_the_agent_injects_the_direction_the_sweep_measured(two, route):
    """The reviewer's reproduction."""
    root, run, _ = two
    kwargs = {"ordinary": {}, "sweep run argument": {"sweep_run": run},
              "by name": {"pins": _pins(run)}}[route]
    out = _promote(root, **kwargs)
    assert w.injected(root, out["path"]) == w.swept_direction(root, run)
    assert out["variant"]["injections"][0]["vectorArtifactID"] == f"runs/{run}/fear"


def test_the_engine_command_line_does_the_same(two, monkeypatch, capsys):
    from steerlab_server import cli
    root, run, _ = two
    monkeypatch.setenv("STEERLAB_ROOT", root)
    assert cli.main(["experiment", "promote", "a", "fear", "--sweep-run", run,
                     "--root", root, "--json"]) == 0
    [agent] = [n for n in os.listdir(os.path.join(root, "runs")) if "variant" in n]
    path = os.path.join(root, "runs", agent, "a-fear-agent.json")
    assert w.injected(root, path) == w.swept_direction(root, run)


def test_another_studys_copy_named_is_refused_with_both_sources(two):
    root, run, other = two
    refusal = _refused(root, pins=_pins(run, other))
    ours = es.load_raw("a", root)["concepts"][0]["vectorArtifact"]
    theirs = es.load_raw("b", root)["concepts"][0]["vectorArtifact"]
    for pin in (ours, theirs):
        assert pin["sha256TensorHash"][:12] in str(refusal)
        assert pin["sha256SidecarHash"][:12] in str(refusal)
    assert other in str(refusal)
    # The repair works.
    assert "steerlab-server experiment extract a" in refusal.repair_action
    fresh = w.extract(root, "a")
    out = _promote(root, pins=_pins(run, f"runs/{fresh}/fear"))
    assert w.injected(root, out["path"]) == FIRST


def test_the_right_copy_named_and_a_moved_one_work(two):
    """A guard: naming the sweep's own copy, and that copy at a new path."""
    root, run, _ = two
    out = _promote(root, pins=_pins(run, f"runs/{run}/fear"), agent_name="one")
    assert w.injected(root, out["path"]) == FIRST
    moved = _copy(root, f"runs/{run}/fear", "20990101T000000000-moved")
    out = _promote(root, pins=_pins(run, moved), agent_name="two")
    assert out["variant"]["injections"][0]["vectorArtifactID"] == moved
    assert w.injected(root, out["path"]) == FIRST


def test_one_tensor_calibrated_twice_is_two_sources(tmp_path, monkeypatch):
    """The same direction with other residual norms steers at another
    strength: a copy of it is not this study's vector."""
    root = str(tmp_path)
    w.patched(monkeypatch)
    w.study(root, "seed")
    w.pinned_study(root, "a", w.source(root, "1", FIRST))
    w.pinned_study(root, "b", w.source(root, "2", FIRST, norm=7.0))
    run = w.sweep(root, "a")
    other = f"runs/{w.extract(root, 'b')}/fear"
    pins = [es.load_raw(n, root)["concepts"][0]["vectorArtifact"] for n in "ab"]
    assert pins[0]["sha256TensorHash"] == pins[1]["sha256TensorHash"]
    _refused(root, pins=_pins(run, other))
    out = _promote(root)
    assert out["variant"]["injections"][0]["vectorArtifactID"] == f"runs/{run}/fear"


# --- a copy that records no source --------------------------------------------------


def _unsourced(root, run, **changes):
    """The study's only copy, which records no source."""
    return _copy(root, f"runs/{run}/fear", "20990101T000000000-old",
                 pinnedFrom=None, **changes)


def _without_the_others(root, run, other):
    shutil.rmtree(os.path.join(root, os.path.dirname(other)))
    for suffix in ("json", "safetensors"):
        os.remove(os.path.join(root, "runs", run, f"fear.{suffix}"))


def test_an_unsourced_copy_equal_to_the_pin_is_used_only_when_alone(two):
    """A guard for the alone case; beside a copy that records its source, the
    recorded one is used although it is older."""
    root, run, other = two
    old = _unsourced(root, run)
    out = _promote(root, agent_name="beside")
    assert out["variant"]["injections"][0]["vectorArtifactID"] == f"runs/{run}/fear"
    _without_the_others(root, run, other)
    out = _promote(root, agent_name="alone")
    assert out["variant"]["injections"][0]["vectorArtifactID"] == old
    assert w.injected(root, out["path"]) == FIRST


@pytest.mark.parametrize("why, words", [
    ("the source is gone", "is not in this workspace"),
    ("the source changed", "is no longer the tensors the study pinned"),
    ("other tensors", "its tensors are not the pinned source's"),
    ("other norms", "its residual norms are not the pinned source's")])
def test_an_unsourced_copy_that_cannot_be_checked_is_refused(two, why, words):
    root, run, other = two
    old = _unsourced(root, run, **(
        {"residualNormPerLayer": [2.0] * 4} if why == "other norms" else {}))
    theirs = os.path.join(root, f"{other}.safetensors")
    source = os.path.join(root, es.load_raw("a", root)["concepts"][0]
                          ["vectorArtifact"]["path"] + ".safetensors")
    if why == "the source is gone":
        os.remove(source)
    elif why == "the source changed":
        shutil.copyfile(theirs, source)
    elif why == "other tensors":
        shutil.copyfile(theirs, os.path.join(root, f"{old}.safetensors"))
    _without_the_others(root, run, other)
    refusal = _refused(root)
    assert "does not record which vector it was copied from" in str(refusal)
    assert words in str(refusal)
    assert "experiment extract a" in refusal.repair_action


# --- what does not change -----------------------------------------------------------


def test_one_pinned_study_promotes_as_before(tmp_path, monkeypatch):
    """A guard."""
    root = str(tmp_path)
    w.patched(monkeypatch)
    w.study(root, "seed")
    w.pinned_study(root, "a", w.source(root, "1", FIRST))
    run = w.sweep(root, "a")
    out = _promote(root)
    assert "notes" not in out
    assert out["variant"]["promotion"]["promotedBy"] == "criterion"
    assert w.injected(root, out["path"]) == w.swept_direction(root, run) == FIRST


def test_a_derived_recipe_carries_the_sweeps_own_vector_too(tmp_path, monkeypatch):
    """Not the newest extraction: a branch can have moved between the two
    (``test_a_moved_branch_is_not_the_model_a_sweep_measured``)."""
    root = str(tmp_path)
    w.patched(monkeypatch)
    w.study(root, "s")
    run = w.sweep(root, "s")
    w.extract(root, "s")
    out = _promote(root, "s")
    assert out["variant"]["injections"][0]["vectorArtifactID"] == f"runs/{run}/fear"


def test_a_derived_recipes_agent_is_the_same_bytes_as_before(tmp_path, monkeypatch):
    """A guard: the engine this change was made on promotes the same sweep to
    the same agent, but for the time, the build, and the folder."""
    import subprocess
    import sys
    from test_a_sweep_from_before_the_answer_rules import _engine_at

    class Factory:
        def mktemp(self, name):
            path = tmp_path / name
            path.mkdir()
            return path

    package, _ = _engine_at(Factory(), "5210357e")
    root = str(tmp_path / "w")
    os.makedirs(root)
    w.patched(monkeypatch)
    w.study(root, "s")
    w.sweep(root, "s")
    twin = str(tmp_path / "twin")
    shutil.copytree(root, twin)
    done = subprocess.run(
        [sys.executable, "-I", "-c",
         "import sys; sys.path.insert(0, sys.argv[1])\n"
         "from steerlab_server.experiment import promote\n"
         "assert promote.__file__.startswith(sys.argv[1])\n"
         "print('PATH ' + promote.promote('s', 'fear', root=sys.argv[2],"
         " log=lambda *_: None)['path'])", package, twin],
        capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    before = done.stdout.rsplit("PATH ", 1)[1].strip()

    def content(path):
        with open(path, encoding="utf-8") as handle:
            agent = json.load(handle)
        for stamp in ("promotedAt", "appVersion"):
            agent["promotion"].pop(stamp)
        agent.pop("createdAt")
        return json.dumps(agent)  # in the file's own key order

    assert content(_promote(root, "s")["path"]) == content(before)
