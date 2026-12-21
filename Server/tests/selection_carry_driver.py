"""Real Python sweeps, freezes, and readings for the Mac's selection tests.

``Tests/ExperimentKitTests/SelectionCarryCrossEngineTests.swift`` runs this
file (it is not a test module). Every manifest comes from this engine's own
sweep on scripted replies and a scripted judge; no model is loaded.

    selection_carry_driver.py build <root> <case>     a swept, validated draft
    selection_carry_driver.py freeze <root> <name>    freeze it, unforced
    selection_carry_driver.py selections <root> <name>
    selection_carry_driver.py epoch <root> <run>      this engine's epoch guard

``build`` and ``selections`` print each condition's selection as this engine's
canonical JSON, whose text tells ``1.0`` from ``1``.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import pytest  # noqa: E402

import test_a_held_sweep_recommendation_is_not_used_automatically as held  # noqa: E402
import test_a_sweep_from_before_the_answer_rules as earlier  # noqa: E402
from steerlab_server.experiment import experiment_store as es  # noqa: E402
from steerlab_server.experiment import run_epoch, tasks  # noqa: E402
from steerlab_server.experiment.manifest import Manifest  # noqa: E402
from steerlab_server.experiment.manifest_errors import ExperimentStoreError  # noqa: E402

NAME = "study"
ANSWERED_PRIZE = "<think>x</think>PRIZE 2"


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def selections(root, name) -> dict:
    return {c["name"]: canonical(c["selection"])
            for c in es.load_raw(name, root).get("conditions") or []
            if "selection" in c}


def _sweep_runs(root):
    runs = os.path.join(root, "runs")
    return sorted(n for n in os.listdir(runs) if n.endswith(f"-exp-{NAME}-sweep"))


def _markers(root, monkeypatch, *, reasons):
    """A marker-density objective: no judge anywhere."""
    earlier._study(root, NAME)
    held._thinking(root, NAME)
    if not reasons:
        d = es.load_raw(NAME, root)
        for key in ("reasoningEffort", "reasoningMaxTokens"):
            d.pop(key, None)
        es.save_raw(d, root)
    held._pin_task_prompts(root, NAME)
    earlier._continue(root, NAME, None, monkeypatch,
                      **({} if reasons else {"steered": "dread town 2",
                                             "plain": "the town woke 2"}))


def _deferred(root, monkeypatch):
    """Judged off the server: the winner arrives with ``judgmentRun``."""
    from steerlab_server.experiment import paired_judge
    held._judged(root, NAME)
    d = es.load_raw(NAME, root)
    d["judges"] = [{"name": "opus-judge", "kind": "claude"}]
    es.save_raw(d, root)
    for key in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STEERLAB_JUDGE_KEY_FILE", os.path.join(root, "no-such-key"))
    run_dir = earlier._continue(root, NAME, None, monkeypatch, steered=ANSWERED_PRIZE)
    packets = earlier._json(run_dir, "judging-map.json")["packets"]
    tasks.complete_sweep_judgment(
        NAME, os.path.basename(run_dir),
        [{"packetID": pid, "judge": "opus-judge",
          "winner": "B" if meta["baselineIsA"] else "A",
          "model": paired_judge.DEFAULT_JUDGE_MODEL}
         for pid, meta in packets.items()], root, log=lambda *_: None)


class _Factory:
    """What ``_engine_at`` asks of pytest's ``tmp_path_factory``."""

    def __init__(self, root):
        self.root = pathlib.Path(root)

    def mktemp(self, name):
        path = self.root / name
        path.mkdir(parents=True)
        return path


def _marked(root, monkeypatch):
    """A grid the released engine began and this one continued: its winner is
    held back and carries the marker. The draft holds it as a condition, as
    the builds between the two wrote it, and the sweep run is elsewhere."""
    held._judged(root, NAME)
    engine = earlier._engine_at(_Factory(root + "-engine"), earlier.RELEASED_ENGINE)
    run_dir = earlier._earlier_sweep(engine, root, NAME, steered=[earlier.PRIZE],
                                     park_after=4, prize_judge=True)
    earlier._continue(root, NAME, run_dir, monkeypatch, steered=earlier.PRIZE, prize_judge=True)
    block = earlier._json(run_dir, "recommendations.json")["fear"]
    assert "scoredBeforeAnswerRules" in block
    cell = block["winningCell"]
    d = es.load_raw(NAME, root)
    d["conditions"] = [c for c in d.get("conditions") or []
                       if c["name"] != "fear-recommended"] + [{
        "name": "fear-recommended", "bandWidth": 1, "alphaInNormUnits": True,
        "slots": [{"concept": "fear", "layer": cell["layer"], "alpha": cell["alpha"]}],
        "selection": block}]
    es.save_raw(d, root)
    shutil.move(run_dir, root + "-elsewhere")


def build(root, case, monkeypatch):
    os.makedirs(root, exist_ok=True)
    if case == "inline":
        held._judged(root, NAME)
        earlier._continue(root, NAME, None, monkeypatch, steered=ANSWERED_PRIZE,
                          prize_judge=True)
    elif case in ("markers", "control"):
        _markers(root, monkeypatch, reasons=case == "markers")
    elif case == "deferred":
        _deferred(root, monkeypatch)
    elif case == "marked":
        _marked(root, monkeypatch)
    else:
        raise SystemExit(f"no case '{case}'")
    held._validated(root, NAME)
    runs = _sweep_runs(root)
    recommended = {}
    if runs:
        with open(os.path.join(root, "runs", runs[-1], "recommendations.json"),
                  encoding="utf-8") as handle:
            recommended = {f"{concept}-recommended": canonical(block)
                           for concept, block in json.load(handle).items()
                           if isinstance(block, dict)}
    return {"sweepRun": runs[-1] if runs else None, "recommended": recommended,
            "selections": selections(root, NAME)}


def freeze(root, name):
    try:
        frozen = es.freeze(name, root=root)
    except ExperimentStoreError as refused:
        return {"status": "refused", "gate": getattr(refused, "gate", None),
                "reason": str(refused)}
    return {"status": frozen["status"], "forced": "freezeForced" in frozen,
            "gate": None}


def epoch(root, run):
    """What ``promote`` asks before it reads ``run``: does it belong to the
    study as it stands? ``refusal`` is None when it does."""
    manifest = Manifest.load(NAME, root)
    refusal, unverified, _ = run_epoch.epoch_refusal(
        "promote", NAME, manifest.content_hash(), os.path.join(root, "runs", run),
        allow_unverified=False, live_manifest=manifest)
    return {"refusal": refusal, "unverified": unverified}


if __name__ == "__main__":
    verb, where, what = sys.argv[1:4]
    where = os.path.realpath(where)
    with pytest.MonkeyPatch.context() as patch:
        answer = {"build": lambda: build(where, what, patch),
                  "freeze": lambda: freeze(where, what),
                  "epoch": lambda: epoch(where, what),
                  "selections": lambda: {"selections": selections(where, what)}}[verb]()
    print("ANSWER " + json.dumps(answer))
