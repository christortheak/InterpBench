"""A deferred judged sweep never promises a judging job that does not exist.

On a reasoning sweep, a pair whose steered side wrote no answer scores 0.0
and a pair whose baseline wrote none is left out
(``sweep_judging.no_answer_pair_score``); neither is sent to a judge. When
every pair of a concept is settled that way, no packet is emitted for it, so
there is nothing to judge on the Mac: the concept is final at the end of the
sweep, under the normal selection rules, with a reason that says no judging
was needed. A concept that does need judging still parks as it always did,
in the same grid (sixth review, F5).
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager

import pytest

import steerlab_server.experiment.generate as _owner_generate
import steerlab_server.experiment.vector_materialization as _owner_vector_materialization
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import model_capabilities as mc
from steerlab_server.experiment import paired_judge
from steerlab_server.experiment import sweep_evidence
from steerlab_server.experiment import tasks
from steerlab_server.steering.vector_store import ConceptVectors

from test_an_unanswered_sweep_cell_cannot_win import (
    ANSWERED, PLAIN, SEA, SILENT, TOWN, UNANSWERED, _by_alpha, _deferred_judged,
    _recommendations, _script_list, _sweep)
from test_reasoning_channel import _scripted_model
from test_sweep_promote import _concept_fixture

FIXTURES = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "Tests", "Fixtures", "cross-engine")


@pytest.fixture(scope="module")
def family():
    with open(os.path.join(FIXTURES, "model-capabilities.json"), encoding="utf-8") as handle:
        fixture = json.load(handle)
    return next(f for f in fixture["families"] if f["label"] == "message-channel")


@pytest.fixture(autouse=True)
def _fresh_memo():
    mc.forget_memo()
    yield
    mc.forget_memo()


def _reply(by_prompt):
    """The script for each development prompt; a battery item answers."""
    return lambda prompt: by_prompt.get(prompt, PLAIN)


#: The baseline answers the first prompt only.
BASELINE = {TOWN: PLAIN, SEA: SILENT}


@pytest.mark.parametrize("cell", [
    {TOWN: UNANSWERED, SEA: UNANSWERED},
    {TOWN: UNANSWERED, SEA: ANSWERED},
], ids=["answers-neither", "answers-only-the-second"])
def test_a_concept_no_pair_of_which_needs_a_judge_is_final(
        tmp_path, family, monkeypatch, cell):
    """The reviewer's case: one cell, two prompts, nothing for a judge."""
    root = str(tmp_path)
    _deferred_judged(root, "dz", monkeypatch, alphas=[0.2], prompts=(TOWN, SEA))
    run_dir = _sweep(root, "dz", family, monkeypatch, _by_alpha({
        None: _reply(BASELINE), 0.2: _reply(cell)}))
    for name in ("judging-manifest.json", "judging-packets.jsonl",
                 "judging-map.json", "deferred-selection.json"):
        assert not os.path.exists(os.path.join(run_dir, name)), name
    reason = _recommendations(run_dir)["fear"]
    assert isinstance(reason, str)
    assert "awaiting" not in reason
    assert "no pair needed a judge" in reason
    assert "nothing awaits judgment" in reason
    # The ordinary rule's own words come first: the cell is not selected.
    assert reason.startswith("no ")
    assert sweep_evidence.list_awaiting_judgment("dz", root) == []
    # The answers file is written as for any reasoning sweep.
    assert os.path.exists(os.path.join(run_dir, "sweep-answers.json"))


def test_one_answered_pair_still_parks_for_the_judge(tmp_path, family, monkeypatch):
    """The control: one pair both sides answered is one packet, awaiting."""
    root = str(tmp_path)
    _deferred_judged(root, "dc", monkeypatch, alphas=[0.2], prompts=(TOWN, SEA))
    run_dir = _sweep(root, "dc", family, monkeypatch, _by_alpha({
        None: _reply(BASELINE), 0.2: _reply({TOWN: ANSWERED, SEA: UNANSWERED})}))
    with open(os.path.join(run_dir, "judging-manifest.json"), encoding="utf-8") as handle:
        assert json.load(handle)["packetCount"] == 1
    assert _recommendations(run_dir)["fear"].startswith("awaiting judgment")


def _bundle(scale):
    return _owner_vector_materialization.ConceptVectorBundle(
        vectors=ConceptVectors(per_layer=[[scale] + [0.0] * 7] * 2),
        residual_norm_per_layer=[1.0] * 2,
        residual_norm_source="extraction-stimuli", stimulus_hash="h")


def _two_concept_sweep(root, name, family, monkeypatch, choose):
    """``_sweep`` with a second concept, ``calm``, whose vector is twice as
    long, so its injections carry half the declared alpha."""
    model, vocabulary = _scripted_model(family, PLAIN)
    script = _script_list(model)
    real = _owner_generate.generate

    def generate(model_, prompt, **kwargs):
        injections = kwargs.get("injections") or []
        alpha = injections[0].alpha if injections else None
        script[:] = [vocabulary[t] for t in choose(
            prompt, None if alpha is None else round(alpha, 6))]
        model.model.step = 0
        return real(model_, prompt, **kwargs)

    @contextmanager
    def provider(model_id, revision):
        yield model

    monkeypatch.setattr(_owner_vector_materialization, "extract_all",
                        lambda model, manifest, root: {"fear": _bundle(1.0),
                                                       "calm": _bundle(2.0)})
    monkeypatch.setattr(_owner_vector_materialization, "persist_vectors",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(_owner_generate, "generate", generate)
    try:
        return tasks.sweep(name, root, model_provider=provider, log=lambda *_: None)
    finally:
        monkeypatch.setattr(_owner_generate, "generate", real)


def test_a_mixed_grid_parks_one_concept_and_finishes_the_other(
        tmp_path, family, monkeypatch):
    root = str(tmp_path)
    _deferred_judged(root, "mx", monkeypatch, alphas=[0.2], prompts=(TOWN, SEA))
    _concept_fixture(root, "calm")
    es.attach("mx", ["calm"], root=root)
    scripts = {None: BASELINE,
               # fear (alpha 0.2): its first pair needs the judge.
               0.2: {TOWN: ANSWERED, SEA: UNANSWERED},
               # calm (alpha 0.1): nothing for a judge.
               0.1: {TOWN: UNANSWERED, SEA: ANSWERED}}
    run_dir = _two_concept_sweep(root, "mx", family, monkeypatch,
                                 lambda prompt, alpha: _reply(scripts[alpha])(prompt))
    recommendations = _recommendations(run_dir)
    assert recommendations["fear"].startswith("awaiting judgment")
    calm = recommendations["calm"]
    assert "awaiting" not in calm and "no pair needed a judge" in calm
    with open(os.path.join(run_dir, "judging-manifest.json"), encoding="utf-8") as handle:
        assert json.load(handle)["packetCount"] == 1
    with open(os.path.join(run_dir, "judging-map.json"), encoding="utf-8") as handle:
        packet_map = json.load(handle)["packets"]
    assert {meta["concept"] for meta in packet_map.values()} == {"fear"}
    with open(os.path.join(run_dir, "deferred-selection.json"), encoding="utf-8") as handle:
        assert set(json.load(handle)["concepts"]) == {"fear"}
    (awaiting,) = sweep_evidence.list_awaiting_judgment("mx", root)
    assert awaiting["run"] == os.path.basename(run_dir)
    # Completing the one job there is settles fear and leaves calm final.
    judgments = [{"packetID": pid, "judge": "opus-judge",
                  "winner": "B" if meta["baselineIsA"] else "A",
                  "model": paired_judge.DEFAULT_JUDGE_MODEL}
                 for pid, meta in packet_map.items()]
    judgment_dir = tasks.complete_sweep_judgment(
        "mx", os.path.basename(run_dir), judgments, root, log=lambda *_: None)
    with open(os.path.join(judgment_dir, "recommendations.json"), encoding="utf-8") as handle:
        judged = json.load(handle)
    assert set(judged) == {"fear"}
    assert judged["fear"]["winningCell"]["alpha"] == 0.2
    assert sweep_evidence.list_awaiting_judgment("mx", root) == []
