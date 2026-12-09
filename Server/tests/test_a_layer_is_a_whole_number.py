"""A steering layer is a whole number, and one that is not is refused.

This engine read a layer with ``int()``. That reads the older whole-number
spellings ``"7"`` and ``7.0`` as layer 7, which stays. It also read ``-0.5``
as layer 0, ``1.75`` as layer 1, and JSON ``true`` as layer 1, and then
stored or steered the layer it had made up: a document that names no layer
of the model ran at one, and the value sent was gone. The Mac engine cannot
decode such a file at all.

Refused now where a layer is written (a condition's slot), where a saved
agent's injection is run and where its file is checked, and, for a study
document written by hand, at ``verify`` on a draft and at submission and run
start for a frozen one.

Also here: a condition declared while another writer changes the draft is
checked against the document that is saved, not one read before it.
"""
import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from steerlab_server.experiment import (agent_identity, condition_slot_layers,
                                        experiment_store as store, lifecycle_gates,
                                        manifest_files, model_variant,
                                        steering_layers, study_admission, tasks)
from steerlab_server.experiment.manifest import Manifest
from steerlab_server.experiment.manifest_errors import ExperimentStoreError

import test_condition_slot_layers as slots
import test_steering_layer_refusal as agents

NOT_WHOLE = [-0.5, 1.75, True, False, "1.75", "two", None, [1], float("nan"),
             float("inf")]
WHOLE = [(7, 7), (0, 0), (7.0, 7), ("7", 7), (-1, -1), (2.0, 2)]


# -- the rule ---------------------------------------------------------------------

@pytest.mark.parametrize("value, layer", WHOLE)
def test_a_whole_number_in_any_older_spelling_is_that_layer(value, layer):
    read = steering_layers.whole_layer(value)
    assert read == layer and type(read) is int


@pytest.mark.parametrize("value", NOT_WHOLE)
def test_anything_else_is_no_layer(value):
    assert steering_layers.whole_layer(value) is None


# -- where a condition's slot is written ----------------------------------------------

def _declared(layer):
    return {"name": "other", "alphaInNormUnits": True,
            "slots": [{"concept": "fear", "layer": layer, "alpha": 0.2}]}


@pytest.mark.parametrize("layer, shown", [(-0.5, "-0.5"), (1.75, "1.75"),
                                           (True, "true"), ("two", '"two"')])
def test_declaring_a_slot_at_no_whole_layer_is_refused_and_writes_nothing(
        tmp_path, layer, shown):
    slots._vector(tmp_path, 4)
    slots._study(tmp_path)
    before = store.load_raw("study", str(tmp_path))
    with pytest.raises(ExperimentStoreError) as refused:
        store.declare_condition("study", _declared(layer), str(tmp_path))
    assert str(refused.value).startswith(
        f"condition 'other': its slot for 'fear' names layer {shown}, which is "
        "not a whole number")
    assert "whole number" in refused.value.repair_action
    assert store.load_raw("study", str(tmp_path)) == before


def test_an_ablating_slot_is_written_with_a_whole_layer_too(tmp_path):
    """Its layer is not where it acts, but it is stored, and the Mac engine
    cannot decode a study that stores anything else there."""
    slots._study(tmp_path)
    declared = _declared(1.75)
    declared["slots"][0]["mode"] = "ablate"
    with pytest.raises(ExperimentStoreError, match="not a whole number"):
        store.declare_condition("study", declared, str(tmp_path))


@pytest.mark.parametrize("layer", [3, 3.0, "3"])
def test_the_older_whole_number_spellings_are_still_written_as_the_layer(
        tmp_path, layer):
    slots._vector(tmp_path, 4)
    slots._study(tmp_path)
    document = store.declare_condition("study", _declared(layer), str(tmp_path))
    stored = document["conditions"][-1]["slots"][0]["layer"]
    assert stored == 3 and type(stored) is int


def test_a_sweeps_projection_is_held_to_it_as_well(tmp_path):
    slots._study(tmp_path)
    with pytest.raises(ExperimentStoreError, match="not a whole number"):
        store.add_conditions("study", [_declared(1.75)], str(tmp_path))


def test_the_engines_authoring_route_refuses_each_and_writes_nothing(
        tmp_path, monkeypatch):
    """The three requests that used to answer 200 and store layers 0, 1, 1."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from steerlab_server.api.app import app
    root = str(tmp_path)
    monkeypatch.setenv("STEERLAB_ROOT", root)
    slots._wired_study(root)
    slots._vector(root, 4)
    before = store.load_raw("wired", root)
    client = TestClient(app)
    client.get("/healthz")   # warm the lazy route build before asserting
    for layer in (-0.5, 1.75, True):
        refused = client.post("/api/authoring/wired/condition", json=_declared(layer))
        assert refused.status_code == 400, layer
        assert "which is not a whole number" in refused.json()["detail"]
        assert store.load_raw("wired", root) == before
    assert client.post("/api/authoring/wired/condition",
                       json=_declared(1)).status_code == 200


# -- a saved agent's injection ----------------------------------------------------------

@pytest.mark.parametrize("layer, shown", [(-0.5, "-0.5"), (1.75, "1.75"),
                                           (True, "true"), (None, "null")])
def test_an_agent_injection_at_no_whole_layer_refuses(tmp_path, layer, shown):
    """``-0.5`` used to steer layer 0, with a real saved vector."""
    vector = agents._save_vector(tmp_path, 4)
    with pytest.raises(steering_layers.Refusal) as refused:
        agents._steered(tmp_path, vector, layer)
    assert str(refused.value) == (
        f"variant 'fear-steer': its injection of 'fear' names layer {shown}, "
        "which is not a whole number; set the injection's layer to a whole "
        "number, one of the vector's layers; in a frozen study, save the "
        "corrected agent as a new agent, duplicate the study, attach the new "
        "agent to the copy, then validate and freeze it")


@pytest.mark.parametrize("layer", [2, 2.0, "2"])
def test_an_agent_injection_in_an_older_whole_spelling_steers_that_layer(
        tmp_path, layer):
    vector = agents._save_vector(tmp_path, 4)
    assert [cell.layer for cell in agents._steered(tmp_path, vector, layer)] == [2]


def test_an_agents_file_is_told_so_before_it_is_run(tmp_path):
    """The check a study's verify, submission, and run start make of an
    attached agent's file. It used to skip a layer it could not read and
    judge ``1.75`` as layer 1."""
    vector = agents._save_vector(tmp_path, 4)
    artifact = {"name": "fear-steer", "baseModelID": "test/model", "bandWidth": 1,
                "injections": [{"concept": "fear", "vectorArtifactID": vector,
                                "layer": 1.75, "alpha": 2.0}]}
    assert agent_identity._injection_problems(artifact, str(tmp_path)) == [
        "its injection of 'fear' names layer 1.75, which is not a whole number"]
    artifact["injections"][0]["layer"] = 1.0
    assert agent_identity._injection_problems(artifact, str(tmp_path)) == []


@pytest.mark.parametrize("layer", [1.75, None, 1])
def test_an_ablations_listed_layers_are_checked_whatever_its_layer_says(
        tmp_path, layer):
    """An ablation acts on its listed layers: its ``layer`` is not where it
    acts, is not judged, and does not decide whether the list is."""
    vector = agents._save_vector(tmp_path, 4)
    injection = {"concept": "fear", "vectorArtifactID": vector, "layer": layer,
                 "alpha": 1.0, "mode": "ablate", "layers": [1, 2]}
    artifact = {"name": "fear-ablate", "baseModelID": "test/model", "bandWidth": 1,
                "injections": [injection]}
    assert agent_identity._injection_problems(artifact, str(tmp_path)) == []
    injection["layers"] = [99]
    problems = agent_identity._injection_problems(artifact, str(tmp_path))
    assert len(problems) == 1 and "99" in problems[0]


# -- a study document written by hand ----------------------------------------------------

FRACTION = ("condition 'steered': its slot for 'fear' names layer 1.75, which is "
            "not a whole number")


@pytest.mark.parametrize("layer, shown", [(1.75, "1.75"), (-0.5, "-0.5"),
                                           (True, "true")])
def test_verify_names_it_on_a_draft_whatever_is_known_of_the_models_depth(
        tmp_path, layer, shown):
    manifest = slots._study(tmp_path, ("fear", layer, 0.2))
    expected = FRACTION.replace("1.75", shown)
    assert expected in manifest.verify(str(tmp_path))
    slots._vector(tmp_path, 4)
    assert expected in manifest.verify(str(tmp_path))


@pytest.mark.parametrize("layer", [2, 2.0, "2"])
def test_a_whole_layer_in_an_older_spelling_is_not_named(tmp_path, layer):
    slots._vector(tmp_path, 4)
    assert slots._sentences(slots._study(tmp_path, ("fear", layer, 0.2)), tmp_path) == []


def test_slots_that_do_not_run_are_not_judged(tmp_path):
    assert slots._sentences(
        slots._study(tmp_path, ("fear", 1.75, 1.0, "ablate")), tmp_path) == []
    os.remove(store._path("study", str(tmp_path)))
    assert slots._sentences(
        slots._study(tmp_path, ("fear", 1.75, 0.2),
                     variantConditions=[slots.FORWARD_AGENT]), tmp_path) == []


def test_a_run_or_submission_is_refused_with_a_repair_that_asks_for_a_whole_layer(
        tmp_path):
    manifest = slots._study(tmp_path, ("fear", 1.75, 0.2))
    refusal = study_admission.settings_refusal(manifest, str(tmp_path))
    assert isinstance(refusal, lifecycle_gates.LifecycleError)
    assert refusal.gate == lifecycle_gates.STUDY_DECLARATION
    assert str(refusal) == FRACTION
    assert refusal.repair_action.startswith(
        "declare the condition again with a whole-number layer its vector has "
        "(the same name replaces it): ")
    assert "experiment declare-condition study <condition>" in refusal.repair_action
    # Nothing was read to learn it, so the repair names no file.
    assert "the layers are read from" not in refusal.repair_action


def test_a_frozen_study_stays_readable_and_is_refused_when_run(tmp_path):
    """It still loads and verifies, so the runs it already has can be read.
    What it is told is that a run needs a corrected copy."""
    manifest = slots._study(tmp_path, ("fear", 1.75, 0.2), status="frozen")
    assert FRACTION not in manifest.verify(str(tmp_path))
    note = condition_slot_layers.frozen_advisory(manifest, str(tmp_path))
    assert note.startswith(
        "this study will be refused when its run is submitted or started, "
        "because " + FRACTION + ". To run it: duplicate the study, declare the "
        "condition again in the copy with a whole-number layer its vector has, "
        "then validate and freeze the copy: ")
    refusal = study_admission.settings_refusal(manifest, str(tmp_path))
    assert str(refusal) == FRACTION
    assert "experiment duplicate study study-v2" in refusal.repair_action


def test_both_kinds_of_slot_problem_are_said_together(tmp_path):
    slots._vector(tmp_path, 4)
    store.create("study", model_id=slots.MODEL, revision=slots.REVISION,
                 root=str(tmp_path))
    raw = store.load_raw("study", str(tmp_path))
    raw["concepts"] = [{"name": "fear", "stimulusSetHash": "h" * 64}]
    raw["conditions"] = [
        {"name": "fraction", "alphaInNormUnits": False,
         "slots": [{"concept": "fear", "layer": 1.75, "alpha": 0.2}]},
        {"name": "outside", "alphaInNormUnits": False,
         "slots": [{"concept": "fear", "layer": 4, "alpha": 0.2}]}]
    store.save_raw(raw, str(tmp_path))
    refusal = study_admission.settings_refusal(
        Manifest.load("study", str(tmp_path)), str(tmp_path))
    assert str(refusal) == (
        "condition 'fraction': its slot for 'fear' names layer 1.75, which is "
        "not a whole number; condition 'outside': its slot for 'fear' is at "
        "layer 4, which its vector does not have (layers 0 to 3)")
    assert "a whole-number layer its vector has" in refusal.repair_action
    assert ("(the layers are read from the vectors this workspace holds for "
            "test/model)") in refusal.repair_action


@pytest.mark.parametrize("frozen", [False, True])
def test_run_start_refuses_such_a_document_before_the_model_loads(tmp_path, frozen):
    root = str(tmp_path)
    prompts = slots._wired_study(root)
    raw = store.load_raw("wired", root)
    raw["conditions"][0]["slots"][0]["layer"] = 0.5
    if frozen:
        raw["status"] = "frozen"
    store.save_raw(raw, root)
    loads = []

    @contextmanager
    def counting_model(model_id, revision=None):
        loads.append(model_id)
        yield SimpleNamespace(model_id=model_id, revision=revision or slots.REVISION)

    with pytest.raises(lifecycle_gates.LifecycleError) as refused:
        tasks.run("wired", prompts, root, model_provider=counting_model,
                  log=lambda *_: None)
    assert str(refused.value) == (
        "condition 'steered': its slot for 'fear' names layer 0.5, which is "
        "not a whole number")
    assert ("duplicate wired wired-v2" in refused.value.repair_action) is frozen
    assert loads == []
    assert not os.path.isdir(os.path.join(root, "runs"))


# -- two writers ---------------------------------------------------------------------------

def test_a_condition_is_checked_against_the_draft_that_is_saved(tmp_path, monkeypatch):
    """One request declares a slot at layer 4 of a four-layer vector while the
    study carries an agent arm, so its conditions do not run and the slot is
    not judged. Before that request saves, another writer drops the agent
    arm: the conditions run now. The first request used to read the draft a
    second time, write the slot into it, and answer that it was declared. It
    is refused instead, as a write over a draft that changed, and the other
    writer's draft is what is stored."""
    root = str(tmp_path)
    slots._vector(tmp_path, 4)
    slots._study(tmp_path, variantConditions=[slots.FORWARD_AGENT])
    checked = []
    judge = condition_slot_layers.refuse_declared

    def then_another_writer(name, document, entries, at):
        judge(name, document, entries, at)   # passes: the conditions are inert
        checked.append(True)
        other = store.load_raw("study", root)
        other["variantConditions"] = []
        store.save_raw(other, root)

    monkeypatch.setattr(condition_slot_layers, "refuse_declared", then_another_writer)
    with pytest.raises(ExperimentStoreError) as refused:
        store.declare_condition("study", dict(slots.STEERED, name="other"), root)
    assert checked == [True]
    assert isinstance(refused.value, manifest_files.StaleManifestError)
    stored = store.load_raw("study", root)
    assert stored["variantConditions"] == []
    assert [c["name"] for c in stored["conditions"]] == ["steered"]
    # And nothing stored now fails the check the first request passed.
    assert slots._sentences(Manifest.load("study", root), tmp_path) == []


def test_declaring_a_condition_alone_still_writes_it(tmp_path):
    slots._vector(tmp_path, 4)
    slots._study(tmp_path)
    inside = dict(slots.STEERED, name="other",
                  slots=[{"concept": "fear", "layer": 3, "alpha": 0.2}])
    document = store.declare_condition("study", inside, str(tmp_path))
    assert [c["name"] for c in document["conditions"]] == ["steered", "other"]
    assert store.load_raw("study", str(tmp_path))["conditions"] == document["conditions"]
    # The returned document can be written again without another read.
    document["experimentDescription"] = "edited"
    store.save_raw(document, str(tmp_path))
