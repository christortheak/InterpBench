"""The other places this engine read a layer with ``int()``.

``test_a_layer_is_a_whole_number`` covers a condition's slot and a saved
agent's injection. These read one from a request or a document too, and
``int()`` gave them layer 1 for ``1.75`` and for JSON ``true``, and layer 0
for ``-0.5``:

* a cell given by hand to ``promote`` over HTTP, and a pinned winning cell;
* the layer ``experiment confirm`` copies from an agent's injection;
* a sweep grid's absolute layers;
* the layer ``validate`` reads at: a declared ``validationLayer`` (or an
  entry of ``validationLayers``), and, when none is declared, the first slot
  that names the concept;
* a Playground steering cell sent as ``true``.

An agent's injection that names no layer at all is named where the agent's
file is checked, refused by ``confirm``, and refused when it is run, where it
used to end the run with a ``KeyError``.

The whole-number spellings each place already read (``7``, ``7.0``, ``"7"``
where a string was read) are the same layer as before.
"""
import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from steerlab_server.api import dto
from steerlab_server.experiment import (agent_identity, confirmation,
                                        experiment_store as store, layer_resolution,
                                        lifecycle_gates, model_variant,
                                        promote as promote_mod, steering_layers,
                                        tasks)
from steerlab_server.experiment.manifest import Manifest
from steerlab_server.experiment.manifest_errors import ExperimentStoreError

import test_condition_slot_layers as slots
import test_confirmation as confirms
import test_steering_layer_refusal as agents
import test_sweep_grid as grids
import test_sweep_promote as sweeps

NOT_WHOLE = [(1.75, "1.75"), (-0.5, "-0.5"), (True, "true")]


def _router_client(monkeypatch, root):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from steerlab_server.api.routes import ServiceState, build_router
    monkeypatch.setenv("STEERLAB_ROOT", root)
    app = FastAPI()
    app.include_router(build_router(ServiceState()))
    return TestClient(app)


def _agents(root):
    return sorted(v["name"] for v in model_variant.list_variants(root))


# -- promote: a cell given by hand ------------------------------------------------------

@pytest.mark.parametrize("layer, _", NOT_WHOLE)
def test_a_hand_given_cell_at_no_whole_layer_mints_no_agent(
        tmp_path, monkeypatch, layer, _):
    """``{"layer": 1.75}`` used to answer 200 with an agent at layer 1."""
    root = str(tmp_path)
    sweeps._promotable(root, name="rt")
    client = _router_client(monkeypatch, root)
    before = _agents(root)
    refused = client.post("/api/experiment/rt/promote", json={
        "concept": "fear", "cell": {"layer": layer, "alpha": 0.2},
        "overrideReason": "the adjacent layer"})
    assert refused.status_code == 400, refused.text
    assert refused.json()["detail"] == (
        'cell must be {"layer": int, "alpha": number}')
    assert _agents(root) == before


@pytest.mark.parametrize("layer", [5, 5.0, "5"])
def test_a_hand_given_cell_in_an_older_whole_spelling_is_that_layer(
        tmp_path, monkeypatch, layer):
    root = str(tmp_path)
    sweeps._promotable(root, name="rt")
    client = _router_client(monkeypatch, root)
    minted = client.post("/api/experiment/rt/promote", json={
        "concept": "fear", "cell": {"layer": layer, "alpha": 0.2},
        "overrideReason": "the adjacent layer"})
    assert minted.status_code == 200, minted.text
    variant = minted.json()["variant"]
    assert variant["promotion"]["winningCell"] == {"layer": 5, "alpha": 0.2}
    assert type(variant["injections"][0]["layer"]) is int
    assert variant["injections"][0]["layer"] == 5


def test_a_pinned_cell_at_no_whole_layer_does_not_agree_with_the_sweeps(
        tmp_path, monkeypatch):
    """A pin of layer 3.75 used to be read as 3, agree with the sweep's
    layer 3, and mint."""
    root = str(tmp_path)
    sweeps._experiment_with_concept(root, "rtp")
    stimulus_hash = Manifest.load("rtp", root).concepts[0].stimulus_set_hash
    sweeps._vector_artifact(root, stimulus_hash=stimulus_hash)
    named = sweeps._sweep_evidence_run(root, "rtp", sweeps._pinned_entry())
    client = _router_client(monkeypatch, root)
    before = _agents(root)
    refused = client.post("/api/experiment/rtp/promote", json={
        "concept": "fear",
        "pins": {"sweepRun": named, "winningCell": {"layer": 3.75, "alpha": 0.4}}})
    assert refused.status_code == 400, refused.text
    assert "pins.winningCell must be" in refused.json()["detail"]
    assert _agents(root) == before
    agreed = client.post("/api/experiment/rtp/promote", json={
        "concept": "fear",
        "pins": {"sweepRun": named, "winningCell": {"layer": 3.0, "alpha": 0.4}}})
    assert agreed.status_code == 200, agreed.text


@pytest.mark.parametrize("layer, shown", NOT_WHOLE)
def test_promote_itself_refuses_such_a_cell_from_any_caller(tmp_path, layer, shown):
    root = str(tmp_path)
    sweeps._promotable(root, name="ov")
    before = _agents(root)
    with pytest.raises(promote_mod.PromoteError) as refused:
        promote_mod.promote("ov", "fear", cell=(layer, 0.2), root=root,
                            override_reason="the adjacent layer",
                            log=lambda *_: None)
    assert str(refused.value) == (
        f"promote: the cell given by hand names layer {shown}, which is not a "
        "whole number")
    assert _agents(root) == before


def test_a_missing_study_or_concept_is_still_said_before_the_cell(tmp_path):
    root = str(tmp_path)
    with pytest.raises(FileNotFoundError):
        promote_mod.promote("absent", "fear", cell=(1.75, 0.2), root=root,
                            log=lambda *_: None)
    sweeps._promotable(root, name="ov")
    with pytest.raises(promote_mod.PromoteError, match="is not attached"):
        promote_mod.promote("ov", "joy", cell=(1.75, 0.2), root=root,
                            log=lambda *_: None)


def test_promote_itself_refuses_such_a_pinned_cell(tmp_path):
    root = str(tmp_path)
    sweeps._experiment_with_concept(root, "rtp")
    stimulus_hash = Manifest.load("rtp", root).concepts[0].stimulus_set_hash
    sweeps._vector_artifact(root, stimulus_hash=stimulus_hash)
    named = sweeps._sweep_evidence_run(root, "rtp", sweeps._pinned_entry())
    with pytest.raises(promote_mod.PromoteError) as refused:
        promote_mod.promote(
            "rtp", "fear", root=root, log=lambda *_: None,
            pins=promote_mod.PromotionPins(sweep_run=named,
                                           winning_cell=(3.75, 0.4)))
    assert str(refused.value) == (
        "promote: the pinned contract's cell names layer 3.75, which is not a "
        "whole number")


# -- confirm: the layer copied from an agent --------------------------------------------

@pytest.mark.parametrize("layer, shown", NOT_WHOLE)
def test_confirm_refuses_an_agent_at_no_whole_layer_and_writes_nothing(
        tmp_path, layer, shown):
    """It used to write conditions at the layer ``int()`` made of it."""
    root = str(tmp_path)
    confirms._experiment_with_concept(root, "cf")
    confirms._agent_fixture(root, layer=layer)
    before = store.load_raw("cf", root)
    with pytest.raises(confirmation.ConfirmationError) as refused:
        confirmation.attach_perturbations("cf", "fear-agent", root=root,
                                          log=lambda *_: None)
    assert str(refused.value) == (
        f"agent 'fear-agent': its injection of 'fear' names layer {shown}, "
        "which is not a whole number")
    assert "whole number" in refused.value.repair_action
    assert store.load_raw("cf", root) == before


@pytest.mark.parametrize("layer", [17, 17.0, "17"])
def test_confirm_reads_an_older_whole_spelling_as_that_layer(tmp_path, layer):
    root = str(tmp_path)
    confirms._experiment_with_concept(root, "cf")
    confirms._agent_fixture(root, layer=layer)
    document = confirmation.attach_perturbations("cf", "fear-agent", root=root,
                                                 log=lambda *_: None)
    cell = document["perturbationPolicy"]["cell"]
    assert cell["layer"] == 17 and type(cell["layer"]) is int
    assert {s["layer"] for c in document["conditions"] for s in c["slots"]} == {17}


def test_the_confirm_route_answers_400(tmp_path, monkeypatch):
    root = str(tmp_path)
    confirms._experiment_with_concept(root, "cf")
    confirms._agent_fixture(root, layer=1.75)
    client = _router_client(monkeypatch, root)
    refused = client.post("/api/experiment/cf/confirm", json={"agent": "fear-agent"})
    assert refused.status_code == 400, refused.text
    assert "names layer 1.75, which is not a whole number" in refused.json()["detail"]


def test_confirm_refuses_an_agent_whose_injection_names_no_layer(tmp_path):
    root = str(tmp_path)
    confirms._experiment_with_concept(root, "cf")
    confirms._agent_fixture(root, injections=[
        {"concept": "fear", "vectorArtifactID": "runs/x/fear", "alpha": 0.75}])
    with pytest.raises(confirmation.ConfirmationError) as refused:
        confirmation.attach_perturbations("cf", "fear-agent", root=root,
                                          log=lambda *_: None)
    assert str(refused.value) == (
        "agent 'fear-agent': its injection of 'fear' names no layer")


# -- a sweep grid's absolute layers -------------------------------------------------------

@pytest.mark.parametrize("layers, shown", [([1.75], "1.75"), ([True], "true"),
                                            ([13, 18.5], "18.5"),
                                            ([-0.5, 3], "-0.5")])
def test_a_grid_layer_that_is_not_whole_is_refused_and_writes_nothing(
        tmp_path, layers, shown):
    """``[13, 18.5]`` used to be stored as the depths of layers 13 and 18."""
    root = str(tmp_path)
    grids._draft(root)
    grids._vector_sidecar(root, layer_count=34)
    with pytest.raises(ExperimentStoreError) as refused:
        store.set_sweep_grid("s", layers=layers, root=root)
    assert str(refused.value) == (
        f"the layer axis names layer {shown}, which is not a whole number")
    assert refused.value.gate == lifecycle_gates.SWEEP_GRID_RULE
    assert "--layers" in refused.value.repair_action
    assert "sweep" not in store.load_raw("s", root)


def test_a_grid_in_the_older_whole_spellings_is_those_layers(tmp_path):
    root = str(tmp_path)
    grids._draft(root)
    grids._vector_sidecar(root, layer_count=34)
    document = store.set_sweep_grid("s", layers=[13.0, "18", 28], root=root)
    assert document["_sweepGrid"]["resolvedLayers"] == [13, 18, 28]


def test_the_grid_route_refuses_it_too(tmp_path, monkeypatch):
    client = grids._http_client(tmp_path, monkeypatch)
    refused = client.post("/api/authoring/web/sweep-grid",
                          json={"layers": [13, 18.5]})
    assert refused.status_code == 400, refused.text
    assert "names layer 18.5, which is not a whole number" in refused.json()["detail"]
    assert "sweep" not in store.load_raw("web", str(tmp_path))


# -- the layer validate reads at ----------------------------------------------------------

def _wired(root, *, slot_layer=1, status=None, **declared):
    slots._wired_study(root)
    raw = store.load_raw("wired", root)
    raw["conditions"][0]["slots"][0]["layer"] = slot_layer
    raw.update(declared)
    if status:
        raw["status"] = status
    store.save_raw(raw, root)
    return Manifest.load("wired", root)


def _validate_loading_nothing(root):
    loads = []

    @contextmanager
    def counting_model(model_id, revision=None):
        loads.append(model_id)
        yield SimpleNamespace(model_id=model_id, revision=revision or slots.REVISION)

    with pytest.raises(lifecycle_gates.LifecycleError) as refused:
        tasks.validate("wired", root, model_provider=counting_model,
                       log=lambda *_: None)
    assert loads == []
    assert not os.path.isdir(os.path.join(root, "runs"))
    return refused.value


@pytest.mark.parametrize("layer, shown", NOT_WHOLE)
def test_validate_refuses_a_declared_layer_that_is_not_whole_before_the_model_loads(
        tmp_path, layer, shown):
    """It used to print a verify warning and read at layer 1 (or 0)."""
    root = str(tmp_path)
    _wired(root, validationLayer=layer)
    refusal = _validate_loading_nothing(root)
    assert str(refusal) == (
        f"validationLayer names layer {shown}, which is not a whole number")
    assert refusal.gate == lifecycle_gates.STUDY_DECLARATION
    assert "validationLayer" in refusal.repair_action
    assert "whole number" in refusal.repair_action


def test_validate_refuses_a_listed_layer_that_is_not_whole(tmp_path):
    root = str(tmp_path)
    _wired(root, validationLayers=[1, 2.5])
    assert str(_validate_loading_nothing(root)) == (
        "validationLayers names layer 2.5, which is not a whole number")


@pytest.mark.parametrize("frozen", [False, True])
def test_validate_refuses_the_slot_layer_it_would_inherit(tmp_path, frozen):
    """With no validationLayer declared, a concept is read at the layer of the
    first slot that names it: the Manifest's ``int()`` of ``0.5``, layer 0."""
    root = str(tmp_path)
    _wired(root, slot_layer=0.5, status="frozen" if frozen else None)
    refusal = _validate_loading_nothing(root)
    assert str(refusal) == (
        "condition 'steered': its slot for 'fear' names layer 0.5, which is "
        "not a whole number (no validationLayer is declared, so 'fear' is "
        "read at that slot's layer)")
    assert ("experiment duplicate wired wired-v2" in refusal.repair_action) is frozen


@pytest.mark.parametrize("declared", [{"validationLayer": 2},
                                      {"validationLayerFraction": 0.5},
                                      {"validationLayers": [1, 2]},
                                      {"validationLayerFractions": [0.2, 0.6]}])
def test_a_slot_layer_validate_does_not_read_is_not_its_refusal(tmp_path, declared):
    manifest = _wired(str(tmp_path), slot_layer=0.5, **declared)
    assert layer_resolution.read_layer_refusal(manifest) is None
    assert [r.layer for r in layer_resolution.validation_layer_resolutions(
        manifest, "fear", 4)] == [r.layer for r in _resolutions(declared)]


def _resolutions(declared):
    from steerlab_server.experiment import validation_layer as vl
    return vl.resolve_all(
        declared_layers=declared.get("validationLayers"),
        declared_fractions=declared.get("validationLayerFractions"),
        declared_layer=declared.get("validationLayer"),
        declared_fraction=declared.get("validationLayerFraction"),
        condition_layer=None, layer_count=4)


@pytest.mark.parametrize("declared, layers", [
    ({"validationLayer": 3}, [3]), ({"validationLayer": 3.0}, [3]),
    ({"validationLayers": [1, 2.0]}, [1, 2]), ({}, [1])])
def test_whole_layers_are_read_where_they_were(tmp_path, declared, layers):
    manifest = _wired(str(tmp_path), **declared)
    assert layer_resolution.read_layer_refusal(manifest) is None
    assert [r.layer for r in layer_resolution.validation_layer_resolutions(
        manifest, "fear", 4)] == layers


@pytest.mark.parametrize("slot_layer", [2, 2.0, "2"])
def test_an_inherited_slot_layer_in_an_older_whole_spelling_is_that_layer(
        tmp_path, slot_layer):
    manifest = _wired(str(tmp_path), slot_layer=slot_layer)
    assert layer_resolution.read_layer_refusal(manifest) is None
    assert [r.layer for r in layer_resolution.validation_layer_resolutions(
        manifest, "fear", 4)] == [2]


def test_the_reader_itself_refuses_so_no_caller_reads_a_made_up_layer(tmp_path):
    """Extract's logit-lens report asks the same reader, and records the
    reason it skipped."""
    manifest = _wired(str(tmp_path), slot_layer=0.5)
    with pytest.raises(RuntimeError, match="names layer 0.5, which is not a whole"):
        layer_resolution.validation_layer_resolutions(manifest, "fear", 4)
    manifest = _wired_again(tmp_path, validationLayer=1.75)
    with pytest.raises(RuntimeError, match="validationLayer names layer 1.75"):
        layer_resolution.validation_layer_resolutions(manifest, "fear", 4)


def _wired_again(tmp_path, **declared):
    root = str(tmp_path / "again")
    os.makedirs(root)
    return _wired(root, **declared)


@pytest.mark.parametrize("verb, stages, refused", [
    ("validate", None, True), ("pipeline", ["extract", "validate"], True),
    ("pipeline", ["extract", "sweep"], False), ("extract", None, False)])
def test_a_submission_that_would_validate_is_refused_before_the_queue(
        tmp_path, verb, stages, refused):
    from steerlab_server.api import submissions
    root = str(tmp_path)
    manifest = _wired(root, validationLayer=1.75)
    if not refused:
        submissions._refuse_settings(manifest, verb, stages, root)
        return
    with pytest.raises(submissions.SubmissionRefusal) as refusal:
        submissions._refuse_settings(manifest, verb, stages, root)
    assert "validationLayer names layer 1.75, which is not a whole number" in str(
        refusal.value)
    assert refusal.value.code == lifecycle_gates.STUDY_DECLARATION


def test_the_repair_names_the_field_that_was_found(tmp_path):
    """A list's repair used to say to give ``validationLayer``: followed, it
    adds a scalar beside the list, which is a second violation."""
    listed = _wired(str(tmp_path), validationLayers=[1, 2.5])
    assert layer_resolution.read_layer_refusal(listed).repair_action == (
        "give every entry of validationLayers as a whole number in the study's "
        "manifest: one of the model's layers, counting from 0")
    scalar = _wired_again(tmp_path, validationLayer=1.75)
    assert layer_resolution.read_layer_refusal(scalar).repair_action == (
        "give validationLayer as a whole number in the study's manifest: one "
        "of the model's layers, counting from 0")


def test_a_frozen_studys_repair_names_the_field_too(tmp_path):
    frozen = _wired(str(tmp_path), status="frozen", validationLayers=[1, 2.5])
    repair = layer_resolution.read_layer_refusal(frozen).repair_action
    assert repair.startswith(
        "duplicate the study, give every entry of validationLayers as a whole "
        "number in the copy's manifest (one of the model's layers, counting "
        "from 0), then validate and freeze the copy: ")
    assert "experiment duplicate wired wired-v2" in repair


def test_validate_refuses_before_the_step_that_can_write(tmp_path, monkeypatch):
    """The refusal comes before the step that pins the default battery into
    an unpinned draft with agent arms. What is shown here is the order: that
    step is not reached."""
    from steerlab_server.experiment import validation_workflow
    root = str(tmp_path)
    _wired(root, validationLayer=1.75)

    def no_write(*_args, **_kwargs):
        raise AssertionError("validate wrote before it refused")

    monkeypatch.setattr(validation_workflow, "_autopin_capability_battery", no_write)
    before = store.load_raw("wired", root)
    _validate_loading_nothing(root)
    assert store.load_raw("wired", root) == before


# What is judged is what the rule reads, in the rule's own order.

def _slot_sentence(layer="0.5"):
    return (f"condition 'steered': its slot for 'fear' names layer {layer}, "
            "which is not a whole number (no validationLayer is declared, so "
            "'fear' is read at that slot's layer)")


def _sentences(manifest):
    return [sentence for sentence, _ in layer_resolution.read_layer_findings(manifest)]


def test_an_empty_list_declares_nothing_so_the_next_rule_is_judged(tmp_path):
    from steerlab_server.experiment import validation_layer as vl
    assert vl.resolve_all(declared_layers=[], declared_layer=3, layer_count=4)[
        0].source == vl.DECLARED_INDEX
    assert _sentences(_wired(str(tmp_path), validationLayers=[],
                             validationLayer=1.75)) == [
        "validationLayer names layer 1.75, which is not a whole number"]
    assert _sentences(_wired_again(tmp_path, slot_layer=0.5, validationLayers=[],
                                   validationLayerFractions=[])) == [_slot_sentence()]


def test_a_fraction_that_is_not_a_number_falls_through_to_the_slot(tmp_path):
    from steerlab_server.experiment import validation_layer as vl
    for fraction in (float("nan"), float("inf")):
        assert vl.resolve(declared_layer=None, declared_fraction=fraction,
                          condition_layer=0, layer_count=4).source == vl.STEERING_CONDITION
    manifest = _wired(str(tmp_path), slot_layer=0.5)
    manifest.raw["validationLayerFraction"] = float("nan")
    assert _sentences(manifest) == [_slot_sentence()]
    manifest.raw["validationLayerFraction"] = float("inf")
    assert _sentences(manifest) == [_slot_sentence()]


@pytest.mark.parametrize("fraction", [0, 1, 0.5])
def test_a_whole_number_fraction_is_still_a_declared_fraction(tmp_path, fraction):
    from steerlab_server.experiment import validation_layer as vl
    assert vl.resolve(declared_layer=None, declared_fraction=fraction,
                      condition_layer=0, layer_count=4).source == vl.DECLARED_FRACTION
    assert _sentences(_wired(str(tmp_path), slot_layer=0.5,
                             validationLayerFraction=fraction)) == []


def test_a_null_entry_of_the_list_is_named(tmp_path):
    assert _sentences(_wired(str(tmp_path), validationLayers=[1, None])) == [
        "validationLayers names layer null, which is not a whole number"]


def test_an_ablating_slot_is_judged_here_because_validate_reads_it(tmp_path):
    """The run does not act at an ablating slot's ``layer``, so the run's
    check leaves it alone. ``validate``'s inherited read is the first slot
    that names the concept, whatever its mode."""
    root = str(tmp_path)
    slots._wired_study(root)
    raw = store.load_raw("wired", root)
    raw["conditions"][0]["slots"][0].update(layer=0.5, mode="ablate")
    store.save_raw(raw, root)
    manifest = Manifest.load("wired", root)
    assert _sentences(manifest) == [_slot_sentence()]
    refusal = layer_resolution.read_layer_refusal(manifest)
    # `declare-condition --slots` writes a steering slot: that repair would
    # replace the ablation.
    assert "declare-condition" not in refusal.repair_action
    assert refusal.repair_action == (
        "give each named slot's layer as a whole number in the study's "
        "manifest: one of the model's layers, counting from 0")
    # The reader does read an ablating slot's layer: with a whole one, there.
    raw["conditions"][0]["slots"][0]["layer"] = 2
    store.save_raw(raw, root)
    whole = Manifest.load("wired", root)
    assert layer_resolution.read_layer_refusal(whole) is None
    assert [r.layer for r in layer_resolution.validation_layer_resolutions(
        whole, "fear", 4)] == [2]


def test_a_frozen_study_with_an_ablating_slot_is_told_to_correct_the_copy(tmp_path):
    root = str(tmp_path)
    slots._wired_study(root)
    raw = store.load_raw("wired", root)
    raw["conditions"][0]["slots"][0].update(layer=0.5, mode="ablate")
    raw["status"] = "frozen"
    store.save_raw(raw, root)
    repair = layer_resolution.read_layer_refusal(
        Manifest.load("wired", root)).repair_action
    assert repair.startswith(
        "duplicate the study, give each named slot's layer as a whole number "
        "in the copy's manifest")
    assert "declare-condition" not in repair
    assert "experiment duplicate wired wired-v2" in repair


def test_a_frozen_study_with_such_a_declared_layer_is_told_what_is_wrong(tmp_path):
    """A frozen study that declares a layer that is not whole fails its own
    verification, and validate used to answer with that refusal, whose repair
    is to restore pinned files. Nothing drifted: it is told the layer."""
    root = str(tmp_path)
    _wired(root, status="frozen", validationLayer=1.75)
    refusal = _validate_loading_nothing(root)
    assert refusal.gate == lifecycle_gates.STUDY_DECLARATION
    assert str(refusal) == (
        "validationLayer names layer 1.75, which is not a whole number")
    assert "experiment duplicate wired wired-v2" in refusal.repair_action


def test_a_pipeline_that_runs_and_validates_is_told_the_runs_refusal_first(tmp_path):
    from steerlab_server.api import submissions
    root = str(tmp_path)
    manifest = _wired(root, slot_layer=0.5)
    with pytest.raises(submissions.SubmissionRefusal) as refusal:
        submissions._refuse_settings(manifest, "pipeline", ["run", "validate"], root)
    assert "names layer 0.5, which is not a whole number" in str(refusal.value)
    assert "is read at that slot's layer" not in str(refusal.value)
    declared = _wired_again(tmp_path, validationLayer=1.75)
    with pytest.raises(submissions.SubmissionRefusal, match="validationLayer names"):
        submissions._refuse_settings(declared, "pipeline", ["run", "validate"],
                                     str(tmp_path / "again"))


def test_extracts_lens_report_says_why_it_skipped(tmp_path):
    import json
    from steerlab_server.experiment import extraction_workflow
    manifest = _wired(str(tmp_path), slot_layer=0.5)
    bundles = {"fear": SimpleNamespace(vectors=SimpleNamespace(layer_count=4))}
    extraction_workflow._write_logit_lens_vocabulary(
        bundles, manifest, None, str(tmp_path), lambda *_: None)
    with open(tmp_path / "logit-lens-vocabulary.json", encoding="utf-8") as handle:
        assert json.load(handle) == {
            "fear": "logit-lens vocabulary skipped: " + _slot_sentence()}


# -- a Playground steering cell ---------------------------------------------------------------

@pytest.mark.parametrize("layer", [True, False])
def test_a_playground_cell_whose_layer_is_a_boolean_is_refused(layer):
    """``true`` used to be read as layer 1. A fraction was refused already."""
    from pydantic import ValidationError
    with pytest.raises(ValidationError, match="whole number"):
        dto.InjectionDTO(layer=layer, alpha=1.0)


@pytest.mark.parametrize("layer", [1.75, -0.5])
def test_a_playground_cell_at_a_fraction_is_refused_as_before(layer):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        dto.InjectionDTO(layer=layer, alpha=1.0)


@pytest.mark.parametrize("layer", [7, 7.0, "7"])
def test_a_playground_cell_in_an_older_whole_spelling_is_that_layer(layer):
    cell = dto.InjectionDTO(layer=layer, alpha=1.0)
    assert cell.layer == 7 and type(cell.layer) is int


def test_the_playground_route_answers_422(tmp_path, monkeypatch):
    client = _router_client(monkeypatch, str(tmp_path))
    refused = client.post("/api/generate", json={"text": "hi", "injections": [
        {"layer": True, "alpha": 1.0, "vector": [0.0]}]})
    assert refused.status_code == 422, refused.text
    assert "layer must be a whole number, not a Boolean" in refused.text


# -- an injection that names no layer ---------------------------------------------------------

def _steering_without_a_layer(vector, **more):
    return model_variant.ModelVariant(
        name="fear-steer", base_model_id="test/model",
        injections=[{"concept": "fear", "vectorArtifactID": vector, "alpha": 2.0,
                     **more}],
        band_width=1, alpha_in_norm_units=False)


def test_a_steering_injection_that_names_no_layer_refuses_when_it_is_run(tmp_path):
    """It used to raise ``KeyError: 'layer'`` wherever nothing had checked the
    agent's file first."""
    vector = agents._save_vector(tmp_path, 4)
    with pytest.raises(steering_layers.Refusal) as refused:
        model_variant.variant_injections(
            _steering_without_a_layer(vector), root=str(tmp_path))
    assert str(refused.value) == (
        "variant 'fear-steer': its injection of 'fear' names no layer; set the "
        "injection's layer to a whole number, one of the vector's layers; in a "
        "frozen study, save the corrected agent as a new agent, duplicate the "
        "study, attach the new agent to the copy, then validate and freeze it")


def test_the_injection_is_named_by_its_vector_when_it_states_no_concept(tmp_path):
    """As the agent's file check names it."""
    vector = agents._save_vector(tmp_path, 4)
    variant = _steering_without_a_layer(vector)
    del variant.injections[0]["concept"]
    with pytest.raises(steering_layers.Refusal,
                       match=f"its injection of '{vector}' names no layer"):
        model_variant.variant_injections(variant, root=str(tmp_path))


def test_the_refusal_is_not_asked_of_an_ablation(tmp_path):
    """An ablation acts on its listed layers, and this engine does not ask it
    for a ``layer`` (0.9.25 did, and ended on a missing one the same way).
    This guards the new refusal against being applied to it."""
    import warnings
    vector = agents._save_vector(tmp_path, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cells = model_variant.variant_injections(
            _steering_without_a_layer(vector, mode="ablate", layers=[1, 2]),
            root=str(tmp_path))
    assert sorted(cell.layer for cell in cells) == [1, 2]


NO_LAYER_ARM = (
    "variant 'refused': its injection of 'fear' names no layer; set the "
    "injection's layer to a whole number, one of the vector's layers; in a "
    "frozen study, save the corrected agent as a new agent, duplicate the "
    "study, attach the new agent to the copy, then validate and freeze it")


def test_a_study_with_such_an_agent_is_refused_before_anything_is_measured(
        tmp_path, monkeypatch):
    """The ordinary case, as it was before: the run-start check names it."""
    raised, records, files = agents._run_three_arms(tmp_path, monkeypatch,
                                                    placement={})
    assert isinstance(raised, lifecycle_gates.LifecycleError)
    assert "agent arm 'refused': its injection of 'fear' names no layer" in str(raised)
    assert records == [] and files == []


def test_a_studys_run_stops_at_such_an_agent_when_the_start_check_did_not_see_it(
        tmp_path, monkeypatch):
    """Where the start check does not see the agent's file, the run used to
    record ``'layer'`` as that arm's error, measure the arms after it, and
    finish with a report. It stops, as it does at a layer the vector does not
    have: the arms before it keep their records, and no report is written."""
    from steerlab_server.experiment import study_admission
    monkeypatch.setattr(study_admission, "agent_arm_refusal",
                        lambda manifest, root=None: None)
    raised, records, files = agents._run_three_arms(tmp_path, monkeypatch,
                                                    placement={})
    assert isinstance(raised, steering_layers.Refusal)
    assert str(raised) == NO_LAYER_ARM
    assert [record["condition"] for record in records] == ["baseline", "before"]
    assert not any("error" in record for record in records)
    assert "generations.jsonl" in files and "report.json" not in files


def test_a_playground_turn_with_such_an_agent_answers_400(tmp_path, monkeypatch):
    """It used to end in a server error (500); on the stream, in an error
    event with no status."""
    import test_agent_create as base
    import test_agent_effort_paths as chat
    client, _ = chat.chat_client(tmp_path, monkeypatch, chat.effort_llama())
    reference, _ = base.make_vector(tmp_path, model=chat.MODEL,
                                    revision=chat.REVISION, name="fear")
    body = {"variant": {"name": "fear-steer", "baseModelID": chat.MODEL,
                        "baseRevision": chat.REVISION,
                        "promptMode": "chatAssistant", "alphaInNormUnits": False,
                        "injections": [{"concept": "fear", "alpha": 2.0,
                                        "vectorArtifactID": reference}]},
            "messages": [{"role": "user", "content": chat.PROMPT}], "maxTokens": 2}
    said = "variant 'fear-steer': its injection of 'fear' names no layer"
    answer = client.post("/api/variant/generate", json=body)
    assert answer.status_code == 400, answer.text
    assert said in answer.json()["detail"]
    stream = client.post("/api/variant/generate/stream", json=body)
    last = chat.events(stream.text)[-1]
    assert last.get("errorStatus") == 400 and said in last["error"], last


def test_an_agents_file_is_told_it_names_no_layer(tmp_path):
    vector = agents._save_vector(tmp_path, 4)
    artifact = {"name": "fear-steer", "baseModelID": "test/model", "bandWidth": 1,
                "injections": [{"concept": "fear", "vectorArtifactID": vector,
                                "alpha": 2.0}]}
    assert agent_identity._injection_problems(artifact, str(tmp_path)) == [
        "its injection of 'fear' names no layer"]


def test_an_ablation_that_names_no_layer_is_not_told_so(tmp_path):
    """Its ``layer`` is not where it acts."""
    vector = agents._save_vector(tmp_path, 4)
    artifact = {"name": "fear-ablate", "baseModelID": "test/model", "bandWidth": 1,
                "injections": [{"concept": "fear", "vectorArtifactID": vector,
                                "alpha": 1.0, "mode": "ablate", "layers": [1, 2]}]}
    assert agent_identity._injection_problems(artifact, str(tmp_path)) == []


def test_a_study_that_attaches_such_an_agent_is_told_at_verify_and_refused(tmp_path):
    """Verify on a draft, and the check submission and run start make."""
    import test_agent_round2 as arms
    from steerlab_server.experiment import study_admission
    vector = agents._save_vector(tmp_path, 4)
    manifest = arms.study_with_arm(tmp_path, {"injections": [
        {"concept": "fear", "vectorArtifactID": vector, "alpha": 2.0}]})
    sentence = "its injection of 'fear' names no layer"
    assert any(sentence in problem for problem in
               agent_identity.manifest_arm_problems(manifest, str(tmp_path)))
    assert any(sentence in violation for violation in manifest.verify(str(tmp_path)))
    assert sentence in str(study_admission.agent_arm_refusal(manifest, str(tmp_path)))


# -- promote: a layer read from stored sweep evidence -----------------------------------
#
# A sweep writes whole layers. Evidence that was imported, recovered, or edited
# by hand may not hold one, and ``int()`` read 3.75 as 3 and JSON ``true`` as 1:
# the agent's certificate then credited the criterion with a cell it did not
# select.

SELECTS_WHOLE = (
    ", which is not a whole number — a sweep selects among whole layers, so "
    "this is not a cell its criterion selected; re-run the sweep, or promote "
    "with an explicit cell override (stamped manualOverride)")


def _evidence_study(root, name, layer):
    """A study with a vector and one sweep run that records ``layer``."""
    sweeps._experiment_with_concept(root, name)
    stimulus_hash = Manifest.load(name, root).concepts[0].stimulus_set_hash
    sweeps._vector_artifact(root, stimulus_hash=stimulus_hash)
    return sweeps._sweep_evidence_run(root, name, sweeps._pinned_entry(layer=layer))


def _evidence_bytes(root, run):
    with open(os.path.join(root, "runs", run, "recommendations.json"), "rb") as handle:
        return handle.read()


def _run_sentence(run, shown):
    return (f"promote: sweep run '{run}' (recommendations.json, the winningCell "
            f"for 'fear') names layer {shown}" + SELECTS_WHOLE)


@pytest.mark.parametrize("layer, shown", [(3.75, "3.75"), (True, "true")])
@pytest.mark.parametrize("how", ["named run", "newest run", "pinned run",
                                 "pinned run and a whole pinned cell"])
def test_sweep_evidence_at_no_whole_layer_mints_no_agent(tmp_path, layer, shown, how):
    """Layer 3.75 used to mint an agent at layer 3, stamped
    ``promotedBy: criterion`` with ``winningCell.layer: 3``; a pin of layer 3
    agreed with it."""
    root = str(tmp_path)
    run = _evidence_study(root, "ev", layer)
    before, evidence = _agents(root), _evidence_bytes(root, run)
    arguments = {
        "named run": {"sweep_run": run},
        "newest run": {},
        "pinned run": {"pins": promote_mod.PromotionPins(sweep_run=run)},
        "pinned run and a whole pinned cell": {"pins": promote_mod.PromotionPins(
            sweep_run=run, winning_cell=(3, 0.4))},
    }[how]
    with pytest.raises(promote_mod.PromoteError) as refused:
        promote_mod.promote("ev", "fear", root=root, log=lambda *_: None, **arguments)
    assert str(refused.value) == _run_sentence(run, shown)
    assert _agents(root) == before
    assert _evidence_bytes(root, run) == evidence


@pytest.mark.parametrize("layer", [3.0, "3"])
def test_sweep_evidence_in_an_older_whole_spelling_is_that_layer(tmp_path, layer):
    root = str(tmp_path)
    run = _evidence_study(root, "ev", layer)
    minted = promote_mod.promote("ev", "fear", sweep_run=run, root=root,
                                 log=lambda *_: None)
    assert minted["variant"]["injections"][0]["layer"] == 3
    assert type(minted["variant"]["injections"][0]["layer"]) is int
    assert minted["variant"]["promotion"]["promotedBy"] == "criterion"


def test_a_recommended_condition_whose_run_records_no_whole_layer_mints_no_agent(
        tmp_path):
    """The condition names layer 3 and its run records 3.75: ``int()`` made
    them agree."""
    root = str(tmp_path)
    sweeps._promotable(root, name="pr")
    sweeps._plant_completed_sweep_run(root, winning={"layer": 3.75, "alpha": 0.4})
    before = _agents(root)
    with pytest.raises(promote_mod.PromoteError) as refused:
        promote_mod.promote("pr", "fear", root=root, log=lambda *_: None)
    assert str(refused.value) == _run_sentence(
        sweeps.SELECTION_BLOCK["sweepRun"], "3.75")
    assert _agents(root) == before


def test_a_recommended_condition_at_no_whole_layer_mints_no_agent(tmp_path):
    """The condition's own slot is the other half of the same comparison."""
    root = str(tmp_path)
    sweeps._promotable(root, name="pr")
    raw = store.load_raw("pr", root)
    recommended = next(c for c in raw["conditions"] if c["name"] == "fear-recommended")
    recommended["slots"][0]["layer"] = 3.75
    store.save_raw(raw, root)
    before = _agents(root)
    with pytest.raises(promote_mod.PromoteError) as refused:
        promote_mod.promote("pr", "fear", root=root, log=lambda *_: None)
    assert str(refused.value) == (
        "promote: condition 'fear-recommended' (its slot for 'fear') names "
        "layer 3.75" + SELECTS_WHOLE)
    assert _agents(root) == before


def test_whole_sweep_evidence_still_promotes_by_the_criterion(tmp_path):
    root = str(tmp_path)
    sweeps._promotable(root, name="pr")
    minted = promote_mod.promote("pr", "fear", root=root, log=lambda *_: None)
    assert minted["variant"]["promotion"]["promotedBy"] == "criterion"
    assert minted["variant"]["promotion"]["winningCell"] == {"layer": 3, "alpha": 0.4}


# -- a validation layer in quotes ---------------------------------------------------------
#
# ``"validationLayer": "3"`` can be read as a whole number, so the check above
# let it through; the rule that holds a declared layer to the model's depth
# then compared the text with a number, after the model had loaded and the
# vectors had been extracted.

def _quoted(field, shown, whole):
    return (f"{field} names layer {shown} in quotes, which makes it text; "
            f"write it as a number: {whole}")


@pytest.mark.parametrize("declared, sentence, what", [
    ({"validationLayer": "3"}, _quoted("validationLayer", '"3"', 3),
     "give validationLayer as"),
    ({"validationLayers": [1, "3"]}, _quoted("validationLayers", '"3"', 3),
     "give every entry of validationLayers as")])
def test_validate_refuses_a_quoted_layer_before_the_model_loads(
        tmp_path, declared, sentence, what):
    """It used to load the model, extract, and end in a ``TypeError``."""
    from steerlab_server.api import submissions
    root = str(tmp_path)
    manifest = _wired(root, **declared)
    refusal = _validate_loading_nothing(root)
    assert str(refusal) == sentence
    assert refusal.gate == lifecycle_gates.STUDY_DECLARATION
    assert refusal.repair_action.startswith(what + " a whole number")
    with pytest.raises(submissions.SubmissionRefusal) as at_submission:
        submissions._refuse_settings(manifest, "validate", None, root)
    assert sentence in str(at_submission.value)


def test_a_quoted_layer_that_is_no_whole_number_is_said_to_be_that(tmp_path):
    manifest = _wired(str(tmp_path), validationLayer="1.75")
    assert _sentences(manifest) == [
        'validationLayer names layer "1.75", which is not a whole number']


def test_the_reader_itself_refuses_a_quoted_layer(tmp_path):
    """Whoever asks, and before the comparison that raised the ``TypeError``."""
    manifest = _wired(str(tmp_path), validationLayers=["3"])
    with pytest.raises(RuntimeError, match="in quotes, which makes it text"):
        layer_resolution.validation_layer_resolutions(manifest, "fear", 4)


# -- the rest of what the depth rule cannot read ------------------------------------------
#
# The same fault as the quoted layer, in the same four fields: a value that
# ends validate in a ``TypeError`` or ``ValueError`` after the model has
# loaded and the vectors have been extracted. ``verify`` names each one, and a
# draft's verify only warns.

BESIDE_A_LIST = ("give validationLayer as a whole number (or remove it: a list "
                 "of depths is declared, and a study declares only one depth field)")
TOO_LARGE = ", which is too large to be a share of a model's depth"


def _the_rule(declared, depth=4):
    """What validate does with the four fields once the model's depth is
    known (``validation_layer_resolutions`` without its reader)."""
    from steerlab_server.experiment import validation_layer as vl
    refusal = vl.range_refusal(declared.get("validationLayer"), depth)
    assert refusal is None, refusal
    return [r.layer for r in vl.resolve_all(
        declared_layers=declared.get("validationLayers"),
        declared_fractions=declared.get("validationLayerFractions"),
        declared_layer=declared.get("validationLayer"),
        declared_fraction=declared.get("validationLayerFraction"),
        condition_layer=1, layer_count=depth)]


@pytest.mark.parametrize("declared, sentence, repair", [
    # The depth rule reads the scalar whatever else is declared.
    ({"validationLayers": [1, 2], "validationLayer": "3"},
     _quoted("validationLayer", '"3"', 3), BESIDE_A_LIST),
    ({"validationLayerFractions": [0.2, 0.6], "validationLayer": "3"},
     _quoted("validationLayer", '"3"', 3), BESIDE_A_LIST),
    ({"validationLayers": [1, 2], "validationLayer": [3]},
     "validationLayer names layer [3], which is not a whole number", BESIDE_A_LIST),
    ({"validationLayers": True}, "validationLayers is true, which is not a list of layers",
     "give validationLayers as a list of whole numbers"),
    ({"validationLayers": {"a": 1}},
     'validationLayers is {"a": 1}, which is not a list of layers',
     "give validationLayers as a list of whole numbers"),
    ({"validationLayerFractions": [0.2, 1e308]},
     "validationLayerFractions names the fraction 1e+308" + TOO_LARGE,
     "give every entry of validationLayerFractions as a number from 0 to 1"),
    ({"validationLayerFraction": 1e308},
     "validationLayerFraction is 1e+308" + TOO_LARGE,
     "give validationLayerFraction as a number from 0 to 1"),
    ({"validationLayers": 3}, "validationLayers is 3, which is not a list of layers",
     "give validationLayers as a list of whole numbers"),
    ({"validationLayers": "35"},
     'validationLayers is "35", which is not a list of layers',
     "give validationLayers as a list of whole numbers"),
    ({"validationLayerFractions": 0.5},
     "validationLayerFractions is 0.5, which is not a list of fractions",
     "give validationLayerFractions as a list of numbers from 0 to 1"),
    ({"validationLayerFractions": [0.2, "0.5"]},
     'validationLayerFractions names the fraction "0.5", which is not a number',
     "give every entry of validationLayerFractions as a number from 0 to 1"),
    ({"validationLayerFractions": [float("nan")]},
     "validationLayerFractions names the fraction NaN, which is not a number",
     "give every entry of validationLayerFractions as a number from 0 to 1"),
    ({"validationLayerFraction": "0.5"},
     'validationLayerFraction is "0.5", which is not a number',
     "give validationLayerFraction as a number from 0 to 1")])
def test_a_depth_declaration_the_rule_cannot_read_is_refused_before_the_model_loads(
        tmp_path, declared, sentence, repair):
    root = str(tmp_path)
    _wired(root, **declared)
    refusal = _validate_loading_nothing(root)
    assert str(refusal) == sentence
    assert refusal.repair_action.startswith(repair + " in the study's manifest")
    # And each is a form the rule ends on, with the model already loaded.
    with pytest.raises((TypeError, ValueError, OverflowError)):
        _the_rule(declared)


@pytest.mark.parametrize("declared, sentence", [
    ({"validationLayerFraction": 10 ** 400},
     f"validationLayerFraction is {10 ** 400}" + TOO_LARGE)])
def test_a_whole_number_too_large_to_ask_is_named_and_the_reader_does_not_raise(
        tmp_path, declared, sentence):
    """The rule asks a declared fraction whether it is finite, which a whole
    number too large for a float cannot answer (``OverflowError``). The reader
    asked the same question and raised with it."""
    manifest = _wired(str(tmp_path), **declared)
    assert _sentences(manifest) == [sentence]
    with pytest.raises(OverflowError):
        _the_rule(declared)


@pytest.mark.parametrize("declared, was_read_at", [
    ({"validationLayerFractions": ["1"]}, [3]),
    ({"validationLayerFractions": "1"}, [3])])
def test_digits_in_quotes_were_repeated_and_read_as_a_layer_and_are_now_refused(
        tmp_path, declared, was_read_at):
    """The one form that did not end in an error: ``"1" * 4`` is ``"1111"``,
    which ``int()`` reads and the rule clamps to the last layer. No fraction
    was read. ``verify`` names it; a draft's verify only warns."""
    assert _the_rule(declared) == was_read_at
    assert layer_resolution.read_layer_refusal(_wired(str(tmp_path), **declared))


def test_a_frozen_studys_repair_for_a_depth_field_names_the_copy(tmp_path):
    frozen = _wired(str(tmp_path), status="frozen",
                    validationLayerFractions=[0.2, "0.5"])
    assert layer_resolution.read_layer_refusal(frozen).repair_action.startswith(
        "duplicate the study, give every entry of validationLayerFractions as a "
        "number from 0 to 1 in the copy's manifest (a share of the model's "
        "depth), then validate and freeze the copy: ")


def test_two_depth_fields_at_fault_are_each_given_their_repair(tmp_path):
    refusal = layer_resolution.read_layer_refusal(_wired(
        str(tmp_path), validationLayerFractions=[0.2, "0.5"], validationLayer="3"))
    assert refusal.repair_action == (
        "give every entry of validationLayerFractions as a number from 0 to 1 and "
        + BESIDE_A_LIST[len("give "):] + " in the study's manifest: a share of the "
        "model's depth; one of the model's layers, counting from 0")


@pytest.mark.parametrize("declared, layers", [
    # A scalar beside a list is verify's violation, and it does not stop the
    # depth rule: the list is read, as before.
    ({"validationLayers": [1, 2], "validationLayer": 1.75}, [1, 2]),
    ({"validationLayers": [1, 2], "validationLayer": True}, [1, 2]),
    ({"validationLayerFractions": [0.0, True]}, [0, 3]),
    ({"validationLayerFractions": [0.0, 10 ** 400]}, [0, 3]),
    ({"validationLayerFractions": [0.0, 7.5]}, [0, 3]),
    ({"validationLayerFraction": True}, [3]),
    ({"validationLayerFraction": 0.5}, [2])])
def test_a_depth_declaration_the_rule_reads_is_read_as_it_was(tmp_path, declared, layers):
    manifest = _wired(str(tmp_path), **declared)
    assert layer_resolution.read_layer_refusal(manifest) is None
    assert _the_rule(declared) == layers
    assert [r.layer for r in layer_resolution.validation_layer_resolutions(
        manifest, "fear", 4)] == layers


# -- promote: the two readers beside the criterion's ---------------------------------------

def test_a_cell_given_by_hand_still_promotes_over_such_evidence(tmp_path):
    """The way out the refusal names. The evidence's layer is not read."""
    root = str(tmp_path)
    run = _evidence_study(root, "ev", 3.75)
    minted = promote_mod.promote(
        "ev", "fear", sweep_run=run, cell=(5, 0.2), root=root,
        override_reason="the recorded layer is not one", log=lambda *_: None)
    assert minted["variant"]["injections"][0]["layer"] == 5
    assert minted["variant"]["promotion"]["promotedBy"] == "manualOverride"


@pytest.mark.parametrize("layer, found", [(3.75, False), (True, False),
                                          (3, True), (3.0, True)])
def test_pipeline_recovery_does_not_take_such_evidence_for_a_selection(
        tmp_path, layer, found):
    """A pipeline that died in its promote stage looks for the agent that the
    criterion's cell would have made. ``int()`` gave it layer 3 for a recorded
    3.75, so an agent at layer 3 could be adopted as the criterion's."""
    from steerlab_server.experiment import pipeline_evidence
    root = str(tmp_path)
    run = _evidence_study(root, "ev", layer)
    identity = pipeline_evidence.expected_promotion_identity("ev", "fear", root)
    assert identity == ((run, {"layer": 3, "alpha": 0.4}) if found else None)


def test_an_agent_at_the_rounded_layer_is_not_adopted_by_a_recovering_pipeline(tmp_path):
    """The agent is there, minted by the criterion at layer 3 while the sweep
    run recorded layer 3. The record is then changed to 3.75."""
    import json
    from steerlab_server.experiment import pipeline_evidence
    root = str(tmp_path)
    run = _evidence_study(root, "ev", 3)
    promote_mod.promote("ev", "fear", sweep_run=run, root=root, log=lambda *_: None)
    ledger = {"experimentHash": Manifest.load("ev", root).content_hash(),
              "stageResults": {"sweep": {"runDirectory": os.path.join(root, "runs", run)}}}
    assert pipeline_evidence.find_minted_agent("ev", "fear", ledger, root)
    path = os.path.join(root, "runs", run, "recommendations.json")
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    assert text.count('"layer": 3') == 1
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace('"layer": 3', '"layer": 3.75'))
    assert json.load(open(path, encoding="utf-8"))
    assert pipeline_evidence.find_minted_agent("ev", "fear", ledger, root) is None
