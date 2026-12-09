"""A steering injection at a layer its vector does not have refuses at run time.

``verify`` and ``freeze`` already refused such an agent on both clients. The
run itself did not: ``model_variant.variant_injections`` (and its Swift twin,
``ExperimentTasks.injections(for:)``) moved the layer to the vector's last one
and ran, so a Playground turn, a battery, or a study whose vector is shorter
on the engine that runs it completed and reported as steered at a layer nobody
declared (algorithmic review, 2026-12-07). Both engines now refuse with one
sentence and the repair; the Swift twin of these tests is
``SteeringLayerRefusalTests.swift``, which holds the same literal sentence.
"""

import os
import warnings

import pytest

from steerlab_server.experiment import model_variant, steering_layers
from steerlab_server.steering import vector_store


def _save_vector(root, layer_count, *, zero=()):
    run_dir = os.path.join(str(root), "runs", "extract")
    sidecar = vector_store.SteeringVectorSidecar(
        modelID="test/model", concept="fear", stimulusSetHash="h" * 64,
        layerCount=layer_count, hiddenSize=3,
        normsPerLayer=[0.0 if layer in zero else 1.0
                       for layer in range(layer_count)],
        extractionDate="2026-12-08T00:00:00Z",
        extractionMethod="meanDifference", substrate=vector_store.SUBSTRATE)
    vector_store.save(
        vector_store.ConceptVectors(per_layer=[
            [0.0, 0.0, 0.0] if layer in zero else [float(layer + 1), 1.0, 0.0]
            for layer in range(layer_count)]),
        sidecar, run_dir, "fear")
    return os.path.join(run_dir, "fear")


def _steered(root, vector, layer, *, band=1, mode=None):
    injection = {"concept": "fear", "vectorArtifactID": vector, "layer": layer,
                 "alpha": 2.0}
    if mode:
        injection["mode"] = mode
    variant = model_variant.ModelVariant(
        name="fear-steer", base_model_id="test/model",
        injections=[injection], band_width=band, alpha_in_norm_units=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return model_variant.variant_injections(variant, root=str(root))


@pytest.mark.parametrize("layer", [12, 40, -1])
def test_a_steering_layer_the_vector_does_not_have_refuses(tmp_path, layer):
    """Never moved to the last layer (12 and 40 used to run at 11) or to the
    first (-1 used to run at 0)."""
    vector = _save_vector(tmp_path, 12)
    with pytest.raises(ValueError) as refused:
        _steered(tmp_path, vector, layer)
    assert str(refused.value) == (
        f"variant 'fear-steer': its injection of 'fear' is at layer {layer}, "
        "which its vector does not have (layers 0 to 11); set the injection's "
        "layer to one the vector has; in a frozen study, save the corrected "
        "agent as a new agent, duplicate the study, attach the new agent to the "
        "copy, then validate and freeze it")


def test_the_refusal_does_not_depend_on_the_band(tmp_path):
    """A band wide enough to reach real layers from an absent centre still
    refuses: the centre is what the agent declares."""
    vector = _save_vector(tmp_path, 12)
    with pytest.raises(ValueError, match="is at layer 12, which its vector"):
        _steered(tmp_path, vector, 12, band=5)


@pytest.mark.parametrize("layer,band,covered", [
    (0, 1, [0]), (11, 1, [11]), (5, 3, [4, 5, 6]),
    # The band is still cut at the vector's ends; only the centre refuses.
    (0, 3, [0, 1]), (11, 3, [10, 11]),
])
def test_a_layer_the_vector_has_runs_where_it_is_declared(
        tmp_path, layer, band, covered):
    vector = _save_vector(tmp_path, 12)
    cells = _steered(tmp_path, vector, layer, band=band)
    assert [cell.layer for cell in cells] == covered
    assert all(cell.mode != "ablate" for cell in cells)


def test_a_zero_row_inside_the_vector_is_still_skipped(tmp_path):
    """Not a refusal: a trained vector is zero outside its own layer, and a
    band that crosses such a row steers only where there is a direction."""
    vector = _save_vector(tmp_path, 12, zero={4, 6})
    assert [cell.layer for cell in _steered(tmp_path, vector, 5, band=3)] == [5]


def test_an_ablation_is_not_judged_by_its_layer(tmp_path):
    """An ablation acts on its listed layers, or every layer; its ``layer``
    is not where it acts, so this rule leaves it alone."""
    vector = _save_vector(tmp_path, 12)
    cells = _steered(tmp_path, vector, 40, mode="ablate")
    assert sorted(cell.layer for cell in cells) == list(range(12))


def test_the_rule_names_the_edges():
    assert steering_layers.problem("fear", 0, 12) is None
    assert steering_layers.problem("fear", 11, 12) is None
    assert steering_layers.problem("fear", 12, 12) == (
        "its injection of 'fear' is at layer 12, which its vector does not "
        "have (layers 0 to 11)")
    assert steering_layers.center("v", "fear", "7", 12) == 7


# -- a condition's own slot (no agent) ---------------------------------------
#
# Measured before the refusal, on a 12-layer vector: this engine moved the
# layer to the nearest end (12 with band 3 steered 10 and 11), and the Swift
# engine steered 11 alone, or ended the process when the band missed the
# vector (12 with band 1). Swift twin: the condition tests in
# ``SteeringLayerRefusalTests.swift``.

def _slot_cells(layer, *, band=1, mode=None, norm_units=False):
    from steerlab_server.experiment import condition_execution, manifest
    from steerlab_server.experiment.vector_materialization import ConceptVectorBundle
    bundle = ConceptVectorBundle(
        vectors=vector_store.ConceptVectors(per_layer=[
            [float(i + 1), 1.0, 0.0] for i in range(12)]),
        residual_norm_per_layer=[10.0] * 12, residual_norm_source="test",
        stimulus_hash="h")
    condition = manifest.Condition(
        name="steered", slots=[manifest.Slot("fear", layer, 0.1, mode=mode)],
        band_width=band, alpha_in_norm_units=norm_units)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return condition_execution.condition_injections(condition, {"fear": bundle})


@pytest.mark.parametrize("layer,band", [
    (12, 1), (12, 3), (12, 5), (13, 5), (40, 1), (-1, 1), (-1, 3), (-5, 5)])
def test_a_condition_slot_the_vector_does_not_have_refuses(layer, band):
    """Whatever the band: (12, 3), (12, 5), (13, 5) and (-1, 3) used to run
    on both engines, at different layers on each."""
    for norm_units in (False, True):
        with pytest.raises(RuntimeError) as refused:
            _slot_cells(layer, band=band, norm_units=norm_units)
        assert str(refused.value) == (
            f"condition 'steered': its slot for 'fear' is at layer {layer}, "
            "which its vector does not have (layers 0 to 11); set the slot's "
            "layer to one the vector has; in a frozen study, duplicate the "
            "study, correct the condition in the copy, then validate and "
            "freeze it")


@pytest.mark.parametrize("layer,band,covered", [
    (0, 1, [0]), (11, 1, [11]), (5, 3, [4, 5, 6]), (5, 5, [3, 4, 5, 6, 7]),
    (0, 3, [0, 1]), (11, 3, [10, 11]), (11, 5, [9, 10, 11]),
])
def test_a_condition_slot_the_vector_has_runs_where_it_is_declared(
        layer, band, covered):
    assert [cell.layer for cell in _slot_cells(layer, band=band)] == covered


def test_an_ablating_condition_slot_is_not_judged_by_its_layer():
    """It covers every layer, whatever its layer says."""
    cells = _slot_cells(40, mode="ablate")
    assert [cell.layer for cell in cells] == list(range(12))
    assert all(cell.mode == "ablate" for cell in cells)


def test_the_slot_rule_names_the_edges():
    assert steering_layers.slot_problem("fear", 0, 12) is None
    assert steering_layers.slot_problem("fear", 11, 12) is None
    assert steering_layers.slot_problem("fear", 12, 12) == (
        "its slot for 'fear' is at layer 12, which its vector does not have "
        "(layers 0 to 11)")
    assert steering_layers.slot_problem("fear", -1, 12) is not None


# -- what a study's run does with an agent's refusal --------------------------
#
# A real run of the one-layer test model through ``run_workflow._run_impl``:
# three agent arms, the middle one steering at layer 12 of a 4-layer vector.

REFUSED_ARM = (
    "variant 'refused': its injection of 'fear' is at layer 12, which its "
    "vector does not have (layers 0 to 3); set the injection's layer to one "
    "the vector has; in a frozen study, save the corrected agent as a new "
    "agent, duplicate the study, attach the new agent to the copy, then "
    "validate and freeze it")


def _run_three_arms(tmp_path, monkeypatch, placement=None):
    """Run the study; ``(what the run raised or None, its records, the files
    its run folder holds)``. ``placement`` is what the middle arm's injection
    says of its layer (layer 12, unless given)."""
    import json
    from steerlab_server.experiment import experiment_store as store, run_workflow
    from steerlab_server.experiment.manifest import Manifest
    import test_agent_create as base
    from test_agent_effort_paths import MODEL, PROMPT, REVISION, effort_llama
    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    reference, _ = base.make_vector(tmp_path, model=MODEL, revision=REVISION, name="fear")
    store.create("study", model_id=MODEL, revision=REVISION, root=str(tmp_path))
    raw = store.load_raw("study", str(tmp_path))

    def arm(name, injections=()):
        return {"name": name, "artifactPath": f"runs/x/{name}.json",
                "artifactHash": "a" * 64,
                "artifact": {"name": name, "baseModelID": MODEL,
                             "baseRevision": REVISION, "promptMode": "chatAssistant",
                             "alphaInNormUnits": False, "injections": list(injections)}}

    raw["variantConditions"] = [
        arm("before"),
        arm("refused", [{"concept": "fear", "vectorArtifactID": reference,
                         "alpha": 2.0,
                         **({"layer": 12} if placement is None else placement)}]),
        arm("after")]
    raw.update({"seeds": [0], "maxTokens": 2, "temperature": 0.0})
    store.save_raw(raw, str(tmp_path))
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"id": "item-0", "prompt": PROMPT}) + "\n")
    raised = None
    try:
        run_workflow._run_impl(
            "study", Manifest.load("study", str(tmp_path)), effort_llama(),
            str(tmp_path), str(prompts), None, lambda _: None)
    except Exception as exc:  # noqa: BLE001 - the test names what it expects
        raised = exc
    records, files = [], []
    for stream in sorted(tmp_path.rglob("generations.jsonl")):
        records += [json.loads(line) for line in stream.read_text().splitlines()]
        files += sorted(path.name for path in stream.parent.iterdir())
    return raised, records, files


def test_a_study_with_such_an_agent_is_refused_before_anything_is_measured(
        tmp_path, monkeypatch):
    """The ordinary case: the run-start check reads the vector's sidecar and
    refuses, so no run folder is made and no arm is measured."""
    from steerlab_server.experiment import lifecycle_gates
    raised, records, files = _run_three_arms(tmp_path, monkeypatch)
    assert isinstance(raised, lifecycle_gates.LifecycleError)
    assert ("agent arm 'refused': its injection of 'fear' is at layer 12, "
            "which its vector does not have (layers 0 to 3)") in str(raised)
    assert records == [] and files == []


def test_the_run_stops_at_the_agent_when_the_start_check_did_not_see_it(
        tmp_path, monkeypatch):
    """The backstop. This engine used to write an error record for the arm,
    measure the arms after it, and finish with a report; the Swift engine
    stopped. Now the run stops: the arms before it keep their records, the
    arm itself and the arms after it have none, and no report is written."""
    from steerlab_server.experiment import study_admission
    monkeypatch.setattr(study_admission, "agent_arm_refusal",
                        lambda manifest, root=None: None)
    raised, records, files = _run_three_arms(tmp_path, monkeypatch)
    assert isinstance(raised, steering_layers.Refusal)
    assert str(raised) == REFUSED_ARM
    assert [record["condition"] for record in records] == ["baseline", "before"]
    assert not any("error" in record for record in records)
    assert "generations.jsonl" in files and "report.json" not in files


def test_the_refusal_is_still_a_value_error():
    """So the routes still answer 400 and a battery still gives its own
    refusal; only a study's run loop tells it apart."""
    assert issubclass(steering_layers.Refusal, ValueError)
    with pytest.raises(steering_layers.Refusal):
        steering_layers.center("v", "fear", 12, 12)
