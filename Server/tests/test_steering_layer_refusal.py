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
