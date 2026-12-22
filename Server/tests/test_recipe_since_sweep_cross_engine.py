"""Both engines answer alike: whether a recipe is still the sweep's, and which
copy of a vector a promotion uses. The cases are
``Tests/Fixtures/cross-engine/recipe-since-sweep.json``; the Swift twin is
``RecipeSinceSweepCrossEngineTests``."""
from __future__ import annotations

import json
import os

import pytest

from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import recipe_since_sweep as since
from steerlab_server.experiment.manifest import Manifest
from steerlab_server.steering.vector_store import SUBSTRATE

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "..", "Tests", "Fixtures",
                       "cross-engine", "recipe-since-sweep.json")
with open(FIXTURE, encoding="utf-8") as _handle:
    CONTRACT = json.load(_handle)
RUN = CONTRACT["sweepRun"]


def _write(root, run, file, value):
    folder = os.path.join(root, "runs", run)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, file), "w", encoding="utf-8") as handle:
        json.dump(value, handle)


@pytest.mark.parametrize("case", CONTRACT["recipe"], ids=lambda c: c["label"])
def test_the_comparison(tmp_path, case):
    root = str(tmp_path)
    if case["inTheSweep"] is not None:
        _write(root, RUN, "experiment.json", case["inTheSweep"])
    if case["runVector"] is not None:
        _write(root, RUN, "fear.json", case["runVector"])
    found = since.compare(Manifest.from_dict(case["now"]), "fear", RUN, root)
    assert found == since.Comparison(
        case["expect"]["outcome"], tuple(case["expect"].get("differences", ())),
        case["expect"].get("reason"))


@pytest.mark.parametrize("case", CONTRACT["movedRevision"], ids=lambda c: c["label"])
def test_a_revision_that_is_a_name(tmp_path, case):
    root = str(tmp_path)
    _write(root, RUN, "experiment.json", case["inTheSweep"])
    for candidate in case["candidates"]:
        _write(root, candidate["run"], "fear.json",
               {**candidate["sidecar"], "substrate": SUBSTRATE})
        _write(root, candidate["run"], "fear.safetensors", "not tensors")
    study = Manifest.from_dict(case["now"])
    found = since.compare(study, "fear", RUN, root)
    assert found == since.Comparison(
        case["expect"]["outcome"], tuple(case["expect"].get("differences", ())),
        case["expect"].get("reason"))

    def match():
        artifact, identity = promote_mod._matching_vector_artifact(
            study, study.concepts[0], root, sweep_run=RUN, since=found.outcome)
        return os.path.basename(artifact.runDirectory), identity

    if case["chosen"] is None:
        with pytest.raises(promote_mod.PromoteError):
            match()
    else:
        assert match() == (case["chosen"], case["recipeIdentityHash"])


@pytest.mark.parametrize("case", CONTRACT["pinnedSource"], ids=lambda c: c["label"])
def test_the_copy_of_a_pinned_artifact(tmp_path, case):
    root = str(tmp_path)
    for candidate in case["candidates"]:
        card = {**CONTRACT["sidecar"], "substrate": SUBSTRATE}
        if candidate["pinnedFrom"] is not None:
            card["pinnedFrom"] = candidate["pinnedFrom"]
        _write(root, candidate["run"], "fear.json", card)
        _write(root, candidate["run"], "fear.safetensors", "not tensors")
    study = Manifest.from_dict(CONTRACT["pinnedStudy"])
    pins = None if case["named"] is None else promote_mod.PromotionPins(
        sweep_run=RUN, vector_artifact_id=f"runs/{case['named']}/fear")

    def match():
        return promote_mod._matching_vector_artifact(
            study, study.concepts[0], root, pins=pins, sweep_run=RUN)[0]

    if case["chosen"] is None:
        with pytest.raises(promote_mod.PromoteError) as refused:
            match()
        assert str(refused.value) == case["refusal"]
    else:
        assert os.path.basename(match().runDirectory) == case["chosen"]
