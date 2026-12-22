"""Workspaces for the tests of a promoted agent's own vector and recipe.

Not a test module. Real sweeps, extractions, and vector files of this engine,
with scripted replies and scripted directions; no model is loaded. The Mac's
``RecipeSinceSweepCrossEngineTests`` runs this file to build the same
workspaces for its own command line:

    recipe_sweep_workspace.py <root> <case>

``pinned``: studies ``a`` and ``b`` pin concept ``fear`` to two artifacts;
``a`` is swept, then ``b`` is extracted. ``swept``: study ``s`` is swept.
``changed``: then its concept is attached with another method and extracted.
``again``: study ``s`` of an existing workspace is swept again. ``released``:
study ``s``, swept by the engine of release 0.9.26 in its own process.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
from contextlib import contextmanager
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    sys.path[:0] = [HERE, os.path.dirname(HERE)]

import pytest  # noqa: E402

import steerlab_server.experiment.generate as generate_module  # noqa: E402
import steerlab_server.experiment.vector_materialization as vm  # noqa: E402
from steerlab_server.experiment import experiment_store as es  # noqa: E402
from steerlab_server.experiment import model_variant, tasks  # noqa: E402
from steerlab_server.experiment.manifest import Manifest  # noqa: E402
from steerlab_server.steering import vector_store  # noqa: E402
from steerlab_server.steering.reading_position import from_label  # noqa: E402
from test_sweep_promote import _fake_generate, _sweep_workspace  # noqa: E402

REVISION = "a" * 40
#: The direction each recipe builds.
DIRECTIONS = {"meanDifference": [1.0, 0.0], "lat": [0.0, 1.0]}
_EXTRACT_ALL = vm.extract_all


def quiet(*_):
    return None


@contextmanager
def _model(model_id, revision):
    yield SimpleNamespace(revision=revision or REVISION, model_id=model_id)


def _extract_all(model, manifest, root):
    """This engine's own materialization for a pinned concept; a scripted
    direction, by method, for one with a recipe."""
    if all(c.is_pinned_artifact for c in manifest.concepts):
        return _EXTRACT_ALL(model, manifest, root)
    return {c.name: vm.ConceptVectorBundle(
        vectors=vector_store.ConceptVectors(
            per_layer=[DIRECTIONS[c.options.method.value]] * 4),
        residual_norm_per_layer=[1.0] * 4, residual_norm_source="extraction-stimuli",
        stimulus_hash=c.stimulus_set_hash) for c in manifest.concepts}


def patched(monkeypatch):
    monkeypatch.setattr(vm, "extract_all", _extract_all)
    monkeypatch.setattr(generate_module, "generate", _fake_generate())


def study(root, name):
    _sweep_workspace(root, name, revision=REVISION)


def source(root, label, direction, *, norm=1.0):
    """A vector artifact of ``fear`` a study can pin."""
    run = f"20260101T00000000{label}-derived"
    es.create(f"src{label}", model_id="org/m", revision=REVISION, root=root)
    es.attach(f"src{label}", ["fear"], root=root)
    stimuli = Manifest.load(f"src{label}", root).concepts[0].stimulus_set_hash
    vectors = vector_store.ConceptVectors(per_layer=[direction] * 4)
    vector_store.save(vectors, vector_store.SteeringVectorSidecar.make(
        model_id="org/m", concept="fear", revision=REVISION, stimulus_set_hash=stimuli,
        vectors=vectors, extraction_method="meanDifference",
        reading_position=from_label("last token"), residual_norm_per_layer=[norm] * 4,
        residual_norm_source="extraction-stimuli"), os.path.join(root, "runs", run), "fear")
    return f"runs/{run}/fear"


def pinned_study(root, name, artifact):
    study(root, name)
    es.attach_artifact(name, "fear", artifact, root=root)


def sweep(root, name):
    return os.path.basename(tasks.sweep(name, root, model_provider=_model, log=quiet))


def extract(root, name):
    return os.path.basename(tasks.extract(name, root, model_provider=_model, log=quiet))


def reattach(root, name, method="lat"):
    es.attach(name, ["fear"], method=method, root=root)


class _Factory:
    """What ``_engine_at`` asks of pytest's ``tmp_path_factory``."""

    def __init__(self, base):
        self.base = pathlib.Path(base)

    def mktemp(self, name):
        path = self.base / name
        path.mkdir(parents=True)
        return path


def released_sweep(root, name, engine_folder):
    """Study ``name``, swept by release 0.9.26 in a separate process."""
    import test_a_sweep_from_before_the_answer_rules as earlier
    earlier._study(root, name)
    d = es.load_raw(name, root)
    for key in ("reasoningEffort", "reasoningMaxTokens"):
        d.pop(key, None)
    es.save_raw(d, root)
    engine = earlier._engine_at(_Factory(engine_folder), earlier.RELEASED_ENGINE)
    return os.path.basename(earlier._earlier_sweep(
        engine, root, name, steered=["dread town 2"], plain="the town woke 2"))


def unit(vector):
    values = [float(x) for x in vector]
    norm = sum(x * x for x in values) ** 0.5
    return [round(x / norm, 5) for x in values]


def injected(root, path):
    """The direction the SAVED agent at ``path`` injects."""
    with open(path, encoding="utf-8") as handle:
        variant = model_variant.ModelVariant.from_dict(json.load(handle))
    [cell] = model_variant.variant_injections(variant, root=root)
    return unit(cell.vector)


def swept_direction(root, run, layer=2):
    vectors, _ = vector_store.load(os.path.join(root, "runs", run), "fear")
    return unit(vectors.per_layer[layer])


def build(root, case, monkeypatch) -> dict:
    os.makedirs(root, exist_ok=True)
    patched(monkeypatch)
    if case == "pinned":
        study(root, "seed")
        first, second = source(root, "1", [1.0, 0.0]), source(root, "2", [0.0, 1.0])
        pinned_study(root, "a", first)
        pinned_study(root, "b", second)
        run = sweep(root, "a")
        other = extract(root, "b")
        return {"sweepRun": run, "other": f"runs/{other}/fear"}
    if case in ("swept", "changed"):
        study(root, "s")
        run = sweep(root, "s")
        if case == "changed":
            reattach(root, "s")
            extract(root, "s")
        return {"sweepRun": run, "other": ""}
    if case == "again":
        return {"sweepRun": sweep(root, "s"), "other": ""}
    if case == "released":
        return {"sweepRun": released_sweep(root, "s", root + "-engine"), "other": ""}
    raise SystemExit(f"no case '{case}'")


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as patch:
        print("ANSWER " + json.dumps(build(sys.argv[1], sys.argv[2], patch)))
