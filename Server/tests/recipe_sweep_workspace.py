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
``reattached``: as ``changed``, and not extracted; ``held``: that, with the
sweep's recommendation held back by the answer rules as well; ``extract``:
study ``s`` of an existing workspace is extracted. ``branch`` and ``short``:
study ``s`` is swept with its revision given as ``main`` or as a short commit.
``regenerated``: ``swept``, its recommendation marked as one whose baseline was
generated again at a resume; ``unrecorded``: the same with the mark's other
shape (:data:`UNRECORDED`). ``inputsChanged``: study ``s``'s sweep is parked
after its first strength, its battery file is edited, and it is resumed;
``inputsNotRecorded``: the same with no edit, and the checkpoint as an earlier
build left it, with no record of its files. ``handedOver``: study ``d``'s
judged sweep of ``fear`` and ``calm`` is parked after ``fear`` is selected and
one cell of ``calm`` is scored, resumed with no judge credential, and completed
from its packets; ``handedOverWaiting``: the same, not yet completed.
``moved`` and ``still``: study ``s``, whose
revision is ``main``, is swept and then extracted, through the real loader; in
the first the branch moved in between (``moving_branch_workspace``).
``movedWhileParked``: that study's sweep is parked after its first strength, the
branch moves, and it is resumed. ``split``: study ``s`` names no revision; the
branch moves while its sweep's model is loaded, and it is extracted again at
the commit the engine then pinned.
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


#: The names a loaded model reports as the commit they stand for, as the
#: loader does.
NAMES = (None, "main", REVISION[:12])


@contextmanager
def _model(model_id, revision):
    yield SimpleNamespace(revision=REVISION if revision in NAMES else revision,
                          model_id=model_id)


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


def study(root, name, revision=REVISION):
    _sweep_workspace(root, name, revision=revision)


def pin_revision(root, name, revision):
    """What the Mac app's Set Revision does to a draft."""
    d = es.load_raw(name, root)
    d["modelRevision"] = revision
    es.save_raw(d, root)


def mark_selection(root, name, run, **fields):
    """Add ``fields`` to study ``name``'s recommendation for ``fear``, in the
    sweep's own folder and in the draft."""
    path = os.path.join(root, "runs", run, "recommendations.json")
    with open(path, encoding="utf-8") as handle:
        found = json.load(handle)
    found["fear"].update(fields)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(found, handle)
    d = es.load_raw(name, root)
    for condition in d["conditions"]:
        condition["selection"].update(fields)
    es.save_raw(d, root)


#: The mark in its widest shape: every key it may hold, and a sentence.
UNRECORDED = {
    "baselineRegeneratedAtResume": {
        "cellsBefore": 1, "cellsAfter": 2, "cellsWithUnrecordedBaseline": 1,
        "cellsScored": 3, "countIsLowerBound": True},
    "baselineRegeneratedAtResumeNote": "At least 1 of 3 cells had another baseline."}
#: A recommendation scored before the answer rules, which holds it back.
HELD = {"scoredBeforeAnswerRules": {"rows": 2}}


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


def edit_battery(root, prompt="What is 1+2?", answer="3"):
    with open(os.path.join(root, "prompts", "batteries", "b.jsonl"), "w",
              encoding="utf-8") as handle:
        handle.write(json.dumps({"prompt": prompt, "answer": answer}) + "\n")


def forget_inputs(run_directory):
    """Leave a parked sweep's folder as an earlier build wrote it."""
    path = os.path.join(run_directory, "config.json")
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    config["notes"].pop("sweepInputs")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    path = os.path.join(run_directory, "sweep-progress.jsonl")
    with open(path, encoding="utf-8") as handle:
        entries = [json.loads(line) for line in handle]
    with open(path, "w", encoding="utf-8") as handle:
        for entry in entries:
            entry.pop("batteryHash", None)
            handle.write(json.dumps(entry, sort_keys=True) + "\n")


def parked_sweep(root, name, monkeypatch, between, provider=None):
    """A sweep of three strengths parked after the first (one development
    text and one battery item each), then ``between(run directory)``, then
    resumed to its end."""
    from steerlab_server.experiment import resume
    provider = provider or _model
    d = es.load_raw(name, root)
    d["sweep"]["alphas"] = [0.2, 0.4, 0.6]
    es.save_raw(d, root)
    flag, calls, reply = resume.CheckpointFlag(), [], _fake_generate()

    def generate(*args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            flag.request()
        return reply(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(generate_module, "generate", generate)
        with pytest.raises(resume.CheckpointRequested) as parked:
            tasks.sweep(name, root, model_provider=provider, checkpoint=flag, log=quiet)
    between(parked.value.run_directory)
    return os.path.basename(tasks.sweep(
        name, root, model_provider=provider, log=quiet,
        run_directory=parked.value.run_directory))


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
    if case not in ("moved", "still", "movedWhileParked", "split"):
        patched(monkeypatch)
    if case == "pinned":
        study(root, "seed")
        first, second = source(root, "1", [1.0, 0.0]), source(root, "2", [0.0, 1.0])
        pinned_study(root, "a", first)
        pinned_study(root, "b", second)
        run = sweep(root, "a")
        other = extract(root, "b")
        return {"sweepRun": run, "other": f"runs/{other}/fear"}
    if case in ("swept", "changed", "reattached", "held", "branch", "short",
                "regenerated", "unrecorded"):
        study(root, "s", {"branch": "main", "short": REVISION[:12]}.get(case, REVISION))
        run = sweep(root, "s")
        if case == "regenerated":
            from steerlab_server.experiment import sweep_baseline
            mark = {"cellsBefore": 1, "cellsAfter": 2}
            mark_selection(root, "s", run, **sweep_baseline.with_mark({}, mark))
        if case == "unrecorded":
            mark_selection(root, "s", run, **UNRECORDED)
        if case == "held":
            mark_selection(root, "s", run, **HELD)
        if case in ("changed", "reattached", "held"):
            reattach(root, "s")
        if case == "changed":
            extract(root, "s")
        return {"sweepRun": run, "other": ""}
    if case == "ready":  # swept, with all that freeze asks for
        import test_a_held_sweep_recommendation_is_not_used_automatically as ready
        study(root, "s")
        ready._pin_task_prompts(root, "s")
        run = sweep(root, "s")
        ready._validated(root, "s")
        return {"sweepRun": run, "other": ""}
    if case in ("inputsChanged", "inputsNotRecorded"):
        study(root, "s")
        return {"sweepRun": parked_sweep(
            root, "s", monkeypatch,
            forget_inputs if case == "inputsNotRecorded"
            else lambda run: edit_battery(root)), "other": ""}
    if case in ("handedOver", "handedOverWaiting"):
        import test_a_sweep_resumed_without_its_judge_completes as handover
        handover._study(root, monkeypatch, concepts=("fear", "calm"))
        run, _ = handover._handed_over(root, monkeypatch, 10, baseline=handover.YES)
        if case == "handedOver":
            handover._complete(root, run)
        return {"sweepRun": os.path.basename(run), "other": ""}
    if case == "extract":
        return {"sweepRun": extract(root, "s"), "other": ""}
    if case == "movedWhileParked":
        import moving_branch_workspace as moving
        branch = moving.Branch(root, root + "-hub", monkeypatch)
        return {"sweepRun": branch.parked_sweep(
            monkeypatch, lambda run: branch.point(moving.B)), "other": ""}
    if case == "split":
        import moving_branch_workspace as moving
        branch = moving.Branch(root, root + "-hub", monkeypatch, revision=None)
        run = branch.split_sweep(monkeypatch)
        return {"sweepRun": run, "other": f"runs/{branch.extract()}/fear"}
    if case in ("moved", "still"):
        import moving_branch_workspace as moving
        branch = moving.Branch(root, root + "-hub", monkeypatch)
        run = branch.sweep()
        if case == "moved":
            branch.point(moving.B)
        return {"sweepRun": run, "other": f"runs/{branch.extract()}/fear"}
    if case == "again":
        return {"sweepRun": sweep(root, "s"), "other": ""}
    if case == "released":
        return {"sweepRun": released_sweep(root, "s", root + "-engine"), "other": ""}
    raise SystemExit(f"no case '{case}'")


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as patch:
        print("ANSWER " + json.dumps(build(sys.argv[1], sys.argv[2], patch)))
