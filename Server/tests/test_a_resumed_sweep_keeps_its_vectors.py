"""A resumed sweep steers with the vectors its run kept, and says so where it
cannot (twelfth review, R1).

``test_a_resumed_sweep_checks_the_model_it_loads`` follows a real extraction
through a pause to the promoted agent. Here the directions are scripted: what a
resume does when a kept vector is damaged, missing, of another shape, or pinned
to an artifact; which concepts the mark covers; and the rule that calls two
extractions one direction.
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

import moving_branch_workspace as moving
import recipe_sweep_workspace as w
import steerlab_server.experiment.generate as generate_module
import steerlab_server.experiment.vector_materialization as vm
from steerlab_server.experiment import experiment_store as es
from steerlab_server.experiment import promote as promote_mod
from steerlab_server.experiment import resume, sweep_inputs, sweep_vectors, tasks
from steerlab_server.steering import vector_store
from test_a_resumed_judged_sweep_keeps_its_baseline import _json, _lines
from test_sweep_promote import _concept_fixture

KEY = sweep_inputs.CHANGED_KEY
EAST, NORTH = [1.0, 0.0], [0.0, 1.0]


def _study(root, concepts=("fear",)):
    w.study(root, "s")
    for concept in concepts[1:]:
        _concept_fixture(root, concept)
        es.attach("s", [concept], root=root)
    d = es.load_raw("s", root)
    d["sweep"]["alphas"] = [0.2, 0.4, 0.6]
    es.save_raw(d, root)


class Attempts:
    """Attempts at one sweep: ``steered`` is the vector each steered
    development reply was generated with, ``extracted`` the concepts of each
    extraction, and ``direction`` what an extraction finds."""

    def __init__(self, root, monkeypatch, model=None):
        self.root, self.patch, self.model = root, monkeypatch, model or {}
        self.steered, self.extracted, self.logs = [], [], []
        self.direction = EAST

    def extract_all(self, model, manifest, root):
        self.extracted.append([c.name for c in manifest.concepts])
        if all(c.is_pinned_artifact for c in manifest.concepts):
            return w._EXTRACT_ALL(model, manifest, root)
        return {c.name: vm.ConceptVectorBundle(
            vectors=vector_store.ConceptVectors(per_layer=[list(self.direction)] * 4),
            residual_norm_per_layer=[1.0] * 4, residual_norm_source="extraction-stimuli",
            stimulus_hash=c.stimulus_set_hash) for c in manifest.concepts}

    @contextmanager
    def provider(self, model_id, revision):
        yield SimpleNamespace(revision=revision, model_id=model_id, **self.model)

    def run(self, run_dir=None, park_after=None):
        flag, calls = resume.CheckpointFlag(), []
        if park_after == 0:
            flag.request()

        def generate(model, prompt, *, injections=None, **_):
            calls.append(prompt)
            if len(calls) == park_after:
                flag.request()
            if injections and not prompt.startswith("What is"):
                self.steered.append(list(injections[0].vector))
            return "dread fell on the town 2" if injections else "a bright morning 2"

        self.patch.setattr(vm, "extract_all", self.extract_all)
        self.patch.setattr(generate_module, "generate", generate)
        kwargs = dict(model_provider=self.provider, run_directory=run_dir,
                      checkpoint=flag, log=self.logs.append)
        if park_after is None:
            return tasks.sweep("s", self.root, **kwargs)
        with pytest.raises(resume.CheckpointRequested) as parked:
            tasks.sweep("s", self.root, **kwargs)
        return parked.value.run_directory


def _damage(run_dir, concept="fear"):
    with open(os.path.join(run_dir, f"{concept}.safetensors"), "wb") as handle:
        handle.write(b"not a vector")


def _remove(run_dir, concept="fear"):
    for suffix in (".json", ".safetensors"):
        os.remove(os.path.join(run_dir, concept + suffix))


def _found(run_dir):
    return (_json(run_dir, "recommendations.json"),
            _json(run_dir, "config.json")["notes"].get(KEY))


# --- the kept vector is used -----------------------------------------------------------


def test_a_resume_extracts_nothing(tmp_path, monkeypatch):
    root = str(tmp_path)
    _study(root)
    attempts = Attempts(root, monkeypatch)
    run_dir = attempts.run(park_after=4)
    attempts.direction = NORTH
    attempts.run(run_dir)
    assert attempts.extracted == [["fear"]]
    assert attempts.steered == [EAST] * 3
    said, marks = _found(run_dir)
    assert said["fear"]["winningCell"] == {"layer": 2, "alpha": 0.2} and marks is None
    assert [e["kind"] for e in _lines(run_dir, "sweep-progress.jsonl")] == [
        "row"] * 4 + ["recommendation"]


# --- the kept vector cannot be used -----------------------------------------------------


@pytest.mark.parametrize("spoil", [_damage, _remove])
@pytest.mark.parametrize("direction", [EAST, NORTH], ids=["same", "other"])
def test_one_that_cannot_be_read_leaves_no_winner_once_a_cell_rests_on_it(
        tmp_path, monkeypatch, spoil, direction):
    root = str(tmp_path)
    _study(root)
    attempts = Attempts(root, monkeypatch)
    run_dir = attempts.run(park_after=4)
    spoil(run_dir)
    attempts.direction = direction
    attempts.run(run_dir)
    assert resume.is_complete(run_dir, "sweep")
    assert attempts.steered == [EAST, direction, direction]
    said, marks = _found(run_dir)
    file = f"runs/{os.path.basename(run_dir)}/fear.safetensors"
    assert said == {"fear": (
        "no winner was chosen: this sweep was resumed after a change to its steering "
        f"vector (the copy this run kept, {file}, could not be used, and nothing shows "
        "that the one extracted after the resume is the same). 1 of this concept's "
        "cell(s) were scored before the change and 2 after it, so they are not one "
        "comparison. Every row is kept in sweep.csv")}
    [change] = marks["fear"]["changed"]
    assert {**change, "now": None} == {
        "input": "direction", "file": file, "then": "unreadable", "now": None}
    assert len(change["now"]) == 64
    assert not es.load_raw("s", root).get("conditions")
    with pytest.raises(promote_mod.PromoteError) as refused:
        promote_mod.promote("s", "fear", root=root, log=w.quiet)
    # Nothing to restore: a new sweep extracts one direction.
    assert refused.value.repair_action.startswith(
        "sweep again, so every cell is scored on one version: steerlab-server "
        "experiment sweep s && steerlab-server experiment promote s fear; or ")
    # The first repair, taken.
    again = attempts.run()
    promoted = promote_mod.promote("s", "fear", root=root, log=w.quiet)["variant"]["promotion"]
    assert promoted["sweepRun"] == os.path.basename(again) and KEY not in promoted


def test_where_none_was_kept_and_none_was_used_the_new_one_is_kept(tmp_path, monkeypatch):
    root = str(tmp_path)
    _study(root)
    attempts = Attempts(root, monkeypatch)
    run_dir = attempts.run(park_after=2)  # the baseline alone is scored
    assert attempts.steered == []
    _remove(run_dir)
    attempts.direction = NORTH
    attempts.run(run_dir, park_after=2)
    attempts.direction = EAST
    attempts.run(run_dir)
    assert attempts.steered == [NORTH] * 3 and len(attempts.extracted) == 2
    said, marks = _found(run_dir)
    assert said["fear"]["winningCell"] == {"layer": 2, "alpha": 0.2} and marks is None
    out = promote_mod.promote("s", "fear", root=root, log=w.quiet)
    from steerlab_server.experiment import model_variant
    [cell] = model_variant.variant_injections(
        model_variant.ModelVariant.from_dict(out["variant"]), root=root)
    assert cell.vector == NORTH


def test_a_kept_vector_the_model_has_no_room_for_is_not_used(tmp_path, monkeypatch):
    """A branch may come to name a model of another size: the job still ends."""
    root = str(tmp_path)
    _study(root)
    model = {"num_layers": 4, "hidden_size": 2}
    attempts = Attempts(root, monkeypatch, model)
    run_dir = attempts.run(park_after=4)
    model["hidden_size"], attempts.direction = 3, [0.0, 0.0, 1.0]
    attempts.run(run_dir)
    assert attempts.steered == [EAST, attempts.direction, attempts.direction]
    said, marks = _found(run_dir)
    [change] = marks["fear"]["changed"]
    assert len(change["then"]) == len(change["now"]) == 64 and change["then"] != change["now"]
    assert (f"a change to its steering vector ({change['file']}, injection sha256 "
            f"{change['then'][:12]}… before, {change['now'][:12]}… after)") in said["fear"]


def test_a_later_attempt_remembers_the_direction_an_earlier_one_used(tmp_path, monkeypatch):
    """Damaged for the second attempt, which scores a cell, and whole again for the
    third; and the same with no cell scored on the other direction."""
    for scored in (1, 0):
        root = str(tmp_path / str(scored))
        os.makedirs(root)
        _study(root)
        attempts = Attempts(root, monkeypatch)
        run_dir = attempts.run(park_after=4)
        path = os.path.join(run_dir, "fear.safetensors")
        with open(path, "rb") as handle:
            whole = handle.read()
        _damage(run_dir)
        attempts.direction = NORTH
        attempts.run(run_dir, park_after=2 * scored)
        with open(path, "wb") as handle:
            handle.write(whole)
        attempts.run(run_dir)
        said, marks = _found(run_dir)
        assert attempts.steered == [EAST, NORTH if scored else EAST, EAST]
        if scored:
            assert said["fear"].startswith("no winner was chosen")
            assert marks["fear"]["cellsBefore"] == [{"layer": 2, "alpha": 0.2}]
        else:
            assert said["fear"]["winningCell"]["layer"] == 2 and marks is None


# --- one concept's own --------------------------------------------------------------------


@pytest.mark.parametrize("spoiled,won", [("calm", "fear"), ("fear", None)])
def test_a_concepts_own_vector_marks_that_concept(tmp_path, monkeypatch, spoiled, won):
    """Parked with ``fear`` selected and one cell of ``calm`` scored. ``fear`` has no
    cell left, so its vector is not wanted again and its winner stands."""
    root = str(tmp_path)
    _study(root, ("fear", "calm"))
    attempts = Attempts(root, monkeypatch)
    run_dir = attempts.run(park_after=10)
    _damage(run_dir, spoiled)
    attempts.run(run_dir)
    said, marks = _found(run_dir)
    assert said["fear"]["winningCell"] == {"layer": 2, "alpha": 0.2}
    if won is None:
        assert marks is None and said["calm"]["winningCell"]["layer"] == 2
        assert attempts.extracted == [["fear", "calm"]]
        return
    assert attempts.extracted == [["fear", "calm"], ["calm"]]
    assert list(marks) == ["calm"] and said["calm"].startswith("no winner was chosen")
    assert any("no winner is chosen for calm, since" in line for line in attempts.logs)
    assert [c["name"] for c in es.load_raw("s", root)["conditions"]] == ["fear-recommended"]
    promote_mod.promote("s", "fear", root=root, log=w.quiet)
    with pytest.raises(promote_mod.PromoteError):
        promote_mod.promote("s", "calm", root=root, log=w.quiet)


def test_the_other_concept_still_goes_to_the_judge(tmp_path, monkeypatch):
    """Resumed with no judge credential: packets for the concept that is one
    comparison, and none for the one that is not."""
    import test_a_sweep_resumed_without_its_judge_completes as handover
    root = str(tmp_path)
    handover._study(root, monkeypatch, concepts=("fear", "calm"))
    run_dir, _ = handover._handed_over(root, monkeypatch, 4, baseline=handover.YES,
                                       between=_damage)
    assert handover._cells(run_dir, concept="fear") == []
    assert handover._cells(run_dir, concept="calm") == [0.2, 0.4, 0.6]
    said, marks = _found(run_dir)
    assert list(marks) == ["fear"]
    assert said["fear"].endswith("no judging packet was issued")
    handover._complete(root, run_dir)
    promoted = promote_mod.promote("d", "calm", root=root, log=w.quiet)
    assert promoted["variant"]["promotion"]["promotedBy"] == "criterion"
    with pytest.raises(promote_mod.PromoteError):
        promote_mod.promote("d", "fear", root=root, log=w.quiet)


# --- a concept pinned to an artifact --------------------------------------------------------


@pytest.mark.parametrize("spoil,marked", [
    (None, False), (_damage, False), (_remove, False), ("other", True)])
def test_a_pinned_concept_is_materialized_from_its_artifact(
        tmp_path, monkeypatch, spoil, marked):
    root = str(tmp_path)
    w.study(root, "seed")
    artifact = w.source(root, "1", EAST)
    w.pinned_study(root, "s", artifact)
    d = es.load_raw("s", root)
    d["sweep"]["alphas"] = [0.2, 0.4, 0.6]
    es.save_raw(d, root)
    attempts = Attempts(root, monkeypatch)
    run_dir = attempts.run(park_after=4)
    if spoil == "other":
        vectors, card = vector_store.load(run_dir, "fear")
        vector_store.save(vector_store.ConceptVectors(per_layer=[NORTH] * 4), card,
                          run_dir, "fear")
    elif spoil:
        spoil(run_dir)
    attempts.run(run_dir)
    assert attempts.steered == [EAST] * 3
    said, marks = _found(run_dir)
    assert (marks is not None) is marked
    assert isinstance(said["fear"], str) is marked


# --- what counts as one direction ------------------------------------------------------------


def _bundle(per_layer, norms):
    return vm.ConceptVectorBundle(
        vectors=vector_store.ConceptVectors(per_layer=per_layer),
        residual_norm_per_layer=norms, residual_norm_source="", stimulus_hash="")


@pytest.mark.parametrize("vectors,norms,apart", [
    ([[3.0, 0.0], [0.0, 2.0]], [1.0, 5.0], 0.0),
    ([[9.0, 0.0], [0.0, 1.0]], [1.0, 5.0], 0.0),  # a vector's own length is divided out
    ([[3.0, 0.0], [0.0, 2.0]], [1.0, 5.09], 0.018),  # the norms are not
    ([[3.0, 0.0], [0.0, 2.0]], [1.0, 5.11], 0.022),
    ([[3.0, 0.054], [0.0, 2.0]], [1.0, 5.0], 0.018),
    ([[3.0, 0.066], [0.0, 2.0]], [1.0, 5.0], 0.022),
    ([[-3.0, 0.0], [0.0, 2.0]], [1.0, 5.0], 2.0),
    ([[3.0, 0.0]], [1.0], float("inf")),
    ([[3.0], [2.0]], [1.0, 5.0], float("inf"))])
def test_the_rule_for_one_direction(vectors, norms, apart):
    kept = _bundle([[3.0, 0.0], [0.0, 2.0]], [1.0, 5.0])
    found = sweep_vectors.difference(kept, _bundle(vectors, norms))
    assert found == pytest.approx(apart, abs=1e-4)
    assert (found <= sweep_vectors.DIRECTION_TOLERANCE) is (apart < 0.02)
    # The digest names the same thing the rule compares.
    assert (sweep_vectors.digest(kept) == sweep_vectors.digest(
        _bundle(vectors, norms))) is (apart == 0.0)


def test_the_rule_tells_rounding_from_another_direction(tmp_path, monkeypatch):
    """Real extractions: another precision is within it, one changed word is not."""
    from steerlab_server.experiment.manifest import Manifest
    from steerlab_server.experiment import paths
    branch = moving.Branch(tmp_path / "workspace", tmp_path / "hub", monkeypatch,
                           revision=moving.A)

    def extract(precision):
        branch.precision = precision
        with branch.provider("org/m", moving.A) as model:
            return vm.extract_all(model, Manifest.load("s", branch.root),
                                  branch.root)["fear"]

    one, coarse = extract("float32"), extract("bfloat16")
    assert 0 < sweep_vectors.difference(one, coarse) <= sweep_vectors.DIRECTION_TOLERANCE
    path = os.path.join(paths.concept_directory("fear", branch.root), "positive.jsonl")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"text": "I feel terror"}) + "\n"
                     + json.dumps({"text": "terror grips me"}) + "\n")
    assert sweep_vectors.difference(one, extract("float32")) > 0.5


# --- precision ---------------------------------------------------------------------------------


@pytest.mark.parametrize("pin,then,now,changed,unrecorded", [
    (None, "float32", "float32", [], []),
    (None, "float32", "bfloat16", [("float32", "bfloat16")], []),
    ("float32", "float32", "bfloat16", [], []),  # refused before this is asked
    (None, None, "bfloat16", [], ["precision"]),
    ("bf16", None, "bfloat16", [], []),
    (None, "float32", None, [], [])])
def test_precision_counts_where_the_study_leaves_it_open(
        tmp_path, pin, then, now, changed, unrecorded):
    def record(precision):
        return sweep_inputs.record("d", "1" * 64, "b", "2" * 64,
                                   SimpleNamespace(dtype=precision))
    with open(tmp_path / "config.json", "w", encoding="utf-8") as handle:
        json.dump({"notes": {"sweepInputs": record(then)}}, handle)
    with open(tmp_path / "sweep-progress.jsonl", "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"kind": "row", "row": {}}) + "\n")
    found = sweep_inputs.history(str(tmp_path), {}, record(now), 1, model_id="org/m",
                                 revision=moving.A, precision=pin)
    assert [(c["then"], c["now"]) for c in found.changed] == changed
    assert found.unrecorded == unrecorded


def test_the_runs_own_stamp_is_the_record_of_an_older_checkpoint(tmp_path, monkeypatch):
    """A checkpoint from before the precision was recorded beside the inputs."""
    branch = moving.Branch(tmp_path / "workspace", tmp_path / "hub", monkeypatch,
                           revision=moving.A)

    def between(run_dir):
        config = _json(run_dir, "config.json")
        assert config["notes"]["sweepInputs"].pop("precision") == config["dtype"] == "float32"
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as handle:
            json.dump(config, handle)
        branch.precision = "bfloat16"

    run = branch.parked_sweep(monkeypatch, between)
    _, marks = _found(os.path.join(branch.root, "runs", run))
    assert [(c["input"], c["then"]) for c in marks["fear"]["changed"]] == [
        ("precision", "float32")]


def test_the_printed_precision_is_one_the_sweep_command_takes(tmp_path, monkeypatch):
    """The repair, as printed: the study's sweep command with ``--dtype``."""
    from steerlab_server import cli
    branch = moving.Branch(tmp_path / "workspace", tmp_path / "hub", monkeypatch,
                           revision=moving.A)

    def between(run_dir):
        branch.precision = "bfloat16"

    run = branch.parked_sweep(monkeypatch, between)
    mark, _ = sweep_inputs.run_mark(os.path.join(branch.root, "runs", run), "fear")
    repair = sweep_inputs.promotion_repair("s", "fear", run, mark)
    assert "--dtype float32 on the Python engine's sweep command" in repair
    assert "steerlab-server experiment sweep s && " in repair
    assert cli.main(["experiment", "sweep", "s", "--dtype", "float32", "--device", "cpu",
                     "--root", branch.root]) in (0, None)
    promoted = promote_mod.promote("s", "fear", root=branch.root, log=w.quiet)[
        "variant"]["promotion"]
    assert promoted["promotedBy"] == "criterion" and KEY not in promoted
    assert promoted["sweepRun"] != run
    assert _json(os.path.join(branch.root, "runs", promoted["sweepRun"]),
                 "config.json")["notes"]["sweepInputs"]["precision"] == "float32"


def test_the_kept_injection_is_the_one_an_uninterrupted_sweep_gives(tmp_path, monkeypatch):
    """The file holds all of it: the same bytes reach the model either way."""
    seen = {}
    for parks in (False, True):
        folder = tmp_path / str(parks)
        branch = moving.Branch(folder / "workspace", folder / "hub", monkeypatch,
                               revision=moving.A)
        used = []
        reply = w._fake_generate()

        def generate(model, prompt, **kwargs):
            if kwargs.get("injections"):
                [cell] = kwargs["injections"]
                used.append((cell.layer, cell.alpha, np.asarray(cell.vector).tolist()))
            return reply(model, prompt, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(generate_module, "generate", generate)
            patch.setattr(w, "_fake_generate", lambda: generate)
            d = es.load_raw("s", branch.root)
            d["sweep"]["alphas"] = [0.2, 0.4, 0.6]
            es.save_raw(d, branch.root)
            branch.parked_sweep(patch, lambda _: None) if parks else branch.sweep()
        seen[parks] = used
    assert len(seen[True]) == 6 and seen[True] == seen[False]
