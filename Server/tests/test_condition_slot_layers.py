"""A condition's steering slot at a layer its vector will not have is met
before the run.

The run refuses such a slot (``test_steering_layer_refusal.py``), but only
when it reaches that condition, after the conditions before it have been
measured. ``condition_slot_layers`` says the same sentence where the slot is
written, at ``verify`` and ``freeze``, at submission, and at run start, going
by a depth read from files where one is known, and once more against the
vectors themselves before the run measures anything. The Swift twin of these
tests is ``ConditionSlotLayersTests.swift``, which holds the same sentences.
"""

import json
import os

import pytest

from steerlab_server import client_cli
from steerlab_server.experiment import (condition_slot_layers, experiment_store as store,
                                        lifecycle_gates, study_admission)
from steerlab_server.experiment.manifest import Manifest
from steerlab_server.experiment.manifest_errors import ExperimentStoreError
from steerlab_server.steering.vector_store import (ConceptVectors, SteeringVectorSidecar,
                                                   save)
from test_run_orchestration import evidence_archive, script  # noqa: F401 - fixtures

MODEL = "test/model"
REVISION = "a" * 40

OUTSIDE = ("condition 'steered': its slot for 'fear' is at layer 4, which its "
           "vector does not have (layers 0 to 3)")

#: An agent arm the study's own sweep will promote.
FORWARD_AGENT = {"name": "agent", "artifactPath": "", "artifactHash": "",
                 "artifact": {"name": "", "baseModelID": "", "promptMode": ""},
                 "fromPromotion": {"concept": "fear"}}


def _vector(root, layers, *, run="20261208T000000000-extract", name="fear",
            model=MODEL, revision=REVISION, method=None, runs=None):
    """A vector of ``layers`` layers in the workspace (or in ``runs``, a runs
    directory that is somewhere else); its reference."""
    directory = os.path.join(runs or os.path.join(str(root), "runs"), run)
    os.makedirs(directory, exist_ok=True)
    vectors = ConceptVectors(per_layer=[[float(i + 1), 0.0] for i in range(layers)])
    sidecar = SteeringVectorSidecar.make(
        model_id=model, concept=name, stimulus_set_hash="h", vectors=vectors,
        revision=revision, **({"extraction_method": method} if method else {}))
    save(vectors, sidecar, directory, name)
    return f"runs/{run}/{name}"


def _study(root, *slots, concept=None, **settings):
    """A draft with ``fear`` attached and one condition, ``steered``."""
    store.create("study", model_id=MODEL, revision=REVISION, root=str(root))
    raw = store.load_raw("study", str(root))
    raw["concepts"] = [concept or {"name": "fear", "stimulusSetHash": "h" * 64}]
    raw["conditions"] = [{
        "name": "steered", "alphaInNormUnits": False,
        "slots": [dict(zip(("concept", "layer", "alpha"), slot[:3]),
                       **({"mode": slot[3]} if len(slot) > 3 else {}))
                  for slot in slots]}]
    raw.update(settings)
    store.save_raw(raw, str(root))
    return Manifest.load("study", str(root))


def _sentences(manifest, root):
    return [sentence for sentence, _ in
            condition_slot_layers.findings(manifest.raw, str(root))]


# -- where the depth comes from ------------------------------------------------

def test_the_workspaces_vectors_for_the_model_say_how_deep_it_is(tmp_path):
    _vector(tmp_path, 4)
    assert _sentences(_study(tmp_path, ("fear", 4, 0.2)), tmp_path) == [OUTSIDE]
    [(_, source)] = condition_slot_layers.findings(
        Manifest.load("study", str(tmp_path)).raw, str(tmp_path))
    assert source == "the vectors this workspace holds for test/model"


@pytest.mark.parametrize("layer", [0, 3])
def test_a_slot_inside_the_model_is_not_named(tmp_path, layer):
    _vector(tmp_path, 4)
    assert _sentences(_study(tmp_path, ("fear", layer, 0.2)), tmp_path) == []


def test_any_concepts_vector_for_the_model_is_a_witness(tmp_path):
    """The run derives the slot's vector again, so its depth is the model's,
    whichever concept's vector states it."""
    _vector(tmp_path, 4, name="calm")
    assert _sentences(_study(tmp_path, ("fear", 4, 0.2)), tmp_path) == [OUTSIDE]


def test_no_vectors_for_the_model_decide_nothing(tmp_path):
    _vector(tmp_path, 4, model="another/model")
    assert _sentences(_study(tmp_path, ("fear", 40, 0.2)), tmp_path) == []


def test_vectors_that_disagree_decide_nothing(tmp_path):
    _vector(tmp_path, 4)
    _vector(tmp_path, 6, run="20261208T000000001-extract", name="calm")
    assert _sentences(_study(tmp_path, ("fear", 5, 0.2)), tmp_path) == []


def test_a_vector_of_another_revision_decides_nothing(tmp_path):
    _vector(tmp_path, 4, revision="b" * 40)
    assert _sentences(_study(tmp_path, ("fear", 40, 0.2)), tmp_path) == []


def test_a_partial_vector_is_not_a_witness_and_a_partial_concept_is_not_judged(tmp_path):
    """A reader-derived vector stops at its reader's layer: its layer count is
    not the model's depth, and a concept derived that way has fewer layers
    than the model, so neither is read here."""
    _vector(tmp_path, 4, method="repeReaderLAT")
    assert _sentences(_study(tmp_path, ("fear", 40, 0.2)), tmp_path) == []
    _vector(tmp_path, 6, run="20261208T000000001-extract", name="calm")
    manifest = Manifest.load("study", str(tmp_path))
    manifest.raw["concepts"][0]["options"] = {"method": "repeReaderLAT"}
    assert _sentences(manifest, tmp_path) == []


def test_a_pinned_concept_has_its_own_files_layers(tmp_path):
    """Exact: the bytes that are pinned are the bytes that steer, however deep
    the workspace's other vectors say the model is."""
    reference = _vector(tmp_path, 4)
    _vector(tmp_path, 6, run="20261208T000000001-extract", name="calm")
    pinned = {"name": "fear", "stimulusSetHash": "h" * 64,
              "options": {"method": "pinnedArtifact"},
              "vectorArtifact": {"path": reference}}
    manifest = _study(tmp_path, ("fear", 4, 0.2), concept=pinned)
    [(sentence, source)] = condition_slot_layers.findings(manifest.raw, str(tmp_path))
    assert sentence == OUTSIDE
    assert source == "the vector file its concept is pinned to"
    manifest.raw["concepts"][0]["vectorArtifact"]["path"] = "runs/missing/fear"
    assert _sentences(manifest, tmp_path) == []


def test_an_ablating_slot_is_not_judged_by_its_layer(tmp_path):
    _vector(tmp_path, 4)
    assert _sentences(_study(tmp_path, ("fear", 40, 1.0, "ablate")), tmp_path) == []


def test_a_slot_for_a_concept_that_is_not_attached_is_left_to_its_own_violation(tmp_path):
    _vector(tmp_path, 4)
    assert _sentences(_study(tmp_path, ("anger", 40, 0.2)), tmp_path) == []


def test_conditions_the_study_type_keeps_inert_are_not_judged(tmp_path):
    _vector(tmp_path, 4)
    manifest = _study(tmp_path, ("fear", 40, 0.2), studyType="agentComparison")
    assert _sentences(manifest, tmp_path) == []


def test_conditions_carried_beside_agent_arms_do_not_run_and_are_not_judged(tmp_path):
    """A study with agent arms runs its baseline and its agents. The
    conditions it carries are not run, so their slots are not refused."""
    from steerlab_server.experiment.manifest import concept_machinery_operative
    _vector(tmp_path, 4)
    manifest = _study(tmp_path, ("fear", 40, 0.2))
    assert len(_sentences(manifest, tmp_path)) == 1
    # An agent its own sweep will promote: the concept machinery stays
    # operative, and the declared conditions are still not run.
    manifest.raw["variantConditions"] = [FORWARD_AGENT]
    assert concept_machinery_operative(manifest.raw)
    assert _sentences(manifest, tmp_path) == []


def test_a_vector_file_the_catalog_cannot_read_decides_nothing(tmp_path):
    """Its layer count is not a number. Validating a draft with a steering
    slot must not fail on a file that is not the study's."""
    _vector(tmp_path, 4)
    path = tmp_path / "runs" / "20261208T000000000-extract" / "fear.json"
    sidecar = json.loads(path.read_text())
    sidecar["layerCount"] = None
    path.write_text(json.dumps(sidecar))
    manifest = _study(tmp_path, ("fear", 40, 0.2))
    assert _sentences(manifest, tmp_path) == []
    assert not [v for v in manifest.verify(str(tmp_path)) if "layer 40" in v]


# -- verify, freeze, submission, run start ---------------------------------------

def test_verify_names_it_on_a_draft(tmp_path):
    _vector(tmp_path, 4)
    assert OUTSIDE in _study(tmp_path, ("fear", 4, 0.2)).verify(str(tmp_path))


def test_a_run_or_submission_is_refused_with_the_repair(tmp_path):
    _vector(tmp_path, 4)
    manifest = _study(tmp_path, ("fear", 4, 0.2))
    refusal = study_admission.settings_refusal(manifest, str(tmp_path))
    assert isinstance(refusal, lifecycle_gates.LifecycleError)
    assert refusal.gate == lifecycle_gates.STUDY_DECLARATION
    assert str(refusal) == OUTSIDE
    assert refusal.repair_action == (
        "declare the condition again with a layer its vector has (the same "
        "name replaces it): on your authoring client: steerlab-cli experiment "
        "declare-condition study <condition> --slots <concept>:<layer>:<alpha> "
        "--alpha-units norm|raw  (Mac command line), or steerlab experiment "
        "declare-condition study "
        "<condition> --slots <concept>:<layer>:<alpha> --alpha-units norm|raw  "
        "(cross-platform client) (the layers are read from the vectors this "
        "workspace holds for test/model)")
    with pytest.raises(lifecycle_gates.LifecycleError, match="is at layer 4"):
        study_admission.refuse_settings(manifest, str(tmp_path))


def test_a_frozen_study_still_verifies_and_is_told_it_will_be_refused(tmp_path):
    """Frozen before the rule: verify stays open, so its runs stay readable,
    and says what a run will meet."""
    _vector(tmp_path, 4)
    manifest = _study(tmp_path, ("fear", 4, 0.2), status="frozen")
    assert OUTSIDE not in manifest.verify(str(tmp_path))
    note = condition_slot_layers.frozen_advisory(manifest, str(tmp_path))
    assert note.startswith(
        "this study will be refused when its run is submitted or started, "
        "because " + OUTSIDE + ". To run it: duplicate the study, declare the "
        "condition again in the copy with a layer its vector has, then "
        "validate and freeze the copy: ")
    assert "experiment duplicate study study-v2" in note
    assert "experiment declare-condition study-v2 <condition>" in note
    refusal = study_admission.settings_refusal(manifest, str(tmp_path))
    assert isinstance(refusal, lifecycle_gates.LifecycleError)
    assert refusal.repair_action.startswith("duplicate the study, declare the ")
    draft = Manifest.load("study", str(tmp_path))
    draft.status = "draft"
    assert condition_slot_layers.frozen_advisory(draft, str(tmp_path)) is None


# -- where the slot is written ---------------------------------------------------

STEERED = {"name": "steered", "alphaInNormUnits": True,
           "slots": [{"concept": "fear", "layer": 4, "alpha": 0.2}]}


def test_declaring_such_a_slot_is_refused_and_writes_nothing(tmp_path):
    _vector(tmp_path, 4)
    _study(tmp_path)
    before = store.load_raw("study", str(tmp_path))
    with pytest.raises(ExperimentStoreError) as refused:
        store.declare_condition("study", dict(STEERED, name="other"), str(tmp_path))
    assert str(refused.value) == OUTSIDE.replace("'steered'", "'other'")
    assert refused.value.gate == lifecycle_gates.STUDY_DECLARATION
    assert "declare the condition again with a layer its vector has" in refused.value.repair_action
    assert store.load_raw("study", str(tmp_path)) == before


def test_declaring_a_slot_the_model_has_writes_it(tmp_path):
    _vector(tmp_path, 4)
    _study(tmp_path)
    inside = dict(STEERED, slots=[{"concept": "fear", "layer": 3, "alpha": 0.2}])
    document = store.declare_condition("study", inside, str(tmp_path))
    assert document["conditions"][-1]["slots"] == inside["slots"]


def test_declaring_into_a_frozen_study_is_refused_as_frozen(tmp_path):
    """The write's own refusal, not a repair that says to declare it again."""
    _vector(tmp_path, 4)
    _study(tmp_path, status="frozen")
    with pytest.raises(ExperimentStoreError) as refused:
        store.declare_condition("study", STEERED, str(tmp_path))
    assert "is at layer 4" not in str(refused.value)
    assert "frozen" in str(refused.value)


def test_declaring_with_no_known_depth_writes_it(tmp_path):
    """Nothing here says how deep the model is, so nothing is refused here:
    the run checks the slot against the vector itself."""
    _study(tmp_path)
    document = store.declare_condition("study", STEERED, str(tmp_path))
    assert document["conditions"][-1]["name"] == "steered"


def test_a_sweeps_projected_condition_is_not_judged(tmp_path):
    """Its cell comes from the vectors the sweep ran on."""
    _vector(tmp_path, 4)
    _study(tmp_path)
    document = store.add_conditions("study", [STEERED], str(tmp_path))
    assert document["conditions"][-1]["name"] == "steered"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "ws"
    root.mkdir()
    monkeypatch.delenv("STEERLAB_ROOT", raising=False)
    monkeypatch.setenv(client_cli.WORKSPACE_ENV, str(root))
    directory = root / "prompts" / "concepts" / "fear"
    directory.mkdir(parents=True)
    (directory / "positive.jsonl").write_text('{"text": "dread"}\n')
    (directory / "negative.jsonl").write_text('{"text": "calm"}\n')
    assert client_cli.main(["experiment", "create", "study", "--model", MODEL,
                            "--revision", REVISION]) == 0
    assert client_cli.main(["experiment", "attach", "study", "fear"]) == 0
    return root


def _declare(capsys, slot):
    capsys.readouterr()
    code = client_cli.main(["experiment", "declare-condition", "study", "steered",
                            "--slots", slot, "--alpha-units", "norm", "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_the_clients_declare_condition_refuses_it(workspace, capsys):
    _vector(workspace, 4)
    code, document = _declare(capsys, "fear:4:0.2")
    assert code == 65
    assert document["error"]["reason"] == OUTSIDE
    assert document["error"]["repairAction"] == (
        "declare the condition again with a layer its vector has (the same "
        "name replaces it): steerlab experiment declare-condition study "
        "<condition> --slots <concept>:<layer>:<alpha> --alpha-units norm|raw "
        "(the layers are read from the vectors this workspace holds for "
        "test/model)")
    assert store.load_raw("study", str(workspace))["conditions"] == []
    code, _ = _declare(capsys, "fear:3:0.2")
    assert code == 0


def test_the_clients_declare_condition_refuses_a_negative_layer(workspace, capsys):
    """Malformed, as on the Mac: a layer is a block index. No depth is needed
    to say so, and nothing is written."""
    code, document = _declare(capsys, "fear:-1:0.2")
    assert code == 64
    assert "negative layer" in document["error"]["reason"]
    assert store.load_raw("study", str(workspace))["conditions"] == []


# -- run start, against the vectors themselves ------------------------------------

def _bundle(layers):
    from steerlab_server.experiment.vector_materialization import ConceptVectorBundle
    return ConceptVectorBundle(
        vectors=ConceptVectors(per_layer=[[float(i + 1), 0.0] for i in range(layers)]),
        residual_norm_per_layer=[10.0] * layers, residual_norm_source="test",
        stimulus_hash="h")


def test_the_vectors_themselves_are_asked_before_anything_is_measured(tmp_path):
    manifest = _study(tmp_path, ("fear", 4, 0.2))
    with pytest.raises(RuntimeError) as refused:
        condition_slot_layers.refuse_against_vectors(
            manifest.conditions, {"fear": _bundle(4)})
    assert str(refused.value) == (
        OUTSIDE + "; set the slot's layer to one the vector has; in a frozen "
        "study, duplicate the study, correct the condition in the copy, then "
        "validate and freeze it")
    condition_slot_layers.refuse_against_vectors(manifest.conditions, {"fear": _bundle(5)})
    # A concept with no vector is the run's own refusal, not this one.
    condition_slot_layers.refuse_against_vectors(manifest.conditions, {})
    # An ablating slot covers every layer.
    from types import SimpleNamespace
    ablated = SimpleNamespace(name="ablated", slots=[SimpleNamespace(
        concept="fear", layer=40, is_ablation=True)])
    condition_slot_layers.refuse_against_vectors([ablated], {"fear": _bundle(4)})


def test_a_run_refuses_such_a_slot_before_it_measures_the_conditions_before_it(
        tmp_path, monkeypatch):
    """A real run of the one-layer test model. Nothing in the workspace says
    how deep the model is, so only the run-start check can see the slot. It
    used to be met when the run reached ``outside``, with ``baseline`` and
    ``inside`` already measured."""
    from steerlab_server.experiment import run_workflow, vector_materialization
    from test_agent_effort_paths import MODEL as TINY, PROMPT, REVISION as TINY_REVISION
    from test_agent_effort_paths import effort_llama
    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    store.create("study", model_id=TINY, revision=TINY_REVISION, root=str(tmp_path))
    raw = store.load_raw("study", str(tmp_path))
    raw["concepts"] = [{"name": "fear", "stimulusSetHash": "h" * 64}]
    raw["conditions"] = [
        {"name": name, "alphaInNormUnits": False,
         "slots": [{"concept": "fear", "layer": layer, "alpha": 0.2}]}
        for name, layer in (("inside", 0), ("outside", 1))]
    raw.update({"seeds": [0], "maxTokens": 2, "temperature": 0.0})
    store.save_raw(raw, str(tmp_path))
    monkeypatch.setattr(vector_materialization, "extract_all",
                        lambda model, manifest, root: {"fear": _bundle(1)})
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"id": "item-0", "prompt": PROMPT}) + "\n")
    with pytest.raises(RuntimeError) as refused:
        run_workflow._run_impl(
            "study", Manifest.load("study", str(tmp_path)), effort_llama(),
            str(tmp_path), str(prompts), None, lambda _: None)
    assert str(refused.value).startswith(
        "condition 'outside': its slot for 'fear' is at layer 1, which its "
        "vector does not have (layers 0 to 0); ")
    assert list(tmp_path.rglob("generations.jsonl")) == []


def test_a_run_with_agent_arms_is_not_refused_for_a_condition_it_does_not_run(
        tmp_path, monkeypatch):
    """The run-start check is given the conditions the run executes."""
    from steerlab_server.experiment import run_workflow, vector_materialization
    from test_agent_effort_paths import MODEL as TINY, PROMPT, REVISION as TINY_REVISION
    from test_agent_effort_paths import effort_llama
    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    store.create("study", model_id=TINY, revision=TINY_REVISION, root=str(tmp_path))
    raw = store.load_raw("study", str(tmp_path))
    raw["concepts"] = [{"name": "fear", "stimulusSetHash": "h" * 64}]
    raw["conditions"] = [{"name": "outside", "alphaInNormUnits": False,
                          "slots": [{"concept": "fear", "layer": 1, "alpha": 0.2}]}]
    raw["variantConditions"] = [FORWARD_AGENT]
    raw.update({"seeds": [0], "maxTokens": 2, "temperature": 0.0})
    store.save_raw(raw, str(tmp_path))
    monkeypatch.setattr(vector_materialization, "extract_all",
                        lambda model, manifest, root: {"fear": _bundle(1)})
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"id": "item-0", "prompt": PROMPT}) + "\n")
    raised = None
    try:
        run_workflow._run_impl(
            "study", Manifest.load("study", str(tmp_path)), effort_llama(),
            str(tmp_path), str(prompts), None, lambda _: None)
    except Exception as exc:  # noqa: BLE001 - only the slot sentence is asked about
        raised = exc
    assert "is at layer 1" not in str(raised), raised


# -- the wiring: every caller reaches the check ------------------------------------

WIRED = ("condition 'steered': its slot for 'fear' is at layer 1, which its "
         "vector does not have (layers 0 to 0)")
FROZEN_NOTE = ("this study will be refused when its run is submitted or started, "
               "because " + WIRED + ". To run it: ")


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def _wired_study(root):
    """A draft, ``wired``, that verifies, with one condition steering ``fear``
    at layer 1, and its task prompts. Nothing in the workspace says yet how
    deep the model is."""
    concept_dir = os.path.join(root, "prompts", "concepts", "fear")
    _write(os.path.join(concept_dir, "positive.jsonl"), '{"text": "dread"}\n')
    _write(os.path.join(concept_dir, "negative.jsonl"), '{"text": "calm"}\n')
    store.create("wired", model_id=MODEL, revision=REVISION, root=root)
    store.attach("wired", ["fear"], root=root)
    raw = store.load_raw("wired", root)
    raw.update({"maxTokens": 16, "outcomeInstruments": ["sampledText"],
                "conditions": [{"name": "steered", "alphaInNormUnits": True,
                                "slots": [{"concept": "fear", "layer": 1,
                                           "alpha": 0.1}]}]})
    store.save_raw(raw, root)
    prompts = os.path.join(root, "prompts", "tasks", "items.jsonl")
    _write(prompts, json.dumps({"id": "item-1", "prompt": "Decide."}) + "\n")
    return prompts


def _frozen_before_its_depth_was_known(root):
    """Frozen while nothing said how deep the model is (as a release before
    the rule froze it, too); then a one-layer vector for the model arrives."""
    prompts = _wired_study(root)
    store.freeze("wired", force=True, root=root)
    _vector(root, 1)
    assert store.load_raw("wired", root)["status"] == "frozen"
    assert Manifest.load("wired", root).verify(root) == []
    return prompts


@pytest.mark.parametrize("frozen", [False, True])
def test_run_start_refuses_before_the_model_loads(tmp_path, frozen):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from steerlab_server.experiment import tasks
    root = str(tmp_path)
    if frozen:
        prompts = _frozen_before_its_depth_was_known(root)
    else:
        prompts = _wired_study(root)
        _vector(root, 1)
    loads = []

    @contextmanager
    def counting_model(model_id, revision=None):
        loads.append(model_id)
        yield SimpleNamespace(model_id=model_id, revision=revision or REVISION)

    with pytest.raises(lifecycle_gates.LifecycleError) as refused:
        tasks.run("wired", prompts, root, model_provider=counting_model,
                  log=lambda *_: None)
    assert str(refused.value) == WIRED
    assert refused.value.gate == "studyDeclaration"
    assert ("duplicate wired wired-v2" in refused.value.repair_action) is frozen
    assert loads == []
    assert not [d for d in os.listdir(os.path.join(root, "runs")) if "wired-run" in d]


def test_a_frozen_study_is_refused_at_submission_before_anything_is_written(
        tmp_path, monkeypatch):
    from steerlab_server.api import submissions
    from steerlab_server.api.jobs import DurableJobStore, JobManager
    root = str(tmp_path / "source")
    monkeypatch.setenv("STEERLAB_ROOT", root)
    monkeypatch.setenv("STEERLAB_RUN_ROOT", str(tmp_path / "scratch"))
    jobs = JobManager(DurableJobStore(str(tmp_path / "jobs.sqlite")))
    _frozen_before_its_depth_was_known(root)
    # An engine with a run root of its own keeps its vectors there, and that
    # is where it reads the model's depth: the workspace's copy says nothing
    # to it.
    arguments = dict(verb="run", jobs=jobs, executor="slurm", dry_run=True,
                     resources={"gres": "A100", "walltime": "00:30:00"})
    submissions.submit_study("wired", **arguments)
    _vector(None, 1, runs=str(tmp_path / "scratch"))
    with pytest.raises(submissions.SubmissionRefusal) as refused:
        submissions.submit_study("wired", **arguments)
    assert WIRED in str(refused.value)
    assert "Nothing was submitted" in str(refused.value)
    assert refused.value.code == "studyDeclaration"
    assert "experiment duplicate wired wired-v2" in str(refused.value)
    assert "experiment duplicate wired wired-v2" in refused.value.repair_action


def test_verify_warns_of_a_frozen_study_on_both_command_lines(tmp_path, monkeypatch,
                                                              capsys):
    root = str(tmp_path)
    monkeypatch.delenv("STEERLAB_ROOT", raising=False)
    monkeypatch.setenv(client_cli.WORKSPACE_ENV, root)
    _frozen_before_its_depth_was_known(root)
    capsys.readouterr()
    code = client_cli.main(["experiment", "verify", "wired", "--json"])
    document = json.loads(capsys.readouterr().out)
    assert code == 0, document
    [note] = [a for a in document["advisories"] if a["code"] == "refusedWhenRun"]
    assert note["detail"].startswith(
        FROZEN_NOTE + "duplicate the study, declare the condition again in the "
        "copy with a layer its vector has, then validate and freeze the copy: "
        "steerlab experiment duplicate wired wired-v2, then steerlab experiment "
        "declare-condition wired-v2 <condition>")
    # The engine's own verify says it too, with both clients' spellings.
    monkeypatch.setenv("STEERLAB_ROOT", root)
    from steerlab_server import cli
    code = cli.main(["experiment", "verify", "wired", "--json"])
    engine = json.loads(capsys.readouterr().out)
    assert code == 0, engine
    [note] = [a for a in engine["advisories"] if a["code"] == "refusedWhenRun"]
    assert note["detail"].startswith(FROZEN_NOTE)
    assert "on your authoring client: " in note["detail"]


def test_runner_submit_refuses_a_staged_study_with_such_a_slot(tmp_path):
    """`runner submit` names only a staged bundle: its study is read from the
    local workspace when the bundle's name and content hash match it."""
    from steerlab_server.client import runner as runner_api
    root = str(tmp_path)
    _frozen_before_its_depth_was_known(root)
    staged = {"experiment": "wired", "experimentContentHash":
              Manifest.load("wired", root).content_hash()}
    with pytest.raises(runner_api.RunnerRefusal) as refused:
        runner_api.require_greedy_seed_list(staged, "run", root)
    assert str(refused.value) == WIRED
    assert refused.value.code == "studyDeclaration"
    assert "duplicate wired wired-v2" in refused.value.repair_action
    runner_api.require_greedy_seed_list(staged, "analyze", root)


def test_the_clients_run_refuses_before_any_runner_is_addressed(
        tmp_path, monkeypatch, capsys, script):  # noqa: F811 - fixture
    from test_run_orchestration import (CONCEPT, RUNNER_URL, STUDY_NAME,
                                        _frozen_workspace, _run, _stages)
    root = _frozen_workspace(tmp_path, monkeypatch, extra=(
        ["experiment", "declare-condition", STUDY_NAME, "steered", "--slots",
         f"{CONCEPT}:1:0.2", "--alpha-units", "norm"],))
    assert store.load_raw(STUDY_NAME, root)["status"] == "frozen"
    _vector(root, 1, name=CONCEPT, model="org/tiny", revision="0" * 40)
    code, document, _ = _run([STUDY_NAME, "--runner", RUNNER_URL], capsys, root=root)
    assert code == 65, document
    assert document["error"]["code"] == "studyDeclaration"
    assert document["error"]["reason"] == (
        f"condition 'steered': its slot for '{CONCEPT}' is at layer 1, which "
        "its vector does not have (layers 0 to 0)")
    assert document["result"]["failedStage"] == "load"
    assert _stages(document)["package"]["state"] == client_cli.STAGE_NOT_REACHED
    assert script.info_calls == 0
    assert script.uploads == [] and script.submits == []


def test_the_engines_authoring_route_refuses_it_and_writes_nothing(tmp_path,
                                                                   monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from steerlab_server.api.app import app
    root = str(tmp_path)
    monkeypatch.setenv("STEERLAB_ROOT", root)
    _wired_study(root)
    _vector(root, 1)
    before = store.load_raw("wired", root)
    client = TestClient(app)
    client.get("/healthz")   # warm the lazy route build before asserting
    body = {"name": "other", "alphaInNormUnits": True,
            "slots": [{"concept": "fear", "layer": 1, "alpha": 0.1}]}
    refused = client.post("/api/authoring/wired/condition", json=body)
    assert refused.status_code == 400
    assert refused.json()["detail"] == WIRED.replace("'steered'", "'other'")
    assert store.load_raw("wired", root) == before
    body["slots"][0]["layer"] = 0
    assert client.post("/api/authoring/wired/condition", json=body).status_code == 200
