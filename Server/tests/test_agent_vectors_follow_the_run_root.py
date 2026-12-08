"""An agent's vectors are read from the root the run was handed.

A run names its workspace as ``root``. The process also has a default root
(``STEERLAB_ROOT``, or the working directory), and the two differ whenever a
submission names a target root: a bundle job runs with the engine's root in
its environment and the target as its argument. Every place a study run, a
validation, or a panel builds an agent's injections passes the root it was
handed, so the vector that steers is the one in the study's own workspace.

Before this, five calls left the root out. With no file at the same relative
path under the process root, the agent arm became an error record and the run
finished without it; with a file there, the arm was steered by that other
file. Both cases are pinned here, for the measured generations, the
capability battery inside a run, the validation battery (and its reading of
a policy agent's static part), and a panel seat.
"""
import contextlib
import hashlib
import json
import os
from types import SimpleNamespace

import pytest

import steerlab_server.experiment.generate as _owner_generate
from steerlab_server.experiment import (experiment_store as store, freeze_policy,
                                        model_variant, multi_agent, panel_workflow,
                                        run_workflow, validation_workflow)
from steerlab_server.experiment.manifest import Manifest
from steerlab_server.steering import vector_store

import test_agent_create as base
from test_agent_effort_paths import MODEL, PROMPT, REVISION, effort_llama

BATTERY = ('{"prompt": "example selected", "answer": "example"}\n'
           '{"prompt": "selected example", "answer": "selected"}\n')
SEAT_AGENT = "runs/model-variants/seat-agent/model-variant.json"


def _agent(reference, **extra):
    return {"name": "steered", "baseModelID": MODEL, "baseRevision": REVISION,
            "promptMode": "chatAssistant", "alphaInNormUnits": False,
            "injections": [{"concept": "fear", "vectorArtifactID": reference,
                            "layer": 0, "alpha": 2.0}], **extra}


def _workspace(tmp_path, monkeypatch, *, decoy=False):
    """The study's own workspace (``target``) holding the agent's vector, and
    the process root elsewhere. ``decoy`` puts a vector at the same relative
    path under the process root. Returns (target, reference, opened), where
    ``opened`` collects every directory a vector is loaded from."""
    target = tmp_path / "target"
    engine = tmp_path / "engine-root"
    target.mkdir()
    engine.mkdir()
    reference, _ = base.make_vector(target, model=MODEL, revision=REVISION, name="fear")
    if decoy:
        base.make_vector(engine, model=MODEL, revision=REVISION, name="fear")
    monkeypatch.setenv("STEERLAB_ROOT", str(engine))
    opened = []
    real = vector_store.load

    def spying(directory, name):
        opened.append(os.path.realpath(directory))
        return real(directory, name)

    monkeypatch.setattr(vector_store, "load", spying)
    return target, reference, opened


def _only_under(opened, target):
    """Every vector was loaded from the study's workspace, and one was."""
    home = os.path.realpath(str(target)) + os.sep
    return bool(opened) and all(directory.startswith(home) for directory in opened)


def _study(target, reference, *, battery=False):
    store.create("study", model_id=MODEL, revision=REVISION, root=str(target))
    raw = store.load_raw("study", str(target))
    raw["variantConditions"] = [{"name": "steered", "artifactPath": "runs/x/steered.json",
                                 "artifactHash": "a" * 64, "artifact": _agent(reference)}]
    raw.update({"seeds": [0], "maxTokens": 2, "temperature": 0.0})
    if battery:
        path = target / "prompts" / "batteries" / "basic.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(BATTERY)
        raw["capabilityBatteryFile"] = "prompts/batteries/basic.jsonl"
        raw["capabilityBatteryHash"] = hashlib.sha256(path.read_bytes()).hexdigest()
    store.save_raw(raw, str(target))
    prompts = target / "prompts.jsonl"
    prompts.write_text(json.dumps({"id": "item-0", "prompt": PROMPT}) + "\n")
    return Manifest.load("study", str(target)), str(prompts)


def _lines(run_dir, name):
    path = os.path.join(run_dir, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# --- the measured generations --------------------------------------------------


def test_the_agent_arm_runs_when_the_process_root_is_another_directory(
        tmp_path, monkeypatch):
    """Nothing at the vector's path under the process root: the arm used to
    become an error record ("variant 'steered' skipped: No such file") and
    the run finished without it."""
    target, reference, opened = _workspace(tmp_path, monkeypatch)
    manifest, prompts = _study(target, reference)
    logs = []
    run_dir = run_workflow._run_impl("study", manifest, effort_llama(), str(target),
                                     prompts, None, logs.append)
    records = _lines(run_dir, "generations.jsonl")
    steered = [r for r in records if r["condition"] == "steered"]
    assert len(steered) == 1 and not steered[0].get("error")
    assert steered[0].get("output") is not None
    assert not [line for line in logs if "skipped" in line]
    assert _only_under(opened, target)


def test_a_same_named_vector_under_the_process_root_is_never_read(
        tmp_path, monkeypatch):
    """A file at the same relative path under the process root: the arm used
    to be steered by that file, with nothing on the record saying so."""
    target, reference, opened = _workspace(tmp_path, monkeypatch, decoy=True)
    manifest, prompts = _study(target, reference)
    run_dir = run_workflow._run_impl("study", manifest, effort_llama(), str(target),
                                     prompts, None, lambda *_: None)
    steered = [r for r in _lines(run_dir, "generations.jsonl")
               if r["condition"] == "steered"]
    assert len(steered) == 1 and not steered[0].get("error")
    assert _only_under(opened, target)


# --- the capability battery inside a run ---------------------------------------


@pytest.mark.parametrize("decoy", [False, True])
def test_the_battery_in_a_run_scores_the_agent_from_the_run_root(
        tmp_path, monkeypatch, decoy):
    target, reference, opened = _workspace(tmp_path, monkeypatch, decoy=decoy)
    manifest, prompts = _study(target, reference, battery=True)
    logs = []
    run_dir = run_workflow._run_impl("study", manifest, effort_llama(), str(target),
                                     prompts, None, logs.append)
    scored = {r["condition"] for r in _lines(run_dir, "battery.jsonl")}
    assert scored == {"baseline", "steered"}
    with open(os.path.join(run_dir, "report.json"), encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["conditions"]["steered"]["capabilityBattery"]["itemCount"] == 2
    assert not [line for line in logs if "battery" in line and "skipped" in line]
    assert _only_under(opened, target)


# --- the validation battery ----------------------------------------------------


def _validation_manifest(target, artifact):
    path = target / "prompts" / "batteries" / "basic.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(BATTERY)
    return Manifest.from_dict({
        "name": "study", "modelID": MODEL, "modelRevision": REVISION,
        "capabilityBatteryFile": "prompts/batteries/basic.jsonl",
        "variantConditions": [{"name": "steered", "artifactPath": "",
                               "artifactHash": "x", "artifact": artifact}]})


def _stub_generate(monkeypatch):
    seen = []

    def generate(model, prompt, **kwargs):
        seen.append(list(kwargs.get("injections") or []))
        return "example"

    monkeypatch.setattr(_owner_generate, "generate", generate)
    return seen


@pytest.mark.parametrize("decoy", [False, True])
def test_the_validation_battery_scores_the_agent_from_the_root_it_was_handed(
        tmp_path, monkeypatch, decoy):
    target, reference, opened = _workspace(tmp_path, monkeypatch, decoy=decoy)
    manifest = _validation_manifest(target, _agent(reference))
    seen = _stub_generate(monkeypatch)
    rows = validation_workflow._battery_results(manifest, object(), str(target),
                                                lambda *_: None)
    by_condition = {row["condition"]: row for row in rows}
    assert "error" not in by_condition["steered"]
    assert by_condition["steered"]["total"] == 2
    # Two baseline generations without steering, two steered.
    assert [bool(cells) for cells in seen] == [False, False, True, True]
    assert _only_under(opened, target)


@pytest.mark.parametrize("decoy", [False, True])
def test_a_policy_agents_static_part_is_read_from_the_root_it_was_handed(
        tmp_path, monkeypatch, decoy):
    from test_intervention_policies import attached, setup
    policy_home = tmp_path / "policy"
    policy_home.mkdir()
    document, _, _ = setup(policy_home)
    policies = attached(document, policy_home)
    target, reference, opened = _workspace(tmp_path, monkeypatch, decoy=decoy)
    manifest = _validation_manifest(target, _agent(
        reference, interventionPolicies=policies))
    seen = _stub_generate(monkeypatch)
    rows = validation_workflow._battery_results(manifest, object(), str(target),
                                                lambda *_: None)
    row = {r["condition"]: r for r in rows}["steered"]
    assert row["notApplicable"] == "interventionPolicy"
    reading = row[freeze_policy.WITHOUT_POLICY_KEY]
    assert "error" not in reading and reading["total"] == 2
    assert [bool(cells) for cells in seen] == [False, False, True, True]
    assert _only_under(opened, target)


# --- a panel seat ----------------------------------------------------------------


def _seat_file(target, reference):
    path = target / SEAT_AGENT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**_agent(reference), "name": "seat-agent"}))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _panel(agent_hash):
    ava = multi_agent.Agent(id="a", name="Ava", base_model_id=MODEL,
                            variant_artifact_path=SEAT_AGENT,
                            variant_artifact_hash=agent_hash)
    ben = multi_agent.Agent(id="b", name="Ben", base_model_id=MODEL)
    return multi_agent.Scenario(
        name="p", base_model_id=MODEL, agents=[ava, ben],
        turns=[multi_agent.Turn(id="t1", title="Ava speaks", speaker_agent_id="a",
                                prompt_template="Speak.", output_label="ava1",
                                routing="all"),
               multi_agent.Turn(id="t2", title="Ben replies", speaker_agent_id="b",
                                prompt_template="Ava said {{outputs.ava1}}",
                                output_label="ben1", routing="all")])


def _panel_generate(monkeypatch):
    seen = []

    def generate(model, prompt, **kwargs):
        seen.append(list(kwargs.get("injections") or []))
        return "out"

    monkeypatch.setattr(multi_agent, "generate", generate)
    return seen


@pytest.mark.parametrize("decoy", [False, True])
def test_a_panel_seat_reads_its_agent_and_vector_from_the_root_it_was_handed(
        tmp_path, monkeypatch, decoy):
    target, reference, opened = _workspace(tmp_path, monkeypatch, decoy=decoy)
    scenario = _panel(_seat_file(target, reference))
    seen = _panel_generate(monkeypatch)
    adapter_roots = []
    monkeypatch.setattr(
        model_variant, "apply_adapter",
        lambda model, variant, *, root=None: adapter_roots.append(root))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    multi_agent.run_scenario(SimpleNamespace(model_id=MODEL, revision=REVISION),
                             scenario, run_dir=str(run_dir), temperature=0.0,
                             root=str(target))
    # Ava's turn is steered, Ben's is not.
    assert [bool(cells) for cells in seen] == [True, False]
    assert _only_under(opened, target)
    # The seat's adapter is looked for under the same root.
    assert adapter_roots == [str(target)]


def test_a_panel_study_run_hands_its_root_to_every_seat(tmp_path, monkeypatch):
    """Through the study runner: the cast seat is steered in the configured
    arm by the vector in the study's workspace, with a same-named vector
    waiting under the process root."""
    import steerlab_server.experiment.execution_reporting as reporting
    import steerlab_server.experiment.run_artifacts as run_artifacts

    target, reference, opened = _workspace(tmp_path, monkeypatch, decoy=True)
    for sub in ("prompts/panels", "experiments", "runs"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    scenario = _panel(_seat_file(target, reference))
    (target / "prompts/panels/panel.json").write_text(
        json.dumps(multi_agent._scenario_to_dict(scenario)))
    spec = {"name": "panel", "modelID": MODEL, "modelRevision": REVISION,
            "studyKind": "multiAgent",
            "multiAgentScenarioPath": "prompts/panels/panel.json",
            "multiAgentIncludeBaseline": True, "samplesPerItem": 1,
            "temperature": 0.0, "seeds": [0]}
    (target / "experiments/panel.json").write_text(json.dumps(spec))
    seen = _panel_generate(monkeypatch)
    monkeypatch.setattr(reporting, "advise_cross_substrate", lambda *a, **k: None)
    monkeypatch.setattr(run_artifacts, "write_config_snapshot", lambda *a, **k: None)

    run_dir = panel_workflow.run_multi_agent_study(
        "panel", Manifest.from_dict(spec),
        SimpleNamespace(model_id=MODEL, revision=REVISION, device="cpu"),
        str(target), log=lambda *_: None)

    records = _lines(run_dir, "generations.jsonl")
    assert [(r["condition"], r["promptID"]) for r in records] == [
        ("configured", "t1"), ("configured", "t2"),
        ("baseline", "t1"), ("baseline", "t2")]
    # Configured: Ava steered, Ben not. Baseline: nobody.
    assert [bool(cells) for cells in seen] == [True, False, False, False]
    assert _only_under(opened, target)


# --- a panel study, from the run's own entry -------------------------------------


def _panel_workspace(target, reference, monkeypatch, *, agent=None):
    """A panel study named ``panel`` in ``target`` whose seat Ava is cast
    with an agent file. Returns the generate log."""
    import steerlab_server.experiment.execution_reporting as reporting
    import steerlab_server.experiment.run_artifacts as run_artifacts

    for sub in ("prompts/panels", "experiments", "runs"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    path = target / SEAT_AGENT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(agent or {**_agent(reference), "name": "seat-agent"}))
    scenario = _panel(hashlib.sha256(path.read_bytes()).hexdigest())
    (target / "prompts/panels/panel.json").write_text(
        json.dumps(multi_agent._scenario_to_dict(scenario)))
    spec = {"name": "panel", "modelID": MODEL, "modelRevision": REVISION,
            "studyKind": "multiAgent",
            "multiAgentScenarioPath": "prompts/panels/panel.json",
            "multiAgentIncludeBaseline": True, "samplesPerItem": 1,
            "temperature": 0.0, "seeds": [0]}
    (target / "experiments/panel.json").write_text(json.dumps(spec))
    monkeypatch.setattr(reporting, "advise_cross_substrate", lambda *a, **k: None)
    monkeypatch.setattr(run_artifacts, "write_config_snapshot", lambda *a, **k: None)
    return _panel_generate(monkeypatch)


@contextlib.contextmanager
def _panel_model(model_id, revision=None):
    yield SimpleNamespace(model_id=model_id, revision=revision or REVISION,
                          device="cpu")


@pytest.mark.parametrize("decoy", [False, True])
def test_a_panel_study_is_admitted_and_steered_from_the_run_entry(
        tmp_path, monkeypatch, decoy):
    """The checks before the model loads read the seat's agent file too.
    They read it under the process root, so a panel study submitted with a
    target root was refused there ("cannot read variant artifact") before
    it ran."""
    from steerlab_server.experiment import tasks
    target, reference, opened = _workspace(tmp_path, monkeypatch, decoy=decoy)
    seen = _panel_workspace(target, reference, monkeypatch)
    run_dir = tasks.run("panel", None, str(target), model_provider=_panel_model,
                        log=lambda *_: None)
    records = _lines(run_dir, "generations.jsonl")
    assert [(r["condition"], r["promptID"]) for r in records] == [
        ("configured", "t1"), ("configured", "t2"),
        ("baseline", "t1"), ("baseline", "t2")]
    assert [bool(cells) for cells in seen] == [True, False, False, False]
    assert _only_under(opened, target)


# --- the seat's own file, and a transcript an earlier engine started ---------------

SAYS_TWO_THINGS = {"promotion": {}, "handmade": {}}


def _run_seat(tmp_path, monkeypatch, target, scenario):
    seen = _panel_generate(monkeypatch)
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    multi_agent.run_scenario(SimpleNamespace(model_id=MODEL, revision=REVISION),
                             scenario, run_dir=str(run_dir), temperature=0.0,
                             root=str(target))
    return seen


def test_a_stale_agent_file_under_the_process_root_does_not_refuse_the_seat(
        tmp_path, monkeypatch):
    """A file at the seat's path under the process root that says two
    things is not the file the run uses, and the seat is not refused for it."""
    target, reference, _ = _workspace(tmp_path, monkeypatch, decoy=True)
    scenario = _panel(_seat_file(target, reference))
    stale = tmp_path / "engine-root" / SEAT_AGENT
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text(json.dumps({**_agent(reference), "name": "seat-agent",
                                 **SAYS_TWO_THINGS}))
    seen = _run_seat(tmp_path, monkeypatch, target, scenario)
    assert [bool(cells) for cells in seen] == [True, False]


def test_the_seats_own_file_is_the_one_checked(tmp_path, monkeypatch):
    """The file the run uses says two things, and nothing sits under the
    process root: the seat is refused by name, with its repair."""
    from steerlab_server.experiment import agent_identity, lifecycle_gates
    target, reference, _ = _workspace(tmp_path, monkeypatch)
    path = target / SEAT_AGENT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**_agent(reference), "name": "seat-agent",
                                **SAYS_TWO_THINGS}))
    scenario = _panel(hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(multi_agent.ScenarioError, match="seat 'Ava': ") as refused:
        _run_seat(tmp_path, monkeypatch, target, scenario)
    assert refused.value.gate == lifecycle_gates.STUDY_DECLARATION
    assert refused.value.repair_action == agent_identity.SEAT_AGENT_REPAIR


THINKER = "test/qwen-panel"


def _parked_thinking_panel(tmp_path, monkeypatch):
    """A panel in the study's workspace whose seat Ava is cast with an agent
    that thinks, and a parked run holding one turn an engine from before the
    answer-only rule wrote. Returns (target, scenario, run directory,
    transcript directory)."""
    target, _, _ = _workspace(tmp_path, monkeypatch)
    path = target / SEAT_AGENT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model_variant.ModelVariant(
        name="seat-agent", base_model_id=THINKER,
        qwen_thinking_enabled=True).to_dict()))
    ava = multi_agent.Agent(id="a", name="Ava", base_model_id=THINKER,
                            variant_artifact_path=SEAT_AGENT)
    ben = multi_agent.Agent(id="b", name="Ben", base_model_id=THINKER)
    scenario = multi_agent.Scenario(
        name="p", base_model_id=THINKER, agents=[ava, ben],
        turns=[multi_agent.Turn(id="t1", title="Ava votes", speaker_agent_id="a",
                                prompt_template="Vote.", output_label="ava1",
                                routing="all"),
               multi_agent.Turn(id="t2", title="Ben reads", speaker_agent_id="b",
                                prompt_template="Ava said: {{outputs.ava1}}",
                                output_label="ben1", routing="all")])
    panel = target / "prompts" / "panels" / "p.json"
    panel.parent.mkdir(parents=True, exist_ok=True)
    panel.write_text(json.dumps(multi_agent._scenario_to_dict(scenario)))
    run_dir = tmp_path / "parked"
    transcript = run_dir / "configured"
    transcript.mkdir(parents=True)
    (transcript / "turns.jsonl").write_text(json.dumps({
        "turnID": "t1", "turnIndex": 1, "title": "Ava votes",
        "speakerAgentID": "a", "speakerName": "Ava", "prompt": "Vote.",
        "output": "thinking it over\n</think>\n\nreverse", "outputLabel": "ava1",
        "temperature": 0.0, "seed": None}) + "\n")
    return target, scenario, run_dir, transcript


def test_resuming_an_earlier_engines_transcript_is_refused_under_the_run_root(
        tmp_path, monkeypatch):
    """Finishing a transcript an earlier engine started would mix two
    routing rules when a seat thinks. Whether the seat thinks is read from
    its agent file; read under the process root, the file was not found and
    the transcript was finished."""
    from steerlab_server.experiment import resume
    target, scenario, _, transcript = _parked_thinking_panel(tmp_path, monkeypatch)
    generated = []
    monkeypatch.setattr(multi_agent, "generate",
                        lambda *a, **k: generated.append(1) or "never")
    with pytest.raises(resume.ResumeRefusal,
                       match="the reasoning of seat 'Ava' was passed on"):
        multi_agent.run_scenario(SimpleNamespace(model_id=THINKER, revision="r"),
                                 scenario, run_dir=str(transcript), root=str(target))
    assert generated == []


def test_the_parked_panel_run_is_refused_under_the_run_root_before_the_model_loads(
        tmp_path, monkeypatch):
    from steerlab_server.experiment import resume, run_preflight
    target, _, run_dir, _ = _parked_thinking_panel(tmp_path, monkeypatch)
    manifest = SimpleNamespace(study_kind="multiAgent",
                               multi_agent_scenario_path="prompts/panels/p.json",
                               reasoning_effort="off", temperature=0.0,
                               model_revision=None, content_hash=lambda: "h")
    monkeypatch.setattr(resume, "require_resumable", lambda *a, **k: {})
    with pytest.raises(resume.ResumeRefusal,
                       match="the reasoning of seat 'Ava' was passed on"):
        run_preflight.panel_resume_admission(
            str(run_dir), manifest=manifest, shard=None,
            check_experiment_hash=False, root=str(target))


@pytest.mark.parametrize("resident", [True, False])
def test_continuing_a_parked_panel_run_is_refused_from_the_run_entry(
        tmp_path, monkeypatch, resident):
    """Both routes into a panel run (a resident model, and the one a
    command-line run loads) hand the admission the run's root."""
    from steerlab_server.experiment import resume, tasks
    target, scenario, run_dir, _ = _parked_thinking_panel(tmp_path, monkeypatch)
    (target / "experiments").mkdir(parents=True, exist_ok=True)
    (target / "experiments/panel.json").write_text(json.dumps({
        "name": "panel", "modelID": THINKER, "modelRevision": REVISION,
        "studyKind": "multiAgent",
        "multiAgentScenarioPath": "prompts/panels/p.json",
        "samplesPerItem": 1, "temperature": 0.0, "seeds": [0]}))
    monkeypatch.setattr(resume, "require_resumable", lambda *a, **k: {})
    # The admission refuses before any transcript is opened to be played
    # (the run asks the same question again per transcript, as a second
    # line, and that is not the check under test here).
    played = []
    play = multi_agent.run_scenario
    monkeypatch.setattr(multi_agent, "run_scenario",
                        lambda *a, **k: played.append(1) or play(*a, **k))
    provider = {"model_provider": _panel_model} if resident else {}
    with pytest.raises(resume.ResumeRefusal,
                       match="the reasoning of seat 'Ava' was passed on"):
        tasks.run("panel", None, str(target), run_directory=str(run_dir),
                  log=lambda *_: None, **provider)
    assert played == []
