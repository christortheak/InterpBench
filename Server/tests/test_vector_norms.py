"""The ``vector-norms`` managed operation: a vector's residual norms measured
as a scheduler job, the table that outlives it, the catalogued backfill action,
and the one repair every measure-the-norms refusal names.

Model-free: activations are monkeypatched as in test_norm_backfill.py, the
model loader is replaced by a fake, and a J-lens direction is derived from a
synthetic snapshot as in test_jlens_derive.py.
"""
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from steerlab_server.experiment import (diagnostic_archives as archives, managed_inputs,
                                        managed_methods, method_authoring, vector_norms)
from steerlab_server.steering import (extractor, norm_backfill, norm_table,
                                      residual_norm_convention, vector_store)

REV = "0123456789abcdef0123456789abcdef01234567"
OTHER_REV = "f" * 40
MODEL = "org/m"
SOURCE = "runs/20261220T000000000-jlens-direction/unlike"
CORPUS = "prompts/neutral/corpus.jsonl"


def _corpus(root, texts=("a", "b", "c", "d")):
    path = Path(root) / CORPUS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts))
    return path


def _vector(root, reference=SOURCE, *, model_id=MODEL, revision=REV,
            per_layer=((1.0, 0.0), (0.0, 2.0)), residual=None):
    directory = Path(root) / Path(reference).parent
    vectors = vector_store.ConceptVectors(per_layer=[list(r) for r in per_layer])
    sidecar = vector_store.SteeringVectorSidecar.make(
        model_id=model_id, concept=Path(reference).name, stimulus_set_hash="stim",
        vectors=vectors, revision=revision, extraction_method="saeFeature",
        residual_norm_per_layer=residual,
        residual_norm_source="extraction-stimuli" if residual else None)
    vector_store.save(vectors, sidecar, str(directory), Path(reference).name)
    return reference


def answers(root, reference=SOURCE, model_id=MODEL):
    """Interview answers for a no-norms vector and a four-text corpus."""
    if not (Path(root) / (reference + ".json")).exists():
        _vector(root, reference, model_id=model_id)
    if not (Path(root) / CORPUS).exists():
        _corpus(root)
    return dict(purpose="Give a direction residual norms", claim="A model measurement, not a vector property",
                controls="The same corpus as the study's other vectors", selection="Does not apply",
                fields={"modelID": model_id, "revision": REV, "vectorArtifact": reference,
                        "neutralCorpus": CORPUS}, advanced={})


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    """No lens library, and a run root inside the test's workspace."""
    monkeypatch.delenv("STEERLAB_LENS_LIBRARY_ROOT", raising=False)
    monkeypatch.delenv("STEERLAB_RUN_ROOT", raising=False)
    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    return tmp_path


def _fake_activations(norms, calls=None):
    def fake(model, texts, position):
        if calls is not None:
            calls.append(position.label)
        return SimpleNamespace(values=[], residual_norm_per_layer=list(norms))
    return fake


def _no_activations(model, texts, position):
    raise AssertionError("a stored table must stamp without a forward pass")


# --- config validation through the real owner ------------------------------------

def test_config_validation_through_the_real_validate(isolated, monkeypatch):
    root = isolated
    draft = method_authoring.draft("vector-norms", answers(root), root)
    config = draft["request"]["parameters"]["config"]
    assert config["neutralCorpus"] == {"path": CORPUS, "sha256": archives.file_hash(root / CORPUS)}
    assert draft["operationReview"]["modelLoad"] == "required"
    assert draft["operationReview"]["tableLookup"]["state"] == "absent"
    parsed = managed_methods.validate("vector-norms", config, root)
    assert parsed.vectorArtifact == SOURCE and parsed.remeasure is False

    with pytest.raises(vector_norms.VectorNormsRefusal, match="Unknown vector-norms config key"):
        managed_methods.validate("vector-norms", {**config, "layers": [1]}, root)
    missing = {k: v for k, v in config.items() if k != "revision"}
    with pytest.raises(vector_norms.VectorNormsRefusal, match="missing: revision"):
        managed_methods.validate("vector-norms", missing, root)
    with pytest.raises(archives.Refusal, match="40-character commit"):
        managed_methods.validate("vector-norms", {**config, "revision": "main"}, root)

    # A revision that contradicts the record's is refused, with the record's
    # own named in the repair.
    with pytest.raises(vector_norms.VectorNormsRefusal) as refused:
        managed_methods.validate("vector-norms", {**config, "revision": OTHER_REV}, root)
    assert REV in str(refused.value) and OTHER_REV in str(refused.value)
    assert refused.value.repair_action.startswith(f"Set revision to {REV}")
    from steerlab_server.api import managed_validation
    with pytest.raises(archives.Refusal, match="was made on revision " + REV):
        managed_validation.validate({"operation": "vector-norms",
                                     "parameters": {"config": {**config, "revision": OTHER_REV}}}, root)

    # Changed corpus bytes: refused by the owner and by the input plan.
    (root / CORPUS).write_text("".join(json.dumps({"text": t}) + "\n" for t in "wxyz"))
    with pytest.raises(vector_norms.VectorNormsRefusal, match="has changed since the request was authored"):
        managed_methods.validate("vector-norms", config, root)
    with pytest.raises(archives.Refusal, match="differs"):
        managed_inputs.plan(draft["request"], root)


def test_the_owner_refuses_a_vector_that_already_has_norms_and_a_short_corpus(isolated):
    root = isolated
    _corpus(root, texts=("a", "b", "c"))
    _vector(root, residual=[3.0, 4.0])
    config = vector_norms.VectorNormsConfig.from_dict({
        "modelID": MODEL, "revision": REV, "vectorArtifact": SOURCE,
        "neutralCorpus": {"path": CORPUS, "sha256": archives.file_hash(root / CORPUS)}})
    with pytest.raises(vector_norms.VectorNormsRefusal, match="already has residual norms"):
        vector_norms.preflight(config, root)
    redenominate = vector_norms.VectorNormsConfig(**{**config.to_dict(), "redenominate": True})
    with pytest.raises(vector_norms.VectorNormsRefusal, match="needs at least 4"):
        vector_norms.preflight(redenominate, root)
    assert vector_norms.MINIMUM_CORPUS_TEXTS == norm_backfill.MINIMUM_CORPUS_TEXTS


# --- the managed path, end to end ------------------------------------------------

torch = pytest.importorskip("torch")
GEMMA = "google/gemma-3-4b-it"


def _absolute_strings(value, out):
    if isinstance(value, dict):
        for item in value.values():
            _absolute_strings(item, out)
    elif isinstance(value, list):
        for item in value:
            _absolute_strings(item, out)
    elif isinstance(value, str) and (value.startswith("/") or ":\\" in value):
        out.append(value)
    return out


def test_a_managed_job_measures_once_keeps_the_table_and_a_later_derive_hits_it(
        tmp_path, monkeypatch, capsys):
    """A J-lens direction derived without norms is given them by the managed
    job, staged into an isolated execution copy: no interactive session, no
    token. The table outlives that copy, a second job stamps from it with no
    model, the evidence imports with verified custody, a later derive with the
    same corpus is born with norms, and an agent is created from it."""
    from tests.test_jlens_derive import _fake_model_snapshot, _stub_lens
    from steerlab_server import client_cli
    from steerlab_server.api import diagnostic_transport, scientific_execution
    from steerlab_server.api.jobs import DurableJobStore, JobManager
    from steerlab_server.api.profile import ServerProfile
    from steerlab_server.experiment import diagnostic_inputs
    from steerlab_server.jlens import derive

    hub, _embed, _norm = _fake_model_snapshot(tmp_path, revision=REV)
    root = tmp_path / "ws"
    for key, value in [("HF_HUB_CACHE", hub), ("STEERLAB_ROOT", str(root)),
                       ("STEERLAB_METADATA_ROOT", str(tmp_path / "meta")),
                       ("STEERLAB_SERVER_ROLE", "workstation"), ("STEERLAB_EXECUTOR", "local")]:
        monkeypatch.setenv(key, value)
    for key in ("STEERLAB_LENS_LIBRARY_ROOT", "STEERLAB_RUN_ROOT"):
        monkeypatch.delenv(key, raising=False)
    lens = _stub_lens(tmp_path, str(root))
    _corpus(root)
    profile = ServerProfile.from_env()

    # The direction, derived with no corpus: born without norms.
    plain = derive.derive_direction(lens.lensID, 7, model_id=GEMMA, revision=REV,
                                    root=str(root), name="unlike")
    reference = os.path.relpath(os.path.join(plain["runDirectory"], plain["name"]),
                                root).replace(os.sep, "/")
    assert "residualNormPerLayer" not in json.loads((root / (reference + ".json")).read_text())

    loads = []
    fake = SimpleNamespace(model_id=GEMMA, revision=REV, dtype="bfloat16",
                           attn_implementation="sdpa")
    monkeypatch.setattr(vector_norms, "load", lambda config, log: loads.append(config.modelID) or fake)
    monkeypatch.setattr(extractor, "activations", _fake_activations([5.0, 6.0, 7.0, 8.0]))

    def run(job_id):
        reviewed = answers(root, reference, model_id=GEMMA)
        drafted = method_authoring.draft("vector-norms", reviewed, root)
        published = method_authoring.publish("vector-norms", reviewed, root, f"requests/{job_id}",
                                             drafted["planSHA256"])
        request = json.loads(Path(published["requestFile"]).read_text())
        inputs = diagnostic_inputs.plan(request, root)
        packed = diagnostic_inputs.package(request, root, root / f"runs/{job_id}-inputs.tar.gz",
                                           inputs["planSHA256"])
        staged = diagnostic_transport.stage(packed["bundlePath"], packed["bundleSha256"], profile)
        plan = scientific_execution.plan(staged["request"], profile)
        packet = tmp_path / f"{job_id}-packet.json"
        packet.write_text(json.dumps(plan))
        record = tmp_path / f"{job_id}-record.json"
        assert scientific_execution.execute_packet(packet, job_id, record) == 0, record.read_text()
        return plan, staged, json.loads(record.read_text())["result"]

    plan, staged, result = run("vn-first")
    first_resources = plan["resources"]
    assert plan["operationReview"]["modelLoad"] == "required"
    assert vector_norms.NO_GPU_JOB_NEEDED not in plan["operationReview"]["summary"]
    assert result["normsOrigin"] == "measured" and loads == [GEMMA]
    run_dir = Path(result["runDirectory"])
    # The job ran in the isolated copy: its runs/ is not the workspace's.
    assert run_dir.is_relative_to(Path(staged["executionRoot"]))
    kept = result["normTableKept"]
    assert kept["kept"] is True and kept["state"] == "kept" and kept["store"] == "runRoot"
    stored = root / "runs" / "norm-tables" / kept["fileName"]
    assert stored.read_bytes() == (run_dir / vector_norms.TABLE).read_bytes()
    assert not (Path(staged["executionRoot"]) / "runs" / "norm-tables").exists()

    # Nothing the job wrote names a machine's path.
    name = Path(reference).name
    for written in (name + ".json", vector_norms.REPORT, vector_norms.TABLE, "config.json"):
        data = (run_dir / written).read_bytes()
        assert str(tmp_path).encode() not in data, written
        assert _absolute_strings(json.loads(data), []) == [], written
    sidecar = json.loads((run_dir / (name + ".json")).read_text())
    assert sidecar["residualNormPerLayer"] == [5.0, 6.0, 7.0, 8.0]
    assert sidecar["normBackfill"]["sourceArtifact"] == reference
    assert "normTable" not in sidecar                      # measured for this record
    assert json.loads((run_dir / "config.json").read_text())["revision"] == REV

    # A second job on another direction from the same lens: the plan says no
    # model loads, and none does.
    monkeypatch.setattr(extractor, "activations", _no_activations)
    other = derive.derive_direction(lens.lensID, 9, model_id=GEMMA, revision=REV,
                                    root=str(root), name="victim")
    reference = os.path.relpath(os.path.join(other["runDirectory"], other["name"]),
                                root).replace(os.sep, "/")
    plan, staged, result = run("vn-second")
    assert plan["operationReview"]["modelLoad"] == "notNeeded"
    # The plan says the job is not needed at all; its compute class is unchanged.
    assert plan["operationReview"]["summary"].endswith(vector_norms.NO_GPU_JOB_NEEDED)
    assert plan["resources"] == first_resources
    assert result["normsOrigin"] == "stored-table" and loads == [GEMMA]
    assert result["normTableKept"]["state"] == "alreadyKept"
    second = Path(result["runDirectory"])
    victim = Path(reference).name
    stamped = json.loads((second / (victim + ".json")).read_bytes())
    assert stamped["normTable"]["table"] == {"store": "runRoot", "fileName": kept["fileName"]}
    assert stamped["normTable"]["measuredInRun"] == run_dir.name
    assert stamped["normTable"]["tableFileSHA256"] == hashlib.sha256(stored.read_bytes()).hexdigest()
    assert str(tmp_path).encode() not in (second / (victim + ".json")).read_bytes()

    # Export, then import with verified custody into another workspace.
    jobs = JobManager(store=DurableJobStore(str(tmp_path / "jobs.sqlite")), sweep_orphans=False)
    job = jobs.record_external("science:vector-norms", status="succeeded", executor="local",
                               job_id="vn-second", result=result)
    job.finished_at = time.time()
    jobs.store.update(job)
    exported = diagnostic_transport.export(job.id, jobs, profile)
    assert sorted(Path(e["path"]).name for e in exported["entries"]) == sorted(
        ["COMPLETED", "config.json", vector_norms.REPORT, vector_norms.TABLE,
         victim + ".json", victim + ".safetensors"])
    home = tmp_path / "home"
    home.mkdir()
    imported = archives.import_evidence(exported["bundlePath"], exported["bundleSha256"], home)
    assert archives.verify(imported["receiptSHA256"], home) == imported["receipt"]
    assert json.loads(next(home.rglob(victim + ".json")).read_text())["normTable"] == stamped["normTable"]

    # A later derive with the same corpus is born with norms, with no model.
    born = derive.derive_direction(lens.lensID, 3, model_id=GEMMA, revision=REV,
                                   root=str(root), name="arguably",
                                   neutral_corpus_path=str(root / CORPUS))
    assert born["residualNormsPresent"] is True and born["residualNorms"]["state"] == "hit"
    record = json.loads(Path(born["runDirectory"], born["name"] + ".json").read_text())
    assert record["normTable"]["table"] == {"store": "runRoot", "fileName": kept["fileName"]}

    # And it makes an agent in residual-norm units, with client commands only.
    agent_vector = os.path.relpath(os.path.join(born["runDirectory"], born["name"]),
                                   root).replace(os.sep, "/")
    digest = hashlib.sha256((root / (agent_vector + ".safetensors")).read_bytes()).hexdigest()
    args = ["agent", "create", "arguably-agent", "--model", GEMMA, "--revision", REV,
            "--vector", agent_vector, "--vector-sha256", digest, "--layer", "2",
            "--strength", "0.1", "--reason", "a lens direction", "--root", str(root), "--json"]
    capsys.readouterr()
    assert client_cli.main(args) == 0
    preview = json.loads(capsys.readouterr().out)["result"]
    assert client_cli.main(args + ["--review-sha256", preview["reviewSHA256"]]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["path"].startswith("runs/model-variants/")


def test_a_table_is_kept_only_when_it_is_the_one_the_run_names(tmp_path, monkeypatch, isolated):
    root = isolated
    monkeypatch.setattr(extractor, "activations", _fake_activations([5.0, 6.0]))
    draft = method_authoring.draft("vector-norms", answers(root), root)
    config = vector_norms.VectorNormsConfig.from_dict(draft["request"]["parameters"]["config"])
    fake = SimpleNamespace(model_id=MODEL, revision=REV, dtype="bfloat16", attn_implementation="sdpa")
    result = vector_norms.measure(config, root=root, log=lambda _m: None, model=fake)
    run = Path(result["runDirectory"])
    store = tmp_path / "store"
    table = (run / vector_norms.TABLE).read_bytes()

    (run / vector_norms.TABLE).write_bytes(table.replace(b"5.0", b"5.5"))
    refused = vector_norms.keep_table(run, store)
    assert refused["kept"] is False and "not the one its report names" in refused["reason"]
    assert not store.exists()

    (run / vector_norms.TABLE).write_bytes(table)
    first = vector_norms.keep_table(run, store)
    again = vector_norms.keep_table(run, store)
    assert (first["state"], again["state"]) == ("kept", "alreadyKept")
    assert first["store"] == "other" and (store / first["fileName"]).read_bytes() == table


# --- the catalogued backfill action -------------------------------------------------

def test_the_backfill_route_is_a_catalogued_action_reached_by_the_client():
    import httpx
    from steerlab_server.api.route_roles import CENSUS
    from steerlab_server.client.runner import RunnerClient
    from steerlab_server.experiment import science_catalog
    operation = next(op for op in science_catalog.catalog()["operations"] if op["id"] == "vector-norms")
    action = next(a for a in operation["actions"] if a["id"] == "post-vectors-backfill-norms")
    routes = {r.key: r for r in CENSUS}
    assert routes["POST /api/vectors/backfill-norms"].role.value == action["serviceRole"] == "workbench"
    assert routes["POST /api/vectors/backfill-norms"].why == action["authorityReason"]

    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(200, json={"jobId": "job-1"})
    client = RunnerClient(base_url="https://runner.example.invalid",
                          http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    body = {"vectorID": SOURCE, "neutralCorpusPath": CORPUS}
    assert client.science_call("vector-norms", "post-vectors-backfill-norms",
                               {"path": {}, "query": {}, "body": body}) == {"jobId": "job-1"}
    assert calls[0].url.path == "/api/vectors/backfill-norms"
    assert json.loads(calls[0].content) == body


def test_the_client_science_call_relays_the_controller_refusal(monkeypatch, tmp_path, capsys):
    import httpx
    from steerlab_server import client_cli
    from steerlab_server.client import runner
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(409, json={"detail": {
            "code": "vectorNormsNeedsGPUProcess", "reason": "no GPU session",
            "repairAction": residual_norm_convention.MEASURE_NORMS_REPAIR, "operation": "vector-norms"}})
    original = runner.RunnerClient
    monkeypatch.setattr(runner, "RunnerClient", lambda **kw: original(
        **kw, http_client=httpx.Client(transport=httpx.MockTransport(respond))))
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"path": {}, "query": {}, "body": {"vectorID": SOURCE,
                                                                       "neutralCorpusPath": CORPUS}}))
    assert client_cli.main(["runner", "science-call", "vector-norms", "--action",
                            "post-vectors-backfill-norms", "--request", str(request),
                            "--runner", "https://runner.example.invalid", "--json"]) != 0
    envelope = json.loads(capsys.readouterr().out)
    assert "vector-norms" in envelope["error"]["repairAction"] and len(calls) == 1
    assert calls[0].url.path == "/api/vectors/backfill-norms"
    # The reason and the repair are readable text, never the detail object.
    assert envelope["error"]["code"] == "vectorNormsNeedsGPUProcess"
    assert envelope["error"]["reason"] == "no GPU session"
    assert envelope["error"]["repairAction"] == residual_norm_convention.MEASURE_NORMS_REPAIR
    assert client_cli.main(["runner", "science-call", "vector-norms", "--action",
                            "post-vectors-backfill-norms", "--request", str(request),
                            "--runner", "https://runner.example.invalid"]) == 65
    shown = capsys.readouterr()
    text = shown.out + shown.err
    assert "no GPU session" in text and residual_norm_convention.MEASURE_NORMS_REPAIR in text
    assert '"repairAction"' not in text and '{"code"' not in text


def test_a_controller_with_no_session_names_the_scheduler_job(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from steerlab_server.api.routes import ServiceState, build_router
    for key, value in [("STEERLAB_ROOT", str(tmp_path)), ("STEERLAB_SERVER_ROLE", "controller"),
                       ("STEERLAB_METADATA_ROOT", str(tmp_path / "meta"))]:
        monkeypatch.setenv(key, value)
    for key in ("STEERLAB_LENS_LIBRARY_ROOT", "STEERLAB_RUN_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(extractor, "activations", _no_activations)
    _vector(tmp_path)
    _corpus(tmp_path)
    controller = FastAPI()
    controller.include_router(build_router(ServiceState()))
    response = TestClient(controller).post("/api/vectors/backfill-norms",
                                           json={"vectorID": SOURCE, "neutralCorpusPath": CORPUS})
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "vectorNormsNeedsGPUProcess" and detail["operation"] == "vector-norms"
    assert detail["repairAction"].startswith(residual_norm_convention.MEASURE_NORMS_REPAIR)
    assert "no stored residual-norm table exists" in detail["reason"]


# --- the one repair -------------------------------------------------------------------

def test_the_repair_names_derive_then_the_managed_job_then_the_machine_commands():
    phrase = residual_norm_convention.MEASURE_NORMS_REPAIR
    order = [phrase.index(text) for text in (
        "jlens derive", "--corpus", "steerlab science interview vector-norms --root <workspace> --json",
        "steerlab-cli science interview vector-norms --workspace <workspace> --json",
        "steerlab-cli vectors backfill-norms <runDir/name> on the Mac",
        "steerlab-server vectors backfill-norms <runDir/name> on the engine", "science guide extraction",
        "Each writes a new vector artifact; use that one.")]
    assert order == sorted(order)
    # Short: three routes, one pointer, one instruction.
    assert phrase.count(". ") <= 5 and len(phrase) < 800
    # Byte-identical to the Swift twin, ResidualNormConvention.measureNormsRepair.
    swift = (Path(__file__).resolve().parents[2]
             / "Sources/SteeringKit/Extraction/ResidualNormConvention.swift").read_text()
    start = swift.index("public static let measureNormsRepair =")
    literal = swift[start:swift.index("\n\n", start)]
    pieces = [line.strip().lstrip("+").strip() for line in literal.splitlines()[1:]]
    assert "".join(json.loads(piece) for piece in pieces if piece.startswith('"')) == phrase


def test_each_python_refusal_that_says_measure_the_norms_names_the_repair(tmp_path):
    from steerlab_server.experiment import experiment_store, policy_artifacts
    from steerlab_server.jlens import derive
    phrase = residual_norm_convention.MEASURE_NORMS_REPAIR
    assert phrase in experiment_store.reader_derived_norm_backfill_refusal("runs/r/v")
    assert policy_artifacts.NormUnitsUnavailable.repair_action.startswith(phrase)
    note = derive._norms_note(norm_table.Lookup("absent", {"modelID": "m", "revision": REV,
                                                           "neutralCorpusSHA256": "c" * 64,
                                                           "readingPosition": "last token"}, "x"),
                              SimpleNamespace(texts=["a"] * 4, hash="c" * 64), CORPUS, SOURCE)
    assert note["measureOperation"] == "vector-norms"
    assert "steerlab science interview vector-norms --root <workspace> --json" in note["message"]
    assert "steerlab-cli science interview vector-norms --workspace <workspace> --json" in note["message"]
    assert note["message"].index("vector-norms") < note["message"].index("steerlab-server vectors backfill-norms")


def test_attach_of_a_vector_with_no_norm_source_names_the_repair(isolated):
    from steerlab_server.experiment import experiment_store as es
    root = isolated
    _vector(root)
    es.create("study", model_id=MODEL, revision=REV, root=str(root))
    with pytest.raises(es.ExperimentStoreError) as refused:
        es.attach_artifact("study", "unlike", SOURCE, root=str(root))
    assert "records no residualNormSource" in str(refused.value)
    assert str(refused.value).endswith(residual_norm_convention.MEASURE_NORMS_REPAIR)
    assert refused.value.repair_action == residual_norm_convention.MEASURE_NORMS_REPAIR


# --- review corrections: one revision spelling, a job that always publishes, a table
# --- tied to its job -----------------------------------------------------------------

def _measured(root, monkeypatch, *, revision=REV, norms=(5.0, 6.0)):
    monkeypatch.setattr(extractor, "activations", _fake_activations(list(norms)))
    config = vector_norms.VectorNormsConfig.from_dict({
        "modelID": MODEL, "revision": revision, "vectorArtifact": SOURCE,
        "neutralCorpus": {"path": CORPUS, "sha256": archives.file_hash(Path(root) / CORPUS)}})
    fake = SimpleNamespace(model_id=MODEL, revision=config.revision, dtype="float32",
                           attn_implementation="sdpa")
    return config, vector_norms.measure(config, root=root, log=lambda _m: None, model=fake)


def test_an_upper_case_revision_reviews_runs_and_keeps_a_table_as_lower_case_does(
        tmp_path, isolated, monkeypatch):
    _corpus(isolated)
    _vector(isolated)
    outcomes = []
    for spelling in (REV.upper(), REV):
        config, result = _measured(isolated, monkeypatch, revision=spelling)
        assert config.revision == REV
        review = vector_norms.preflight(config, isolated)
        kept = vector_norms.keep_table(result["runDirectory"], tmp_path / f"store-{len(outcomes)}", store="runRoot")
        outcomes.append((review["tableLookup"]["identitySHA256"], result["tableIdentitySHA256"],
                         kept["state"], kept["fileName"]))
    assert outcomes[0][0] == outcomes[1][0] == outcomes[0][1] == outcomes[1][1]
    assert outcomes[0][2] == outcomes[1][2] == "kept" and outcomes[0][3] == outcomes[1][3]


def test_a_measurement_whose_table_cannot_be_written_is_still_published(isolated, monkeypatch):
    _corpus(isolated)
    _vector(isolated)

    def refused(directory, path, data):
        raise PermissionError(13, "Permission denied", str(Path(directory) / "x.json"))
    monkeypatch.setattr(norm_table, "write_once", refused)
    _config, result = _measured(isolated, monkeypatch)
    run = Path(result["runDirectory"])
    report = json.loads((run / vector_norms.REPORT).read_text())
    sidecar = json.loads((run / "unlike.json").read_text())
    assert (run / "COMPLETED").is_file() and not (run / vector_norms.TABLE).exists()
    assert sidecar["residualNormPerLayer"] == [5.0, 6.0] and norm_table.STAMP_KEY not in sidecar
    assert report["table"] == {"kept": False, "reason": vector_norms.TABLE_NOT_WRITTEN,
                               "repairAction": vector_norms.TABLE_REPAIR}
    assert result["tableIdentitySHA256"] is None
    kept = vector_norms.keep_table(run, isolated / "store")
    assert kept == {"kept": False, "reason": vector_norms.TABLE_NOT_WRITTEN}


def test_non_finite_or_short_norms_still_refuse_with_their_reason(isolated, monkeypatch):
    _corpus(isolated)
    _vector(isolated)
    with pytest.raises(ValueError, match="non-finite"):
        _measured(isolated, monkeypatch, norms=(5.0, float("nan")))
    with pytest.raises(ValueError, match="1 per-layer norms but the artifact has 2"):
        _measured(isolated, monkeypatch, norms=(5.0,))
    assert not [p for p in (isolated / "runs").iterdir() if p.name.startswith(vector_norms.RUN_TYPE)]


def _retabled(run, change):
    table = json.loads((run / vector_norms.TABLE).read_text())
    change(table)
    table["identitySHA256"] = norm_table.identity_sha256(table["identity"])
    data = json.dumps(table).encode()
    (run / vector_norms.TABLE).write_bytes(data)
    report = json.loads((run / vector_norms.REPORT).read_text())
    report["table"]["fileSHA256"] = hashlib.sha256(data).hexdigest()
    report["table"]["identitySHA256"] = table["identitySHA256"]
    (run / vector_norms.REPORT).write_text(json.dumps(report))


def test_a_table_that_describes_another_measurement_is_never_kept(tmp_path, isolated, monkeypatch):
    """The reviewer's probe: a run folder whose table was replaced by one of
    another model, reading position, and norms, rehashed so every hash agrees."""
    _corpus(isolated)
    _vector(isolated)
    _config, result = _measured(isolated, monkeypatch)
    run = Path(result["runDirectory"])

    def other(table):
        table["identity"]["modelID"] = "other/model"
        table["identity"]["readingPosition"] = "mean-pool from token 0"
        table["residualNormPerLayer"] = [100.0, 200.0, 300.0]
        table["layerCount"] = 3
    _retabled(run, other)
    store = tmp_path / "store"
    kept = vector_norms.keep_table(run, store, store="runRoot")
    assert kept["kept"] is False and "modelID, readingPosition" in kept["reason"]
    assert not store.exists()


def test_a_measured_artifact_must_carry_the_tables_norms(tmp_path, isolated, monkeypatch):
    _corpus(isolated)
    _vector(isolated)
    _config, result = _measured(isolated, monkeypatch)
    run = Path(result["runDirectory"])
    assert json.loads((run / vector_norms.REPORT).read_text())["normsOrigin"] == "measured"
    _retabled(run, lambda table: table.update(residualNormPerLayer=[50.0, 60.0]))
    kept = vector_norms.keep_table(run, tmp_path / "store")
    assert kept == {"kept": False, "reason": "The new artifact does not carry the table's norms."}


def test_keeping_a_table_never_raises_and_names_no_path(tmp_path, isolated):
    kept = vector_norms.keep_table(tmp_path / "no-such-run", tmp_path / "store")
    assert kept["kept"] is False and "No such file or directory: norms-report.json" in kept["reason"]
    assert str(tmp_path) not in kept["reason"]


def test_a_damaged_file_under_the_tables_name_is_reported_by_name(tmp_path, isolated, monkeypatch):
    _corpus(isolated)
    _vector(isolated)
    _config, result = _measured(isolated, monkeypatch)
    run = Path(result["runDirectory"])
    table = json.loads((run / vector_norms.TABLE).read_text())
    store = tmp_path / "store"
    store.mkdir()
    (store / norm_table.file_name(table)).write_text("{not json")
    then = time.time() - 600     # finished long ago: damage, not a write in progress
    os.utime(store / norm_table.file_name(table), (then, then))
    kept = vector_norms.keep_table(run, store)
    assert kept["kept"] is False and kept["state"] == "damaged"
    assert kept["reason"] == (f"The residual-norm table file {norm_table.file_name(table)} is damaged (not a "
                              "readable table), so this table is not kept there. Remove the damaged file; the "
                              "next measurement writes it.")
    assert (store / norm_table.file_name(table)).read_text() == "{not json"
