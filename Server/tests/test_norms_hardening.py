"""Hardening of residual-norm tables, the ``vector-norms`` job, and the direct
backfill route and CLI (the eighth pre-push review: B2, H1, H2, H3, and the
route findings).

- An output name never collides with a file the job or route owns, and a run
  is published as a success only after its vector and documents read back.
- One strict table reader for lookup and for keeping, which tells a newer
  engine's table, a file being written now, and persistent damage apart.
- The plan names the table it will use, and the report marks a job whose
  execution differed from its reviewed plan (it still completes).
- Full commits compare without regard to case.
- A record measured for itself names the revision it was measured on.
- A table hit on the route needs no model, and a retained table that
  disagrees is never reported as the source of the published norms.

Model-free, like the suites it extends: activations and the model loader are
replaced by fakes.
"""
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from steerlab_server.experiment import diagnostic_archives as archives
from steerlab_server.experiment import method_authoring, run_config, vector_norms
from steerlab_server.steering import extractor, norm_backfill, norm_table, vector_store
from tests.test_vector_norms import (CORPUS, MODEL, REV, SOURCE, _corpus,
                                     _fake_activations, _no_activations, _vector,
                                     answers)

FAKE = SimpleNamespace(model_id=MODEL, revision=REV, dtype="float32",
                       attn_implementation="sdpa")
RESERVED = ("config", "norms-report", "residual-norm-table")


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.delenv("STEERLAB_LENS_LIBRARY_ROOT", raising=False)
    monkeypatch.delenv("STEERLAB_RUN_ROOT", raising=False)
    monkeypatch.setenv("STEERLAB_ROOT", str(tmp_path))
    _corpus(tmp_path)
    return tmp_path


def _config(root, reference=SOURCE, **extra):
    """A config built directly, so a name the validator refuses still
    reaches preflight and measure."""
    return vector_norms.VectorNormsConfig(**{
        "modelID": MODEL, "revision": REV, "vectorArtifact": reference,
        "neutralCorpus": {"path": CORPUS, "sha256": archives.file_hash(Path(root) / CORPUS)},
        **extra})


def _tables(root):
    return Path(root) / "runs" / norm_table.DIRECTORY


def _kept_table(root, monkeypatch, *, reference="runs/seed/seed", norms=(5.0, 6.0)):
    """A table of this identity kept in the run root's store, measured for
    another vector."""
    _vector(root, reference)
    monkeypatch.setattr(extractor, "activations", _fake_activations(list(norms)))
    result = vector_norms.measure(_config(root, reference), root=root, log=lambda _m: None, model=FAKE)
    kept = vector_norms.keep_table(result["runDirectory"], _tables(root), store="runRoot")
    assert kept["kept"] is True, kept
    return _tables(root) / kept["fileName"]


def _published_runs(root):
    return sorted(p.name for p in (Path(root) / "runs").iterdir()
                  if p.name.startswith(vector_norms.RUN_TYPE))


def _spellings(stem):
    return (stem, stem.upper(), stem[0].upper() + stem[1:])


# --- B2: reserved output names, through the operation -------------------------------

@pytest.mark.parametrize("stem", RESERVED)
def test_the_config_validator_refuses_each_reserved_name_explicit_and_inherited(root, stem):
    corpus = {"path": CORPUS, "sha256": archives.file_hash(root / CORPUS)}
    for spelling in _spellings(stem):
        with pytest.raises(vector_norms.VectorNormsRefusal) as explicit:
            vector_norms.VectorNormsConfig.from_dict({
                "modelID": MODEL, "revision": REV, "vectorArtifact": SOURCE,
                "neutralCorpus": corpus, "outputName": spelling})
        assert f"{spelling}.json" in str(explicit.value)
        safe = explicit.value.repair_action.split("'")[1]
        assert norm_table.output_name_clash(safe, vector_norms.RUN_FILES) is None
        with pytest.raises(vector_norms.VectorNormsRefusal) as inherited:
            vector_norms.VectorNormsConfig.from_dict({
                "modelID": MODEL, "revision": REV, "vectorArtifact": f"runs/legacy/{spelling}",
                "neutralCorpus": corpus})
        assert "source vector's name is used when outputName is omitted" in str(inherited.value)
    # A name that is merely like one is fine.
    assert vector_norms.VectorNormsConfig.from_dict({
        "modelID": MODEL, "revision": REV, "vectorArtifact": SOURCE, "neutralCorpus": corpus,
        "outputName": stem + "-v2"}).outputName == stem + "-v2"


@pytest.mark.parametrize("path", ("hit", "measure", "noTable"))
def test_preflight_and_the_job_refuse_a_reserved_name_before_any_model_load(root, monkeypatch, path):
    """On a table hit, on a fresh measurement, and where no table can be
    written, explicit and inherited, in each case spelling: nothing loads and
    nothing is published."""
    if path == "hit":
        _kept_table(root, monkeypatch)
    if path == "noTable":
        def refused(directory, target, data):
            raise PermissionError(13, "Permission denied", str(Path(directory) / "x.json"))
        monkeypatch.setattr(norm_table, "write_once", refused)
    monkeypatch.setattr(extractor, "activations", _no_activations)
    monkeypatch.setattr(vector_norms, "load", lambda config, log: pytest.fail("a model was loaded"))
    _vector(root)
    inherited = {spelling: f"runs/legacy-{spelling.lower()}/{spelling}"
                 for stem in RESERVED for spelling in _spellings(stem)}
    for reference in inherited.values():
        _vector(root, reference)
    before = _published_runs(root)
    for spelling, reference in inherited.items():
        for config in (_config(root, outputName=spelling), _config(root, reference)):
            with pytest.raises(vector_norms.VectorNormsRefusal, match=f"{spelling}.json"):
                vector_norms.preflight(config, root)
            with pytest.raises(vector_norms.VectorNormsRefusal, match=f"{spelling}.json"):
                vector_norms.measure(config, root=root, log=lambda _m: None, model=None)
    assert _published_runs(root) == before


def test_a_run_whose_documents_do_not_read_back_is_a_failed_job_never_completed(root, monkeypatch):
    _vector(root)
    monkeypatch.setattr(extractor, "activations", _fake_activations([5.0, 6.0]))

    def broken(run_directory, run_type, **_kw):
        Path(run_directory, "config.json").write_text("[]")
    monkeypatch.setattr(run_config, "write_run_config", broken)
    with pytest.raises(vector_norms.VectorNormsRefusal) as failed:
        vector_norms.measure(_config(root), root=root, log=lambda _m: None, model=FAKE)
    assert "config.json is not a JSON object" in str(failed.value)
    assert failed.value.repair_action.startswith("Nothing was published.")
    assert _published_runs(root) == []


# --- B2: reserved output names, through the route and the CLI -----------------------

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from steerlab_server.api import app as app_module  # noqa: E402

client = TestClient(app_module.app)


def _wait(job_id):
    job = None
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.05)
    return job


@pytest.fixture()
def route(root, monkeypatch):
    """A workstation whose resident model is the record's; the model the
    job acquires is recorded."""
    monkeypatch.setattr(extractor, "activations", _fake_activations([7.5, 8.25]))
    monkeypatch.setattr(app_module.state, "model", SimpleNamespace(model_id=MODEL, revision=REV))
    acquired = []

    @contextmanager
    def acquire(model_id, revision=None):
        acquired.append((model_id, revision))
        yield SimpleNamespace(model_id=model_id, revision=revision or REV, dtype="float32",
                              attn_implementation="sdpa")
    monkeypatch.setattr(app_module.state, "acquire_model", acquire)
    return acquired


def _post(body):
    return client.post("/api/vectors/backfill-norms",
                       json={"neutralCorpusPath": CORPUS, **body})


@pytest.mark.parametrize("path", ("hit", "measure", "noTable"))
def test_the_route_refuses_the_run_config_name_before_any_job(root, monkeypatch, route, path):
    if path == "hit":
        _kept_table(root, monkeypatch)
        monkeypatch.setattr(extractor, "activations", _no_activations)
    if path == "noTable":
        def refused(directory, target, data):
            raise PermissionError(13, "Permission denied", str(Path(directory) / "x.json"))
        monkeypatch.setattr(norm_table, "write_once", refused)
    _vector(root)
    for spelling in _spellings("config"):
        _vector(root, f"runs/legacy-{spelling.lower()}/{spelling}")
    runs_before = sorted(os.listdir(root / "runs"))
    for spelling in _spellings("config"):
        explicit = _post({"vectorID": SOURCE, "outputName": spelling})
        assert explicit.status_code == 400, explicit.text
        assert f"{spelling}.json" in explicit.json()["detail"] and f"{spelling}-norms" in explicit.json()["detail"]
        inherited = _post({"vectorID": f"runs/legacy-{spelling.lower()}/{spelling}"})
        assert inherited.status_code == 400, inherited.text
        assert "source vector's own name is used" in inherited.json()["detail"]
    assert sorted(os.listdir(root / "runs")) == runs_before
    assert route == []
    # The route writes no report or table into its run folder, so those
    # names are the record's own to use there.
    ok = _post({"vectorID": SOURCE, "outputName": "norms-report"})
    assert ok.status_code == 200, ok.text
    assert _wait(ok.json()["jobId"])["status"] == "succeeded"


@pytest.mark.parametrize("path", ("hit", "measure", "noTable"))
def test_the_cli_refuses_the_run_config_name_before_any_load(root, monkeypatch, capsys, path):
    from steerlab_server import cli
    from steerlab_server.steering import model_loader
    if path == "hit":
        _kept_table(root, monkeypatch)
    if path == "noTable":
        def refused(directory, target, data):
            raise PermissionError(13, "Permission denied", str(Path(directory) / "x.json"))
        monkeypatch.setattr(norm_table, "write_once", refused)
    monkeypatch.setattr(extractor, "activations", _no_activations)
    monkeypatch.setattr(model_loader, "load", lambda *a, **k: pytest.fail("a model was loaded"))
    monkeypatch.setattr(model_loader, "resolve_device", lambda d=None: d or "cpu")
    _vector(root)
    for spelling in _spellings("config"):
        _vector(root, f"runs/legacy-{spelling.lower()}/{spelling}")
    before = sorted(os.listdir(root / "runs"))
    for spelling in _spellings("config"):
        assert cli.main(["vectors", "backfill-norms", SOURCE, "--corpus", CORPUS,
                         "--output-name", spelling]) == 2
        assert f"{spelling}.json" in capsys.readouterr().err
        assert cli.main(["vectors", "backfill-norms", f"runs/legacy-{spelling.lower()}/{spelling}",
                         "--corpus", CORPUS]) == 2
        assert "source vector's own name is used" in capsys.readouterr().err
    assert sorted(os.listdir(root / "runs")) == before


# --- H3: one strict reader -------------------------------------------------------------

def _ident(revision=REV):
    return norm_table.identity(model_id=MODEL, revision=revision, corpus_sha256="c" * 64,
                               reading_position="last token", substrate=vector_store.SUBSTRATE)


def _raw_table(**changes):
    ident = _ident()
    table = {"schemaVersion": 1, "kind": norm_table.KIND, "identity": ident,
             "identitySHA256": norm_table.identity_sha256(ident),
             "residualNormPerLayer": [1.0, 2.0], "layerCount": 2, "corpusTextCount": 4,
             "measuredOn": {"dtype": "float32", "device": "cuda", "attnImplementation": "sdpa"},
             "provenance": {"runDirectory": "measured"}}
    table.update(changes)
    if "identity" in changes:
        table["identitySHA256"] = norm_table.identity_sha256(changes["identity"])
    return table


def _place(directory, table, *, age=600):
    """Write a table file under its proper name, finished ``age`` seconds ago."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / norm_table.file_name(_raw_table())
    path.write_bytes(json.dumps(table).encode())
    then = time.time() - age
    os.utime(path, (then, then))
    return path


@pytest.mark.parametrize("change", [
    pytest.param({"residualNormPerLayer": [1.0, 2.0, 3.0], "layerCount": 1}, id="depth-not-the-array"),
    pytest.param({"residualNormPerLayer": [-4.0, 0.0]}, id="non-positive"),
    pytest.param({"residualNormPerLayer": [1.0, True]}, id="not-a-number"),
    pytest.param({"provenance": "measured somewhere"}, id="provenance-not-an-object"),
    pytest.param({"measuredOn": ["float32"]}, id="measuredOn-not-an-object"),
    pytest.param({"identity": {**_ident(), "revision": 7}}, id="identity-not-strings"),
    pytest.param({"schemaVersion": 0}, id="older-schema"),
])
def test_a_table_the_strict_reader_refuses_is_damage_never_a_hit_or_a_raise(tmp_path, change):
    path = _place(tmp_path / "tables", _raw_table(**change))
    found = norm_table.lookup(_ident(), [str(tmp_path / "tables")])
    assert found.state == "absent" and found.candidate is None
    assert found.unusable == [(path.name, "damaged")]
    assert "Remove the damaged file" in found.message and str(tmp_path) not in found.message
    assert norm_table.parse(path.read_bytes()) is None
    assert norm_table.keep(path.read_bytes(), str(tmp_path / "other")) == ("notATable", None)
    # And keeping a good table where this file sits leaves it alone.
    good = json.dumps(_raw_table()).encode()
    assert norm_table.keep(good, str(tmp_path / "tables"))[0] == "damaged"
    assert path.read_bytes() == json.dumps(_raw_table(**change)).encode()


def test_a_table_from_a_newer_engine_is_not_used_and_not_called_damage(tmp_path):
    path = _place(tmp_path / "tables", _raw_table(schemaVersion=99))
    found = norm_table.lookup(_ident(), [str(tmp_path / "tables")])
    assert found.state == "absent" and found.unusable == [(path.name, "newerSchema")]
    assert "newer engine" in found.message and "Remove" not in found.message
    state, candidate = norm_table.keep(json.dumps(_raw_table()).encode(), str(tmp_path / "tables"))
    assert (state, candidate) == ("newerSchema", None)
    logged = []
    assert norm_table.store(_ident(), [1.0, 2.0], measured_on=_raw_table()["measuredOn"],
                            provenance={}, corpus_text_count=4, directory=str(tmp_path / "tables"),
                            log=logged.append) is None
    assert logged == [norm_table.newer_schema_message(str(path))]


def test_a_file_another_writer_is_still_creating_is_in_progress_not_damage(tmp_path, monkeypatch):
    """The reviewer's probe: hard links refused, the first writer paused right
    after creating the file exclusively. The second writer is told to try
    again, and is not told to remove a live file; once the file is old, it
    is damage."""
    def no_links(_src, _dst):
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(os, "link", no_links)
    directory = tmp_path / "tables"
    directory.mkdir()
    path = directory / norm_table.file_name(_raw_table())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)   # paused here
    data = json.dumps(_raw_table()).encode()
    state, candidate = norm_table.keep(data, str(directory))
    assert (state, candidate) == ("inProgress", None)
    found = norm_table.lookup(_ident(), [str(directory)])
    assert found.state == "inProgress"
    assert "another job may be writing it; try again" in found.message
    assert "Remove" not in found.message
    os.write(fd, data)                                                  # the first writer finishes
    os.close(fd)
    assert norm_table.keep(data, str(directory))[0] == "alreadyKept"
    # The same empty file, left long ago, is damage.
    stale = tmp_path / "stale"
    stale.mkdir()
    (stale / path.name).write_bytes(b"")
    os.utime(stale / path.name, (time.time() - 600, time.time() - 600))
    assert norm_table.keep(data, str(stale))[0] == "damaged"


def test_a_stamped_record_reports_the_true_depth_of_its_table(tmp_path, root, monkeypatch):
    """The reviewer's probe: three values declaring one layer. The strict
    reader refuses such a file; a stamp reports the length of the norms
    whatever ``layerCount`` says. A table longer than the vector (a
    full-model table) is still kept."""
    table = _raw_table(residualNormPerLayer=[3.0, 4.0, 5.0], layerCount=1)
    block = norm_table.stamp(norm_table.Candidate(str(tmp_path / "t.json"), "0" * 64, table))
    assert block["tableLayerCount"] == 3
    run = _measured_run(root, monkeypatch, norms=(5.0, 6.0, 7.0))
    assert json.loads((run / "unlike.json").read_text())["residualNormPerLayer"] == [5.0, 6.0]
    assert vector_norms.keep_table(run, tmp_path / "store")["state"] == "kept"


def _measured_run(root, monkeypatch, norms=(5.0, 6.0)):
    _vector(root)
    monkeypatch.setattr(extractor, "activations", _fake_activations(list(norms)))
    return Path(vector_norms.measure(_config(root), root=root, log=lambda _m: None,
                                     model=FAKE)["runDirectory"])


def _edit_sidecar(run, change):
    path = run / "unlike.json"
    sidecar = json.loads(path.read_text())
    change(sidecar)
    path.write_text(json.dumps(sidecar))


@pytest.mark.parametrize("change,named", [
    (lambda s: s.update(modelID="other/model"), "modelID"),
    (lambda s: s.update(revision="f" * 40), "revision"),
    (lambda s: s["normBackfill"].update(measurementRevision="f" * 40), "revision"),
    (lambda s: s.update(layerCount=1), "layerCount"),
    (lambda s: s.update(residualNormPerLayer=[5.0]), "layerCount"),
    (lambda s: s.update(residualNormConvention="legacy"), "residualNormConvention"),
    (lambda s: s.update(residualNormSource="extraction-stimuli"), "residualNormSource"),
])
def test_keeping_refuses_an_artifact_that_disagrees_with_its_job(tmp_path, root, monkeypatch, change, named):
    """The reviewer's probes: each changed alone in a fresh store."""
    run = _measured_run(root, monkeypatch)
    _edit_sidecar(run, change)
    kept = vector_norms.keep_table(run, tmp_path / "store")
    assert kept["kept"] is False and named in kept["reason"], kept
    assert not (tmp_path / "store").exists()


# --- H1: the plan names its table; the report marks a changed execution -------------

def test_a_plan_names_the_table_it_will_use_and_a_numerics_difference(root, monkeypatch):
    stored = _kept_table(root, monkeypatch)
    _vector(root)
    review = vector_norms.preflight(_config(root), root)
    assert review["modelLoad"] == "notNeeded"
    selected = review["tableLookup"]["selectedTable"]
    assert selected == {"fileName": stored.name,
                        "fileSHA256": hashlib.sha256(stored.read_bytes()).hexdigest(),
                        "layerCount": 2,
                        "measuredOn": {"dtype": "float32", "device": None, "attnImplementation": "sdpa"}}
    assert "numericsNote" not in review["tableLookup"]
    assert (f"({stored.name}, 2 layers, measured at precision float32, an unrecorded device, attention "
            "implementation sdpa)") in review["summary"]
    asked = vector_norms.preflight(_config(root, dtype="bfloat16", device="cuda"), root)
    note = asked["tableLookup"]["numericsNote"]
    assert note == ("The request names precision bfloat16 and device cuda, but the norms will come from a stored "
                    "table measured at precision float32 and an unrecorded device; set remeasure to true to measure them "
                    "at the requested precision and device.")
    assert note in asked["summary"] and asked["modelLoad"] == "notNeeded"
    assert str(root) not in json.dumps(asked)


def test_a_table_shorter_than_the_vector_plans_and_runs_a_measurement(root, monkeypatch):
    _kept_table(root, monkeypatch, norms=(5.0, 6.0))
    deep = "runs/deep/deep"
    _vector(root, deep, per_layer=((1.0, 0.0), (0.0, 2.0), (1.0, 1.0)))
    review = vector_norms.preflight(_config(root, deep), root)
    assert review["tableLookup"]["state"] == "tooShort" and review["modelLoad"] == "required"
    assert "has 2 layers but the vector has 3" in review["summary"]
    monkeypatch.setattr(extractor, "activations", _fake_activations([5.0, 6.0, 7.0]))
    loads = []
    monkeypatch.setattr(vector_norms, "load", lambda config, log: loads.append(1) or FAKE)
    result = vector_norms.measure(_config(root, deep), root=root, log=lambda _m: None)
    assert result["normsOrigin"] == "measured" and loads == [1]


def _execute(root, tmp_path, monkeypatch, job_id, *, between):
    """Plan a job through the real owner and planner, change the store with
    ``between``, then execute the reviewed packet."""
    from steerlab_server.api import scientific_execution
    from steerlab_server.api.profile import ServerProfile
    for key, value in [("STEERLAB_METADATA_ROOT", str(tmp_path / "meta")),
                       ("STEERLAB_SERVER_ROLE", "workstation"), ("STEERLAB_EXECUTOR", "local")]:
        monkeypatch.setenv(key, value)
    reviewed = answers(root)
    drafted = method_authoring.draft("vector-norms", reviewed, root)
    published = method_authoring.publish("vector-norms", reviewed, root, f"requests/{job_id}",
                                         drafted["planSHA256"])
    request = json.loads(Path(published["requestFile"]).read_text())
    plan = scientific_execution.plan(request, ServerProfile.from_env())
    between()
    packet = tmp_path / f"{job_id}-packet.json"
    packet.write_text(json.dumps(plan))
    record = tmp_path / f"{job_id}-record.json"
    assert scientific_execution.execute_packet(packet, job_id, record) == 0, record.read_text()
    document = json.loads(record.read_text())
    assert document["status"] == "succeeded"
    report = json.loads((Path(document["result"]["runDirectory"]) / vector_norms.REPORT).read_text())
    return plan, document["result"], report


def test_a_planned_table_that_disappears_is_measured_and_marked(root, tmp_path, monkeypatch):
    stored = _kept_table(root, monkeypatch)
    loads = []
    monkeypatch.setattr(vector_norms, "load", lambda config, log: loads.append(1) or FAKE)
    monkeypatch.setattr(extractor, "activations", _fake_activations([5.0, 6.0]))
    plan, result, report = _execute(root, tmp_path, monkeypatch, "gone", between=stored.unlink)
    assert plan["operationReview"]["modelLoad"] == "notNeeded"
    assert report["normsOrigin"] == "measured" and loads == [1]
    assert report["plan"] == {"compared": True, "plannedOrigin": "stored-table", "plannedTableLookup": "hit",
                              "plannedTable": {"fileName": stored.name,
                                               "fileSHA256": plan["operationReview"]["tableLookup"]
                                               ["selectedTable"]["fileSHA256"]},
                              "actualOrigin": "measured", "changedSincePlan": True,
                              "message": vector_norms.PLANNED_TABLE_MEASURED}
    assert result["planComparison"] == report["plan"]


def test_a_table_that_appears_while_queued_is_used_and_marked(root, tmp_path, monkeypatch):
    _vector(root)
    _corpus(root)
    monkeypatch.setattr(vector_norms, "load", lambda config, log: pytest.fail("a model was loaded"))

    def appears():
        _kept_table(root, monkeypatch)
        monkeypatch.setattr(extractor, "activations", _no_activations)
    plan, result, report = _execute(root, tmp_path, monkeypatch, "appears", between=appears)
    assert plan["operationReview"]["modelLoad"] == "required"
    assert report["normsOrigin"] == "stored-table" and report["modelLoaded"] is False
    assert report["plan"]["changedSincePlan"] is True
    assert report["plan"]["plannedOrigin"] == "measured" and report["plan"]["actualOrigin"] == "stored-table"
    assert report["plan"]["message"] == vector_norms.PLANNED_MEASUREMENT_TABLE
    # A job that ran as planned says so, plainly.
    _vector(root, "runs/again/again")
    unchanged = vector_norms.measure(_config(root, "runs/again/again"), root=root, log=lambda _m: None)
    assert unchanged["planComparison"] == {"compared": False, "reason": vector_norms.NOT_COMPARED}


# --- H2: one spelling for a full commit; the measurement revision --------------------

def test_an_upper_case_source_revision_runs_twice(root, monkeypatch):
    """The reviewer's probe: the RECORD's revision in upper case. The first
    job measures and its table is kept; the second finds it and stamps."""
    _vector(root, revision=REV.upper())
    monkeypatch.setattr(extractor, "activations", _fake_activations([5.0, 6.0]))
    first = vector_norms.measure(_config(root), root=root, log=lambda _m: None, model=FAKE)
    kept = vector_norms.keep_table(first["runDirectory"], _tables(root), store="runRoot")
    assert kept["state"] == "kept", kept
    monkeypatch.setattr(extractor, "activations", _no_activations)
    second = vector_norms.measure(_config(root), root=root, log=lambda _m: None)
    assert second["normsOrigin"] == "stored-table"
    record = json.loads((Path(second["runDirectory"]) / "unlike.json").read_text())
    assert record["revision"] == REV.upper()                    # the record's own, untouched
    assert record["normBackfill"]["measurementRevision"] == REV


def test_a_record_measured_for_itself_names_its_measurement_revision(root, monkeypatch, route):
    legacy = "runs/legacy/fear"
    _vector(root, legacy, revision=None)
    resp = _post({"vectorID": legacy, "revision": REV.upper()})
    assert resp.status_code == 200, resp.text
    job = _wait(resp.json()["jobId"])
    assert job["status"] == "succeeded", job
    record = json.loads(Path(job["result"]["runDirectory"], "fear.json").read_text())
    assert record["normBackfill"]["measurementRevision"] == REV
    assert record.get("revision") is None                       # never invented
    assert "normTable" not in record


# --- the route: a table hit needs no model; a retained table is apart ----------------

def test_a_table_hit_on_a_workstation_needs_no_resident_model(root, monkeypatch, route):
    _kept_table(root, monkeypatch)
    _vector(root)
    monkeypatch.setattr(app_module.state, "model", None)
    monkeypatch.setattr(extractor, "activations", _no_activations)
    resp = _post({"vectorID": SOURCE})
    assert resp.status_code == 200, resp.text
    job = _wait(resp.json()["jobId"])
    assert job["status"] == "succeeded", job
    assert job["result"]["normsOrigin"] == "stored-table" and route == []
    # A model ID that contradicts the record is refused as it always was.
    resp = _post({"vectorID": SOURCE, "modelID": "org/other"})
    assert resp.status_code == 400 and "per-model measurement" in resp.json()["detail"]


def test_a_forced_remeasure_names_only_its_own_numbers_as_normTable(root, monkeypatch, route, capsys):
    stored = _kept_table(root, monkeypatch, norms=(7.5, 8.25))
    _vector(root)
    monkeypatch.setattr(extractor, "activations", _fake_activations([1.0, 3.0]))
    job = _wait(_post({"vectorID": SOURCE, "remeasure": True}).json()["jobId"])
    assert job["status"] == "succeeded", job
    result = job["result"]
    assert json.loads(Path(result["artifact"] + ".json").read_text())["residualNormPerLayer"] == [1.0, 3.0]
    assert result["normTable"] is None
    retained = {"store": "runRoot", "fileName": stored.name,
                "fileSHA256": hashlib.sha256(stored.read_bytes()).hexdigest(), "differs": True}
    assert result["retainedTable"] == retained

    from steerlab_server import cli
    from steerlab_server.steering import model_loader
    monkeypatch.setattr(model_loader, "load", lambda *a, **k: FAKE)
    monkeypatch.setattr(model_loader, "resolve_device", lambda d=None: d or "cpu")
    capsys.readouterr()
    assert cli.main(["vectors", "backfill-norms", SOURCE, "--corpus", CORPUS, "--remeasure"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["normTable"] is None and out["retainedTable"] == retained

    # And the operation's report, with remeasure.
    report = vector_norms.measure(_config(root, remeasure=True), root=root, log=lambda _m: None, model=FAKE)
    document = json.loads(Path(report["reportPath"]).read_text())
    assert document["retainedTable"] == retained and report["retainedTable"] == retained
    assert document["table"]["fileName"] == vector_norms.TABLE        # the run's own measurement


def test_the_run_file_names_are_the_ones_the_writers_use():
    assert vector_norms.CONFIG == run_config.RUN_CONFIG_FILENAME
    assert norm_backfill.DIRECT_RUN_FILES == (run_config.RUN_CONFIG_FILENAME,)


def test_a_short_table_on_the_route_and_the_cli_is_measured_not_a_failed_stamp(root, monkeypatch, route, capsys):
    _kept_table(root, monkeypatch, norms=(5.0, 6.0))
    deep = "runs/deep/deep"
    _vector(root, deep, per_layer=((1.0, 0.0), (0.0, 2.0), (1.0, 1.0)))
    monkeypatch.setattr(extractor, "activations", _fake_activations([5.0, 6.0, 7.0]))
    job = _wait(_post({"vectorID": deep}).json()["jobId"])
    assert job["status"] == "succeeded", job
    assert job["result"]["normsOrigin"] == "measured" and job["result"]["tableLookup"]["state"] == "tooShort"
    assert route == [(MODEL, REV)]

    from steerlab_server import cli
    from steerlab_server.steering import model_loader
    monkeypatch.setattr(model_loader, "load", lambda *a, **k: FAKE)
    monkeypatch.setattr(model_loader, "resolve_device", lambda d=None: d or "cpu")
    capsys.readouterr()
    assert cli.main(["vectors", "backfill-norms", deep, "--corpus", CORPUS]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["normsOrigin"] == "measured" and out["tableLookup"]["state"] == "tooShort"
